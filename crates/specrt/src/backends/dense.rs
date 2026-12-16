use super::Backend;
use crate::executor::PlanBackend;
use crate::gguf::DeviceRows;
use crate::plan::{Buf, NormKind, Op, Phase, Plan, Weight};
use crate::runtime::{Generation, Sampling};
use crate::spec::{Block, Spec};
use crate::weights::{Checkpoint, Matrix, Mixer};
use crate::wgsl::{self, LINEAR_TOKENS, WgslKernel};
use anyhow::{Context, Result, bail, ensure};
use std::cell::RefCell;
use std::ops::Range;
use std::time::Instant;

const PREFILL_CHUNK: usize = 512;
const DECODE_STEPS_PER_SUBMIT: usize = 4;
const METAL_PREFILL_STEPS_PER_SUBMIT: usize = 16;

pub struct WMat<B: Backend> {
    data: B::Buffer,
    rows: B::Buffer,
    nrows: u32,
    cols: u32,
    bytes: u64,
    sg_kernel: &'static str,
    coop_kernel: &'static str,
    gemv: Option<wgsl::GemvLaunch>,
    gemm: Option<wgsl::GemmLaunch>,
}

struct LayerBuffers<B: Backend> {
    ln1: B::Buffer,
    ln2: B::Buffer,
    qkv: WMat<B>,
    bias: Option<B::Buffer>,
    q_norm: B::Buffer,
    k_norm: B::Buffer,
    o: WMat<B>,
    gate_up: WMat<B>,
    down: WMat<B>,
    k_cache: Vec<B::Buffer>,
    v_cache: Vec<B::Buffer>,
}

struct Scratch<B: Backend> {
    x: B::Buffer,
    xn: B::Buffer,
    qkv: B::Buffer,
    attn: B::Buffer,
    gate_up: B::Buffer,
    act: B::Buffer,
    logits: B::Buffer,
    tokens: B::Buffer,
}

struct Model<B: Backend> {
    spec: Spec,
    max_ctx: usize,
    slots: usize,
    first: bool,
    last: bool,
    embed: Option<WMat<B>>,
    layers: Vec<LayerBuffers<B>>,
    final_norm: Option<B::Buffer>,
    head: Option<WMat<B>>,
    scratch: Scratch<B>,
    weight_bytes: u64,
    prefill: Plan,
    decode: Plan,
    msl: bool,
}

pub struct Dense<B: Backend> {
    be: B,
    m: Model<B>,
    _mapped: Checkpoint,
    encode_secs: f64,
    encoded_steps: u64,
}

fn rows_of<'a>(m: &'a Matrix, nrows: usize, cols: usize, what: &str) -> Result<DeviceRows<'a>> {
    match m {
        Matrix::Bf16(w) => {
            ensure!(w.len() == nrows * cols, "{what} has {} values, expected {}", w.len(), nrows * cols);
            DeviceRows::from_bf16(w, cols)
        }
        Matrix::Ggml(g) => {
            ensure!(g.rows.len() == nrows && g.cols == cols, "{what} is {}x{}, expected {nrows}x{cols}", g.rows.len(), g.cols);
            Ok(DeviceRows {
                parts: g
                    .parts
                    .iter()
                    .map(|p| match p {
                        std::borrow::Cow::Borrowed(b) => std::borrow::Cow::Borrowed(*b),
                        std::borrow::Cow::Owned(v) => std::borrow::Cow::Owned(v.clone()),
                    })
                    .collect(),
                rows: g.rows.clone(),
                cols,
            })
        }
        _ => bail!("{what} uses weights that are not yet on wgpu"),
    }
}

fn words(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

struct GemvWanted<'a> {
    target: &'a kir::Target,
    residual: bool,
    bias: bool,
    pending: &'a mut Vec<WgslKernel>,
}

fn upload_rows<B: Backend>(be: &B, rows: DeviceRows, nrows: usize, what: &str, bf16: bool, gemv: Option<GemvWanted>) -> Result<WMat<B>> {
    let mapped = matches!(rows.parts.as_slice(), [std::borrow::Cow::Borrowed(_)]);
    let parts: Vec<&[u8]> = rows.parts.iter().map(|p| p.as_ref()).collect();
    let data = be.alloc_weights(&parts, mapped).with_context(|| format!("{what} weights"))?;
    let table = be.alloc(rows.rows.len() as u64 * 4)?;
    be.upload(&table, 0, &words(&rows.rows));
    let sg_kernel = wgsl::sg_kernel_for(&rows.rows);
    let coop_kernel = wgsl::coop_kernel_for(&rows.rows);
    let gemv = match gemv {
        Some(w) => {
            let key = wgsl::GemvKey { bf16, n: nrows, k: rows.cols, residual: w.residual, bias: w.bias, format: wgsl::packed_gemv_format(&rows.rows) };
            let (kernel, launch) = wgsl::msl_gemv(w.target, key)?;
            if !w.pending.iter().any(|k| k.name == kernel.name) {
                w.pending.push(kernel);
            }
            let gemm = wgsl::msl_gemm(w.target, key).ok().map(|(kernel, launch)| {
                if !w.pending.iter().any(|k| k.name == kernel.name) {
                    w.pending.push(kernel);
                }
                launch
            });
            (Some(launch), gemm)
        }
        None => (None, None),
    };
    let (gemv, gemm) = gemv;
    Ok(WMat { bytes: rows.len_bytes() as u64 + rows.rows.len() as u64 * 4, sg_kernel, coop_kernel, gemv, gemm, data, rows: table, nrows: nrows as u32, cols: rows.cols as u32 })
}

fn upload_floats<B: Backend>(be: &B, v: &[f32]) -> Result<B::Buffer> {
    let b = be.alloc(v.len() as u64 * 4)?;
    be.upload(&b, 0, &floats(v));
    Ok(b)
}

struct Step {
    slot: usize,
    pos0: usize,
    rows: usize,
    head: Range<usize>,
}

struct Exec<'a, B: Backend> {
    be: RefCell<&'a mut B>,
    m: &'a Model<B>,
}

impl<B: Backend> Exec<'_, B> {
    fn buf(&self, b: Buf) -> &B::Buffer {
        let s = &self.m.scratch;
        match b {
            Buf::X => &s.x,
            Buf::Xn => &s.xn,
            Buf::Qkv => &s.qkv,
            Buf::Attn => &s.attn,
            Buf::GateUp => &s.gate_up,
            Buf::Act => &s.act,
            Buf::Logits => &s.logits,
            other => unreachable!("{} is not on wgpu", other.label()),
        }
    }

    fn weight<'a>(&'a self, w: Weight, l: Option<&'a LayerBuffers<B>>) -> &'a WMat<B> {
        let l = || l.expect("layer weights need a layer");
        match w {
            Weight::Qkv => &l().qkv,
            Weight::O => &l().o,
            Weight::GateUp => &l().gate_up,
            Weight::Down => &l().down,
            Weight::LmHead => self.m.head.as_ref().expect("the last stage owns the head"),
            other => unreachable!("{} is not on wgpu", other.name()),
        }
    }
}

impl<B: Backend> PlanBackend<Step> for Exec<'_, B> {
    fn layers(&self) -> usize {
        self.m.layers.len()
    }

    fn block(&self, layer: usize) -> Block {
        self.m.spec.block(layer)
    }

    fn run_op(&self, op: &Op, layer: Option<usize>, run: &Step) -> Result<()> {
        let m = self.m;
        let spec = &m.spec;
        let l = layer.map(|i| &m.layers[i]);
        let mut be = self.be.borrow_mut();
        let be = &mut **be;
        let head = op_is_head(op);
        let (rows, row0) = if head { (run.head.len(), run.head.start) } else { (run.rows, 0) };
        let kernels = wgsl::kernels_for(op, spec, rows)?;
        let r = rows as u32;
        match *op {
            Op::Embed => be.dispatch(
                kernels[0],
                &[&m.scratch.tokens, &m.embed.as_ref().expect("the first stage owns the embedding").data, &m.embed.as_ref().expect("the first stage owns the embedding").rows, &m.scratch.x],
                [0, run.pos0 as u32, 0, 0, 0, 0, 0, 0],
                [r, 1, 1],
            ),
            Op::Norm { which, into } => {
                let w = match which {
                    NormKind::Input => &l.expect("layer norm needs a layer").ln1,
                    NormKind::PostAttention => &l.expect("layer norm needs a layer").ln2,
                    NormKind::Final => m.final_norm.as_ref().expect("the last stage owns the final norm"),
                    NormKind::PreMlp | NormKind::PostMlp | NormKind::PostDense | NormKind::PostExperts => bail!("sandwich norms are not yet on wgpu"),
                    NormKind::Cross => bail!("cross attention is not yet on wgpu"),
                };
                be.dispatch(kernels[0], &[&m.scratch.x, w, self.buf(into)], [row0 as u32, 0, 0, 0, 0, 0, 0, 0], [r, 1, 1])
            }
            Op::Linear { weight, input, output, .. } if m.msl => {
                if rows == 0 {
                    return Ok(());
                }
                let w = self.weight(weight, l);
                let bias = l.and_then(|l| l.bias.as_ref()).filter(|_| weight == Weight::Qkv);
                if rows > 1
                    && let Some(g) = w.gemm
                {
                    let mut buffers: Vec<&B::Buffer> = vec![&w.data];
                    if !w.gemv.is_some_and(|v| v.name.starts_with("gemv_bf16")) {
                        buffers.push(&w.rows);
                    }
                    if let Some(b) = bias {
                        buffers.push(b);
                    }
                    buffers.push(self.buf(input));
                    buffers.push(self.buf(output));
                    return be.dispatch(g.name, &buffers, [r, 0, 0, 0, 0, 0, 0, 0], [w.nrows.div_ceil(g.rows_per_group), r.div_ceil(g.tokens_per_group), 1]);
                }
                let launch = w.gemv.context("the metal backend has no gemv kernel for this matrix")?;
                let bf16 = launch.name.starts_with("gemv_bf16");
                let mut buffers: Vec<&B::Buffer> = vec![&w.data];
                if !bf16 {
                    buffers.push(&w.rows);
                }
                if let Some(b) = bias {
                    buffers.push(b);
                }
                buffers.push(self.buf(input));
                buffers.push(self.buf(output));
                be.dispatch(launch.name, &buffers, [0; 8], [w.nrows.div_ceil(launch.rows_per_group), 1, 1])
            }
            Op::Linear { weight, input, output, .. } => {
                let w = self.weight(weight, l);
                let coop = kernels[0] == "linear_tile" && be.limits().coop_matrix;
                let sg = rows == 1 && be.limits().subgroup_size == 32;
                let kernel = if coop {
                    w.coop_kernel
                } else if sg {
                    w.sg_kernel
                } else {
                    kernels[0]
                };
                let t = be.target();
                let grid = if sg {
                    let groups = w.nrows.div_ceil(wgsl::SG_ROWS);
                    [groups.min(t.max_grid_span()), groups.div_ceil(t.max_grid_span()), 1]
                } else if kernels[0] == "linear_tile" {
                    [w.nrows.div_ceil(wgsl::TILE_ROWS as u32), 1, rows.div_ceil(wgsl::TILE_TOKENS) as u32]
                } else {
                    [w.nrows.min(t.max_grid_span()), w.nrows.div_ceil(t.max_grid_span()), rows.div_ceil(if rows == 1 { 1 } else { LINEAR_TOKENS }) as u32]
                };
                let accumulate = output == Buf::X;
                let glue = sg && weight == Weight::GateUp;
                let target = if glue { Buf::Act } else { output };
                be.dispatch(kernel, &[self.buf(input), self.buf(target), &w.data, &w.rows], [w.nrows, w.cols, r, 0, 0, accumulate as u32, glue as u32, 0], grid)?;
                if let (Weight::Qkv, Some(b)) = (weight, l.and_then(|l| l.bias.as_ref())) {
                    let width = spec.qkv_rows();
                    be.dispatch(kernels[1], &[self.buf(output), b], [r, width as u32, 0, 0, 0, 0, 0, 0], grid_1d(be, rows * width))?;
                }
                Ok(())
            }
            Op::KvRope | Op::QkRope => {
                let l = l.expect("rope needs a layer");
                let a = &spec.attention;
                be.dispatch(
                    kernels[0],
                    &[&m.scratch.qkv, &l.q_norm, &l.k_norm, &l.k_cache[run.slot], &l.v_cache[run.slot]],
                    [run.pos0 as u32, 0, 0, 0, 0, 0, 0, 0],
                    [(a.heads + 2 * a.kv_heads) as u32, r, 1],
                )
            }
            Op::Flash | Op::FlashLegacy | Op::DecodeAttention if m.msl => {
                let l = l.expect("attention needs a layer");
                if rows > 1 {
                    return be.dispatch(
                        "flash_prefill",
                        &[&m.scratch.qkv, &l.k_cache[run.slot], &l.v_cache[run.slot], &m.scratch.attn],
                        [run.pos0 as u32, r, m.max_ctx as u32, 0, 0, 0, 0, 0],
                        [spec.attention.heads as u32, r.div_ceil(kir::msl_flash::QUERIES as u32), 1],
                    );
                }
                be.dispatch("flash_decode", &[&m.scratch.qkv, &l.k_cache[run.slot], &l.v_cache[run.slot], &m.scratch.attn], [run.pos0 as u32, 0, 0, 0, 0, 0, 0, 0], [spec.attention.heads as u32, r, 1])
            }
            Op::Flash | Op::FlashLegacy | Op::DecodeAttention => {
                let l = l.expect("attention needs a layer");
                if rows > 1 && be.limits().coop_matrix && spec.attention.head_dim.is_multiple_of(8) && spec.attention.head_dim as u32 <= kir::ops::WGPU_MAX_HEAD_DIM {
                    return be.dispatch(
                        "flash_coop",
                        &[&m.scratch.qkv, &l.k_cache[run.slot], &l.v_cache[run.slot], &m.scratch.attn],
                        [run.pos0 as u32, r, 0, 0, 0, 0, 0, 0],
                        [spec.attention.heads as u32, r.div_ceil(wgsl::FLASH_COOP_QUERIES), 1],
                    );
                }
                if rows > 1 && be.limits().subgroup_size == 32 {
                    return be.dispatch(
                        "flash",
                        &[&m.scratch.qkv, &l.k_cache[run.slot], &l.v_cache[run.slot], &m.scratch.attn],
                        [run.pos0 as u32, r, 0, 0, 0, 0, 0, 0],
                        [spec.attention.heads as u32, r.div_ceil(wgsl::FLASH_TOKENS), 1],
                    );
                }
                if rows == 1 && be.limits().subgroup_size == 32 && spec.attention.head_dim.is_multiple_of(16) && spec.attention.head_dim as u32 <= kir::ops::WGPU_MAX_HEAD_DIM {
                    return be.dispatch(
                        "flash_decode",
                        &[&m.scratch.qkv, &l.k_cache[run.slot], &l.v_cache[run.slot], &m.scratch.attn],
                        [run.pos0 as u32, 0, 0, 0, 0, 0, 0, 0],
                        [spec.attention.heads as u32, 1, 1],
                    );
                }
                be.dispatch(kernels[0], &[&m.scratch.qkv, &l.k_cache[run.slot], &l.v_cache[run.slot], &m.scratch.attn], [run.pos0 as u32, 0, 0, 0, 0, 0, 0, 0], [spec.attention.heads as u32, r, 1])
            }
            Op::Swiglu if rows == 1 && be.limits().subgroup_size == 32 && !m.msl => Ok(()),
            Op::Swiglu => be.dispatch(kernels[0], &[&m.scratch.gate_up, &m.scratch.act], [r, 0, 0, 0, 0, 0, 0, 0], grid_1d(be, rows * spec.dims.intermediate)),
            Op::Kernel { .. } | Op::MixKernel { .. } | Op::DecodeRope | Op::PerLayer { .. } | Op::Gated { .. } => bail!("described kernels are not yet on wgpu"),
            Op::NormAdd { .. } | Op::Clear { .. } | Op::Split { .. } | Op::QkNorm | Op::ScaledAdd { .. } | Op::LogitScale | Op::LogitSoftcap => bail!("{} is not yet on wgpu", op.label()),
            Op::Splice | Op::Input { .. } => bail!("vision and input streams are not yet on wgpu"),
            Op::GdnConv | Op::GdnQkNorm | Op::GdnGates | Op::GdnScan | Op::GdnGatedNorm | Op::GdnDecode | Op::GdnVerify => bail!("delta-net is not yet on wgpu"),
            Op::MtpIn | Op::MtpGather | Op::MtpNorm | Op::MtpDraft | Op::BlockIn | Op::BlockKv | Op::BlockQ | Op::BlockOut | Op::BlockHead => bail!("MTP is not yet on wgpu"),
            Op::MoeRoute | Op::MoeExperts | Op::MoeCombine | Op::MoeCombineInto { .. } => bail!("mixture of experts is not yet on wgpu"),
            Op::AllReduce => bail!("tensor parallel is not on wgpu"),
            Op::Fused(_) | Op::StepAttention | Op::GdnStep => bail!("the single row cuda plan is not on wgpu"),
            Op::HyperExpand | Op::HyperPre { .. } | Op::HyperPost | Op::HyperMean | Op::HyperTap | Op::HyperHead => bail!("hyper-connections are not yet on wgpu"),
            Op::Prelude { .. } | Op::Dit(_) | Op::BlockRes { .. } | Op::LatentNorm | Op::PositionAdd | Op::CrossKv | Op::CrossAttention { .. } => {
                bail!("{} is not supported on the wgpu backend", op.label())
            }
        }
    }
}

fn op_is_head(op: &Op) -> bool {
    matches!(op, Op::Norm { which: NormKind::Final, .. } | Op::Linear { weight: Weight::LmHead, .. })
}

fn grid_1d<B: Backend>(be: &B, items: usize) -> [u32; 3] {
    let t = be.target();
    let groups = items.div_ceil(256) as u32;
    let span = t.max_grid_span().max(1);
    [groups.min(span), groups.div_ceil(span), 1]
}

fn mat<B: Backend>(be: &B, m: &Matrix, nrows: usize, cols: usize, what: &str, gemv: Option<GemvWanted>) -> Result<WMat<B>> {
    upload_rows(be, rows_of(m, nrows, cols, what)?, nrows, what, matches!(m, Matrix::Bf16(_)), gemv)
}

pub enum StageInput<'a> {
    Tokens(&'a [u32]),
    Hidden(&'a [f32]),
}

pub enum StageOutput {
    Token(u32),
    Hidden(Vec<f32>),
}

fn stage_plan(spec: &Spec, phase: Phase, first: bool, last: bool) -> Plan {
    let mut plan = wgsl::plan(spec, phase);
    if !first {
        plan.head.clear();
    }
    if !last {
        plan.tail.clear();
    }
    plan
}

impl<B: Backend> Dense<B> {
    pub fn load(be: B, spec: &Spec, max_ctx: usize) -> Result<Self> {
        Self::load_stage(be, spec, max_ctx, 1, 0, spec.layers.count)
    }

    pub fn load_stage(mut be: B, spec: &Spec, max_ctx: usize, slots: usize, start: usize, end: usize) -> Result<Self> {
        let spec = &crate::engine::apply_rope_extension(spec)?;
        if let Some(why) = wgsl::unsupported(spec) {
            bail!("{} is not supported on backend wgpu: {why}", spec.name);
        }
        ensure!(start < end && end <= spec.layers.count && slots >= 1, "stage layers {start}..{end} with {slots} slots do not fit the {} layers of {}", spec.layers.count, spec.name);
        let (first, last) = (start == 0, end == spec.layers.count);
        let msl = be.target().language == kir::Language::Msl;
        ensure!(!msl || (first && last), "the metal backend runs the whole model on one device");
        let staged = if first && last { spec.clone() } else { Spec { vision: None, ..spec.stage(start, end) } };
        let limits = be.limits();
        ensure!(limits.max_storage_buffers >= 5, "this adapter allows {} storage buffers per stage, specrt needs 5", limits.max_storage_buffers);
        be.compile(&wgsl::generate(&staged, max_ctx, &be.target())?)?;
        let target = be.target();
        let mut pending: Vec<WgslKernel> = Vec::new();
        fn want<'a>(msl: bool, target: &'a kir::Target, residual: bool, bias: bool, pending: &'a mut Vec<WgslKernel>) -> Option<GemvWanted<'a>> {
            msl.then_some(GemvWanted { target, residual, bias, pending })
        }
        let checkpoint = Checkpoint::for_repo(&spec.repo)?;
        let d = &spec.dims;
        let a = &spec.attention;
        let (mut embed, mut head, mut final_norm, mut weight_bytes) = (None, None, None, 0);
        if first || last {
            if first {
                let e = upload_rows(&be, checkpoint.embedding_rows(spec)?, d.vocab, "embed", false, None)?;
                weight_bytes += e.bytes;
                embed = Some(e);
            }
            if last {
                let (norm, lm_head) = checkpoint.head(spec)?;
                let h = mat(&be, &lm_head, d.vocab, d.hidden, "lm_head", want(msl, &target, false, false, &mut pending))?;
                weight_bytes += h.bytes;
                head = Some(h);
                final_norm = Some(upload_floats(&be, &norm)?);
            }
        }
        let kv_floats = a.kv_heads * max_ctx * a.head_dim;
        let mut layers = Vec::with_capacity(end - start);
        for i in 0..end - start {
            let global = start + i;
            let l = checkpoint.layer_at(&staged, i, global).with_context(|| format!("layer {global}"))?;
            let Mixer::Attention(at) = &l.mixer else { bail!("layer {global} is not attention, which is the only mixer on wgpu") };
            let norm = |v: &Option<Vec<f32>>| -> Result<B::Buffer> { upload_floats(&be, v.as_deref().unwrap_or(&[0.0; 4])) };
            let caches = |be: &B| -> Result<Vec<B::Buffer>> { (0..slots).map(|_| be.alloc(kv_floats as u64 * 4)).collect() };
            let lb = LayerBuffers {
                ln1: upload_floats(&be, &l.ln1)?,
                ln2: upload_floats(&be, &l.ln2)?,
                qkv: mat(&be, &at.qkv, spec.qkv_rows(), d.hidden, "qkv", want(msl, &target, false, at.qkv_bias.is_some(), &mut pending))?,
                bias: at.qkv_bias.as_ref().map(|b| upload_floats(&be, b)).transpose()?,
                q_norm: norm(&at.q_norm)?,
                k_norm: norm(&at.k_norm)?,
                o: mat(&be, &at.o, d.hidden, spec.q_dim(), "o", want(msl, &target, true, false, &mut pending))?,
                gate_up: mat(&be, &l.gate_up, 2 * d.intermediate, d.hidden, "gate_up", want(msl, &target, false, false, &mut pending))?,
                down: mat(&be, &l.down, d.hidden, d.intermediate, "down", want(msl, &target, true, false, &mut pending))?,
                k_cache: caches(&be)?,
                v_cache: caches(&be)?,
            };
            weight_bytes += lb.qkv.bytes + lb.o.bytes + lb.gate_up.bytes + lb.down.bytes;
            layers.push(lb);
        }
        let rows = PREFILL_CHUNK;
        let scratch = Scratch {
            x: be.alloc((rows * d.hidden * 4) as u64)?,
            xn: be.alloc((rows * d.hidden * 4) as u64)?,
            qkv: be.alloc((rows * spec.qkv_rows() * 4) as u64)?,
            attn: be.alloc((rows * spec.q_dim() * 4) as u64)?,
            gate_up: be.alloc((rows * 2 * d.intermediate * 4) as u64)?,
            act: be.alloc((rows * d.intermediate * 4) as u64)?,
            logits: be.alloc(if last { (rows * d.vocab * 4) as u64 } else { 16 }).context("logits buffer")?,
            tokens: be.alloc(((max_ctx + 2) * 4) as u64)?,
        };
        if !pending.is_empty() {
            be.compile(&pending)?;
        }
        let prefill = stage_plan(&staged, Phase::Prefill, first, last);
        let decode = stage_plan(&staged, Phase::Decode, first, last);
        Ok(Dense {
            be,
            m: Model { spec: staged, max_ctx, slots, first, last, embed, layers, final_norm, head, scratch, weight_bytes, prefill, decode, msl },
            _mapped: checkpoint,
            encode_secs: 0.0,
            encoded_steps: 0,
        })
    }

    pub fn hidden(&self) -> usize {
        self.m.spec.dims.hidden
    }

    pub fn stage_forward(&mut self, slot: usize, pos0: usize, input: StageInput<'_>, decode: bool, sample: bool) -> Result<StageOutput> {
        let Self { be, m, .. } = self;
        ensure!(slot < m.slots, "slot {slot} out of {}", m.slots);
        let hidden = m.spec.dims.hidden;
        let n = match &input {
            StageInput::Tokens(t) => {
                ensure!(m.first, "this stage has no embedding, send hidden rows");
                t.len()
            }
            StageInput::Hidden(h) => {
                ensure!(!m.first, "this stage owns the embedding, send token ids");
                ensure!(!h.is_empty() && h.len() % hidden == 0, "hidden state of {} floats", h.len());
                h.len() / hidden
            }
        };
        ensure!(n >= 1 && pos0 + n <= m.max_ctx, "{n} rows at position {pos0} exceed max_ctx {}", m.max_ctx);
        let chunk = PREFILL_CHUNK;
        let plan = if decode { &m.decode } else { &m.prefill };
        let mut carried = Vec::new();
        let mut token = 0;
        let mut c0 = 0;
        while c0 < n {
            let rows = chunk.min(n - c0);
            let last_chunk = c0 + rows == n;
            match &input {
                StageInput::Tokens(t) => be.upload(&m.scratch.tokens, ((pos0 + c0) * 4) as u64, &words(&t[c0..c0 + rows])),
                StageInput::Hidden(h) => be.upload(&m.scratch.x, 0, &floats(&h[c0 * hidden..(c0 + rows) * hidden])),
            }
            let sampled = m.last && sample && last_chunk;
            let head = if sampled { rows - 1..rows } else { 0..0 };
            let exec = Exec { be: RefCell::new(&mut *be), m };
            crate::executor::run_plan(&exec, plan, &Step { slot, pos0: pos0 + c0, rows, head }, &mut |_| Ok(()))?;
            if sampled {
                Self::argmax(be, m, Sampling::GREEDY, 0, m.max_ctx + 1)?;
            }
            be.submit()?;
            if sampled {
                let bytes = be.download(&m.scratch.tokens, ((m.max_ctx + 1) * 4) as u64, 4)?;
                token = u32::from_le_bytes(bytes[..4].try_into().expect("4 bytes"));
            } else if !m.last {
                let bytes = be.download(&m.scratch.x, 0, (rows * hidden * 4) as u64)?;
                carried.extend(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes"))));
            }
            c0 += rows;
        }
        Ok(if m.last { StageOutput::Token(token) } else { StageOutput::Hidden(carried) })
    }

    pub fn park(&self, slot: usize, positions: usize) -> Result<Vec<Vec<u8>>> {
        let m = &self.m;
        ensure!(slot < m.slots && positions <= m.max_ctx, "cannot park slot {slot} with {positions} positions");
        let a = &m.spec.attention;
        let mut out = Vec::new();
        for l in &m.layers {
            for cache in [&l.k_cache[slot], &l.v_cache[slot]] {
                let mut kept = Vec::with_capacity(a.kv_heads * positions * a.head_dim * 4);
                for h in 0..a.kv_heads {
                    kept.extend(self.be.download(cache, (h * m.max_ctx * a.head_dim * 4) as u64, (positions * a.head_dim * 4) as u64)?);
                }
                out.push(kept);
            }
        }
        Ok(out)
    }

    pub fn resume(&mut self, slot: usize, positions: usize, parked: &[Vec<u8>]) -> Result<()> {
        let m = &self.m;
        ensure!(slot < m.slots && parked.len() == 2 * m.layers.len(), "parked state does not fit this model");
        let a = &m.spec.attention;
        let per_head = positions * a.head_dim * 4;
        for (i, l) in m.layers.iter().enumerate() {
            for (j, cache) in [&l.k_cache[slot], &l.v_cache[slot]].into_iter().enumerate() {
                let kept = &parked[2 * i + j];
                ensure!(kept.len() == a.kv_heads * per_head, "parked cache has {} bytes", kept.len());
                for h in 0..a.kv_heads {
                    self.be.upload(cache, (h * m.max_ctx * a.head_dim * 4) as u64, &kept[h * per_head..(h + 1) * per_head]);
                }
            }
        }
        Ok(())
    }

    pub fn stage_role(&self) -> (bool, bool) {
        (self.m.first, self.m.last)
    }

    pub fn description(&self) -> String {
        self.be.description()
    }

    pub fn spec(&self) -> &Spec {
        &self.m.spec
    }

    pub fn max_ctx(&self) -> usize {
        self.m.max_ctx
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.be
    }

    pub fn backend(&self) -> &B {
        &self.be
    }

    pub fn encode_us_per_step(&self) -> f64 {
        self.encode_secs * 1e6 / self.encoded_steps.max(1) as f64
    }

    pub fn weight_bytes(&self) -> u64 {
        self.m.weight_bytes
    }

    fn argmax(be: &mut B, m: &Model<B>, sampling: Sampling, step: usize, slot: usize) -> Result<()> {
        let inv = sampling.inverse_temperature().to_bits();
        be.dispatch("argmax", &[&m.scratch.logits, &m.scratch.tokens], [0, inv, sampling.seed, step as u32, slot as u32, 0, 0, 0], [1, 1, 1])
    }

    fn run(be: &mut B, m: &Model<B>, plan: &Plan, slot: usize, pos0: usize, rows: usize, head: Range<usize>) -> Result<()> {
        let exec = Exec { be: RefCell::new(be), m };
        crate::executor::run_plan(&exec, plan, &Step { slot, pos0, rows, head }, &mut |_| Ok(()))
    }

    fn prefill(&mut self, prompt: &[u32], all_logits: bool, sampling: Sampling) -> Result<Vec<f32>> {
        let Self { be, m, .. } = self;
        let vocab = m.spec.dims.vocab;
        be.upload(&m.scratch.tokens, 0, &words(prompt));
        let mut logits = Vec::new();
        let n = prompt.len();
        let mut c0 = 0;
        let chunk = PREFILL_CHUNK;
        while c0 < n {
            let rows = chunk.min(n - c0);
            let last = c0 + rows == n;
            let head = if all_logits {
                0..rows
            } else if last {
                rows - 1..rows
            } else {
                0..0
            };
            Self::run(be, m, &m.prefill, 0, c0, rows, head)?;
            if all_logits {
                be.submit()?;
                let bytes = be.download(&m.scratch.logits, 0, (rows * vocab * 4) as u64)?;
                logits.extend(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes"))));
            } else {
                if last {
                    Self::argmax(be, m, sampling, 0, n)?;
                }
                if !m.msl || last || (c0 + 1) % METAL_PREFILL_STEPS_PER_SUBMIT == 0 {
                    be.submit()?;
                }
            }
            c0 += rows;
        }
        Ok(logits)
    }

    fn decode_step(be: &mut B, m: &Model<B>, pos: usize, sampling: Sampling) -> Result<()> {
        be.replay_begin(0)?;
        Self::run(be, m, &m.decode, 0, pos, 1, 0..1)?;
        Self::argmax(be, m, sampling, pos, pos + 1)?;
        be.replay_end()
    }

    pub fn prompt_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty() && tokens.len() <= self.m.max_ctx, "prompt is empty or longer than max_ctx");
        self.prefill(tokens, true, Sampling::GREEDY)
    }

    pub fn generate(&mut self, prompt: &[u32], new_tokens: usize, sampling: Sampling) -> Result<Generation> {
        self.generate_with(prompt, new_tokens, sampling, &[], false, &mut |_| true)
    }

    pub fn generate_with(&mut self, prompt: &[u32], new_tokens: usize, sampling: Sampling, stop: &[u32], _chunked: bool, on_tokens: &mut dyn FnMut(&[u32]) -> bool) -> Result<Generation> {
        ensure!(!prompt.is_empty() && new_tokens > 0, "empty prompt or nothing to generate");
        ensure!(prompt.len() + new_tokens <= self.m.max_ctx, "prompt plus generation exceeds max_ctx");
        let n = prompt.len();
        let started = Instant::now();
        self.prefill(prompt, false, sampling)?;
        let mut tokens = self.read_tokens(n, 1)?;
        let prefill_secs = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let mut shown = 0;
        if self.be.pipeline_depth() > 0 {
            return self.generate_pipelined(n, new_tokens, sampling, stop, tokens, on_tokens, prefill_secs, started);
        }
        loop {
            let (kept, stopped) = crate::runtime::cut_at_stop(&tokens, stop);
            let mut wanted = true;
            if kept > shown {
                wanted = on_tokens(&tokens[shown..kept]);
                shown = kept;
            }
            if stopped || !wanted || tokens.len() >= new_tokens {
                tokens.truncate(kept);
                break;
            }
            let steps = DECODE_STEPS_PER_SUBMIT.min(new_tokens - tokens.len());
            let base = n + tokens.len() - 1;
            let Self { be, m, .. } = self;
            let t = Instant::now();
            for k in 0..steps {
                Self::decode_step(be, m, base + k, sampling)?;
            }
            self.encode_secs += t.elapsed().as_secs_f64();
            self.encoded_steps += steps as u64;
            self.be.submit()?;
            let fresh = self.read_tokens(n + tokens.len(), steps)?;
            tokens.extend(fresh);
        }
        let decode_secs = started.elapsed().as_secs_f64();
        Ok(Generation { tokens, prefill_secs, decode_secs, peak_device_bytes: self.m.weight_bytes })
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_pipelined(
        &mut self,
        n: usize,
        new_tokens: usize,
        sampling: Sampling,
        stop: &[u32],
        mut tokens: Vec<u32>,
        on_tokens: &mut dyn FnMut(&[u32]) -> bool,
        prefill_secs: f64,
        started: Instant,
    ) -> Result<Generation> {
        let depth = self.be.pipeline_depth();
        let steps = new_tokens - 1;
        let (mut issued, mut done, mut shown) = (0, 0, 0);
        loop {
            let (kept, stopped) = crate::runtime::cut_at_stop(&tokens, stop);
            let mut wanted = true;
            if kept > shown {
                wanted = on_tokens(&tokens[shown..kept]);
                shown = kept;
            }
            if stopped || !wanted || tokens.len() >= new_tokens {
                tokens.truncate(kept);
                break;
            }
            let Self { be, m, .. } = self;
            while issued < steps && issued - done <= depth {
                let t = Instant::now();
                Self::decode_step(be, m, n + issued, sampling)?;
                be.submit_async()?;
                self.encode_secs += t.elapsed().as_secs_f64();
                self.encoded_steps += 1;
                issued += 1;
            }
            self.be.wait_one()?;
            done += 1;
            let fresh = self.read_tokens(n + done, 1)?;
            tokens.extend(fresh);
        }
        self.be.submit()?;
        let decode_secs = started.elapsed().as_secs_f64();
        Ok(Generation { tokens, prefill_secs, decode_secs, peak_device_bytes: self.m.weight_bytes })
    }

    fn read_tokens(&mut self, at: usize, count: usize) -> Result<Vec<u32>> {
        let bytes = self.be.download(&self.m.scratch.tokens, at as u64 * 4, count as u64 * 4)?;
        Ok(bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes"))).collect())
    }
}
