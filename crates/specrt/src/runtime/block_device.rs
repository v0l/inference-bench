use super::block_draft::{BlockDrafter, BlockPlan, BlockTarget, Drafted, TapWindow, verify_joint};
use super::exec::Run;
use super::step::{DecodeRow, Stepper};
use super::{DeviceLayer, DeviceMatrix, DeviceMixer, GemmOut, Runtime, Sampling, SpecRow, cfg, grid};
use crate::plan::Op;
use crate::spec::Spec;
use crate::weights::{Checkpoint, Matrix};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, CudaView, LaunchConfig};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dims {
    pub n: usize,
    pub window: usize,
    pub peers: usize,
    pub hidden: usize,
    pub taps: usize,
    pub streams: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub q_rank: usize,
    pub o_groups: usize,
    pub o_rank: usize,
    pub vocab: usize,
    pub rank: usize,
    pub layers: usize,
}

impl Dims {
    pub fn new(spec: &Spec, plan: &BlockPlan) -> Result<Dims> {
        let param = |k: &str| -> Result<usize> { Ok(*spec.attention.params.get(k).with_context(|| format!("the spec has no attention param {k}"))? as usize) };
        let hyper = spec.hyper.as_ref().context("a block drafter needs [hyper]")?;
        Ok(Dims {
            n: plan.block,
            window: plan.window,
            peers: plan.window + plan.block,
            hidden: spec.dims.hidden,
            taps: plan.targets.len(),
            streams: hyper.streams,
            heads: spec.attention.heads,
            head_dim: spec.attention.head_dim,
            q_rank: param("q_lora_rank")?,
            o_groups: param("o_groups")?,
            o_rank: param("o_lora_rank")?,
            vocab: spec.dims.vocab,
            rank: plan.markov_rank,
            layers: plan.layers,
        })
    }
}

pub fn float_table(d: &Dims) -> Vec<(&'static str, usize)> {
    vec![
        ("joined", d.window * d.taps * d.hidden),
        ("main_x", d.window * d.hidden),
        ("xn", d.n * d.hidden),
        ("q_a", d.n * d.q_rank),
        ("q", d.n * d.heads * d.head_dim),
        ("peers", d.peers * d.head_dim),
        ("o_heads", d.n * d.heads * d.head_dim),
        ("o_a", d.n * d.o_groups * d.o_rank),
        ("logits", d.n * d.vocab),
        ("conf", d.n),
    ]
}

pub fn int_table(d: &Dims) -> Vec<(&'static str, usize)> {
    vec![("ids", d.n), ("prev", d.n + 1), ("pos_q", 1), ("pos_kv", 1), ("hist", 1), ("count", 1)]
}

pub fn stage_names(layers: usize) -> Vec<String> {
    let mut out = vec!["main_x".to_string(), "streams0".to_string()];
    for s in 0..layers {
        for part in ["streams_in", "mix_attn", "x_attn", "q", "peers", "attn", "y", "x_post", "streams_attn", "mix_ffn", "x_ffn", "ffn_y", "streams"] {
            out.push(format!("l{s}.{part}"));
        }
    }
    out.extend(["hidden", "base_logits", "logits", "confidence"].map(String::from));
    out
}

struct DeviceBlockLayer {
    layer: DeviceLayer,
    attn: BTreeMap<String, CudaSlice<f32>>,
}

struct DrafterMoe {
    spec: crate::spec::Moe,
    buffers: super::moe::MoeBuffers,
    kernels: HashMap<&'static str, CudaFunction>,
}

impl DrafterMoe {
    fn load(rt: &Runtime, rows: usize) -> Result<Option<DrafterMoe>> {
        let Some(own) = rt.spec.drafter_spec() else { return Ok(None) };
        let module = crate::codegen::Module::drafter_experts(&own, &rt.target)?;
        let options = &rt.spec.runtime;
        let dir = options.cache_dir.clone().unwrap_or_else(crate::jit::default_cache_dir);
        let jit = crate::jit::Jit::new(rt.ctx.clone(), dir)?
            .with_limits(options.cache_max_bytes.unwrap_or(crate::jit::DEFAULT_CACHE_MAX_BYTES), options.compile_jobs.unwrap_or(crate::jit::default_compile_jobs()));
        let loaded = jit.load(&module)?;
        let mut kernels = HashMap::new();
        for &name in &module.kernels {
            let f = loaded.function(name)?;
            if let Some(&bytes) = module.smem.get(name) {
                crate::jit::set_smem(&f, bytes)?;
            }
            kernels.insert(name, f);
        }
        let buffers = super::moe::MoeBuffers::new(&rt.stream, rows, &own, false, false, false)?;
        let spec = own.moe.context("the drafter has no [moe]")?;
        tracing::info!(experts = spec.experts, active = spec.top_k(), "block drafter experts");
        Ok(Some(DrafterMoe { spec, buffers, kernels }))
    }

    fn unit(&self) -> super::moe::MoeUnit<'_> {
        super::moe::MoeUnit { moe: &self.spec, buffers: &self.buffers, kernels: &self.kernels }
    }
}

pub(super) struct BlockState {
    pub plan: BlockPlan,
    pub dims: Dims,
    pub k: usize,
    layers: Vec<DeviceBlockLayer>,
    main_proj: CudaSlice<f32>,
    main_norm: CudaSlice<f32>,
    final_norm: CudaSlice<f32>,
    markov_embed: CudaSlice<f32>,
    markov_head: CudaSlice<f32>,
    confidence: CudaSlice<f32>,
    moe: Option<DrafterMoe>,
    f: BTreeMap<&'static str, CudaSlice<f32>>,
    i: BTreeMap<&'static str, CudaSlice<i32>>,
    threads: BTreeMap<String, u32>,
    dump: RefCell<Option<Vec<(String, Vec<f32>)>>>,
}

impl BlockState {
    pub(super) fn load(rt: &Runtime, ck: &Checkpoint) -> Result<BlockState> {
        let spec = &rt.spec;
        let (m, _) = spec.block_drafter().context("the spec has no block drafter")?;
        let plan = BlockPlan::from_spec(spec).context("the spec has no block plan")?;
        let dims = Dims::new(spec, &plan)?;
        let w = ck.block_draft(spec)?;
        let stream = &rt.stream;
        let up = |v: &[f32]| stream.clone_htod(v);
        let mut layers = Vec::new();
        for (s, l) in w.layers.iter().enumerate() {
            let global = spec.layers.count + s;
            let placeholder = || DeviceMatrix::upload(stream, &Matrix::Bf16(Cow::Owned(vec![0u16; 8])));
            let layer = DeviceLayer {
                ln1: up(&l.ln1)?,
                ln2: up(&l.ln2)?,
                ln_pre_mlp: None,
                ln_post_mlp: None,
                mixer: DeviceMixer::None,
                gate_up: placeholder()?,
                down: placeholder()?,
                moe: l.moe.as_ref().map(|m| super::moe::DeviceMoe::upload(stream, m, global, None)).transpose()?,
                hyper: l.hyper.iter().map(|v| up(v)).collect::<Result<_, _>>()?,
                gated: Vec::new(),
                prelude: None,
                prelude_stored: Default::default(),
                prelude_host: Vec::new(),
                prelude_ints: Default::default(),
                ple: super::PleWeights::new(),
                ple_at: -1,
                residual: Vec::new(),
                latent: None,
                global,
            };
            let attn = l.extra.iter().map(|(n, v)| Ok((n.clone(), up(v)?))).collect::<Result<BTreeMap<_, _>>>()?;
            layers.push(DeviceBlockLayer { layer, attn });
        }
        let f = float_table(&dims).into_iter().map(|(n, len)| Ok((n, stream.alloc_zeros::<f32>(len.max(1))?))).collect::<Result<BTreeMap<_, _>>>()?;
        let i = int_table(&dims).into_iter().map(|(n, len)| Ok((n, stream.alloc_zeros::<i32>(len.max(1))?))).collect::<Result<BTreeMap<_, _>>>()?;
        let symbols = crate::codegen::block_draft_symbols(spec, rt.kv_planes, rt.max_ctx);
        let mut threads = BTreeMap::new();
        for k in crate::codegen::block_draft_kernels(spec, rt.kv_planes, rt.max_ctx, &rt.target)? {
            threads.insert(k.name.to_string(), k.threads);
        }
        let registry = crate::kir_kernel::Registry::active();
        for name in ["v4_q_rope", "v4_o_rope"] {
            let k = registry.get(name).with_context(|| format!("no kernel description provides {name}"))?.build(&rt.target, &symbols).map_err(anyhow::Error::msg)?;
            threads.insert(name.to_string(), k.threads);
        }
        stream.synchronize()?;
        let moe = DrafterMoe::load(rt, dims.n)?;
        Ok(BlockState {
            moe,
            k: m.draft_tokens,
            plan,
            dims,
            layers,
            main_proj: up(&w.main_proj)?,
            main_norm: up(&w.main_norm)?,
            final_norm: up(&w.final_norm)?,
            markov_embed: up(&w.markov_embed)?,
            markov_head: up(&w.markov_head)?,
            confidence: up(&w.confidence)?,
            f,
            i,
            threads,
            dump: RefCell::new(None),
        })
    }
}

impl Runtime {
    pub fn has_block_drafter(&self) -> bool {
        self.block.is_some()
    }

    pub fn block_draft_tokens(&self) -> Option<usize> {
        self.block.as_ref().map(|b| b.k)
    }

    pub fn set_block_dump(&self, on: bool) {
        if let Some(b) = &self.block {
            *b.dump.borrow_mut() = on.then(Vec::new);
        }
    }

    pub fn take_block_dump(&self) -> Vec<(String, Vec<f32>)> {
        self.block.as_ref().and_then(|b| b.dump.borrow_mut().take()).unwrap_or_default()
    }

    pub fn tap_row_host(&self, slot: usize, pos: usize, tap: usize) -> Result<Vec<f32>> {
        let b = self.block.as_ref().context("no block drafter")?;
        let at = b.plan.ring_cell(slot, pos, tap);
        Ok(self.stream.clone_dtoh(&self.tap.slice(at..at + b.plan.hidden))?)
    }

    pub fn write_tap_window(&mut self, slot: usize, first: usize, window: &TapWindow) -> Result<()> {
        let plan = self.block.as_ref().context("no block drafter")?.plan.clone();
        ensure!(slot < self.slots, "slot {slot} out of {}", self.slots);
        for (i, row) in window.iter().enumerate() {
            ensure!(row.len() == plan.targets.len(), "a tap row holds {} taps, expected {}", row.len(), plan.targets.len());
            for (t, values) in row.iter().enumerate() {
                ensure!(values.len() == plan.hidden, "a tap holds {} values, expected {}", values.len(), plan.hidden);
                let at = plan.ring_cell(slot, first + i, t);
                self.stream.memcpy_htod(values, &mut self.tap.slice_mut(at..at + plan.hidden))?;
            }
        }
        self.stream.synchronize()?;
        Ok(())
    }

    fn block_of(&self) -> &BlockState {
        self.block.as_ref().expect("a block drafter")
    }

    fn dump_stage(&self, name: &str, buf: &CudaSlice<f32>, from: usize, len: usize) -> Result<()> {
        let b = self.block_of();
        let mut d = b.dump.borrow_mut();
        if let Some(v) = d.as_mut() {
            v.push((name.to_string(), self.stream.clone_dtoh(&buf.slice(from..from + len))?));
        }
        Ok(())
    }

    fn block_cfg(&self, name: &str, gx: usize, gy: usize) -> LaunchConfig {
        LaunchConfig { grid_dim: (gx as u32, gy as u32, 1), block_dim: (self.block_of().threads[name], 1, 1), shared_mem_bytes: 0 }
    }

    fn block_matvec(&self, name: &str, x: &CudaView<f32>, w: &CudaSlice<f32>, y: &CudaView<f32>, groups: usize, rows: usize) -> Result<()> {
        let mut b = self.launcher(self.kernel(name));
        b.arg(x).arg(w).arg(y);
        unsafe { b.launch(self.block_cfg(name, groups, rows)) }?;
        Ok(())
    }

    fn block_segnorm(&self, name: &str, x: &CudaView<f32>, w: &CudaSlice<f32>, out: &CudaView<f32>, rows: usize) -> Result<()> {
        let mut b = self.launcher(self.kernel(name));
        b.arg(x).arg(w).arg(out);
        unsafe { b.launch(self.block_cfg(name, rows, 1)) }?;
        Ok(())
    }

    fn block_rope(&self, name: &str, x: &CudaView<f32>, pos: &CudaSlice<i32>, layer: i32, groups: usize, rows: usize) -> Result<()> {
        let (pos_step, row_step) = (0i32, 1i32);
        let mut b = self.launcher(self.kernel(name));
        b.arg(x).arg(pos).arg(&layer).arg(&pos_step).arg(&row_step);
        unsafe { b.launch(self.block_cfg(name, groups, rows)) }?;
        Ok(())
    }

    fn block_in(&self, slot: usize, first: i32) -> Result<()> {
        let b = self.block_of();
        let d = &b.dims;
        let (joined, main_x) = (b.f["joined"].as_view(), b.f["main_x"].as_view());
        let slot_i = slot as i32;
        let mut g = self.launcher(self.kernel("block_gather"));
        g.arg(&self.tap).arg(&joined).arg(&first).arg(&slot_i);
        unsafe { g.launch(self.block_cfg("block_gather", 1, d.window)) }?;
        self.block_matvec("block_main_proj", &joined, &b.main_proj, &main_x, 1, d.window)?;
        self.block_segnorm("block_main_norm", &main_x, &b.main_norm, &main_x, d.window)?;
        let mut e = self.launcher(self.kernel("embed"));
        e.arg(&self.embed).arg(&b.i["ids"]).arg(&self.pre.x);
        unsafe { e.launch(LaunchConfig { grid_dim: (grid(d.hidden, 256), d.n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }

    fn rope_layer(&self, s: usize) -> i32 {
        let main = (0..self.spec.layers.count).filter(|&i| self.spec.block(i).is_attention()).count();
        (main + s) as i32
    }

    fn block_q(&self, s: usize) -> Result<()> {
        let b = self.block_of();
        let d = &b.dims;
        let w = &b.layers[s].attn;
        let (xn, q_a, q) = (b.f["xn"].as_view(), b.f["q_a"].as_view(), b.f["q"].as_view());
        self.block_matvec("block_q_a", &xn, &w["q_a_proj"], &q_a, 1, d.n)?;
        self.block_segnorm("block_q_a_norm", &q_a, &w["q_a_norm"], &q_a, d.n)?;
        self.block_matvec("block_q_b", &q_a, &w["q_b_proj"], &q, d.heads, d.n)?;
        self.block_rope("v4_q_rope", &q, &b.i["pos_q"], self.rope_layer(s), d.heads, d.n)?;
        self.dump_stage(&format!("l{s}.q"), &b.f["q"], 0, d.n * d.heads * d.head_dim)
    }

    fn block_kv(&self, s: usize, skip: usize) -> Result<()> {
        let b = self.block_of();
        let d = &b.dims;
        let w = &b.layers[s].attn;
        let (main_x, xn) = (b.f["main_x"].as_view(), b.f["xn"].as_view());
        let peers = b.f["peers"].as_view();
        let (window_rows, block_rows) = (b.f["peers"].slice(..d.window * d.head_dim), b.f["peers"].slice(d.window * d.head_dim..));
        self.block_matvec("block_kv_proj", &main_x, &w["kv_proj"], &window_rows, 1, d.window)?;
        self.block_matvec("block_kv_proj", &xn, &w["kv_proj"], &block_rows, 1, d.n)?;
        self.block_segnorm("block_kv_norm", &peers, &w["kv_norm"], &peers, d.peers)?;
        self.block_rope("block_kv_rope", &peers, &b.i["pos_kv"], self.rope_layer(s), 1, d.peers)?;
        self.dump_stage(&format!("l{s}.peers"), &b.f["peers"], skip * d.head_dim, (d.peers - skip) * d.head_dim)
    }

    fn block_out(&self, s: usize, skip: usize) -> Result<()> {
        let b = self.block_of();
        let d = &b.dims;
        let w = &b.layers[s].attn;
        let (q, o_heads, o_a, y) = (b.f["q"].as_view(), b.f["o_heads"].as_view(), b.f["o_a"].as_view(), self.pre.x.as_view());
        let (layer, pages, pos_step, row_step) = (0i32, self.pages as i32, 0i32, 1i32);
        let (window, skip_i) = (d.window as i32, skip as i32);
        let scale = (d.head_dim as f32).powf(-0.5);
        let mut a = self.launcher(self.kernel("v41_block_attn"));
        a.arg(&q).arg(&self.buf.caches[0]).arg(&self.buf.caches[0]).arg(&self.buf.block_table).arg(&b.i["pos_q"]).arg(&self.buf.zero_slots).arg(&o_heads);
        a.arg(&layer).arg(&pages).arg(&pos_step).arg(&row_step).arg(&w["sinks"]).arg(&window).arg(&scale).arg(&b.f["peers"]).arg(&skip_i);
        unsafe { a.launch(self.block_cfg("v41_block_attn", d.heads, d.n)) }?;
        self.dump_stage(&format!("l{s}.attn"), &b.f["o_heads"], 0, d.n * d.heads * d.head_dim)?;
        self.block_rope("v4_o_rope", &o_heads, &b.i["pos_q"], self.rope_layer(s), d.heads, d.n)?;
        self.block_matvec("block_o_a", &o_heads, &w["o_a_proj"], &o_a, d.o_groups, d.n)?;
        let before = if b.dump.borrow().is_some() { Some(self.stream.clone_dtoh(&self.pre.x.slice(..d.n * d.hidden))?) } else { None };
        self.block_matvec("block_o_b", &o_a, &w["o_b_proj"], &y, 1, d.n)?;
        if let Some(before) = before {
            let after = self.stream.clone_dtoh(&self.pre.x.slice(..d.n * d.hidden))?;
            let delta = after.iter().zip(&before).map(|(a, b)| a - b).collect();
            b.dump.borrow_mut().as_mut().expect("dump on").push((format!("l{s}.y"), delta));
        }
        Ok(())
    }

    fn block_head(&self) -> Result<()> {
        let b = self.block_of();
        let d = &b.dims;
        self.dump_stage("hidden", &self.pre.x, 0, d.n * d.hidden)?;
        self.rms_split(&self.pre.x.as_view(), &b.final_norm, &self.pre.xn_planes, d.n)?;
        self.tc("lm_head", &self.lm_head, None, self.pre.xn_planes.rows(0, d.n, d.hidden), GemmOut::F32(&b.f["logits"]), d.vocab, d.n)?;
        self.dump_stage("base_logits", &b.f["logits"], 0, d.n * d.vocab)?;
        let stride = 1i32;
        let gx = grid(d.vocab, 128).min(256) as usize;
        for r in 0..d.n {
            let row = b.f["logits"].slice(r * d.vocab..(r + 1) * d.vocab);
            let (prev, next) = (b.i["prev"].slice(r..r + 1), b.i["prev"].slice(r + 1..r + 2));
            let mut m = self.launcher(self.kernel("markov_bias"));
            m.arg(&row).arg(&prev).arg(&self.block_of().markov_embed).arg(&b.markov_head);
            unsafe { m.launch(self.block_cfg("markov_bias", gx, 1)) }?;
            let mut a = self.launcher(self.kernel("argmax_rows"));
            a.arg(&row).arg(&next).arg(&b.i["hist"]).arg(&b.i["count"]).arg(&stride);
            unsafe { a.launch(cfg(1, 1024)) }?;
        }
        self.dump_stage("logits", &b.f["logits"], 0, d.n * d.vocab)?;
        let (x, prev) = (self.pre.x.as_view(), b.i["prev"].slice(..d.n));
        let mut c = self.launcher(self.kernel("confidence_head"));
        c.arg(&x).arg(&prev).arg(&b.markov_embed).arg(&b.confidence).arg(&b.f["conf"]);
        unsafe { c.launch(self.block_cfg("confidence_head", 1, d.n)) }?;
        self.dump_stage("confidence", &b.f["conf"], 0, d.n)
    }

    pub fn block_draft_resident(&self, slot: usize, pos: usize, token: u32) -> Result<Drafted> {
        let b = self.block.as_ref().context("the spec has no block drafter or it is off")?;
        let d = &b.dims;
        ensure!(slot < self.slots && token as usize <= d.vocab, "block draft row out of range");
        let live = (pos + 1).min(d.window);
        let skip = d.window - live;
        let first = pos as i64 + 1 - d.window as i64;
        let mut ids = vec![b.plan.noise_token as i32; d.n];
        ids[0] = token as i32;
        self.up_i32(&ids, &b.i["ids"])?;
        self.up_i32(&[token as i32], &b.i["prev"].slice(..1))?;
        self.up_i32(&[pos as i32 + 1], &b.i["pos_q"])?;
        self.up_i32(&[first as i32], &b.i["pos_kv"])?;
        let ops = &self.plans.decode.block_draft;
        let expand = ops.iter().position(|o| *o == Op::HyperExpand).context("the block draft plan has no hyper expand")?;
        let mean = ops.iter().position(|o| *o == Op::HyperMean).context("the block draft plan has no hyper mean")?;
        let run = Run { n: d.n, tokens: &b.i["ids"], logits: &b.f["logits"], rows: 0..d.n, bb: None, start: None, qlen: 1, mtp: None };
        for op in &ops[..=expand] {
            match op {
                Op::BlockIn => {
                    self.block_in(slot, first as i32)?;
                    self.dump_stage("main_x", &b.f["main_x"], skip * d.hidden, live * d.hidden)?;
                }
                other => self.run_one(other, None, &run)?,
            }
        }
        self.dump_stage("streams0", &self.pre.streams, 0, d.n * d.streams * d.hidden)?;
        for (s, l) in b.layers.iter().enumerate() {
            let mut posts = 0;
            for op in &ops[expand + 1..mean] {
                match op {
                    Op::Norm { which, into: _ } => {
                        let w = self.norm_weight(*which, Some(&l.layer));
                        self.rmsnorm_rows(&self.pre.x, w, &b.f["xn"], d.n)?;
                    }
                    Op::BlockQ => self.block_q(s)?,
                    Op::BlockKv => self.block_kv(s, skip)?,
                    Op::BlockOut => {
                        self.block_out(s, skip)?;
                        self.dump_stage(&format!("l{s}.x_post"), &self.pre.x, 0, d.n * d.hidden)?;
                    }
                    Op::MoeCombine => {
                        let before = if b.dump.borrow().is_some() { Some(self.stream.clone_dtoh(&self.pre.x.slice(..d.n * d.hidden))?) } else { None };
                        match &b.moe {
                            Some(own) => self.moe_combine_in(own.unit(), &self.pre.x, d.n)?,
                            None => self.run_one(op, Some(&l.layer), &run)?,
                        }
                        if let Some(before) = before {
                            let after = self.stream.clone_dtoh(&self.pre.x.slice(..d.n * d.hidden))?;
                            let delta = after.iter().zip(&before).map(|(a, b)| a - b).collect();
                            b.dump.borrow_mut().as_mut().expect("dump on").push((format!("l{s}.ffn_y"), delta));
                        }
                    }
                    Op::MoeRoute if b.moe.is_some() => {
                        let own = b.moe.as_ref().expect("the drafter's experts");
                        self.moe_route_in(own.unit(), &l.layer, &self.pre.x, &b.i["ids"], d.n)?;
                    }
                    Op::MoeExperts if b.moe.is_some() => {
                        let own = b.moe.as_ref().expect("the drafter's experts");
                        self.moe_experts_in(own.unit(), &l.layer, d.n)?;
                    }
                    other => {
                        self.run_one(other, Some(&l.layer), &run)?;
                        match other {
                            Op::HyperPre { site } => {
                                let name = if *site == 0 { "attn" } else { "ffn" };
                                if *site == 0 {
                                    self.dump_stage(&format!("l{s}.streams_in"), &self.pre.streams, 0, d.n * d.streams * d.hidden)?;
                                }
                                self.dump_stage(&format!("l{s}.mix_{name}"), &self.pre.hyper_mix, 0, d.n * (2 + d.streams) * d.streams)?;
                                self.dump_stage(&format!("l{s}.x_{name}"), &self.pre.x, 0, d.n * d.hidden)?;
                            }
                            Op::HyperPost => {
                                posts += 1;
                                let name = if posts == 1 { "streams_attn" } else { "streams" };
                                self.dump_stage(&format!("l{s}.{name}"), &self.pre.streams, 0, d.n * d.streams * d.hidden)?;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        for op in &ops[mean..] {
            match op {
                Op::BlockHead => self.block_head()?,
                other => self.run_one(other, None, &run)?,
            }
        }
        let prev = self.stream.clone_dtoh(&b.i["prev"].slice(..d.n + 1))?;
        let confidence = self.stream.clone_dtoh(&b.f["conf"].slice(..d.n))?;
        Ok(Drafted { tokens: prev[1..].iter().map(|&t| t as u32).collect(), confidence })
    }

    pub fn block_verify(&mut self, st: &mut Stepper, row: &SpecRow, drafts: &[u32]) -> Result<Vec<u32>> {
        ensure!(self.block.is_some(), "the spec has no block drafter or it is off");
        let mut joint = GpuBlock { rt: self, st, max_accept: row.max_accept.min(drafts.len()) };
        super::block_draft::accept_block(&mut joint, row.slot, row.pos, row.token, drafts, row.max_accept)
    }

    pub fn block_speculate(&mut self, st: &mut Stepper, row: &SpecRow, k: usize) -> Result<Vec<u32>> {
        ensure!(self.block.is_some(), "the spec has no block drafter or it is off");
        ensure!(row.pos >= 1, "a block draft needs a computed token before it");
        if row.sampling.temperature > 0.0 {
            let step = DecodeRow { slot: row.slot, token: row.token, pos: row.pos, sampling: row.sampling, step: row.step };
            return self.decode(st, &[step]);
        }
        let mut joint = GpuBlock { rt: self, st, max_accept: row.max_accept.min(k) };
        verify_joint(&mut joint, row.slot, row.pos, row.token, k, row.max_accept)
    }
}

pub struct DeviceBlockDrafter<'a> {
    pub rt: &'a mut Runtime,
}

impl BlockDrafter for DeviceBlockDrafter<'_> {
    fn draft(&mut self, slot: usize, taps: &TapWindow, pos: usize, token: u32) -> Result<Drafted> {
        if !taps.is_empty() {
            self.rt.write_tap_window(slot, pos + 1 - taps.len(), taps)?;
        }
        self.rt.block_draft_resident(slot, pos, token)
    }
}

struct GpuBlock<'a> {
    rt: &'a mut Runtime,
    st: &'a mut Stepper,
    max_accept: usize,
}

impl BlockDrafter for GpuBlock<'_> {
    fn draft(&mut self, slot: usize, taps: &TapWindow, pos: usize, token: u32) -> Result<Drafted> {
        if !taps.is_empty() {
            self.rt.write_tap_window(slot, pos + 1 - taps.len(), taps)?;
        }
        self.rt.block_draft_resident(slot, pos, token)
    }
}

impl BlockTarget for GpuBlock<'_> {
    fn tap_window(&mut self, _slot: usize, _pos: usize) -> Result<TapWindow> {
        Ok(Vec::new())
    }

    fn greedy_after(&mut self, slot: usize, pos: usize, token: u32, drafts: &[u32]) -> Result<Vec<u32>> {
        let k = drafts.len();
        let mut out = Vec::with_capacity(k + 1);
        let mut current = token;
        for j in 0..=k {
            let row = DecodeRow { slot, token: current, pos: pos + j, sampling: Sampling::GREEDY, step: 0 };
            let produced = self.rt.decode(self.st, &[row])?[0];
            out.push(produced);
            if j < k && j < self.max_accept && produced == drafts[j] {
                current = produced;
                continue;
            }
            break;
        }
        out.resize(k + 1, u32::MAX);
        Ok(out)
    }

    fn commit(&mut self, _slot: usize, _pos: usize, _token: u32, _emitted: &[u32], _drafts: &[u32]) -> Result<()> {
        Ok(())
    }
}
