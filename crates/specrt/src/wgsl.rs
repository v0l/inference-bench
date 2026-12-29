use crate::plan::{Op, Phase, Plan, Weight};
use crate::spec::{ActQuant, Quant, Spec};
use anyhow::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    Uniform,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Constant {
    Uint(u32),
    Float(f32),
}

#[derive(Clone, Debug, PartialEq)]
pub struct WgslKernel {
    pub name: &'static str,
    pub source: String,
    pub bindings: Vec<Access>,
    pub threads: u32,
    pub smem_bytes: u32,
    pub constants: Vec<(u32, Constant)>,
}

impl WgslKernel {
    pub fn needs_metal4(&self) -> bool {
        self.source.contains("MetalPerformancePrimitives")
    }
}

pub const LINEAR_TOKENS: usize = 8;
pub const LINEAR_WORKGROUP: usize = 64;
pub const FLASH_TOKENS: u32 = kir::wgsl::FLASH_TOKENS;
pub const FLASH_COOP_QUERIES: u32 = kir::wgsl::FLASH_COOP_QUERIES;
pub use kir::wgsl::SgVariant;
pub const SG_ROWS: u32 = kir::wgsl::SG_ROWS;
pub const TILE_MIN_TOKENS: usize = 32;
pub const TILE_TOKENS: usize = kir::wgsl::TILE_TOKENS as usize;
pub const TILE_ROWS: usize = kir::wgsl::TILE_ROWS as usize;
pub fn grid_for(launches: u32, max_threads: u32, max_grid_dim: u32) -> [u32; 3] {
    let span = max_grid_dim.saturating_mul(max_threads).max(1);
    let groups = launches.div_ceil(256);
    [groups.min(span), groups.div_ceil(span), 1]
}

pub fn kernels_for(op: &Op, spec: &Spec, tokens: usize) -> Result<Vec<&'static str>> {
    Ok(match op {
        Op::Embed => vec!["embed"],
        Op::Splice | Op::Input { .. } => anyhow::bail!("vision and input streams are not yet on wgpu"),
        Op::Norm { .. } => vec!["rmsnorm"],
        Op::Linear { weight, .. } => {
            let mut k = vec![if tokens == 1 {
                "linear"
            } else if tokens >= TILE_MIN_TOKENS {
                "linear_tile"
            } else {
                "linear_t8"
            }];
            if *weight == Weight::Qkv && spec.attention.qkv_bias {
                k.push("bias");
            }
            k
        }
        Op::KvRope | Op::QkRope => vec!["rope"],
        Op::DecodeRope => anyhow::bail!("described kernels are not yet on wgpu"),
        Op::Flash | Op::FlashLegacy | Op::DecodeAttention => vec!["attention"],
        Op::Swiglu => vec!["swiglu"],
        Op::Kernel { .. } | Op::MixKernel { .. } | Op::Gated { .. } | Op::PerLayer { .. } | Op::Prelude { .. } => anyhow::bail!("described kernels are not yet on wgpu"),
        Op::NormAdd { .. } | Op::LogitSoftcap | Op::LogitScale | Op::Split { .. } | Op::QkNorm | Op::ScaledAdd { .. } | Op::Clear { .. } => anyhow::bail!("this op is not yet on wgpu"),
        Op::GdnConv | Op::GdnQkNorm | Op::GdnGates | Op::GdnScan | Op::GdnGatedNorm | Op::GdnDecode | Op::GdnVerify => anyhow::bail!("delta-net is not yet on wgpu"),
        Op::MtpIn | Op::MtpGather | Op::MtpNorm | Op::MtpDraft | Op::BlockIn | Op::BlockKv | Op::BlockQ | Op::BlockOut | Op::BlockHead => anyhow::bail!("MTP is not yet on wgpu"),
        Op::MoeRoute | Op::MoeExperts | Op::MoeCombine | Op::MoeCombineInto { .. } => anyhow::bail!("mixture of experts is not yet on wgpu"),
        Op::AllReduce => anyhow::bail!("tensor parallel is not on wgpu"),
        Op::Fused(_) | Op::StepAttention | Op::GdnStep => anyhow::bail!("the single row cuda plan is not on wgpu"),
        Op::HyperExpand | Op::HyperPre { .. } | Op::HyperPost | Op::HyperMean | Op::HyperTap | Op::HyperHead => anyhow::bail!("hyper-connections are not yet on wgpu"),
        Op::Dit(_) => anyhow::bail!("the denoiser is not yet on wgpu"),
        Op::BlockRes { .. } | Op::LatentNorm => anyhow::bail!("block residuals and latent experts are not yet on wgpu"),
        Op::PositionAdd | Op::CrossKv | Op::CrossAttention { .. } => anyhow::bail!("learned positions and cross attention are not yet on wgpu"),
    })
}

pub fn plan(spec: &Spec, phase: Phase) -> Plan {
    Plan::build(spec, phase, false)
}

pub fn unsupported(spec: &Spec) -> Option<String> {
    if spec.iq_quants {
        return Some("IQ quant types need the CUDA engine".into());
    }
    if spec.linear_attention.is_some() {
        return Some("delta-net layers are not yet on wgpu".into());
    }
    if spec.gated_residual().is_some() || spec.per_layer().is_some() {
        return Some("described hyper-connections are not yet on wgpu".into());
    }
    if spec.inputs.is_some() {
        return Some("input streams are not yet on wgpu".into());
    }
    if spec.mixer.is_some() {
        return Some("described mixers are not yet on wgpu".into());
    }
    if spec.hyper.is_some() {
        return Some("hyper-connections are not yet on wgpu".into());
    }
    if spec.layers.split || spec.mlp.mapped.is_some() {
        return Some("mlp-only layers and non-gated mlps are not yet on wgpu".into());
    }
    if spec.speculative().is_some() {
        return Some("MTP is not yet on wgpu".into());
    }
    if !spec.attention.node.is_empty() {
        return Some("described attention kernels are not yet on wgpu".into());
    }
    if spec.attention.qk_norm_unit || spec.rope.style != crate::spec::RopeStyle::Neox {
        return Some("interleaved rope and weightless qk norm are not yet on wgpu".into());
    }
    if spec.attention.output_gate {
        return Some("output-gated attention is not yet on wgpu".into());
    }
    if spec.moe.is_some() {
        return Some("mixture of experts is not yet on wgpu".into());
    }
    if spec.layers.window.is_some() {
        return Some("sliding window attention is not yet on wgpu".into());
    }
    if spec.act_quant != ActQuant::None || spec.mlp.act_quant != ActQuant::None {
        return Some("activation quantisation is not yet on wgpu".into());
    }
    if spec.quantized_at_load() {
        return Some("quantising at load is not yet on wgpu".into());
    }
    let mut quants = vec![spec.quant, spec.lm_head_quant()];
    quants.extend((0..spec.layers.count).map(|i| spec.mlp_quant(i)));
    for q in quants {
        match q {
            Quant::Bf16 | Quant::Gguf => {}
            Quant::Q8 => return Some("q8 safetensors weights are not yet on wgpu (GGUF Q8_0 is)".into()),
            Quant::Fp8Block128 | Quant::Fp8Channel => return Some("FP8 weights are not yet on wgpu".into()),
            Quant::Nvfp4G16 => return Some("NVFP4 weights are not yet on wgpu".into()),
            Quant::Affine => return Some("MLX affine weights are not yet on wgpu".into()),
            Quant::Mxfp8 => return Some("MXFP8 weights are not yet on wgpu".into()),
        }
    }
    if spec.rope_constants().kind == 4 {
        return Some("longrope scaling is not yet on wgpu".into());
    }
    if spec.attention.head_dim as u32 > kir::ops::WGPU_MAX_HEAD_DIM {
        return Some(format!("head_dim above {} is not yet on wgpu", kir::ops::WGPU_MAX_HEAD_DIM));
    }
    if spec.rotary_dim() > spec.attention.head_dim || !spec.rotary_dim().is_multiple_of(2) {
        return Some("rotary_dim must be even and at most head_dim".into());
    }
    None
}

pub const MSL_LANDED: [&str; 14] =
    ["rmsnorm", "swiglu", "norm_add", "clear_branch", "residual_add", "q_norm_rows", "k_norm_rows", "logit_scale", "logit_softcap", "embed", "rope", "flash_decode", "flash_prefill", "argmax"];

pub fn msl_require(kernel: &str) -> Result<()> {
    anyhow::ensure!(MSL_LANDED.contains(&kernel), "kernel {kernel} has no MSL lowering yet");
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GemvKey {
    pub bf16: bool,
    pub n: usize,
    pub k: usize,
    pub residual: bool,
    pub bias: bool,
    pub format: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct GemvLaunch {
    pub name: &'static str,
    pub rows_per_group: u32,
}

pub fn msl_gemv(target: &kir::Target, key: GemvKey) -> Result<(WgslKernel, GemvLaunch)> {
    let decoder = if key.bf16 { "DecBf16" } else { "DecGgml" };
    let name = crate::gemm::intern(&format!(
        "gemv_{}{}_{}{}_{}x{}",
        if key.bf16 { "bf16" } else { "ggml" },
        key.format.filter(|_| !key.bf16).map_or(String::new(), |f| format!("f{f}")),
        if key.residual { "add" } else { "store" },
        if key.bias { "_bias" } else { "" },
        key.n,
        key.k
    ));
    let op = kir::gemv::Gemv::Linear { decoder: decoder.into(), n: key.n, k: key.k, bias: key.bias, residual: key.residual };
    let g = kir::gemv::GemvKernel::new(target, name, op).map_err(anyhow::Error::msg)?.msl().map_err(anyhow::Error::msg)?;
    let bindings = g.buffers.iter().map(|b| if b.write { Access::Write } else { Access::Read }).collect();
    let mut constants = vec![(0, Constant::Uint(key.n as u32)), (1, Constant::Uint(key.k as u32))];
    if let Some(format) = key.format.filter(|_| !key.bf16) {
        constants.push((kir::msl_gemv::FORMAT_CONSTANT_INDEX, Constant::Uint(format)));
    }
    let launch = GemvLaunch { name, rows_per_group: g.rows_per_threadgroup as u32 };
    Ok((WgslKernel { name, source: g.source, bindings, threads: g.threads, smem_bytes: 0, constants }, launch))
}

#[derive(Clone, Copy, Debug)]
pub struct GemmLaunch {
    pub name: &'static str,
    pub rows_per_group: u32,
    pub tokens_per_group: u32,
}

pub fn msl_gemm(target: &kir::Target, key: GemvKey) -> Result<(WgslKernel, GemmLaunch)> {
    let wf = if key.bf16 { kir::gemm::WeightFormat::Bf16 } else { kir::gemm::WeightFormat::Ggml };
    let name =
        crate::gemm::intern(&format!("gemm_{}_{}{}_{}x{}", if key.bf16 { "bf16" } else { "ggml" }, if key.residual { "add" } else { "store" }, if key.bias { "_bias" } else { "" }, key.n, key.k));
    let epi = if key.residual { kir::gemm::Epilogue::Residual } else { kir::gemm::Epilogue::Store };
    let mut h = kir::heavy::Heavy::new(name, kir::heavy::Family::Tile { wf, split: false, token_major: false }, kir::heavy::Problem { n: key.n, k: key.k, act: kir::Activation::Silu }, None);
    h.epilogue = kir::heavy::epilogue(epi, key.bias, key.n).map_err(anyhow::Error::msg)?;
    let instance = h.compile(target, "metal_prefill").map_err(anyhow::Error::msg)?;
    let g = kir::msl_gemm::emit(&instance).map_err(anyhow::Error::msg)?;
    let mut bindings: Vec<Access> = g.buffers.iter().map(|b| if b.write { Access::Write } else { Access::Read }).collect();
    bindings.push(Access::Uniform);
    let constants = vec![(0, Constant::Uint(key.n as u32)), (1, Constant::Uint(key.k as u32))];
    let launch = GemmLaunch { name, rows_per_group: g.tile.bm as u32, tokens_per_group: g.tile.bn as u32 };
    Ok((WgslKernel { name, source: g.source, bindings, threads: g.threads, smem_bytes: g.smem_bytes, constants }, launch))
}

pub fn msl_flash_prefill(spec: &Spec, max_ctx: usize, target: &kir::Target) -> Result<WgslKernel> {
    let shape = crate::codegen::attention_shape(spec, 1, max_ctx);
    let k = kir::attention::AttentionKernel::new(target, kir::attention::Family::FlashSimdgroup, shape).map_err(anyhow::Error::msg)?;
    let source = kir::msl_flash::emit(&k).map_err(anyhow::Error::msg)?;
    Ok(WgslKernel {
        name: "flash_prefill",
        source,
        bindings: vec![Access::Read, Access::Read, Access::Read, Access::Write, Access::Uniform],
        threads: k.threads,
        smem_bytes: k.smem_bytes,
        constants: Vec::new(),
    })
}

pub fn generate_msl(spec: &Spec, max_ctx: usize, target: &kir::Target) -> Result<Vec<WgslKernel>> {
    use kir::msl_ops::{MslOp, emit_op, op_launch};
    let mut out = Vec::new();
    for k in crate::codegen::kir_kernels(spec, target)? {
        let bindings = kir::msl::bindings(&k)
            .into_iter()
            .map(|b| match b {
                kir::wgsl::Binding::Read => Access::Read,
                kir::wgsl::Binding::Write => Access::Write,
                kir::wgsl::Binding::Uniform => Access::Uniform,
            })
            .collect();
        msl_require(k.name)?;
        let source = kir::msl::emit_kernel(&k).map_err(anyhow::Error::msg)?;
        out.push(WgslKernel { name: k.name, source, bindings, threads: k.threads, smem_bytes: k.smem_bytes, constants: Vec::new() });
    }
    use Access::*;
    let shape = op_shape(spec, max_ctx, target);
    for (name, op, bindings) in [
        ("embed", MslOp::Embed, vec![Read, Read, Read, Write, Uniform]),
        ("rope", MslOp::Rope, vec![Write, Read, Read, Write, Write, Uniform]),
        ("flash_decode", MslOp::FlashDecode, vec![Read, Read, Read, Write, Uniform]),
        ("argmax", MslOp::Argmax, vec![Read, Write, Uniform]),
    ] {
        let source = emit_op(op, &shape).map_err(anyhow::Error::msg)?;
        let (threads, smem_bytes) = op_launch(op, &shape).map_err(anyhow::Error::msg)?;
        out.push(WgslKernel { name, source, bindings, threads, smem_bytes, constants: Vec::new() });
    }
    if let Ok(k) = msl_flash_prefill(spec, max_ctx, target) {
        out.push(k);
    }
    Ok(out)
}

pub fn op_shape(spec: &Spec, max_ctx: usize, target: &kir::Target) -> kir::ops::WgslShape {
    let a = &spec.attention;
    let d = &spec.dims;
    let rope = spec.rope_constants();
    kir::ops::WgslShape {
        hidden: d.hidden,
        inter: d.intermediate,
        vocab: d.vocab,
        heads: a.heads,
        kv_heads: a.kv_heads,
        head_dim: a.head_dim,
        max_grid_dim: target.max_grid_dim,
        qk_norm: a.qk_norm,
        eps: spec.norm.eps,
        theta: spec.theta(),
        rope_kind: rope.kind,
        rope_factor: rope.factor,
        rope_low: rope.low,
        rope_high: rope.high,
        rope_original: rope.original,
        rope_mscale: rope.mscale,
        gated_gelu: spec.mlp.activation == crate::spec::Activation::Geglu,
        max_ctx,
        q_dim: spec.q_dim(),
        qkv_row: spec.qkv_rows(),
        rotary_dim: spec.rotary_dim(),
    }
}

pub fn generate(spec: &Spec, max_ctx: usize, target: &kir::Target) -> Result<Vec<WgslKernel>> {
    if target.language == kir::Language::Msl {
        return generate_msl(spec, max_ctx, target);
    }
    let shape = op_shape(spec, max_ctx, target);
    use Access::*;
    use kir::wgsl::OpKind;
    let op = |name: &'static str, kind: OpKind, bindings: &[Access]| WgslKernel {
        name,
        source: kir::wgsl::emit_op(kind, &shape),
        bindings: bindings.to_vec(),
        threads: 0,
        smem_bytes: 0,
        constants: Vec::new(),
    };
    let mut out = vec![
        op("embed", OpKind::Embed, &[Read, Read, Read, Write, Uniform]),
        op("rope", OpKind::Rope, &[Write, Read, Read, Write, Write, Uniform]),
        op("attention", OpKind::Attention, &[Read, Read, Read, Write, Uniform]),
        op("bias", OpKind::Bias, &[Write, Read, Uniform]),
        op("argmax", OpKind::Argmax, &[Read, Write, Uniform]),
        op("dequant", OpKind::Dequant, &[Read, Read, Write, Uniform]),
    ];
    for k in crate::codegen::kir_kernels(spec, target)? {
        let bindings = kir::wgsl::bindings(&k)
            .into_iter()
            .map(|b| match b {
                kir::wgsl::Binding::Read => Read,
                kir::wgsl::Binding::Write => Write,
                kir::wgsl::Binding::Uniform => Uniform,
            })
            .collect();
        out.push(WgslKernel { name: k.name, source: kir::wgsl::emit_kernel(&k).map_err(anyhow::Error::msg)?, bindings, threads: 0, smem_bytes: 0, constants: Vec::new() });
    }
    for (name, tokens) in [("linear", 1), ("linear_t8", LINEAR_TOKENS)] {
        out.push(WgslKernel {
            name,
            source: kir::wgsl::emit_linear_op(&shape, tokens, LINEAR_WORKGROUP),
            bindings: vec![Read, Write, Read, Read, Uniform],
            threads: 0,
            smem_bytes: 0,
            constants: Vec::new(),
        });
    }
    out.push(WgslKernel { name: "linear_tile", source: kir::wgsl::emit_linear_tile_op(&shape), bindings: vec![Read, Write, Read, Read, Uniform], threads: 0, smem_bytes: 0, constants: Vec::new() });
    if target.has(kir::Feature::Subgroups) && target.warp_size == 32 {
        out.push(WgslKernel { name: "flash", source: kir::wgsl::emit_flash_op(&shape), bindings: vec![Read, Read, Read, Write, Uniform], threads: 0, smem_bytes: 0, constants: Vec::new() });
        out.push(WgslKernel {
            name: "flash_decode",
            source: kir::wgsl::emit_flash_decode_op(&shape),
            bindings: vec![Read, Read, Read, Write, Uniform],
            threads: 0,
            smem_bytes: 0,
            constants: Vec::new(),
        });
        for (name, variant) in [("linear_sg", SgVariant::Any), ("linear_sg_bf16", SgVariant::Bf16), ("linear_sg_q4k", SgVariant::Q4K), ("linear_sg_q6k", SgVariant::Q6K)] {
            out.push(WgslKernel { name, source: kir::wgsl::emit_linear_sg_op(&shape, variant), bindings: vec![Read, Write, Read, Read, Uniform], threads: 0, smem_bytes: 0, constants: Vec::new() });
        }
    }
    if target.has(kir::Feature::CoopMatrix) {
        if spec.attention.head_dim.is_multiple_of(8) && spec.attention.head_dim as u32 <= kir::ops::WGPU_MAX_HEAD_DIM {
            out.push(WgslKernel {
                name: "flash_coop",
                source: kir::wgsl::emit_flash_coop_op(&shape),
                bindings: vec![Read, Read, Read, Write, Uniform],
                threads: 0,
                smem_bytes: 0,
                constants: Vec::new(),
            });
        }
        for (name, variant) in [("linear_coop", SgVariant::Any), ("linear_coop_bf16", SgVariant::Bf16), ("linear_coop_q4k", SgVariant::Q4K), ("linear_coop_q6k", SgVariant::Q6K)] {
            out.push(WgslKernel { name, source: kir::wgsl::emit_linear_coop_op(&shape, variant), bindings: vec![Read, Write, Read, Read, Uniform], threads: 0, smem_bytes: 0, constants: Vec::new() });
        }
    }
    for k in crate::gemm::gemm_kernels(spec, target)?.kernels {
        let bindings = kir::wgsl::gemm_bindings(&k)
            .into_iter()
            .map(|b| match b {
                kir::wgsl::Binding::Read => Read,
                kir::wgsl::Binding::Write => Write,
                kir::wgsl::Binding::Uniform => Uniform,
            })
            .collect();
        let source = kir::wgsl::emit_gemm(&k).map_err(anyhow::Error::msg)?;
        out.push(WgslKernel { name: crate::gemm::intern(&k.name), source, bindings, threads: 0, smem_bytes: 0, constants: Vec::new() });
    }
    Ok(out)
}

pub fn packed_gemv_format(rows: &[u32]) -> Option<u32> {
    let first = rows.first().map(|r| r & 7)?;
    if rows.iter().any(|r| r & 7 != first) {
        return None;
    }
    [kir::msl_gemv::FORMAT_Q4_K, kir::msl_gemv::FORMAT_Q6_K].contains(&first).then_some(first)
}

pub fn coop_kernel_for(rows: &[u32]) -> &'static str {
    match sg_kernel_for(rows) {
        "linear_sg_bf16" => "linear_coop_bf16",
        "linear_sg_q4k" => "linear_coop_q4k",
        "linear_sg_q6k" => "linear_coop_q6k",
        _ => "linear_coop",
    }
}

pub fn sg_kernel_for(rows: &[u32]) -> &'static str {
    let first = rows.first().map_or(0, |r| r & 7);
    if rows.iter().any(|r| r & 7 != first) {
        return "linear_sg";
    }
    match first {
        4 => "linear_sg_bf16",
        0 => "linear_sg_q4k",
        2 => "linear_sg_q6k",
        _ => "linear_sg",
    }
}
