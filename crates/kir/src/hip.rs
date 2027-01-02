use crate::{Body, Kernel, Language};

const WARP_SUM: &str = "__device__ __forceinline__ float kir_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o);
    return v;
}

__device__ float kir_block_sum(float v, float* scratch) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = (blockDim.x + 31) >> 5;
    v = kir_warp_sum(v);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < warps; i++) r += scratch[i];
    return r;
}

";

const SPLIT_BF16: &str = "__device__ __forceinline__ void kir_split_bf16(float v, unsigned short& hi, unsigned short& lo) {
    unsigned u = __float_as_uint(v);
    unsigned h = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    float r = v - __uint_as_float(h << 16);
    unsigned w = __float_as_uint(r);
    hi = (unsigned short)h;
    lo = (unsigned short)((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
}

";

const PTX_ONLY: [&str; 4] = ["asm", "kir_e4m3_round", "__shfl_xor_sync", "griddepcontrol"];

fn emit_kernel(k: &Kernel) -> Result<String, String> {
    k.validate()?;
    if k.target.language != Language::Hip {
        return Err(format!("{}: the HIP emitter cannot target {:?}", k.name, k.target.language));
    }
    if let Some(c) = crate::desc::lowered(k)? {
        return emit_kernel(&c);
    }
    let text = match &k.body {
        Body::Compose(c) => c.emit_cuda(k)?,
        other => return Err(format!("{}: {} has no HIP lowering yet", k.name, body_name(other))),
    };
    if let Some(p) = PTX_ONLY.iter().find(|p| text.contains(*p)) {
        return Err(format!("{}: the lowering uses {p}, which has no HIP form", k.name));
    }
    Ok(text)
}

fn body_name(b: &Body) -> &'static str {
    match b {
        Body::RmsNorm { .. } => "rmsnorm",
        Body::RmsNormSegment { .. } => "rmsnorm_segment",
        Body::AddRmsNorm { .. } => "add_rmsnorm",
        Body::NormAdd { .. } => "norm_add",
        Body::Pointwise { .. } => "pointwise",
        Body::Add { .. } => "add",
        Body::GatedActivation { .. } => "gated_activation",
        Body::Compose(_) => "compose",
        Body::Scan(_) => "scan",
        Body::Rows(_) => "rows",
        Body::Recurrence(_) => "recurrence",
        Body::Seq(_) => "seq",
        Body::Head(_) => "head",
        Body::Nest(_) => "nest",
        Body::Ir(_) => "ir",
    }
}

pub fn emit_module(kernels: &[Kernel]) -> Result<crate::KirSource, String> {
    let mut body = String::new();
    for k in kernels {
        body.push_str(&emit_kernel(k)?);
    }
    let mut out = String::new();
    if body.contains("kir_block_sum(") {
        out.push_str(WARP_SUM);
    }
    if body.contains("kir_split_bf16(") {
        out.push_str(SPLIT_BF16);
    }
    out.push_str(&body);
    Ok(crate::KirSource::emitted(out))
}
