mod affine;
mod allreduce;
mod attention;
mod conv;
mod dequant;
mod gemm;
mod ggml;
mod head;
mod ir;
mod linear;
mod mel;
mod moe;
mod ops;
pub(crate) mod paged;
mod quant;
pub(crate) mod topk;
mod trellis;
mod vision;
mod weight_quant;

pub use affine::{decoder as affine_decoder, dequant_kernel as affine_dequant_kernel, half_helper as affine_half_helper};
pub use dequant::emit_block_dequant;
pub use weight_quant::{emit_scale_search, emit_weight_quant};

pub use allreduce::{PROBE_STORE, PROBE_WAIT, emit_allreduce, emit_peer_probe};
pub(crate) use attention::scan_tile::{TileScan, decode as scan_tile_decode, prefill as scan_tile_prefill};
pub use attention::{emit_attention, emit_attention_library};
pub use conv::{emit_line, emit_vae};
pub use gemm::{emit_gemm, emit_gemms, fp4_act_source, gemm_library, needs_arch_features};
pub use ggml::emit_ggml;
pub use linear::emit_linear;
pub use mel::emit_mel;
pub use moe::emit_moe;
pub use ops::emit_ops;
pub use trellis::{INNER_KERNEL as TRELLIS_INNER_KERNEL, emit_trellis_linear};
pub use vision::{emit_vision, emit_vision_step};

use crate::layout::{Dialect, Layout};
use crate::{BlockSum, Body, Kernel, Language, lit};

const WARP_SUM: &str = "__device__ __forceinline__ float kir_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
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

const BLOCK_MAX: &str = "__device__ float kir_block_max(float v, float* scratch) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = (blockDim.x + 31) >> 5;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float r = -3.0e38f;
    for (int i = 0; i < warps; i++) r = fmaxf(r, scratch[i]);
    return r;
}

";

const E4M3_ROUND: &str = "__device__ __forceinline__ float kir_e4m3_round(float v) {
    unsigned short two;
    asm(\"cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\" : \"=h\"(two) : \"f\"(0.0f), \"f\"(v));
    return __uint_as_float((((unsigned)two & 0x80u) << 24) | (((unsigned)two & 0x7fu) << 20)) * __uint_as_float(0x7b800000u);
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

const GROUP_SUM: &str = "__device__ float kir_group_sum(float v, float* scratch, int width) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = width >> 5;
    int first = warp / warps * warps;
    v = kir_warp_sum(v);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < warps; i++) r += scratch[first + i];
    return r;
}

";

const STORED: &str = "typedef unsigned short bf16_t;

__device__ __forceinline__ float kir_e8m0(unsigned char b) {
    return b == 0 ? __uint_as_float(0x00400000u) : __uint_as_float(((unsigned)b) << 23);
}

__device__ __forceinline__ float kir_e4m3(unsigned char b) {
    return __uint_as_float((((unsigned)b & 0x80u) << 24) | (((unsigned)b & 0x7fu) << 20)) * __uint_as_float(0x7b800000u);
}

";

const F16_STORED: &str = "typedef unsigned short f16_t;

__device__ __forceinline__ float kir_f16(f16_t b) {
    float f;
    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(b));
    return f;
}

";

pub fn reserved(name: &str) -> bool {
    name.starts_with("kir_") || ir::SHARED_HELPERS.contains(&name)
}

fn check(k: &Kernel) -> Result<(), String> {
    k.validate()?;
    if k.target.language != Language::Cuda {
        return Err(format!("{}: the CUDA emitter cannot target {:?}", k.name, k.target.language));
    }
    Ok(())
}

pub fn gate_up_tile(width: u32, i: &str, k: &str) -> Result<String, String> {
    gate_up_tile_in(width, i, k, Dialect::Cuda)
}

pub fn gate_up_tile_in(width: u32, i: &str, k: &str, dialect: Dialect) -> Result<String, String> {
    Layout::flat(&[width as u64, 2], &[2, 1])?.expr(&[i, k], dialect)
}

pub fn emit_kernel(k: &Kernel) -> Result<String, String> {
    check(k)?;
    if let Some(c) = crate::desc::lowered(k)? {
        return emit_kernel(&c);
    }
    Ok(match &k.body {
        Body::RmsNormSegment { width, stride, start, eps, sum: BlockSum::WarpShuffle } => format!(
            "extern \"C\" __global__ void __launch_bounds__({threads}) {name}(const float* {x}, const float* {w}, float* {out}) {{
    constexpr int WIDTH = {width};
    __shared__ float scratch[32];
    size_t base = (size_t)blockIdx.x * {stride} + {start};
    float ss = 0.0f;
    for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) ss += {x}[base + i] * {x}[base + i];
    float inv = rsqrtf(kir_block_sum(ss, scratch) / WIDTH + {eps}f);
    for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) {out}[base + i] = {w}[i] * ({x}[base + i] * inv);
}}

",
            threads = k.threads,
            name = k.name,
            x = k.params[0].name,
            w = k.params[1].name,
            out = k.params[2].name,
            eps = lit(*eps),
        ),
        Body::RmsNormSegment { sum, .. } => return Err(format!("{}: block sum {sum:?} has no CUDA snippet", k.name)),
        Body::Compose(c) => c.emit_cuda(k)?,
        Body::Scan(c) => c.emit_cuda(k)?,
        Body::Rows(c) => c.emit_cuda(k)?,
        Body::Recurrence(c) => c.emit_cuda(k)?,
        Body::Seq(c) => c.emit_cuda(k)?,
        Body::Head(h) => h.emit_cuda(k.name, &k.params)?,
        Body::Nest(n) => ir::emit(&n.lower(k)?, &|b| b == "out")?,
        Body::Ir(i) => ir::emit(i, &|b| k.params.iter().any(|p| p.name == b && p.access == crate::Access::Write)).map_err(|e| format!("{}: {e}", k.name))?,
        Body::RmsNorm { .. } | Body::AddRmsNorm { .. } | Body::NormAdd { .. } | Body::Pointwise { .. } | Body::Add { .. } | Body::GatedActivation { .. } => {
            return Err(format!("{}: this body lowers to a compose kernel", k.name));
        }
    })
}

pub fn emit_typed(kernels: &[Kernel]) -> Result<crate::KirSource, String> {
    let lowered: Vec<&crate::ir::Kernel> = kernels.iter().filter_map(|k| if let Body::Ir(i) = &k.body { Some(i) } else { None }).collect();
    let mut body = ir::emit_functions(&lowered)?;
    for k in kernels {
        body.push_str(&emit_kernel(k)?);
    }
    Ok(crate::KirSource::emitted(ir::helpers(&body) + &body))
}

pub fn emit_module(kernels: &[Kernel]) -> Result<crate::KirSource, String> {
    let (typed, kernels): (Vec<Kernel>, Vec<Kernel>) = kernels.iter().cloned().partition(|k| matches!(k.body, Body::Ir(_)));
    let kernels = kernels.as_slice();
    let mut out = emit_typed(&typed)?.into_string();
    if kernels.iter().any(|k| {
        matches!(k.body, Body::RmsNorm { .. } | Body::RmsNormSegment { .. } | Body::AddRmsNorm { .. } | Body::NormAdd { .. })
            || matches!(&k.body, Body::Compose(c) if c.has_sum())
            || matches!(&k.body, Body::Rows(crate::rows::RowBody::LayerNorm { .. } | crate::rows::RowBody::BlockRes { mode: crate::rows::ResMode::Mix, .. }))
            || matches!(&k.body, Body::Seq(s) if s.has_sum())
    }) {
        out.push_str(WARP_SUM);
    }
    if kernels.iter().any(|k| matches!(&k.body, Body::Seq(s) if s.has_max())) {
        out.push_str(BLOCK_MAX);
    }
    if kernels.iter().any(|k| matches!(&k.body, Body::Seq(s) if s.joins())) {
        out.push_str(GROUP_SUM);
    }
    if kernels.iter().any(|k| matches!(&k.body, Body::Compose(c) if c.splits())) {
        out.push_str(SPLIT_BF16);
    }
    if kernels
        .iter()
        .any(|k| matches!(&k.body, Body::Seq(crate::recur::SeqBody::GroupMap(g)) if !g.scales.is_empty()) && k.params.iter().any(|p| matches!(p.ty, crate::Scalar::U8 | crate::Scalar::Bf16)))
        || kernels.iter().any(|k| matches!(&k.body, Body::Rows(r) if r.reads_blocks(&k.params)))
    {
        out.push_str(STORED);
    }
    if kernels.iter().any(|k| {
        k.params.iter().any(|p| p.ty == crate::Scalar::F16)
            || matches!(&k.body, Body::Seq(crate::recur::SeqBody::GroupMap(g)) if g.scale_kind.iter().any(|(_, kind)| *kind == crate::group::GroupScale::F16))
    }) {
        out.push_str(F16_STORED);
    }
    if kernels.iter().any(|k| matches!(&k.body, Body::Seq(crate::recur::SeqBody::GroupMap(g)) if g.scale_kind.iter().any(|(_, kind)| *kind == crate::group::GroupScale::Q6k))) {
        out.push_str(&ggml::q6k_element());
    }
    let mut text = String::new();
    for k in kernels {
        text.push_str(&emit_kernel(k)?);
    }
    out.push_str(&ir::e4m3_round(&text));
    out.push_str(&text);
    out.push_str(&linear::chunked_scans(kernels)?);
    Ok(crate::KirSource::emitted(out))
}

fn pdl_macro(single_wave_blocks: u32) -> String {
    format!(
        "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n#define PDL_WAIT() do {{ asm volatile(\"griddepcontrol.wait;\" ::: \"memory\"); if (gridDim.x * gridDim.y * gridDim.z <= {single_wave_blocks}u) asm volatile(\"griddepcontrol.launch_dependents;\"); }} while (0)\n#else\n#define PDL_WAIT()\n#endif\n"
    )
}

pub fn with_pdl_wait(source: &str, single_wave_blocks: u32) -> String {
    pdl_text(source, single_wave_blocks, false)
}

const WEIGHT_PREFETCH: &str = "\n    PDL_PREFETCH(w);";

fn pdl_prefetch_macro() -> &'static str {
    "#define PDL_PREFETCH(p) asm volatile(\"prefetch.global.L2 [%0];\" :: \"l\"((const char*)(p) + (size_t)blockIdx.x * 4096 + (size_t)threadIdx.x * 16))\n"
}

pub fn with_pdl(source: &crate::KirSource, single_wave_blocks: u32, hoist: bool) -> crate::KirSource {
    crate::KirSource::emitted(pdl_text(source, single_wave_blocks, hoist))
}

fn pdl_text(source: &str, single_wave_blocks: u32, hoist: bool) -> String {
    let mut out = String::with_capacity(source.len() + 1024);
    out.push_str(&pdl_macro(single_wave_blocks));
    if hoist {
        out.push_str(pdl_prefetch_macro());
    }
    let mut rest = source;
    while let Some(at) = rest.find("__global__") {
        let (head, tail) = rest.split_at(at);
        out.push_str(head);
        let open = tail.find('{').map(|i| i + 1).unwrap_or(tail.len());
        out.push_str(&tail[..open]);
        if open < tail.len() {
            if hoist && tail[..open].contains("* w,") {
                out.push_str(WEIGHT_PREFETCH);
            }
            out.push_str("\n    PDL_WAIT();");
        }
        rest = &tail[open..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod pdl_tests {
    use super::{pdl_text as with_pdl, with_pdl_wait};

    #[test]
    fn hoist_prefetches_weights_above_the_wait_and_is_off_by_default() {
        let src = "extern \"C\" __global__ void a(const void* w, const float* x) {\n x[0];\n}\nextern \"C\" __global__ void b(float* y) { y[0] = 0; }\n";
        assert_eq!(with_pdl(src, 188, false), with_pdl_wait(src, 188));
        let out = with_pdl(src, 188, true);
        assert!(out.contains("{\n    PDL_PREFETCH(w);\n    PDL_WAIT();\n x[0]"), "{out}");
        assert_eq!(out.matches("PDL_PREFETCH(w)").count(), 1);
        assert!(out.contains("b(float* y) {\n    PDL_WAIT(); y[0]"));
    }

    #[test]
    fn wait_is_first_statement_of_every_kernel() {
        let src = "extern \"C\" __global__ void a(int* x) {\n x[0] = 1;\n}\nextern \"C\" __global__ void __launch_bounds__(32) b(float* y) { y[0] = 0; }\n";
        let out = with_pdl_wait(src, 188);
        assert_eq!(out.matches("PDL_WAIT();").count(), 2);
        assert!(out.contains("void a(int* x) {\n    PDL_WAIT();\n x[0]"));
        assert!(out.contains("b(float* y) {\n    PDL_WAIT(); y[0]"));
    }
}
