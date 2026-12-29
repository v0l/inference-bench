use crate::ops::{OpsShape, f32_literal};

const PRELUDE: &str = include_str!("prelude.cu");

pub fn emit_silu_sweep() -> crate::KirSource {
    let shape = OpsShape {
        hidden: 1,
        inter: 1,
        vocab: 1,
        heads: 1,
        kv_heads: 1,
        head_dim: 1,
        qkv_row: 1,
        q_dim: 1,
        output_gate: false,
        qkv_bias: false,
        o_bias: false,
        eps: 1e-6,
        embed_scale: 1.0,
        gated_gelu: false,
        q8_group: 32,
        fp8_block: 128,
        weight_decoder: String::new(),
        head_decoder: String::new(),
        gated: None,
        mapped: None,
        expert_gated: None,
    };
    let mut s = emit_ops(&shape).expect("the neutral ops shape emits").into_string();
    s += r#"
extern "C" __global__ void silu_sweep(unsigned long long* bad, unsigned* first) {
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < (1ull << 32); i += stride) {
        float g = __uint_as_float((unsigned)i);
        if (isnan(g)) continue;
        float d = 1.0f + expf(-g);
        if (__float_as_uint(silu_of(g)) != __float_as_uint(g / d) && atomicAdd(bad, 1ull) == 0) *first = (unsigned)i;
    }
}
"#;
    crate::KirSource::emitted(s)
}

pub fn emit_ops(s: &OpsShape) -> Result<crate::KirSource, String> {
    let gated = match &s.gated {
        Some(g) => g.lower_cuda().map_err(|e| format!("gated activation {:?}: {e}", g.expr))?,
        None => "activation(g) * u".to_string(),
    };
    let mapped = match &s.mapped {
        Some(m) => m.lower_cuda().map_err(|e| format!("mapped activation {:?}: {e}", m.expr))?,
        None => "activation(x)".to_string(),
    };
    let expert = match &s.expert_gated {
        Some(g) => g.lower_cuda().map_err(|e| format!("expert gated activation {:?}: {e}", g.expr))?,
        None => "GATED_BODY(g, u)".to_string(),
    };
    let group = s.heads / s.kv_heads;
    let act = if s.gated_gelu { 1 } else { 0 };
    Ok(crate::KirSource::emitted(format!(
        "typedef unsigned short bf16_t;
typedef signed char i8_t;

constexpr int HIDDEN = {hidden};
constexpr int INTER = {inter};
constexpr int VOCAB = {vocab};
constexpr int HEADS = {heads};
constexpr int KV_HEADS = {kv_heads};
constexpr int HEAD_DIM = {head_dim};
constexpr int GROUP = {group};
constexpr int Q_DIM = HEADS * HEAD_DIM;
constexpr int KV_DIM = KV_HEADS * HEAD_DIM;
constexpr int QKV_ROW = {qkv_row};
constexpr int GATE_OFF = Q_DIM + 2 * KV_DIM;
constexpr bool OUT_GATE = {out_gate};
constexpr float EPS = {eps};
constexpr float EMBED_SCALE = {embed_scale};
constexpr int ACT_KIND = {act};
constexpr int Q8_GROUP = {q8_group};
constexpr int FP8_BLOCK = {fp8_block};
constexpr int MXFP8_GROUP = {mxfp8_group};
#define GATED_BODY(g, u) ({gated})
#define EXPERT_GATED_BODY(g, u) ({expert})
#define MAPPED_BODY(x) ({mapped})
{e8m0}{PRELUDE}",
        hidden = s.hidden,
        inter = s.inter,
        vocab = s.vocab,
        heads = s.heads,
        kv_heads = s.kv_heads,
        head_dim = s.head_dim,
        qkv_row = s.qkv_row,
        out_gate = s.output_gate,
        eps = f32_literal(s.eps),
        embed_scale = f32_literal(s.embed_scale),
        q8_group = s.q8_group,
        mxfp8_group = crate::gemm::MXFP8_GROUP,
        e8m0 = super::dequant::scale_f32("e8m0_to_f32", crate::dequant::Scale::E8m0),
        fp8_block = s.fp8_block,
    )))
}
