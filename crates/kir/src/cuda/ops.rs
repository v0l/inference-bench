use crate::ops::{OpsShape, f32_literal};

pub(super) const PRELUDE: &str = include_str!("prelude.cu");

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
{e8m0}{PRELUDE}{given}",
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
        given = super::ir::given(),
        e8m0 = super::dequant::scale_f32("e8m0_to_f32", crate::dequant::Scale::E8m0),
        fp8_block = s.fp8_block,
    )))
}
