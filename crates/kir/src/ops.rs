#[derive(Clone, Debug, PartialEq)]
pub struct OpsShape {
    pub hidden: usize,
    pub inter: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub qkv_row: usize,
    pub q_dim: usize,
    pub output_gate: bool,
    pub qkv_bias: bool,
    pub o_bias: bool,
    pub eps: f64,
    pub embed_scale: f64,
    pub gated_gelu: bool,
    pub q8_group: usize,
    pub fp8_block: usize,
    pub weight_decoder: String,
    pub head_decoder: String,
    pub gated: Option<GatedExpr>,
    pub mapped: Option<GatedExpr>,
    pub expert_gated: Option<GatedExpr>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GatedExpr {
    pub expr: String,
    pub params: Vec<(String, f64)>,
}

impl GatedExpr {
    pub fn lower_cuda(&self) -> Result<String, String> {
        let e = crate::expr::Expr::parse(&self.expr)?;
        let e = e.subst(&|n| match n {
            "g" | "u" | "x" => Some(crate::expr::Expr::Raw(n.to_string())),
            other => self.params.iter().find(|(k, _)| k == other).map(|(k, v)| crate::expr::Expr::Const(k.clone(), *v as f32)),
        })?;
        e.lower(crate::layout::Dialect::Cuda, &[])
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MoeShape {
    pub hidden: usize,
    pub width: usize,
    pub assign: bool,
    pub experts: usize,
    pub local: usize,
    pub top_k: usize,
    pub pairs: usize,
    pub inter: usize,
    pub shared: usize,
    pub norm_topk: bool,
    pub routed_scale: f64,
    pub out_scale: f64,
    pub shared_gate: bool,
    pub sigmoid: bool,
    pub softplus: bool,
    pub groups: usize,
    pub topk_group: usize,
    pub score_bias: bool,
    pub image_bias: bool,
    pub router_bias: bool,
    pub expert_bias: bool,
    pub hash: bool,
    pub block_group: usize,
    pub mapped: bool,
    pub input_scaled: bool,
    pub input_norm: bool,
    pub split_input: bool,
    pub expert_scale: bool,
    pub fp8_channel: bool,
    pub pair1: bool,
    pub block_shared_bf16: bool,
}

pub(crate) fn f32_literal(v: f64) -> String {
    format!("{v:e}f")
}

pub const WGPU_MAX_HEAD_DIM: u32 = 0x100;

#[derive(Clone, Debug, PartialEq)]
pub struct WgslShape {
    pub hidden: usize,
    pub inter: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub max_grid_dim: u32,
    pub qk_norm: bool,
    pub eps: f64,
    pub theta: f64,
    pub rope_kind: u32,
    pub rope_factor: f64,
    pub rope_low: f64,
    pub rope_high: f64,
    pub rope_original: f64,
    pub rope_mscale: f64,
    pub gated_gelu: bool,
    pub max_ctx: usize,
    pub q_dim: usize,
    pub qkv_row: usize,
    pub rotary_dim: usize,
}

pub(crate) fn wgsl_float(v: f64) -> String {
    format!("{v:e}")
}
