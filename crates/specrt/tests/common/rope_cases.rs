use kir::attention::{AttentionShape, MropeShape, RopeShape};

pub const HEADS: usize = 8;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const LAYERS: usize = 4;
pub const QKV_ROW: usize = (HEADS + 2 * KV_HEADS) * HEAD_DIM;

pub struct Case {
    pub name: &'static str,
    pub kind: u32,
    pub pairs: bool,
    pub unit_norm: bool,
    pub qk_norm: bool,
    pub fp8: bool,
    pub f16_layers: usize,
    pub planes: usize,
    pub mrope: Option<([usize; 3], bool)>,
    pub nope: [bool; LAYERS],
    pub local: [bool; LAYERS],
}

fn case(name: &'static str) -> Case {
    Case { name, kind: 0, pairs: false, unit_norm: false, qk_norm: true, fp8: false, f16_layers: 0, planes: 2, mrope: None, nope: [false; LAYERS], local: [false; LAYERS] }
}

pub fn cases() -> Vec<Case> {
    vec![
        case("plain_bf16x2"),
        Case { planes: 1, mrope: Some(([16, 8, 8], false)), ..case("mrope_split") },
        Case { planes: 1, mrope: Some(([12, 10, 10], true)), ..case("mrope_interleaved") },
        Case { planes: 1, fp8: true, f16_layers: 2, ..case("fp8_two_f16_layers") },
        Case { planes: 1, kind: 1, ..case("kind1_linear") },
        Case { planes: 1, kind: 2, fp8: true, ..case("kind2_banded_fp8") },
        Case { planes: 1, kind: 3, pairs: true, ..case("kind3_yarn_pairs") },
        Case { planes: 1, kind: 4, mrope: Some(([16, 8, 8], false)), ..case("kind4_longrope_mrope") },
        Case { unit_norm: true, nope: [false, true, false, false], local: [false, false, true, false], ..case("unit_norm_nope_local") },
        Case { qk_norm: false, ..case("no_qk_norm") },
    ]
}

pub fn ops_shape() -> kir::ops::OpsShape {
    kir::ops::OpsShape {
        hidden: 1,
        inter: 1,
        vocab: 1,
        heads: HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        qkv_row: QKV_ROW,
        q_dim: HEADS * HEAD_DIM,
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
    }
}

pub fn attention_shape(c: &Case) -> AttentionShape {
    AttentionShape {
        heads: HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        qkv_row: QKV_ROW,
        output_gate: false,
        qk_norm: c.qk_norm,
        qk_norm_unit: c.unit_norm,
        eps: 1e-6,
        rope: RopeShape {
            rotary_dim: 64,
            theta: 10000.0,
            kind: c.kind,
            factor: 4.0,
            low: 1.0,
            high: 3.0,
            original: 64.0,
            mscale: 0.9,
            freq_factors: (0..32).map(|i| 1.0 + 0.1 * i as f64).collect(),
            mrope: c.mrope.map(|(section, interleaved)| MropeShape { section, interleaved }),
            interleaved: c.pairs,
        },
        kv_layers: LAYERS,
        kv_planes: c.planes,
        kv_fp8: c.fp8,
        kv_f16_layers: c.f16_layers,
        query_scale: 0.0625,
        softcap: 0.0,
        local_theta: 500.0,
        local_rope: c.local.to_vec(),
        bidirectional: false,
        nope: c.nope.to_vec(),
    }
}
