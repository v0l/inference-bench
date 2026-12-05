use crate::compose::Stage;
use crate::expr::Expr;
use crate::gemm::Epilogue;
use crate::layout::Dialect;
use crate::{Activation, Feature, Language, MSL_SIMD_WIDTH, Target};

pub const MSL_GEMV_SIMDGROUPS: u32 = 4;
pub const SUPER_BLOCK: usize = 256;
pub const LANE_ELEMS: usize = 8;
pub const FORMAT_CONSTANT_INDEX: u32 = 3;
pub const FORMAT_Q4_K: u32 = 0;
pub const FORMAT_Q6_K: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    Bf16,
    Ggml,
    Affine(crate::dequant::Affine),
}

#[derive(Clone, Debug, PartialEq)]
pub struct MslGemvSpec {
    pub name: String,
    pub weights: Weights,
    pub n: usize,
    pub k: usize,
    pub rows: usize,
    pub prologue: Vec<Stage>,
    pub epilogue: Epilogue,
    pub bias: bool,
    pub act: Activation,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MslBuffer {
    pub name: &'static str,
    pub write: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstantKind {
    Uint,
    Float,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MslConstant {
    pub name: &'static str,
    pub index: u32,
    pub kind: ConstantKind,
    pub optional: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MslGemv {
    pub name: String,
    pub source: String,
    pub buffers: Vec<MslBuffer>,
    pub constants: Vec<MslConstant>,
    pub threads: u32,
    pub rows_per_threadgroup: usize,
}

pub fn rows_per_simdgroup(weights: Weights, n: usize) -> usize {
    let pair = match weights {
        Weights::Bf16 | Weights::Affine(_) => 1,
        Weights::Ggml => 2,
    };
    if n == 0 || n.is_multiple_of(pair) { pair } else { 1 }
}

pub fn simdgroups(t: &Target) -> u32 {
    MSL_GEMV_SIMDGROUPS.min(t.max_threads / t.warp_size.max(1)).max(1)
}

fn normed(s: &MslGemvSpec) -> bool {
    !s.prologue.is_empty()
}

fn buffers(s: &MslGemvSpec) -> Vec<MslBuffer> {
    let read = |name| MslBuffer { name, write: false };
    let mut b = vec![read("w")];
    if s.weights == Weights::Ggml {
        b.push(read("rows"));
    }
    if matches!(s.weights, Weights::Affine(_)) {
        b.push(read("s"));
    }
    if s.bias {
        b.push(read("bias"));
    }
    b.push(read("x"));
    if normed(s) {
        b.push(read("nw"));
    }
    b.push(MslBuffer { name: "out", write: true });
    b
}

fn constants(s: &MslGemvSpec) -> Vec<MslConstant> {
    let mut c = vec![MslConstant { name: "N", index: 0, kind: ConstantKind::Uint, optional: false }, MslConstant { name: "K", index: 1, kind: ConstantKind::Uint, optional: false }];
    if normed(s) {
        c.push(MslConstant { name: "EPS", index: 2, kind: ConstantKind::Float, optional: false });
    }
    if s.weights == Weights::Ggml {
        c.push(MslConstant { name: "FORMAT", index: FORMAT_CONSTANT_INDEX, kind: ConstantKind::Uint, optional: true });
    }
    c
}

struct NormExprs {
    square: String,
    inv: String,
    staged: String,
}

fn bound(e: &Expr, names: &[(&str, &str)]) -> Result<String, String> {
    e.subst(&|n| names.iter().find(|(from, _)| *from == n).map(|(_, to)| Expr::Raw((*to).to_string()))).and_then(|e| e.lower(Dialect::Msl, &[]))
}

fn norm_exprs(stages: &[Stage]) -> Result<NormExprs, String> {
    let sum = stages.iter().find_map(|s| match s {
        Stage::BlockSum { expr, .. } => Some(expr),
        _ => None,
    });
    let mut maps = stages.iter().filter_map(|s| match s {
        Stage::Epilogue { expr, .. } => Some(expr),
        _ => None,
    });
    let (Some(sum), Some(inv), Some(staged)) = (sum, maps.next(), maps.next()) else { return Err("the norm prologue has no block sum and two maps".into()) };
    Ok(NormExprs { square: bound(sum, &[("v", "v")])?, inv: bound(inv, &[("total", "total"), ("eps", "EPS")])?, staged: bound(staged, &[("w", "wv"), ("xv", "xv"), ("inv", "inv")])? })
}

fn gated(act: Activation) -> Result<String, String> {
    let text = match act {
        Activation::Silu => "silu(g) * u",
        Activation::GeluTanh => "gelu_tanh(g) * u",
    };
    bound(&Expr::parse(text)?, &[("g", "acc[0]"), ("u", "acc[1]")])
}

const GGML_DOTS: [&str; 5] = ["dequant_q4_k", "dequant_q5_k", "dequant_q6_k", "dequant_q8_0", "dequant_bf16"];
const PACKED_DOTS: [(&str, &str); 2] = [("dequant_q4_k", "dot8_q4_k"), ("dequant_q6_k", "dot8_q6_k")];

fn dot_body(weights: Weights) -> String {
    match weights {
        Weights::Affine(_) => String::new(),
        Weights::Bf16 => "            for (uint j = 0u; j < 8u; j++) {\n                acc[r] += dequant_bf16(w, sbp, i0 + j) * xc[j];\n            }\n".to_string(),
        Weights::Ggml => {
            let mut s = String::from("            switch (code[r]) {\n");
            for (c, f) in GGML_DOTS.iter().enumerate() {
                if let Some(packed) = PACKED_DOTS.iter().find(|(name, _)| name == f).map(|(_, p)| p) {
                    s.push_str(&format!("                case {c}u:\n                    acc[r] += {packed}(w, sbp, i0, xc);\n                    break;\n"));
                    continue;
                }
                s.push_str(&format!("                case {c}u:\n                    for (uint j = 0u; j < 8u; j++) {{\n                        acc[r] += {f}(w, sbp, i0 + j) * xc[j];\n                    }}\n                    break;\n"));
            }
            s.push_str("                default:\n                    for (uint j = 0u; j < 8u; j++) {\n                        acc[r] += dequant_f16(w, sbp, i0 + j) * xc[j];\n                    }\n                    break;\n            }\n");
            s
        }
    }
}

fn row_setup(weights: Weights) -> &'static str {
    match weights {
        Weights::Affine(_) => "        base[r] = (ulong)(first + r) * (K / 32u) * AFF_CHUNK_BYTES;\n        code[r] = 0u;\n",
        Weights::Bf16 => "        base[r] = (ulong)(first + r) * K * 2ul;\n        code[r] = 4u;\n",
        Weights::Ggml => "        uint entry = rows[first + r];\n        base[r] = (ulong)(entry >> 3u) * 16ul;\n        code[r] = entry & 7u;\n",
    }
}

fn block_stride(weights: Weights) -> &'static str {
    match weights {
        Weights::Affine(_) => "0ul",
        Weights::Bf16 => "512ul",
        Weights::Ggml => "(ulong)block_bytes(code[r])",
    }
}

fn affine_helpers(a: &crate::dequant::Affine) -> String {
    let bits = a.bits as u32;
    let sb = a.scale_bytes();
    let per = if a.bias.is_some() { 2 } else { 1 };
    let slot = match a.order {
        crate::dequant::Pack::Lsb => "j",
        crate::dequant::Pack::Awq => "((j & ~7u) + (((j & 1u) << 2u) | ((j & 7u) >> 1u)))",
    };
    let load = |idx: &str| match a.scale {
        crate::Scalar::F32 => format!("*(device const float*)(s + {idx} * 4ul)"),
        crate::Scalar::Bf16 => format!("as_type<float>(uint(*(device const ushort*)(s + {idx} * 2ul)) << 16u)"),
        _ => format!("float(*(device const half*)(s + {idx} * 2ul))"),
    };
    format!(
        "constexpr constant uint AFF_BITS = {bits}u;\nconstexpr constant uint AFF_GROUP = {group}u;\nconstexpr constant ulong AFF_CHUNK_BYTES = {chunk}ul;\nconstexpr constant ulong AFF_PARAM_BYTES = {sb}ul;\nconstexpr constant uint AFF_PER = {per}u;\n\ninline uint aff_code(device const uint* cw, uint j) {{\n    uint at = {slot} * AFF_BITS;\n    uint lo = at >> 5u;\n    uint sh = at & 31u;\n    uint v = cw[lo] >> sh;\n    if (sh + AFF_BITS > 32u) {{\n        v |= cw[lo + 1u] << (32u - sh);\n    }}\n    return v & ((1u << AFF_BITS) - 1u);\n}}\n\ninline float aff_scale(device const uchar* s, ulong idx) {{\n    return {scale};\n}}\n\n",
        group = a.group,
        chunk = bits * 4,
        scale = load("idx"),
    )
}

fn affine_loop(a: &crate::dequant::Affine, nx: &Option<NormExprs>) -> String {
    let gpc = (a.group as usize / 32).max(1);
    let mut o = String::from(
        "    for (uint c = lane; c < K / 32u; c += 32u) {\n        float xc[32];\n        float xs = 0.0f;\n        for (uint j = 0u; j < 32u; j++) {\n            uint e = c * 32u + j;\n            float xv = x[e];\n",
    );
    match nx {
        Some(n) => o.push_str(&format!("            float wv = nw[e];\n            xc[j] = {};\n", n.staged)),
        None => o.push_str("            xc[j] = xv;\n"),
    }
    o.push_str("            xs += xc[j];\n        }\n        for (uint r = 0u; r < ROWS; r++) {\n");
    o.push_str("            device const uint* cw = (device const uint*)(w + base[r] + (ulong)c * AFF_CHUNK_BYTES);\n");
    o.push_str("            ulong prow = (ulong)(first + r) * AFF_PER * (K / AFF_GROUP);\n");
    o.push_str(&format!(
        "            uint g = c / {gpc}u;\n            float qx = 0.0f;\n            for (uint j = 0u; j < 32u; j++) {{\n                qx += float(aff_code(cw, j)) * xc[j];\n            }}\n"
    ));
    if a.bias.is_some() {
        o.push_str("            acc[r] += aff_scale(s, prow + g) * qx + aff_scale(s, prow + K / AFF_GROUP + g) * xs;\n");
    } else {
        o.push_str("            acc[r] += aff_scale(s, prow + g) * qx;\n");
    }
    o.push_str("        }\n    }\n");
    o
}

fn store(s: &MslGemvSpec) -> Result<String, String> {
    if s.epilogue == Epilogue::Act {
        return Ok(format!("        out[first / 2u] = {};\n", gated(s.act)?));
    }
    let bias = if s.bias { " + bias[first + r]" } else { "" };
    let value = if s.epilogue == Epilogue::Residual { format!("out[first + r] + (acc[r]{bias})") } else { format!("acc[r]{bias}") };
    Ok(format!("        for (uint r = 0u; r < ROWS; r++) {{\n            out[first + r] = {value};\n        }}\n"))
}

pub fn emit(t: &Target, s: &MslGemvSpec) -> Result<MslGemv, String> {
    if t.language != Language::Msl {
        return Err(format!("{}: the MSL gemv emitter cannot target {:?}", s.name, t.language));
    }
    let sgs = simdgroups(t);
    let threads = sgs * MSL_SIMD_WIDTH;
    t.check_msl(&s.name, threads, 0, &[Feature::Subgroups])?;
    if s.name.is_empty() || !s.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(format!("kernel name {:?} is not an identifier", s.name));
    }
    if (s.k != 0 && !s.k.is_multiple_of(LANE_ELEMS)) || s.rows == 0 || (s.n != 0 && !s.n.is_multiple_of(s.rows)) {
        return Err(format!("{}: bad gemv shape {}x{} with {} rows per simdgroup", s.name, s.n, s.k, s.rows));
    }
    if s.weights == Weights::Ggml && s.k != 0 && !s.k.is_multiple_of(SUPER_BLOCK) {
        return Err(format!("{}: ggml rows need k a multiple of {SUPER_BLOCK}, not {}", s.name, s.k));
    }
    if s.epilogue == Epilogue::Map || (s.epilogue == Epilogue::Act && (s.rows != 2 || s.bias)) {
        return Err(format!("{}: no MSL gemv emitter spells the {:?} epilogue with {} rows and bias {}", s.name, s.epilogue, s.rows, s.bias));
    }
    if let Weights::Affine(a) = s.weights
        && s.k != 0
    {
        a.validate(s.k).map_err(|e| format!("{}: {e}", s.name))?;
    }
    let bufs = buffers(s);
    let mut o = String::from("#include <metal_stdlib>\nusing namespace metal;\n\n");
    match s.weights {
        Weights::Affine(a) => o.push_str(&affine_helpers(&a)),
        _ => o.push_str(&crate::ggml::msl_decoder()),
    }
    o.push('\n');
    if s.weights == Weights::Ggml {
        o.push_str(crate::ggml::MSL_PACKED);
    }
    for c in constants(s) {
        let ty = if c.kind == ConstantKind::Uint { "uint" } else { "float" };
        o.push_str(&format!("constant {ty} {} [[function_constant({})]];\n", c.name, c.index));
    }
    if s.weights == Weights::Ggml {
        o.push_str(&format!(
            "constant bool WIDE_Q4_K = is_function_constant_defined(FORMAT) && FORMAT == {}u;\nconstant bool WIDE_Q6_K = is_function_constant_defined(FORMAT) && FORMAT == {}u;\n",
            FORMAT_Q4_K, FORMAT_Q6_K
        ));
    }
    o.push_str(&format!("constant bool ALIGNED = (K % {SUPER_BLOCK}u) == 0u;\nconstant uint WIDTH = K;\nconstant uint BLOCKS = (K + {}u) / {SUPER_BLOCK}u;\nconstexpr constant uint ROWS = {}u;\nconstexpr constant uint SIMDGROUPS = {sgs}u;\n\n", SUPER_BLOCK - 1, s.rows));
    o.push_str(&format!("kernel void {}(\n", s.name));
    for (i, b) in bufs.iter().enumerate() {
        let ty = match (b.name, b.write) {
            ("w", _) => "device const uchar*",
            ("rows", _) => "device const uint*",
            ("s", _) => "device const uchar*",
            (_, true) => "device float*",
            _ => "device const float*",
        };
        o.push_str(&format!("    {ty} {} [[buffer({i})]],\n", b.name));
    }
    o.push_str("    uint3 wid [[threadgroup_position_in_grid]],\n    uint sg [[simdgroup_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]]) {\n");
    o.push_str("    uint first = (wid.x * SIMDGROUPS + sg) * ROWS;\n    if (first >= N) {\n        return;\n    }\n");
    let nx = if normed(s) { Some(norm_exprs(&s.prologue)?) } else { None };
    if let Some(n) = &nx {
        o.push_str(&format!("    float ss = 0.0f;\n    for (uint i = lane; i < K; i += {MSL_SIMD_WIDTH}u) {{\n        float v = x[i];\n        ss += {};\n    }}\n    float total = simd_sum(ss);\n    float inv = {};\n", n.square, n.inv));
    }
    o.push_str("    float acc[ROWS];\n    ulong base[ROWS];\n    uint code[ROWS];\n    for (uint r = 0u; r < ROWS; r++) {\n        acc[r] = 0.0f;\n");
    o.push_str(row_setup(s.weights));
    o.push_str("    }\n");
    if let Weights::Affine(a) = s.weights {
        o.push_str(&affine_loop(&a, &nx));
    } else {
        let wide = s.weights == Weights::Ggml;
        if wide {
            let all_q4k = "WIDE_Q4_K";
            o.push_str(&format!("    if ({all_q4k}) {{\n        uint wib = lane >> 3u;\n        uint wj = (lane >> 1u) & 3u;\n        uint wh = lane & 1u;\n        for (uint sb = wib; sb < K / {SUPER_BLOCK}u; sb += 4u) {{\n            uint e0 = sb * {SUPER_BLOCK}u + 64u * wj + 16u * wh;\n            float xl[16];\n            float xh[16];\n            for (uint t = 0u; t < 16u; t++) {{\n"));
            for (name, off) in [("xl", ""), ("xh", " + 32u")] {
                o.push_str(&format!("                {{\n                    float xv = x[e0{off} + t];\n"));
                if let Some(n) = &nx {
                    o.push_str(&format!("                    float wv = nw[e0{off} + t];\n                    {name}[t] = {};\n", n.staged));
                } else {
                    o.push_str(&format!("                    {name}[t] = xv;\n"));
                }
                o.push_str("                }\n");
            }
            o.push_str("            }\n            for (uint r = 0u; r < ROWS; r++) {\n                acc[r] += dot16_q4_k(w, base[r] + (ulong)sb * 144ul, wj, wh, xl, xh);\n            }\n        }\n    } else {\n");
            let all_q6k = "WIDE_Q6_K";
            o.push_str(&format!("    if ({all_q6k}) {{\n        uint wib = lane >> 2u;\n        uint whr = (lane >> 1u) & 1u;\n        uint wlh = lane & 1u;\n        for (uint sb = wib; sb < K / {SUPER_BLOCK}u; sb += 8u) {{\n            uint e0 = sb * {SUPER_BLOCK}u + 128u * whr + 16u * wlh;\n            float xs[64];\n            for (uint t = 0u; t < 64u; t++) {{\n                uint e = e0 + 32u * (t / 16u) + (t % 16u);\n                float xv = x[e];\n"));
            if let Some(n) = &nx {
                o.push_str(&format!("                float wv = nw[e];\n                xs[t] = {};\n", n.staged));
            } else {
                o.push_str("                xs[t] = xv;\n");
            }
            o.push_str("            }\n            for (uint r = 0u; r < ROWS; r++) {\n                acc[r] += dot16_q6_k(w, base[r] + (ulong)sb * 224ul, whr, wlh, xs);\n            }\n        }\n    } else {\n");
        }
        o.push_str(&format!("    for (uint sb = 0u; sb < BLOCKS; sb++) {{\n        uint i0 = lane * {LANE_ELEMS}u;\n        uint e0 = sb * {SUPER_BLOCK}u + i0;\n        if (!ALIGNED && e0 >= K) {{\n            continue;\n        }}\n        float xc[{LANE_ELEMS}];\n        for (uint j = 0u; j < {LANE_ELEMS}u; j++) {{\n            float xv = x[e0 + j];\n"));
        if let Some(n) = &nx {
            o.push_str(&format!("            float wv = nw[e0 + j];\n            xc[j] = {};\n", n.staged));
        } else {
            o.push_str("            xc[j] = xv;\n");
        }
        o.push_str("        }\n        for (uint r = 0u; r < ROWS; r++) {\n");
        o.push_str(&format!("            ulong sbp = base[r] + (ulong)sb * {};\n", block_stride(s.weights)));
        o.push_str(&dot_body(s.weights));
        o.push_str("        }\n    }\n");
        if wide {
            o.push_str("    }\n    }\n");
        }
    }
    o.push_str("    for (uint r = 0u; r < ROWS; r++) {\n        acc[r] = simd_sum(acc[r]);\n    }\n    if (lane == 0u) {\n");
    o.push_str(&store(s)?);
    o.push_str("    }\n}\n");
    Ok(MslGemv { name: s.name.clone(), source: o, buffers: bufs, constants: constants(s), threads, rows_per_threadgroup: sgs as usize * s.rows })
}
