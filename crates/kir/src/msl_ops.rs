use crate::BlockSum;
use crate::layout::Dialect;
use crate::ops::WgslShape;
use crate::prims::{Prim, PrimKernel, RowSource, WGSL_ELEMENT_SPAN, gumbel};
use std::fmt::Write as _;

pub const MSL_ROPE_THREADS: u32 = 128;
const NEG_INF: &str = "-3.0e38f";
const PRELUDE: &str = "#include <metal_stdlib>\nusing namespace metal;\n#pragma METAL fp contract(off)\n\nstruct Params { uint a[8]; };\n\n";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MslOp {
    Embed,
    Rope,
    Bias,
    Argmax,
    Dequant,
}

fn header(name: &str, buffers: &[(&str, &str)]) -> String {
    let mut s = format!("kernel void {name}(\n");
    for (i, (n, ty)) in buffers.iter().enumerate() {
        let _ = writeln!(s, "    {ty} {n} [[buffer({i})]],");
    }
    let _ = writeln!(s, "    constant Params& p [[buffer({})]],", buffers.len());
    s.push_str("    uint3 wid [[threadgroup_position_in_grid]],\n    uint3 lid [[thread_position_in_threadgroup]],\n    uint3 gid [[thread_position_in_grid]]) {\n");
    s
}

fn float_lit(v: f64) -> String {
    format!("{v:e}f")
}

pub fn prim(k: &PrimKernel) -> Result<String, String> {
    let body = match k.prim {
        Prim::AddBias => bias(k.name),
        Prim::Embed { width, scale, source } => embed(k.name, width, scale, source),
        Prim::Sample { vocab } => sample(k.name, vocab, k.threads),
        Prim::DequantRows => dequant_rows(k.name),
        p => return Err(format!("{}: no Msl lowering for {p:?}", k.name)),
    };
    Ok(body)
}

fn needs_decoder(prim: &Prim) -> bool {
    matches!(prim, Prim::Embed { source: RowSource::Ggml, .. } | Prim::DequantRows)
}

pub fn prim_module(k: &PrimKernel) -> Result<String, String> {
    let mut s = String::from(PRELUDE);
    if needs_decoder(&k.prim) {
        s.push_str(&crate::ggml::msl_decoder());
        s.push('\n');
    }
    if matches!(k.prim, Prim::Sample { .. }) {
        s.push_str(&gumbel(Dialect::Msl));
        s.push('\n');
    }
    s.push_str(&prim(k)?);
    Ok(s)
}

fn bias(name: &str) -> String {
    let mut s = header(name, &[("y", "device float*"), ("bias", "device const float*")]);
    let _ = write!(
        s,
        "    uint idx = gid.x + gid.y * {WGSL_ELEMENT_SPAN}u;
    if (idx >= p.a[0] * p.a[1]) {{
        return;
    }}
    y[idx] = y[idx] + bias[idx % p.a[1]];
}}
"
    );
    s
}

fn embed(name: &str, width: usize, scale: f64, source: RowSource) -> String {
    let scaled = if scale == 1.0 { String::new() } else { format!(" * {}", float_lit(scale)) };
    match source {
        RowSource::Ggml => {
            let mut s = header(name, &[("tokens", "device const uint*"), ("wdata", "device const uchar*"), ("rows", "device const uint*"), ("x", "device float*")]);
            let _ = write!(
                s,
                "    uint t = wid.x;
    uint entry = rows[tokens[p.a[1] + t]];
    ulong base = (ulong)(entry >> 3u) * 16ul;
    uint code = entry & 7u;
    for (uint c = lid.x; c < {width}u; c += 256u) {{
        x[(p.a[0] + t) * {width}u + c] = dequant_at(wdata, base, code, c){scaled};
    }}
}}
"
            );
            s
        }
        RowSource::Bf16 => {
            let mut s = header(name, &[("tokens", "device const uint*"), ("table", "device const ushort*"), ("x", "device float*")]);
            let _ = write!(
                s,
                "    uint t = wid.x;
    ulong row = (ulong)tokens[p.a[1] + t] * {width}u;
    for (uint c = lid.x; c < {width}u; c += 256u) {{
        x[(p.a[0] + t) * {width}u + c] = as_type<float>((uint)table[row + c] << 16u){scaled};
    }}
}}
"
            );
            s
        }
    }
}

fn dequant_rows(name: &str) -> String {
    let mut s = header(name, &[("wdata", "device const uchar*"), ("rows", "device const uint*"), ("out", "device float*")]);
    let _ = write!(
        s,
        "    uint idx = gid.x + gid.y * {WGSL_ELEMENT_SPAN}u;
    uint nrows = p.a[0];
    uint cols = p.a[1];
    if (idx >= nrows * cols) {{
        return;
    }}
    uint r = idx / cols;
    uint c = idx % cols;
    uint entry = rows[r];
    out[idx] = dequant_at(wdata, (ulong)(entry >> 3u) * 16ul, entry & 7u, c);
}}
"
    );
    s
}

fn sample(name: &str, vocab: usize, threads: u32) -> String {
    let mut s = header(name, &[("logits", "device const float*"), ("tokens", "device uint*")]);
    let _ = write!(
        s,
        "    threadgroup float best_v[{threads}];
    threadgroup uint best_i[{threads}];
    uint li = lid.x;
    ulong row = (ulong)p.a[0] * {vocab}u;
    float inv_temp = as_type<float>(p.a[1]);
    float bv = {NEG_INF};
    uint bi = 0u;
    for (uint i = li; i < {vocab}u; i += {threads}u) {{
        float v = logits[row + i];
        if (inv_temp > 0.0f) {{
            v = v * inv_temp + gumbel(p.a[2], p.a[3], i);
        }}
        if (v > bv) {{
            bv = v;
            bi = i;
        }}
    }}
{tree}    if (li == 0u) {{
        tokens[p.a[4]] = best_i[0];
    }}
}}
",
        tree = crate::prims::argmax_tree(Dialect::Msl, &format!("{}u", threads / 2)),
    );
    s
}

fn constants(s: &WgslShape) -> String {
    let f = |v: f64| float_lit(v);
    let mut o = String::new();
    let u = |o: &mut String, n: &str, v: usize| {
        let _ = writeln!(o, "constant uint {n} = {v}u;");
    };
    u(&mut o, "HIDDEN", s.hidden);
    u(&mut o, "VOCAB", s.vocab);
    u(&mut o, "HEADS", s.heads);
    u(&mut o, "KV_HEADS", s.kv_heads);
    u(&mut o, "HEAD_DIM", s.head_dim);
    u(&mut o, "MAX_CTX", s.max_ctx);
    u(&mut o, "QKV_ROW", s.qkv_row);
    u(&mut o, "ROT", s.rotary_dim);
    let _ = writeln!(o, "constant bool QK_NORM = {};", s.qk_norm);
    let _ = writeln!(o, "constant uint ROPE_KIND = {}u;", s.rope_kind);
    for (n, v) in [
        ("EPS", s.eps),
        ("THETA", s.theta),
        ("ROPE_FACTOR", s.rope_factor),
        ("ROPE_LOW_FREQ", s.rope_low),
        ("ROPE_HIGH_FREQ", s.rope_high),
        ("ROPE_ORIG_POS", s.rope_original),
        ("ROPE_MSCALE", s.rope_mscale),
    ] {
        let _ = writeln!(o, "constant float {n} = {};", f(v));
    }
    o
}

fn rope(s: &WgslShape) -> String {
    let t = MSL_ROPE_THREADS;
    let mut o = String::from(PRELUDE);
    o.push_str(&constants(s));
    o.push('\n');
    o.push_str(&crate::rope::inv_freq_fn(Dialect::Msl, &[1, 2, 3]));
    o.push('\n');
    o.push_str(&header("rope", &[("qkv", "device float*"), ("q_norm", "device const float*"), ("k_norm", "device const float*"), ("k_cache", "device float*"), ("v_cache", "device float*")]));
    let _ = write!(
        o,
        "    threadgroup float red[{t}];
    threadgroup float vec_s[HEAD_DIM];
    uint li = lid.x;
    uint head = wid.x;
    uint row = wid.y;
    uint pos = p.a[0] + row;
    bool is_q = head < HEADS;
    bool is_k = !is_q && head < HEADS + KV_HEADS;
    ulong at = (ulong)row * QKV_ROW + head * HEAD_DIM;
    float ss = 0.0f;
    for (uint d = li; d < HEAD_DIM; d += {t}u) {{
        float v = qkv[at + d];
        vec_s[d] = v;
        ss += v * v;
    }}
{sum}    float inv = metal::rsqrt(total / float(HEAD_DIM) + EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (QK_NORM && (is_q || is_k)) {{
        for (uint d = li; d < HEAD_DIM; d += {t}u) {{
            float w = is_q ? q_norm[d] : k_norm[d];
            vec_s[d] = w * (vec_s[d] * inv);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    uint hr = ROT / 2u;
    for (uint d = li; d < HEAD_DIM; d += {t}u) {{
        float v = vec_s[d];
        if ((is_q || is_k) && d < ROT) {{
            uint i = d < hr ? d : d - hr;
            float angle = float(pos) * inv_freq(i);
            float c = metal::cos(angle) * ROPE_MSCALE;
            float sn = metal::sin(angle) * ROPE_MSCALE;
            if (d < hr) {{
                v = vec_s[d] * c - vec_s[d + hr] * sn;
            }} else {{
                v = vec_s[d] * c + vec_s[d - hr] * sn;
            }}
        }}
        if (is_q) {{
            qkv[at + d] = v;
        }} else {{
            uint kvh = is_k ? head - HEADS : head - HEADS - KV_HEADS;
            ulong slot = ((ulong)kvh * MAX_CTX + pos) * HEAD_DIM + d;
            if (is_k) {{
                k_cache[slot] = v;
            }} else {{
                v_cache[slot] = v;
            }}
        }}
    }}
}}
",
        sum = crate::msl::reduce(t, BlockSum::SharedTree, "total"),
    );
    o
}

pub fn emit_op(op: MslOp, s: &WgslShape) -> Result<String, String> {
    let t = crate::Target::named("apple7").ok_or("no apple7 target")?;
    let one = |name: &'static str, p: Prim| PrimKernel::new(&t, name, p).and_then(|k| prim_module(&k));
    match op {
        MslOp::Embed => one("embed", Prim::Embed { width: s.hidden, scale: 1.0, source: RowSource::Ggml }),
        MslOp::Rope => Ok(rope(s)),
        MslOp::Bias => one("bias", Prim::AddBias),
        MslOp::Argmax => one("argmax", Prim::Sample { vocab: s.vocab }),
        MslOp::Dequant => one("dequant", Prim::DequantRows),
    }
}
