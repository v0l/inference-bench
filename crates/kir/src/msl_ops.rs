use crate::BlockSum;
use crate::layout::Dialect;
use crate::ops::WgslShape;
use crate::prims::{Prim, PrimKernel, RowSource, gumbel};
use std::fmt::Write as _;

pub const MSL_ROPE_THREADS: u32 = 128;
pub const MSL_DECODE_SIMDGROUPS: u32 = 8;
pub const MSL_DECODE_THREADS: u32 = MSL_DECODE_SIMDGROUPS * crate::MSL_SIMD_WIDTH;
const NEG_INF: &str = "-3.0e38f";
const PRELUDE: &str = "#include <metal_stdlib>\nusing namespace metal;\n#pragma METAL fp contract(off)\n\nstruct Params { uint a[8]; };\n\n";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MslOp {
    Embed,
    Rope,
    FlashDecode,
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
        Prim::AddBias => bias(k.name, k.target.element_span()),
        Prim::Embed { width, scale, source } => embed(k.name, width, scale, source),
        Prim::Sample { vocab } => sample(k.name, vocab, k.threads),
        Prim::DequantRows => dequant_rows(k.name, k.target.element_span()),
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
        s.push_str(&gumbel(Dialect::Msl).expect("MSL has a gumbel"));
        s.push('\n');
    }
    s.push_str(&prim(k)?);
    Ok(s)
}

fn bias(name: &str, span: u32) -> String {
    let mut s = header(name, &[("y", "device float*"), ("bias", "device const float*")]);
    let _ = write!(
        s,
        "    uint idx = gid.x + gid.y * {span}u;
    if (idx >= p.a[0] * p.a[1]) {{
        return;
    }}
    y[idx] = y[idx] + bias[idx % p.a[1]];
}}
",
        span = span,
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

fn dequant_rows(name: &str, span: u32) -> String {
    let mut s = header(name, &[("wdata", "device const uchar*"), ("rows", "device const uint*"), ("out", "device float*")]);
    let _ = write!(
        s,
        "    uint idx = gid.x + gid.y * {span}u;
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
",
        span = span,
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

fn flash_decode(s: &WgslShape) -> Result<String, String> {
    if s.head_dim == 0 || !s.head_dim.is_multiple_of(16) || s.head_dim as u32 > MSL_DECODE_THREADS || !s.heads.is_multiple_of(s.kv_heads.max(1)) {
        return Err(format!("flash_decode: head_dim {} must be a multiple of 16 and at most {MSL_DECODE_THREADS}, heads a multiple of kv heads", s.head_dim));
    }
    let nsg = MSL_DECODE_SIMDGROUPS;
    let mut o = String::from(PRELUDE);
    o.push_str(&constants(s));
    let _ = writeln!(o, "constant uint GROUP = {}u;", s.heads / s.kv_heads);
    o.push('\n');
    o.push_str(&header("flash_decode", &[("qkv", "device const float*"), ("k_cache", "device const float4*"), ("v_cache", "device const float4*"), ("out", "device float*")]));
    let _ = write!(
        o,
        "    constexpr uint HD4 = HEAD_DIM / 4u;
    constexpr uint HPL = HD4 / 4u;
    constexpr uint NSG = {nsg}u;
    threadgroup float sm_m[NSG];
    threadgroup float sm_l[NSG];
    threadgroup float sm_acc[NSG * HEAD_DIM];
    uint li = lid.x;
    uint head = wid.x;
    uint g = li / 32u;
    uint lane = li % 32u;
    uint slot = lane / 4u;
    uint part = lane % 4u;
    uint kvh = head / GROUP;
    uint len = p.a[0] + wid.y + 1u;
    ulong head_base4 = (ulong)kvh * MAX_CTX * HD4;
    float scale = metal::rsqrt(float(HEAD_DIM));
    float4 q[HPL];
    for (uint i = 0u; i < HPL; i++) {{
        ulong qb = (ulong)wid.y * QKV_ROW + (ulong)head * HEAD_DIM + (part * HPL + i) * 4u;
        q[i] = float4(qkv[qb], qkv[qb + 1u], qkv[qb + 2u], qkv[qb + 3u]) * scale;
    }}
    float4 acc[HPL];
    for (uint i = 0u; i < HPL; i++) {{
        acc[i] = float4(0.0f);
    }}
    float m = {NEG_INF};
    float l = 0.0f;
    for (uint key0 = g * 8u; key0 < len; key0 += NSG * 8u) {{
        uint key = key0 + slot;
        bool live = key < len;
        ulong kb = head_base4 + (ulong)(live ? key : 0u) * HD4 + part * HPL;
        float4 dots = float4(0.0f);
        for (uint i = 0u; i < HPL; i++) {{
            dots += q[i] * k_cache[kb + i];
        }}
        float sc = dots.x + dots.y + dots.z + dots.w;
        sc += simd_shuffle_xor(sc, 1u);
        sc += simd_shuffle_xor(sc, 2u);
        if (!live) {{
            sc = {NEG_INF};
        }}
        float m_new = max(m, simd_max(sc));
        float corr = metal::exp(m - m_new);
        float pr = live ? metal::exp(sc - m_new) : 0.0f;
        l = l * corr + pr;
        for (uint i = 0u; i < HPL; i++) {{
            acc[i] = acc[i] * corr + pr * v_cache[kb + i];
        }}
        m = m_new;
    }}
    for (uint i = 0u; i < HPL; i++) {{
        float4 a = acc[i];
        a += simd_shuffle_xor(a, 4u);
        a += simd_shuffle_xor(a, 8u);
        a += simd_shuffle_xor(a, 16u);
        acc[i] = a;
    }}
    float l_total = simd_sum(l) * 0.25f;
    if (slot == 0u) {{
        for (uint i = 0u; i < HPL; i++) {{
            uint at = g * HEAD_DIM + (part * HPL + i) * 4u;
            sm_acc[at] = acc[i].x;
            sm_acc[at + 1u] = acc[i].y;
            sm_acc[at + 2u] = acc[i].z;
            sm_acc[at + 3u] = acc[i].w;
        }}
    }}
    if (lane == 0u) {{
        sm_m[g] = m;
        sm_l[g] = l_total;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li < HEAD_DIM) {{
        float big = {NEG_INF};
        for (uint j = 0u; j < NSG; j++) {{
            big = max(big, sm_m[j]);
        }}
        float num = 0.0f;
        float den = 0.0f;
        for (uint j = 0u; j < NSG; j++) {{
            float w = metal::exp(sm_m[j] - big);
            num += w * sm_acc[j * HEAD_DIM + li];
            den += w * sm_l[j];
        }}
        out[((ulong)wid.y * HEADS + head) * HEAD_DIM + li] = num / den;
    }}
}}
"
    );
    Ok(o)
}

pub fn decode_smem_bytes(head_dim: usize) -> u32 {
    (MSL_DECODE_SIMDGROUPS as usize * (2 + head_dim) * 4) as u32
}

pub fn op_launch(op: MslOp, s: &WgslShape) -> Result<(u32, u32), String> {
    let t = crate::Target::named("apple7").ok_or("no apple7 target")?;
    let prim = |p: Prim| PrimKernel::new(&t, "op", p).map(|k| (k.threads, k.smem_bytes()));
    match op {
        MslOp::Embed => prim(Prim::Embed { width: s.hidden, scale: 1.0, source: RowSource::Ggml }),
        MslOp::Rope => Ok((MSL_ROPE_THREADS, (MSL_ROPE_THREADS as usize + s.head_dim) as u32 * 4)),
        MslOp::FlashDecode => Ok((MSL_DECODE_THREADS, decode_smem_bytes(s.head_dim))),
        MslOp::Bias => prim(Prim::AddBias),
        MslOp::Argmax => prim(Prim::Sample { vocab: s.vocab }),
        MslOp::Dequant => prim(Prim::DequantRows),
    }
}

pub fn emit_op(op: MslOp, s: &WgslShape) -> Result<String, String> {
    let t = crate::Target::named("apple7").ok_or("no apple7 target")?;
    let one = |name: &'static str, p: Prim| PrimKernel::new(&t, name, p).and_then(|k| prim_module(&k));
    match op {
        MslOp::Embed => one("embed", Prim::Embed { width: s.hidden, scale: 1.0, source: RowSource::Ggml }),
        MslOp::Rope => Ok(rope(s)),
        MslOp::FlashDecode => flash_decode(s),
        MslOp::Bias => one("bias", Prim::AddBias),
        MslOp::Argmax => one("argmax", Prim::Sample { vocab: s.vocab }),
        MslOp::Dequant => one("dequant", Prim::DequantRows),
    }
}
