use crate::attention::{AttentionKernel, Family};
use crate::{Language, MSL_SIMD_WIDTH};

pub const QUERIES: usize = 32;
pub const SIMDGROUPS: usize = QUERIES / 8;
pub const KEYS: usize = 32;
pub const MAX_HEAD_DIM: usize = 128;
const NEG_INF: &str = "-3.0e38f";

pub fn geometry(head_dim: usize) -> (u32, u32) {
    let threads = (SIMDGROUPS as u32) * MSL_SIMD_WIDTH;
    let tile = (QUERIES * head_dim).max(KEYS * head_dim);
    let probs = SIMDGROUPS * 8 * KEYS;
    let rows = SIMDGROUPS * 8;
    (threads, ((tile + probs + rows) * 4) as u32)
}

pub fn bindings() -> [&'static str; 4] {
    ["qkv", "k_cache", "v_cache", "out"]
}

pub fn emit(k: &AttentionKernel) -> Result<String, String> {
    k.validate().map_err(|e| e.to_string())?;
    if k.family != Family::FlashSimdgroup || k.target.language != Language::Msl {
        return Err(format!("{}: block {} has no MSL flash lowering", k.family.block(), k.family.block()));
    }
    let s = &k.shape;
    let hd = s.head_dim;
    let blocks = hd / 8;
    let key_groups = KEYS / 8;
    let tile = QUERIES.max(KEYS) * hd;
    let probs = SIMDGROUPS * 8 * KEYS;
    let threads = k.threads as usize;
    let mut o = String::from("#include <metal_stdlib>\nusing namespace metal;\n\nstruct Params { uint a[8]; };\n\n");
    o.push_str(&format!(
        "constant uint HEADS = {}u;\nconstant uint KV_HEADS = {}u;\nconstant uint HEAD_DIM = {hd}u;\nconstant uint QKV_ROW = {}u;\nconstant uint GROUP = {}u;\n\n",
        s.heads,
        s.kv_heads,
        s.qkv_row,
        s.heads / s.kv_heads
    ));
    o.push_str(
        "kernel void flash_prefill(
    device const float* qkv [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {\n",
    );
    o.push_str(&format!(
        "    threadgroup float shared[{total}u];
    threadgroup float* kv = shared;
    threadgroup float4* kv4 = (threadgroup float4*)shared;
    threadgroup float* probs = shared + {tile}u;
    threadgroup float* factor = probs + {probs}u;
    uint pos0 = p.a[0];
    uint tokens = p.a[1];
    uint max_ctx = p.a[2];
    uint head = wid.x;
    uint qb = wid.y * {QUERIES}u;
    uint kvh = head / GROUP;
    uint nkeys = pos0 + min(tokens, qb + {QUERIES}u);
    ulong head_base = (ulong)kvh * max_ctx * HEAD_DIM;
    float scale = metal::rsqrt(float(HEAD_DIM));
    uint row = lane >> 2u;
    uint part = lane & 3u;
    uint fm = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint q0 = qb + sg * 8u;
    threadgroup float* sp = probs + sg * {sp}u;
    simdgroup_float8x8 qm[{blocks}];
    simdgroup_float8x8 acc[{blocks}];
    for (uint c = 0u; c < {blocks}u; c++) {{
        simdgroup_load(qm[c], qkv + (ulong)q0 * QKV_ROW + (ulong)head * HEAD_DIM + c * 8u, QKV_ROW);
        thread auto& e = qm[c].thread_elements();
        e[0] *= scale;
        e[1] *= scale;
        acc[c] = simdgroup_float8x8(0.0f);
    }}
    float m = {NEG_INF};
    float l = 0.0f;
    uint qrow = q0 + row;
    uint qpos = pos0 + qrow;
    for (uint k0 = 0u; k0 < nkeys; k0 += {KEYS}u) {{
        for (uint idx = tid; idx < {KEYS}u * HEAD_DIM / 4u; idx += {threads}u) {{
            uint key = k0 + idx / (HEAD_DIM / 4u);
            kv4[idx] = key < nkeys ? ((device const float4*)(k_cache + head_base + (ulong)key * HEAD_DIM))[idx % (HEAD_DIM / 4u)] : float4(0.0f);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < {key_groups}u; j++) {{
            simdgroup_float8x8 s = simdgroup_float8x8(0.0f);
            for (uint c = 0u; c < {blocks}u; c++) {{
                simdgroup_float8x8 kt;
                simdgroup_load(kt, kv + j * 8u * HEAD_DIM + c * 8u, HEAD_DIM, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s, qm[c], kt, s);
            }}
            simdgroup_store(s, sp + j * 8u, {KEYS}u);
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float sv[8];
        float mx = {NEG_INF};
        for (uint u = 0u; u < 8u; u++) {{
            uint at = part * 8u + u;
            bool live = qrow < tokens && k0 + at <= qpos;
            sv[u] = live ? sp[row * {KEYS}u + at] : {NEG_INF};
            mx = max(mx, sv[u]);
        }}
        mx = max(mx, simd_shuffle_xor(mx, 1u));
        mx = max(mx, simd_shuffle_xor(mx, 2u));
        float m_new = max(m, mx);
        float corr = metal::exp(m - m_new);
        float sum = 0.0f;
        for (uint u = 0u; u < 8u; u++) {{
            uint at = part * 8u + u;
            bool live = qrow < tokens && k0 + at <= qpos;
            float pr = live ? metal::exp(sv[u] - m_new) : 0.0f;
            sp[row * {KEYS}u + at] = pr;
            sum += pr;
        }}
        l = l * corr + sum;
        m = m_new;
        if (part == 0u) {{
            factor[sg * 8u + row] = corr;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < {KEYS}u * HEAD_DIM / 4u; idx += {threads}u) {{
            uint key = k0 + idx / (HEAD_DIM / 4u);
            kv4[idx] = key < nkeys ? ((device const float4*)(v_cache + head_base + (ulong)key * HEAD_DIM))[idx % (HEAD_DIM / 4u)] : float4(0.0f);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float f = factor[sg * 8u + fm];
        for (uint c = 0u; c < {blocks}u; c++) {{
            thread auto& e = acc[c].thread_elements();
            e[0] *= f;
            e[1] *= f;
        }}
        for (uint j = 0u; j < {key_groups}u; j++) {{
            simdgroup_float8x8 pm;
            simdgroup_load(pm, sp + j * 8u, {KEYS}u);
            for (uint c = 0u; c < {blocks}u; c++) {{
                simdgroup_float8x8 vm;
                simdgroup_load(vm, kv + j * 8u * HEAD_DIM + c * 8u, HEAD_DIM);
                simdgroup_multiply_accumulate(acc[c], pm, vm, acc[c]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    float total = l;
    total += simd_shuffle_xor(total, 1u);
    total += simd_shuffle_xor(total, 2u);
    if (part == 0u) {{
        factor[sg * 8u + row] = total > 0.0f ? 1.0f / total : 0.0f;
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float inv = factor[sg * 8u + fm];
    for (uint c = 0u; c < {blocks}u; c++) {{
        thread auto& e = acc[c].thread_elements();
        e[0] *= inv;
        e[1] *= inv;
        simdgroup_store(acc[c], kv + sg * 8u * HEAD_DIM + c * 8u, HEAD_DIM);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < {QUERIES}u * HEAD_DIM; idx += {threads}u) {{
        uint q = qb + idx / HEAD_DIM;
        if (q < tokens) {{
            out[((ulong)q * HEADS + head) * HEAD_DIM + idx % HEAD_DIM] = kv[idx];
        }}
    }}
}}
",
        total = tile + probs + SIMDGROUPS * 8,
        sp = 8 * KEYS,
    ));
    Ok(o)
}
