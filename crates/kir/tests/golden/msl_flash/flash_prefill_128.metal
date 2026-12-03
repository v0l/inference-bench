#include <metal_stdlib>
using namespace metal;

struct Params { uint a[8]; };

constant uint HEADS = 16u;
constant uint KV_HEADS = 8u;
constant uint HEAD_DIM = 128u;
constant uint QKV_ROW = 4096u;
constant uint GROUP = 2u;

kernel void flash_prefill(
    device const float* qkv [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shared[5152u];
    threadgroup float* kv = shared;
    threadgroup float* probs = shared + 4096u;
    threadgroup float* factor = probs + 1024u;
    uint pos0 = p.a[0];
    uint tokens = p.a[1];
    uint max_ctx = p.a[2];
    uint head = wid.x;
    uint qb = wid.y * 32u;
    uint kvh = head / GROUP;
    uint nkeys = pos0 + min(tokens, qb + 32u);
    ulong head_base = (ulong)kvh * max_ctx * HEAD_DIM;
    float scale = metal::rsqrt(float(HEAD_DIM));
    uint row = lane >> 2u;
    uint part = lane & 3u;
    uint fm = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    uint q0 = qb + sg * 8u;
    threadgroup float* sp = probs + sg * 256u;
    simdgroup_float8x8 qm[16];
    simdgroup_float8x8 acc[16];
    for (uint c = 0u; c < 16u; c++) {
        simdgroup_load(qm[c], qkv + (ulong)q0 * QKV_ROW + (ulong)head * HEAD_DIM + c * 8u, QKV_ROW);
        thread auto& e = qm[c].thread_elements();
        e[0] *= scale;
        e[1] *= scale;
        acc[c] = simdgroup_float8x8(0.0f);
    }
    float m = -3.0e38f;
    float l = 0.0f;
    uint qrow = q0 + row;
    uint qpos = pos0 + qrow;
    for (uint k0 = 0u; k0 < nkeys; k0 += 32u) {
        for (uint idx = tid; idx < 32u * HEAD_DIM; idx += 128u) {
            uint key = k0 + idx / HEAD_DIM;
            kv[idx] = key < nkeys ? k_cache[head_base + (ulong)key * HEAD_DIM + idx % HEAD_DIM] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < 4u; j++) {
            simdgroup_float8x8 s = simdgroup_float8x8(0.0f);
            for (uint c = 0u; c < 16u; c++) {
                simdgroup_float8x8 kt;
                simdgroup_load(kt, kv + j * 8u * HEAD_DIM + c * 8u, HEAD_DIM, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s, qm[c], kt, s);
            }
            simdgroup_store(s, sp + j * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float sv[8];
        float mx = -3.0e38f;
        for (uint u = 0u; u < 8u; u++) {
            uint at = part * 8u + u;
            bool live = qrow < tokens && k0 + at <= qpos;
            sv[u] = live ? sp[row * 32u + at] : -3.0e38f;
            mx = max(mx, sv[u]);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1u));
        mx = max(mx, simd_shuffle_xor(mx, 2u));
        float m_new = max(m, mx);
        float corr = metal::exp(m - m_new);
        float sum = 0.0f;
        for (uint u = 0u; u < 8u; u++) {
            uint at = part * 8u + u;
            bool live = qrow < tokens && k0 + at <= qpos;
            float pr = live ? metal::exp(sv[u] - m_new) : 0.0f;
            sp[row * 32u + at] = pr;
            sum += pr;
        }
        l = l * corr + sum;
        m = m_new;
        if (part == 0u) {
            factor[sg * 8u + row] = corr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 32u * HEAD_DIM; idx += 128u) {
            uint key = k0 + idx / HEAD_DIM;
            kv[idx] = key < nkeys ? v_cache[head_base + (ulong)key * HEAD_DIM + idx % HEAD_DIM] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float f = factor[sg * 8u + fm];
        for (uint c = 0u; c < 16u; c++) {
            thread auto& e = acc[c].thread_elements();
            e[0] *= f;
            e[1] *= f;
        }
        for (uint j = 0u; j < 4u; j++) {
            simdgroup_float8x8 pm;
            simdgroup_load(pm, sp + j * 8u, 32u);
            for (uint c = 0u; c < 16u; c++) {
                simdgroup_float8x8 vm;
                simdgroup_load(vm, kv + j * 8u * HEAD_DIM + c * 8u, HEAD_DIM);
                simdgroup_multiply_accumulate(acc[c], pm, vm, acc[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float total = l;
    total += simd_shuffle_xor(total, 1u);
    total += simd_shuffle_xor(total, 2u);
    if (part == 0u) {
        factor[sg * 8u + row] = total > 0.0f ? 1.0f / total : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float inv = factor[sg * 8u + fm];
    for (uint c = 0u; c < 16u; c++) {
        thread auto& e = acc[c].thread_elements();
        e[0] *= inv;
        e[1] *= inv;
        simdgroup_store(acc[c], kv + sg * 8u * HEAD_DIM + c * 8u, HEAD_DIM);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 32u * HEAD_DIM; idx += 128u) {
        uint q = qb + idx / HEAD_DIM;
        if (q < tokens) {
            out[((ulong)q * HEADS + head) * HEAD_DIM + idx % HEAD_DIM] = kv[idx];
        }
    }
}
