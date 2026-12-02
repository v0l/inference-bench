#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

struct Params { uint a[8]; };

constant uint HIDDEN = 1024u;
constant uint VOCAB = 151936u;
constant uint HEADS = 16u;
constant uint KV_HEADS = 8u;
constant uint HEAD_DIM = 128u;
constant uint MAX_CTX = 4096u;
constant uint QKV_ROW = 4096u;
constant uint ROT = 128u;
constant bool QK_NORM = true;
constant uint ROPE_KIND = 0u;
constant float EPS = 1e-6f;
constant float THETA = 1e6f;
constant float ROPE_FACTOR = 4e0f;
constant float ROPE_LOW_FREQ = 1e0f;
constant float ROPE_HIGH_FREQ = 4e0f;
constant float ROPE_ORIG_POS = 8.192e3f;
constant float ROPE_MSCALE = 1e0f;
constant uint GROUP = 2u;

kernel void flash_decode(
    device const float* qkv [[buffer(0)]],
    device const float4* k_cache [[buffer(1)]],
    device const float4* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]) {
    constexpr uint HD4 = HEAD_DIM / 4u;
    constexpr uint HPL = HD4 / 4u;
    constexpr uint NSG = 8u;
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
    for (uint i = 0u; i < HPL; i++) {
        ulong qb = (ulong)wid.y * QKV_ROW + (ulong)head * HEAD_DIM + (part * HPL + i) * 4u;
        q[i] = float4(qkv[qb], qkv[qb + 1u], qkv[qb + 2u], qkv[qb + 3u]) * scale;
    }
    float4 acc[HPL];
    for (uint i = 0u; i < HPL; i++) {
        acc[i] = float4(0.0f);
    }
    float m = -3.0e38f;
    float l = 0.0f;
    for (uint key0 = g * 8u; key0 < len; key0 += NSG * 8u) {
        uint key = key0 + slot;
        bool live = key < len;
        ulong kb = head_base4 + (ulong)(live ? key : 0u) * HD4 + part * HPL;
        float4 dots = float4(0.0f);
        for (uint i = 0u; i < HPL; i++) {
            dots += q[i] * k_cache[kb + i];
        }
        float sc = dots.x + dots.y + dots.z + dots.w;
        sc += simd_shuffle_xor(sc, 1u);
        sc += simd_shuffle_xor(sc, 2u);
        if (!live) {
            sc = -3.0e38f;
        }
        float m_new = max(m, simd_max(sc));
        float corr = metal::exp(m - m_new);
        float pr = live ? metal::exp(sc - m_new) : 0.0f;
        l = l * corr + pr;
        for (uint i = 0u; i < HPL; i++) {
            acc[i] = acc[i] * corr + pr * v_cache[kb + i];
        }
        m = m_new;
    }
    for (uint i = 0u; i < HPL; i++) {
        float4 a = acc[i];
        a += simd_shuffle_xor(a, 4u);
        a += simd_shuffle_xor(a, 8u);
        a += simd_shuffle_xor(a, 16u);
        acc[i] = a;
    }
    float l_total = simd_sum(l) * 0.25f;
    if (slot == 0u) {
        for (uint i = 0u; i < HPL; i++) {
            uint at = g * HEAD_DIM + (part * HPL + i) * 4u;
            sm_acc[at] = acc[i].x;
            sm_acc[at + 1u] = acc[i].y;
            sm_acc[at + 2u] = acc[i].z;
            sm_acc[at + 3u] = acc[i].w;
        }
    }
    if (lane == 0u) {
        sm_m[g] = m;
        sm_l[g] = l_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li < HEAD_DIM) {
        float big = -3.0e38f;
        for (uint j = 0u; j < NSG; j++) {
            big = max(big, sm_m[j]);
        }
        float num = 0.0f;
        float den = 0.0f;
        for (uint j = 0u; j < NSG; j++) {
            float w = metal::exp(sm_m[j] - big);
            num += w * sm_acc[j * HEAD_DIM + li];
            den += w * sm_l[j];
        }
        out[((ulong)wid.y * HEADS + head) * HEAD_DIM + li] = num / den;
    }
}
