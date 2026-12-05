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

inline float inv_freq(uint i) {
    float f = 1.0f / metal::pow(THETA, float(2u * i) / float(ROT));
    if (ROPE_KIND == 1u) {
        f = f / ROPE_FACTOR;
    } else if (ROPE_KIND == 2u) {
        float wavelen = 6.283185307179586f / f;
        float low = ROPE_ORIG_POS / ROPE_LOW_FREQ;
        float high = ROPE_ORIG_POS / ROPE_HIGH_FREQ;
        if (wavelen > low) {
            f = f / ROPE_FACTOR;
        } else if (wavelen >= high) {
            float sm = (ROPE_ORIG_POS / wavelen - ROPE_LOW_FREQ) / (ROPE_HIGH_FREQ - ROPE_LOW_FREQ);
            f = (1.0f - sm) * f / ROPE_FACTOR + sm * f;
        }
    } else if (ROPE_KIND == 3u) {
        float ramp = metal::clamp((float(i) - ROPE_LOW_FREQ) / (ROPE_HIGH_FREQ - ROPE_LOW_FREQ), 0.0f, 1.0f);
        f = ramp * f / ROPE_FACTOR + (1.0f - ramp) * f;
    }
    return f;
}

kernel void rope(
    device float* qkv [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device float* k_cache [[buffer(3)]],
    device float* v_cache [[buffer(4)]],
    constant Params& p [[buffer(5)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]) {
    threadgroup float red[128];
    threadgroup float vec_s[HEAD_DIM];
    uint li = lid.x;
    uint head = wid.x;
    uint row = wid.y;
    uint pos = p.a[0] + row;
    bool is_q = head < HEADS;
    bool is_k = !is_q && head < HEADS + KV_HEADS;
    ulong at = (ulong)row * QKV_ROW + head * HEAD_DIM;
    float ss = 0.0f;
    for (uint d = li; d < HEAD_DIM; d += 128u) {
        float v = qkv[at + d];
        vec_s[d] = v;
        ss += v * v;
    }
    red[lid.x] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (lid.x < s) {
            red[lid.x] += red[lid.x + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float total = red[0];
    float inv = metal::rsqrt(total / float(HEAD_DIM) + EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (QK_NORM && (is_q || is_k)) {
        for (uint d = li; d < HEAD_DIM; d += 128u) {
            float w = is_q ? q_norm[d] : k_norm[d];
            vec_s[d] = w * (vec_s[d] * inv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint hr = ROT / 2u;
    for (uint d = li; d < HEAD_DIM; d += 128u) {
        float v = vec_s[d];
        if ((is_q || is_k) && d < ROT) {
            uint i = d < hr ? d : d - hr;
            float angle = float(pos) * inv_freq(i);
            float c = metal::cos(angle) * ROPE_MSCALE;
            float sn = metal::sin(angle) * ROPE_MSCALE;
            if (d < hr) {
                v = vec_s[d] * c - vec_s[d + hr] * sn;
            } else {
                v = vec_s[d] * c + vec_s[d - hr] * sn;
            }
        }
        if (is_q) {
            qkv[at + d] = v;
        } else {
            uint kvh = is_k ? head - HEADS : head - HEADS - KV_HEADS;
            ulong slot = ((ulong)kvh * MAX_CTX + pos) * HEAD_DIM + d;
            if (is_k) {
                k_cache[slot] = v;
            } else {
                v_cache[slot] = v;
            }
        }
    }
}
