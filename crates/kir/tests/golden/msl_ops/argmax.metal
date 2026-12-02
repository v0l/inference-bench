#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

struct Params { uint a[8]; };

inline float gumbel(uint seed, uint step, uint i) {
    uint x = seed * 747796405u + step * 2891336453u + i * 2246822519u + 1u;
    x ^= x >> 16u; x *= 2246822507u; x ^= x >> 13u; x *= 3266489909u; x ^= x >> 16u;
    float u = (float(x >> 8u) + 0.5f) / 16777216.0f;
    return -metal::log(-metal::log(u));
}

kernel void argmax(
    device const float* logits [[buffer(0)]],
    device uint* tokens [[buffer(1)]],
    constant Params& p [[buffer(2)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]) {
    threadgroup float best_v[1024];
    threadgroup uint best_i[1024];
    uint li = lid.x;
    ulong row = (ulong)p.a[0] * 151936u;
    float inv_temp = as_type<float>(p.a[1]);
    float bv = -3.0e38f;
    uint bi = 0u;
    for (uint i = li; i < 151936u; i += 1024u) {
        float v = logits[row + i];
        if (inv_temp > 0.0f) {
            v = v * inv_temp + gumbel(p.a[2], p.a[3], i);
        }
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    best_v[li] = bv;
    best_i[li] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 512u; s > 0u; s >>= 1u) {
        if (li < s) {
            float ov = best_v[li + s];
            uint oi = best_i[li + s];
            if (ov > best_v[li] || (ov == best_v[li] && oi < best_i[li])) {
                best_v[li] = ov;
                best_i[li] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (li == 0u) {
        tokens[p.a[4]] = best_i[0];
    }
}
