#include <metal_stdlib>
using namespace metal;

struct Params { uint a[8]; };

kernel void norm_add(
    device const float* delta [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* resid [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]) {
    constexpr uint WIDTH = 1024u;
    constexpr float EPS = 1e-6f;
    threadgroup float red[32];
    ulong base = (ulong)wid.x * WIDTH;
    float ss = 0.0f;
    for (uint i = lid.x; i < WIDTH; i += 1024u) {
        ss += delta[base + i] * delta[base + i];
    }
    float part = simd_sum(ss);
    if (lid.x % 32u == 0u) {
        red[lid.x / 32u] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0u; g < 32u; g++) {
        total += red[g];
    }
    float inv = metal::rsqrt(total / float(WIDTH) + 1e-6f);
    for (uint i = lid.x; i < WIDTH; i += 1024u) {
        out[base + i] = resid[base + i] + weight[i] * (delta[base + i] * inv);
    }
}

