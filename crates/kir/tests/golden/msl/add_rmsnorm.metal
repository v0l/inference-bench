#include <metal_stdlib>
using namespace metal;

struct Params { uint a[8]; };

kernel void add_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float* sum [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Params& p [[buffer(5)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]) {
    constexpr uint WIDTH = 1024u;
    constexpr float EPS = 1e-6f;
    threadgroup float red[8];
    ulong base = (ulong)wid.x * WIDTH;
    float ss = 0.0f;
    for (uint i = lid.x; i < WIDTH; i += 256u) {
        float v = x[base + i] + delta[base + i];
        sum[base + i] = v;
        ss += v * v;
    }
    float part = simd_sum(ss);
    if (lid.x % 32u == 0u) {
        red[lid.x / 32u] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0u; g < 8u; g++) {
        total += red[g];
    }
    float inv = metal::rsqrt(total / float(WIDTH) + 1e-6f);
    for (uint i = lid.x; i < WIDTH; i += 256u) {
        out[base + i] = (weight[i] + 1e0f) * (sum[base + i] * inv);
    }
}

