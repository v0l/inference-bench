#include <metal_stdlib>
using namespace metal;

struct Params { uint a[8]; };

kernel void residual_add(
    device const float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]) {
    constexpr uint WIDTH = 1024u;
    if (gid.x >= p.a[0] * WIDTH) {
        return;
    }
    uint t = gid.x / WIDTH;
    uint i = gid.x % WIDTH;
    uint idx = gid.x;
    out[idx] = x[idx] + 2.2e-1f * delta[idx];
}

