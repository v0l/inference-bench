#include <metal_stdlib>
using namespace metal;

struct Params { uint a[8]; };

kernel void swiglu(
    device const float* gate_up [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant Params& p [[buffer(2)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]) {
    constexpr uint WIDTH = 3072u;
    if (gid.x >= p.a[0] * WIDTH) {
        return;
    }
    uint t = gid.x / WIDTH;
    uint i = gid.x % WIDTH;
    uint idx = gid.x;
    float g = gate_up[t * 2 * WIDTH + i * 2];
    float a = g / (1.0f + metal::exp(-g));
    out[idx] = a * gate_up[t * 2 * WIDTH + i * 2 + 1];
}

