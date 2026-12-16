#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

struct Params { uint a[8]; };

kernel void bias(
    device float* y [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant Params& p [[buffer(2)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]) {
    uint idx = gid.x + gid.y * 4294967295u;
    if (idx >= p.a[0] * p.a[1]) {
        return;
    }
    y[idx] = y[idx] + bias[idx % p.a[1]];
}
