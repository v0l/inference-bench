#include <metal_stdlib>
using namespace metal;

struct Params { uint a[8]; };

kernel void logit_softcap(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant Params& p [[buffer(2)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]) {
    constexpr uint WIDTH = 4096u;
    if (gid.x >= p.a[0] * WIDTH) {
        return;
    }
    uint t = gid.x / WIDTH;
    uint i = gid.x % WIDTH;
    uint idx = gid.x;
    out[idx] = 3e1f * metal::tanh(x[idx] / 3e1f);
}

