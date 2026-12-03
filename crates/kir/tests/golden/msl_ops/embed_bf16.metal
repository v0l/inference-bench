#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

struct Params { uint a[8]; };

kernel void embed(
    device const uint* tokens [[buffer(0)]],
    device const ushort* table [[buffer(1)]],
    device float* x [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]) {
    uint t = wid.x;
    ulong row = (ulong)tokens[p.a[1] + t] * 1024u;
    for (uint c = lid.x; c < 1024u; c += 256u) {
        x[(p.a[0] + t) * 1024u + c] = as_type<float>((uint)table[row + c] << 16u) * 2e0f;
    }
}
