#include <metal_stdlib>
using namespace metal;

constexpr constant uint AFF_BITS = 3u;
constexpr constant uint AFF_GROUP = 32u;
constexpr constant ulong AFF_CHUNK_BYTES = 12ul;
constexpr constant ulong AFF_PARAM_BYTES = 2ul;
constexpr constant uint AFF_PER = 2u;

inline uint aff_code(device const uint* cw, uint j) {
    uint at = j * AFF_BITS;
    uint lo = at >> 5u;
    uint sh = at & 31u;
    uint v = cw[lo] >> sh;
    if (sh + AFF_BITS > 32u) {
        v |= cw[lo + 1u] << (32u - sh);
    }
    return v & ((1u << AFF_BITS) - 1u);
}

inline float aff_scale(device const uchar* s, ulong idx) {
    return float(*(device const half*)(s + idx * 2ul));
}


constant uint N [[function_constant(0)]];
constant uint K [[function_constant(1)]];
constant bool ALIGNED = (K % 256u) == 0u;
constant uint WIDTH = K;
constant uint BLOCKS = (K + 255u) / 256u;
constexpr constant uint ROWS = 1u;
constexpr constant uint SIMDGROUPS = 4u;

kernel void affine_b3_g32(
    device const uchar* w [[buffer(0)]],
    device const uchar* s [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint first = (wid.x * SIMDGROUPS + sg) * ROWS;
    if (first >= N) {
        return;
    }
    float acc[ROWS];
    ulong base[ROWS];
    uint code[ROWS];
    for (uint r = 0u; r < ROWS; r++) {
        acc[r] = 0.0f;
        base[r] = (ulong)(first + r) * (K / 32u) * AFF_CHUNK_BYTES;
        code[r] = 0u;
    }
    for (uint c = lane; c < K / 32u; c += 32u) {
        float xc[32];
        float xs = 0.0f;
        for (uint j = 0u; j < 32u; j++) {
            uint e = c * 32u + j;
            float xv = x[e];
            xc[j] = xv;
            xs += xc[j];
        }
        for (uint r = 0u; r < ROWS; r++) {
            device const uint* cw = (device const uint*)(w + base[r] + (ulong)c * AFF_CHUNK_BYTES);
            ulong prow = (ulong)(first + r) * AFF_PER * (K / AFF_GROUP);
            uint g = c / 1u;
            float qx = 0.0f;
            for (uint j = 0u; j < 32u; j++) {
                qx += float(aff_code(cw, j)) * xc[j];
            }
            acc[r] += aff_scale(s, prow + g) * qx + aff_scale(s, prow + K / AFF_GROUP + g) * xs;
        }
    }
    for (uint r = 0u; r < ROWS; r++) {
        acc[r] = simd_sum(acc[r]);
    }
    if (lane == 0u) {
        for (uint r = 0u; r < ROWS; r++) {
            out[first + r] = acc[r];
        }
    }
}
