#include <metal_stdlib>
using namespace metal;

constant uint N [[function_constant(0)]];
constant uint K [[function_constant(1)]];

inline uint blk(uint r, uint c) {
    return ((r >> 3u) * 4u + (c >> 3u)) * 64u + (r & 7u) * 8u + (c & 7u);
}

kernel void gemm_bf16_store(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint* p [[buffer(3)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float shared[4096u];
    threadgroup half* sa = (threadgroup half*)shared;
    threadgroup half* sb = sa + 2048u;
    threadgroup float* sc = shared;
    uint tokens = p[0];
    uint n0 = wid.x * 64u;
    uint m0 = wid.y * 64u;
    uint wrow = min(n0 + tid / 2u, N - 1u);
    uint wk = (tid % 2u) * 16u;
    ulong wbase = (ulong)wrow * K * 2ul;
    uint xrow = min(m0 + tid / 2u, max(tokens, 1u) - 1u);
    uint xk = (tid % 2u) * 16u;
    uint wr = tid / 2u;
    uint xr = tid / 2u;
    uint sgr = sg / 2u;
    uint sgc = sg % 2u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0u; i < 4u; i++) {
        for (uint j = 0u; j < 4u; j++) {
            acc[i][j] = simdgroup_float8x8(0.0f);
        }
    }
    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        for (uint j = 0u; j < 16u; j++) {
            uint kk = wk + j;
            sa[blk(wr, kk)] = half(as_type<float>(uint(*(device const ushort*)(w + wbase + 2ul * (k0 + kk))) << 16u));
        }
        for (uint j = 0u; j < 16u; j++) {
            uint kk = xk + j;
            sb[blk(xr, kk)] = half(x[(ulong)xrow * K + k0 + kk]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 4u; ks++) {
            simdgroup_matrix<half, 8, 8> a[4];
            simdgroup_matrix<half, 8, 8> b[4];
            for (uint i = 0u; i < 4u; i++) {
                simdgroup_load(a[i], sb + ((sgr * 4u + i) * 4u + ks) * 64u, 8);
            }
            for (uint j = 0u; j < 4u; j++) {
                simdgroup_load(b[j], sa + ((sgc * 4u + j) * 4u + ks) * 64u, 8, ulong2(0, 0), true);
            }
            for (uint i = 0u; i < 4u; i++) {
                for (uint j = 0u; j < 4u; j++) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m0 + 64u <= tokens && n0 + 64u <= N) {
        for (uint i = 0u; i < 4u; i++) {
            for (uint j = 0u; j < 4u; j++) {
                simdgroup_store(acc[i][j], out + (ulong)(m0 + (sgr * 4u + i) * 8u) * N + n0 + (sgc * 4u + j) * 8u, N);
            }
        }
        return;
    }
    for (uint i = 0u; i < 4u; i++) {
        for (uint j = 0u; j < 4u; j++) {
            simdgroup_store(acc[i][j], sc + ((sgr * 4u + i) * 8u) * 64u + (sgc * 4u + j) * 8u, 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 4096u; idx += 128u) {
        uint t = idx / 64u;
        uint c = idx % 64u;
        uint m = m0 + t;
        uint col = n0 + c;
        if (m >= tokens || col >= N) {
            continue;
        }
        float v = sc[idx];
        out[(ulong)m * N + col] = v;
    }
}
