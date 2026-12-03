#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint N [[function_constant(0)]];
constant uint K [[function_constant(1)]];

inline uint blk(uint r, uint c) {
    return r * 32u + c;
}

kernel void gemm_bf16_residual_bias(
    device const uchar* w [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint* p [[buffer(4)]],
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
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> ta(sb, dextents<int, 2>(32, 64));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tw(sa, dextents<int, 2>(32, 64));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tc(sc, dextents<int, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto ct = op.get_destination_cooperative_tensor<decltype(ta), decltype(tw), float>();
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            ct[i] = 0.0f;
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
        op.run(ta, tw, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ct.store(tc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 4096u; idx += 128u) {
        uint t = idx / 64u;
        uint c = idx % 64u;
        uint m = m0 + t;
        uint col = n0 + c;
        if (m >= tokens || col >= N) {
            continue;
        }
        float v = sc[idx] + bias[col];
        v += out[(ulong)m * N + col];
        out[(ulong)m * N + col] = v;
    }
}
