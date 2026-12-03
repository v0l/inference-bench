#include <metal_stdlib>
using namespace metal;

inline uint wbyte(device const uchar* w, ulong i) {
    return uint(w[i]);
}

inline float wi8(device const uchar* w, ulong i) {
    return float(*reinterpret_cast<device const char*>(w + i));
}

inline ushort wu16(device const uchar* w, ulong i) {
    return *reinterpret_cast<device const ushort*>(w + i);
}

inline float wf16(device const uchar* w, ulong i) {
    return float(*reinterpret_cast<device const half*>(w + i));
}

inline uint2 scale_min_k4(device const uchar* w, uint j, ulong sb) {
    if (j < 4u) {
        return uint2(wbyte(w, sb + 4ul + j) & 63u, wbyte(w, sb + 8ul + j) & 63u);
    }
    uint a = wbyte(w, sb + 4ul + j + 4ul);
    uint lo = wbyte(w, sb + 4ul + j - 4ul);
    uint hi = wbyte(w, sb + 4ul + j);
    return uint2((a & 0xfu) | ((lo >> 6u) << 4u), (a >> 4u) | ((hi >> 6u) << 4u));
}

inline float dequant_q4_k(device const uchar* w, ulong sb, uint i) {
    float d = wf16(w, sb);
    float dmin = wf16(w, sb + 2ul);
    uint j = i / 64u;
    uint within = i % 64u;
    uint l = within % 32u;
    bool hi = within >= 32u;
    uint2 sm = scale_min_k4(w, 2u * j + (hi ? 1u : 0u), sb);
    uint q = wbyte(w, sb + 16ul + 32ul * j + l);
    uint nib = hi ? (q >> 4u) : (q & 0xfu);
    float d1 = d * float(sm.x);
    float mm = dmin * float(sm.y);
    return d1 * float(nib) - mm;
}

inline float dequant_q5_k(device const uchar* w, ulong sb, uint i) {
    float d = wf16(w, sb);
    float dmin = wf16(w, sb + 2ul);
    uint j = i / 64u;
    uint within = i % 64u;
    uint l = within % 32u;
    bool hi = within >= 32u;
    uint2 sm = scale_min_k4(w, 2u * j + (hi ? 1u : 0u), sb);
    uint q = wbyte(w, sb + 48ul + 32ul * j + l);
    uint nib = hi ? (q >> 4u) : (q & 0xfu);
    uint bit = hi ? (2u << (2u * j)) : (1u << (2u * j));
    uint high = (wbyte(w, sb + 16ul + l) & bit) != 0u ? 16u : 0u;
    float d1 = d * float(sm.x);
    float mm = dmin * float(sm.y);
    return d1 * float(nib + high) - mm;
}

inline float dequant_q6_k(device const uchar* w, ulong sb, uint i) {
    float d = wf16(w, sb + 208ul);
    uint hr = i / 128u;
    uint r = i % 128u;
    uint seg = r / 32u;
    uint l = r % 32u;
    ulong ql = sb + 64ul * hr;
    ulong qh = sb + 128ul + 32ul * hr;
    ulong sc = sb + 192ul + 8ul * hr;
    uint isc = l / 16u;
    uint lo_byte = wbyte(w, ql + l + ((seg & 1u) == 1u ? 32u : 0u));
    uint hi_byte = wbyte(w, qh + l);
    uint nib = seg >= 2u ? (lo_byte >> 4u) : (lo_byte & 0xfu);
    uint top = (hi_byte >> (2u * seg)) & 3u;
    int q = int(nib | (top << 4u)) - 32;
    return d * wi8(w, sc + isc + 2u * seg) * float(q);
}

inline float dequant_q8_0(device const uchar* w, ulong sb, uint i) {
    ulong b = sb + (ulong)(i / 32u) * 34ul;
    float d = wf16(w, b);
    return d * wi8(w, b + 2ul + (i % 32u));
}

inline float dequant_bf16(device const uchar* w, ulong sb, uint i) {
    return as_type<float>(uint(wu16(w, sb + 2ul * i)) << 16u);
}

inline float dequant_f16(device const uchar* w, ulong sb, uint i) {
    return wf16(w, sb + 2ul * i);
}

inline uint block_bytes(uint code) {
    switch (code) {
        case 0u: return 144u;
        case 1u: return 176u;
        case 2u: return 224u;
        case 3u: return 272u;
        default: return 512u;
    }
}

inline float dequant_at(device const uchar* w, ulong row_base, uint code, uint e) {
    ulong sb = row_base + (ulong)(e / 256u) * block_bytes(code);
    uint i = e % 256u;
    switch (code) {
        case 0u: return dequant_q4_k(w, sb, i);
        case 1u: return dequant_q5_k(w, sb, i);
        case 2u: return dequant_q6_k(w, sb, i);
        case 3u: return dequant_q8_0(w, sb, i);
        case 4u: return dequant_bf16(w, sb, i);
        default: return dequant_f16(w, sb, i);
    }
}

constant uint N [[function_constant(0)]];
constant uint K [[function_constant(1)]];

inline uint blk(uint r, uint c) {
    return ((r >> 3u) * 4u + (c >> 3u)) * 64u + (r & 7u) * 8u + (c & 7u);
}

kernel void gemm_ggml_store(
    device const uchar* w [[buffer(0)]],
    device const uint* rows [[buffer(1)]],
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
    uint entry = rows[wrow];
    ulong wbase = (ulong)(entry >> 3u) * 16ul;
    uint wcode = entry & 7u;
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
            sa[blk(wr, kk)] = half(dequant_at(w, wbase, wcode, k0 + kk));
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
