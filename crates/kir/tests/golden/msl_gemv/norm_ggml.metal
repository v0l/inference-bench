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

inline uint2 wpair(device const uchar* w, ulong i) {
    return *reinterpret_cast<device const uint2*>(w + i);
}

inline float nibbles8(uint2 q, thread const float* xc) {
    float4 a = float4(as_type<uchar4>(q.x & 0x0f0f0f0fu));
    float4 b = float4(as_type<uchar4>(q.y & 0x0f0f0f0fu));
    return dot(a, float4(xc[0], xc[1], xc[2], xc[3])) + dot(b, float4(xc[4], xc[5], xc[6], xc[7]));
}

inline uint wu32(device const uchar* w, ulong i) {
    return *reinterpret_cast<device const uint*>(w + i);
}

inline uint2 scale_min_words(uint3 sw, uint j) {
    uint s0 = (sw[(j + 4u) >> 2u] >> (8u * ((j + 4u) & 3u))) & 0xffu;
    if (j < 4u) {
        return uint2((sw[j >> 2u] >> (8u * (j & 3u))) & 63u, s0 & 63u);
    }
    uint lo = (sw[(j - 4u) >> 2u] >> (8u * ((j - 4u) & 3u))) & 0xffu;
    uint hi = (sw[j >> 2u] >> (8u * (j & 3u))) & 0xffu;
    return uint2((s0 & 0xfu) | ((lo >> 6u) << 4u), (s0 >> 4u) | ((hi >> 6u) << 4u));
}

inline float dot8_q4_k(device const uchar* w, ulong sb, uint i0, thread const float* xc) {
    uint j = i0 / 64u;
    uint within = i0 % 64u;
    bool hi = within >= 32u;
    uint3 sw = uint3(wu32(w, sb + 4ul), wu32(w, sb + 8ul), wu32(w, sb + 12ul));
    uint2 sm = scale_min_words(sw, 2u * j + (hi ? 1u : 0u));
    uint dd = wu32(w, sb);
    float d = float(as_type<half>(ushort(dd & 0xffffu)));
    float dmin = float(as_type<half>(ushort(dd >> 16u)));
    uint2 q = wpair(w, sb + 16ul + 32ul * j + (within % 32u));
    if (hi) {
        q >>= 4u;
    }
    float sx = 0.0f;
    for (uint t = 0u; t < 8u; t++) {
        sx += xc[t];
    }
    return d * float(sm.x) * nibbles8(q, xc) - dmin * float(sm.y) * sx;
}

inline float dot16_q4_k(device const uchar* w, ulong sb, uint j, uint hh, thread const float* xl, thread const float* xh) {
    uint3 sw = uint3(wu32(w, sb + 4ul), wu32(w, sb + 8ul), wu32(w, sb + 12ul));
    uint dd = wu32(w, sb);
    float d = float(as_type<half>(ushort(dd & 0xffffu)));
    float dmin = float(as_type<half>(ushort(dd >> 16u)));
    uint2 s_lo = scale_min_words(sw, 2u * j);
    uint2 s_hi = scale_min_words(sw, 2u * j + 1u);
    uint4 q = *reinterpret_cast<device const uint4*>(w + sb + 16ul + 32ul * j + 16ul * hh);
    float lo = 0.0f;
    float hi = 0.0f;
    float sxl = 0.0f;
    float sxh = 0.0f;
    for (uint t = 0u; t < 4u; t++) {
        float4 a = float4(xl[4u * t], xl[4u * t + 1u], xl[4u * t + 2u], xl[4u * t + 3u]);
        float4 b = float4(xh[4u * t], xh[4u * t + 1u], xh[4u * t + 2u], xh[4u * t + 3u]);
        lo += dot(float4(as_type<uchar4>(q[t] & 0x0f0f0f0fu)), a);
        hi += dot(float4(as_type<uchar4>((q[t] >> 4u) & 0x0f0f0f0fu)), b);
        sxl += a.x + a.y + a.z + a.w;
        sxh += b.x + b.y + b.z + b.w;
    }
    return d * (float(s_lo.x) * lo + float(s_hi.x) * hi) - dmin * (float(s_lo.y) * sxl + float(s_hi.y) * sxh);
}

inline float dot16_q6_k(device const uchar* w, ulong sb, uint hr, uint lh, thread const float* xs) {
    uint4 qa = *reinterpret_cast<device const uint4*>(w + sb + 64ul * hr + 16ul * lh);
    uint4 qb = *reinterpret_cast<device const uint4*>(w + sb + 64ul * hr + 32ul + 16ul * lh);
    uint4 qh = *reinterpret_cast<device const uint4*>(w + sb + 128ul + 32ul * hr + 16ul * lh);
    ulong sc = sb + 192ul + 8ul * hr + lh;
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    for (uint t = 0u; t < 4u; t++) {
        uint h = qh[t];
        float4 c0 = float4(as_type<uchar4>((qa[t] & 0x0f0f0f0fu) | ((h & 0x03030303u) << 4u))) - 32.0f;
        float4 c1 = float4(as_type<uchar4>((qb[t] & 0x0f0f0f0fu) | (((h >> 2u) & 0x03030303u) << 4u))) - 32.0f;
        float4 c2 = float4(as_type<uchar4>(((qa[t] >> 4u) & 0x0f0f0f0fu) | (((h >> 4u) & 0x03030303u) << 4u))) - 32.0f;
        float4 c3 = float4(as_type<uchar4>(((qb[t] >> 4u) & 0x0f0f0f0fu) | (((h >> 6u) & 0x03030303u) << 4u))) - 32.0f;
        s0 += dot(c0, float4(xs[4u * t], xs[4u * t + 1u], xs[4u * t + 2u], xs[4u * t + 3u]));
        s1 += dot(c1, float4(xs[16u + 4u * t], xs[16u + 4u * t + 1u], xs[16u + 4u * t + 2u], xs[16u + 4u * t + 3u]));
        s2 += dot(c2, float4(xs[32u + 4u * t], xs[32u + 4u * t + 1u], xs[32u + 4u * t + 2u], xs[32u + 4u * t + 3u]));
        s3 += dot(c3, float4(xs[48u + 4u * t], xs[48u + 4u * t + 1u], xs[48u + 4u * t + 2u], xs[48u + 4u * t + 3u]));
    }
    return wf16(w, sb + 208ul) * (wi8(w, sc) * s0 + wi8(w, sc + 2ul) * s1 + wi8(w, sc + 4ul) * s2 + wi8(w, sc + 6ul) * s3);
}

inline float dot8_q6_k(device const uchar* w, ulong sb, uint i0, thread const float* xc) {
    uint hr = i0 / 128u;
    uint r = i0 % 128u;
    uint seg = r / 32u;
    uint l = r % 32u;
    uint2 lo = wpair(w, sb + 64ul * hr + l + ((seg & 1u) == 1u ? 32u : 0u));
    uint2 top = wpair(w, sb + 128ul + 32ul * hr + l);
    if (seg >= 2u) {
        lo >>= 4u;
    }
    top >>= 2u * seg;
    float4 a = float4(as_type<uchar4>((lo.x & 0x0f0f0f0fu) | ((top.x & 0x03030303u) << 4u))) - 32.0f;
    float4 b = float4(as_type<uchar4>((lo.y & 0x0f0f0f0fu) | ((top.y & 0x03030303u) << 4u))) - 32.0f;
    float s = dot(a, float4(xc[0], xc[1], xc[2], xc[3])) + dot(b, float4(xc[4], xc[5], xc[6], xc[7]));
    return wf16(w, sb + 208ul) * wi8(w, sb + 192ul + 8ul * hr + l / 16u + 2u * seg) * s;
}

constant uint N [[function_constant(0)]];
constant uint K [[function_constant(1)]];
constant float EPS [[function_constant(2)]];
constant uint FORMAT [[function_constant(3)]];
constant bool WIDE_Q4_K = is_function_constant_defined(FORMAT) && FORMAT == 0u;
constant bool WIDE_Q6_K = is_function_constant_defined(FORMAT) && FORMAT == 2u;
constant bool ALIGNED = (K % 256u) == 0u;
constant uint WIDTH = K;
constant uint BLOCKS = (K + 255u) / 256u;
constexpr constant uint ROWS = 2u;
constexpr constant uint SIMDGROUPS = 4u;

kernel void norm_ggml(
    device const uchar* w [[buffer(0)]],
    device const uint* rows [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device const float* nw [[buffer(3)]],
    device float* out [[buffer(4)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint first = (wid.x * SIMDGROUPS + sg) * ROWS;
    if (first >= N) {
        return;
    }
    float ss = 0.0f;
    for (uint i = lane; i < K; i += 32u) {
        float v = x[i];
        ss += v * v;
    }
    float total = simd_sum(ss);
    float inv = metal::rsqrt(total / float(WIDTH) + EPS);
    float acc[ROWS];
    ulong base[ROWS];
    uint code[ROWS];
    for (uint r = 0u; r < ROWS; r++) {
        acc[r] = 0.0f;
        uint entry = rows[first + r];
        base[r] = (ulong)(entry >> 3u) * 16ul;
        code[r] = entry & 7u;
    }
    if (WIDE_Q4_K) {
        uint wib = lane >> 3u;
        uint wj = (lane >> 1u) & 3u;
        uint wh = lane & 1u;
        for (uint sb = wib; sb < K / 256u; sb += 4u) {
            uint e0 = sb * 256u + 64u * wj + 16u * wh;
            float xl[16];
            float xh[16];
            for (uint t = 0u; t < 16u; t++) {
                {
                    float xv = x[e0 + t];
                    float wv = nw[e0 + t];
                    xl[t] = wv * (xv * inv);
                }
                {
                    float xv = x[e0 + 32u + t];
                    float wv = nw[e0 + 32u + t];
                    xh[t] = wv * (xv * inv);
                }
            }
            for (uint r = 0u; r < ROWS; r++) {
                acc[r] += dot16_q4_k(w, base[r] + (ulong)sb * 144ul, wj, wh, xl, xh);
            }
        }
    } else {
    if (WIDE_Q6_K) {
        uint wib = lane >> 2u;
        uint whr = (lane >> 1u) & 1u;
        uint wlh = lane & 1u;
        for (uint sb = wib; sb < K / 256u; sb += 8u) {
            uint e0 = sb * 256u + 128u * whr + 16u * wlh;
            float xs[64];
            for (uint t = 0u; t < 64u; t++) {
                uint e = e0 + 32u * (t / 16u) + (t % 16u);
                float xv = x[e];
                float wv = nw[e];
                xs[t] = wv * (xv * inv);
            }
            for (uint r = 0u; r < ROWS; r++) {
                acc[r] += dot16_q6_k(w, base[r] + (ulong)sb * 224ul, whr, wlh, xs);
            }
        }
    } else {
    for (uint sb = 0u; sb < BLOCKS; sb++) {
        uint i0 = lane * 8u;
        uint e0 = sb * 256u + i0;
        if (!ALIGNED && e0 >= K) {
            continue;
        }
        float xc[8];
        for (uint j = 0u; j < 8u; j++) {
            float xv = x[e0 + j];
            float wv = nw[e0 + j];
            xc[j] = wv * (xv * inv);
        }
        for (uint r = 0u; r < ROWS; r++) {
            ulong sbp = base[r] + (ulong)sb * (ulong)block_bytes(code[r]);
            switch (code[r]) {
                case 0u:
                    acc[r] += dot8_q4_k(w, sbp, i0, xc);
                    break;
                case 1u:
                    for (uint j = 0u; j < 8u; j++) {
                        acc[r] += dequant_q5_k(w, sbp, i0 + j) * xc[j];
                    }
                    break;
                case 2u:
                    acc[r] += dot8_q6_k(w, sbp, i0, xc);
                    break;
                case 3u:
                    for (uint j = 0u; j < 8u; j++) {
                        acc[r] += dequant_q8_0(w, sbp, i0 + j) * xc[j];
                    }
                    break;
                case 4u:
                    for (uint j = 0u; j < 8u; j++) {
                        acc[r] += dequant_bf16(w, sbp, i0 + j) * xc[j];
                    }
                    break;
                default:
                    for (uint j = 0u; j < 8u; j++) {
                        acc[r] += dequant_f16(w, sbp, i0 + j) * xc[j];
                    }
                    break;
            }
        }
    }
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
