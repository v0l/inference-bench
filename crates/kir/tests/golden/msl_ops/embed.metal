#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

struct Params { uint a[8]; };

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

kernel void embed(
    device const uint* tokens [[buffer(0)]],
    device const uchar* wdata [[buffer(1)]],
    device const uint* rows [[buffer(2)]],
    device float* x [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]) {
    uint t = wid.x;
    uint entry = rows[tokens[p.a[1] + t]];
    ulong base = (ulong)(entry >> 3u) * 16ul;
    uint code = entry & 7u;
    for (uint c = lid.x; c < 1024u; c += 256u) {
        x[(p.a[0] + t) * 1024u + c] = dequant_at(wdata, base, code, c);
    }
}
