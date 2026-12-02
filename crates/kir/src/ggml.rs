use crate::{Language, Target, fnv};

pub const SUPER_BLOCK: usize = 256;
pub const BLOCK_BYTES: [(&str, usize); 4] = [("Q4_K", 144), ("Q5_K", 176), ("Q6_K", 224), ("Q8_0", 272)];
pub const TABLE_KERNELS: &[&str] = &["gg_dequant_rows", "gg_dequant_bf16"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GgmlKernel {
    pub target: Target,
}

impl GgmlKernel {
    pub fn new(t: &Target) -> GgmlKernel {
        GgmlKernel { target: *t }
    }

    pub fn describe(&self) -> String {
        format!("{}\nggml decoders Q4_K Q5_K Q6_K Q8_0 bf16 f16", self.target.describe())
    }

    pub fn hash(&self) -> String {
        fnv(self.describe().bytes())
    }

    pub fn emit(&self) -> Result<String, String> {
        match self.target.language {
            Language::Cuda => Ok(crate::cuda::emit_ggml().into_string()),
            Language::Wgsl => Ok(wgsl_decoder()),
            Language::Hip => Err("ggml: no HIP lowering yet".to_string()),
            Language::Msl => Ok(msl_decoder()),
        }
    }

    pub fn emit_cuda(&self) -> Result<crate::KirSource, String> {
        match self.target.language {
            Language::Cuda => Ok(crate::cuda::emit_ggml()),
            Language::Wgsl | Language::Hip | Language::Msl => Err(format!("ggml: the CUDA emitter cannot target {:?}", self.target.language)),
        }
    }
}

pub fn msl_decoder() -> String {
    let mut s = String::from(MSL_BYTES);
    for (name, body) in [("dequant_q4_k", msl_k_quant(16, false)), ("dequant_q5_k", msl_k_quant(48, true)), ("dequant_q6_k", MSL_Q6K.to_string()), ("dequant_q8_0", MSL_Q8_0.to_string())] {
        s.push_str(&format!("inline float {name}(device const uchar* w, ulong sb, uint i) {{\n{body}}}\n\n"));
    }
    s.push_str("inline float dequant_bf16(device const uchar* w, ulong sb, uint i) {\n    return as_type<float>(uint(wu16(w, sb + 2ul * i)) << 16u);\n}\n\n");
    s.push_str("inline float dequant_f16(device const uchar* w, ulong sb, uint i) {\n    return wf16(w, sb + 2ul * i);\n}\n\n");
    s.push_str("inline uint block_bytes(uint code) {\n    switch (code) {\n");
    for (code, (_, bytes)) in BLOCK_BYTES.iter().enumerate() {
        s.push_str(&format!("        case {code}u: return {bytes}u;\n"));
    }
    s.push_str(&format!("        default: return {}u;\n    }}\n}}\n\n", 2 * SUPER_BLOCK));
    s.push_str(&format!("inline float dequant_at(device const uchar* w, ulong row_base, uint code, uint e) {{\n    ulong sb = row_base + (ulong)(e / {SUPER_BLOCK}u) * block_bytes(code);\n    uint i = e % {SUPER_BLOCK}u;\n    switch (code) {{\n"));
    for (code, f) in ["dequant_q4_k", "dequant_q5_k", "dequant_q6_k", "dequant_q8_0", "dequant_bf16"].iter().enumerate() {
        s.push_str(&format!("        case {code}u: return {f}(w, sb, i);\n"));
    }
    s.push_str("        default: return dequant_f16(w, sb, i);\n    }\n}\n");
    s
}

const MSL_BYTES: &str = "inline uint wbyte(device const uchar* w, ulong i) {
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

";

fn msl_k_quant(qs: usize, high_bits: bool) -> String {
    let (nib, high) = if high_bits {
        ("\n    uint bit = hi ? (2u << (2u * j)) : (1u << (2u * j));\n    uint high = (wbyte(w, sb + 16ul + l) & bit) != 0u ? 16u : 0u;", "nib + high")
    } else {
        ("", "nib")
    };
    format!(
        "    float d = wf16(w, sb);
    float dmin = wf16(w, sb + 2ul);
    uint j = i / 64u;
    uint within = i % 64u;
    uint l = within % 32u;
    bool hi = within >= 32u;
    uint2 sm = scale_min_k4(w, 2u * j + (hi ? 1u : 0u), sb);
    uint q = wbyte(w, sb + {qs}ul + 32ul * j + l);
    uint nib = hi ? (q >> 4u) : (q & 0xfu);{nib}
    float d1 = d * float(sm.x);
    float mm = dmin * float(sm.y);
    return d1 * float({high}) - mm;
"
    )
}

const MSL_Q6K: &str = "    float d = wf16(w, sb + 208ul);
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
";

pub const MSL_PACKED: &str = "inline uint2 wpair(device const uchar* w, ulong i) {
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

";

const MSL_Q8_0: &str = "    ulong b = sb + (ulong)(i / 32u) * 34ul;
    float d = wf16(w, b);
    return d * wi8(w, b + 2ul + (i % 32u));
";

const WGSL_BYTES: &str = "fn wbyte(i: u32) -> u32 {
    return (wdata[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}

fn wi8(i: u32) -> f32 {
    return f32((i32(wbyte(i)) ^ 128) - 128);
}

fn whalf(i: u32) -> u32 {
    let w = wdata[i >> 2u];
    return select(w & 0xffffu, w >> 16u, (i & 2u) != 0u);
}

fn wf16(i: u32) -> f32 {
    return unpack2x16float(whalf(i)).x;
}

fn scale_min_k4(j: u32, sb: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(wbyte(sb + 4u + j) & 63u, wbyte(sb + 8u + j) & 63u);
    }
    let a = wbyte(sb + 4u + j + 4u);
    let lo = wbyte(sb + 4u + j - 4u);
    let hi = wbyte(sb + 4u + j);
    return vec2<u32>((a & 0xfu) | ((lo >> 6u) << 4u), (a >> 4u) | ((hi >> 6u) << 4u));
}
";

fn k_quant(qs: usize, high_bits: bool) -> String {
    let (nib, high) = if high_bits {
        (
            "\n            let bit = select(1u << (2u * j), 2u << (2u * j), hi);\n            let high = select(0u, 16u, (wbyte(sb + 16u + l) & bit) != 0u);",
            "nib + high",
        )
    } else {
        ("", "nib")
    };
    format!(
        "            let d = wf16(sb);
            let dmin = wf16(sb + 2u);
            let j = i / 64u;
            let within = i % 64u;
            let l = within % 32u;
            let hi = within >= 32u;
            let sm = scale_min_k4(2u * j + select(0u, 1u, hi), sb);
            let q = wbyte(sb + {qs}u + 32u * j + l);
            let nib = select(q & 0xfu, q >> 4u, hi);{nib}
            let d1 = d * f32(sm.x);
            let mm = dmin * f32(sm.y);
            return d1 * f32({high}) - mm;
"
    )
}

const WGSL_Q6K: &str = "            let d = wf16(sb + 208u);
            let hr = i / 128u;
            let r = i % 128u;
            let seg = r / 32u;
            let l = r % 32u;
            let ql = sb + 64u * hr;
            let qh = sb + 128u + 32u * hr;
            let sc = sb + 192u + 8u * hr;
            let isc = l / 16u;
            let lo_byte = wbyte(ql + l + select(0u, 32u, (seg & 1u) == 1u));
            let hi_byte = wbyte(qh + l);
            let nib = select(lo_byte & 0xfu, lo_byte >> 4u, seg >= 2u);
            let top = (hi_byte >> (2u * seg)) & 3u;
            let q = i32(nib | (top << 4u)) - 32;
            return d * wi8(sc + isc + 2u * seg) * f32(q);
";

const WGSL_Q8_0: &str = "            let b = sb + (i / 32u) * 34u;
            let d = wf16(b);
            return d * wi8(b + 2u + (i % 32u));
";

pub fn wgsl_decoder() -> String {
    let bodies = [k_quant(16, false), k_quant(48, true), WGSL_Q6K.to_string(), WGSL_Q8_0.to_string(), "            return bitcast<f32>(whalf(sb + 2u * i) << 16u);\n".to_string()];
    let mut s = String::from(WGSL_BYTES);
    s.push_str("\nfn block_bytes(code: u32) -> u32 {\n    switch (code) {\n");
    for (code, (_, bytes)) in BLOCK_BYTES.iter().enumerate() {
        s.push_str(&format!("        case {code}u: {{ return {bytes}u; }}\n"));
    }
    s.push_str(&format!("        default: {{ return {}u; }}\n    }}\n}}\n\n", 2 * SUPER_BLOCK));
    s.push_str(&format!("fn dequant_at(row_base: u32, code: u32, e: u32) -> f32 {{\n    let sb = row_base + (e / {SUPER_BLOCK}u) * block_bytes(code);\n    let i = e % {SUPER_BLOCK}u;\n    switch (code) {{\n"));
    for (code, body) in bodies.iter().enumerate() {
        s.push_str(&format!("        case {code}u: {{\n{body}        }}\n"));
    }
    s.push_str("        default: {\n            return wf16(sb + 2u * i);\n        }\n    }\n}\n");
    s
}
