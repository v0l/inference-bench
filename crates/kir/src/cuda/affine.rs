use crate::dequant::{Affine, Pack};

fn scale_read(a: &Affine, ptr: &str) -> String {
    match a.scale {
        crate::Scalar::F32 => format!("((const float*){ptr})"),
        _ => format!("((const unsigned short*){ptr})"),
    }
}

fn scale_load(a: &Affine, base: &str, idx: &str) -> String {
    match a.scale {
        crate::Scalar::F32 => format!("{}[{idx}]", scale_read(a, base)),
        crate::Scalar::Bf16 => format!("__uint_as_float((unsigned){}[{idx}] << 16)", scale_read(a, base)),
        _ => format!("half_bits_f32({}[{idx}])", scale_read(a, base)),
    }
}

pub fn half_helper() -> String {
    "__device__ __forceinline__ float half_bits_f32(unsigned short h) {\n    float r;\n    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(r) : \"h\"(h));\n    return r;\n}\n\n".to_string()
}

fn slot(a: &Affine) -> String {
    match a.order {
        Pack::Lsb => "j".to_string(),
        Pack::Awq => "(j & ~7) + (((j & 1) << 2) | ((j & 7) >> 1))".to_string(),
    }
}

pub fn dequant_kernel() -> String {
    format!(
        "extern \"C\" __global__ void affine_dequant_bf16(const unsigned char* w, const unsigned char* s, bf16_t* out, int rows, int cols, int bits, int group, int has_bias, int awq) {{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * cols) return;
    int row = (int)(idx / cols);
    int i = (int)(idx % cols);
    int groups = cols / group;
    const unsigned* words = (const unsigned*)(w + (size_t)row * cols * bits / 8);
    const float* params = (const float*)s + (size_t)row * groups * (has_bias ? 2 : 1);
    int j = awq ? (i & ~7) + (((i & 1) << 2) | ((i & 7) >> 1)) : i;
    int at = j * bits;
    int lo = at >> 5;
    int sh = at & 31;
    unsigned v = words[lo] >> sh;
    if (sh + bits > 32) v |= words[lo + 1] << (32 - sh);
    v &= (1u << bits) - 1u;
    int g = i / group;
    float value = __fadd_rn(__fmul_rn(params[g], (float)v), has_bias ? params[groups + g] : 0.0f);
    out[idx] = (bf16_t)bf16_bits_rn(value);
}}
"
    )
}

pub fn decoder(a: &Affine) -> String {
    let name = a.name();
    let bits = a.bits as usize;
    let sb = a.scale_bytes();
    let groups_per_chunk = (a.group as usize / 32).max(1);
    let has_bias = a.bias.is_some();
    let bias_load = if has_bias { scale_load(a, "sr", "GROUPS + g") } else { "0.0f".to_string() };
    let bias_term = if has_bias { "bias * xs" } else { "0.0f" };
    format!(
        "struct {name} : DecBase<{name}> {{
    static constexpr int BITS = {bits};
    static constexpr int GROUP = {group};
    static constexpr int CHUNK_WORDS = {bits};
    static constexpr int PER = {per};
    template <int K> static __device__ __forceinline__ const unsigned* words(const void* w, int row) {{
        return (const unsigned*)((const unsigned char*)w + (size_t)row * (K * BITS / 8));
    }}
    template <int K> static __device__ __forceinline__ const unsigned char* params(const void* s, int row) {{
        return (const unsigned char*)s + (size_t)row * (PER * (K / GROUP) * {sb});
    }}
    static __device__ __forceinline__ unsigned code(const unsigned* cw, int j) {{
        int at = ({slot}) * BITS;
        int lo = at >> 5;
        int sh = at & 31;
        unsigned v = cw[lo] >> sh;
        if (sh + BITS > 32) v |= cw[lo + 1] << (32 - sh);
        return v & ((1u << BITS) - 1u);
    }}
    template <int K> static __device__ __forceinline__ float dot(const void* w, const void* s, int row, const float* x, int lane) {{
        constexpr int GROUPS = K / GROUP;
        const unsigned* rw = words<K>(w, row);
        const unsigned char* sr = params<K>(s, row);
        float acc = 0.0f;
        for (int c = lane; c < K / 32; c += 32) {{
            const unsigned* cw = rw + c * CHUNK_WORDS;
            int g = c / {gpc};
            float scale = {scale};
            float bias = {bias};
            float qx = 0.0f;
            float xs = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; j += 4) {{
                float4 xv = *(const float4*)(x + c * 32 + j);
                qx += (float)code(cw, j) * xv.x + (float)code(cw, j + 1) * xv.y + (float)code(cw, j + 2) * xv.z + (float)code(cw, j + 3) * xv.w;
                xs += xv.x + xv.y + xv.z + xv.w;
            }}
            acc += scale * qx + {bias_term};
        }}
        return acc;
    }}
    template <int K> static __device__ __forceinline__ float at(const void* w, const void* s, int n, int k) {{
        constexpr int GROUPS = K / GROUP;
        const unsigned* cw = words<K>(w, n) + (k >> 5) * CHUNK_WORDS;
        const unsigned char* sr = params<K>(s, n);
        int g = k / GROUP;
        float scale = {scale};
        float bias = {bias};
        return scale * (float)code(cw, k & 31) + bias;
    }}
}};

",
        group = a.group,
        per = if has_bias { 2 } else { 1 },
        slot = slot(a),
        gpc = groups_per_chunk,
        scale = scale_load(a, "sr", "g"),
        bias = bias_load,
    )
}
