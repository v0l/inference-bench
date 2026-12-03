__device__ __forceinline__ float half_bits_f32(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

extern "C" __global__ void affine_dequant_bf16(const unsigned char* w, const unsigned char* s, bf16_t* out, int rows, int cols, int bits, int group, int has_bias, int awq) {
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
}
struct DecAffine_b4_g64_f16_bias_lsb : DecBase<DecAffine_b4_g64_f16_bias_lsb> {
    static constexpr int BITS = 4;
    static constexpr int GROUP = 64;
    static constexpr int CHUNK_WORDS = 4;
    static constexpr int PER = 2;
    template <int K> static __device__ __forceinline__ const unsigned* words(const void* w, int row) {
        return (const unsigned*)((const unsigned char*)w + (size_t)row * (K * BITS / 8));
    }
    template <int K> static __device__ __forceinline__ const unsigned char* params(const void* s, int row) {
        return (const unsigned char*)s + (size_t)row * (PER * (K / GROUP) * 2);
    }
    static __device__ __forceinline__ unsigned code(const unsigned* cw, int j) {
        int at = (j) * BITS;
        int lo = at >> 5;
        int sh = at & 31;
        unsigned v = cw[lo] >> sh;
        if (sh + BITS > 32) v |= cw[lo + 1] << (32 - sh);
        return v & ((1u << BITS) - 1u);
    }
    template <int K> static __device__ __forceinline__ float dot(const void* w, const void* s, int row, const float* x, int lane) {
        constexpr int GROUPS = K / GROUP;
        const unsigned* rw = words<K>(w, row);
        const unsigned char* sr = params<K>(s, row);
        float acc = 0.0f;
        for (int c = lane; c < K / 32; c += 32) {
            const unsigned* cw = rw + c * CHUNK_WORDS;
            int g = c / 2;
            float scale = half_bits_f32(((const unsigned short*)sr)[g]);
            float bias = half_bits_f32(((const unsigned short*)sr)[GROUPS + g]);
            float qx = 0.0f;
            float xs = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; j += 4) {
                float4 xv = *(const float4*)(x + c * 32 + j);
                qx += (float)code(cw, j) * xv.x + (float)code(cw, j + 1) * xv.y + (float)code(cw, j + 2) * xv.z + (float)code(cw, j + 3) * xv.w;
                xs += xv.x + xv.y + xv.z + xv.w;
            }
            acc += scale * qx + bias * xs;
        }
        return acc;
    }
    template <int K> static __device__ __forceinline__ float at(const void* w, const void* s, int n, int k) {
        constexpr int GROUPS = K / GROUP;
        const unsigned* cw = words<K>(w, n) + (k >> 5) * CHUNK_WORDS;
        const unsigned char* sr = params<K>(s, n);
        int g = k / GROUP;
        float scale = half_bits_f32(((const unsigned short*)sr)[g]);
        float bias = half_bits_f32(((const unsigned short*)sr)[GROUPS + g]);
        return scale * (float)code(cw, k & 31) + bias;
    }
};

extern "C" __global__ void aff(const void* w, const float* s, const float* b, const float* x, float* out) {
    linear_w<DecAffine_b4_g64_f16_bias_lsb, 4096, 4096, false, false>(w, s, b, x, out);
}

