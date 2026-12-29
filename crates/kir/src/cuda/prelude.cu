constexpr int LINEAR_WARPS = 8;
#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float bf16_to_f32(bf16_t v) {
    return __uint_as_float(((unsigned)v) << 16);
}

__device__ __forceinline__ float e4m3_to_f32(unsigned b) {
    return __uint_as_float(((b & 0x80u) << 24) | ((b & 0x7fu) << 20)) * __uint_as_float(0x7b800000u);
}

__device__ __forceinline__ unsigned e4m3_pair_bf16(unsigned two_bytes) {
    return (__float_as_uint(e4m3_to_f32(two_bytes & 0xffu)) >> 16) |
           (__float_as_uint(e4m3_to_f32((two_bytes >> 8) & 0xffu)) & 0xffff0000u);
}

__device__ __forceinline__ float e4m3_dot4(unsigned word, float4 x) {
    return e4m3_to_f32(word & 0xffu) * x.x + e4m3_to_f32((word >> 8) & 0xffu) * x.y +
           e4m3_to_f32((word >> 16) & 0xffu) * x.z + e4m3_to_f32(word >> 24) * x.w;
}

__device__ __forceinline__ float out_gate(const float* qkv, size_t row, int at) {
    if (!OUT_GATE) return 1.0f;
    return 1.0f / (1.0f + expf(-qkv[row * QKV_ROW + GATE_OFF + at]));
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

template <bool IS_MAX>
__device__ float block_reduce(float v, float* scratch) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = (blockDim.x + 31) >> 5;
    v = IS_MAX ? warp_max(v) : warp_sum(v);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float r = IS_MAX ? NEG_INF : 0.0f;
    for (int i = 0; i < warps; i++) r = IS_MAX ? fmaxf(r, scratch[i]) : r + scratch[i];
    return r;
}

__device__ __forceinline__ uint4 load_stream(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 load_stream8(const void* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

template <int K>
__device__ __forceinline__ float dot_bf16(const void* w, int row, const float* x, int lane) {
    const bf16_t* wr = (const bf16_t*)w + (size_t)row * K;
    float acc = 0.0f;
#pragma unroll 8
    for (int k = lane * 8; k < K; k += 256) {
        uint4 packed = load_stream(wr + k);
        float4 xa = *(const float4*)(x + k);
        float4 xb = *(const float4*)(x + k + 4);
        acc += __uint_as_float(packed.x << 16) * xa.x + __uint_as_float(packed.x & 0xffff0000u) * xa.y;
        acc += __uint_as_float(packed.y << 16) * xa.z + __uint_as_float(packed.y & 0xffff0000u) * xa.w;
        acc += __uint_as_float(packed.z << 16) * xb.x + __uint_as_float(packed.z & 0xffff0000u) * xb.y;
        acc += __uint_as_float(packed.w << 16) * xb.z + __uint_as_float(packed.w & 0xffff0000u) * xb.w;
    }
    return acc;
}

template <int K>
__device__ __forceinline__ float dot_q8(const void* w, const float* scales, int row, const float* x, int lane) {
    const i8_t* wr = (const i8_t*)w + (size_t)row * K;
    const float* sr = scales + (size_t)row * (K / Q8_GROUP);
    float acc = 0.0f;
#pragma unroll 2
    for (int k = lane * 16; k < K; k += 512) {
        int4 packed = *(const int4*)(wr + k);
        const i8_t* q = (const i8_t*)&packed;
        float part = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; j += 4) {
            float4 xv = *(const float4*)(x + k + j);
            part += (float)q[j] * xv.x + (float)q[j + 1] * xv.y + (float)q[j + 2] * xv.z + (float)q[j + 3] * xv.w;
        }
        acc += part * sr[k / Q8_GROUP];
    }
    return acc;
}

__device__ __forceinline__ float e4m3_dot16(uint4 packed, const float* x) {
    return e4m3_dot4(packed.x, *(const float4*)x) + e4m3_dot4(packed.y, *(const float4*)(x + 4)) +
           e4m3_dot4(packed.z, *(const float4*)(x + 8)) + e4m3_dot4(packed.w, *(const float4*)(x + 12));
}

__device__ __forceinline__ const float* fp8_row_scales(const float* scales, int row) {
    return scales + __float_as_uint(__ldg(scales + row));
}


template <int K>
__device__ __forceinline__ float dot_fp8_scaled(const unsigned char* wr, const float* sr, const float* x, int lane) {
    static_assert(K % 16 == 0, "fp8 rows load 16 bytes per lane");
    float acc = 0.0f;
#pragma unroll 2
    for (int k = lane * 16; k < K; k += 512) {
        acc += e4m3_dot16(load_stream(wr + k), x + k) * sr[k / FP8_BLOCK];
    }
    return acc;
}

template <int K>
__device__ __forceinline__ float dot_fp8(const void* w, const float* scales, int row, const float* x, int lane) {
    return dot_fp8_scaled<K>((const unsigned char*)w + (size_t)row * K, fp8_row_scales(scales, row), x, lane);
}

__device__ __forceinline__ float silu_of(float g) {
    float d = 1.0f + expf(-g);
    bool big = d >= 0x1p126f;
    float ds = big ? d * 0x1p-64f : d;
    float gs = big ? g * 0x1p-64f : g;
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(ds));
    r = fmaf(r, fmaf(-ds, r, 1.0f), r);
    float q = gs * r;
    q = fmaf(fmaf(-ds, q, gs), r, q);
    q = isinf(d) ? g * 0.0f : q;
    return g == 0.0f || g == __int_as_float(0x7f800000) ? g : q;
}

__device__ __forceinline__ float activation(float g) {
    return ACT_KIND == 1
        ? 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)))
        : silu_of(g);
}

__device__ __forceinline__ float gated_act(float g, float u) {
    return GATED_BODY(g, u);
}

__device__ __forceinline__ float expert_gated_act(float g, float u) {
    return EXPERT_GATED_BODY(g, u);
}

__device__ __forceinline__ float mapped_act(float x) {
    return MAPPED_BODY(x);
}

template <typename D>
__device__ __forceinline__ void load_normed(const float* x, const float* nw, float* xs) {
    __shared__ float scratch[32];
    constexpr int LANES = HIDDEN % 4 == 0 ? 4 : HIDDEN % 2 == 0 ? 2 : 1;
    float ss = 0.0f;
    for (int vj = threadIdx.x; vj < HIDDEN / LANES; vj += blockDim.x) {
#pragma unroll
        for (int lane = 0; lane < LANES; lane++) {
            float v = x[LANES * vj + lane];
            ss += v * v;
        }
    }
    float inv = rsqrtf(block_reduce<false>(ss, scratch) / HIDDEN + EPS);
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) xs[D::template x_at<HIDDEN>(i)] = nw[i] * (x[i] * inv);
    __syncthreads();
}

template <typename D, int N>
__host__ __device__ constexpr int gemv_rows() {
    return N % D::PAIR == 0 ? D::PAIR : 1;
}

template <typename D, int N, int K, bool BIAS, bool RESIDUAL, int ROWS = gemv_rows<D, N>()>
__device__ void linear_w(const void* w, const void* s, const float* bias, const float* x, float* out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x * D::WARPS + warp) * ROWS;
    do {
        if (row >= N) return;
        float acc[ROWS];
        D::template rows<K, ROWS>(w, s, row, 1, x, lane, acc);
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                float v = acc[r];
                if (BIAS) v += bias[row + r];
                out[row + r] = RESIDUAL ? out[row + r] + v : v;
            }
        }
        row += gridDim.x * D::WARPS * ROWS;
    } while (D::STRIDE);
}

template <typename D, int N, bool BIAS, int ROWS = gemv_rows<D, N>()>
__device__ void linear_norm(const void* w, const void* s, const float* bias, const float* x, const float* nw, float* out) {
    __shared__ __align__(16) float xs[HIDDEN];
    load_normed<D>(x, nw, xs);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x * D::WARPS + warp) * ROWS;
    do {
        if (row >= N) return;
        float acc[ROWS];
        D::template rows<HIDDEN, ROWS>(w, s, row, 1, xs, lane, acc);
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < ROWS; r++) out[row + r] = BIAS ? acc[r] + bias[row + r] : acc[r];
        }
        row += gridDim.x * D::WARPS * ROWS;
    } while (D::STRIDE);
}

template <typename D>
__device__ void gate_up_act_norm(const void* w, const void* s, const float* x, const float* nw, float* out) {
    __shared__ __align__(16) float xs[HIDDEN];
    load_normed<D>(x, nw, xs);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * D::WARPS + warp;
    do {
        if (row >= INTER) return;
        float gu[2];
        D::template rows<HIDDEN, 2>(w, s, 2 * row, 1, xs, lane, gu);
        if (lane == 0) out[D::template x_at<INTER>(row)] = gated_act(gu[0], gu[1]);
        row += gridDim.x * D::WARPS;
    } while (D::STRIDE);
}

constexpr int GEMM_BM = 64;
constexpr int GEMM_BN = 64;
constexpr int GEMM_BK = 16;
constexpr int GEMM_TM = 4;
constexpr int GEMM_TN = 4;

template <int N, int K, bool BIAS, bool RESIDUAL, typename D>
__device__ void gemm(const void* w, const void* scales, const float* bias, const float* x, float* out, int tokens) {
    __shared__ float xs[GEMM_BK][GEMM_BM];
    __shared__ float ws[GEMM_BK][GEMM_BN];
    int tid = threadIdx.x;
    int tx = tid % 16;
    int ty = tid / 16;
    int m0 = blockIdx.y * GEMM_BM;
    int n0 = blockIdx.x * GEMM_BN;
    float acc[GEMM_TM][GEMM_TN];
#pragma unroll
    for (int i = 0; i < GEMM_TM; i++)
#pragma unroll
        for (int j = 0; j < GEMM_TN; j++) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += GEMM_BK) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int idx = tid + i * 256;
            int r = idx / GEMM_BK;
            int kk = idx % GEMM_BK;
            int m = m0 + r;
            xs[kk][r] = m < tokens ? x[(size_t)m * K + k0 + kk] : 0.0f;
            int n = n0 + r;
            float wv = 0.0f;
            if (n < N) wv = D::template at<K>(w, scales, n, k0 + kk);
            ws[kk][r] = wv;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GEMM_BK; kk++) {
            float a[GEMM_TM];
            float b[GEMM_TN];
#pragma unroll
            for (int i = 0; i < GEMM_TM; i++) a[i] = xs[kk][ty * GEMM_TM + i];
#pragma unroll
            for (int j = 0; j < GEMM_TN; j++) b[j] = ws[kk][tx * GEMM_TN + j];
#pragma unroll
            for (int i = 0; i < GEMM_TM; i++)
#pragma unroll
                for (int j = 0; j < GEMM_TN; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < GEMM_TM; i++) {
        int m = m0 + ty * GEMM_TM + i;
        if (m >= tokens) continue;
#pragma unroll
        for (int j = 0; j < GEMM_TN; j++) {
            int n = n0 + tx * GEMM_TN + j;
            if (n >= N) continue;
            float v = acc[i][j];
            if (BIAS) v += bias[n];
            float* o = out + (size_t)m * N + n;
            *o = RESIDUAL ? *o + v : v;
        }
    }
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(gmem));
}

__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(s), "l"(gmem));
}

__device__ __forceinline__ void cp_async16_zfill(void* smem, const void* gmem, bool valid) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}

template <int PENDING>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(PENDING));
}

__device__ __forceinline__ void mma_bf16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ unsigned bf16_bits_rn(float v) {
    unsigned u = __float_as_uint(v);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}


__device__ __forceinline__ void split_hi_lo(float v, unsigned& hi, unsigned& lo) {
    hi = bf16_bits_rn(v);
    lo = bf16_bits_rn(v - __uint_as_float(hi << 16));
}

__device__ __forceinline__ void ldsm_x4(unsigned* r, const void* p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}

__device__ __forceinline__ void ldsm_x4_t(unsigned* r, const void* p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}

__device__ __forceinline__ unsigned q8_pair_bf16(unsigned two_bytes) {
    int q0 = (signed char)(two_bytes & 0xff);
    int q1 = (signed char)((two_bytes >> 8) & 0xff);
    return (__float_as_uint((float)q0) >> 16) | (__float_as_uint((float)q1) & 0xffff0000u);
}

__device__ __forceinline__ void split_store2(bf16_t* hi, bf16_t* lo, size_t at, float a, float b) {
    unsigned ha, la, hb, lb;
    split_hi_lo(a, ha, la);
    split_hi_lo(b, hb, lb);
    *(unsigned*)(hi + at) = ha | (hb << 16);
    *(unsigned*)(lo + at) = la | (lb << 16);
}

template <int CPR>
__device__ __forceinline__ int swz(int r, int c) {
    static_assert(CPR == 4 || CPR % 8 == 0 || CPR % 8 == 4, "head_dim of 32, or a multiple of 32 or 32 + 64k");
    constexpr int GROUP_ROWS = CPR >= 8 ? 1 : 8 / CPR;
    constexpr int MASK = CPR >= 8 ? 7 : CPR - 1;
    int m = (r / GROUP_ROWS) & MASK;
    if (CPR % 8 == 4 && CPR > 8 && c >= CPR - 4) m &= 3;
    return r * CPR + (c ^ m);
}

constexpr int ACC_PLAIN = 0;
constexpr int ACC_SCALED = 1;
constexpr int ACC_DIRECT = 2;

template <typename Self>
struct DecBase {
    static constexpr int ACC = ACC_PLAIN;
    static constexpr bool LDSM = true;
    static constexpr int WARPS = LINEAR_WARPS;
    static constexpr int PAIR = 1;
    static constexpr bool STRIDE = false;
    template <int BK> static constexpr int wrow = BK * 2;
    template <int BK> static constexpr int w_chunks = BK / 8;
    template <int K, int ROWS>
    static __device__ __forceinline__ void rows(const void* w, const void* s, int row0, int stride, const float* x, int lane, float* out) {
#pragma unroll
        for (int r = 0; r < ROWS; r++) out[r] = warp_sum(Self::template dot<K>(w, s, row0 + r * stride, x, lane));
    }
    template <int W> static __device__ __forceinline__ int x_at(int i) { return i; }
    template <int K> static __device__ __forceinline__ unsigned col(const void*, int) { return 0; }
    template <int K, int BK> static __device__ __forceinline__ float scale(const void*, unsigned, int) { return 1.0f; }
    static __device__ __forceinline__ void frag(unsigned*, const unsigned char*, int, int, int) {}
    template <int MI, int NJ> static __device__ __forceinline__ void finish(float (&)[MI][NJ][4], const void*) {}
};

struct DecBf16 : DecBase<DecBf16> {
    template <int K, int BK, int CPR, int WROW>
    static __device__ __forceinline__ void load(unsigned char* ws, const void* w, const void*, int r, int n, int kt, int ck) {
        cp_async16(ws + swz<CPR>(r, ck) * 16, (const char*)w + ((size_t)n * K + kt * BK) * 2 + ck * 16);
    }
    template <int K> static __device__ __forceinline__ float dot(const void* w, const void*, int row, const float* x, int lane) {
        return dot_bf16<K>(w, row, x, lane);
    }
    template <int K> static __device__ __forceinline__ float at(const void* w, const void*, int n, int k) {
        return bf16_to_f32(((const bf16_t*)w)[(size_t)n * K + k]);
    }
};

template <typename Self, int GROUP_K>
struct DecBytes : DecBase<Self> {
    static constexpr int ACC = ACC_SCALED;
    static constexpr bool LDSM = false;
    template <int BK> static constexpr int wrow = BK + 16;
    template <int BK> static constexpr int w_chunks = BK / 16;
    template <int K, int BK, int CPR, int WROW>
    static __device__ __forceinline__ void load(unsigned char* ws, const void* w, const void*, int r, int n, int kt, int ck) {
        static_assert(GROUP_K % BK == 0, "byte weight tiles stay inside one scale group");
        cp_async16(ws + r * WROW + ck * 16, (const char*)w + (size_t)n * K + kt * BK + ck * 16);
    }
    static __device__ __forceinline__ void frag(unsigned* bw, const unsigned char* row, int ks, int t, int) {
        const unsigned char* p = row + ks * 16 + 2 * t;
        bw[0] = Self::pair(*(const unsigned short*)p);
        bw[1] = Self::pair(*(const unsigned short*)(p + 8));
    }
    template <int K, int BK> static __device__ __forceinline__ float scale(const void* s, unsigned col, int kt) {
        return ((const float*)s)[col + kt * BK / GROUP_K];
    }
};

struct DecQ8 : DecBytes<DecQ8, Q8_GROUP> {
    static __device__ __forceinline__ unsigned pair(unsigned two) { return q8_pair_bf16(two); }
    template <int K> static __device__ __forceinline__ unsigned col(const void*, int c) { return (unsigned)c * (K / Q8_GROUP); }
    template <int K> static __device__ __forceinline__ float dot(const void* w, const void* s, int row, const float* x, int lane) {
        return dot_q8<K>(w, (const float*)s, row, x, lane);
    }
    template <int K> static __device__ __forceinline__ float at(const void* w, const void* s, int n, int k) {
        return (float)((const i8_t*)w)[(size_t)n * K + k] * ((const float*)s)[(size_t)n * (K / Q8_GROUP) + k / Q8_GROUP];
    }
};

struct DecMxfp8 : DecBase<DecMxfp8> {
    static constexpr bool LDSM = false;
    static constexpr int HEAD = 16;
    template <int BK> static constexpr int wrow = BK + HEAD;
    template <int BK> static constexpr int w_chunks = BK / 16 + 1;
    template <int K, int BK, int CPR, int WROW>
    static __device__ __forceinline__ void load(unsigned char* ws, const void* w, const void* s, int r, int n, int kt, int ck) {
        static_assert(K % (4 * MXFP8_GROUP) == 0 && BK % (2 * MXFP8_GROUP) == 0, "four scales make one aligned word");
        if (ck == 0)
            cp_async4(ws + r * WROW, (const unsigned char*)s + (size_t)n * (K / MXFP8_GROUP) + (kt * BK / MXFP8_GROUP & ~3));
        else
            cp_async16(ws + r * WROW + ck * 16, (const char*)w + (size_t)n * K + kt * BK + (ck - 1) * 16);
    }
    static __device__ __forceinline__ unsigned pair(unsigned two, float scale) {
        return (__float_as_uint(e4m3_to_f32(two & 0xffu) * scale) >> 16) | (__float_as_uint(e4m3_to_f32(two >> 8) * scale) & 0xffff0000u);
    }
    static __device__ __forceinline__ void frag(unsigned* bw, const unsigned char* row, int ks, int t, int first) {
        float scale = e8m0_to_f32(row[(first / MXFP8_GROUP & 3) + ks * 16 / MXFP8_GROUP]);
        const unsigned char* p = row + HEAD + ks * 16 + 2 * t;
        bw[0] = pair(*(const unsigned short*)p, scale);
        bw[1] = pair(*(const unsigned short*)(p + 8), scale);
    }
    template <int K> static __device__ __forceinline__ float dot(const void* w, const void* s, int row, const float* x, int lane) {
        static_assert(K % 16 == 0, "mxfp8 rows load 16 bytes per lane");
        const unsigned char* wr = (const unsigned char*)w + (size_t)row * K;
        const unsigned char* sr = (const unsigned char*)s + (size_t)row * (K / MXFP8_GROUP);
        float acc = 0.0f;
#pragma unroll 2
        for (int k = lane * 16; k < K; k += 512) acc += e4m3_dot16(load_stream(wr + k), x + k) * e8m0_to_f32(sr[k / MXFP8_GROUP]);
        return acc;
    }
    template <int K> static __device__ __forceinline__ float at(const void* w, const void* s, int n, int k) {
        return e4m3_to_f32(((const unsigned char*)w)[(size_t)n * K + k]) * e8m0_to_f32(((const unsigned char*)s)[(size_t)n * (K / MXFP8_GROUP) + k / MXFP8_GROUP]);
    }
};

struct DecFp8 : DecBytes<DecFp8, FP8_BLOCK> {
    static __device__ __forceinline__ unsigned pair(unsigned two) { return e4m3_pair_bf16(two); }
    template <int K> static __device__ __forceinline__ unsigned col(const void* s, int c) { return __float_as_uint(__ldg((const float*)s + c)); }
    template <int K> static __device__ __forceinline__ float dot(const void* w, const void* s, int row, const float* x, int lane) {
        return dot_fp8<K>(w, (const float*)s, row, x, lane);
    }
    template <int K> static __device__ __forceinline__ float at(const void* w, const void* s, int n, int k) {
        return e4m3_to_f32(((const unsigned char*)w)[(size_t)n * K + k]) * fp8_row_scales((const float*)s, n)[k / FP8_BLOCK];
    }
};


__device__ __forceinline__ unsigned f32x2_to_e4m3x2(float lo, float hi) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}

constexpr float FP8_MAX = 448.0f;

