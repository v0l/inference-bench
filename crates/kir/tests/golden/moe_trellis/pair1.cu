__device__ __forceinline__ float tr_h2f(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

__device__ __forceinline__ unsigned short tr_hfma(unsigned short a, unsigned short b, unsigned short c) {
    unsigned short r;
    asm("fma.rn.f16 %0, %1, %2, %3;" : "=h"(r) : "h"(a), "h"(b), "h"(c));
    return r;
}

__device__ __forceinline__ unsigned short tr_hadd(unsigned short a, unsigned short b) {
    unsigned short r;
    asm("add.rn.f16 %0, %1, %2;" : "=h"(r) : "h"(a), "h"(b));
    return r;
}

__constant__ unsigned TR_PAIR1[21][4] = {
    {0x58f41bf3u, 3u, 0x8ed78c13u, 0x8eee8c03u},
    {0x58f41bf3u, 3u, 0x8ed78c13u, 0x8eee8c03u},
    {0x7aa2be15u, 3u, 0x8ed78c13u, 0x8ece8c03u},
    {0x7b229e11u, 3u, 0x8ed78c13u, 0x8ece8c03u},
    {0x3b22be15u, 3u, 0x8ed78c13u, 0x8ece8c03u},
    {0x46c63e17u, 19u, 0x8f9a8e6eu, 0x8e258ffeu},
    {0x46c63e17u, 19u, 0x8f9a8e6eu, 0x8e258ffeu},
    {0x46c63e17u, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0x46c63e17u, 19u, 0x8f9a8e6eu, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0x82439f67u, 19u, 0x8e6e8f9au, 0x8e258faeu},
    {0xe2c7fc0du, 19u, 0x8f408fb0u, 0x8f918f89u},
    {0xe2c7fc0du, 19u, 0x8f408fa0u, 0x8f118fc9u},
    {0xe2c7fc0du, 19u, 0x8f408fa0u, 0x8f118fc9u},
    {0xe2c7fc0du, 19u, 0x8f408fa0u, 0x8f118fc9u},
};

__device__ __forceinline__ unsigned short tr_pair1_half(unsigned m) {
    unsigned short s = tr_hadd((unsigned short)(m & 0xffffu), (unsigned short)(m >> 16));
    return tr_hfma(s, (unsigned short)0x6c00u, (unsigned short)0x8000u);
}

__device__ __forceinline__ void tr_pair1(unsigned x, int words, unsigned short* out) {
    const unsigned* row = TR_PAIR1[(words - 24) / 2];
    unsigned product = x * row[0];
    out[0] = tr_pair1_half(product & row[2]);
    out[1] = tr_pair1_half(((product << row[1]) | (product >> (32 - row[1]))) & row[3]);
}

__device__ __forceinline__ unsigned tr_state(const unsigned short* tile, int halves, int i) {
    int total = 16 * halves;
    int start = ((i + 1) * halves / 16 + total - 16) % total;
    int w = start >> 5;
    int words = total >> 5;
    int w1 = (w + 1) % words;
    unsigned a = (unsigned)tile[2 * w] | ((unsigned)tile[2 * w + 1] << 16);
    unsigned b = (unsigned)tile[2 * w1] | ((unsigned)tile[2 * w1 + 1] << 16);
    unsigned long long merged = ((unsigned long long)a << 32) | b;
    return (unsigned)(merged >> (64 - 16 - (start & 31))) & 0xffffu;
}

__device__ __forceinline__ void tr_hadamard(float* v, int len) {
    const int half = 128 / 2;
    for (int h = 1; h < 128; h <<= 1) {
        for (int p = threadIdx.x; p < len / 2; p += blockDim.x) {
            int base = p / half * 128;
            int within = p % half;
            int j = base + within / h * 2 * h + within % h;
            float a = v[j], b = v[j + h];
            v[j] = a + b;
            v[j + h] = a - b;
        }
        __syncthreads();
    }
    const float scale = rsqrtf((float)128);
    for (int i = threadIdx.x; i < len; i += blockDim.x) v[i] *= scale;
    __syncthreads();
}

__device__ __forceinline__ void tr_block(const unsigned char* tiles, const unsigned short* slot, const float* x, int K, int N, int nb, float* xs, float* part, float* ob) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int halves = slot[0] & 255;
    const unsigned short* suh = slot + 5;
    const unsigned short* svh = suh + K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i] * tr_h2f(suh[i]);
    __syncthreads();
    tr_hadamard(xs, K);
    float acc[8][2];
#pragma unroll
    for (int t = 0; t < 8; t++) acc[t][0] = acc[t][1] = 0.0f;
    int r0 = (lane & 3) * 2;
    const int rows[4] = {0, 1, 8, 9};
    for (int tk = warp; tk < K / 16; tk += warps) {
        const float* xr = xs + tk * 16 + r0;
#pragma unroll
        for (int t = 0; t < 8; t++) {
            const unsigned short* tile = (const unsigned short*)tiles + ((size_t)((nb * 8 + t) & ~1) * (K / 16) + 2 * tk + (t & 1)) * halves;
#pragma unroll
            for (int p = 0; p < 4; p++) {
                unsigned short w[2];
                tr_pair1(tr_state(tile, halves, 2 * (lane * 4 + p) + 1), halves, w);
#pragma unroll
                for (int h = 0; h < 2; h++) acc[t][(2 * p + h) / 4] += xr[rows[(2 * p + h) & 3]] * tr_h2f(w[h]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 8; t++) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            float v = acc[t][c];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if ((lane & 3) == 0) part[warp * 128 + t * 16 + (lane >> 2) + c * 8] = v;
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < 128; c += blockDim.x) {
        float v = 0.0f;
        for (int w = 0; w < warps; w++) v += part[w * 128 + c];
        ob[c] = v;
    }
    __syncthreads();
    tr_hadamard(ob, 128);
    for (int c = threadIdx.x; c < 128; c += blockDim.x) ob[c] *= tr_h2f(svh[nb * 128 + c]);
    __syncthreads();
}

__device__ __forceinline__ void tr_shared_block(const unsigned short* w, const float* x, int K, int nb, float* ob) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    for (int c = warp; c < 128; c += warps) {
        const unsigned short* wr = w + (size_t)(nb * 128 + c) * K;
        float acc = 0.0f;
        for (int i = lane; i < K; i += 32) acc += __uint_as_float((unsigned)wr[i] << 16) * x[i];
        acc = warp_sum(acc);
        if (lane == 0) ob[c] = acc;
    }
    __syncthreads();
}

__device__ __forceinline__ size_t tr_tile_at(const unsigned short* slot, int expert) {
    size_t stride = (unsigned)slot[1] | ((unsigned)slot[2] << 16);
    size_t offset = (unsigned)slot[3] | ((unsigned)slot[4] << 16);
    return ((size_t)expert * stride + offset) * 64;
}

extern "C" __global__ void __launch_bounds__(256) moe_up_tr(const unsigned char* gw, const unsigned short* gs, const unsigned short* gsh, const unsigned char* uw, const unsigned short* us, const unsigned short* ush,
                                                                                     const float* eb, const float* xn, const int* idx, float* act, int sfrom, int soff) {
    extern __shared__ float sm[];
    int pair = blockIdx.x;
    int nb = blockIdx.y;
    int expert = idx[pair];
    if (expert < 0) return;
    bool sh = expert >= sfrom;
    size_t shi = expert - soff;
    int t = MOE_INPUT_SCALED ? pair : pair / MOE_PAIRS;
    const float* x = xn + (size_t)t * MOE_WIDTH;
    float* xs = sm;
    float* part = xs + MOE_WIDTH;
    float* og = part + (blockDim.x >> 5) * 128;
    float* ou = og + 128;
    if (sh) {
        size_t at = shi * MOE_INTER * MOE_WIDTH;
        if (!MOE_MAPPED) tr_shared_block(gsh + at, x, MOE_WIDTH, nb, og);
        tr_shared_block(ush + at, x, MOE_WIDTH, nb, ou);
    } else {
        size_t slot = (size_t)expert * (5 + MOE_WIDTH + MOE_INTER);
        if (!MOE_MAPPED) tr_block(gw + tr_tile_at(gs + slot, expert), gs + slot, x, MOE_WIDTH, MOE_INTER, nb, xs, part, og);
        tr_block(uw + tr_tile_at(us + slot, expert), us + slot, x, MOE_WIDTH, MOE_INTER, nb, xs, part, ou);
    }
    for (int c = threadIdx.x; c < 128; c += blockDim.x) {
        int row = nb * 128 + c;
        float g = og[c], u = ou[c];
        if (MOE_EBIAS) {
            g += eb[(size_t)expert * 2 * MOE_INTER + row];
            u += eb[((size_t)expert * 2 + 1) * MOE_INTER + row];
        }
        act[(size_t)pair * MOE_INTER + row] = MOE_MAPPED ? mapped_act(u) : (sh ? gated_act(g, u) : expert_gated_act(g, u));
    }
}

extern "C" __global__ void __launch_bounds__(256) moe_down_tr(const unsigned char* w, const unsigned short* s, const unsigned short* shw, const float* db, const float* act, const int* idx, float* out, int sfrom, int soff) {
    extern __shared__ float sm[];
    int pair = blockIdx.x;
    int nb = blockIdx.y;
    int expert = idx[pair];
    if (expert < 0) return;
    bool sh = expert >= sfrom;
    size_t shi = expert - soff;
    const float* x = act + (size_t)pair * MOE_INTER;
    float* xs = sm;
    float* part = xs + MOE_INTER;
    float* ob = part + (blockDim.x >> 5) * 128;
    if (sh) {
        tr_shared_block(shw + shi * MOE_WIDTH * MOE_INTER, x, MOE_INTER, nb, ob);
    } else {
        size_t slot = (size_t)expert * (5 + MOE_INTER + MOE_WIDTH);
        tr_block(w + tr_tile_at(s + slot, expert), s + slot, x, MOE_INTER, MOE_WIDTH, nb, xs, part, ob);
    }
    for (int c = threadIdx.x; c < 128; c += blockDim.x) {
        int row = nb * 128 + c;
        float v = ob[c];
        if (MOE_EBIAS) v += db[(size_t)expert * MOE_WIDTH + row];
        out[(size_t)pair * MOE_WIDTH + row] = v;
    }
}

__device__ __forceinline__ float tr_h2f(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

__device__ __forceinline__ unsigned short tr_hfma(unsigned short a, unsigned short b, unsigned short c) {
    unsigned short r;
    asm("fma.rn.f16 %0, %1, %2, %3;" : "=h"(r) : "h"(a), "h"(b), "h"(c));
    return r;
}

__device__ __forceinline__ unsigned short tr_hadd(unsigned short a, unsigned short b) {
    unsigned short r;
    asm("add.rn.f16 %0, %1, %2;" : "=h"(r) : "h"(a), "h"(b));
    return r;
}

__constant__ unsigned TR_PAIR1[21][4] = {
    {0x58f41bf3u, 3u, 0x8ed78c13u, 0x8eee8c03u},
    {0x58f41bf3u, 3u, 0x8ed78c13u, 0x8eee8c03u},
    {0x7aa2be15u, 3u, 0x8ed78c13u, 0x8ece8c03u},
    {0x7b229e11u, 3u, 0x8ed78c13u, 0x8ece8c03u},
    {0x3b22be15u, 3u, 0x8ed78c13u, 0x8ece8c03u},
    {0x46c63e17u, 19u, 0x8f9a8e6eu, 0x8e258ffeu},
    {0x46c63e17u, 19u, 0x8f9a8e6eu, 0x8e258ffeu},
    {0x46c63e17u, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0x46c63e17u, 19u, 0x8f9a8e6eu, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0xf75d60ffu, 19u, 0x8e6e8f9au, 0x8e258ffeu},
    {0x82439f67u, 19u, 0x8e6e8f9au, 0x8e258faeu},
    {0xe2c7fc0du, 19u, 0x8f408fb0u, 0x8f918f89u},
    {0xe2c7fc0du, 19u, 0x8f408fa0u, 0x8f118fc9u},
    {0xe2c7fc0du, 19u, 0x8f408fa0u, 0x8f118fc9u},
    {0xe2c7fc0du, 19u, 0x8f408fa0u, 0x8f118fc9u},
};

__device__ __forceinline__ unsigned short tr_pair1_half(unsigned m) {
    unsigned short s = tr_hadd((unsigned short)(m & 0xffffu), (unsigned short)(m >> 16));
    return tr_hfma(s, (unsigned short)0x6c00u, (unsigned short)0x8000u);
}

__device__ __forceinline__ void tr_pair1(unsigned x, int words, unsigned short* out) {
    const unsigned* row = TR_PAIR1[(words - 24) / 2];
    unsigned product = x * row[0];
    out[0] = tr_pair1_half(product & row[2]);
    out[1] = tr_pair1_half(((product << row[1]) | (product >> (32 - row[1]))) & row[3]);
}

__device__ __forceinline__ unsigned tr_state(const unsigned short* tile, int halves, int i) {
    int total = 16 * halves;
    int start = ((i + 1) * halves / 16 + total - 16) % total;
    int w = start >> 5;
    int words = total >> 5;
    int w1 = (w + 1) % words;
    unsigned a = (unsigned)tile[2 * w] | ((unsigned)tile[2 * w + 1] << 16);
    unsigned b = (unsigned)tile[2 * w1] | ((unsigned)tile[2 * w1 + 1] << 16);
    unsigned long long merged = ((unsigned long long)a << 32) | b;
    return (unsigned)(merged >> (64 - 16 - (start & 31))) & 0xffffu;
}

__device__ __forceinline__ void tr_hadamard(float* v, int len) {
    const int half = 128 / 2;
    for (int h = 1; h < 128; h <<= 1) {
        for (int p = threadIdx.x; p < len / 2; p += blockDim.x) {
            int base = p / half * 128;
            int within = p % half;
            int j = base + within / h * 2 * h + within % h;
            float a = v[j], b = v[j + h];
            v[j] = a + b;
            v[j + h] = a - b;
        }
        __syncthreads();
    }
    const float scale = rsqrtf((float)128);
    for (int i = threadIdx.x; i < len; i += blockDim.x) v[i] *= scale;
    __syncthreads();
}

__device__ __forceinline__ void tr_block(const unsigned char* tiles, const unsigned short* slot, const float* x, int K, int N, int nb, float* xs, float* part, float* ob) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int halves = slot[0] & 255;
    const unsigned short* suh = slot + 5;
    const unsigned short* svh = suh + K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i] * tr_h2f(suh[i]);
    __syncthreads();
    tr_hadamard(xs, K);
    float acc[8][2];
#pragma unroll
    for (int t = 0; t < 8; t++) acc[t][0] = acc[t][1] = 0.0f;
    int r0 = (lane & 3) * 2;
    const int rows[4] = {0, 1, 8, 9};
    for (int tk = warp; tk < K / 16; tk += warps) {
        const float* xr = xs + tk * 16 + r0;
#pragma unroll
        for (int t = 0; t < 8; t++) {
            const unsigned short* tile = (const unsigned short*)tiles + ((size_t)((nb * 8 + t) & ~1) * (K / 16) + 2 * tk + (t & 1)) * halves;
#pragma unroll
            for (int p = 0; p < 4; p++) {
                unsigned short w[2];
                tr_pair1(tr_state(tile, halves, 2 * (lane * 4 + p) + 1), halves, w);
#pragma unroll
                for (int h = 0; h < 2; h++) acc[t][(2 * p + h) / 4] += xr[rows[(2 * p + h) & 3]] * tr_h2f(w[h]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 8; t++) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            float v = acc[t][c];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if ((lane & 3) == 0) part[warp * 128 + t * 16 + (lane >> 2) + c * 8] = v;
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < 128; c += blockDim.x) {
        float v = 0.0f;
        for (int w = 0; w < warps; w++) v += part[w * 128 + c];
        ob[c] = v;
    }
    __syncthreads();
    tr_hadamard(ob, 128);
    for (int c = threadIdx.x; c < 128; c += blockDim.x) ob[c] *= tr_h2f(svh[nb * 128 + c]);
    __syncthreads();
}

__device__ __forceinline__ void tr_shared_block(const unsigned short* w, const float* x, int K, int nb, float* ob) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    for (int c = warp; c < 128; c += warps) {
        const unsigned short* wr = w + (size_t)(nb * 128 + c) * K;
        float acc = 0.0f;
        for (int i = lane; i < K; i += 32) acc += __uint_as_float((unsigned)wr[i] << 16) * x[i];
        acc = warp_sum(acc);
        if (lane == 0) ob[c] = acc;
    }
    __syncthreads();
}

__device__ __forceinline__ size_t tr_tile_at(const unsigned short* slot, int expert) {
    size_t stride = (unsigned)slot[1] | ((unsigned)slot[2] << 16);
    size_t offset = (unsigned)slot[3] | ((unsigned)slot[4] << 16);
    return ((size_t)expert * stride + offset) * 64;
}

extern "C" __global__ void __launch_bounds__(256) moe_up_t_tr(const unsigned char* gw, const unsigned short* gs, const unsigned short* gsh, const unsigned char* uw, const unsigned short* us, const unsigned short* ush,
                                                                                     const float* eb, const float* xn, const int* idx, float* act, const int* tbl) {
    extern __shared__ float sm[];
    int pair = blockIdx.x;
    int nb = blockIdx.y;
    int expert = idx[pair];
    if (expert < 0) return;
    int eid = expert;
    expert = tbl[expert];
    if (expert == 0) return;
    expert -= 1;
    bool sh = eid >= MOE_LOCAL;
    size_t shi = expert;
    int t = MOE_INPUT_SCALED ? pair : pair / MOE_PAIRS;
    const float* x = xn + (size_t)t * MOE_WIDTH;
    float* xs = sm;
    float* part = xs + MOE_WIDTH;
    float* og = part + (blockDim.x >> 5) * 128;
    float* ou = og + 128;
    if (sh) {
        size_t at = shi * MOE_INTER * MOE_WIDTH;
        if (!MOE_MAPPED) tr_shared_block(gsh + at, x, MOE_WIDTH, nb, og);
        tr_shared_block(ush + at, x, MOE_WIDTH, nb, ou);
    } else {
        size_t slot = (size_t)expert * (5 + MOE_WIDTH + MOE_INTER);
        if (!MOE_MAPPED) tr_block(gw + tr_tile_at(gs + slot, expert), gs + slot, x, MOE_WIDTH, MOE_INTER, nb, xs, part, og);
        tr_block(uw + tr_tile_at(us + slot, expert), us + slot, x, MOE_WIDTH, MOE_INTER, nb, xs, part, ou);
    }
    for (int c = threadIdx.x; c < 128; c += blockDim.x) {
        int row = nb * 128 + c;
        float g = og[c], u = ou[c];
        if (MOE_EBIAS) {
            g += eb[(size_t)eid * 2 * MOE_INTER + row];
            u += eb[((size_t)eid * 2 + 1) * MOE_INTER + row];
        }
        act[(size_t)pair * MOE_INTER + row] = MOE_MAPPED ? mapped_act(u) : (sh ? gated_act(g, u) : expert_gated_act(g, u));
    }
}

extern "C" __global__ void __launch_bounds__(256) moe_down_t_tr(const unsigned char* w, const unsigned short* s, const unsigned short* shw, const float* db, const float* act, const int* idx, float* out, const int* tbl) {
    extern __shared__ float sm[];
    int pair = blockIdx.x;
    int nb = blockIdx.y;
    int expert = idx[pair];
    if (expert < 0) return;
    int eid = expert;
    expert = tbl[expert];
    if (expert == 0) return;
    expert -= 1;
    bool sh = eid >= MOE_LOCAL;
    size_t shi = expert;
    const float* x = act + (size_t)pair * MOE_INTER;
    float* xs = sm;
    float* part = xs + MOE_INTER;
    float* ob = part + (blockDim.x >> 5) * 128;
    if (sh) {
        tr_shared_block(shw + shi * MOE_WIDTH * MOE_INTER, x, MOE_INTER, nb, ob);
    } else {
        size_t slot = (size_t)expert * (5 + MOE_INTER + MOE_WIDTH);
        tr_block(w + tr_tile_at(s + slot, expert), s + slot, x, MOE_INTER, MOE_WIDTH, nb, xs, part, ob);
    }
    for (int c = threadIdx.x; c < 128; c += blockDim.x) {
        int row = nb * 128 + c;
        float v = ob[c];
        if (MOE_EBIAS) v += db[(size_t)eid * MOE_WIDTH + row];
        out[(size_t)pair * MOE_WIDTH + row] = v;
    }
}

