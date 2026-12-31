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

__device__ __forceinline__ void tr_pair1(unsigned x, const unsigned* row, unsigned short* out) {
    unsigned product = x * row[0];
    out[0] = tr_pair1_half(product & row[2]);
    out[1] = tr_pair1_half(__funnelshift_l(product, product, row[1]) & row[3]);
}

struct TrLane {
    int at[3];
    unsigned shift;
    unsigned skip[4];
};

__device__ __forceinline__ void tr_lane(int halves, int lane, TrLane* l) {
    int total = 16 * halves;
    int words = total >> 5;
    int first = (lane * 4 + 1) * halves / 8;
    int start = first - 16;
    if (start < 0) start += total;
    l->shift = start & 31;
    l->at[0] = start >> 5;
    l->at[1] = l->at[0] + 1 == words ? 0 : l->at[0] + 1;
    l->at[2] = l->at[1] + 1 == words ? 0 : l->at[1] + 1;
#pragma unroll
    for (int p = 0; p < 4; p++) l->skip[p] = (lane * 4 + p + 1) * halves / 8 - first;
}

__device__ __forceinline__ void tr_lane_states(const unsigned* tile, const TrLane& l, unsigned* x) {
    unsigned a = tile[l.at[0]], b = tile[l.at[1]], c = tile[l.at[2]];
    unsigned hi = __funnelshift_l(b, a, l.shift), lo = __funnelshift_l(c, b, l.shift);
#pragma unroll
    for (int p = 0; p < 4; p++) x[p] = __funnelshift_l(lo, hi, l.skip[p]) >> 16;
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
    const unsigned* table = TR_PAIR1[(halves - 24) / 2];
    unsigned code[4] = {table[0], table[1], table[2], table[3]};
    const unsigned short* suh = slot + 3;
    const unsigned short* svh = suh + K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i] * tr_h2f(suh[i]);
    __syncthreads();
    tr_hadamard(xs, K);
    TrLane window;
    tr_lane(halves, lane, &window);
    float acc[8][2];
#pragma unroll
    for (int t = 0; t < 8; t++) acc[t][0] = acc[t][1] = 0.0f;
    int r0 = (lane & 3) * 2;
    for (int tk = warp; tk < K / 16; tk += warps) {
        const float* xr = xs + tk * 16 + r0;
        const float xv[4] = {xr[0], xr[1], xr[8], xr[9]};
#pragma unroll
        for (int t = 0; t < 8; t++) {
            const unsigned short* tile = (const unsigned short*)tiles + ((size_t)((nb * 8 + t) & ~1) * (K / 16) + 2 * tk + (t & 1)) * halves;
            unsigned state[4];
            tr_lane_states((const unsigned*)tile, window, state);
#pragma unroll
            for (int p = 0; p < 4; p++) {
                unsigned short w[2];
                tr_pair1(state[p], code, w);
#pragma unroll
                for (int h = 0; h < 2; h++) acc[t][(2 * p + h) / 4] += xv[(2 * p + h) & 3] * tr_h2f(w[h]);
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
    return (size_t)expert * stride * 64;
}

extern "C" __global__ void __launch_bounds__(1024) moe_up_tr(const unsigned char* gw, const unsigned short* gs, const unsigned short* gsh, const unsigned char* uw, const unsigned short* us, const unsigned short* ush,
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
    bool halves = gridDim.z == 2;
    bool gate = !halves || blockIdx.z == 0;
    bool up = !halves || blockIdx.z == 1;
    if (sh) {
        size_t at = shi * MOE_INTER * MOE_WIDTH;
        if (!MOE_MAPPED && gate) tr_shared_block(gsh + at, x, MOE_WIDTH, nb, og);
        if (up) tr_shared_block(ush + at, x, MOE_WIDTH, nb, ou);
    } else {
        size_t slot = (size_t)expert * (3 + MOE_WIDTH + MOE_INTER);
        if (!MOE_MAPPED && gate) tr_block(gw + tr_tile_at(gs + slot, expert), gs + slot, x, MOE_WIDTH, MOE_INTER, nb, xs, part, og);
        if (up) tr_block(uw + tr_tile_at(us + slot, expert), us + slot, x, MOE_WIDTH, MOE_INTER, nb, xs, part, ou);
    }
    for (int c = threadIdx.x; c < 128; c += blockDim.x) {
        int row = nb * 128 + c;
        float g = gate ? og[c] : 0.0f, u = up ? ou[c] : 0.0f;
        if (MOE_EBIAS) {
            g += eb[(size_t)expert * 2 * MOE_INTER + row];
            u += eb[((size_t)expert * 2 + 1) * MOE_INTER + row];
        }
        if (halves) act[((size_t)blockIdx.z * gridDim.x + pair) * MOE_INTER + row] = gate ? g : u;
        else act[(size_t)pair * MOE_INTER + row] = MOE_MAPPED ? mapped_act(u) : (sh ? gated_act(g, u) : expert_gated_act(g, u));
    }
}

extern "C" __global__ void __launch_bounds__(1024) moe_down_tr(const unsigned char* w, const unsigned short* s, const unsigned short* shw, const float* db, const float* act, const int* idx, float* out, int sfrom, int soff, int halves) {
    extern __shared__ float sm[];
    int pair = blockIdx.x;
    int nb = blockIdx.y;
    int expert = idx[pair];
    if (expert < 0) return;
    bool sh = expert >= sfrom;
    size_t shi = expert - soff;
    const float* a = act + (size_t)pair * MOE_INTER;
    float* xs = sm;
    float* part = xs + MOE_INTER;
    float* ob = part + (blockDim.x >> 5) * 128;
    for (int i = threadIdx.x; i < MOE_INTER; i += blockDim.x) {
        float g = a[i];
        if (halves) {
            float u = a[(size_t)gridDim.x * MOE_INTER + i];
            g = sh ? gated_act(g, u) : expert_gated_act(g, u);
        }
        xs[i] = g;
    }
    __syncthreads();
    if (sh) {
        tr_shared_block(shw + shi * MOE_WIDTH * MOE_INTER, xs, MOE_INTER, nb, ob);
    } else {
        size_t slot = (size_t)expert * (3 + MOE_INTER + MOE_WIDTH);
        tr_block(w + tr_tile_at(s + slot, expert), s + slot, xs, MOE_INTER, MOE_WIDTH, nb, xs, part, ob);
    }
    for (int c = threadIdx.x; c < 128; c += blockDim.x) {
        int row = nb * 128 + c;
        float v = ob[c];
        if (MOE_EBIAS) v += db[(size_t)expert * MOE_WIDTH + row];
        out[(size_t)pair * MOE_WIDTH + row] = v;
    }
}

extern "C" __global__ void __launch_bounds__(1024) moe_up_t_tr(const unsigned char* gw, const unsigned short* gs, const unsigned short* gsh, const unsigned char* uw, const unsigned short* us, const unsigned short* ush,
                                                                                     const float* eb, const float* xn, const int* idx, float* act, const int* tbl, int soff) {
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
    size_t shi = expert - soff;
    int t = MOE_INPUT_SCALED ? pair : pair / MOE_PAIRS;
    const float* x = xn + (size_t)t * MOE_WIDTH;
    float* xs = sm;
    float* part = xs + MOE_WIDTH;
    float* og = part + (blockDim.x >> 5) * 128;
    float* ou = og + 128;
    bool halves = gridDim.z == 2;
    bool gate = !halves || blockIdx.z == 0;
    bool up = !halves || blockIdx.z == 1;
    if (sh) {
        size_t at = shi * MOE_INTER * MOE_WIDTH;
        if (!MOE_MAPPED && gate) tr_shared_block(gsh + at, x, MOE_WIDTH, nb, og);
        if (up) tr_shared_block(ush + at, x, MOE_WIDTH, nb, ou);
    } else {
        size_t slot = (size_t)expert * (3 + MOE_WIDTH + MOE_INTER);
        if (!MOE_MAPPED && gate) tr_block(gw + tr_tile_at(gs + slot, expert), gs + slot, x, MOE_WIDTH, MOE_INTER, nb, xs, part, og);
        if (up) tr_block(uw + tr_tile_at(us + slot, expert), us + slot, x, MOE_WIDTH, MOE_INTER, nb, xs, part, ou);
    }
    for (int c = threadIdx.x; c < 128; c += blockDim.x) {
        int row = nb * 128 + c;
        float g = gate ? og[c] : 0.0f, u = up ? ou[c] : 0.0f;
        if (MOE_EBIAS) {
            g += eb[(size_t)eid * 2 * MOE_INTER + row];
            u += eb[((size_t)eid * 2 + 1) * MOE_INTER + row];
        }
        if (halves) act[((size_t)blockIdx.z * gridDim.x + pair) * MOE_INTER + row] = gate ? g : u;
        else act[(size_t)pair * MOE_INTER + row] = MOE_MAPPED ? mapped_act(u) : (sh ? gated_act(g, u) : expert_gated_act(g, u));
    }
}

extern "C" __global__ void __launch_bounds__(1024) moe_down_t_tr(const unsigned char* w, const unsigned short* s, const unsigned short* shw, const float* db, const float* act, const int* idx, float* out, const int* tbl, int soff, int halves) {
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
    size_t shi = expert - soff;
    const float* a = act + (size_t)pair * MOE_INTER;
    float* xs = sm;
    float* part = xs + MOE_INTER;
    float* ob = part + (blockDim.x >> 5) * 128;
    for (int i = threadIdx.x; i < MOE_INTER; i += blockDim.x) {
        float g = a[i];
        if (halves) {
            float u = a[(size_t)gridDim.x * MOE_INTER + i];
            g = sh ? gated_act(g, u) : expert_gated_act(g, u);
        }
        xs[i] = g;
    }
    __syncthreads();
    if (sh) {
        tr_shared_block(shw + shi * MOE_WIDTH * MOE_INTER, xs, MOE_INTER, nb, ob);
    } else {
        size_t slot = (size_t)expert * (3 + MOE_INTER + MOE_WIDTH);
        tr_block(w + tr_tile_at(s + slot, expert), s + slot, xs, MOE_INTER, MOE_WIDTH, nb, xs, part, ob);
    }
    for (int c = threadIdx.x; c < 128; c += blockDim.x) {
        int row = nb * 128 + c;
        float v = ob[c];
        if (MOE_EBIAS) v += db[(size_t)eid * MOE_WIDTH + row];
        out[(size_t)pair * MOE_WIDTH + row] = v;
    }
}

