constexpr int MOE_E = 8;
constexpr int MOE_LOCAL = 8;
constexpr int MOE_K = 2;
constexpr int MOE_PAIRS = 3;
constexpr int MOE_INTER = 32;
constexpr int MOE_SHARED = 1;
constexpr bool MOE_NORM_TOPK = true;
constexpr float MOE_ROUTED_SCALE = 1e0f;
constexpr float MOE_OUT_SCALE = 1e0f;
constexpr bool MOE_SHARED_GATE = true;
constexpr bool MOE_SIGMOID = false;
constexpr bool MOE_SOFTPLUS = false;
constexpr int MOE_GROUPS = 1;
constexpr int MOE_TOPK_GROUP = 1;
constexpr bool MOE_BIAS = true;
constexpr bool MOE_ROUTER_BIAS = false;
constexpr bool MOE_EBIAS = false;
constexpr bool MOE_HASH = false;
constexpr int MOE_BLOCK = 32;
constexpr bool MOE_MAPPED = false;
constexpr int MOE_UP_WEIGHTS = 2;
constexpr bool MOE_INPUT_SCALED = false;
constexpr bool MOE_INPUT_NORM = true;
constexpr int MOE_WIDTH = 128;
constexpr bool MOE_ASSIGN = false;
__device__ __forceinline__ float moe_act(int slot, float g, float u) {
    return slot < MOE_LOCAL ? expert_gated_act(g, u) : gated_act(g, u);
}

constexpr int MOE_WARPS = 8;
constexpr int MOE_FP8_ROWS = 128;
template <int K> constexpr int MOE_FP8_KB = (K + FP8_BLOCK - 1) / FP8_BLOCK;
template <int ROWS, int K> constexpr int MOE_FP8_GRID = ((ROWS + MOE_FP8_ROWS - 1) / MOE_FP8_ROWS) * MOE_FP8_KB<K>;

__device__ __forceinline__ float moe_e2m1(unsigned n) {
    return __uint_as_float(((n & 8u) << 28) | ((n & 7u) << 22)) * __uint_as_float(0x7e800000u);
}

template <int K, int NC>
__device__ __forceinline__ void moe_rows_fp4(const unsigned char* wr, const unsigned char* sb, const float* xs, int lane, int live, float* acc) {
    for (int grp = lane; grp < K / 16; grp += 32) {
        uint2 q = *(const uint2*)(wr + (size_t)grp * 8);
        float v[16];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            unsigned byte = ((i < 4 ? q.x : q.y) >> (8 * (i & 3))) & 0xffu;
            v[2 * i] = moe_e2m1(byte & 0xfu);
            v[2 * i + 1] = moe_e2m1(byte >> 4);
        }
        float sc = e4m3_to_f32(sb[grp]);
#pragma unroll
    for (int j = 0; j < NC; j++) {
        if (j < live) {
            float part = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; i++) part += v[i] * xs[j * K + grp * 16 + i];
            acc[j] += part * sc;
        }
    }
    }
}

template <int K, int NC>
__device__ __forceinline__ void moe_rows_mx(const unsigned char* wr, const unsigned char* sb, const float* xs, int lane, int live, float* acc) {
    for (int grp = lane; grp < K / MOE_BLOCK; grp += 32) {
        float sc = __uint_as_float((unsigned)sb[grp] << 23);
#pragma unroll
        for (int c = 0; c < MOE_BLOCK / 32; c++) {
            uint4 q = *(const uint4*)(wr + (size_t)grp * (MOE_BLOCK / 2) + c * 16);
            float v[32];
#pragma unroll
            for (int i = 0; i < 16; i++) {
                unsigned word = i < 4 ? q.x : i < 8 ? q.y : i < 12 ? q.z : q.w;
                unsigned byte = (word >> (8 * (i & 3))) & 0xffu;
                v[2 * i] = moe_e2m1(byte & 0xfu);
                v[2 * i + 1] = moe_e2m1(byte >> 4);
            }
    #pragma unroll
        for (int j = 0; j < NC; j++) {
            if (j < live) {
                float part = 0.0f;
    #pragma unroll
                for (int i = 0; i < 32; i++) part += v[i] * xs[j * K + grp * MOE_BLOCK + c * 32 + i];
                acc[j] += part * sc;
            }
        }
        }
    }
}

template <int Q, int K, int ROWS>
__device__ __forceinline__ float moe_dot(const void* w, const unsigned char* s, const float* g, int expert, int row, const float* xs, int lane) {
    size_t at = (size_t)expert * ROWS + row;
    float acc = 0.0f;
    if (Q == 1) {
        const unsigned char* wb = (const unsigned char*)w + at * (K / 2);
        const unsigned char* sb = s + at * (K / 16);
        float col[1] = {0.0f};
        moe_rows_fp4<K, 1>(wb, sb, xs, lane, 1, col);
        acc = col[0] * g[expert];
    } else if (Q == 3) {
        constexpr int KP = (K + 127) / 128 * 128;
        float col[1] = {0.0f};
        moe_rows_mx<K, 1>((const unsigned char*)w + at * (KP / 2), s + at * (KP / MOE_BLOCK), xs, lane, 1, col);
        acc = col[0];
    } else if (Q == 2) {
        const float* sg = g + (size_t)expert * MOE_FP8_GRID<ROWS, K> + (row / MOE_FP8_ROWS) * MOE_FP8_KB<K>;
        acc = dot_fp8_scaled<K>((const unsigned char*)w + at * K, sg, xs, lane);
    } else {
        acc = dot_bf16<K>(w, (int)at, xs, lane);
    }
    return warp_sum(acc);
}

template <int Q>
__device__ __forceinline__ void moe_up_impl(const void* gw, const unsigned char* gs, const float* gg, const void* uw, const unsigned char* us, const float* ug, const float* eb, const float* xn, const int* idx, float* act) {
    __shared__ __align__(16) float xs[MOE_WIDTH];
    int pair = blockIdx.x;
    int t = MOE_INPUT_SCALED ? pair : pair / MOE_PAIRS;
    int expert = idx[pair];
    if (expert < 0) return;
    for (int i = threadIdx.x; i < MOE_WIDTH; i += 256) xs[i] = xn[(size_t)t * MOE_WIDTH + i];
    __syncthreads();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.y * MOE_WARPS + warp;
    if (row >= MOE_INTER) return;
    float g = MOE_MAPPED ? 0.0f : moe_dot<Q, MOE_WIDTH, MOE_INTER>(gw, gs, gg, expert, row, xs, lane);
    float u = moe_dot<Q, MOE_WIDTH, MOE_INTER>(uw, us, ug, expert, row, xs, lane);
    if (MOE_EBIAS) {
        g += eb[(size_t)expert * 2 * MOE_INTER + row];
        u += eb[((size_t)expert * 2 + 1) * MOE_INTER + row];
    }
    if (lane == 0) act[(size_t)pair * MOE_INTER + row] = MOE_MAPPED ? mapped_act(u) : moe_act(expert, g, u);
}

template <int Q>
__device__ __forceinline__ void moe_down_impl(const void* w, const unsigned char* s, const float* g, const float* db, const float* act, const int* idx, float* out) {
    __shared__ __align__(16) float xs[MOE_INTER];
    int pair = blockIdx.x;
    int expert = idx[pair];
    if (expert < 0) return;
    for (int i = threadIdx.x; i < MOE_INTER; i += 256) xs[i] = act[(size_t)pair * MOE_INTER + i];
    __syncthreads();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.y * MOE_WARPS + warp;
    if (row >= MOE_WIDTH) return;
    float v = moe_dot<Q, MOE_INTER, MOE_WIDTH>(w, s, g, expert, row, xs, lane);
    if (MOE_EBIAS) v += db[(size_t)expert * MOE_WIDTH + row];
    if (lane == 0) out[(size_t)pair * MOE_WIDTH + row] = v;
}

constexpr int MOE_LOGIT_PER_WARP = 4;
constexpr int MOE_LOGIT_TOKENS = 4;

template <int PER_WARP, int TOKENS>
__device__ __forceinline__ void moe_route_logits_impl(const float* x, const float* ln, const bf16_t* router, const float* shared_gate, const float* router_bias, float* xn, float* logits, int n) {
    extern __shared__ __align__(16) float xs[];
    __shared__ float red[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int t0 = blockIdx.y * MOE_LOGIT_TOKENS;
    int live = min(MOE_LOGIT_TOKENS, n - t0);
    if (blockIdx.x * 8 * PER_WARP > MOE_E) return;
    for (int j = 0; j < live; j++) {
        int t = t0 + j;
        const float* xr = x + (size_t)t * HIDDEN;
        float ss = 0.0f;
        for (int i = tid * 4; i < HIDDEN; i += 1024) {
            float4 v = *(const float4*)(xr + i);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        float total = block_reduce<false>(ss, red);
        float inv = MOE_INPUT_NORM ? rsqrtf(total / HIDDEN + EPS) : 1.0f;
        for (int i = tid; i < HIDDEN; i += 256) {
            float v = MOE_INPUT_NORM ? xr[i] * inv * ln[i] : xr[i];
            xs[j * HIDDEN + i] = v;
            if (blockIdx.x == 0) xn[(size_t)t * HIDDEN + i] = v;
        }
    }
    __syncthreads();
    constexpr int AHEAD = 2 * MOE_LOGIT_PER_WARP / PER_WARP;
    float a[PER_WARP][TOKENS];
#pragma unroll
    for (int q = 0; q < PER_WARP; q++)
#pragma unroll
        for (int j = 0; j < TOKENS; j++) a[q][j] = 0.0f;
    int e0 = (blockIdx.x * 8 + warp) * PER_WARP;
    if (e0 >= MOE_E + 1) return;
    for (int c0 = lane; c0 < HIDDEN / 8; c0 += 32 * AHEAD) {
        uint4 rows[AHEAD][PER_WARP];
#pragma unroll
        for (int h = 0; h < AHEAD; h++)
#pragma unroll
            for (int q = 0; q < PER_WARP; q++)
                if (c0 + 32 * h < HIDDEN / 8 && e0 + q < MOE_E) rows[h][q] = __ldg((const uint4*)(router + (size_t)(e0 + q) * HIDDEN) + c0 + 32 * h);
#pragma unroll
        for (int h = 0; h < AHEAD; h++) {
            int c = c0 + 32 * h;
            if (c >= HIDDEN / 8) continue;
            float4 xl[TOKENS], xh[TOKENS];
#pragma unroll
            for (int j = 0; j < TOKENS; j++) {
                xl[j] = *(const float4*)(xs + j * HIDDEN + c * 8);
                xh[j] = *(const float4*)(xs + j * HIDDEN + c * 8 + 4);
            }
#pragma unroll
            for (int q = 0; q < PER_WARP; q++) {
                if (e0 + q >= MOE_E) continue;
                uint4 r = rows[h][q];
                float w[8] = {bf16_to_f32(r.x & 0xffffu), bf16_to_f32(r.x >> 16), bf16_to_f32(r.y & 0xffffu), bf16_to_f32(r.y >> 16),
                              bf16_to_f32(r.z & 0xffffu), bf16_to_f32(r.z >> 16), bf16_to_f32(r.w & 0xffffu), bf16_to_f32(r.w >> 16)};
#pragma unroll
                for (int j = 0; j < TOKENS; j++) {
                    a[q][j] += w[0] * xl[j].x + w[1] * xl[j].y + w[2] * xl[j].z + w[3] * xl[j].w + w[4] * xh[j].x + w[5] * xh[j].y + w[6] * xh[j].z + w[7] * xh[j].w;
                }
            }
        }
    }
    if (MOE_SHARED_GATE && e0 + PER_WARP > MOE_E && MOE_E >= e0) {
        for (int i = lane; i < HIDDEN; i += 32) {
#pragma unroll
            for (int j = 0; j < TOKENS; j++) a[MOE_E - e0][j] += shared_gate[i] * xs[j * HIDDEN + i];
        }
    }
#pragma unroll
    for (int q = 0; q < PER_WARP; q++) {
        int e = e0 + q;
#pragma unroll
        for (int j = 0; j < TOKENS; j++) {
            float v = warp_sum(a[q][j]);
            if (MOE_ROUTER_BIAS && e < MOE_E) v += router_bias[e];
            if (lane == 0 && j < live && e < MOE_E + 1) logits[(size_t)(t0 + j) * (MOE_E + 1) + e] = v;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) moe_route_logits(const float* x, const float* ln, const bf16_t* router, const float* shared_gate, const float* router_bias, float* xn, float* logits, int n) {
    if (n == 1) moe_route_logits_impl<1, 1>(x, ln, router, shared_gate, router_bias, xn, logits, n);
    else if (gridDim.x * gridDim.y <= 188) moe_route_logits_impl<1, MOE_LOGIT_TOKENS>(x, ln, router, shared_gate, router_bias, xn, logits, n);
    else moe_route_logits_impl<MOE_LOGIT_PER_WARP, MOE_LOGIT_TOKENS>(x, ln, router, shared_gate, router_bias, xn, logits, n);
}

constexpr bool MOE_PARALLEL = MOE_LOCAL != MOE_E;

extern "C" __global__ void __launch_bounds__(32) moe_route(const float* logits, const float* bias, const int* table, const int* tokens, int hashed, int* idx, float* coef, int first) {
    __shared__ float probs[MOE_E];
    __shared__ float sel[MOE_E];
    __shared__ float group_score[MOE_GROUPS];
    __shared__ bool group_kept[MOE_GROUPS];
    __shared__ float top_v[MOE_K];
    __shared__ int top_i[MOE_K];
    int t = blockIdx.x;
    int lane = threadIdx.x;
    const float* lg = logits + (size_t)t * (MOE_E + 1);
    float gate_logit = lg[MOE_E];
    if (MOE_SIGMOID) {
        for (int e = lane; e < MOE_E; e += 32) probs[e] = 1.0f / (1.0f + expf(-lg[e]));
    } else if (MOE_SOFTPLUS) {
        for (int e = lane; e < MOE_E; e += 32) probs[e] = sqrtf(lg[e] > 20.0f ? lg[e] : log1pf(expf(lg[e])));
    } else {
        float m = NEG_INF;
        for (int e = lane; e < MOE_E; e += 32) m = fmaxf(m, lg[e]);
        m = warp_max(m);
        float s = 0.0f;
        for (int e = lane; e < MOE_E; e += 32) {
            float p = expf(lg[e] - m);
            probs[e] = p;
            s += p;
        }
        s = warp_sum(s);
        for (int e = lane; e < MOE_E; e += 32) probs[e] /= s;
    }
    __syncwarp();
    if (MOE_HASH && hashed) {
        for (int e = lane; e < MOE_E; e += 32) sel[e] = -3.0e30f;
        __syncwarp();
        if (lane == 0) {
            for (int k = 0; k < MOE_K; k++) sel[table[(size_t)tokens[t] * MOE_K + k]] = 1.0f - 1.0e-3f * k;
        }
        __syncwarp();
    } else {
    for (int e = lane; e < MOE_E; e += 32) sel[e] = MOE_BIAS ? probs[e] + bias[e] : probs[e];
    __syncwarp();
    if (MOE_GROUPS > 1) {
        constexpr int PER = MOE_E / MOE_GROUPS;
        for (int g = lane; g < MOE_GROUPS; g += 32) {
            float a = -3.0e30f, b = -3.0e30f;
            for (int j = 0; j < PER; j++) {
                float v = sel[g * PER + j];
                if (v > a) { b = a; a = v; } else if (v > b) { b = v; }
            }
            group_score[g] = a + b;
            group_kept[g] = false;
        }
        __syncwarp();
        if (lane == 0) {
            for (int r = 0; r < MOE_TOPK_GROUP; r++) {
                int best = -1;
                for (int g = 0; g < MOE_GROUPS; g++) {
                    if (!group_kept[g] && (best < 0 || group_score[g] > group_score[best])) best = g;
                }
                group_kept[best] = true;
            }
        }
        __syncwarp();
        for (int e = lane; e < MOE_E; e += 32) {
            if (!group_kept[e / PER]) sel[e] = -1.0e30f;
        }
        __syncwarp();
    }
    }
    float picked = 0.0f;
    for (int k = 0; k < MOE_K; k++) {
        float bv = -3.0e30f;
        int bi = MOE_E;
        for (int e = lane; e < MOE_E; e += 32) {
            if (sel[e] > bv) { bv = sel[e]; bi = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, o);
            int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { top_v[k] = probs[bi]; top_i[k] = bi; sel[bi] = -2.0e30f; }
        picked += probs[bi];
        __syncwarp();
    }
    for (int k = lane; k < MOE_K; k += 32) {
        int local = top_i[k] - first;
        bool mine = local >= 0 && local < MOE_LOCAL;
        idx[t * MOE_PAIRS + k] = mine ? local : -1;
        coef[t * MOE_PAIRS + k] = mine ? (MOE_NORM_TOPK ? top_v[k] / picked : top_v[k]) * MOE_ROUTED_SCALE : 0.0f;
    }
    if (MOE_SHARED == 1 && lane == 0) {
        bool mine = !MOE_PARALLEL || first == 0;
        idx[t * MOE_PAIRS + MOE_K] = mine ? MOE_LOCAL : -1;
        coef[t * MOE_PAIRS + MOE_K] = !mine ? 0.0f : MOE_SHARED_GATE ? 1.0f / (1.0f + expf(-gate_logit)) : 1.0f;
    }
    if (MOE_SHARED > 1) {
        for (int s = lane; s < MOE_SHARED; s += 32) {
            bool mine = !MOE_PARALLEL || first == 0;
            idx[t * MOE_PAIRS + MOE_K + s] = mine ? MOE_LOCAL + s : -1;
            coef[t * MOE_PAIRS + MOE_K + s] = !mine ? 0.0f : MOE_SHARED_GATE ? 1.0f / (1.0f + expf(-gate_logit)) : 1.0f;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) moe_up_bf16(const void* gw, const unsigned char* gs, const float* gg, const void* uw, const unsigned char* us, const float* ug, const float* eb, const float* xn, const int* idx, float* act) {
    moe_up_impl<0>(gw, gs, gg, uw, us, ug, eb, xn, idx, act);
}

extern "C" __global__ void __launch_bounds__(256) moe_up_fp4(const void* gw, const unsigned char* gs, const float* gg, const void* uw, const unsigned char* us, const float* ug, const float* eb, const float* xn, const int* idx, float* act) {
    moe_up_impl<1>(gw, gs, gg, uw, us, ug, eb, xn, idx, act);
}

extern "C" __global__ void __launch_bounds__(256) moe_up_fp8(const void* gw, const unsigned char* gs, const float* gg, const void* uw, const unsigned char* us, const float* ug, const float* eb, const float* xn, const int* idx, float* act) {
    moe_up_impl<2>(gw, gs, gg, uw, us, ug, eb, xn, idx, act);
}

extern "C" __global__ void __launch_bounds__(256) moe_up_mx(const void* gw, const unsigned char* gs, const float* gg, const void* uw, const unsigned char* us, const float* ug, const float* eb, const float* xn, const int* idx, float* act) {
    moe_up_impl<3>(gw, gs, gg, uw, us, ug, eb, xn, idx, act);
}

extern "C" __global__ void __launch_bounds__(256) moe_down_bf16(const void* w, const unsigned char* s, const float* g, const float* db, const float* act, const int* idx, float* out) {
    moe_down_impl<0>(w, s, g, db, act, idx, out);
}

extern "C" __global__ void __launch_bounds__(256) moe_down_fp4(const void* w, const unsigned char* s, const float* g, const float* db, const float* act, const int* idx, float* out) {
    moe_down_impl<1>(w, s, g, db, act, idx, out);
}

extern "C" __global__ void __launch_bounds__(256) moe_down_fp8(const void* w, const unsigned char* s, const float* g, const float* db, const float* act, const int* idx, float* out) {
    moe_down_impl<2>(w, s, g, db, act, idx, out);
}

extern "C" __global__ void __launch_bounds__(256) moe_down_mx(const void* w, const unsigned char* s, const float* g, const float* db, const float* act, const int* idx, float* out) {
    moe_down_impl<3>(w, s, g, db, act, idx, out);
}

extern "C" __global__ void moe_combine(float* x, const float* out, const float* coef) {
    int t = blockIdx.y;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= MOE_WIDTH) return;
    float acc = 0.0f;
    for (int s = 0; s < MOE_PAIRS; s++) {
        float c = coef[t * MOE_PAIRS + s];
        if (c != 0.0f) acc += (MOE_INPUT_SCALED && s < MOE_K ? 1.0f : c) * out[((size_t)t * MOE_PAIRS + s) * MOE_WIDTH + i];
    }
    if (MOE_ASSIGN) x[(size_t)t * MOE_WIDTH + i] = MOE_OUT_SCALE * acc;
    else x[(size_t)t * MOE_WIDTH + i] += MOE_OUT_SCALE * acc;
}

extern "C" __global__ void moe_scale_inputs(const float* xn, const int* idx, const float* coef, float* xp) {
    int pair = blockIdx.y;
    int t = pair / MOE_PAIRS;
    int s = pair % MOE_PAIRS;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= MOE_WIDTH || idx[pair] < 0) return;
    xp[(size_t)pair * MOE_WIDTH + i] = xn[(size_t)t * MOE_WIDTH + i] * (s < MOE_K ? coef[pair] : 1.0f);
}

constexpr int MOE_TJ = 2;
constexpr int MOE_SLOTS = MOE_LOCAL + MOE_SHARED;

extern "C" __global__ void __launch_bounds__(1024) moe_permute(const int* idx, int* offsets, int* sorted, int pairs) {
    __shared__ int count[MOE_SLOTS + 1];
    __shared__ int cursor[MOE_SLOTS];
    for (int e = threadIdx.x; e <= MOE_SLOTS; e += blockDim.x) count[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) if (idx[p] >= 0) atomicAdd(&count[idx[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0;
        for (int e = 0; e < MOE_SLOTS; e++) {
            int c = count[e];
            offsets[e] = run;
            cursor[e] = run;
            run += c;
        }
        offsets[MOE_SLOTS] = run;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        if (idx[p] < 0) continue;
        int at = atomicAdd(&cursor[idx[p]], 1);
        sorted[at] = p;
    }
}

template <int K, int NC>
__device__ __forceinline__ void moe_rows_fp8(const unsigned char* wr, const float* sr, const float* xs, int lane, int live, float* acc) {
    for (int k = lane * 16; k < K; k += 512) {
        uint4 packed = *(const uint4*)(wr + k);
        float sc = sr[k / FP8_BLOCK];
#pragma unroll
    for (int j = 0; j < NC; j++) {
        if (j < live) {
            const float* x = xs + j * K + k;
            float part = e4m3_dot4(packed.x, *(const float4*)x) + e4m3_dot4(packed.y, *(const float4*)(x + 4)) +
                         e4m3_dot4(packed.z, *(const float4*)(x + 8)) + e4m3_dot4(packed.w, *(const float4*)(x + 12));
            acc[j] += part * sc;
        }
    }
    }
}

template <int K, int NC>
__device__ __forceinline__ void moe_rows_bf16(const bf16_t* wr, const float* xs, int lane, int live, float* acc) {
#pragma unroll 8
    for (int k = lane * 8; k < K; k += 256) {
        uint4 packed = load_stream(wr + k);
#pragma unroll
    for (int j = 0; j < NC; j++) {
        if (j < live) {
            const float* x = xs + j * K + k;
            float4 xa = *(const float4*)x;
            float4 xb = *(const float4*)(x + 4);
            float part = __uint_as_float(packed.x << 16) * xa.x + __uint_as_float(packed.x & 0xffff0000u) * xa.y;
            part += __uint_as_float(packed.y << 16) * xa.z + __uint_as_float(packed.y & 0xffff0000u) * xa.w;
            part += __uint_as_float(packed.z << 16) * xb.x + __uint_as_float(packed.z & 0xffff0000u) * xb.y;
            part += __uint_as_float(packed.w << 16) * xb.z + __uint_as_float(packed.w & 0xffff0000u) * xb.w;
            acc[j] += part;
        }
    }
    }
}

template <int Q, int K, int ROWS>
__device__ __forceinline__ void moe_dot2(const void* w, const unsigned char* s, const float* g, int expert, int row, const float* xs, int lane, int live, float* result) {
    size_t at = (size_t)expert * ROWS + row;
#pragma unroll
    for (int j = 0; j < MOE_TJ; j++) result[j] = 0.0f;
    if (Q == 1) {
        moe_rows_fp4<K, MOE_TJ>((const unsigned char*)w + at * (K / 2), s + at * (K / 16), xs, lane, live, result);
#pragma unroll
        for (int j = 0; j < MOE_TJ; j++) result[j] *= g[expert];
    } else if (Q == 3) {
        constexpr int KP = (K + 127) / 128 * 128;
        moe_rows_mx<K, MOE_TJ>((const unsigned char*)w + at * (KP / 2), s + at * (KP / MOE_BLOCK), xs, lane, live, result);
    } else if (Q == 2) {
        const float* sg = g + (size_t)expert * MOE_FP8_GRID<ROWS, K> + (row / MOE_FP8_ROWS) * MOE_FP8_KB<K>;
        moe_rows_fp8<K, MOE_TJ>((const unsigned char*)w + at * K, sg, xs, lane, live, result);
    } else {
        moe_rows_bf16<K, MOE_TJ>((const bf16_t*)w + at * K, xs, lane, live, result);
    }
#pragma unroll
    for (int j = 0; j < MOE_TJ; j++) result[j] = warp_sum(result[j]);
}

template <int Q>
__device__ __forceinline__ void moe_group_up_impl(const void* gw, const unsigned char* gs, const float* gg, const void* uw, const unsigned char* us, const float* ug, const float* eb, const float* xn, const int* offsets, const int* sorted, float* act) {
    __shared__ __align__(16) float xs[MOE_TJ * MOE_WIDTH];
    int expert = blockIdx.x;
    int begin = offsets[expert];
    int end = offsets[expert + 1];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.y * MOE_WARPS + warp;
    for (int base = begin; base < end; base += MOE_TJ) {
        int live = min(MOE_TJ, end - base);
        __syncthreads();
        for (int j = 0; j < live; j++) {
            int t = MOE_INPUT_SCALED ? sorted[base + j] : sorted[base + j] / MOE_PAIRS;
            for (int i = threadIdx.x; i < MOE_WIDTH; i += 256) xs[j * MOE_WIDTH + i] = xn[(size_t)t * MOE_WIDTH + i];
        }
        __syncthreads();
        if (row < MOE_INTER) {
            float gv[MOE_TJ], uv[MOE_TJ];
            if (!MOE_MAPPED) moe_dot2<Q, MOE_WIDTH, MOE_INTER>(gw, gs, gg, expert, row, xs, lane, live, gv);
            moe_dot2<Q, MOE_WIDTH, MOE_INTER>(uw, us, ug, expert, row, xs, lane, live, uv);
            if (MOE_EBIAS) {
                for (int j = 0; j < live; j++) {
                    gv[j] += eb[(size_t)expert * 2 * MOE_INTER + row];
                    uv[j] += eb[((size_t)expert * 2 + 1) * MOE_INTER + row];
                }
            }
            if (lane == 0) {
                for (int j = 0; j < live; j++) act[(size_t)sorted[base + j] * MOE_INTER + row] = MOE_MAPPED ? mapped_act(uv[j]) : moe_act(expert, gv[j], uv[j]);
            }
        }
    }
}

template <int Q>
__device__ __forceinline__ void moe_group_down_impl(const void* w, const unsigned char* s, const float* g, const float* db, const float* act, const int* offsets, const int* sorted, float* out) {
    __shared__ __align__(16) float xs[MOE_TJ * MOE_INTER];
    int expert = blockIdx.x;
    int begin = offsets[expert];
    int end = offsets[expert + 1];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.y * MOE_WARPS + warp;
    for (int base = begin; base < end; base += MOE_TJ) {
        int live = min(MOE_TJ, end - base);
        __syncthreads();
        for (int j = 0; j < live; j++) {
            size_t p = sorted[base + j];
            for (int i = threadIdx.x; i < MOE_INTER; i += 256) xs[j * MOE_INTER + i] = act[p * MOE_INTER + i];
        }
        __syncthreads();
        if (row < MOE_WIDTH) {
            float v[MOE_TJ];
            moe_dot2<Q, MOE_INTER, MOE_WIDTH>(w, s, g, expert, row, xs, lane, live, v);
            if (MOE_EBIAS) {
                for (int j = 0; j < live; j++) v[j] += db[(size_t)expert * MOE_WIDTH + row];
            }
            if (lane == 0) {
                for (int j = 0; j < live; j++) out[(size_t)sorted[base + j] * MOE_WIDTH + row] = v[j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) moe_group_up_bf16(const void* gw, const unsigned char* gs, const float* gg, const void* uw, const unsigned char* us, const float* ug, const float* eb, const float* xn, const int* offsets, const int* sorted, float* act) {
    moe_group_up_impl<0>(gw, gs, gg, uw, us, ug, eb, xn, offsets, sorted, act);
}

extern "C" __global__ void __launch_bounds__(256) moe_group_up_fp4(const void* gw, const unsigned char* gs, const float* gg, const void* uw, const unsigned char* us, const float* ug, const float* eb, const float* xn, const int* offsets, const int* sorted, float* act) {
    moe_group_up_impl<1>(gw, gs, gg, uw, us, ug, eb, xn, offsets, sorted, act);
}

extern "C" __global__ void __launch_bounds__(256) moe_group_up_fp8(const void* gw, const unsigned char* gs, const float* gg, const void* uw, const unsigned char* us, const float* ug, const float* eb, const float* xn, const int* offsets, const int* sorted, float* act) {
    moe_group_up_impl<2>(gw, gs, gg, uw, us, ug, eb, xn, offsets, sorted, act);
}

extern "C" __global__ void __launch_bounds__(256) moe_group_up_mx(const void* gw, const unsigned char* gs, const float* gg, const void* uw, const unsigned char* us, const float* ug, const float* eb, const float* xn, const int* offsets, const int* sorted, float* act) {
    moe_group_up_impl<3>(gw, gs, gg, uw, us, ug, eb, xn, offsets, sorted, act);
}

extern "C" __global__ void __launch_bounds__(256) moe_group_down_bf16(const void* w, const unsigned char* s, const float* g, const float* db, const float* act, const int* offsets, const int* sorted, float* out) {
    moe_group_down_impl<0>(w, s, g, db, act, offsets, sorted, out);
}

extern "C" __global__ void __launch_bounds__(256) moe_group_down_fp4(const void* w, const unsigned char* s, const float* g, const float* db, const float* act, const int* offsets, const int* sorted, float* out) {
    moe_group_down_impl<1>(w, s, g, db, act, offsets, sorted, out);
}

extern "C" __global__ void __launch_bounds__(256) moe_group_down_fp8(const void* w, const unsigned char* s, const float* g, const float* db, const float* act, const int* offsets, const int* sorted, float* out) {
    moe_group_down_impl<2>(w, s, g, db, act, offsets, sorted, out);
}

extern "C" __global__ void __launch_bounds__(256) moe_group_down_mx(const void* w, const unsigned char* s, const float* g, const float* db, const float* act, const int* offsets, const int* sorted, float* out) {
    moe_group_down_impl<3>(w, s, g, db, act, offsets, sorted, out);
}

