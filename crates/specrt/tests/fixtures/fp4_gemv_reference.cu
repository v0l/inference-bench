template <int K>
__device__ __forceinline__ float fp4_row_dot_ref(const void* w, const unsigned char* scales, int row, const float* xt, int lane) {
    constexpr int KG = K / FP4_GROUP;
    const uint2* wr = (const uint2*)((const unsigned char*)w + (size_t)row * (K / 2));
    const unsigned char* sr = scales + FP4_HEADER + (size_t)row * KG;
    float acc = 0.0f;
#pragma unroll 4
    for (int g = lane; g < KG; g += 32) {
        uint2 q = load_stream8(wr + g);
        float s = e4m3_to_f32(__ldg(sr + g));
        float part = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            unsigned byte = ((i < 4 ? q.x : q.y) >> (8 * (i & 3))) & 0xffu;
            part += e2m1_to_f32(byte & 15u) * xt[(2 * i) * KG + g];
            part += e2m1_to_f32(byte >> 4) * xt[(2 * i + 1) * KG + g];
        }
        acc += part * s;
    }
    return warp_sum(acc) * fp4_inv_global(scales);
}

extern "C" __global__ void gate_up_act_f4_ref(const void* w, const unsigned char* s, const float* x, const float* nw, float* out) {
    __shared__ __align__(16) float xt[HIDDEN];
    load_normed_t(x, nw, xt);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * LINEAR_WARPS + warp;
    if (row >= INTER) return;
    float g = fp4_row_dot_ref<HIDDEN>(w, s, 2 * row, xt, lane);
    float u = fp4_row_dot_ref<HIDDEN>(w, s, 2 * row + 1, xt, lane);
    if (lane == 0) out[fp4_t(row, INTER / FP4_GROUP)] = activation(g) * u;
}

extern "C" __global__ void down_proj_f4_ref(const void* w, const unsigned char* s, const float* b, const float* xt, float* out) {
    constexpr int KG = INTER / FP4_GROUP;
    constexpr int CH = INTER / FP4_CHUNK;
    constexpr int CPT = (CH + FP4_DOWN_TEAM_MAX - 1) / FP4_DOWN_TEAM_MAX;
    constexpr int T = ((CH + CPT - 1) / CPT + 31) / 32 * 32;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * LINEAR_WARPS + warp;
    if (row >= HIDDEN) return;
    float total = 0.0f;
    for (int w0 = 0; w0 < T; w0 += 32) {
        float acc = 0.0f;
        for (int j = 0; j < CPT; j++) {
            int c = w0 + lane + j * T;
            uint4 q;
            unsigned sc;
            fp4_chunk<INTER>(w, s, row, c, c < CH, q, sc);
            float xv[32];
            for (int i = 0; i < 16; i++) {
                xv[2 * i] = c < CH ? xt[i * KG + 2 * c] : 0.0f;
                xv[2 * i + 1] = c < CH ? xt[i * KG + 2 * c + 1] : 0.0f;
            }
            acc += fp4_chunk_dot(q, sc, xv);
        }
        total += warp_sum(acc);
    }
    if (lane == 0) out[row] += total * fp4_inv_global(s);
}
