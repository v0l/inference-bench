use super::prim;

pub fn body() -> String {
    [
        r##"template <bool F32>
__device__ __forceinline__ void decode_combine_rows(const float* part_acc, const float* part_ml, const float* qkv, const int* pos, int qlen, int splits,
                                                    bf16_t* out_hi, bf16_t* out_lo, float* out) {
    __shared__ float w_s[DM_MAX_SPLITS];
    __shared__ float red_s[32];
    __shared__ float2 sum_s[DC_WARPS][32];
    int head = blockIdx.x;
    int seq = blockIdx.y;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int d = blockIdx.z * DC_DIMS + 2 * lane;
    bool on = d < HEAD_DIM;
    int len = group_len(pos, seq / qlen, qlen);
    int chunk = decode_chunk(len, splits, gridDim.y / qlen);
    int active = (len + chunk - 1) / chunk;
    size_t base = ((size_t)seq * HEADS + head) * splits;
    float mine = NEG_INF;
    for (int s = threadIdx.x; s < active; s += blockDim.x) mine = fmaxf(mine, part_ml[(base + s) * 2]);
    float M = "##
            .to_string(),
        prim::block_reduce(prim::Reduce::Max, "mine", "red_s"),
        r##";
    float part_l = 0.0f;
    for (int s = threadIdx.x; s < active; s += blockDim.x) {
        float ms = part_ml[(base + s) * 2];
        float c = ms == NEG_INF ? 0.0f : exp2f(ms - M);
        w_s[s] = c;
        part_l += part_ml[(base + s) * 2 + 1] * c;
    }
    float L = "##
            .to_string(),
        prim::block_reduce(prim::Reduce::Sum, "part_l", "red_s"),
        r##";
    float2 a = make_float2(0.0f, 0.0f);
    if (on) {
        const float* acc = part_acc + base * HEAD_DIM + d;
#pragma unroll 4
        for (int s = warp; s < active; s += DC_WARPS) {
            float2 v = *(const float2*)(acc + (size_t)s * HEAD_DIM);
            a.x += v.x * w_s[s];
            a.y += v.y * w_s[s];
        }
    }
    sum_s[warp][lane] = a;
    __syncthreads();
    if (warp != 0 || !on) return;
#pragma unroll
    for (int w = 1; w < DC_WARPS; w++) {
        a.x += sum_s[w][lane].x;
        a.y += sum_s[w][lane].y;
    }
    int at = head * HEAD_DIM + d;
    float v0 = a.x / L * out_gate(qkv, seq, at), v1 = a.y / L * out_gate(qkv, seq, at + 1);
    if (F32) {
        *(float2*)(out + (size_t)seq * Q_DIM + at) = make_float2(v0, v1);
    } else {
        split_store2(out_hi, out_lo, (size_t)seq * Q_DIM + at, v0, v1);
    }
}

extern "C" __global__ void __launch_bounds__(32 * DC_WARPS) batch_decode_combine(const float* part_acc, const float* part_ml, const float* qkv, const int* pos, int qlen, int splits,
                                                bf16_t* out_hi, bf16_t* out_lo) {
    decode_combine_rows<false>(part_acc, part_ml, qkv, pos, qlen, splits, out_hi, out_lo, nullptr);
}

extern "C" __global__ void __launch_bounds__(32 * DC_WARPS) decode_step_combine(const float* part_acc, const float* part_ml, const float* qkv, const int* pos, int splits, float* out) {
    decode_combine_rows<true>(part_acc, part_ml, qkv, pos, 1, splits, nullptr, nullptr, out);
}
"##
        .to_string(),
    ]
    .concat()
}
