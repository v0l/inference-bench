extern "C" __global__ void __launch_bounds__(512) v41_attn(const float* qh, const bf16_t* k_cache, const bf16_t* v_cache, const int* block_table, const int* pos, const int* slots, float* out, int layer, int pages, int pos_step, int row_step, const float* sinks, int window, float softmax_scale, const bf16_t* comp, int ratio, const int* idx, int source) {
    constexpr int SCAN_WARPS = 16;
    constexpr int QK = 64;
    constexpr int VD = 64;
    constexpr int KV_ROWS = 1;
    constexpr int QK_LANES = (QK + 31) / 32;
    constexpr int V_LANES = (VD + 31) / 32;
    __shared__ float q_s[QK];
    __shared__ float acc_s[SCAN_WARPS][VD];
    __shared__ float m_s[SCAN_WARPS];
    __shared__ float l_s[SCAN_WARPS];
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int kv_head = head / (gridDim.x / KV_ROWS);
    const int q_pos_i = pos[row * pos_step] + row * row_step;
    const int* table = seq_table(block_table, slots, row, pages);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int d = threadIdx.x; d < 64; d += blockDim.x) q_s[0 + d] = qh[(size_t)row * 256 + (size_t)head * 64 + 0 + d];
    __syncthreads();
    float q[QK_LANES];
#pragma unroll
    for (int j = 0; j < QK_LANES; j++) {
        int d = lane + 32 * j;
        q[j] = d < QK ? q_s[d] : 0.0f;
    }
    float m = NEG_INF;
    float l = 0.0f;
    float acc[V_LANES];
#pragma unroll
    for (int j = 0; j < V_LANES; j++) acc[j] = 0.0f;
    for (int t = warp; t <= q_pos_i; t += SCAN_WARPS) {
        size_t slot = (((size_t)table[t / PAGE] * 2 + layer) * KV_ROWS + kv_head) * PAGE + t % PAGE;
        const bf16_t* kr = k_cache + slot * QK * KV_PLANES;
        const bf16_t* vr = v_cache + slot * 64 * KV_PLANES;
        float part = 0.0f;
#pragma unroll
        for (int j = 0; j < QK_LANES; j++) {
            int d = lane + 32 * j;
            if (d < QK) part += q[j] * (attn_float(kr[d]) + (KV_PLANES == 2 ? attn_float(kr[QK + d]) : 0.0f));
        }
        float dot = warp_sum(part);
        float score = dot * (float)softmax_scale;
        if (!((float)window <= 0.0f || (float)t > (float)q_pos_i - (float)window)) continue;
        float m_new = fmaxf(m, score);
        float corr = m == NEG_INF ? 0.0f : expf(m - m_new);
        float p = expf(score - m_new);
        l = l * corr + p;
#pragma unroll
        for (int j = 0; j < V_LANES; j++) {
            int d = lane + 32 * j;
            if (d < VD) acc[j] = acc[j] * corr + p * (attn_float(vr[0 + d]) + (KV_PLANES == 2 ? attn_float(vr[64 + 0 + d]) : 0.0f));
        }
        m = m_new;
    }
    {
        const int visible = ratio > 0 ? (q_pos_i + 1) / ratio : 0;
        for (int r = warp; r < 8; r += SCAN_WARPS) {
            const int e = idx[(size_t)row * 8 + r];
            if (e < 0 || e >= visible) continue;
            const int t = e * ratio + ratio - 1;
            size_t cell = (((size_t)table[t / PAGE] * 2 + source) * KV_ROWS + 0) * PAGE + t % PAGE;
            const bf16_t* kr = comp + cell * QK * KV_PLANES;
            float part = 0.0f;
#pragma unroll
            for (int j = 0; j < QK_LANES; j++) {
                int d = lane + 32 * j;
                if (d < QK) part += q[j] * (attn_float(kr[d]) + (KV_PLANES == 2 ? attn_float(kr[QK + d]) : 0.0f));
            }
            float dot = warp_sum(part);
            float score = dot * (float)softmax_scale;
            float m_new = fmaxf(m, score);
            float corr = m == NEG_INF ? 0.0f : expf(m - m_new);
            float p = expf(score - m_new);
            l = l * corr + p;
#pragma unroll
            for (int j = 0; j < V_LANES; j++) {
                int d = lane + 32 * j;
                if (d < VD) acc[j] = acc[j] * corr + p * (attn_float(kr[d]) + (KV_PLANES == 2 ? attn_float(kr[QK + d]) : 0.0f));
            }
            m = m_new;
        }
    }
    if (lane == 0) {
        m_s[warp] = m;
        l_s[warp] = l;
    }
#pragma unroll
    for (int j = 0; j < V_LANES; j++) {
        int d = lane + 32 * j;
        if (d < VD) acc_s[warp][d] = acc[j];
    }
    __syncthreads();
    float sink_logit = sinks[head];
    float top = sink_logit;
    for (int w = 0; w < SCAN_WARPS; w++) top = fmaxf(top, m_s[w]);
    float denom = expf(sink_logit - top);
    for (int w = 0; w < SCAN_WARPS; w++) denom += m_s[w] == NEG_INF ? 0.0f : l_s[w] * expf(m_s[w] - top);
    for (int d = threadIdx.x; d < VD; d += blockDim.x) {
        float total = 0.0f;
        for (int w = 0; w < SCAN_WARPS; w++) total += m_s[w] == NEG_INF ? 0.0f : acc_s[w][d] * expf(m_s[w] - top);
        float res = total / denom;
        size_t at = (size_t)row * 256 + (size_t)head * 64 + 0 + d;
        out[at] = res;
    }
}

