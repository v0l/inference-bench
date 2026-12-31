extern "C" __global__ void __launch_bounds__(128) v41_block_attn(const float* qh, const bf16_t* k_cache, const bf16_t* v_cache, const int* block_table, const int* pos, const int* slots, float* out, int layer, int pages, int pos_step, int row_step, const float* sinks, int window, float softmax_scale, const float* peer_kv, const float* block_kv) {
    constexpr int SCAN_WARPS = 4;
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
    for (int t = warp; t <= -1; t += SCAN_WARPS) {
        size_t slot = (((size_t)table[t / PAGE] * 1 + layer) * KV_ROWS + kv_head) * PAGE + t % PAGE;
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
        const float* ring = peer_kv + (size_t)slots[row] * 16 * QK;
        const float* fresh = block_kv + ((size_t)row / 5) * 5 * QK;
        for (int j = warp; j < 21; j += SCAN_WARPS) {
            if (j < 16 && j > q_pos_i) continue;
            const int t = j < 16 ? q_pos_i - (q_pos_i - j) % 16 : q_pos_i + 1 + j - 16;
            const float* kr = j < 16 ? ring + (size_t)j * QK : fresh + (size_t)(j - 16) * QK;
            float part = 0.0f;
#pragma unroll
            for (int i = 0; i < QK_LANES; i++) {
                int d = lane + 32 * i;
                if (d < QK) part += q[i] * kr[d];
            }
            float dot = warp_sum(part);
            float score = dot * (float)softmax_scale;
            float m_new = fmaxf(m, score);
            float corr = m == NEG_INF ? 0.0f : expf(m - m_new);
            float p = expf(score - m_new);
            l = l * corr + p;
#pragma unroll
            for (int i = 0; i < V_LANES; i++) {
                int d = lane + 32 * i;
                if (d < VD) acc[i] = acc[i] * corr + p * kr[d];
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

