// target Cuda cc=8.0 sms=108 warp=32 threads=1024 smem=166912 graphs=true pdl=false features=[WarpShuffle,CpAsync,Mma16816,ShaderF16]
// attention RopeKvWrite threads=256 smem=0
//   AttentionShape { heads: 24, kv_heads: 4, head_dim: 256, qkv_row: 14336, output_gate: true, qk_norm: true, qk_norm_unit: false, eps: 1e-6, rope: RopeShape { rotary_dim: 64, theta: 10000000.0, kind: 0, factor: 1.0, low: 1.0, high: 1.0, original: 1.0, mscale: 1.0, freq_factors: [], mrope: None, interleaved: false }, kv_layers: 16, kv_planes: 1, kv_fp8: false, kv_f16_layers: 0, query_scale: 0.0625, softcap: 0.0, local_theta: 10000.0, local_rope: [false, true, false, false], bidirectional: false, nope: [false, false, true, false] }
// target Cuda cc=8.0 sms=108 warp=32 threads=1024 smem=166912 graphs=true pdl=false features=[WarpShuffle,CpAsync,Mma16816,ShaderF16]
// attention SplitDecode threads=128 smem=0
//   AttentionShape { heads: 24, kv_heads: 4, head_dim: 256, qkv_row: 14336, output_gate: true, qk_norm: true, qk_norm_unit: false, eps: 1e-6, rope: RopeShape { rotary_dim: 64, theta: 10000000.0, kind: 0, factor: 1.0, low: 1.0, high: 1.0, original: 1.0, mscale: 1.0, freq_factors: [], mrope: None, interleaved: false }, kv_layers: 16, kv_planes: 1, kv_fp8: false, kv_f16_layers: 0, query_scale: 0.0625, softcap: 0.0, local_theta: 10000.0, local_rope: [false, true, false, false], bidirectional: false, nope: [false, false, true, false] }
// target Cuda cc=8.0 sms=108 warp=32 threads=1024 smem=166912 graphs=true pdl=false features=[WarpShuffle,CpAsync,Mma16816,ShaderF16]
// attention FlashScalar threads=128 smem=84224
//   AttentionShape { heads: 24, kv_heads: 4, head_dim: 256, qkv_row: 14336, output_gate: true, qk_norm: true, qk_norm_unit: false, eps: 1e-6, rope: RopeShape { rotary_dim: 64, theta: 10000000.0, kind: 0, factor: 1.0, low: 1.0, high: 1.0, original: 1.0, mscale: 1.0, freq_factors: [], mrope: None, interleaved: false }, kv_layers: 16, kv_planes: 1, kv_fp8: false, kv_f16_layers: 0, query_scale: 0.0625, softcap: 0.0, local_theta: 10000.0, local_rope: [false, true, false, false], bidirectional: false, nope: [false, false, true, false] }
// target Cuda cc=8.0 sms=108 warp=32 threads=1024 smem=166912 graphs=true pdl=false features=[WarpShuffle,CpAsync,Mma16816,ShaderF16]
// attention FlashMma threads=256 smem=98304
//   AttentionShape { heads: 24, kv_heads: 4, head_dim: 256, qkv_row: 14336, output_gate: true, qk_norm: true, qk_norm_unit: false, eps: 1e-6, rope: RopeShape { rotary_dim: 64, theta: 10000000.0, kind: 0, factor: 1.0, low: 1.0, high: 1.0, original: 1.0, mscale: 1.0, freq_factors: [], mrope: None, interleaved: false }, kv_layers: 16, kv_planes: 1, kv_fp8: false, kv_f16_layers: 0, query_scale: 0.0625, softcap: 0.0, local_theta: 10000.0, local_rope: [false, true, false, false], bidirectional: false, nope: [false, false, true, false] }
// target Cuda cc=8.0 sms=108 warp=32 threads=1024 smem=166912 graphs=true pdl=false features=[WarpShuffle,CpAsync,Mma16816,ShaderF16]
// attention GroupedDecodeMma threads=256 smem=40960
//   AttentionShape { heads: 24, kv_heads: 4, head_dim: 256, qkv_row: 14336, output_gate: true, qk_norm: true, qk_norm_unit: false, eps: 1e-6, rope: RopeShape { rotary_dim: 64, theta: 10000000.0, kind: 0, factor: 1.0, low: 1.0, high: 1.0, original: 1.0, mscale: 1.0, freq_factors: [], mrope: None, interleaved: false }, kv_layers: 16, kv_planes: 1, kv_fp8: false, kv_f16_layers: 0, query_scale: 0.0625, softcap: 0.0, local_theta: 10000.0, local_rope: [false, true, false, false], bidirectional: false, nope: [false, false, true, false] }
constexpr int ROT = 64;
constexpr int ROT_HALF = ROT / 2;
constexpr bool QK_NORM = true;
constexpr bool QK_NORM_UNIT = false;
constexpr bool ROPE_PAIRS = false;
constexpr bool LOCAL_ROPE[] = { false, true, false, false };
constexpr bool NOPE[] = { false, false, true, false };
constexpr float LOCAL_THETA = 1e4f;
constexpr float QUERY_SCALE = 6.25e-2f;
constexpr bool BIDI = false;
constexpr float SOFTCAP = 0e0f;
constexpr float THETA = 1e7f;
constexpr int ROPE_KIND = 0;
constexpr bool MROPE = false;
constexpr bool MROPE_INTERLEAVED = false;
constexpr int MROPE_S0 = 0;
constexpr int MROPE_S1 = 0;
constexpr int MROPE_S2 = 0;
constexpr float ROPE_FACTOR = 1e0f;
constexpr float ROPE_LOW_FREQ = 1e0f;
constexpr float ROPE_HIGH_FREQ = 1e0f;
constexpr float ROPE_ORIG_POS = 1e0f;
constexpr float ROPE_FREQ_FACTORS[] = { 1.0f };
constexpr float ROPE_MSCALE = 1e0f;
constexpr int PAGE = 16;
constexpr int ATTN_LAYERS = 16;
constexpr int KV_PLANES = 1;
constexpr bool KV_FP8 = false;
constexpr int KV_F16_LAYERS = 0;
constexpr int FM_WARPS = 8;
constexpr int FM_BQ = 16 * FM_WARPS;
constexpr int FM_BK = 32;
constexpr int FM_STAGES = 3;
constexpr int FM_KB = HEAD_DIM / 16;
constexpr int FM_NB = HEAD_DIM / 8;
constexpr int FM_SMEM = 98304;
constexpr int DM_BK = 16;
constexpr int DM_STAGES = 2;
constexpr int DM_CHUNK = 256;
constexpr int DM_CHUNK_MIN = 32;
constexpr int DM_WAVE = 216;
constexpr bool DM_SPLIT = true;
constexpr int DM_MAX_WARPS = 2;
constexpr int DM_DSPLIT = 4;
constexpr int DM_KV_SMEM = 32768;
constexpr int DM_MAX_SPLITS = 256;
constexpr int DC_WARPS = 8;
constexpr int DC_DIMS = 64;

__device__ __forceinline__ float rope_inv_freq(int i, int layer) {
    if (LOCAL_ROPE[layer]) return 1.0f / powf(LOCAL_THETA, (float)(2 * i) / (float)ROT);
    float f = 1.0f / powf(THETA, (float)(2 * i) / (float)(ROT));
    if (ROPE_KIND == 1) {
        f = f / ROPE_FACTOR;
    } else if (ROPE_KIND == 2) {
        float wavelen = 6.283185307179586f / f;
        float low = ROPE_ORIG_POS / ROPE_LOW_FREQ;
        float high = ROPE_ORIG_POS / ROPE_HIGH_FREQ;
        if (wavelen > low) {
            f = f / ROPE_FACTOR;
        } else if (wavelen >= high) {
            float sm = (ROPE_ORIG_POS / wavelen - ROPE_LOW_FREQ) / (ROPE_HIGH_FREQ - ROPE_LOW_FREQ);
            f = (1.0f - sm) * f / ROPE_FACTOR + sm * f;
        }
    } else if (ROPE_KIND == 3) {
        float ramp = fminf(fmaxf(((float)i - ROPE_LOW_FREQ) / (ROPE_HIGH_FREQ - ROPE_LOW_FREQ), 0.0f), 1.0f);
        f = ramp * f / ROPE_FACTOR + (1.0f - ramp) * f;
    } else if (ROPE_KIND == 4) {
        f = f / ROPE_FREQ_FACTORS[i];
    }
    return f;
}

__device__ __forceinline__ float cap_score(float s) {
    return SOFTCAP > 0.0f ? SOFTCAP * tanhf(s / SOFTCAP) : s;
}

__device__ __forceinline__ int window_lo(int len, int window) {
    return window > 0 ? max(0, len - window) : 0;
}

__device__ __forceinline__ unsigned f16_bits(float v) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

__device__ __forceinline__ float f16_to_f32(unsigned bits) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short)bits));
    return f;
}

__device__ __forceinline__ unsigned attn_bits(float v) {
    return f16_bits(v);
}

__device__ __forceinline__ float attn_float(unsigned bits) {
    return f16_to_f32(bits & 0xffffu);
}

__device__ __forceinline__ void attn_split(float v, unsigned& hi, unsigned& lo) {
    hi = attn_bits(v);
    lo = attn_bits(v - attn_float(hi));
}

__device__ __forceinline__ size_t kv_slot(const int* block_table, int layer, int kv_head, int pos) {
    return (((size_t)block_table[pos / PAGE] * ATTN_LAYERS + layer) * KV_HEADS + kv_head) * PAGE + pos % PAGE;
}

constexpr size_t KV_ROWS_PER_LAYER = (size_t)KV_HEADS * PAGE;
constexpr size_t KV_RAW_LAYER_BYTES = KV_ROWS_PER_LAYER * HEAD_DIM * 2 * KV_PLANES;
constexpr size_t KV_Q_LAYER_BYTES = KV_ROWS_PER_LAYER * (HEAD_DIM + 4);
constexpr size_t KV_BLOCK_BYTES = KV_F16_LAYERS * KV_RAW_LAYER_BYTES + (ATTN_LAYERS - KV_F16_LAYERS) * KV_Q_LAYER_BYTES;

__device__ __forceinline__ bool kv_q(int layer) {
    return KV_FP8 && layer >= KV_F16_LAYERS;
}

__device__ __forceinline__ size_t kv_layer_base(const int* block_table, int layer, int pos) {
    size_t within = layer < KV_F16_LAYERS ? (size_t)layer * KV_RAW_LAYER_BYTES
                                          : KV_F16_LAYERS * KV_RAW_LAYER_BYTES + (size_t)(layer - KV_F16_LAYERS) * KV_Q_LAYER_BYTES;
    return (size_t)block_table[pos / PAGE] * KV_BLOCK_BYTES + within;
}

__device__ __forceinline__ bf16_t* kv_row(bf16_t* cache, const int* block_table, int layer, int kv_head, int pos) {
    if (KV_FP8) {
        size_t row = (size_t)kv_head * PAGE + pos % PAGE;
        size_t base = kv_layer_base(block_table, layer, pos);
        return (bf16_t*)((unsigned char*)cache + base + row * (kv_q(layer) ? HEAD_DIM : HEAD_DIM * 2 * KV_PLANES));
    }
    return cache + kv_slot(block_table, layer, kv_head, pos) * KV_PLANES * HEAD_DIM;
}

__device__ __forceinline__ const bf16_t* kv_row(const bf16_t* cache, const int* block_table, int layer, int kv_head,
                                                int pos) {
    return kv_row(const_cast<bf16_t*>(cache), block_table, layer, kv_head, pos);
}

__device__ __forceinline__ float* kv_scale_ptr(bf16_t* cache, const int* block_table, int layer, int kv_head, int pos) {
    size_t row = (size_t)kv_head * PAGE + pos % PAGE;
    return (float*)((unsigned char*)cache + kv_layer_base(block_table, layer, pos) + KV_ROWS_PER_LAYER * HEAD_DIM + row * 4);
}

__device__ __forceinline__ float kv_scale(const bf16_t* cache, const int* block_table, int layer, int kv_head, int pos) {
    if (!kv_q(layer)) return 1.0f;
    return *kv_scale_ptr(const_cast<bf16_t*>(cache), block_table, layer, kv_head, pos);
}

__device__ __forceinline__ const int* seq_table(const int* block_table, const int* slots, int row, int pages) {
    return block_table + (size_t)slots[row] * pages;
}

__device__ __forceinline__ float kv_at(const bf16_t* row, int d, float sc, bool q) {
    if (q) return e4m3_to_f32(((const unsigned char*)row)[d]) * sc;
    float v = attn_float(row[d]);
    return KV_PLANES == 2 ? v + attn_float(row[HEAD_DIM + d]) : v;
}

__device__ __forceinline__ float4 kv_at4(const bf16_t* row, int d, float sc, bool q) {
    if (q) {
        unsigned w = *(const unsigned*)((const unsigned char*)row + d);
        return make_float4(e4m3_to_f32(w & 0xffu) * sc, e4m3_to_f32((w >> 8) & 0xffu) * sc,
                           e4m3_to_f32((w >> 16) & 0xffu) * sc, e4m3_to_f32(w >> 24) * sc);
    }
    uint2 h = *(const uint2*)(row + d);
    float4 v = make_float4(attn_float(h.x), attn_float(h.x >> 16), attn_float(h.y), attn_float(h.y >> 16));
    if (KV_PLANES == 2) {
        uint2 l = *(const uint2*)(row + HEAD_DIM + d);
        v.x += attn_float(l.x);
        v.y += attn_float(l.x >> 16);
        v.z += attn_float(l.y);
        v.w += attn_float(l.y >> 16);
    }
    return v;
}

__device__ __forceinline__ int mrope_axis(int i) {
    if (MROPE_INTERLEAVED) {
        if (i % 3 == 1 && i < 3 * MROPE_S1) return 1;
        if (i % 3 == 2 && i < 3 * MROPE_S2) return 2;
        return 0;
    }
    if (i < MROPE_S0) return 0;
    if (i < MROPE_S0 + MROPE_S1) return 1;
    return 2;
}

__device__ __forceinline__ float rope_position(const int* mm_meta, const int* mm_table, int mm_stride, int slot, int idx, int i) {
    if (!MROPE) return (float)idx;
    if (idx < mm_meta[2 * slot]) return (float)mm_table[((size_t)slot * mm_stride + idx) * 3 + mrope_axis(i)];
    return (float)(idx + mm_meta[2 * slot + 1]);
}

__device__ __forceinline__ int span_end(const int* mm_meta, const int* bidi, int mm_stride, int slot, int idx) {
    if (!BIDI) return idx;
    return idx < mm_meta[2 * slot] ? max(idx, bidi[(size_t)slot * mm_stride + idx]) : idx;
}

__device__ __forceinline__ void norm_rope_head(float* qkv, const float* q_norm, const float* k_norm,
                                               bf16_t* k_cache, bf16_t* v_cache, const int* block_table,
                                               int pos, int layer, int head, int row,
                                               const int* mm_meta, const int* mm_table, int mm_stride, int slot) {
    __shared__ float scratch[32];
    __shared__ float vec[HEAD_DIM];
    int d = threadIdx.x;
    bool is_q = head < HEADS;
    bool is_k = !is_q && head < HEADS + KV_HEADS;
    float* src = qkv + (size_t)row * QKV_ROW + head * HEAD_DIM;
    float v = d < HEAD_DIM ? src[d] : 0.0f;
    if (QK_NORM && (is_q || is_k) && !(QK_NORM_UNIT && NOPE[layer])) {
        float inv = rsqrtf(block_reduce<false>(v * v, scratch) / HEAD_DIM + EPS);
        const float* w = is_q ? q_norm : k_norm;
        if (d < HEAD_DIM) v = QK_NORM_UNIT ? v * inv : w[d] * (v * inv);
    }
    if (d < HEAD_DIM) vec[d] = v;
    __syncthreads();
    if (!NOPE[layer] && (is_q || is_k) && d < ROT) {
        int fi = ROPE_PAIRS ? d >> 1 : (d < ROT_HALF ? d : d - ROT_HALF);
        float angle = rope_position(mm_meta, mm_table, mm_stride, slot, pos, fi) * rope_inv_freq(fi, layer);
        float c = cosf(angle) * ROPE_MSCALE;
        float s = sinf(angle) * ROPE_MSCALE;
        if (ROPE_PAIRS) v = (d & 1) == 0 ? vec[d] * c - vec[d + 1] * s : vec[d] * c + vec[d - 1] * s;
        else v = d < ROT_HALF ? vec[d] * c - vec[d + ROT_HALF] * s : vec[d] * c + vec[d - ROT_HALF] * s;
    }
    float row_scale = 1.0f;
    if (kv_q(layer) && !is_q) {
        float amax = block_reduce<true>(fabsf(v), scratch);
        row_scale = amax > 0.0f ? amax / FP8_MAX : 1.0f;
    }
    if (d >= HEAD_DIM) return;
    if (is_q) {
        src[d] = v;
        return;
    }
    int kv_head = is_k ? head - HEADS : head - HEADS - KV_HEADS;
    bf16_t* dst = kv_row(is_k ? k_cache : v_cache, block_table, layer, kv_head, pos);
    if (kv_q(layer)) {
        ((unsigned char*)dst)[d] = (unsigned char)(f32x2_to_e4m3x2(v / row_scale, 0.0f) & 0xffu);
        if (d == 0) *kv_scale_ptr(is_k ? k_cache : v_cache, block_table, layer, kv_head, pos) = row_scale;
        return;
    }
    unsigned hi, lo;
    attn_split(v, hi, lo);
    dst[d] = (bf16_t)hi;
    if (KV_PLANES == 2) dst[HEAD_DIM + d] = (bf16_t)lo;
}


extern "C" __global__ void qk_norm_rope(float* qkv, const float* q_norm, const float* k_norm,
                                        bf16_t* k_cache, bf16_t* v_cache, const int* block_table,
                                        const int* pos, const int* slots, int layer, int per_row, int pages, int mm_stride,
                                        const int* mm_meta, const int* mm_table, int slot_base) {
    int row = blockIdx.y;
    const int* table = per_row ? seq_table(block_table, slots, row, pages) : block_table;
    int p = per_row ? pos[row] : pos[0] + row;
    norm_rope_head(qkv, q_norm, k_norm, k_cache, v_cache, table, p, layer, blockIdx.x, row, mm_meta, mm_table, mm_stride,
                   per_row ? slots[row] : slot_base);
}

extern "C" __global__ void kv_norm_rope(float* qkv, const float* q_norm, const float* k_norm,
                                        bf16_t* k_cache, bf16_t* v_cache, const int* block_table,
                                        const int* pos_ptr, int layer,
                                        const int* mm_meta, const int* mm_table, int mm_stride, int slot) {
    norm_rope_head(qkv, q_norm, k_norm, k_cache, v_cache, block_table, pos_ptr[0] + blockIdx.y, layer,
                   HEADS + blockIdx.x, blockIdx.y, mm_meta, mm_table, mm_stride, slot);
}

constexpr int ATTN_SPLITS = 64;
constexpr int ATTN_TILE = 16;
constexpr int ATTN_MIN_CHUNK = 16;
constexpr int ATTN_BLOCK = 128;
constexpr int ATTN_V4 = (HEAD_DIM / 4 + 31) / 32;
constexpr int ATTN_PART = HEAD_DIM + 2;

__device__ __forceinline__ int attn_chunk(int len) {
    return max(ATTN_MIN_CHUNK, (len + ATTN_SPLITS - 1) / ATTN_SPLITS);
}

constexpr int ATTN_WARPS = ATTN_BLOCK / 32;
constexpr int ATTN_UNROLL = 4;

extern "C" __global__ void __launch_bounds__(ATTN_BLOCK) attention_split(const float* qkv, const bf16_t* k_cache, const bf16_t* v_cache,
                                     const int* block_table, const int* pos_ptr, int layer, float* part, int window) {
    __shared__ float4 acc_s[ATTN_WARPS][HEAD_DIM / 4];
    __shared__ float m_s[ATTN_WARPS][GROUP];
    __shared__ float l_s[ATTN_WARPS][GROUP];
    int kv_head = blockIdx.x;
    int split = blockIdx.y;
    int len = pos_ptr[0] + 1;
    int lo = window_lo(len, window);
    int chunk = attn_chunk(len - lo);
    int start = lo + split * chunk;
    if (start >= len) return;
    int end = min(len, start + chunk);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    static_assert(HEAD_DIM % 4 == 0 && HEAD_DIM <= 256, "unsupported head_dim");
    float scale = QUERY_SCALE;
    float4 q[GROUP][ATTN_V4];
#pragma unroll
    for (int g = 0; g < GROUP; g++)
#pragma unroll
        for (int j = 0; j < ATTN_V4; j++) {
            int c = lane + 32 * j;
            q[g][j] = c < HEAD_DIM / 4 ? *(const float4*)(qkv + (kv_head * GROUP + g) * HEAD_DIM + 4 * c)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    float m[GROUP], l[GROUP];
    float4 acc[GROUP][ATTN_V4];
#pragma unroll
    for (int g = 0; g < GROUP; g++) {
        m[g] = NEG_INF;
        l[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < ATTN_V4; j++) acc[g][j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int tb = start + warp; tb < end; tb += ATTN_WARPS * ATTN_UNROLL) {
        float4 kr[ATTN_UNROLL][ATTN_V4], vr[ATTN_UNROLL][ATTN_V4];
#pragma unroll
        for (int u = 0; u < ATTN_UNROLL; u++) {
            int t = min(tb + u * ATTN_WARPS, end - 1);
            const bf16_t* k = kv_row(k_cache, block_table, layer, kv_head, t);
            const bf16_t* v = kv_row(v_cache, block_table, layer, kv_head, t);
            float ksc = kv_scale(k_cache, block_table, layer, kv_head, t);
            float vsc = kv_scale(v_cache, block_table, layer, kv_head, t);
#pragma unroll
            for (int j = 0; j < ATTN_V4; j++) {
                int c = lane + 32 * j;
                bool on = c < HEAD_DIM / 4;
                kr[u][j] = on ? kv_at4(k, 4 * c, ksc, kv_q(layer)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                vr[u][j] = on ? kv_at4(v, 4 * c, vsc, kv_q(layer)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int u = 0; u < ATTN_UNROLL; u++) {
            if (tb + u * ATTN_WARPS >= end) break;
#pragma unroll
            for (int g = 0; g < GROUP; g++) {
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < ATTN_V4; j++)
                    dot += q[g][j].x * kr[u][j].x + q[g][j].y * kr[u][j].y + q[g][j].z * kr[u][j].z + q[g][j].w * kr[u][j].w;
                dot = cap_score(warp_sum(dot) * scale);
                float nm = fmaxf(m[g], dot);
                float corr = expf(m[g] - nm);
                float p = expf(dot - nm);
                l[g] = l[g] * corr + p;
#pragma unroll
                for (int j = 0; j < ATTN_V4; j++) {
                    acc[g][j].x = acc[g][j].x * corr + p * vr[u][j].x;
                    acc[g][j].y = acc[g][j].y * corr + p * vr[u][j].y;
                    acc[g][j].z = acc[g][j].z * corr + p * vr[u][j].z;
                    acc[g][j].w = acc[g][j].w * corr + p * vr[u][j].w;
                }
                m[g] = nm;
            }
        }
    }
#pragma unroll
    for (int g = 0; g < GROUP; g++) {
        if (lane == 0) {
            m_s[warp][g] = m[g];
            l_s[warp][g] = l[g];
        }
#pragma unroll
        for (int j = 0; j < ATTN_V4; j++)
            if (lane + 32 * j < HEAD_DIM / 4) acc_s[warp][lane + 32 * j] = acc[g][j];
        __syncthreads();
        for (int d = threadIdx.x; d < HEAD_DIM; d += ATTN_BLOCK) {
            float M = NEG_INF;
            for (int w = 0; w < ATTN_WARPS; w++) M = fmaxf(M, m_s[w][g]);
            float L = 0.0f, A = 0.0f;
            for (int w = 0; w < ATTN_WARPS; w++) {
                float c = m_s[w][g] == NEG_INF ? 0.0f : expf(m_s[w][g] - M);
                L += l_s[w][g] * c;
                A += ((const float*)acc_s[w])[d] * c;
            }
            float* dst = part + ((size_t)(kv_head * GROUP + g) * ATTN_SPLITS + split) * ATTN_PART;
            dst[d] = A;
            if (d == 0) {
                dst[HEAD_DIM] = M;
                dst[HEAD_DIM + 1] = L;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void attention_reduce(const float* part, const int* pos_ptr, const float* qkv, float* out, int window) {
    int head = blockIdx.x;
    int len = pos_ptr[0] + 1 - window_lo(pos_ptr[0] + 1, window);
    int chunk = attn_chunk(len);
    int active = (len + chunk - 1) / chunk;
    const float* base = part + (size_t)head * ATTN_SPLITS * ATTN_PART;
    __shared__ float w_s[ATTN_SPLITS];
    int d = threadIdx.x;
    float ms = d < active ? base[d * ATTN_PART + HEAD_DIM] : NEG_INF;
    float ls = d < active ? base[d * ATTN_PART + HEAD_DIM + 1] : 0.0f;
    float m = warp_max(ms);
    if (ATTN_SPLITS > 32) {
        __shared__ float wm[ATTN_SPLITS / 32 + 1];
        if ((d & 31) == 0 && d < ATTN_SPLITS) wm[d >> 5] = m;
        __syncthreads();
        m = NEG_INF;
        for (int i = 0; i <= (ATTN_SPLITS - 1) / 32; i++) m = fmaxf(m, wm[i]);
    }
    float w = d < active ? expf(ms - m) : 0.0f;
    if (d < ATTN_SPLITS) w_s[d] = w;
    __syncthreads();
    float l = 0.0f;
    for (int i = 0; i < active; i++) l += w_s[i] * base[i * ATTN_PART + HEAD_DIM + 1];
    float total = 0.0f;
    if (d < HEAD_DIM) {
#pragma unroll 8
        for (int i = 0; i < active; i++) total += w_s[i] * base[i * ATTN_PART + d];
        out[head * HEAD_DIM + d] = total / l * out_gate(qkv, 0, head * HEAD_DIM + d);
    }
}

constexpr int FA_BQ = 16;
constexpr int FA_BK = 32;
constexpr int FA_THREADS = 128;
constexpr int FA_STRIDE = HEAD_DIM + 1;
constexpr int FA_OUT = HEAD_DIM / 8;

extern "C" __global__ void flash_attention(const float* qkv, const bf16_t* k_cache, const bf16_t* v_cache,
                                           const int* block_table, const int* pos_ptr, int layer, float* out, int tokens, int window) {
    extern __shared__ __align__(16) float fa_smem[];
    float (*qs)[FA_STRIDE] = (float (*)[FA_STRIDE])fa_smem;
    float (*ks)[FA_STRIDE] = (float (*)[FA_STRIDE])(fa_smem + FA_BQ * FA_STRIDE);
    float (*vs)[HEAD_DIM] = (float (*)[HEAD_DIM])(fa_smem + (FA_BQ + FA_BK) * FA_STRIDE);
    float (*ps)[FA_BK + 1] = (float (*)[FA_BK + 1])(fa_smem + (FA_BQ + FA_BK) * FA_STRIDE + FA_BK * HEAD_DIM);
    int head = blockIdx.y;
    int kv_head = head / GROUP;
    int q0 = blockIdx.x * FA_BQ;
    int base = pos_ptr[0];
    int tid = threadIdx.x;
    int qr = tid >> 3;
    int sub = tid & 7;
    int qi = q0 + qr;
    int pos = base + qi;
    float scale = QUERY_SCALE;
    for (int i = tid; i < FA_BQ * HEAD_DIM; i += FA_THREADS) {
        int r = i / HEAD_DIM;
        int d = i % HEAD_DIM;
        int q = q0 + r;
        qs[r][d] = q < tokens ? qkv[(size_t)q * QKV_ROW + head * HEAD_DIM + d] : 0.0f;
    }
    float o[FA_OUT];
#pragma unroll
    for (int i = 0; i < FA_OUT; i++) o[i] = 0.0f;
    float m = NEG_INF;
    float l = 0.0f;
    int last = min(q0 + FA_BQ, tokens) - 1;
    int key_end = base + last + 1;
    for (int k0 = 0; k0 < key_end; k0 += FA_BK) {
        __syncthreads();
        for (int i = tid; i < FA_BK * HEAD_DIM; i += FA_THREADS) {
            int r = i / HEAD_DIM;
            int d = i % HEAD_DIM;
            int t = k0 + r;
            float kv = 0.0f, vv = 0.0f;
            if (t < key_end) {
                kv = kv_at(kv_row(k_cache, block_table, layer, kv_head, t), d, kv_scale(k_cache, block_table, layer, kv_head, t), kv_q(layer));
                vv = kv_at(kv_row(v_cache, block_table, layer, kv_head, t), d, kv_scale(v_cache, block_table, layer, kv_head, t), kv_q(layer));
            }
            ks[r][d] = kv;
            vs[r][d] = vv;
        }
        __syncthreads();
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 8
        for (int d = 0; d < HEAD_DIM; d++) {
            float qv = qs[qr][d];
#pragma unroll
            for (int j = 0; j < 4; j++) s[j] += qv * ks[sub * 4 + j][d];
        }
        float tile_max = NEG_INF;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int t = k0 + sub * 4 + j;
            s[j] = (t <= pos && t < key_end && (window <= 0 || t > pos - window)) ? cap_score(s[j] * scale) : NEG_INF;
            tile_max = fmaxf(tile_max, s[j]);
        }
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 1));
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 2));
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 4));
        float m_new = fmaxf(m, tile_max);
        float alpha = m == NEG_INF ? 0.0f : expf(m - m_new);
        float row_sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float p = s[j] == NEG_INF ? 0.0f : expf(s[j] - m_new);
            ps[qr][sub * 4 + j] = p;
            row_sum += p;
        }
        row_sum += __shfl_xor_sync(0xffffffff, row_sum, 1);
        row_sum += __shfl_xor_sync(0xffffffff, row_sum, 2);
        row_sum += __shfl_xor_sync(0xffffffff, row_sum, 4);
        l = l * alpha + row_sum;
        m = m_new;
#pragma unroll
        for (int i = 0; i < FA_OUT; i++) o[i] *= alpha;
        __syncwarp();
#pragma unroll 8
        for (int j = 0; j < FA_BK; j++) {
            float p = ps[qr][j];
#pragma unroll
            for (int i = 0; i < FA_OUT; i++) o[i] += p * vs[j][sub + 8 * i];
        }
    }
    if (qi < tokens) {
        float inv = 1.0f / l;
        float* dst = out + (size_t)qi * Q_DIM + head * HEAD_DIM;
#pragma unroll
        for (int i = 0; i < FA_OUT; i++) dst[sub + 8 * i] = o[i] * inv * out_gate(qkv, qi, head * HEAD_DIM + sub + 8 * i);
    }
}

__device__ __forceinline__ unsigned pack_hi(float a, float b) {
    return attn_bits(a) | (attn_bits(b) << 16);
}

__device__ __forceinline__ unsigned pack_lo(float a, float b) {
    return attn_bits(a - attn_float(attn_bits(a))) | (attn_bits(b - attn_float(attn_bits(b))) << 16);
}

__device__ __forceinline__ void mma_f16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void mma_hi_lo(float* c, const unsigned* ah, const unsigned* al,
                                          unsigned bh0, unsigned bh1, unsigned bl0, unsigned bl1) {
    mma_f16(c, al[0], al[1], al[2], al[3], bh0, bh1);
    mma_f16(c, ah[0], ah[1], ah[2], ah[3], bl0, bl1);
    mma_f16(c, ah[0], ah[1], ah[2], ah[3], bh0, bh1);
}

__device__ __forceinline__ void mma_kv(float* c, const unsigned* ah, const unsigned* al,
                                       unsigned bh0, unsigned bh1, unsigned bl0, unsigned bl1) {
    if (KV_PLANES == 2) {
        mma_hi_lo(c, ah, al, bh0, bh1, bl0, bl1);
        return;
    }
    mma_f16(c, ah[0], ah[1], ah[2], ah[3], bh0, bh1);
}

__device__ __forceinline__ unsigned e4m3x2_to_f16x2(unsigned two) {
    unsigned short in = (unsigned short)two;
    unsigned r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(in));
    return r;
}

__device__ __forceinline__ void dm_cp_async4(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(s), "l"(gmem));
}

__device__ __forceinline__ int group_len(const int* pos, int group, int qlen) {
    int len = 0;
    for (int j = 0; j < qlen; j++) len = max(len, pos[group * qlen + j] + 1);
    return len;
}

__device__ __forceinline__ int decode_chunk(int len, int splits, int groups) {
    int c = DM_CHUNK_MIN;
    while (c * splits < len || (c < DM_CHUNK && KV_HEADS * groups * ((len + c - 1) / c) > DM_WAVE)) c <<= 1;
    return c;
}

__device__ __forceinline__ void mma_dec(float* c, const unsigned* ah, const unsigned* al,
                                        unsigned bh0, unsigned bh1, unsigned bl0, unsigned bl1) {
    if (KV_PLANES == 2) {
        mma_hi_lo(c, ah, al, bh0, bh1, bl0, bl1);
        return;
    }
    if (DM_SPLIT) mma_f16(c, al[0], al[1], al[2], al[3], bh0, bh1);
    mma_f16(c, ah[0], ah[1], ah[2], ah[3], bh0, bh1);
}


template <bool F32>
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
    float M = block_reduce<true>(mine, red_s);
    float part_l = 0.0f;
    for (int s = threadIdx.x; s < active; s += blockDim.x) {
        float ms = part_ml[(base + s) * 2];
        float c = ms == NEG_INF ? 0.0f : exp2f(ms - M);
        w_s[s] = c;
        part_l += part_ml[(base + s) * 2 + 1] * c;
    }
    float L = block_reduce<false>(part_l, red_s);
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

__device__ __forceinline__ void fm_cp_async4(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(s), "l"(gmem));
}

__device__ __forceinline__ void fm_stage_gate(float* dst, const float* qkv, int row0, int col, int tokens, int lane) {
    constexpr bool VEC = QKV_ROW % 4 == 0 && GATE_OFF % 4 == 0 && HEAD_DIM % 4 == 0;
    if (VEC) {
#pragma unroll 1
        for (int r = 0; r < 8; r++) {
            int row = row0 + r;
            const float* src = qkv + (size_t)min(row, tokens - 1) * QKV_ROW + col;
#pragma unroll
            for (int c = lane * 4; c < HEAD_DIM; c += 128) cp_async16_zfill(dst + r * HEAD_DIM + c, src + c, row < tokens);
        }
        cp_async_commit();
        cp_async_wait<0>();
    } else {
        for (int r = 0; r < 8; r++)
            for (int d = lane; d < HEAD_DIM; d += 32) dst[r * HEAD_DIM + d] = row0 + r < tokens ? qkv[(size_t)(row0 + r) * QKV_ROW + col + d] : 0.0f;
    }
    __syncwarp();
}

extern "C" __global__ void __launch_bounds__(32 * FM_WARPS) flash_mma(const float* qkv, const float* q_norm, const bf16_t* k_cache,
                                     const bf16_t* v_cache, const int* block_table, const int* pos_ptr, int layer,
                                     bf16_t* out_hi, bf16_t* out_lo, int tokens,
                                     const int* mm_meta, const int* mm_table, int mm_stride, int mm_slot, int window, const int* bidi, int key_limit) {
    constexpr int CPR = HEAD_DIM / 8;
    constexpr int PLANE = FM_BK * HEAD_DIM;
    static_assert(FM_BQ * HEAD_DIM * 2 <= FM_SMEM, "Q staging fits");
    extern __shared__ __align__(16) unsigned char fm_smem[];
    bf16_t* kvs = (bf16_t*)fm_smem;
    float* qs = (float*)fm_smem;
    int head = blockIdx.y;
    int kv_head = head / GROUP;
    int q0 = (gridDim.x - 1 - blockIdx.x) * FM_BQ;
    int base = pos_ptr[0];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int g = lane >> 2;
    int t = lane & 3;
    int row0 = q0 + warp * 16 + g;
    int row1 = row0 + 8;
    int pos0 = base + row0;
    int pos1 = base + row1;
    float scale_log2 = QUERY_SCALE * 1.4426950408889634f;
    constexpr float LOG2E = 1.4426950408889634f;
    unsigned qh[FM_KB][4];
    unsigned ql[FM_KB][4];
    constexpr int PAIRS = (ROT_HALF + 31) / 32;
    float* wq = qs + warp * 8 * HEAD_DIM;
    float freq[PAIRS];
#pragma unroll
    for (int i = 0; i < PAIRS; i++) freq[i] = rope_inv_freq(min(lane + 32 * i, ROT_HALF - 1), layer);
#pragma unroll
    for (int half = 0; half < 2; half++) {
        for (int r = 0; r < 8; r++) {
            int row = q0 + warp * 16 + half * 8 + r;
            const float* src = qkv + (size_t)row * QKV_ROW + head * HEAD_DIM;
            float* dst = wq + r * HEAD_DIM;
            float ss = 0.0f;
            for (int d = lane; d < HEAD_DIM; d += 32) {
                float v = row < tokens ? src[d] : 0.0f;
                dst[d] = v;
                ss += v * v;
            }
            bool normed = QK_NORM && !(QK_NORM_UNIT && NOPE[layer]);
            float inv = normed ? rsqrtf(warp_sum(ss) / HEAD_DIM + EPS) : 1.0f;
            __syncwarp();
            if (normed)
                for (int d = lane; d < HEAD_DIM; d += 32) dst[d] = QK_NORM_UNIT ? dst[d] * inv : q_norm[d] * (dst[d] * inv);
            __syncwarp();
#pragma unroll
            for (int i = 0; i < PAIRS; i++) {
                int d = lane + 32 * i;
                if (!NOPE[layer] && d < ROT_HALF) {
                    int dx = ROPE_PAIRS ? 2 * d : d;
                    int dy = ROPE_PAIRS ? 2 * d + 1 : d + ROT_HALF;
                    float x = dst[dx], y = dst[dy];
                    float sn, c;
                    sincosf(rope_position(mm_meta, mm_table, mm_stride, mm_slot, base + row, d) * freq[i], &sn, &c);
                    c *= ROPE_MSCALE;
                    sn *= ROPE_MSCALE;
                    dst[dx] = x * c - y * sn;
                    dst[dy] = y * c + x * sn;
                }
            }
            __syncwarp();
        }
#pragma unroll
        for (int kb = 0; kb < FM_KB; kb++) {
            int d = kb * 16 + 2 * t;
            float2 v0 = *(const float2*)&wq[g * HEAD_DIM + d];
            float2 v1 = *(const float2*)&wq[g * HEAD_DIM + d + 8];
            qh[kb][half] = pack_hi(v0.x, v0.y);
            qh[kb][2 + half] = pack_hi(v1.x, v1.y);
            if (KV_PLANES == 2) {
                ql[kb][half] = pack_lo(v0.x, v0.y);
                ql[kb][2 + half] = pack_lo(v1.x, v1.y);
            }
        }
        __syncwarp();
    }
    float o[FM_NB][4];
#pragma unroll
    for (int i = 0; i < FM_NB; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[i][e] = 0.0f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.0f, l1 = 0.0f;
    int last = min(q0 + FM_BQ, tokens) - 1;
    int key_end = base + last + 1;
    int warp_last = base + q0 + warp * 16 + 15;
    int span0 = span_end(mm_meta, bidi, mm_stride, mm_slot, pos0);
    int span1 = span_end(mm_meta, bidi, mm_stride, mm_slot, pos1);
    if (BIDI) {
        key_end = min(max(key_end, span_end(mm_meta, bidi, mm_stride, mm_slot, base + last) + 1), base + tokens);
        warp_last = max(warp_last, span_end(mm_meta, bidi, mm_stride, mm_slot, min(warp_last, base + tokens - 1)));
    }
    key_end = min(key_end, key_limit);
    int tiles = (key_end + FM_BK - 1) / FM_BK;
    constexpr int PLANE_BYTES = PLANE * 2;
    float* kv_scales = (float*)(fm_smem + FM_STAGES * 2 * PLANE_BYTES);
    auto load_kv = [&](int buf, int k0) {
        bf16_t* st = kvs + buf * 2 * KV_PLANES * PLANE;
        if (kv_q(layer)) {
            unsigned char* raw_st = (unsigned char*)st + PLANE_BYTES / 2;
            constexpr int RAW_CHUNKS = HEAD_DIM / 16;
            constexpr int TOTAL = 2 * FM_BK * RAW_CHUNKS;
#pragma unroll
            for (int i = tid; i < TOTAL; i += 32 * FM_WARPS) {
                int which = i / (FM_BK * RAW_CHUNKS);
                int rem = i % (FM_BK * RAW_CHUNKS);
                int r = rem / RAW_CHUNKS;
                int c = rem % RAW_CHUNKS;
                int tk = k0 + r;
                int at = min(tk, key_end - 1);
                const bf16_t* cache = which ? v_cache : k_cache;
                const unsigned char* src = (const unsigned char*)kv_row(cache, block_table, layer, kv_head, at);
                cp_async16_zfill(raw_st + which * PLANE_BYTES + r * HEAD_DIM + c * 16, src + c * 16, tk < key_end);
                if (c == 0) fm_cp_async4(kv_scales + buf * 2 * FM_BK + which * FM_BK + r, kv_scale_ptr(const_cast<bf16_t*>(cache), block_table, layer, kv_head, at));
            }
            return;
        }
        constexpr int ROW_CHUNKS = KV_PLANES * CPR;
        constexpr int TOTAL = 2 * FM_BK * ROW_CHUNKS;
#pragma unroll
        for (int i = tid; i < TOTAL; i += 32 * FM_WARPS) {
            int which = i / (FM_BK * ROW_CHUNKS);
            int rem = i % (FM_BK * ROW_CHUNKS);
            int r = rem / ROW_CHUNKS;
            int c = rem % ROW_CHUNKS;
            int tk = k0 + r;
            const bf16_t* src = kv_row(which ? v_cache : k_cache, block_table, layer, kv_head, min(tk, key_end - 1));
            bf16_t* dst = st + (which * KV_PLANES + c / CPR) * PLANE + swz<CPR>(r, c % CPR) * 8;
            cp_async16_zfill(dst, src + c * 8, tk < key_end);
        }
    };
    auto convert_kv = [&](int buf) {
        bf16_t* st = kvs + buf * 2 * KV_PLANES * PLANE;
        const unsigned char* raw_st = (const unsigned char*)st + PLANE_BYTES / 2;
        const float* sc = kv_scales + buf * 2 * FM_BK;
        constexpr int ITEMS = (2 * FM_BK * CPR + 32 * FM_WARPS - 1) / (32 * FM_WARPS);
        uint4 out[ITEMS];
#pragma unroll
        for (int j = 0; j < ITEMS; j++) {
            int i = tid + j * 32 * FM_WARPS;
            if (i < 2 * FM_BK * CPR) {
                int which = i / (FM_BK * CPR);
                int rem = i % (FM_BK * CPR);
                int r = rem / CPR;
                int c = rem % CPR;
                float s = sc[which * FM_BK + r];
                uint2 raw = *(const uint2*)(raw_st + which * PLANE_BYTES + r * HEAD_DIM + c * 8);
                unsigned w[4];
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    unsigned two = ((e < 2 ? raw.x : raw.y) >> (16 * (e & 1))) & 0xffffu;
                    w[e] = attn_bits(e4m3_to_f32(two & 0xffu) * s) | (attn_bits(e4m3_to_f32(two >> 8) * s) << 16);
                }
                out[j] = make_uint4(w[0], w[1], w[2], w[3]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < ITEMS; j++) {
            int i = tid + j * 32 * FM_WARPS;
            if (i < 2 * FM_BK * CPR) {
                int which = i / (FM_BK * CPR);
                int rem = i % (FM_BK * CPR);
                *(uint4*)(st + which * PLANE + swz<CPR>(rem / CPR, rem % CPR) * 8) = out[j];
            }
        }
    };
    __syncthreads();
    load_kv(0, 0);
    cp_async_commit();
    for (int kt = 0; kt < tiles; kt++) {
        int k0 = kt * FM_BK;
        if (kt + 1 < tiles) load_kv((kt + 1) % FM_STAGES, k0 + FM_BK);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        if (kv_q(layer)) {
            convert_kv(kt % FM_STAGES);
            __syncthreads();
        }
        const bf16_t* k_hi = kvs + (kt % FM_STAGES) * 2 * KV_PLANES * PLANE;
        const bf16_t* k_lo = k_hi + PLANE;
        const bf16_t* v_hi = k_hi + KV_PLANES * PLANE;
        const bf16_t* v_lo = v_hi + PLANE;
        if (k0 > warp_last || (window > 0 && k0 + FM_BK - 1 <= base + q0 + warp * 16 - window)) {
            __syncthreads();
            continue;
        }
        constexpr int SB = FM_BK / 8;
        float s[SB][4];
#pragma unroll
        for (int nb = 0; nb < SB; nb++)
#pragma unroll
            for (int e = 0; e < 4; e++) s[nb][e] = 0.0f;
#pragma unroll
        for (int np = 0; np < SB / 2; np++)
#pragma unroll
            for (int kb = 0; kb < FM_KB; kb++) {
                unsigned bh[4], bl[4] = {0, 0, 0, 0};
                int kr = np * 16 + (lane >> 4) * 8 + (lane & 7);
                int at = swz<CPR>(kr, kb * 2 + ((lane >> 3) & 1)) * 8;
                ldsm_x4(bh, k_hi + at);
                if (KV_PLANES == 2) ldsm_x4(bl, k_lo + at);
                mma_kv(s[2 * np], qh[kb], ql[kb], bh[0], bh[1], bl[0], bl[1]);
                mma_kv(s[2 * np + 1], qh[kb], ql[kb], bh[2], bh[3], bl[2], bl[3]);
            }
        float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
        for (int nb = 0; nb < SB; nb++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int key = k0 + nb * 8 + 2 * t + (e & 1);
                int pos = e < 2 ? pos0 : pos1;
                bool live = (key <= pos || key <= (e < 2 ? span0 : span1)) && key < key_end && (window <= 0 || key > pos - window);
                float v = live ? (SOFTCAP > 0.0f ? cap_score(s[nb][e] * (scale_log2 / LOG2E)) * LOG2E : s[nb][e] * scale_log2) : NEG_INF;
                s[nb][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        float n0 = fmaxf(m0, mx0);
        float n1 = fmaxf(m1, mx1);
        float a0 = m0 == NEG_INF ? 0.0f : fast_exp2(m0 - n0);
        float a1 = m1 == NEG_INF ? 0.0f : fast_exp2(m1 - n1);
        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
        for (int nb = 0; nb < SB; nb++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float nm = e < 2 ? n0 : n1;
                float p = s[nb][e] == NEG_INF ? 0.0f : fast_exp2(s[nb][e] - nm);
                s[nb][e] = p;
                if (e < 2) sum0 += p; else sum1 += p;
            }
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
        l0 = l0 * a0 + sum0;
        l1 = l1 * a1 + sum1;
        m0 = n0;
        m1 = n1;
#pragma unroll
        for (int i = 0; i < FM_NB; i++) {
            o[i][0] *= a0;
            o[i][1] *= a0;
            o[i][2] *= a1;
            o[i][3] *= a1;
        }
#pragma unroll
        for (int kb = 0; kb < SB / 2; kb++) {
            unsigned ph[4], pl[4];
            ph[0] = pack_hi(s[2 * kb][0], s[2 * kb][1]);
            ph[1] = pack_hi(s[2 * kb][2], s[2 * kb][3]);
            ph[2] = pack_hi(s[2 * kb + 1][0], s[2 * kb + 1][1]);
            ph[3] = pack_hi(s[2 * kb + 1][2], s[2 * kb + 1][3]);
            if (KV_PLANES == 2) {
                pl[0] = pack_lo(s[2 * kb][0], s[2 * kb][1]);
                pl[1] = pack_lo(s[2 * kb][2], s[2 * kb][3]);
                pl[2] = pack_lo(s[2 * kb + 1][0], s[2 * kb + 1][1]);
                pl[3] = pack_lo(s[2 * kb + 1][2], s[2 * kb + 1][3]);
            }
#pragma unroll
            for (int np = 0; np < FM_NB / 2; np++) {
                unsigned bh[4], bl[4] = {0, 0, 0, 0};
                int kr = kb * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                int at = swz<CPR>(kr, np * 2 + (lane >> 4)) * 8;
                ldsm_x4_t(bh, v_hi + at);
                if (KV_PLANES == 2) ldsm_x4_t(bl, v_lo + at);
                mma_kv(o[2 * np], ph, pl, bh[0], bh[1], bl[0], bl[1]);
                mma_kv(o[2 * np + 1], ph, pl, bh[2], bh[3], bl[2], bl[3]);
            }
        }
        __syncthreads();
    }
    float i0 = 1.0f / l0;
    float i1 = 1.0f / l1;
    if (OUT_GATE) {
#pragma unroll
        for (int half = 0; half < 2; half++) {
            fm_stage_gate(wq, qkv, q0 + warp * 16 + half * 8, GATE_OFF + head * HEAD_DIM, tokens, lane);
            int row = half ? row1 : row0;
            float inv = half ? i1 : i0;
#pragma unroll
            for (int nb = 0; nb < FM_NB; nb++) {
                int d = nb * 8 + 2 * t;
                float2 gv = *(const float2*)&wq[g * HEAD_DIM + d];
                if (row < tokens)
                    split_store2(out_hi, out_lo, (size_t)row * Q_DIM + head * HEAD_DIM + d, o[nb][2 * half] * inv * (1.0f / (1.0f + expf(-gv.x))),
                                 o[nb][2 * half + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
            }
            __syncwarp();
        }
        return;
    }
#pragma unroll
    for (int nb = 0; nb < FM_NB; nb++) {
        int d = nb * 8 + 2 * t;
        int at = head * HEAD_DIM + d;
        if (row0 < tokens)
            split_store2(out_hi, out_lo, (size_t)row0 * Q_DIM + at, o[nb][0] * i0 * out_gate(qkv, row0, at),
                         o[nb][1] * i0 * out_gate(qkv, row0, at + 1));
        if (row1 < tokens)
            split_store2(out_hi, out_lo, (size_t)row1 * Q_DIM + at, o[nb][2] * i1 * out_gate(qkv, row1, at),
                         o[nb][3] * i1 * out_gate(qkv, row1, at + 1));
    }
}

extern "C" __global__ void __launch_bounds__(32 * DM_MAX_WARPS * DM_DSPLIT) batch_decode_attention(
    const float* qkv, const bf16_t* k_cache, const bf16_t* v_cache, const int* block_table, const int* pos, const int* slots,
    int layer, int qlen, int pages, int splits, float* part_acc, float* part_ml, int window) {
    constexpr int CPR = HEAD_DIM / 8;
    constexpr int PLANE = DM_BK * HEAD_DIM;
    constexpr int KB = HEAD_DIM / 16 / DM_DSPLIT;
    constexpr int NB = HEAD_DIM / 8 / DM_DSPLIT;
    constexpr int SB = DM_BK / 8;
    extern __shared__ __align__(16) unsigned char dm_smem[];
    bf16_t* kvs = (bf16_t*)dm_smem;
    float* score_s = (float*)(dm_smem + DM_KV_SMEM);
    int kv_head = blockIdx.x;
    int group = blockIdx.y;
    int z = blockIdx.z;
    int len = group_len(pos, group, qlen);
    int chunk = decode_chunk(len, splits, gridDim.y);
    int key_begin = z * chunk;
    if (key_begin >= len) return;
    int key_end = min(len, key_begin + chunk);
    int mine = (key_end - key_begin + DM_BK - 1) / DM_BK;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int dw = warp % DM_DSPLIT;
    int rw = warp / DM_DSPLIT;
    int g = lane >> 2;
    int t = lane & 3;
    int rows = GROUP * qlen;
    int r0 = rw * 16 + g;
    int r1 = r0 + 8;
    int row0 = group * qlen + min(r0, rows - 1) / GROUP;
    int row1 = group * qlen + min(r1, rows - 1) / GROUP;
    int head0 = kv_head * GROUP + r0 % GROUP;
    int head1 = kv_head * GROUP + r1 % GROUP;
    int pos0 = r0 < rows ? pos[row0] : -1;
    int pos1 = r1 < rows ? pos[row1] : -1;
    const int* table = seq_table(block_table, slots, group * qlen, pages);
    float scale_log2 = QUERY_SCALE * 1.4426950408889634f;
    constexpr float LOG2E = 1.4426950408889634f;
    unsigned qh[KB][4];
    unsigned ql[KB][4];
    const float* q0 = qkv + (size_t)row0 * QKV_ROW + head0 * HEAD_DIM;
    const float* q1 = qkv + (size_t)row1 * QKV_ROW + head1 * HEAD_DIM;
#pragma unroll
    for (int kb = 0; kb < KB; kb++) {
        int d = (dw * KB + kb) * 16 + 2 * t;
        float2 a = pos0 >= 0 ? *(const float2*)&q0[d] : make_float2(0.0f, 0.0f);
        float2 b = pos1 >= 0 ? *(const float2*)&q1[d] : make_float2(0.0f, 0.0f);
        float2 c = pos0 >= 0 ? *(const float2*)&q0[d + 8] : make_float2(0.0f, 0.0f);
        float2 e = pos1 >= 0 ? *(const float2*)&q1[d + 8] : make_float2(0.0f, 0.0f);
        qh[kb][0] = pack_hi(a.x, a.y);
        qh[kb][1] = pack_hi(b.x, b.y);
        qh[kb][2] = pack_hi(c.x, c.y);
        qh[kb][3] = pack_hi(e.x, e.y);
        if (DM_SPLIT || KV_PLANES == 2) {
            ql[kb][0] = pack_lo(a.x, a.y);
            ql[kb][1] = pack_lo(b.x, b.y);
            ql[kb][2] = pack_lo(c.x, c.y);
            ql[kb][3] = pack_lo(e.x, e.y);
        }
    }
    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[i][e] = 0.0f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.0f, l1 = 0.0f;
    constexpr int RAW_TILE = 2 * DM_BK * HEAD_DIM;
    constexpr int SCALE_TILE = 2 * DM_BK * 4;
    unsigned char* raw_base = dm_smem;
    auto raw_stage = [&](int buf) { return raw_base + buf * (RAW_TILE + SCALE_TILE); };
    auto load_kv = [&](int buf, int k0) {
        if (kv_q(layer)) {
            unsigned char* raw = raw_stage(buf);
            float* scales = (float*)(raw + RAW_TILE);
            constexpr int RAW_CHUNKS = HEAD_DIM / 16;
            constexpr int TOTAL = 2 * DM_BK * RAW_CHUNKS;
            for (int i = tid; i < TOTAL; i += blockDim.x) {
                int which = i / (DM_BK * RAW_CHUNKS);
                int rem = i % (DM_BK * RAW_CHUNKS);
                int r = rem / RAW_CHUNKS;
                int c = rem % RAW_CHUNKS;
                int tk = k0 + r;
                int at = min(tk, len - 1);
                const bf16_t* cache = which ? v_cache : k_cache;
                const unsigned char* src = (const unsigned char*)kv_row(cache, table, layer, kv_head, at);
                cp_async16_zfill(raw + (which * DM_BK + r) * HEAD_DIM + ((c ^ (r & 7)) << 4), src + c * 16, tk < len);
                if (c == 0) dm_cp_async4(scales + which * DM_BK + r, kv_scale_ptr(const_cast<bf16_t*>(cache), table, layer, kv_head, at));
            }
            return;
        }
        bf16_t* st = kvs + buf * 2 * KV_PLANES * PLANE;
        constexpr int ROW_CHUNKS = KV_PLANES * CPR;
        constexpr int TOTAL = 2 * DM_BK * ROW_CHUNKS;
        for (int i = tid; i < TOTAL; i += blockDim.x) {
            int which = i / (DM_BK * ROW_CHUNKS);
            int rem = i % (DM_BK * ROW_CHUNKS);
            int r = rem / ROW_CHUNKS;
            int c = rem % ROW_CHUNKS;
            int tk = k0 + r;
            int at = min(tk, len - 1);
            const bf16_t* src = kv_row(which ? v_cache : k_cache, table, layer, kv_head, at);
            bf16_t* dst = st + (which * KV_PLANES + c / CPR) * PLANE + swz<CPR>(r, c % CPR) * 8;
            cp_async16_zfill(dst, src + c * 8, tk < len);
        }
    };
#pragma unroll
    for (int s = 0; s < DM_STAGES - 1; s++) {
        if (s < mine) load_kv(s, key_begin + s * DM_BK);
        cp_async_commit();
    }
    for (int i = 0; i < mine; i++) {
        int ahead = i + DM_STAGES - 1;
        if (ahead < mine) load_kv(ahead % DM_STAGES, key_begin + ahead * DM_BK);
        cp_async_commit();
        cp_async_wait<DM_STAGES - 1>();
        __syncthreads();
        const unsigned char* k_raw = raw_stage(i % DM_STAGES);
        int k0 = key_begin + i * DM_BK;
        const bf16_t* k_hi = kvs + (kv_q(layer) ? 0 : i % DM_STAGES) * 2 * KV_PLANES * PLANE;
        const bf16_t* k_lo = k_hi + PLANE;
        const bf16_t* v_hi = k_hi + KV_PLANES * PLANE;
        const bf16_t* v_lo = v_hi + PLANE;
        float s[SB][4];
#pragma unroll
        for (int nb = 0; nb < SB; nb++)
#pragma unroll
            for (int e = 0; e < 4; e++) s[nb][e] = 0.0f;
#pragma unroll
        for (int np = 0; np < SB / 2; np++)
#pragma unroll
            for (int kb = 0; kb < KB; kb++) {
                int kc = (dw * KB + kb);
                unsigned bh[4], bl[4] = {0, 0, 0, 0};
                int kr = np * 16 + (lane >> 4) * 8 + (lane & 7);
                int at = swz<CPR>(kr, kc * 2 + ((lane >> 3) & 1)) * 8;
                if (kv_q(layer)) {
                    const unsigned char* row0p = k_raw + (np * 16 + g) * HEAD_DIM + ((kc ^ g) << 4) + 2 * t;
                    const unsigned char* row1p = row0p + 8 * HEAD_DIM;
                    bh[0] = e4m3x2_to_f16x2(*(const unsigned short*)row0p);
                    bh[1] = e4m3x2_to_f16x2(*(const unsigned short*)(row0p + 8));
                    bh[2] = e4m3x2_to_f16x2(*(const unsigned short*)row1p);
                    bh[3] = e4m3x2_to_f16x2(*(const unsigned short*)(row1p + 8));
                } else {
                    ldsm_x4(bh, k_hi + at);
                }
                if (KV_PLANES == 2) ldsm_x4(bl, k_lo + at);
                mma_dec(s[2 * np], qh[kb], ql[kb], bh[0], bh[1], bl[0], bl[1]);
                mma_dec(s[2 * np + 1], qh[kb], ql[kb], bh[2], bh[3], bl[2], bl[3]);
            }
        if (DM_DSPLIT > 1) {
            float* mine_s = score_s + (rw * DM_DSPLIT + dw) * DM_BK * 16;
#pragma unroll
            for (int nb = 0; nb < SB; nb++)
#pragma unroll
                for (int e = 0; e < 4; e++) mine_s[(nb * 4 + e) * 32 + lane] = s[nb][e];
            __syncthreads();
            const float* row_s = score_s + rw * DM_DSPLIT * DM_BK * 16;
#pragma unroll
            for (int nb = 0; nb < SB; nb++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    float v = 0.0f;
#pragma unroll
                    for (int w = 0; w < DM_DSPLIT; w++) v += row_s[w * DM_BK * 16 + (nb * 4 + e) * 32 + lane];
                    s[nb][e] = v;
                }
        }
        const float* tile_scales = (const float*)(raw_stage(i % DM_STAGES) + RAW_TILE);
        if (kv_q(layer)) {
#pragma unroll
            for (int nb = 0; nb < SB; nb++)
#pragma unroll
                for (int e = 0; e < 4; e++) s[nb][e] *= tile_scales[nb * 8 + 2 * t + (e & 1)];
        }
        float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
        for (int nb = 0; nb < SB; nb++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int key = k0 + nb * 8 + 2 * t + (e & 1);
                int kpos = e < 2 ? pos0 : pos1;
                bool live = key < key_end && key <= kpos && (window <= 0 || key > kpos - window);
                float v = live ? (SOFTCAP > 0.0f ? cap_score(s[nb][e] * (scale_log2 / LOG2E)) * LOG2E : s[nb][e] * scale_log2) : NEG_INF;
                s[nb][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
            }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        float n0 = fmaxf(m0, mx0);
        float n1 = fmaxf(m1, mx1);
        float a0 = m0 == NEG_INF ? 0.0f : fast_exp2(m0 - n0);
        float a1 = m1 == NEG_INF ? 0.0f : fast_exp2(m1 - n1);
        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
        for (int nb = 0; nb < SB; nb++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float nm = e < 2 ? n0 : n1;
                float p = s[nb][e] == NEG_INF ? 0.0f : fast_exp2(s[nb][e] - nm);
                s[nb][e] = p;
                if (e < 2) sum0 += p; else sum1 += p;
            }
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
        l0 = l0 * a0 + sum0;
        l1 = l1 * a1 + sum1;
        m0 = n0;
        m1 = n1;
        if (kv_q(layer)) {
#pragma unroll
            for (int nb = 0; nb < SB; nb++)
#pragma unroll
                for (int e = 0; e < 4; e++) s[nb][e] *= tile_scales[DM_BK + nb * 8 + 2 * t + (e & 1)];
        }
#pragma unroll
        for (int nb = 0; nb < NB; nb++) {
            o[nb][0] *= a0;
            o[nb][1] *= a0;
            o[nb][2] *= a1;
            o[nb][3] *= a1;
        }
#pragma unroll
        for (int kb = 0; kb < SB / 2; kb++) {
            unsigned ph[4], pl[4];
            ph[0] = pack_hi(s[2 * kb][0], s[2 * kb][1]);
            ph[1] = pack_hi(s[2 * kb][2], s[2 * kb][3]);
            ph[2] = pack_hi(s[2 * kb + 1][0], s[2 * kb + 1][1]);
            ph[3] = pack_hi(s[2 * kb + 1][2], s[2 * kb + 1][3]);
            if (DM_SPLIT || KV_PLANES == 2) {
                pl[0] = pack_lo(s[2 * kb][0], s[2 * kb][1]);
                pl[1] = pack_lo(s[2 * kb][2], s[2 * kb][3]);
                pl[2] = pack_lo(s[2 * kb + 1][0], s[2 * kb + 1][1]);
                pl[3] = pack_lo(s[2 * kb + 1][2], s[2 * kb + 1][3]);
            }
#pragma unroll
            for (int np = 0; np < NB / 2; np++) {
                int vc = (dw * NB / 2 + np);
                unsigned bh[4], bl[4] = {0, 0, 0, 0};
                int kr = kb * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                int at = swz<CPR>(kr, vc * 2 + (lane >> 4)) * 8;
                if (kv_q(layer)) {
                    const unsigned char* v_raw = k_raw + DM_BK * HEAD_DIM;
                    int key = kb * 16 + 2 * t;
                    int dim = vc * 16 + g;
                    auto byte_at = [&](int k, int d) -> unsigned { return v_raw[k * HEAD_DIM + (((d >> 4) ^ (k & 7)) << 4) + (d & 15)]; };
                    bh[0] = e4m3x2_to_f16x2(byte_at(key, dim) | (byte_at(key + 1, dim) << 8));
                    bh[1] = e4m3x2_to_f16x2(byte_at(key + 8, dim) | (byte_at(key + 9, dim) << 8));
                    bh[2] = e4m3x2_to_f16x2(byte_at(key, dim + 8) | (byte_at(key + 1, dim + 8) << 8));
                    bh[3] = e4m3x2_to_f16x2(byte_at(key + 8, dim + 8) | (byte_at(key + 9, dim + 8) << 8));
                } else {
                    ldsm_x4_t(bh, v_hi + at);
                }
                if (KV_PLANES == 2) ldsm_x4_t(bl, v_lo + at);
                mma_dec(o[2 * np], ph, pl, bh[0], bh[1], bl[0], bl[1]);
                mma_dec(o[2 * np + 1], ph, pl, bh[2], bh[3], bl[2], bl[3]);
            }
        }
        __syncthreads();
    }
    size_t base0 = ((size_t)row0 * HEADS + head0) * splits + z;
    size_t base1 = ((size_t)row1 * HEADS + head1) * splits + z;
#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
        int d = (dw * NB + nb) * 8 + 2 * t;
        if (pos0 >= 0) *(float2*)&part_acc[base0 * HEAD_DIM + d] = make_float2(o[nb][0], o[nb][1]);
        if (pos1 >= 0) *(float2*)&part_acc[base1 * HEAD_DIM + d] = make_float2(o[nb][2], o[nb][3]);
    }
    if (t == 0 && dw == 0) {
        if (pos0 >= 0) *(float2*)&part_ml[base0 * 2] = make_float2(m0, l0);
        if (pos1 >= 0) *(float2*)&part_ml[base1 * 2] = make_float2(m1, l1);
    }
}
