use super::prim;

pub fn body() -> String {
    [
        prim::mma_fp4("mma_fp4"),
        prim::e2m1x2("f32x2_to_e2m1x2"),
        r##"__device__ __forceinline__ unsigned f32_to_e4m3_bits(float v) {
    return f32x2_to_e4m3x2(v, 0.0f) & 0xffu;
}

"##.to_string(),
        prim::cp8_zfill("cp_async8_zfill"),
        r##"constexpr int F4A_BK = 128;
constexpr int F4A_DATA = F4A_BK / 2;
constexpr int F4A_SCALES = F4A_BK / FP4_GROUP;
constexpr int F4A_ROW = F4A_DATA + F4A_SCALES;

"##.to_string(),
        prim::swizzle("f4a_chunk", "F4A_DATA"),
        r##"
template <int N, int K, int BM, int BN, int WM, int WN, int STAGES, int EPI>
__device__ __forceinline__ void gemm_f4a(const void* w, const unsigned char* wscales, const unsigned char* xq,
                                         const unsigned char* xs, float* out, bf16_t* out_hi, bf16_t* out_lo, int tokens) {
    constexpr int BK = F4A_BK;
    constexpr int THREADS = WM * WN * 32;
    constexpr int TM = BM / WM;
    constexpr int TN = BN / WN;
    constexpr int MI = TM / 16;
    constexpr int NJ = TN / 8;
    constexpr int KS = BK / 64;
    constexpr int STAGE_BYTES = (BM + BN) * F4A_ROW;
    constexpr int SCALE_OFF = (BM + BN) * F4A_DATA;
    constexpr int KT = K / BK;
    constexpr int KG = K / FP4_GROUP;
    constexpr int CHUNKS = 5;
    constexpr int A_ITERS = (BM * CHUNKS + THREADS - 1) / THREADS;
    constexpr int W_ITERS = (BN * CHUNKS + THREADS - 1) / THREADS;
    static_assert(K % BK == 0, "K must be a multiple of 128");
    static_assert(KG % 8 == 0, "scale rows are copied 8 bytes at a time");
    static_assert(NJ % 2 == 0, "B fragments come two n tiles per ldmatrix");
    extern __shared__ __align__(16) unsigned char gemm_smem[];
"##.to_string(),
        prim::thread_ids(false),
        r##"    int2 tile = grouped_tile<N, BN>();
    int m0 = tile.x * BM;
    int n0 = tile.y * BN;
    float acc[MI][NJ][4];
"##.to_string(),
        prim::zero_frag("acc", ("i", "MI"), ("j", "NJ"), 4),
        r##"    int last_row = max(tokens - 1, 0);
    const unsigned char* wsc = wscales + FP4_HEADER;
    auto load_stage = [&](int buf, int kt) {
        unsigned char* as = gemm_smem + buf * STAGE_BYTES;
        unsigned char* ws = as + BM * F4A_DATA;
        unsigned char* ass = as + SCALE_OFF;
        unsigned char* wss = ass + BM * F4A_SCALES;
"##.to_string(),
        prim::cp_async_stage(
            "A_ITERS",
            "BM * CHUNKS",
            "CHUNKS",
            "c",
            None,
            "int m = m0 + r;\nsize_t row = (size_t)min(m, last_row);\n",
            &prim::split_copy(
                "c < 4",
                &prim::cp_async_call("cp_async16_zfill", &["as + f4a_chunk(r, c)", "xq + row * (K / 2) + kt * (BK / 2) + c * 16", "m < tokens"]),
                &prim::cp_async_call("cp_async8_zfill", &["ass + r * F4A_SCALES", "xs + row * KG + kt * (BK / FP4_GROUP)", "m < tokens"]),
            ),
        ),
        r##""##.to_string(),
        prim::cp_async_stage(
            "W_ITERS",
            "BN * CHUNKS",
            "CHUNKS",
            "c",
            None,
            "size_t n = (size_t)min(n0 + r, N - 1);\n",
            &prim::split_copy(
                "c < 4",
                &prim::cp_async_call("cp_async16", &["ws + f4a_chunk(r, c)", "(const unsigned char*)w + n * (K / 2) + kt * (BK / 2) + c * 16"]),
                &prim::cp_async_call("cp_async8_zfill", &["wss + r * F4A_SCALES", "wsc + n * KG + kt * (BK / FP4_GROUP)", "true"]),
            ),
        ),
        r##"    };
"##.to_string(),
        prim::pipeline_prologue("KT", "load_stage(st, st)"),
        prim::mainloop_head(),
        r##"        const unsigned char* as = gemm_smem + (kt % STAGES) * STAGE_BYTES;
        const unsigned char* ws = as + BM * F4A_DATA;
        const unsigned char* ass = as + SCALE_OFF;
        const unsigned char* wss = ass + BM * F4A_SCALES;
#pragma unroll
        for (int ks = 0; ks < KS; ks++) {
            unsigned a[MI][4], sfa[MI];
#pragma unroll
            for (int i = 0; i < MI; i++) {
                int r = wm * TM + i * 16 + (lane & 15);
                ldsm_x4(a[i], as + f4a_chunk(r, ks * 2 + (lane >> 4)));
                sfa[i] = *(const unsigned*)(ass + (wm * TM + i * 16 + g + 8 * (lane & 1)) * F4A_SCALES + ks * 4);
            }
#pragma unroll
            for (int j = 0; j < NJ; j += 2) {
                unsigned b[4];
                int r = wn * TN + j * 8 + (lane & 7) + ((lane >> 4) << 3);
                ldsm_x4(b, ws + f4a_chunk(r, ks * 2 + ((lane >> 3) & 1)));
#pragma unroll
                for (int jj = 0; jj < 2; jj++) {
                    unsigned sfb = *(const unsigned*)(wss + (wn * TN + (j + jj) * 8 + g) * F4A_SCALES + ks * 4);
"##.to_string(),
        prim::mma_fp4_tile(),
        r##"                }
            }
        }
    }
    cp_async_wait<0>();
    float alpha = fp4_inv_global(wscales) / __ldg((const float*)wscales + 1);
"##.to_string(),
        prim::unroll_nest(4, &[("i", "MI"), ("j", "NJ"), ("e", "4")], false, "acc[i][j][e] *= alpha;"),
        r##"    gemm_epilogue_at<N, BM, BN, WM, WN, EPI, false>(acc, nullptr, out, out_hi, out_lo, tokens, m0, n0);
}

"##.to_string(),
    ]
    .concat()
}

pub fn tma_body() -> String {
    [
        r##"__device__ __forceinline__ void f4a_mbar_init(unsigned long long* b, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((unsigned)__cvta_generic_to_shared(b)), "r"(count) : "memory");
}

__device__ __forceinline__ void f4a_mbar_wait(unsigned long long* b, unsigned parity) {
    unsigned s = (unsigned)__cvta_generic_to_shared(b);
    unsigned done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(s), "r"(parity) : "memory");
    } while (!done);
}

__device__ __forceinline__ void f4a_mbar_arrive(unsigned long long* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"((unsigned)__cvta_generic_to_shared(b)) : "memory");
}

template <int REGS>
__device__ __forceinline__ void f4a_regs_dec() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(REGS));
}

template <int REGS>
__device__ __forceinline__ void f4a_regs_inc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGS));
}

template <int N, int BN>
__device__ __forceinline__ int2 f4a_tile_at(int pid, int num_m, int num_n) {
    constexpr int GROUP = (N + BN - 1) / BN >= RASTER_MIN_COLS ? RASTER_GROUP : 1;
    if (GROUP == 1) return make_int2(pid / num_n, pid % num_n);
    int per_group = GROUP * num_n;
    int first_m = pid / per_group * GROUP;
    int size = min(num_m - first_m, GROUP);
    int in_group = pid % per_group;
    return make_int2(first_m + in_group % size, in_group / size);
}

struct __align__(64) f4a_tmap {
    unsigned long long v[16];
};

constexpr int F4A_TMA_SCALES = 16;

__device__ __forceinline__ void f4a_expect_tx(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"((unsigned)__cvta_generic_to_shared(b)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void f4a_tma_load(void* dst, const f4a_tmap* map, int x, int y, unsigned long long* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"((unsigned long long)map), "r"(x), "r"(y),
                    "r"((unsigned)__cvta_generic_to_shared(b)) : "memory");
}

template <int N, int K, int BM, int BN, int WM, int WN, int STAGES, int EPI, int PRODUCER_REGS, int MMA_REGS>
__device__ __forceinline__ void gemm_f4a_tma(const f4a_tmap* xq_map, const f4a_tmap* xs_map, const f4a_tmap* w_map, const f4a_tmap* ws_map,
                                             const unsigned char* wscales, float* out, bf16_t* out_hi, bf16_t* out_lo, int tokens) {
    constexpr int BK = F4A_BK;
    constexpr int MMA_THREADS = WM * WN * 32;
    constexpr int TM = BM / WM;
    constexpr int TN = BN / WN;
    constexpr int MI = TM / 16;
    constexpr int NJ = TN / 8;
    constexpr int KS = BK / 64;
    constexpr int STAGE_BYTES = (BM + BN) * (F4A_DATA + F4A_TMA_SCALES);
    constexpr int SCALE_OFF = (BM + BN) * F4A_DATA;
    constexpr int KT = K / BK;
    static_assert(K % BK == 0, "K must be a multiple of 128");
    static_assert(NJ % 2 == 0, "B fragments come two n tiles per ldmatrix");
    static_assert(MMA_THREADS % 128 == 0, "register reallocation works on whole warpgroups");
    static_assert(STAGE_BYTES % 1024 == 0, "stages keep the 64 byte swizzle phase");
    extern __shared__ __align__(16) unsigned char gemm_smem_raw[];
    unsigned char* gemm_smem = gemm_smem_raw + ((1024 - ((unsigned)__cvta_generic_to_shared(gemm_smem_raw) & 1023)) & 1023);
    unsigned long long* full = (unsigned long long*)(gemm_smem + STAGES * STAGE_BYTES);
    unsigned long long* empty = full + STAGES;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; s++) {
            f4a_mbar_init(full + s, 1);
            f4a_mbar_init(empty + s, MMA_THREADS / 32);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    int num_n = (N + BN - 1) / BN;
    int num_m = (tokens + BM - 1) / BM;
    int tiles = num_m * num_n;
    int blocks = gridDim.x * gridDim.y;
    int first = blockIdx.y * gridDim.x + blockIdx.x;
    int buf = 0;
    unsigned phase = 0;
    if (threadIdx.x >= MMA_THREADS) {
        f4a_regs_dec<PRODUCER_REGS>();
        if (threadIdx.x == MMA_THREADS) {
            for (int pid = first; pid < tiles; pid += blocks) {
                int2 tile = f4a_tile_at<N, BN>(pid, num_m, num_n);
                int m0 = tile.x * BM;
                int n0 = tile.y * BN;
                for (int kt = 0; kt < KT; kt++) {
                    f4a_mbar_wait(empty + buf, phase ^ 1);
                    unsigned char* as = gemm_smem + buf * STAGE_BYTES;
                    unsigned char* ass = as + SCALE_OFF;
                    f4a_expect_tx(full + buf, STAGE_BYTES);
                    f4a_tma_load(as, xq_map, kt * F4A_DATA, m0, full + buf);
                    f4a_tma_load(as + BM * F4A_DATA, w_map, kt * F4A_DATA, n0, full + buf);
                    f4a_tma_load(ass, xs_map, (kt >> 1) * F4A_TMA_SCALES, m0, full + buf);
                    f4a_tma_load(ass + BM * F4A_TMA_SCALES, ws_map, (kt >> 1) * F4A_TMA_SCALES, n0, full + buf);
                    if (++buf == STAGES) {
                        buf = 0;
                        phase ^= 1;
                    }
                }
            }
        }
        return;
    }
    f4a_regs_inc<MMA_REGS>();
"##.to_string(),
        prim::thread_ids(false),
        r##"    float alpha = fp4_inv_global(wscales) / __ldg((const float*)wscales + 1);
    for (int pid = first; pid < tiles; pid += blocks) {
        int2 tile = f4a_tile_at<N, BN>(pid, num_m, num_n);
        int m0 = tile.x * BM;
        int n0 = tile.y * BN;
        float acc[MI][NJ][4];
"##.to_string(),
        prim::zero_frag("acc", ("i", "MI"), ("j", "NJ"), 8),
        r##"        for (int kt = 0; kt < KT; kt++) {
            f4a_mbar_wait(full + buf, phase);
            const unsigned char* as = gemm_smem + buf * STAGE_BYTES;
            const unsigned char* ws = as + BM * F4A_DATA;
            const unsigned char* ass = as + SCALE_OFF + (kt & 1) * F4A_SCALES;
            const unsigned char* wss = ass + BM * F4A_TMA_SCALES;
#pragma unroll
            for (int ks = 0; ks < KS; ks++) {
                unsigned a[MI][4], sfa[MI];
#pragma unroll
                for (int i = 0; i < MI; i++) {
                    int r = wm * TM + i * 16 + (lane & 15);
                    ldsm_x4(a[i], as + f4a_chunk(r, ks * 2 + (lane >> 4)));
                    sfa[i] = *(const unsigned*)(ass + (wm * TM + i * 16 + g + 8 * (lane & 1)) * F4A_TMA_SCALES + ks * 4);
                }
#pragma unroll
                for (int j = 0; j < NJ; j += 2) {
                    unsigned b[4];
                    int r = wn * TN + j * 8 + (lane & 7) + ((lane >> 4) << 3);
                    ldsm_x4(b, ws + f4a_chunk(r, ks * 2 + ((lane >> 3) & 1)));
#pragma unroll
                    for (int jj = 0; jj < 2; jj++) {
                        unsigned sfb = *(const unsigned*)(wss + (wn * TN + (j + jj) * 8 + g) * F4A_TMA_SCALES + ks * 4);
"##.to_string(),
        prim::unroll_nest(24, &[("i", "MI")], false, "mma_fp4(acc[i][j + jj], a[i], b[2 * jj], b[2 * jj + 1], sfa[i], sfb);"),
        r##"                    }
                }
            }
            __syncwarp();
            if (lane == 0) f4a_mbar_arrive(empty + buf);
            if (++buf == STAGES) {
                buf = 0;
                phase ^= 1;
            }
        }
"##.to_string(),
        prim::unroll_nest(8, &[("i", "MI"), ("j", "NJ"), ("e", "4")], false, "acc[i][j][e] *= alpha;"),
        r##"        gemm_epilogue_at<N, BM, BN, WM, WN, EPI, false>(acc, nullptr, out, out_hi, out_lo, tokens, m0, n0);
    }
}

"##.to_string(),
    ]
    .concat()
}
