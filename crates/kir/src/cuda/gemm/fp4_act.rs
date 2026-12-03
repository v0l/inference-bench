use super::prim;

pub fn body() -> String {
    [
        prim::mma_fp4("mma_fp4"),
        prim::e2m1x2("f32x2_to_e2m1x2"),
        r##"__device__ __forceinline__ unsigned f32_to_e4m3_bits(float v) {
    return f32x2_to_e4m3x2(v, 0.0f) & 0xffu;
}

"##
        .to_string(),
        prim::cp8_zfill("cp_async8_zfill"),
        r##"constexpr int F4A_BK = 128;
constexpr int F4A_DATA = F4A_BK / 2;
constexpr int F4A_SCALES = F4A_BK / FP4_GROUP;
constexpr int F4A_ROW = F4A_DATA + F4A_SCALES;

"##
        .to_string(),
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
"##
        .to_string(),
        prim::thread_ids(false),
        r##"    int2 tile = grouped_tile<N, BN>();
    int m0 = tile.x * BM;
    int n0 = tile.y * BN;
    float acc[MI][NJ][4];
"##
        .to_string(),
        prim::zero_frag("acc", ("i", "MI"), ("j", "NJ"), 4),
        r##"    int last_row = max(tokens - 1, 0);
    const unsigned char* wsc = wscales + FP4_HEADER;
    auto load_stage = [&](int buf, int kt) {
        unsigned char* as = gemm_smem + buf * STAGE_BYTES;
        unsigned char* ws = as + BM * F4A_DATA;
        unsigned char* ass = as + SCALE_OFF;
        unsigned char* wss = ass + BM * F4A_SCALES;
"##
        .to_string(),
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
"##
        .to_string(),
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
"##
        .to_string(),
        prim::mma_fp4_tile(),
        r##"                }
            }
        }
    }
    cp_async_wait<0>();
    float alpha = fp4_inv_global(wscales) / __ldg((const float*)wscales + 1);
"##
        .to_string(),
        prim::unroll_nest(4, &[("i", "MI"), ("j", "NJ"), ("e", "4")], false, "acc[i][j][e] *= alpha;"),
        r##"    gemm_epilogue_at<N, BM, BN, WM, WN, EPI, false>(acc, nullptr, out, out_hi, out_lo, tokens, m0, n0);
}

"##
        .to_string(),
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

constexpr int F4A_TMA_SCALES = 32;

template <int NJ>
__device__ __forceinline__ void f4a_quad_transpose(float (&v)[NJ], int t) {
    constexpr int P = NJ / 4;
#pragma unroll
    for (int b = 1; b < 4; b <<= 1) {
        bool upper = t & b;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            if (q & b) continue;
#pragma unroll
            for (int e = 0; e < P; e++) {
                float send = upper ? v[q * P + e] : v[(q | b) * P + e];
                float got = __shfl_xor_sync(0xffffffffu, send, b);
                if (upper) v[q * P + e] = got;
                else v[(q | b) * P + e] = got;
            }
        }
    }
}

template <int NJ>
__device__ __forceinline__ float f4a_run_at(const float (&v)[NJ], int j) {
    return v[(j & 3) * (NJ / 4) + j / 4];
}

template <int N, int BM, int BN, int WM, int WN, int EPI>
__device__ __forceinline__ void f4a_runs(float (&acc)[BM / WM / 16][BN / WN / 8][4], float* out, bf16_t* out_hi, bf16_t* out_lo, int tokens, int m0, int n0) {
    constexpr int TM = BM / WM;
    constexpr int TN = BN / WN;
    constexpr int MI = TM / 16;
    constexpr int NJ = TN / 8;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = warp / WN;
    int wn = warp % WN;
#pragma unroll
    for (int i = 0; i < MI; i++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int m = m0 + wm * TM + i * 16 + g + h * 8;
            if constexpr (EPI == EPI_ACT) {
                float v[NJ];
#pragma unroll
                for (int j = 0; j < NJ; j++) v[j] = gated_act(acc[i][j][h * 2], acc[i][j][h * 2 + 1]);
                f4a_quad_transpose<NJ>(v, t);
                unsigned hw[NJ / 2], lw[NJ / 2];
#pragma unroll
                for (int w = 0; w < NJ / 2; w++) {
                    unsigned h0, l0, h1, l1;
                    split_hi_lo(f4a_run_at<NJ>(v, 2 * w), h0, l0);
                    split_hi_lo(f4a_run_at<NJ>(v, 2 * w + 1), h1, l1);
                    hw[w] = h0 | (h1 << 16);
                    lw[w] = l0 | (l1 << 16);
                }
                int col = n0 / 2 + wn * (TN / 2) + t * NJ;
                if (m < tokens && col < N / 2) {
                    size_t at = (size_t)m * (N / 2) + col;
                    if constexpr (NJ == 8) {
                        *(uint4*)(out_hi + at) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
                        *(uint4*)(out_lo + at) = make_uint4(lw[0], lw[1], lw[2], lw[3]);
                    } else {
                        *(uint2*)(out_hi + at) = make_uint2(hw[0], hw[1]);
                        *(uint2*)(out_lo + at) = make_uint2(lw[0], lw[1]);
                    }
                }
            } else {
                float a[NJ], b[NJ];
#pragma unroll
                for (int j = 0; j < NJ; j++) {
                    a[j] = acc[i][j][h * 2];
                    b[j] = acc[i][j][h * 2 + 1];
                }
                f4a_quad_transpose<NJ>(a, t);
                f4a_quad_transpose<NJ>(b, t);
                int col = n0 + wn * TN + t * 2 * NJ;
                if (m < tokens && col < N) {
                    float4* o = (float4*)(out + (size_t)m * N + col);
                    float4 p[NJ / 2];
#pragma unroll
                    for (int c = 0; c < NJ / 2; c++) p[c] = EPI == EPI_RESIDUAL ? o[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                    for (int c = 0; c < NJ / 2; c++) {
                        float4 r = make_float4(f4a_run_at<NJ>(a, 2 * c), f4a_run_at<NJ>(b, 2 * c), f4a_run_at<NJ>(a, 2 * c + 1), f4a_run_at<NJ>(b, 2 * c + 1));
                        if constexpr (EPI == EPI_RESIDUAL) {
                            r.x += p[c].x;
                            r.y += p[c].y;
                            r.z += p[c].z;
                            r.w += p[c].w;
                        }
                        o[c] = r;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void f4a_expect_tx(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"((unsigned)__cvta_generic_to_shared(b)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void f4a_tma_load(void* dst, const f4a_tmap* map, int x, int y, unsigned long long* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"((unsigned long long)map), "r"(x), "r"(y),
                    "r"((unsigned)__cvta_generic_to_shared(b)) : "memory");
}

template <int N, int BM, int BN, int WM, int WN, int EPI>
__device__ __forceinline__ void f4a_store(float (&acc)[BM / WM / 16][BN / WN / 8][4], float* out, bf16_t* out_hi, bf16_t* out_lo, int tokens, int m0, int n0) {
    constexpr int NJ = BN / WN / 8;
    constexpr bool RUNS = (NJ == 4 || NJ == 8) && (EPI == EPI_ACT ? (N / 2) % NJ == 0 : (EPI == EPI_RESIDUAL || EPI == EPI_STORE) && N % (2 * NJ) == 0);
    if constexpr (RUNS) f4a_runs<N, BM, BN, WM, WN, EPI>(acc, out, out_hi, out_lo, tokens, m0, n0);
    else gemm_epilogue_at<N, BM, BN, WM, WN, EPI, false>(acc, nullptr, out, out_hi, out_lo, tokens, m0, n0);
}

template <int SBM, int BN, int CBM, int WM, int WN, int STAGES, int SCALE_SLOTS, int KT>
__device__ __forceinline__ void f4a_consume(float (&acc)[CBM / WM / 16][BN / WN / 8][4], const unsigned char* gemm_smem, const unsigned char* scale_smem,
                                            unsigned long long* full, unsigned long long* empty, unsigned long long* sfull, unsigned long long* sempty,
                                            int& buf, unsigned& phase, int& sbuf, unsigned& sphase, float alpha) {
    constexpr int TM = CBM / WM;
    constexpr int TN = BN / WN;
    constexpr int MI = TM / 16;
    constexpr int NJ = TN / 8;
    constexpr int KS = F4A_BK / 64;
    constexpr int STAGE_BYTES = (SBM + BN) * F4A_DATA;
    constexpr int SCALE_BYTES = (SBM + BN) * F4A_TMA_SCALES;
    constexpr int SPAN = F4A_TMA_SCALES / F4A_SCALES;
    static_assert(NJ % 2 == 0, "B fragments come two n tiles per ldmatrix");
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int g = lane >> 2;
    int wm = warp / WN;
    int wn = warp % WN;
"##
        .to_string(),
        prim::zero_frag("acc", ("i", "MI"), ("j", "NJ"), 4),
        r##"    for (int kt = 0; kt < KT; kt++) {
        if (kt % SPAN == 0) f4a_mbar_wait(sfull + sbuf, sphase);
        f4a_mbar_wait(full + buf, phase);
        const unsigned char* as = gemm_smem + buf * STAGE_BYTES;
        const unsigned char* ws = as + SBM * F4A_DATA;
        const unsigned char* ass = scale_smem + sbuf * SCALE_BYTES + (kt % SPAN) * F4A_SCALES;
        const unsigned char* wss = ass + SBM * F4A_TMA_SCALES;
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
"##
        .to_string(),
        prim::unroll_nest(20, &[("i", "MI")], false, "mma_fp4(acc[i][j + jj], a[i], b[2 * jj], b[2 * jj + 1], sfa[i], sfb);"),
        r##"                }
            }
        }
        __syncwarp();
        if (lane == 0) f4a_mbar_arrive(empty + buf);
        if (++buf == STAGES) {
            buf = 0;
            phase ^= 1;
        }
        if (kt % SPAN == SPAN - 1 || kt == KT - 1) {
            if (lane == 0) f4a_mbar_arrive(sempty + sbuf);
            if (++sbuf == SCALE_SLOTS) {
                sbuf = 0;
                sphase ^= 1;
            }
        }
    }
"##
        .to_string(),
        prim::unroll_nest(4, &[("i", "MI"), ("j", "NJ"), ("e", "4")], false, "acc[i][j][e] *= alpha;"),
        r##"}

__device__ __forceinline__ int2 f4a_item(int item, int whole, bool halves) {
    if (!halves || item < whole) return make_int2(item, -1);
    return make_int2(whole + (item - whole) / 2, (item - whole) & 1);
}

template <int N, int K, int BM, int BN, int WM, int WN, int STAGES, int EPI, int PRODUCER_REGS, int MMA_REGS, int SCALE_SLOTS>
__device__ __forceinline__ void gemm_f4a_tma(const f4a_tmap* xq_map, const f4a_tmap* xs_map, const f4a_tmap* w_map, const f4a_tmap* ws_map,
                                             const f4a_tmap* xqh_map, const f4a_tmap* xsh_map,
                                             const unsigned char* wscales, float* out, bf16_t* out_hi, bf16_t* out_lo, int tokens) {
    constexpr int BK = F4A_BK;
    constexpr int MMA_THREADS = WM * WN * 32;
    constexpr int HM = BM / 2;
    constexpr int STAGE_BYTES = (BM + BN) * F4A_DATA;
    constexpr int SCALE_BYTES = (BM + BN) * F4A_TMA_SCALES;
    constexpr int SPAN = F4A_TMA_SCALES / F4A_SCALES;
    constexpr int KT = K / BK;
    static_assert(K % BK == 0, "K must be a multiple of 128");
    static_assert(MMA_THREADS % 128 == 0, "register reallocation works on whole warpgroups");
    static_assert(STAGE_BYTES % 1024 == 0 && (HM * F4A_DATA) % 512 == 0, "stages and half tiles keep the 64 byte swizzle phase");
    static_assert(SCALE_SLOTS >= (STAGES + SPAN - 2) / SPAN + 1, "the scale ring covers every k tile in flight");
    extern __shared__ __align__(16) unsigned char gemm_smem_raw[];
    unsigned char* gemm_smem = gemm_smem_raw + ((1024 - ((unsigned)__cvta_generic_to_shared(gemm_smem_raw) & 1023)) & 1023);
    unsigned char* scale_smem = gemm_smem + STAGES * STAGE_BYTES;
    unsigned long long* full = (unsigned long long*)(scale_smem + SCALE_SLOTS * SCALE_BYTES);
    unsigned long long* empty = full + STAGES;
    unsigned long long* sfull = empty + STAGES;
    unsigned long long* sempty = sfull + SCALE_SLOTS;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; s++) {
            f4a_mbar_init(full + s, 1);
            f4a_mbar_init(empty + s, MMA_THREADS / 32);
        }
#pragma unroll
        for (int s = 0; s < SCALE_SLOTS; s++) {
            f4a_mbar_init(sfull + s, 1);
            f4a_mbar_init(sempty + s, MMA_THREADS / 32);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int num_n = (N + BN - 1) / BN;
    const int num_m = (tokens + BM - 1) / BM;
    const int tiles = num_m * num_n;
    const int blocks = gridDim.x;
    const int whole = tiles / blocks * blocks;
    const bool halves = whole > 0 && whole < tiles && 2 * (tiles - whole) <= blocks;
    const int items = halves ? 2 * tiles - whole : tiles;
    int buf = 0, sbuf = 0;
    unsigned phase = 0, sphase = 0;
    if (threadIdx.x >= MMA_THREADS) {
        f4a_regs_dec<PRODUCER_REGS>();
        if (threadIdx.x == MMA_THREADS) {
            for (int item = blockIdx.x; item < items; item += blocks) {
                const int2 at = f4a_item(item, whole, halves);
                const bool half = at.y >= 0;
                const f4a_tmap* aq = half ? xqh_map : xq_map;
                const f4a_tmap* as_map = half ? xsh_map : xs_map;
                const unsigned data_bytes = half ? (HM + BN) * F4A_DATA : STAGE_BYTES;
                const unsigned scale_bytes = half ? (HM + BN) * F4A_TMA_SCALES : SCALE_BYTES;
                int2 tile = f4a_tile_at<N, BN>(at.x, num_m, num_n);
                int m0 = tile.x * BM + (half ? at.y * HM : 0);
                int n0 = tile.y * BN;
                for (int kt = 0; kt < KT; kt++) {
                    if (kt % SPAN == 0) {
                        f4a_mbar_wait(sempty + sbuf, sphase ^ 1);
                        unsigned char* ss = scale_smem + sbuf * SCALE_BYTES;
                        f4a_expect_tx(sfull + sbuf, scale_bytes);
                        f4a_tma_load(ss, as_map, kt / SPAN * F4A_TMA_SCALES, m0, sfull + sbuf);
                        f4a_tma_load(ss + BM * F4A_TMA_SCALES, ws_map, kt / SPAN * F4A_TMA_SCALES, n0, sfull + sbuf);
                        if (++sbuf == SCALE_SLOTS) {
                            sbuf = 0;
                            sphase ^= 1;
                        }
                    }
                    f4a_mbar_wait(empty + buf, phase ^ 1);
                    unsigned char* as = gemm_smem + buf * STAGE_BYTES;
                    f4a_expect_tx(full + buf, data_bytes);
                    f4a_tma_load(as, aq, kt * F4A_DATA, m0, full + buf);
                    f4a_tma_load(as + BM * F4A_DATA, w_map, kt * F4A_DATA, n0, full + buf);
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
    const float alpha = fp4_inv_global(wscales) / __ldg((const float*)wscales + 1);
    for (int item = blockIdx.x; item < items; item += blocks) {
        const int2 at = f4a_item(item, whole, halves);
        int2 tile = f4a_tile_at<N, BN>(at.x, num_m, num_n);
        if (at.y < 0) {
            float acc[BM / WM / 16][BN / WN / 8][4];
            f4a_consume<BM, BN, BM, WM, WN, STAGES, SCALE_SLOTS, KT>(acc, gemm_smem, scale_smem, full, empty, sfull, sempty, buf, phase, sbuf, sphase, alpha);
            f4a_store<N, BM, BN, WM, WN, EPI>(acc, out, out_hi, out_lo, tokens, tile.x * BM, tile.y * BN);
        } else {
            float acc[HM / WM / 16][BN / WN / 8][4];
            f4a_consume<BM, BN, HM, WM, WN, STAGES, SCALE_SLOTS, KT>(acc, gemm_smem, scale_smem, full, empty, sfull, sempty, buf, phase, sbuf, sphase, alpha);
            f4a_store<N, HM, BN, WM, WN, EPI>(acc, out, out_hi, out_lo, tokens, tile.x * BM + at.y * HM, tile.y * BN);
        }
    }
}

"##
        .to_string(),
    ]
    .concat()
}
