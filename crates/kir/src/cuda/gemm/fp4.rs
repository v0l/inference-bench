use super::prim;

fn fp4_rows_dot_body() -> String {
    [
        r##"    constexpr int KG = K / FP4_GROUP;
    const unsigned char* wb = (const unsigned char*)w;
    const unsigned char* sb = scales + FP4_HEADER;
    float acc[ROWS];
"##
        .to_string(),
        prim::unroll_nest(4, &[("r", "ROWS")], false, "acc[r] = 0.0f;"),
        r##"    for (int g0 = 0; g0 < KG; g0 += 32 * U) {
        uint2 q[ROWS][U];
        unsigned char sc[ROWS][U];
"##
        .to_string(),
        prim::unroll_nest(
            8,
            &[("r", "ROWS"), ("u", "U")],
            true,
            r##"int g = g0 + u * 32 + lane;
if (g < KG) {
    size_t row = (size_t)(row0 + r * stride);
    q[r][u] = load_stream8(wb + row * (K / 2) + (size_t)g * 8);
    sc[r][u] = __ldg(sb + row * KG + g);
} else {
    q[r][u] = make_uint2(0, 0);
    sc[r][u] = 0;
}
"##,
        ),
        r##"#pragma unroll
        for (int u = 0; u < U; u++) {
            int g = g0 + u * 32 + lane;
            if (g >= KG) break;
            float xv[16];
"##
        .to_string(),
        prim::unroll_nest(12, &[("i", "16")], false, "xv[i] = xt[i * KG + g];"),
        prim::unroll_nest(
            12,
            &[("r", "ROWS")],
            true,
            r##"float part = 0.0f;
#pragma unroll
for (int i = 0; i < 8; i++) {
    unsigned byte = ((i < 4 ? q[r][u].x : q[r][u].y) >> (8 * (i & 3))) & 0xffu;
    part += e2m1_to_f32(byte & 15u) * xv[2 * i];
    part += e2m1_to_f32(byte >> 4) * xv[2 * i + 1];
}
acc[r] += part * e4m3_to_f32(sc[r][u]);
"##,
        ),
        r##"        }
    }
    float inv = fp4_inv_global(scales);
"##
        .to_string(),
        prim::unroll_nest(4, &[("r", "ROWS")], false, "result[r] = warp_sum(acc[r]) * inv;"),
    ]
    .concat()
}

fn fp4_down_body() -> String {
    r##"    constexpr int KG = K / FP4_GROUP;
    constexpr int CH = K / FP4_CHUNK;
    constexpr int CPT = (CH + FP4_DOWN_TEAM_MAX - 1) / FP4_DOWN_TEAM_MAX;
    constexpr int T = ((CH + CPT - 1) / CPT + 31) / 32 * 32;
    constexpr int W = T / 32;
    __shared__ float red[TEAMS][STEPS][W];
    int team = threadIdx.x / T, t = threadIdx.x % T, warp = t >> 5, lane = threadIdx.x & 31;
    int stride = gridDim.x * TEAMS;
    int first = blockIdx.x * TEAMS;
    int row = first + team;
    uint4 q[CPT];
    unsigned sc[CPT];
    float xv[CPT][32];
#pragma unroll
    for (int j = 0; j < CPT; j++) {
        int c = t + j * T;
        fp4_chunk<K>(w, s, row, c, c < CH && row < N, q[j], sc[j]);
    }
#pragma unroll
    for (int j = 0; j < CPT; j++) {
        int c = t + j * T;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            float2 v = c < CH ? *(const float2*)(xt + i * KG + 2 * c) : make_float2(0.0f, 0.0f);
            xv[j][2 * i] = v.x;
            xv[j][2 * i + 1] = v.y;
        }
    }
    float inv = fp4_inv_global(s);
#pragma unroll 1
    for (int step = 0; step < STEPS; step++) {
        int next = row + stride;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < CPT; j++) {
            int c = t + j * T;
            uint4 cq = q[j];
            unsigned cs = sc[j];
            fp4_chunk<K>(w, s, next, c, c < CH && next < N, q[j], sc[j]);
            acc += fp4_chunk_dot(cq, cs, xv[j]);
        }
        acc = warp_sum(acc);
        if (lane == 0) red[team][step][warp] = acc;
        row = next;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < TEAMS * STEPS; i += blockDim.x) {
        int r = first + i / STEPS + i % STEPS * stride;
        if (r >= N) continue;
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < W; k++) v += red[i / STEPS][i % STEPS][k];
        out[r] += v * inv;
    }
    for (int r0 = first + STEPS * stride; r0 < N; r0 += stride) {
        int next = row + stride;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < CPT; j++) {
            int c = t + j * T;
            uint4 cq = q[j];
            unsigned cs = sc[j];
            fp4_chunk<K>(w, s, next, c, c < CH && next < N, q[j], sc[j]);
            acc += fp4_chunk_dot(cq, cs, xv[j]);
        }
        acc = warp_sum(acc);
        __syncthreads();
        if (lane == 0) red[team][0][warp] = acc;
        __syncthreads();
        if (t == 0 && row < N) {
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < W; k++) v += red[team][0][k];
            out[row] += v * inv;
        }
        row = next;
    }
"##
    .to_string()
}

const FP4_CHUNK_DOT: &str = r##"    float pa = 0.0f, pb = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        unsigned ba = ((k < 4 ? q.x : q.y) >> (8 * (k & 3))) & 0xffu;
        unsigned bb = ((k < 4 ? q.z : q.w) >> (8 * (k & 3))) & 0xffu;
        pa += e2m1_to_f32(ba & 15u) * xv[4 * k];
        pa += e2m1_to_f32(ba >> 4) * xv[4 * k + 2];
        pb += e2m1_to_f32(bb & 15u) * xv[4 * k + 1];
        pb += e2m1_to_f32(bb >> 4) * xv[4 * k + 3];
    }
    return pa * e4m3_to_f32(sc & 0xffu) + pb * e4m3_to_f32(sc >> 8);
"##;

const FP4_CHUNK_LOAD: &str = r##"    q = ok ? load_stream((const unsigned char*)w + (size_t)row * (K / 2) + (size_t)c * 16) : make_uint4(0, 0, 0, 0);
    sc = ok ? (unsigned)__ldg((const unsigned short*)(s + FP4_HEADER + (size_t)row * (K / FP4_GROUP) + (size_t)c * 2)) : 0u;
"##;

pub fn body() -> String {
    [
        [("FP4_GROUP", "16"), ("FP4_HEADER", "16"), ("FP4_GEMV_THREADS", "512")].iter().map(|(n, v)| prim::constexpr_int(n, v)).collect::<String>() + "\n",
        [("FP4_CHUNK", crate::gemm::FP4_CHUNK.to_string()), ("FP4_DOWN_TEAM_MAX", crate::gemm::FP4_DOWN_TEAM_MAX.to_string())].iter().map(|(n, v)| prim::constexpr_int(n, v)).collect::<String>()
            + "\n",
        prim::device("float", "fp4_inv_global", "const unsigned char* scales", "    return __ldg((const float*)scales);\n"),
        r##""##.to_string(),
        prim::e2m1_to_f32("e2m1_to_f32"),
        prim::device("int", "fp4_t", "int k, int kg", "    return (k & (FP4_GROUP - 1)) * kg + (k >> 4);\n"),
        prim::device_t(
            "int K, int ROWS, int U",
            "void",
            "fp4_rows_dot",
            "const void* w, const unsigned char* scales, int row0, int stride, const float* xt, int lane, float* result",
            &fp4_rows_dot_body(),
        ),
        prim::device("float", "fp4_chunk_dot", "uint4 q, unsigned sc, const float* xv", FP4_CHUNK_DOT),
        prim::device_t("int K", "void", "fp4_chunk", "const void* w, const unsigned char* s, int row, int c, bool ok, uint4& q, unsigned& sc", FP4_CHUNK_LOAD),
        prim::device_t("int N, int K, int TEAMS, int STEPS", "void", "fp4_down", "const void* w, const unsigned char* s, const float* xt, float* out", &fp4_down_body()),
        prim::device(
            "void",
            "cp_async4",
            "void* smem, const void* gmem",
            "    unsigned s = (unsigned)__cvta_generic_to_shared(smem);\n    asm volatile(\"cp.async.ca.shared.global [%0], [%1], 4;\" :: \"r\"(s), \"l\"(gmem));\n",
        ),
        prim::device(
            "unsigned",
            "fp4_pair_bf16",
            "unsigned byte, float scale",
            &format!(
                "{}{}    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);\n",
                "    float lo = e2m1_to_f32(byte & 15u) * scale;\n", "    float hi = e2m1_to_f32(byte >> 4) * scale;\n"
            ),
        ),
        [("F4W_BK", "64"), ("F4W_ROW", "48")].iter().map(|(n, v)| prim::constexpr_int(n, v)).collect::<String>() + "\n",
        prim::dec_struct_open("DecFp4"),
        prim::static_const("int", "ACC", "ACC_DIRECT"),
        prim::static_const("bool", "LDSM", "false"),
        prim::static_const("int", "WARPS", "FP4_GEMV_THREADS / 32"),
        prim::static_const_t("int BK", "int", "wrow", "F4W_ROW"),
        prim::static_const_t("int BK", "int", "w_chunks", "3"),
        r##"    template <int W> static __device__ __forceinline__ int x_at(int i) { return fp4_t(i, W / FP4_GROUP); }
    template <int K, int ROWS>
    static __device__ __forceinline__ void rows(const void* w, const void* s, int row0, int stride, const float* x, int lane, float* out) {
"##
        .to_string(),
        format!("        {}\n", prim::cp_async_call("fp4_rows_dot<K, ROWS, 4 / ROWS>", &["w", "(const unsigned char*)s", "row0", "stride", "x", "lane", "out"])),
        r##"    }
    template <int K, int BK, int CPR, int WROW>
    static __device__ __forceinline__ void load(unsigned char* ws, const void* w, const void* s, int r, int n, int kt, int ck) {
        static_assert(BK == F4W_BK, "nvfp4 tiles are 64 wide");
"##
        .to_string(),
        prim::split_copy(
            "ck < 2",
            &prim::cp_async_call("cp_async16", &["ws + r * F4W_ROW + ck * 16", "(const unsigned char*)w + (size_t)n * (K / 2) + kt * (BK / 2) + ck * 16"]),
            &prim::cp_async_call("cp_async4", &["ws + r * F4W_ROW + 32", "(const unsigned char*)s + FP4_HEADER + (size_t)n * (K / FP4_GROUP) + kt * (BK / FP4_GROUP)"]),
        )
        .lines()
        .map(|l| format!("        {l}\n"))
        .collect::<String>(),
        r##"    }
    static __device__ __forceinline__ void frag(unsigned* bw, const unsigned char* p, int ks, int t) {
        float sc = e4m3_to_f32(p[32 + ks]);
"##
        .to_string(),
        ["ks * 8 + t", "ks * 8 + 4 + t"].iter().enumerate().map(|(i, e)| format!("        bw[{i}] = fp4_pair_bf16(p[{e}], sc);\n")).collect::<String>(),
        r##"    }
    template <int MI, int NJ> static __device__ __forceinline__ void finish(float (&acc)[MI][NJ][4], const void* s) {
        float inv = fp4_inv_global((const unsigned char*)s);
"##
        .to_string(),
        prim::unroll_nest(8, &[("i", "MI"), ("j", "NJ"), ("e", "4")], false, "acc[i][j][e] *= inv;"),
        r##"    }
};

__device__ __forceinline__ void load_normed_t(const float* x, const float* nw, float* xt) {
    load_normed<DecFp4>(x, nw, xt);
}
"##
        .to_string(),
    ]
    .concat()
}
