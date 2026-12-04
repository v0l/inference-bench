use std::fmt::Write as _;

pub fn forceinline(ret: &str, name: &str, args: &str, body: &str) -> String {
    format!("__device__ __forceinline__ {ret} {name}({args}) {{\n{body}}}\n\n")
}

pub fn constexpr_ints(items: &[(&str, String)]) -> String {
    let mut s = String::new();
    for (n, v) in items {
        let _ = writeln!(s, "constexpr int {n} = {v};");
    }
    s
}

pub fn scalar_prelude() -> String {
    let mut s = String::from("typedef unsigned short bf16_t;\n\n");
    s += "__device__ __forceinline__ float bf(bf16_t v) { return __uint_as_float(((unsigned)v) << 16); }\n\n";
    s += &forceinline(
        "float",
        "activate",
        "float x, int kind",
        "    if (kind == 1) {\n        float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);\n        return 0.5f * x * (1.0f + tanhf(u));\n    }\n    if (kind == 2) {\n        return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));\n    }\n    return x;\n",
    );
    s += &forceinline("unsigned", "bf16_bits_rn", "float v", "    unsigned u = __float_as_uint(v);\n    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;\n");
    s += &forceinline("void", "split_bf16", "float v, unsigned& hi, unsigned& lo", "    hi = bf16_bits_rn(v);\n    lo = bf16_bits_rn(v - __uint_as_float(hi << 16));\n");
    s += &forceinline(
        "void",
        "split_store2",
        "bf16_t* hi, bf16_t* lo, size_t at, float a, float b",
        "    unsigned ha, la, hb, lb;\n    split_bf16(a, ha, la);\n    split_bf16(b, hb, lb);\n    *(unsigned*)(hi + at) = ha | (hb << 16);\n    *(unsigned*)(lo + at) = la | (lb << 16);\n",
    );
    s += &forceinline("unsigned", "f16_bits", "float v", "    unsigned short h;\n    asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(v));\n    return h;\n");
    s += &forceinline("float", "f16_float", "unsigned bits", "    float f;\n    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"((unsigned short)bits));\n    return f;\n");
    s += "__device__ __forceinline__ unsigned pack_f16_hi(float a, float b) { return f16_bits(a) | (f16_bits(b) << 16); }\n\n";
    s += &forceinline("unsigned", "pack_f16_lo", "float a, float b", "    return f16_bits(a - f16_float(f16_bits(a))) | (f16_bits(b - f16_float(f16_bits(b))) << 16);\n");
    s
}

pub fn store_act2(split: &str) -> String {
    format!(
        "\n{}",
        forceinline(
            "void",
            "store_act2",
            "bf16_t* hi, bf16_t* lo, size_t at, float a, float b",
            &format!("    if ({split}) {{\n        split_store2(hi, lo, at, a, b);\n    }} else {{\n        *(unsigned*)(hi + at) = pack_f16_hi(a, b);\n    }}\n"),
        )
    )
}

pub fn to_f16_kernel() -> String {
    "extern \"C\" __global__ void vis_to_f16(bf16_t* w, int n) {\n    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i < n) w[i] = (bf16_t)f16_bits(bf(w[i]));\n}\n\n".to_string()
}

pub fn row_moments(var: &str, row: &str, width: &str, threads: &str) -> String {
    format!(
        "    float {var} = 0.0f, {var}2 = 0.0f;
    for (int i = threadIdx.x; i < {width}; i += {threads}) {{
        float v = {row}[i];
        {var} += v;
        {var}2 += v * v;
    }}
"
    )
}

pub fn warp_pair(var: &str) -> String {
    format!(
        "    for (int o = 16; o > 0; o >>= 1) {{
        {var} += __shfl_xor_sync(0xffffffff, {var}, o);
        {var}2 += __shfl_xor_sync(0xffffffff, {var}2, o);
    }}
"
    )
}

pub fn lane_share(var: &str, red: &str) -> String {
    let mut s = String::from("    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;\n");
    s += &format!("    if (lane == 0) {{\n        {red}[0][warp] = {var};\n        {red}[1][warp] = {var}2;\n    }}\n");
    s += &format!(
        "    __syncthreads();\n    {var} = 0.0f;\n    {var}2 = 0.0f;\n    for (int i = 0; i < blockDim.x / 32; i++) {{\n        {var} += {red}[0][i];\n        {var}2 += {red}[1][i];\n    }}\n"
    );
    s
}

pub fn gather4(var: &str, table: &str, taps: &str, weights: &str, hidden: &str, threads: &str) -> String {
    format!(
        "    for (int d = threadIdx.x; d < {hidden}; d += {threads}) {{
        float {var} = 0.0f;
        for (int k = 0; k < 4; k++) {var} += {weights}[k] * {table}[(size_t){taps}[k] * {hidden} + d];
"
    )
}

pub fn tap_rotate(half: &str, quarter: &str, tap_true: &str, tap_false: &str) -> String {
    format!(
        "                    int i = d < {half} ? d : d - {half};
                    int fi = i < {quarter} ? i : i - {quarter};
                    float inv = exp2f(-(2.0f * fi / (float){half}) * log2f(theta));
                    float angle = (float)(i < {quarter} ? {tap_true} : {tap_false}) * inv;
                    float s, c;
                    sincosf(angle, &s, &c);
                    float other = d < {half} ? src[d + {half}] : src[d - {half}];
                    v = d < {half} ? v * c - other * s : v * c + other * s;
"
    )
}

pub fn head_rms_inv(var: &str, src: &str, width: &str, red: &str, out: &str, eps: &str) -> String {
    format!(
        "        float {var} = 0.0f;
        for (int d = threadIdx.x; d < {width}; d += blockDim.x) {var} += {src}[d] * {src}[d];
        float {out} = part < 2 ? rsqrtf(block_sum({var}, {red}) / {width} + {eps}) : 1.0f;
"
    )
}

pub fn table_rotate(src: &str, inv: &str, w: &str, cos: &str, sin: &str, row: &str, width: &str) -> String {
    format!(
        "                    float other = {src}[d ^ 1] * {inv} * {w}[d ^ 1];
                    v = v * {inv} * {w}[d];
                    float c = {cos}[(size_t){row} * {width} + d];
                    float s = {sin}[(size_t){row} * {width} + d];
                    v = (d & 1) ? v * c + other * s : v * c - other * s;
"
    )
}

pub fn layernorm_apply(row: &str, width: &str, threads: &str, mean: &str, inv: &str) -> String {
    format!(
        "    for (int i = threadIdx.x * 2; i < {width}; i += {threads} * 2) {{
        float a = ({row}[i] - {mean}) * {inv} * bf(w[i]) + bf(b[i]);
        float c = ({row}[i + 1] - {mean}) * {inv} * bf(w[i + 1]) + bf(b[i + 1]);
        store_act2(hi, lo, base + i, a, c);
    }}
"
    )
}

pub fn glu_rows(up: &str, inter: &str) -> String {
    format!(
        "    const float* row = {up} + (size_t)blockIdx.x * 2 * {inter};
    size_t base = (size_t)blockIdx.x * {inter};
    for (int i = threadIdx.x * 2; i < {inter}; i += blockDim.x * 2) {{
        float g0 = row[i], g1 = row[i + 1];
        float a = g0 / (1.0f + expf(-g0)) * row[{inter} + i];
        float c = g1 / (1.0f + expf(-g1)) * row[{inter} + i + 1];
        store_act2(hi, lo, base + i, a, c);
    }}
"
    )
}

pub fn unfold_cell(src: &str, dst: &str, ratio: &str) -> String {
    format!(
        "    int ow = (w + {ratio} - 1) / {ratio};
    int cell = blockIdx.x;
    int by = cell / ow, bx = cell % ow;
    int width = channels * {ratio} * {ratio};
    for (int i = threadIdx.x; i < width; i += blockDim.x) {{
        int c = i / ({ratio} * {ratio});
        int dy = (i / {ratio}) % {ratio}, dx = i % {ratio};
        int y = by * {ratio} + dy, x = bx * {ratio} + dx;
        bool inside = y < h && x < w;
        size_t from = ((size_t)y * w + x) * channels + c;
        {dst}_hi[(size_t)cell * width + i] = inside ? {src}_hi[from] : (bf16_t)0;
        {dst}_lo[(size_t)cell * width + i] = inside ? {src}_lo[from] : (bf16_t)0;
    }}
"
    )
}

pub fn pool_stats(var: &str, row: &str, width: &str, threads: &str, red: &str, mean: &str, inv: &str) -> String {
    format!(
        "            float {var} = 0.0f;
            for (int i = threadIdx.x; i < {width}; i += {threads}) {var} += {row}[i];
            float {mean} = block_sum({var}, {red}) / {width};
            float {var}2 = 0.0f;
            for (int i = threadIdx.x; i < {width}; i += {threads}) {{
                float d = {row}[i] - {mean};
                {var}2 += d * d;
            }}
            float {inv} = rsqrtf(block_sum({var}2, {red}) / {width} + eps);
"
    )
}

pub fn cp_async() -> String {
    let mut s = forceinline(
        "void",
        "cp_async16_zfill",
        "void* smem, const void* gmem, bool valid",
        "    unsigned s = (unsigned)__cvta_generic_to_shared(smem);\n    int n = valid ? 16 : 0;\n    asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16, %2;\" :: \"r\"(s), \"l\"(gmem), \"r\"(n));\n",
    );
    s += "__device__ __forceinline__ void cp_async_commit() { asm volatile(\"cp.async.commit_group;\"); }\n\n";
    s += "template <int PENDING>\n";
    s += &forceinline("void", "cp_async_wait", "", "    asm volatile(\"cp.async.wait_group %0;\" :: \"n\"(PENDING));\n");
    s
}

pub fn ldsm_x4(trans: bool) -> String {
    let (name, op) = if trans { ("ldsm_x4_t", "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16") } else { ("ldsm_x4", "ldmatrix.sync.aligned.m8n8.x4.shared.b16") };
    forceinline(
        "void",
        name,
        "unsigned* r, const void* p",
        &format!(
            "    unsigned s = (unsigned)__cvta_generic_to_shared(p);\n    asm volatile(\"{op} {{%0,%1,%2,%3}}, [%4];\"\n                 : \"=r\"(r[0]), \"=r\"(r[1]), \"=r\"(r[2]), \"=r\"(r[3]) : \"r\"(s));\n"
        ),
    )
}

pub fn mma(name: &str, elem: &str) -> String {
    forceinline(
        "void",
        name,
        "float* c, const unsigned* a, unsigned b0, unsigned b1",
        &format!(
            "#if __CUDA_ARCH__ >= 800\n    asm(\"mma.sync.aligned.m16n8k16.row.col.f32.{elem}.{elem}.f32 {{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}};\"\n        : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])\n        : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b0), \"r\"(b1));\n#endif\n"
        ),
    )
}

pub fn mma_f16_hi_lo() -> String {
    "__device__ __forceinline__ void mma_f16_hi_lo(float* c, const unsigned* ah, const unsigned* al, unsigned bh0, unsigned bh1,\n                                              unsigned bl0, unsigned bl1) {\n    mma_f16(c, al, bh0, bh1);\n    mma_f16(c, ah, bl0, bl1);\n    mma_f16(c, ah, bh0, bh1);\n}\n\n".to_string()
}

pub fn fast_exp2() -> String {
    forceinline("float", "fast_exp2", "float x", "    float y;\n    asm(\"ex2.approx.ftz.f32 %0, %1;\" : \"=f\"(y) : \"f\"(x));\n    return y;\n")
}

pub fn swz4() -> String {
    "__device__ __forceinline__ int swz4(int r, int c) { return r * 4 + (c ^ ((r >> 1) & 3)); }\n\n".to_string()
}

pub fn block_sum() -> String {
    format!(
        "\n{}",
        forceinline(
            "float",
            "block_sum",
            "float v, float* red",
            "    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);\n    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;\n    __syncthreads();\n    if (lane == 0) red[warp] = v;\n    __syncthreads();\n    float t = 0.0f;\n    for (int i = 0; i < blockDim.x / 32; i++) t += red[i];\n    return t;\n",
        )
    )
}

pub fn block_max() -> String {
    format!(
        "\n{}",
        forceinline(
            "float",
            "block_max",
            "float v, float* red",
            "    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));\n    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;\n    __syncthreads();\n    if (lane == 0) red[warp] = v;\n    __syncthreads();\n    float t = red[0];\n    for (int i = 1; i < blockDim.x / 32; i++) t = fmaxf(t, red[i]);\n    return t;\n",
        )
    )
}

pub fn row_dot(acc: &str, a: &str, b: &str, n: &str) -> String {
    format!("        float {acc} = 0.0f;\n        for (int d = 0; d < {n}; d++) {acc} += {a}[d] * {b}[d];\n")
}

pub fn fill(template: &str, slots: &[(&str, String)]) -> String {
    let mut out = template.to_string();
    for (k, v) in slots {
        out = out.replace(&format!("@{k}@"), v);
    }
    out
}

pub fn zero_tiles(indent: &str, name: &str, dims: &[&str]) -> String {
    let vars: &[&str] = if dims.len() == 3 {
        &["i", "j", "e"]
    } else if name == "s" {
        &["nb", "e"]
    } else {
        &["i", "e"]
    };
    let mut s = String::new();
    for (n, (v, d)) in vars.iter().zip(dims).enumerate() {
        let pad = if n == 0 { indent.to_string() } else { format!("{indent}    {}", "    ".repeat(n - 1)) };
        let _ = write!(s, "#pragma unroll\n{pad}for (int {v} = 0; {v} < {d}; {v}++)");
        s.push(if n + 1 < dims.len() { '\n' } else { ' ' });
    }
    let idx: String = vars.iter().map(|v| format!("[{v}]")).collect();
    let _ = writeln!(s, "{name}{idx} = 0.0f;");
    s
}

fn split_branch(indent: &str, load_lo: &str, accs: [&str; 2], a_hi: &str, a_lo: &str) -> String {
    let mut s = format!("{indent}if (ATT_SPLIT) {{\n{indent}    {load_lo}\n");
    for (n, acc) in accs.iter().enumerate() {
        let (b0, b1) = if n == 0 { (0, 1) } else { (2, 3) };
        s += &format!("{indent}    mma_f16_hi_lo({acc}, {a_hi}, {a_lo}, bh[{b0}], bh[{b1}], bl[{b0}], bl[{b1}]);\n");
    }
    s += &format!("{indent}}} else {{\n");
    for (n, acc) in accs.iter().enumerate() {
        let (b0, b1) = if n == 0 { (0, 1) } else { (2, 3) };
        s += &format!("{indent}    mma_f16({acc}, {a_hi}, bh[{b0}], bh[{b1}]);\n");
    }
    s + &format!("{indent}}}\n")
}

pub fn qk_scores() -> String {
    format!(
        "#pragma unroll
        for (int np = 0; np < SB / 2; np++)
#pragma unroll
            for (int kb = 0; kb < AT_KB; kb++) {{
                unsigned bh[4], bl[4];
                int kr = np * 16 + (lane >> 4) * 8 + (lane & 7);
                int at = kr * AT_STRIDE + kb * 16 + ((lane >> 3) & 1) * 8;
                ldsm_x4(bh, kh + at);
{branch}            }}
",
        branch = split_branch("                ", "ldsm_x4(bl, kl + at);", ["s[2 * np]", "s[2 * np + 1]"], "qh[kb]", "ql[kb]")
    )
}

pub fn pv_accumulate() -> String {
    format!(
        "#pragma unroll
            for (int np = 0; np < AT_NB / 2; np++) {{
                unsigned bh[4], bl[4];
                int kr = kb * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                int at = kr * AT_STRIDE + np * 16 + (lane >> 4) * 8;
                ldsm_x4_t(bh, vh + at);
{branch}            }}
",
        branch = split_branch("                ", "ldsm_x4_t(bl, vl + at);", ["o[2 * np]", "o[2 * np + 1]"], "ph", "pl")
    )
}

pub fn inv_l() -> String {
    ["0", "1"].iter().map(|i| format!("    float i{i} = l{i} > 0.0f ? 1.0f / l{i} : 0.0f;\n")).collect()
}

pub fn gemm_consts() -> String {
    let ints: Vec<(&str, String)> = vec![
        ("GM_BM", "128".into()),
        ("GM_BN", "128".into()),
        ("GM_BK", "32".into()),
        ("GM_CPR", "GM_BK / 8".into()),
        ("GM_PLANES", "GEMM_SPLIT ? 2 : 1".into()),
        ("GM_WM", "2".into()),
        ("GM_WN", "4".into()),
        ("GM_STAGES", "3".into()),
        ("GM_THREADS", "GM_WM * GM_WN * 32".into()),
        ("GM_TM", "GM_BM / GM_WM".into()),
        ("GM_TN", "GM_BN / GM_WN".into()),
        ("GM_MI", "GM_TM / 16".into()),
        ("GM_NJ", "GM_TN / 8".into()),
        ("GM_A_TILE", "GM_BM * GM_BK".into()),
        ("GM_A_BYTES", "GM_A_TILE * 2 * GM_PLANES".into()),
        ("GM_STAGE_BYTES", "GM_A_BYTES + GM_BN * GM_BK * 2".into()),
    ];
    constexpr_ints(&ints)
}

pub fn attention_consts(_precise: bool) -> String {
    let ints: Vec<(&str, String)> = vec![
        ("AT_STRIDE", "AT_HDP + 8".into()),
        ("AT_WARPS", "8".into()),
        ("AT_BQ", "16 * AT_WARPS".into()),
        ("AT_BK", "ATT_SPLIT ? 32 : 64".into()),
        ("AT_KB", "AT_HDP / 16".into()),
        ("AT_NB", "AT_HDP / 8".into()),
        ("AT_CHUNKS", "AT_HDP / 8".into()),
        ("AT_TILE", "AT_BK * AT_STRIDE".into()),
        ("AT_STAGE", "(ATT_SPLIT ? 4 : 2) * AT_TILE".into()),
    ];
    constexpr_ints(&ints)
}

fn tile_copy(count: &str, decl: &str, src: &str, dst: &str, valid: &str) -> String {
    format!(
        "#pragma unroll
        for (int i = 0; i < {count}; i++) {{
            int idx = tid + i * GM_THREADS;
{decl}            int k = kt * GM_BK + c * 8;
{src}            cp_async16_zfill({dst}, src, {valid});
        }}
"
    )
}

pub fn gemm_load_stage() -> String {
    let a = tile_copy(
        "(GM_PLANES * GM_BM * GM_CPR) / GM_THREADS",
        "            int p = idx / (GM_BM * GM_CPR);\n            int rem = idx % (GM_BM * GM_CPR);\n            int r = rem / GM_CPR;\n            int c = rem % GM_CPR;\n            int m = m0 + r;\n",
        "            const bf16_t* src = (p ? a_lo : a_hi) + (size_t)min(m, M - 1) * K + min(k, K - 8);\n",
        "base + p * GM_A_TILE * 2 + gswz(r, c) * 16",
        "m < M && k < K",
    );
    let w = tile_copy(
        "(GM_BN * GM_CPR) / GM_THREADS",
        "            int r = idx / GM_CPR;\n            int c = idx % GM_CPR;\n            int n = n0 + r;\n",
        "            const bf16_t* src = w + (size_t)min(n, N - 1) * K + min(k, K - 8);\n",
        "ws + gswz(r, c) * 16",
        "n < N && k < K",
    );
    format!("    auto load_stage = [&](int buf, int kt) {{\n        unsigned char* base = gm_smem + buf * GM_STAGE_BYTES;\n{a}        unsigned char* ws = base + GM_A_BYTES;\n{w}    }};\n")
}

pub fn gemm_mainloop() -> String {
    let weights = "            unsigned bw[GM_NJ][2];
#pragma unroll
            for (int jp = 0; jp < GM_NJ / 2; jp++) {
                unsigned r[4];
                int row = wn * GM_TN + jp * 16 + (lane >> 4) * 8 + (lane & 7);
                ldsm_x4(r, ws + gswz(row, ks * 2 + ((lane >> 3) & 1)) * 16);
                bw[2 * jp][0] = r[0];
                bw[2 * jp][1] = r[1];
                bw[2 * jp + 1][0] = r[2];
                bw[2 * jp + 1][1] = r[3];
            }
";
    let acts = "                unsigned ah[4], al[4];
                int row = wm * GM_TM + i * 16 + (lane & 15);
                int at = gswz(row, ks * 2 + (lane >> 4)) * 8;
                ldsm_x4(ah, &sa_hi[at]);
                if (GEMM_SPLIT) ldsm_x4(al, &sa_lo[at]);
#pragma unroll
                for (int j = 0; j < GM_NJ; j++) {
                    if (GEMM_SPLIT) {
                        mma_bf16(acc[i][j], al, bw[j][0], bw[j][1]);
                        mma_bf16(acc[i][j], ah, bw[j][0], bw[j][1]);
                    } else {
                        mma_f16(acc[i][j], ah, bw[j][0], bw[j][1]);
                    }
                }
";
    format!("#pragma unroll\n        for (int ks = 0; ks < GM_BK / 16; ks++) {{\n{weights}#pragma unroll\n            for (int i = 0; i < GM_MI; i++) {{\n{acts}            }}\n")
}
