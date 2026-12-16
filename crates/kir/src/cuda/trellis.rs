use super::gemm::prim::device;
use crate::trellis::{CONSTANTS, Codebook, HADAMARD_BLOCK, HEADER_HALVES, STATE_BITS, TILE, TrellisLinear};

const OUT_TILES: usize = HADAMARD_BLOCK / TILE;
const LANE_VALUES: usize = 8;

fn f16_ops() -> String {
    let mut out = device("float", "tr_h2f", "unsigned short h", "    float r;\n    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(r) : \"h\"(h));\n    return r;\n");
    out.push_str(&device(
        "unsigned short",
        "tr_hfma",
        "unsigned short a, unsigned short b, unsigned short c",
        "    unsigned short r;\n    asm(\"fma.rn.f16 %0, %1, %2, %3;\" : \"=h\"(r) : \"h\"(a), \"h\"(b), \"h\"(c));\n    return r;\n",
    ));
    out.push_str(&device("unsigned short", "tr_hadd", "unsigned short a, unsigned short b", "    unsigned short r;\n    asm(\"add.rn.f16 %0, %1, %2;\" : \"=h\"(r) : \"h\"(a), \"h\"(b));\n    return r;\n"));
    out
}

fn codebook_case(c: Codebook) -> String {
    let k = &CONSTANTS;
    let pair = |m: &str| format!("        unsigned m = {m};\n        m = (m & {:#x}u) ^ {:#x}u;\n        return tr_hadd((unsigned short)(m & 0xffffu), (unsigned short)(m >> 16));\n", k.half_mask, k.half_xor);
    let body = match c {
        Codebook::ThreeInst => pair(&format!("x * {}u + {}u", k.three_inst_mul, k.three_inst_add)),
        Codebook::Mcg => pair(&format!("x * {:#x}u", k.mcg_mul)),
        Codebook::Mul1 => format!(
            "        unsigned m = x * {:#x}u;\n        unsigned s = (m & 255u) + ((m >> 8) & 255u) + ((m >> 16) & 255u) + (m >> 24);\n        return tr_hfma((unsigned short)({:#x}u + s), (unsigned short){:#x}u, (unsigned short){:#x}u);\n",
            k.mul1_mul, k.mul1_bias, k.mul1_scale, k.mul1_offset
        ),
    };
    format!("    if (cb == {}) {{\n{body}    }}\n", c.id())
}

fn decode() -> String {
    let cases: String = crate::trellis::ALL.iter().map(|c| codebook_case(*c)).collect();
    device("unsigned short", "tr_value", "unsigned x, int cb", &format!("{cases}    return 0;\n"))
}

fn state() -> String {
    device(
        "unsigned",
        "tr_state",
        "const unsigned short* tile, int bits, int i",
        &format!(
            r#"    int total = {values} * bits;
    int start = ((i + 1) * bits + total - {state}) % total;
    int w = start >> 5;
    int words = total >> 5;
    int w1 = (w + 1) % words;
    unsigned a = (unsigned)tile[2 * w] | ((unsigned)tile[2 * w + 1] << 16);
    unsigned b = (unsigned)tile[2 * w1] | ((unsigned)tile[2 * w1 + 1] << 16);
    unsigned long long merged = ((unsigned long long)a << 32) | b;
    return (unsigned)(merged >> (64 - {state} - (start & 31))) & 0xffffu;
"#,
            values = crate::trellis::TILE_VALUES,
            state = STATE_BITS,
        ),
    )
}

fn hadamard() -> String {
    device(
        "void",
        "tr_hadamard",
        "float* v, int len",
        &format!(
            r#"    const int half = {block} / 2;
    for (int h = 1; h < {block}; h <<= 1) {{
        for (int p = threadIdx.x; p < len / 2; p += blockDim.x) {{
            int base = p / half * {block};
            int within = p % half;
            int j = base + within / h * 2 * h + within % h;
            float a = v[j], b = v[j + h];
            v[j] = a + b;
            v[j + h] = a - b;
        }}
        __syncthreads();
    }}
    const float scale = rsqrtf((float){block});
    for (int i = threadIdx.x; i < len; i += blockDim.x) v[i] *= scale;
    __syncthreads();
"#,
            block = HADAMARD_BLOCK
        ),
    )
}

fn block() -> String {
    device(
        "void",
        "tr_block",
        "const unsigned char* tiles, const unsigned short* slot, const float* x, int K, int N, int nb, float* xs, float* part, float* ob",
        &format!(
            r#"    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int head = slot[0];
    int bits = head & 255;
    int cb = head >> 8;
    const unsigned short* suh = slot + {header};
    const unsigned short* svh = suh + K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i] * tr_h2f(suh[i]);
    __syncthreads();
    tr_hadamard(xs, K);
    int words = {values} * bits / 16;
    int tiles_n = N / {tile};
    float acc[{out_tiles}][2];
#pragma unroll
    for (int t = 0; t < {out_tiles}; t++) acc[t][0] = acc[t][1] = 0.0f;
    int r0 = (lane & 3) * 2;
    const int rows[4] = {{0, 1, 8, 9}};
    for (int tk = warp; tk < K / {tile}; tk += warps) {{
        const float* xr = xs + tk * {tile} + r0;
#pragma unroll
        for (int t = 0; t < {out_tiles}; t++) {{
            const unsigned short* tile = (const unsigned short*)tiles + ((size_t)tk * tiles_n + nb * {out_tiles} + t) * words;
#pragma unroll
            for (int j = 0; j < {lane_values}; j++) {{
                float v = tr_h2f(tr_value(tr_state(tile, bits, lane * {lane_values} + j), cb));
                acc[t][j / 4] += xr[rows[j & 3]] * v;
            }}
        }}
    }}
#pragma unroll
    for (int t = 0; t < {out_tiles}; t++) {{
#pragma unroll
        for (int c = 0; c < 2; c++) {{
            float v = acc[t][c];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if ((lane & 3) == 0) part[warp * {block} + t * {tile} + (lane >> 2) + c * 8] = v;
        }}
    }}
    __syncthreads();
    for (int c = threadIdx.x; c < {block}; c += blockDim.x) {{
        float v = 0.0f;
        for (int w = 0; w < warps; w++) v += part[w * {block} + c];
        ob[c] = v;
    }}
    __syncthreads();
    tr_hadamard(ob, {block});
    for (int c = threadIdx.x; c < {block}; c += blockDim.x) ob[c] *= tr_h2f(svh[nb * {block} + c]);
    __syncthreads();
"#,
            header = HEADER_HALVES,
            values = crate::trellis::TILE_VALUES,
            tile = TILE,
            out_tiles = OUT_TILES,
            lane_values = LANE_VALUES,
            block = HADAMARD_BLOCK,
        ),
    )
}

pub fn prims() -> String {
    let mut out = f16_ops();
    out.push_str(&decode());
    out.push_str(&state());
    out.push_str(&hadamard());
    out.push_str(&block());
    out
}

fn linear_kernel(k: &TrellisLinear) -> String {
    format!(
        r#"extern "C" __global__ void __launch_bounds__({threads}) {name}(const unsigned char* tiles, const unsigned short* slot, const float* x, float* y, int K, int N) {{
    extern __shared__ float sm[];
    float* xs = sm;
    float* part = xs + K;
    float* ob = part + (blockDim.x >> 5) * {block};
    int nb = blockIdx.x;
    int row = blockIdx.y;
    tr_block(tiles, slot, x + (size_t)row * K, K, N, nb, xs, part, ob);
    for (int c = threadIdx.x; c < {block}; c += blockDim.x) y[(size_t)row * N + nb * {block} + c] = ob[c];
}}

extern "C" __global__ void __launch_bounds__({threads}) {inner}(const unsigned char* tiles, const unsigned short* slot, unsigned short* out, int N) {{
    int head = slot[0];
    int bits = head & 255;
    int cb = head >> 8;
    int words = {values} * bits / 16;
    int tiles_n = N / {tile};
    int tk = blockIdx.y, tn = blockIdx.x;
    const unsigned short* tile = (const unsigned short*)tiles + ((size_t)tk * tiles_n + tn) * words;
    for (int i = threadIdx.x; i < {values}; i += blockDim.x) {{
        int lane = i / {lane_values}, j = i % {lane_values};
        int r = (lane & 3) * 2 + ((j & 3) == 0 ? 0 : (j & 3) == 1 ? 1 : (j & 3) == 2 ? 8 : 9);
        int c = (lane >> 2) + (j < 4 ? 0 : 8);
        out[((size_t)tk * {tile} + r) * N + tn * {tile} + c] = tr_value(tr_state(tile, bits, i), cb);
    }}
}}

"#,
        threads = k.threads,
        name = crate::trellis::LINEAR_KERNEL,
        inner = INNER_KERNEL,
        block = HADAMARD_BLOCK,
        values = crate::trellis::TILE_VALUES,
        tile = TILE,
        lane_values = LANE_VALUES,
    )
}

pub const INNER_KERNEL: &str = "trellis_inner";

pub fn emit_trellis_linear(k: &TrellisLinear) -> Result<crate::KirSource, String> {
    k.validate()?;
    let mut out = prims();
    out.push_str(&linear_kernel(k));
    Ok(crate::KirSource::emitted(out))
}

fn shared_rows() -> String {
    device(
        "void",
        "tr_shared_block",
        "const unsigned short* w, const float* x, int K, int nb, float* ob",
        &format!(
            r#"    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    for (int c = warp; c < {block}; c += warps) {{
        const unsigned short* wr = w + (size_t)(nb * {block} + c) * K;
        float acc = 0.0f;
        for (int i = lane; i < K; i += 32) acc += __uint_as_float((unsigned)wr[i] << 16) * x[i];
        acc = warp_sum(acc);
        if (lane == 0) ob[c] = acc;
    }}
    __syncthreads();
"#,
            block = HADAMARD_BLOCK
        ),
    )
}

const TR_TABLE_RESOLVE: &str = "    int eid = expert;\n    expert = tbl[expert];\n    if (expert == 0) return;\n    expert -= 1;\n";

fn by_id(body: String, table: bool) -> String {
    if table {
        body.replace("eb[(size_t)expert", "eb[(size_t)eid").replace("eb[((size_t)expert", "eb[((size_t)eid").replace("db[(size_t)expert", "db[(size_t)eid")
    } else {
        body
    }
}

fn up_impl(name: &str, table: bool, gather: bool) -> String {
    let (extra, resolve) = if table { (", const int* tbl", TR_TABLE_RESOLVE) } else { ("", "") };
    let head = if gather { "    int expert = MOE_LOCAL + tbl[MOE_LOCAL];\n" } else { "    int expert = idx[pair];\n" };
    format!(
        "extern \"C\" __global__ void __launch_bounds__({threads}) {name}(const unsigned char* gw, const unsigned short* gs, const unsigned short* gsh, const unsigned char* uw, const unsigned short* us, const unsigned short* ush,\n                                                                                     const float* eb, const float* xn, const int* idx, float* act{extra}) {{\n{body}}}\n\n",
        threads = crate::moe::EXPERT_THREADS,
        body = by_id(
            format!(
                r#"    extern __shared__ float sm[];
    int pair = blockIdx.x;
    int nb = blockIdx.y;
{head}    if (expert < 0) return;
{resolve}    int t = MOE_INPUT_SCALED ? pair : pair / MOE_PAIRS;
    const float* x = xn + (size_t)t * MOE_WIDTH;
    float* xs = sm;
    float* part = xs + MOE_WIDTH;
    float* og = part + (blockDim.x >> 5) * {block};
    float* ou = og + {block};
    if (expert >= MOE_LOCAL) {{
        size_t at = (size_t)(expert - MOE_LOCAL) * MOE_INTER * MOE_WIDTH;
        if (!MOE_MAPPED) tr_shared_block(gsh + at, x, MOE_WIDTH, nb, og);
        tr_shared_block(ush + at, x, MOE_WIDTH, nb, ou);
    }} else {{
        size_t slot = (size_t)expert * ({header} + MOE_WIDTH + MOE_INTER);
        if (!MOE_MAPPED) tr_block(gw + expert * tr_tile_bytes(gs + slot, MOE_WIDTH, MOE_INTER), gs + slot, x, MOE_WIDTH, MOE_INTER, nb, xs, part, og);
        tr_block(uw + expert * tr_tile_bytes(us + slot, MOE_WIDTH, MOE_INTER), us + slot, x, MOE_WIDTH, MOE_INTER, nb, xs, part, ou);
    }}
    for (int c = threadIdx.x; c < {block}; c += blockDim.x) {{
        int row = nb * {block} + c;
        float g = og[c], u = ou[c];
        if (MOE_EBIAS) {{
            g += eb[(size_t)expert * 2 * MOE_INTER + row];
            u += eb[((size_t)expert * 2 + 1) * MOE_INTER + row];
        }}
        act[(size_t)pair * MOE_INTER + row] = MOE_MAPPED ? mapped_act(u) : moe_act(expert, g, u);
    }}
"#,
                head = head,
                resolve = resolve,
                block = HADAMARD_BLOCK,
                header = HEADER_HALVES
            ),
            table
        ),
    )
}

fn down_impl(name: &str, table: bool, gather: bool) -> String {
    let (extra, resolve) = if table { (", const int* tbl", TR_TABLE_RESOLVE) } else { ("", "") };
    let head = if gather { "    int expert = MOE_LOCAL + tbl[MOE_LOCAL];\n" } else { "    int expert = idx[pair];\n" };
    format!(
        "extern \"C\" __global__ void __launch_bounds__({threads}) {name}(const unsigned char* w, const unsigned short* s, const unsigned short* sh, const float* db, const float* act, const int* idx, float* out{extra}) {{\n{body}}}\n\n",
        threads = crate::moe::EXPERT_THREADS,
        body = by_id(
            format!(
                r#"    extern __shared__ float sm[];
    int pair = blockIdx.x;
    int nb = blockIdx.y;
{head}    if (expert < 0) return;
{resolve}    const float* x = act + (size_t)pair * MOE_INTER;
    float* xs = sm;
    float* part = xs + MOE_INTER;
    float* ob = part + (blockDim.x >> 5) * {block};
    if (expert >= MOE_LOCAL) {{
        tr_shared_block(sh + (size_t)(expert - MOE_LOCAL) * MOE_WIDTH * MOE_INTER, x, MOE_INTER, nb, ob);
    }} else {{
        size_t slot = (size_t)expert * ({header} + MOE_INTER + MOE_WIDTH);
        tr_block(w + expert * tr_tile_bytes(s + slot, MOE_INTER, MOE_WIDTH), s + slot, x, MOE_INTER, MOE_WIDTH, nb, xs, part, ob);
    }}
    for (int c = threadIdx.x; c < {block}; c += blockDim.x) {{
        int row = nb * {block} + c;
        float v = ob[c];
        if (MOE_EBIAS) v += db[(size_t)expert * MOE_WIDTH + row];
        out[(size_t)pair * MOE_WIDTH + row] = v;
    }}
"#,
                head = head,
                resolve = resolve,
                block = HADAMARD_BLOCK,
                header = HEADER_HALVES
            ),
            table
        ),
    )
}

pub fn moe_trellis_kernels(table: bool, gather: bool) -> String {
    let mut out = prims();
    out.push_str(&shared_rows());
    out.push_str(&format!(
        r#"__device__ __forceinline__ size_t tr_tile_bytes(const unsigned short* slot, int K, int N) {{
    return (size_t)(K / {tile}) * (N / {tile}) * {values} * (slot[0] & 255) / 8;
}}

"#,
        tile = TILE,
        values = crate::trellis::TILE_VALUES,
    ));
    let up_name = if table { "moe_up_t_tr" } else { "moe_up_tr" };
    let down_name = if table { "moe_down_t_tr" } else { "moe_down_tr" };
    out.push_str(&up_impl(up_name, table, gather));
    out.push_str(&down_impl(down_name, table, gather));
    out
}

