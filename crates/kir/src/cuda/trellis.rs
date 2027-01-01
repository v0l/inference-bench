use super::gemm::prim::device;
use crate::pair1;
use crate::trellis::{CONSTANTS, Codebook, HADAMARD_BLOCK, PLACE_UNIT, STATE_BITS, TILE, TrellisLinear, f64_to_f16};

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
    out.push_str(&device(
        "unsigned short",
        "tr_hadd",
        "unsigned short a, unsigned short b",
        "    unsigned short r;\n    asm(\"add.rn.f16 %0, %1, %2;\" : \"=h\"(r) : \"h\"(a), \"h\"(b));\n    return r;\n",
    ));
    out
}

fn codebook_case(c: Codebook) -> String {
    let k = &CONSTANTS;
    let pair = |m: &str| {
        format!("        unsigned m = {m};\n        m = (m & {:#x}u) ^ {:#x}u;\n        return tr_hadd((unsigned short)(m & 0xffffu), (unsigned short)(m >> 16));\n", k.half_mask, k.half_xor)
    };
    let body = match c {
        Codebook::ThreeInst => pair(&format!("x * {}u + {}u", k.three_inst_mul, k.three_inst_add)),
        Codebook::Mcg => pair(&format!("x * {:#x}u", k.mcg_mul)),
        Codebook::Pair1 => unreachable!("pair1 decodes two weights a codeword, through tr_pair1"),
        Codebook::Mul1 => format!(
            "        unsigned m = x * {:#x}u;\n        unsigned s = (m & 255u) + ((m >> 8) & 255u) + ((m >> 16) & 255u) + (m >> 24);\n        return tr_hfma((unsigned short)({:#x}u + s), (unsigned short){:#x}u, (unsigned short){:#x}u);\n",
            k.mul1_mul, k.mul1_bias, k.mul1_scale, k.mul1_offset
        ),
    };
    format!("    if (cb == {}) {{\n{body}    }}\n", c.id())
}

fn decode() -> String {
    let cases: String = crate::trellis::EXL3.iter().map(|c| codebook_case(*c)).collect();
    device("unsigned short", "tr_value", "unsigned x, int cb", &format!("{cases}    return 0;\n"))
}

fn pair1_decode() -> String {
    let rows: String = pair1::ROWS.iter().map(|r| format!("    {{{:#x}u, {}u, {:#x}u, {:#x}u}},\n", r.mult, r.rot, r.mask0, r.mask1)).collect();
    let mut out = format!("__constant__ unsigned TR_PAIR1[{}][4] = {{\n{rows}}};\n\n", pair1::ROWS.len());
    out.push_str(&device(
        "unsigned short",
        "tr_pair1_half",
        "unsigned m",
        &format!(
            "    unsigned short s = tr_hadd((unsigned short)(m & 0xffffu), (unsigned short)(m >> 16));\n    return tr_hfma(s, (unsigned short){:#x}u, (unsigned short)0x8000u);\n",
            f64_to_f16(pair1::SCALE)
        ),
    ));
    out.push_str(&device(
        "void",
        "tr_pair1",
        "unsigned x, const unsigned* row, unsigned short* out",
        r#"    unsigned product = x * row[0];
    out[0] = tr_pair1_half(product & row[2]);
    out[1] = tr_pair1_half(__funnelshift_l(product, product, row[1]) & row[3]);
"#,
    ));
    out
}

fn state(paired: bool) -> String {
    if paired {
        return lane_window();
    }
    let (rate, total, end) = ("bits", format!("{} * bits", crate::trellis::TILE_VALUES), "(i + 1) * bits");
    device(
        "unsigned",
        "tr_state",
        &format!("const unsigned short* tile, int {rate}, int i"),
        &format!(
            r#"    int total = {total};
    int start = ({end} + total - {state}) % total;
    int w = start >> 5;
    int words = total >> 5;
    int w1 = (w + 1) % words;
    unsigned a = (unsigned)tile[2 * w] | ((unsigned)tile[2 * w + 1] << 16);
    unsigned b = (unsigned)tile[2 * w1] | ((unsigned)tile[2 * w1 + 1] << 16);
    unsigned long long merged = ((unsigned long long)a << 32) | b;
    return (unsigned)(merged >> (64 - {state} - (start & 31))) & 0xffffu;
"#,
            state = STATE_BITS,
        ),
    )
}

fn lane_window() -> String {
    format!(
        r#"struct TrLane {{
    int at[3];
    unsigned shift;
    unsigned skip[{pairs}];
}};

{init}{read}"#,
        pairs = LANE_VALUES / 2,
        init = device(
            "void",
            "tr_lane",
            "int halves, int lane, TrLane* l",
            &format!(
                r#"    int total = {word} * halves;
    int words = total >> 5;
    int first = (lane * {pairs} + 1) * halves / {step};
    int start = first - {state};
    if (start < 0) start += total;
    l->shift = start & 31;
    l->at[0] = start >> 5;
    l->at[1] = l->at[0] + 1 == words ? 0 : l->at[0] + 1;
    l->at[2] = l->at[1] + 1 == words ? 0 : l->at[1] + 1;
#pragma unroll
    for (int p = 0; p < {pairs}; p++) l->skip[p] = (lane * {pairs} + p + 1) * halves / {step} - first;
"#,
                word = crate::trellis::WORD_BITS,
                pairs = LANE_VALUES / 2,
                step = pair1::PAIRS / crate::trellis::WORD_BITS,
                state = STATE_BITS,
            ),
        ),
        read = device(
            "void",
            "tr_lane_states",
            "const unsigned* tile, const TrLane& l, unsigned* x",
            &format!(
                r#"    unsigned a = tile[l.at[0]], b = tile[l.at[1]], c = tile[l.at[2]];
    unsigned hi = __funnelshift_l(b, a, l.shift), lo = __funnelshift_l(c, b, l.shift);
#pragma unroll
    for (int p = 0; p < {pairs}; p++) x[p] = __funnelshift_l(lo, hi, l.skip[p]) >> {rest};
"#,
                pairs = LANE_VALUES / 2,
                rest = u32::BITS as usize - STATE_BITS as usize,
            ),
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

fn block(paired: bool) -> String {
    let (head, words, tile_at, decode) = if paired {
        (
            format!(
                "    int halves = slot[0] & 255;\n    const unsigned* table = TR_PAIR1[(halves - {}) / {}];\n    unsigned code[4] = {{table[0], table[1], table[2], table[3]}};\n",
                pair1::LOWEST_WORDS,
                pair1::WORDS_STEP
            ),
            "    TrLane window;\n    tr_lane(halves, lane, &window);\n".to_string(),
            format!("(size_t)((nb * {OUT_TILES} + t) & ~1) * (K / {TILE}) + 2 * tk + (t & 1)"),
            format!(
                r#"            unsigned state[{pairs}];
            tr_lane_states((const unsigned*)tile, window, state);
#pragma unroll
            for (int p = 0; p < {pairs}; p++) {{
                unsigned short w[2];
                tr_pair1(state[p], code, w);
#pragma unroll
                for (int h = 0; h < 2; h++) acc[t][(2 * p + h) / 4] += xv[(2 * p + h) & 3] * tr_h2f(w[h]);
            }}
"#,
                pairs = LANE_VALUES / 2
            ),
        )
    } else {
        (
            "    int head = slot[0];\n    int bits = head & 255;\n    int cb = head >> 8;\n".to_string(),
            format!("    int words = {} * bits / 16;\n    int tiles_n = N / {TILE};\n", crate::trellis::TILE_VALUES),
            format!("(size_t)tk * tiles_n + nb * {OUT_TILES} + t"),
            format!(
                r#"#pragma unroll
            for (int j = 0; j < {LANE_VALUES}; j++) {{
                float v = tr_h2f(tr_value(tr_state(tile, bits, lane * {LANE_VALUES} + j), cb));
                acc[t][j / 4] += xv[j & 3] * v;
            }}
"#
            ),
        )
    };
    let stride = if paired { "halves" } else { "words" };
    device(
        "void",
        "tr_block",
        "const unsigned char* tiles, const unsigned short* slot, const float* x, int K, int N, int nb, float* xs, float* part, float* ob",
        &format!(
            r#"    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
{head}    const unsigned short* suh = slot + {header};
    const unsigned short* svh = suh + K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i] * tr_h2f(suh[i]);
    __syncthreads();
    tr_hadamard(xs, K);
{words}    float acc[{out_tiles}][2];
#pragma unroll
    for (int t = 0; t < {out_tiles}; t++) acc[t][0] = acc[t][1] = 0.0f;
    int r0 = (lane & 3) * 2;
    for (int tk = warp; tk < K / {tile}; tk += warps) {{
        const float* xr = xs + tk * {tile} + r0;
        const float xv[4] = {{xr[0], xr[1], xr[8], xr[9]}};
#pragma unroll
        for (int t = 0; t < {out_tiles}; t++) {{
            const unsigned short* tile = (const unsigned short*)tiles + ({tile_at}) * {stride};
{decode}        }}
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
            header = slot_halves(paired),
            tile = TILE,
            out_tiles = OUT_TILES,
            block = HADAMARD_BLOCK,
        ),
    )
}

fn slot_halves(paired: bool) -> usize {
    if paired { Codebook::Pair1.slot_halves() } else { Codebook::ThreeInst.slot_halves() }
}

fn prims_for(paired: bool) -> String {
    let mut out = f16_ops();
    out.push_str(&if paired { pair1_decode() } else { decode() });
    out.push_str(&state(paired));
    out.push_str(&hadamard());
    out.push_str(&block(paired));
    out
}

pub fn prims() -> String {
    prims_for(false)
}

fn tiles_of(base: &str, slot: &str, dims: &str, paired: bool) -> String {
    if paired { format!("{base} + tr_tile_at({slot}, expert)") } else { format!("{base} + expert * tr_tile_bytes({slot}, {dims})") }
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

const TR_TABLE_RESOLVE: &str = "    int eid = expert;\n    expert = tbl[expert];\n    if (expert == 0) return;\n    expert -= 1;\n    bool sh = eid >= MOE_LOCAL;\n    size_t shi = expert - soff;\n";
const TR_PLAIN_RESOLVE: &str = "    bool sh = expert >= sfrom;\n    size_t shi = expert - soff;\n";

fn by_id(body: String, table: bool) -> String {
    if table { body.replace("eb[(size_t)expert", "eb[(size_t)eid").replace("eb[((size_t)expert", "eb[((size_t)eid").replace("db[(size_t)expert", "db[(size_t)eid") } else { body }
}

fn up_impl(name: &str, table: bool, paired: bool, threads: u32) -> String {
    let (extra, resolve) = if table { (", const int* tbl, int soff", TR_TABLE_RESOLVE) } else { (", int sfrom, int soff", TR_PLAIN_RESOLVE) };
    format!(
        "extern \"C\" __global__ void __launch_bounds__({threads}) {name}(const unsigned char* gw, const unsigned short* gs, const unsigned short* gsh, const unsigned char* uw, const unsigned short* us, const unsigned short* ush,\n                                                                                     const float* eb, const float* xn, const int* idx, float* act{extra}) {{\n{body}}}\n\n",
        body = by_id(
            format!(
                r#"    extern __shared__ float sm[];
    int pair = blockIdx.x;
    int nb = blockIdx.y;
    int expert = idx[pair];
    if (expert < 0) return;
{resolve}    int t = MOE_INPUT_SCALED ? pair : pair / MOE_PAIRS;
    const float* x = xn + (size_t)t * MOE_WIDTH;
    float* xs = sm;
    float* part = xs + MOE_WIDTH;
    float* og = part + (blockDim.x >> 5) * {block};
    float* ou = og + {block};
    bool halves = gridDim.z == 2;
    bool gate = !halves || blockIdx.z == 0;
    bool up = !halves || blockIdx.z == 1;
    if (sh) {{
        size_t at = shi * MOE_INTER * MOE_WIDTH;
        if (!MOE_MAPPED && gate) tr_shared_block(gsh + at, x, MOE_WIDTH, nb, og);
        if (up) tr_shared_block(ush + at, x, MOE_WIDTH, nb, ou);
    }} else {{
        size_t slot = (size_t)expert * ({header} + MOE_WIDTH + MOE_INTER);
        if (!MOE_MAPPED && gate) tr_block({gate_at}, gs + slot, x, MOE_WIDTH, MOE_INTER, nb, xs, part, og);
        if (up) tr_block({up_at}, us + slot, x, MOE_WIDTH, MOE_INTER, nb, xs, part, ou);
    }}
    for (int c = threadIdx.x; c < {block}; c += blockDim.x) {{
        int row = nb * {block} + c;
        float g = gate ? og[c] : 0.0f, u = up ? ou[c] : 0.0f;
        if (MOE_EBIAS) {{
            g += eb[(size_t)expert * 2 * MOE_INTER + row];
            u += eb[((size_t)expert * 2 + 1) * MOE_INTER + row];
        }}
        if (halves) act[((size_t)blockIdx.z * gridDim.x + pair) * MOE_INTER + row] = gate ? g : u;
        else act[(size_t)pair * MOE_INTER + row] = MOE_MAPPED ? mapped_act(u) : (sh ? gated_act(g, u) : expert_gated_act(g, u));
    }}
"#,
                resolve = resolve,
                block = HADAMARD_BLOCK,
                header = slot_halves(paired),
                gate_at = tiles_of("gw", "gs + slot", "MOE_WIDTH, MOE_INTER", paired),
                up_at = tiles_of("uw", "us + slot", "MOE_WIDTH, MOE_INTER", paired)
            ),
            table
        ),
    )
}

fn down_impl(name: &str, table: bool, paired: bool, threads: u32) -> String {
    let (extra, resolve) = if table { (", const int* tbl, int soff", TR_TABLE_RESOLVE) } else { (", int sfrom, int soff", TR_PLAIN_RESOLVE) };
    format!(
        "extern \"C\" __global__ void __launch_bounds__({threads}) {name}(const unsigned char* w, const unsigned short* s, const unsigned short* shw, const float* db, const float* act, const int* idx, float* out{extra}, int halves) {{\n{body}}}\n\n",
        body = by_id(
            format!(
                r#"    extern __shared__ float sm[];
    int pair = blockIdx.x;
    int nb = blockIdx.y;
    int expert = idx[pair];
    if (expert < 0) return;
{resolve}    const float* a = act + (size_t)pair * MOE_INTER;
    float* xs = sm;
    float* part = xs + MOE_INTER;
    float* ob = part + (blockDim.x >> 5) * {block};
    for (int i = threadIdx.x; i < MOE_INTER; i += blockDim.x) {{
        float g = a[i];
        if (halves) {{
            float u = a[(size_t)gridDim.x * MOE_INTER + i];
            g = sh ? gated_act(g, u) : expert_gated_act(g, u);
        }}
        xs[i] = g;
    }}
    __syncthreads();
    if (sh) {{
        tr_shared_block(shw + shi * MOE_WIDTH * MOE_INTER, xs, MOE_INTER, nb, ob);
    }} else {{
        size_t slot = (size_t)expert * ({header} + MOE_INTER + MOE_WIDTH);
        tr_block({down_at}, s + slot, xs, MOE_INTER, MOE_WIDTH, nb, xs, part, ob);
    }}
    for (int c = threadIdx.x; c < {block}; c += blockDim.x) {{
        int row = nb * {block} + c;
        float v = ob[c];
        if (MOE_EBIAS) v += db[(size_t)expert * MOE_WIDTH + row];
        out[(size_t)pair * MOE_WIDTH + row] = v;
    }}
"#,
                resolve = resolve,
                block = HADAMARD_BLOCK,
                header = slot_halves(paired),
                down_at = tiles_of("w", "s + slot", "MOE_INTER, MOE_WIDTH", paired)
            ),
            table
        ),
    )
}

fn group_prims(paired: bool, warps: usize) -> String {
    let (head, tile_at, stride, values) = if paired {
        (
            format!(
                "    int halves = slot[0] & 255;\n    const unsigned* table = TR_PAIR1[(halves - {}) / {}];\n    unsigned code[4] = {{table[0], table[1], table[2], table[3]}};\n    TrLane window;\n    tr_lane(halves, lane, &window);\n",
                pair1::LOWEST_WORDS,
                pair1::WORDS_STEP
            ),
            format!("(size_t)((nb * {OUT_TILES} + ot) & ~1) * (K / {TILE}) + 2 * tk + (ot & 1)"),
            "halves",
            format!(
                r#"            unsigned state[{pairs}];
            tr_lane_states((const unsigned*)tile, window, state);
#pragma unroll
            for (int p = 0; p < {pairs}; p++) {{
                unsigned short w[2];
                tr_pair1(state[p], code, w);
                v[2 * p] = tr_h2f(w[0]);
                v[2 * p + 1] = tr_h2f(w[1]);
            }}
"#,
                pairs = LANE_VALUES / 2
            ),
        )
    } else {
        (
            format!("    int bits = slot[0] & 255;\n    int cb = slot[0] >> 8;\n    int words = {} * bits / 16;\n    int tiles_n = N / {TILE};\n", crate::trellis::TILE_VALUES),
            format!("(size_t)tk * tiles_n + nb * {OUT_TILES} + ot"),
            "words",
            format!("#pragma unroll\n            for (int j = 0; j < {LANE_VALUES}; j++) v[j] = tr_h2f(tr_value(tr_state(tile, bits, lane * {LANE_VALUES} + j), cb));\n"),
        )
    };
    let rows = crate::trellis::GROUP_ROWS;
    let mut out = device(
        "void",
        "tr_group_load",
        "const float* base, const int* from, int first, int count, int rows, int K, int at, const unsigned short* suh, float* xs",
        &format!(
            r#"    for (int i = threadIdx.x; i < count * {block}; i += blockDim.x) {{
        int r = first + i / {block}, c = at + i % {block};
        float v = r < rows ? base[(size_t)from[r] * K + c] : 0.0f;
        xs[i] = suh ? v * tr_h2f(suh[c]) : v;
    }}
    __syncthreads();
"#,
            block = HADAMARD_BLOCK
        ),
    );
    out.push_str(&device(
        "void",
        "tr_group",
        "const unsigned char* tiles, const unsigned short* slot, const float* base, const int* from, int rows, int K, int N, int nb, float* xs, float* part, float* ob",
        &format!(
            r#"    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int ot = warp % {OUT_TILES}, share = warp / {OUT_TILES};
{head}    const unsigned short* suh = slot + {header};
    const unsigned short* svh = suh + K;
    float acc[{rows}][2];
#pragma unroll
    for (int r = 0; r < {rows}; r++) acc[r][0] = acc[r][1] = 0.0f;
    int r0 = (lane & 3) * 2;
    for (int kb = 0; kb < K / {block}; kb++) {{
        tr_group_load(base, from, 0, {rows}, rows, K, kb * {block}, suh, xs);
        tr_hadamard(xs, {rows} * {block});
        for (int s = share; s < {OUT_TILES}; s += {shares}) {{
            int tk = kb * {OUT_TILES} + s;
            const unsigned short* tile = (const unsigned short*)tiles + ({tile_at}) * {stride};
            float v[{LANE_VALUES}];
{values}#pragma unroll
            for (int r = 0; r < {rows}; r++) {{
                const float* xr = xs + r * {block} + s * {TILE} + r0;
                float a = xr[0], b = xr[1], c = xr[8], d = xr[9];
                acc[r][0] += a * v[0] + b * v[1] + c * v[2] + d * v[3];
                acc[r][1] += a * v[4] + b * v[5] + c * v[6] + d * v[7];
            }}
        }}
        __syncthreads();
    }}
#pragma unroll
    for (int r = 0; r < {rows}; r++) {{
#pragma unroll
        for (int c = 0; c < 2; c++) {{
            float v = acc[r][c];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if ((lane & 3) == 0) part[(share * {rows} + r) * {block} + ot * {TILE} + (lane >> 2) + c * 8] = v;
        }}
    }}
    __syncthreads();
    for (int i = threadIdx.x; i < {rows} * {block}; i += blockDim.x) {{
        float v = 0.0f;
        for (int s = 0; s < {shares}; s++) v += part[s * {rows} * {block} + i];
        ob[i] = v;
    }}
    __syncthreads();
    tr_hadamard(ob, {rows} * {block});
    for (int i = threadIdx.x; i < {rows} * {block}; i += blockDim.x) ob[i] *= tr_h2f(svh[nb * {block} + i % {block}]);
    __syncthreads();
"#,
            header = slot_halves(paired),
            shares = warps / OUT_TILES,
            block = HADAMARD_BLOCK,
        ),
    ));
    out.push_str(&device(
        "void",
        "tr_shared_group",
        "const unsigned short* w, const float* base, const int* from, int rows, int K, int nb, float* xs, float* ob",
        &format!(
            r#"    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int first = 0; first < {rows}; first += {half}) {{
        float acc[{outs}][{half}];
#pragma unroll
        for (int o = 0; o < {outs}; o++)
#pragma unroll
            for (int r = 0; r < {half}; r++) acc[o][r] = 0.0f;
        for (int kb = 0; kb < K / {block}; kb++) {{
            tr_group_load(base, from, first, {half}, rows, K, kb * {block}, nullptr, xs);
#pragma unroll
            for (int o = 0; o < {outs}; o++) {{
                const unsigned short* wr = w + (size_t)(nb * {block} + o * {warps} + warp) * K + kb * {block};
#pragma unroll
                for (int i = 0; i < {block}; i += 32) {{
                    float v = __uint_as_float((unsigned)wr[i + lane] << 16);
#pragma unroll
                    for (int r = 0; r < {half}; r++) acc[o][r] += v * xs[r * {block} + i + lane];
                }}
            }}
            __syncthreads();
        }}
#pragma unroll
        for (int o = 0; o < {outs}; o++)
#pragma unroll
            for (int r = 0; r < {half}; r++) {{
                float v = warp_sum(acc[o][r]);
                if (lane == 0) ob[(first + r) * {block} + o * {warps} + warp] = v;
            }}
        __syncthreads();
    }}
"#,
            half = rows / 2,
            outs = HADAMARD_BLOCK / warps,
            block = HADAMARD_BLOCK,
        ),
    ));
    out
}

fn group_rows(from: &str) -> String {
    format!(
        r#"    extern __shared__ float sm[];
    __shared__ int pairs[{rows}];
    __shared__ int from[{rows}];
    const int* tile = tiles + 3 * blockIdx.y;
    int nb = blockIdx.x;
    int expert = tile[0], rows = tile[2];
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {{
        int pair = sorted[tile[1] + r];
        pairs[r] = pair;
        from[r] = {from};
    }}
    __syncthreads();
    bool sh = expert >= sfrom;
    size_t shi = expert - soff;
"#,
        rows = crate::trellis::GROUP_ROWS,
    )
}

pub fn moe_trellis_grouped(paired: bool, threads: u32) -> String {
    let warps = threads as usize / 32;
    let (rows, block, header) = (crate::trellis::GROUP_ROWS, HADAMARD_BLOCK, slot_halves(paired));
    let partial = warps / OUT_TILES * rows * block;
    let mut out = group_prims(paired, warps);
    out.push_str(&format!(
        r#"extern "C" __global__ void __launch_bounds__({threads}) moe_up_g_tr(const unsigned char* gw, const unsigned short* gs, const unsigned short* gsh, const unsigned char* uw, const unsigned short* us, const unsigned short* ush, const float* eb, const float* xn, const int* sorted, const int* tiles, float* act, int sfrom, int soff) {{
{setup}    float* xs = sm;
    float* part = xs + {span};
    float* og = part + {partial};
    float* ou = og + {span};
    if (sh) {{
        size_t at = shi * MOE_INTER * MOE_WIDTH;
        if (!MOE_MAPPED) tr_shared_group(gsh + at, xn, from, rows, MOE_WIDTH, nb, xs, og);
        tr_shared_group(ush + at, xn, from, rows, MOE_WIDTH, nb, xs, ou);
    }} else {{
        size_t slot = (size_t)expert * ({header} + MOE_WIDTH + MOE_INTER);
        if (!MOE_MAPPED) tr_group({gate_at}, gs + slot, xn, from, rows, MOE_WIDTH, MOE_INTER, nb, xs, part, og);
        tr_group({up_at}, us + slot, xn, from, rows, MOE_WIDTH, MOE_INTER, nb, xs, part, ou);
    }}
    for (int i = threadIdx.x; i < rows * {block}; i += blockDim.x) {{
        int row = nb * {block} + i % {block};
        float g = MOE_MAPPED ? 0.0f : og[i], u = ou[i];
        if (MOE_EBIAS) {{
            g += eb[(size_t)expert * 2 * MOE_INTER + row];
            u += eb[((size_t)expert * 2 + 1) * MOE_INTER + row];
        }}
        act[(size_t)pairs[i / {block}] * MOE_INTER + row] = MOE_MAPPED ? mapped_act(u) : (sh ? gated_act(g, u) : expert_gated_act(g, u));
    }}
}}

extern "C" __global__ void __launch_bounds__({threads}) moe_down_g_tr(const unsigned char* w, const unsigned short* s, const unsigned short* shw, const float* db, const float* act, const int* sorted, const int* tiles, float* out, int sfrom, int soff) {{
{down_setup}    float* xs = sm;
    float* part = xs + {span};
    float* ob = part + {partial};
    if (sh) {{
        tr_shared_group(shw + shi * MOE_WIDTH * MOE_INTER, act, from, rows, MOE_INTER, nb, xs, ob);
    }} else {{
        size_t slot = (size_t)expert * ({header} + MOE_INTER + MOE_WIDTH);
        tr_group({down_at}, s + slot, act, from, rows, MOE_INTER, MOE_WIDTH, nb, xs, part, ob);
    }}
    for (int i = threadIdx.x; i < rows * {block}; i += blockDim.x) {{
        int row = nb * {block} + i % {block};
        float v = ob[i];
        if (MOE_EBIAS) v += db[(size_t)expert * MOE_WIDTH + row];
        out[(size_t)pairs[i / {block}] * MOE_WIDTH + row] = v;
    }}
}}

"#,
        setup = group_rows("MOE_INPUT_SCALED ? pair : pair / MOE_PAIRS"),
        down_setup = group_rows("pair"),
        span = rows * block,
        gate_at = tiles_of("gw", "gs + slot", "MOE_WIDTH, MOE_INTER", paired),
        up_at = tiles_of("uw", "us + slot", "MOE_WIDTH, MOE_INTER", paired),
        down_at = tiles_of("w", "s + slot", "MOE_INTER, MOE_WIDTH", paired),
    ));
    out
}

pub fn moe_trellis_prims(paired: bool) -> String {
    let mut out = prims_for(paired);
    out.push_str(&shared_rows());
    out.push_str(&if paired {
        format!(
            r#"__device__ __forceinline__ size_t tr_tile_at(const unsigned short* slot, int expert) {{
    size_t stride = (unsigned)slot[1] | ((unsigned)slot[2] << 16);
    return (size_t)expert * stride * {PLACE_UNIT};
}}

"#
        )
    } else {
        format!(
            r#"__device__ __forceinline__ size_t tr_tile_bytes(const unsigned short* slot, int K, int N) {{
    return (size_t)(K / {tile}) * (N / {tile}) * {values} * (slot[0] & 255) / 8;
}}

"#,
            tile = TILE,
            values = crate::trellis::TILE_VALUES,
        )
    });
    out
}

pub fn moe_trellis_kernels(table: bool, paired: bool, threads: u32) -> String {
    let mut out = String::new();
    let up_name = if table { "moe_up_t_tr" } else { "moe_up_tr" };
    let down_name = if table { "moe_down_t_tr" } else { "moe_down_tr" };
    out.push_str(&up_impl(up_name, table, paired, threads));
    out.push_str(&down_impl(down_name, table, paired, threads));
    out
}
