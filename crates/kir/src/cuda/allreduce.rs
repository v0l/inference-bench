use crate::allreduce::{AllReduceError, AllReduceKernel, Dtype, Mode};
use crate::{KirSource, lit};

#[path = "allreduce/prim.rs"]
mod prim;

const SPIN_LIMIT: u64 = crate::allreduce::BARRIER_SECS * crate::allreduce::CLOCK_HZ;

fn store(d: Dtype, v: &str) -> String {
    match d {
        Dtype::F32 => v.to_string(),
        Dtype::Bf16 => format!("ar_to_bf16({v})"),
    }
}

fn accumulate(d: Dtype, at: &str, v: &str) -> String {
    match d {
        Dtype::F32 => format!("out[{at}] = add ? out[{at}] + {v} : {v};"),
        Dtype::Bf16 => format!("out[{at}] = {};", store(d, &format!("(add ? ar_ld(&out[{at}]) + {v} : {v})"))),
    }
}

fn header(threads: u32, name: &str, args: &str) -> String {
    format!("extern \"C\" __global__ void __launch_bounds__({threads}) {name}({args}) {{\n")
}

const PLAIN_ARGS: &str = "int rank, int n, int add, int clear";

struct Body {
    args: String,
    constants: String,
    shared: &'static str,
    locals: String,
    phases: Vec<String>,
}

impl Body {
    fn emit(&self, k: &AllReduceKernel) -> String {
        let head = header(k.threads, &k.name(), &self.args) + &self.constants;
        match k.phase {
            Some(p) => format!("{head}{}{}{}}}\n\n", self.shared, self.locals, self.phases[p as usize]),
            None => {
                let joined: String = self.phases.iter().enumerate().map(|(i, p)| if i == 0 { p.clone() } else { prim::sync_point(i as u32) + p }).collect();
                format!(
                    "{head}    __shared__ unsigned epoch;\n{}    ar_begin(table, rank, &epoch);\n{}{joined}{}",
                    self.shared,
                    self.locals,
                    prim::finish(self.phases.len() as u32)
                )
            }
        }
    }
}

fn plain_body(k: &AllReduceKernel, locals: &str, phases: Vec<String>) -> Body {
    let t = k.dtype.ctype();
    Body {
        args: format!("{t}* in, {t}* out, const unsigned long long* table, {PLAIN_ARGS}"),
        constants: String::new(),
        shared: "",
        locals: format!("    {t}* mine = ({t}*)table[rank];\n{locals}{STRIDE}"),
        phases,
    }
}

const STRIDE: &str = "    size_t stride = (size_t)gridDim.x * blockDim.x;\n    size_t first = (size_t)blockIdx.x * blockDim.x + threadIdx.x;\n";

fn one_shot(k: &AllReduceKernel) -> Body {
    let t = k.dtype.ctype();
    let stage = prim::grid_stride(4, "first", "(size_t)n", &prim::stage(8));
    let sum = prim::grid_stride(4, "first", "(size_t)n", &format!("{}        {}\n", prim::rank_sum(8, t, "i"), accumulate(k.dtype, "i", "acc")));
    plain_body(k, "", vec![stage, sum])
}

fn per_chunk(n: usize, c: &str, body: &str) -> String {
    let p = prim::pad(n);
    format!("{p}for (int c = 0; c < AR_RANKS; c++) {{\n{}{body}{p}}}\n", prim::chunk_bounds(n + 4, c))
}

fn two_shot(k: &AllReduceKernel) -> Body {
    let t = k.dtype.ctype();
    let stage = per_chunk(4, "c", &prim::grid_stride(8, "lo + first", "hi", &prim::stage(12)));
    let reduce = format!(
        "    {{\n{}{}    }}\n",
        prim::chunk_bounds(8, "rank"),
        prim::grid_stride(8, "lo + first", "hi", &format!("{}            mine[i] = {};\n", prim::rank_sum(12, t, "i"), store(k.dtype, "acc")))
    );
    let collect = per_chunk(
        4,
        "c",
        &format!(
            "        const {t}* src = (const {t}*)table[c];\n{}",
            prim::grid_stride(8, "lo + first", "hi", &format!("            float v = ar_ld(&src[i]);\n            {}\n", accumulate(k.dtype, "i", "v")))
        ),
    );
    plain_body(k, "    size_t chunk = ((size_t)n + AR_RANKS - 1) / AR_RANKS;\n", vec![stage, reduce, collect])
}

fn rows_loop(n: usize, body: &str) -> String {
    let p = prim::pad(n);
    format!("{p}for (int r = blockIdx.x; r < rows; r += gridDim.x) {{\n{body}{p}}}\n")
}

fn quads(n: usize, body: &str) -> String {
    let p = prim::pad(n);
    format!("{p}for (int i = threadIdx.x; i < WIDTH / 4; i += blockDim.x) {{\n{body}{p}}}\n")
}

fn peer_loads(threads: u32) -> String {
    format!(
        "        constexpr int QUADS = (WIDTH / 4 + {threads} - 1) / {threads};\n        float4 pv[QUADS][AR_RANKS];\n#pragma unroll\n        for (int q = 0; q < QUADS; q++) {{\n            int i = threadIdx.x + q * {threads};\n            if (i < WIDTH / 4) {{\n#pragma unroll\n                for (int p = 0; p < AR_RANKS; p++) pv[q][p] = __ldcg((const float4*)((const float*)table[p] + base) + i);\n            }}\n        }}\n"
    )
}

fn residual_sum(threads: u32) -> String {
    format!(
        "#pragma unroll\n        for (int q = 0; q < QUADS; q++) {{\n            int i = threadIdx.x + q * {threads};\n            if (i < WIDTH / 4) {{\n                float4 v = ((const float4*)(x + base))[i];\n                float s[4] = {{v.x, v.y, v.z, v.w}};\n                float acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n#pragma unroll\n                for (int p = 0; p < AR_RANKS; p++) {{\n                    acc[0] += pv[q][p].x;\n                    acc[1] += pv[q][p].y;\n                    acc[2] += pv[q][p].z;\n                    acc[3] += pv[q][p].w;\n                }}\n#pragma unroll\n                for (int j = 0; j < 4; j++) s[j] = s[j] + acc[j];\n                ss += s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + s[3] * s[3];\n                ((float4*)(x + base))[i] = make_float4(s[0], s[1], s[2], s[3]);\n            }}\n        }}\n"
    )
}

fn norm_planes() -> &'static str {
    "            float4 v = ((const float4*)(x + base))[i];\n            float4 w = ((const float4*)weight)[i];\n            ar_split2(hi, lo, base + 4 * i, w.x * (v.x * inv), w.y * (v.y * inv));\n            ar_split2(hi, lo, base + 4 * i + 2, w.z * (v.z * inv), w.w * (v.w * inv));\n"
}

fn add_rmsnorm(k: &AllReduceKernel, width: u32, eps: f32) -> Body {
    let stage = "    for (int r = blockIdx.x; r < rows; r += gridDim.x)\n        for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) {\n            mine[(size_t)r * WIDTH + i] = in[(size_t)r * WIDTH + i];\n            in[(size_t)r * WIDTH + i] = 0.0f;\n        }\n";
    let body = format!(
        "        size_t base = (size_t)r * WIDTH;\n        float ss = 0.0f;\n{}{}        float inv = rsqrtf(ar_block_sum(ss, scratch) / WIDTH + {}f);\n{}        __syncthreads();\n",
        peer_loads(k.threads),
        residual_sum(k.threads),
        lit(eps),
        quads(8, norm_planes())
    );
    Body {
        args: "float* in, float* x, const float* weight, bf16_t* hi, bf16_t* lo, const unsigned long long* table, int rank, int rows".into(),
        constants: format!("    constexpr int WIDTH = {width};\n"),
        shared: "    __shared__ float scratch[32];\n",
        locals: "    float* mine = (float*)table[rank];\n".into(),
        phases: vec![stage.into(), rows_loop(4, &body)],
    }
}

pub const PROBE_WAIT: &str = "ar_probe_wait";
pub const PROBE_STORE: &str = "ar_probe_store";

fn gather(width: u32, each: u32) -> Body {
    let vec = if width.is_multiple_of(4) && each.is_multiple_of(4) { 4 } else { 1 };
    let (t, load) = if vec == 4 { ("float4", "__ldcg((const float4*)table[p] + i)") } else { ("float", "__ldcg((const float*)table[p] + i)") };
    let stage = prim::grid_stride(4, "first", "total", "        int r = (int)(i / EACH), c = (int)(i % EACH);\n        if (c < own) mine[i] = src[(size_t)r * own + c];\n");
    let collect = format!(
        "#pragma unroll\n    for (int p = 0; p < AR_RANKS; p++) {{\n        int lo = p * EACH, cnt = min(WIDTH - lo, EACH);\n{}    }}\n",
        prim::grid_stride(8, "first", "total", &format!("            int r = (int)(i / EACH), c = (int)(i % EACH);\n            if (c < cnt) dst[(size_t)r * WIDTH + lo + c] = {load};\n"))
    );
    Body {
        args: "const float* in, float* out, const unsigned long long* table, int rank, int rows".into(),
        constants: format!("    constexpr int WIDTH = {width} / {vec};\n    constexpr int EACH = {each} / {vec};\n"),
        shared: "",
        locals: format!(
            "    {t}* mine = ({t}*)table[rank];\n    const {t}* src = (const {t}*)in;\n    {t}* dst = ({t}*)out;\n{STRIDE}    size_t total = (size_t)rows * EACH;\n    int own = min(WIDTH - rank * EACH, EACH);\n"
        ),
        phases: vec![stage, collect],
    }
}

pub fn emit_peer_probe() -> KirSource {
    let mut s = String::from("typedef unsigned short bf16_t;\n\n");
    s += &prim::flag_ops();
    s += &prim::global_timer();
    s += &header(1, PROBE_WAIT, "const unsigned* flag, unsigned magic, unsigned long long timeout_ns, unsigned* result");
    s += "    unsigned long long start = ar_now_ns();\n    while (ar_load_acquire(flag) != magic) {\n        if (ar_now_ns() - start > timeout_ns) {\n            *result = 2;\n            return;\n        }\n    }\n    *result = 1;\n}\n\n";
    s += &header(1, PROBE_STORE, "unsigned* flag, unsigned magic");
    s += "    __threadfence_system();\n    ar_store_release(flag, magic);\n}\n\n";
    KirSource::emitted(s)
}

pub fn emit_allreduce(kernels: &[AllReduceKernel]) -> Result<KirSource, AllReduceError> {
    let Some(first) = kernels.first() else { return Ok(KirSource::default()) };
    for k in kernels {
        k.validate()?;
        if k.ranks != first.ranks {
            return Err(AllReduceError(format!("{}: kernels of one module must share a rank count", k.name())));
        }
    }
    let mut out = format!("constexpr int AR_RANKS = {};\n", first.ranks);
    out.push_str(&prim::library(crate::allreduce::MAX_BLOCKS, SPIN_LIMIT));
    for k in kernels {
        let body = match k.mode {
            Mode::OneShot => one_shot(k),
            Mode::TwoShot => two_shot(k),
            Mode::AddRmsNorm { width, eps } => add_rmsnorm(k, width, eps),
            Mode::Gather { width, each } => gather(width, each),
        };
        out.push_str(&body.emit(k));
    }
    Ok(KirSource::emitted(out))
}
