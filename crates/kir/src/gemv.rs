use crate::{Language, Target, fnv};

pub const BA_ROWS_MAX_TOKENS: usize = 32;
pub const BA_ROWS_THREADS: u32 = 256;
pub const GEMV_THREADS: u32 = 256;
pub const GEMV_BLOCKS_PER_SM: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvGeometry {
    pub threads: u32,
    pub rows_per_block: usize,
    pub blocks_per_sm: Option<u32>,
}

pub fn gemv_geometry(weight: crate::gemm::WeightFormat, rows: usize, k: usize, act: bool, store: bool, fp4: bool) -> GemvGeometry {
    if fp4 && !act && !store {
        let d = crate::gemm::Fp4Down::shape(k);
        return GemvGeometry { threads: d.threads(), rows_per_block: d.teams, blocks_per_sm: Some(d.blocks_per_sm as u32) };
    }
    if fp4 {
        let pair = if store && rows.is_multiple_of(2) { 2 } else { 1 };
        let threads = crate::gemm::FP4_GEMV_THREADS;
        return GemvGeometry { threads, rows_per_block: threads as usize / 32 * pair, blocks_per_sm: None };
    }
    let pair = weight.gemv_rows();
    let per_warp = if act || !rows.is_multiple_of(pair) { 1 } else { pair };
    GemvGeometry { threads: GEMV_THREADS, rows_per_block: GEMV_THREADS as usize / 32 * per_warp, blocks_per_sm: (weight == crate::gemm::WeightFormat::Ggml).then_some(GEMV_BLOCKS_PER_SM) }
}

pub fn gemv_params(normed: bool, act: bool) -> &'static [&'static str] {
    match (normed, act) {
        (false, _) => &["w", "s", "b", "x", "out"],
        (true, false) => &["w", "s", "b", "x", "nw", "out"],
        (true, true) => &["w", "s", "x", "nw", "out"],
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Gemv {
    Linear { decoder: String, n: usize, k: usize, bias: bool, residual: bool },
    Norm { decoder: String, n: usize, bias: bool },
    GateUpAct { decoder: String },
    Tiled { decoder: String, n: usize, k: usize, bias: bool, residual: bool },
    Bf16Rows { n: usize, k: usize },
    Rows { n: usize, k: usize, epilogue: String },
}

pub const ROWS_NAMES: [&str; 5] = ["acc", "old", "g", "r", "b"];

pub fn rows_epilogue(text: &str) -> Result<crate::expr::Expr, String> {
    let e = crate::expr::Expr::parse(text)?;
    let mut names = Vec::new();
    e.names(&mut names);
    if let Some(n) = names.iter().find(|n| !ROWS_NAMES.contains(&n.as_str())) {
        return Err(format!("a rows gemv epilogue reads {}, not {n:?}", ROWS_NAMES.join(", ")));
    }
    Ok(e)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GemvKernel {
    pub name: String,
    pub target: Target,
    pub op: Gemv,
}

impl GemvKernel {
    pub fn new(t: &Target, name: &str, op: Gemv) -> Result<GemvKernel, String> {
        let k = GemvKernel { name: name.to_string(), target: *t, op };
        k.validate()?;
        Ok(k)
    }

    pub fn validate(&self) -> Result<(), String> {
        let msl_ok = match &self.op {
            Gemv::Linear { decoder, .. } | Gemv::Norm { decoder, .. } | Gemv::GateUpAct { decoder } => {
                matches!(crate::gemm::WeightFormat::from_decoder(decoder), Some(crate::gemm::WeightFormat::Bf16 | crate::gemm::WeightFormat::Ggml | crate::gemm::WeightFormat::Affine(_)))
            }
            _ => false,
        };
        let language_ok = match self.target.language {
            Language::Cuda => true,
            Language::Msl => msl_ok,
            _ => false,
        };
        if !language_ok {
            return Err(format!("{}: gemv has no {:?} lowering", self.name, self.target.language));
        }
        if self.name.is_empty() || !self.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(format!("kernel name {:?} is not an identifier", self.name));
        }
        let ok = match &self.op {
            Gemv::Linear { decoder, n, k, .. } | Gemv::Tiled { decoder, n, k, .. } => {
                if let Some(a) = crate::dequant::Affine::from_name(decoder) {
                    a.validate(*k).map_err(|e| format!("{}: {e}", self.name))?;
                }
                !decoder.is_empty() && *n > 0 && *k > 0
            }
            Gemv::Norm { decoder, n, .. } => !decoder.is_empty() && *n > 0,
            Gemv::GateUpAct { decoder } => !decoder.is_empty(),
            Gemv::Bf16Rows { n, k } => *n > 0 && k.is_multiple_of(8),
            Gemv::Rows { n, k, epilogue } => {
                rows_epilogue(epilogue).map_err(|e| format!("{}: {e}", self.name))?;
                *n > 0 && *k > 0 && k.is_multiple_of(8)
            }
        };
        if !ok {
            return Err(format!("{}: bad gemv shape {:?}", self.name, self.op));
        }
        Ok(())
    }

    pub fn threads(&self) -> u32 {
        match self.op {
            Gemv::Bf16Rows { .. } | Gemv::Rows { .. } => BA_ROWS_THREADS,
            _ => GEMV_THREADS,
        }
    }

    pub fn args(&self) -> Option<&'static [&'static str]> {
        match self.op {
            Gemv::Linear { .. } => Some(gemv_params(false, false)),
            Gemv::Norm { .. } => Some(gemv_params(true, false)),
            Gemv::GateUpAct { .. } => Some(gemv_params(true, true)),
            Gemv::Tiled { .. } | Gemv::Bf16Rows { .. } | Gemv::Rows { .. } => None,
        }
    }

    #[cfg(feature = "msl")]
    pub fn msl(&self) -> Result<crate::msl_gemv::MslGemv, String> {
        use crate::gemm::{Epilogue, WeightFormat};
        use crate::msl_gemv::{MslGemvSpec, Weights};
        self.validate()?;
        let (decoder, n, k, bias, epilogue, normed) = match &self.op {
            Gemv::Linear { decoder, n, k, bias, residual } => (decoder, *n, *k, *bias, if *residual { Epilogue::Residual } else { Epilogue::Store }, false),
            Gemv::Norm { decoder, n, bias } => (decoder, *n, 0, *bias, Epilogue::Store, true),
            Gemv::GateUpAct { decoder } => (decoder, 0, 0, false, Epilogue::Act, true),
            _ => return Err(format!("{}: gemv has no Msl lowering", self.name)),
        };
        let weights = match WeightFormat::from_decoder(decoder) {
            Some(WeightFormat::Bf16) => Weights::Bf16,
            Some(WeightFormat::Affine(a)) => Weights::Affine(a),
            _ => Weights::Ggml,
        };
        let rows = if epilogue == Epilogue::Act { 2 } else { crate::msl_gemv::rows_per_simdgroup(weights, n) };
        let prologue = if normed { crate::heavy::norm_prologue() } else { Vec::new() };
        crate::msl_gemv::emit(&self.target, &MslGemvSpec { name: self.name.clone(), weights, n, k, rows, prologue, epilogue, bias, act: crate::Activation::Silu })
    }

    pub fn describe(&self) -> String {
        format!("{}\ngemv {} threads={}\n  {:?}", self.target.describe(), self.name, self.threads(), self.op)
    }

    pub fn hash(&self) -> String {
        fnv(self.describe().bytes())
    }

    pub fn emit(&self) -> Result<String, String> {
        self.validate()?;
        if self.target.language == Language::Msl {
            return Ok(self.msl()?.source);
        }
        let name = &self.name;
        Ok(match &self.op {
            Gemv::Linear { decoder, n, k, bias, residual } => format!(
                "extern \"C\" __global__ void {name}(const void* w, const float* s, const float* b, const float* x, float* out) {{\n    linear_w<{decoder}, {n}, {k}, {bias}, {residual}>(w, s, b, x, out);\n}}\n\n"
            ),
            Gemv::Tiled { decoder, n, k, bias, residual } => format!(
                "extern \"C\" __global__ void {name}(const void* w, const float* s, const float* b, const float* x, float* out, int tokens) {{\n    gemm<{n}, {k}, {bias}, {residual}, {decoder}>(w, s, b, x, out, tokens);\n}}\n\n"
            ),
            Gemv::Norm { decoder, n, bias } => format!(
                "extern \"C\" __global__ void {name}(const void* w, const float* s, const float* b, const float* x, const float* nw, float* out) {{\n    linear_norm<{decoder}, {n}, {bias}>(w, s, b, x, nw, out);\n}}\n\n"
            ),
            Gemv::GateUpAct { decoder } => format!(
                "extern \"C\" __global__ void {name}(const void* w, const float* s, const float* x, const float* nw, float* out) {{\n    gate_up_act_norm<{decoder}>(w, s, x, nw, out);\n}}\n\n"
            ),
            Gemv::Bf16Rows { n, k } => bf16_rows(name, *n, *k),
            Gemv::Rows { k, epilogue, .. } => planes_rows(name, *k, &rows_epilogue(epilogue)?)?,
        })
    }
}

pub fn gemv_hash(kernels: &[GemvKernel]) -> String {
    fnv(kernels.iter().flat_map(|k| k.hash().into_bytes().into_iter().chain(std::iter::once(0))))
}

pub fn emit_gemvs(kernels: &[GemvKernel]) -> Result<crate::KirSource, String> {
    let mut out = String::new();
    let mut affines: Vec<crate::dequant::Affine> = Vec::new();
    for k in kernels {
        let decoder = match &k.op {
            Gemv::Linear { decoder, .. } | Gemv::Norm { decoder, .. } | Gemv::GateUpAct { decoder } | Gemv::Tiled { decoder, .. } => decoder.as_str(),
            _ => continue,
        };
        if let Some(a) = crate::dequant::Affine::from_name(decoder)
            && k.target.language == Language::Cuda
            && !affines.contains(&a)
        {
            affines.push(a);
        }
    }
    if !affines.is_empty() {
        out.push_str(&crate::cuda::affine_half_helper());
        out.push_str(&crate::cuda::affine_dequant_kernel());
        for a in &affines {
            out.push_str(&crate::cuda::affine_decoder(a));
        }
    }
    for k in kernels {
        out.push_str(&k.emit()?);
    }
    Ok(crate::KirSource::emitted(out))
}

fn planes_rows(name: &str, k: usize, epilogue: &crate::expr::Expr) -> Result<String, String> {
    let m = BA_ROWS_MAX_TOKENS;
    let t = BA_ROWS_THREADS;
    let warps = t / 32;
    let chunks = k / 8;
    let mut names = Vec::new();
    epilogue.names(&mut names);
    let value = epilogue.subst(&|v| Some(crate::expr::Expr::Raw(format!("e_{v}")))).map_err(|e| e.to_string())?.lower(crate::layout::Dialect::Cuda, &[])?;
    let mut loads = String::new();
    for v in &names {
        loads.push_str(&match v.as_str() {
            "acc" => "        float e_acc = v;\n".to_string(),
            "old" => "        float e_old = *o;\n".to_string(),
            "g" => "        float e_g = aux[m * (size_t)aux_stride + row];\n".to_string(),
            "b" => "        float e_b = bias[row];\n".to_string(),
            _ => "        float e_r = aux[m * (size_t)aux_stride];\n".to_string(),
        });
    }
    let bias = if names.iter().any(|n| n == "b") { ", const float* bias" } else { "" };
    Ok(format!(
        "extern \"C\" __global__ void {name}(const unsigned short* w, const unsigned short* xh, const unsigned short* xl, float* out,
                                       const float* aux, int tokens, int out_stride, int aux_stride{bias}) {{
    __shared__ float part[{warps}][{m}];
    int row = blockIdx.x;
    int m0 = blockIdx.y * {m};
    int chunk = min(tokens - m0, {m});
    int tid = threadIdx.x;
    float acc[{m}];
#pragma unroll
    for (int m = 0; m < {m}; m++) acc[m] = 0.0f;
    const uint4* wr = (const uint4*)(w + (size_t)row * {k});
    for (int i = tid; i < {chunks}; i += {t}) {{
        uint4 q = wr[i];
        float wf[8];
        unsigned words[4] = {{q.x, q.y, q.z, q.w}};
#pragma unroll
        for (int j = 0; j < 4; j++) {{
            wf[2 * j] = __uint_as_float(words[j] << 16);
            wf[2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u);
        }}
#pragma unroll
        for (int m = 0; m < {m}; m++) {{
            if (m < chunk) {{
                uint4 h = ((const uint4*)(xh + (size_t)(m0 + m) * {k}))[i];
                uint4 l = ((const uint4*)(xl + (size_t)(m0 + m) * {k}))[i];
                unsigned hw[4] = {{h.x, h.y, h.z, h.w}};
                unsigned lw[4] = {{l.x, l.y, l.z, l.w}};
                float a = acc[m];
#pragma unroll
                for (int j = 0; j < 4; j++) {{
                    a += wf[2 * j] * (__uint_as_float(hw[j] << 16) + __uint_as_float(lw[j] << 16));
                    a += wf[2 * j + 1] * (__uint_as_float(hw[j] & 0xffff0000u) + __uint_as_float(lw[j] & 0xffff0000u));
                }}
                acc[m] = a;
            }}
        }}
    }}
#pragma unroll
    for (int m = 0; m < {m}; m++) {{
        float v = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if ((tid & 31) == 0) part[tid >> 5][m] = v;
    }}
    __syncthreads();
    if (tid < chunk) {{
        float v = 0.0f;
#pragma unroll
        for (int wp = 0; wp < {warps}; wp++) v += part[wp][tid];
        size_t m = m0 + tid;
        float* o = out + m * (size_t)out_stride + row;
{loads}        *o = {value};
    }}
}}

"
    ))
}

fn bf16_rows(name: &str, n: usize, k: usize) -> String {
    let m = BA_ROWS_MAX_TOKENS;
    let t = BA_ROWS_THREADS;
    let warps = t / 32;
    let chunks = k / 8;
    format!(
        "extern \"C\" __global__ void {name}(const bf16_t* w, const float* s, const float* b, const bf16_t* xh, const bf16_t* xl,
                                       float* out, const bf16_t* dummy_hi, const bf16_t* dummy_lo, int tokens) {{
    __shared__ float part[{warps}][{m}];
    int row = blockIdx.x;
    int m0 = blockIdx.y * {m};
    int chunk = min(tokens - m0, {m});
    int tid = threadIdx.x;
    float acc[{m}];
#pragma unroll
    for (int m = 0; m < {m}; m++) acc[m] = 0.0f;
    const uint4* wr = (const uint4*)(w + (size_t)row * {k});
    for (int i = tid; i < {chunks}; i += {t}) {{
        uint4 q = wr[i];
        float wf[8];
        unsigned words[4] = {{q.x, q.y, q.z, q.w}};
#pragma unroll
        for (int j = 0; j < 4; j++) {{
            wf[2 * j] = __uint_as_float(words[j] << 16);
            wf[2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u);
        }}
#pragma unroll
        for (int m = 0; m < {m}; m++) {{
            if (m < chunk) {{
                uint4 h = ((const uint4*)(xh + (size_t)(m0 + m) * {k}))[i];
                uint4 l = ((const uint4*)(xl + (size_t)(m0 + m) * {k}))[i];
                unsigned hw[4] = {{h.x, h.y, h.z, h.w}};
                unsigned lw[4] = {{l.x, l.y, l.z, l.w}};
                float a = acc[m];
#pragma unroll
                for (int j = 0; j < 4; j++) {{
                    a += wf[2 * j] * (__uint_as_float(hw[j] << 16) + __uint_as_float(lw[j] << 16));
                    a += wf[2 * j + 1] * (__uint_as_float(hw[j] & 0xffff0000u) + __uint_as_float(lw[j] & 0xffff0000u));
                }}
                acc[m] = a;
            }}
        }}
    }}
#pragma unroll
    for (int m = 0; m < {m}; m++) {{
        float v = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if ((tid & 31) == 0) part[tid >> 5][m] = v;
    }}
    __syncthreads();
    if (tid < chunk) {{
        float v = 0.0f;
#pragma unroll
        for (int wp = 0; wp < {warps}; wp++) v += part[wp][tid];
        out[(size_t)(m0 + tid) * {n} + row] = v;
    }}
}}

"
    )
}
