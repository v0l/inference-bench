use crate::jit;
use anyhow::{Result, anyhow, bail};
use kir::Language;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Emit {
    Text,
    Ptx,
    Cubin,
}

impl Emit {
    pub fn extension(self, language: Language) -> &'static str {
        match (self, language) {
            (Emit::Cubin, _) => "cubin",
            (Emit::Ptx, _) => "ptx",
            (Emit::Text, Language::Cuda) => "cu",
            (Emit::Text, Language::Hip) => "hip",
            (Emit::Text, Language::Wgsl) => "wgsl",
            (Emit::Text, Language::Msl) => "metal",
        }
    }
}

#[derive(Debug)]
pub struct Built {
    pub path: String,
    pub kernels: Vec<kir::Kernel>,
    pub language: Language,
    pub sm: Option<String>,
    pub options: Vec<String>,
    pub cuda: Option<kir::KirSource>,
    pub text: String,
    at: String,
}

pub fn source(path: &str, target: &str, sets: &[String]) -> Result<Built> {
    let lowered = kirlang::cli::kernels(path, target, sets).map_err(anyhow::Error::msg)?;
    let language = lowered.kernels[0].target.language;
    let located = |e: String| anyhow!(lowered.locate(path, &e));
    let (cuda, text) = if language == Language::Cuda {
        let source = kir::cuda::emit_module(&lowered.kernels).map_err(located)?;
        let text = source.as_str().to_string();
        (Some(source), text)
    } else {
        (None, kirlang::emit(&lowered.kernels).map_err(located)?)
    };
    let sm = (language == Language::Cuda).then(|| target.to_string());
    let options = if sm.is_some() { jit::engine_options() } else { Vec::new() };
    let at = lowered.locate(path, "");
    Ok(Built { path: path.to_string(), kernels: lowered.kernels, language, sm, options, cuda, text, at })
}

impl Built {
    pub fn output(&self, emit: Emit, jobs: usize) -> Result<Vec<u8>> {
        if emit == Emit::Text {
            return Ok(self.text.clone().into_bytes());
        }
        let (Some(source), Some(sm)) = (&self.cuda, &self.sm) else {
            bail!("{}there is no {} for a {:?} target, only CUDA targets have one: use --emit text", self.at, emit.extension(self.language), self.language);
        };
        crate::hardware::ensure_nvrtc(&jit::default_cache_dir())?;
        let out = match emit {
            Emit::Ptx => jit::ptx_for(source, sm).map(String::into_bytes),
            _ => jit::cubin_for(source, sm, jobs),
        };
        out.map_err(|e| anyhow!("{}{e:#}", self.at))
    }
}
