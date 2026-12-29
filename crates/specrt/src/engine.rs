use crate::chat::ChatTemplate;
use crate::runtime::{Runtime, Sampling};
use crate::spec::{BackendChoice, Spec};
use crate::weights::find_in_snapshot;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::Path;
use tokenizers::Tokenizer;

pub const DEFAULT_CTX: usize = 2048;
pub const UNTIL_FULL: usize = usize::MAX;

pub fn model_max_context(spec: &Spec) -> Option<usize> {
    let native = native_max_context(spec)?;
    Some(native * spec.runtime.rope_extension.map_or(1, |e| e.factor.max(1) as usize))
}

pub fn native_max_context(spec: &Spec) -> Option<usize> {
    if crate::gguf::holds_gguf_tables(&spec.repo) {
        let g = crate::gguf::Gguf::open(Path::new(&spec.repo)).ok()?;
        return g.count(&format!("{}.context_length", g.architecture().ok()?));
    }
    let direct = Path::new(&spec.repo).join("config.json");
    let path = if direct.is_file() { direct } else { find_in_snapshot(&spec.repo, "config.json").ok()? };
    context_from_config(&std::fs::read_to_string(path).ok()?)
}

pub fn context_from_config(json: &str) -> Option<usize> {
    let v: Value = serde_json::from_str(json).ok()?;
    v["text_config"]["max_position_embeddings"].as_u64().or(v["max_position_embeddings"].as_u64()).map(|n| n as usize)
}

pub fn apply_rope_extension(spec: &Spec) -> Result<Spec> {
    let mut s = spec.clone();
    let Some(ext) = s.runtime.rope_extension.take().filter(|e| e.factor > 1) else {
        return Ok(s);
    };
    anyhow::ensure!(s.rope.scaling.is_none(), "rope_extension cannot be applied: {} already declares rope scaling", s.name);
    let native = native_max_context(spec).context("rope_extension needs the model's max_position_embeddings, which could not be read")?;
    let factor = ext.factor as f64;
    s.rope.scaling = Some(crate::spec::RopeScaling {
        kind: crate::spec::RopeScalingKind::Yarn,
        factor,
        low_freq_factor: None,
        high_freq_factor: None,
        original_max_positions: Some(native as f64),
        yarn: Some(crate::spec::Yarn { beta_fast: 32.0, beta_slow: 1.0, attention_factor: crate::spec::yarn_mscale(factor, 1.0), truncate: true }),
        longrope: None,
    });
    Ok(s)
}

pub fn limit_context(requested: usize, model_max: Option<usize>) -> Result<usize> {
    if let Some(max) = model_max
        && requested > max
    {
        bail!("a context of {requested} tokens is above the {max} this model supports (max_position_embeddings in its config)");
    }
    Ok(requested)
}

pub fn output_budget(requested: usize, prompt: usize, ctx: usize, reserve: usize, defaults: &SamplingDefaults) -> usize {
    if requested != UNTIL_FULL {
        return requested;
    }
    let room = ctx.saturating_sub(prompt + reserve).max(1);
    let configured = defaults.max_new_tokens.or(defaults.max_length.map(|n| n.saturating_sub(prompt).max(1)));
    configured.map_or(room, |n| n.min(room))
}

pub fn native_spec(mut spec: Spec, max_ctx: Option<usize>, runtime: Option<&crate::spec::RuntimeOptions>) -> Result<(Spec, usize)> {
    if let Some(r) = runtime {
        spec.runtime = r.clone();
    }
    let max_ctx = limit_context(max_ctx.unwrap_or(DEFAULT_CTX), model_max_context(&spec))?;
    Ok((spec.for_kv_context(max_ctx), max_ctx))
}

pub fn native_modules(spec: &Spec, max_ctx: Option<usize>, runtime: Option<&crate::spec::RuntimeOptions>, target: &kir::Target) -> Result<Vec<crate::codegen::Module>> {
    let (spec, max_ctx) = native_spec(spec.clone(), max_ctx, runtime)?;
    crate::runtime::load_modules(&spec, crate::runtime::Layout::contiguous(max_ctx, 1), target)
}

pub fn resolve_spec(model: &str) -> Result<Spec> {
    if model.ends_with(".toml") || model.ends_with(".kir") {
        let mut spec = Spec::load(Path::new(model))?;
        complete_spec(&mut spec)?;
        return Ok(spec);
    }
    if crate::gguf::holds_gguf_tables(model) {
        let mut spec = crate::gguf::Gguf::open(Path::new(model))?.spec().with_context(|| model.to_string())?;
        spec.repo = model.to_string();
        return Ok(spec);
    }
    let config = find_in_snapshot(model, "config.json")?;
    let mut spec = Spec::from_hf_config_serving(&std::fs::read_to_string(&config)?).with_context(|| model.to_string())?;
    spec.repo = model.to_string();
    spec.name = model.rsplit('/').next().unwrap_or(model).to_lowercase();
    if spec.mtp.is_some()
        && let Ok(ck) = crate::weights::Checkpoint::for_repo(model)
    {
        ck.renamed(&spec.tensors).drop_absent_mtp(&mut spec);
    }
    Ok(spec)
}

pub fn complete_spec(spec: &mut Spec) -> Result<()> {
    if crate::gguf::holds_gguf_tables(&spec.repo) || spec.vision.is_some() {
        if Path::new(&spec.repo).extension().is_some_and(|e| e == crate::basalt::EXTENSION) && Path::new(&spec.repo).exists() {
            crate::gguf::Gguf::open(Path::new(&spec.repo))?.adopt_pack(spec)?;
        }
        return Ok(());
    }
    if let Ok(path) = find_in_snapshot(&spec.repo, "config.json") {
        spec.complete_from_checkpoint_config(&std::fs::read_to_string(path)?)?;
    }
    Ok(())
}

const END_OF_TURN: [&str; 6] = ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<end_of_turn>", "<|endoftext|>", "</s>"];

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingDefaults {
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub max_new_tokens: Option<usize>,
    pub max_length: Option<usize>,
}

impl SamplingDefaults {
    pub fn from_generation_config(text: Option<&str>) -> Self {
        let Some(v) = text.and_then(|t| serde_json::from_str::<Value>(t).ok()) else { return Self::default() };
        SamplingDefaults {
            temperature: match v["do_sample"].as_bool() {
                Some(false) => Some(0.0),
                _ => v["temperature"].as_f64().map(|n| n as f32),
            },
            top_k: v["top_k"].as_u64().map(|n| n as u32),
            top_p: v["top_p"].as_f64().map(|n| n as f32),
            min_p: v["min_p"].as_f64().map(|n| n as f32),
            max_new_tokens: v["max_new_tokens"].as_u64().map(|n| n as usize),
            max_length: v["max_length"].as_u64().map(|n| n as usize),
        }
    }
}

pub fn stop_ids(generation_config: Option<&str>, tokenizer_config: Option<&str>, lookup: &dyn Fn(&str) -> Option<u32>) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    if let Some(v) = generation_config.and_then(|t| serde_json::from_str::<Value>(t).ok()) {
        match &v["eos_token_id"] {
            Value::Number(n) => out.extend(n.as_u64().map(|n| n as u32)),
            Value::Array(a) => out.extend(a.iter().filter_map(|n| n.as_u64().map(|n| n as u32))),
            _ => {}
        }
    }
    if let Some(v) = tokenizer_config.and_then(|t| serde_json::from_str::<Value>(t).ok()) {
        let eos = match &v["eos_token"] {
            Value::String(s) => Some(s.clone()),
            Value::Object(o) => o.get("content").and_then(Value::as_str).map(String::from),
            _ => None,
        };
        out.extend(eos.as_deref().and_then(lookup));
        let template = v["chat_template"].to_string();
        for marker in END_OF_TURN {
            if template.contains(marker) {
                out.extend(lookup(marker));
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureKind {
    UnsupportedArchitecture,
    ModelNotFound,
    Failed,
}

pub fn failure_kind(err: &anyhow::Error) -> FailureKind {
    let lower = format!("{err:#}").to_lowercase();
    if lower.contains("not supported") {
        FailureKind::UnsupportedArchitecture
    } else if lower.contains("no config.json") || lower.contains("no model.safetensors") || lower.contains("no such file") {
        FailureKind::ModelNotFound
    } else {
        FailureKind::Failed
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Reply {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub peak_device_bytes: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PromptLogits {
    pub tokens: Vec<u32>,
    pub vocab: usize,
    pub values: Vec<f32>,
}

pub(crate) struct Assets {
    pub spec: Spec,
    pub tokenizer: Tokenizer,
    pub chat: Option<ChatTemplate>,
    pub stop: Vec<u32>,
    pub sampling: SamplingDefaults,
    pub media: Option<crate::vision::MediaAssets>,
    pub config_has_vision: bool,
}

pub fn without_truncation(mut tokenizer: Tokenizer) -> Result<Tokenizer> {
    tokenizer.with_truncation(None).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    Ok(tokenizer)
}

impl Assets {
    fn from_gguf(spec: Spec) -> Result<Self> {
        let g = crate::gguf::Gguf::open(Path::new(&spec.repo))?;
        let tokenizer: Tokenizer = std::str::FromStr::from_str(&g.tokenizer_json()?).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
        let tokenizer = without_truncation(tokenizer)?;
        let tok_cfg = g.tokenizer_config_json();
        let chat = match &tok_cfg {
            Some(c) => ChatTemplate::from_files(c, None)?,
            None => None,
        };
        let gen_cfg = g.generation_config_json();
        let stop = stop_ids(Some(&gen_cfg), tok_cfg.as_deref(), &|t| tokenizer.token_to_id(t));
        let media = media_assets(&spec, &tokenizer)?;
        let config_has_vision = spec.vision.is_some();
        Ok(Assets { spec, tokenizer, chat, stop, sampling: SamplingDefaults::default(), media, config_has_vision })
    }

    pub fn load(model: &str) -> Result<Self> {
        Self::for_spec(model, resolve_spec(model)?)
    }

    pub fn for_spec(model: &str, spec: Spec) -> Result<Self> {
        if crate::gguf::holds_gguf_tables(model) {
            return Self::from_gguf(spec);
        }
        let tokenizer = Tokenizer::from_file(find_in_snapshot(&spec.repo, "tokenizer.json")?).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
        let tokenizer = without_truncation(tokenizer)?;
        let chat = match find_in_snapshot(&spec.repo, "tokenizer_config.json") {
            Ok(path) => {
                let jinja = find_in_snapshot(&spec.repo, "chat_template.jinja").ok().and_then(|p| std::fs::read_to_string(p).ok());
                ChatTemplate::from_files(&std::fs::read_to_string(path)?, jinja.as_deref())?
            }
            Err(_) => None,
        };
        let read = |f: &str| find_in_snapshot(&spec.repo, f).ok().and_then(|p| std::fs::read_to_string(p).ok());
        let sampling = SamplingDefaults::from_generation_config(read("generation_config.json").as_deref());
        let stop = stop_ids(read("generation_config.json").as_deref(), read("tokenizer_config.json").as_deref(), &|t| tokenizer.token_to_id(t));
        let media = media_assets(&spec, &tokenizer)?;
        let config_has_vision = read("config.json").and_then(|c| serde_json::from_str::<Value>(&c).ok()).is_some_and(|c| c.get("vision_config").is_some_and(|v| v.is_object()));
        Ok(Assets { spec, tokenizer, chat, stop, sampling, media, config_has_vision })
    }

    pub fn tokens(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.tokenizer.encode(text, false).map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn encode_messages(&self, messages: &[Value], template: Option<&Value>) -> Result<Vec<u32>> {
        let text = render_prompt(self.chat.as_ref(), messages, template)?;
        self.tokens(&text)
    }

    pub fn encode_media_messages(
        &self,
        messages: &[Value],
        template: Option<&Value>,
        items: &[crate::vision::MediaItem],
        budget: crate::vision::MediaBudget,
    ) -> Result<(Vec<u32>, Vec<crate::sched::MediaInput>, usize)> {
        let media = self.media.as_ref().context("the model has no vision_config")?;
        let processed = media.process(items, budget)?;
        let text = render_prompt(self.chat.as_ref(), &strip_media_urls(messages), template)?;
        let expanded = media.expand(&text, &processed)?;
        let ids = self.tokens(&expanded)?;
        let vision_tokens = ids.iter().filter(|&&t| t == media.ids.image || t == media.ids.video).count();
        let inputs = processed.into_iter().zip(items).map(|(processed, item)| crate::sched::MediaInput { processed, hash: item.hash }).collect();
        Ok((ids, inputs, vision_tokens))
    }
}

fn ensure_media(ok: bool) -> Result<()> {
    if ok { Ok(()) } else { bail!("the model does not accept image or video input") }
}

pub fn strip_media_urls(messages: &[Value]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| {
            let mut m = m.clone();
            if let Some(parts) = m.get_mut("content").and_then(Value::as_array_mut) {
                for p in parts.iter_mut() {
                    match p["type"].as_str() {
                        Some("image_url") => *p = serde_json::json!({"type": "image"}),
                        Some("video_url") => *p = serde_json::json!({"type": "video"}),
                        _ => {}
                    }
                }
            }
            m
        })
        .collect()
}

fn media_assets(spec: &Spec, tokenizer: &Tokenizer) -> Result<Option<crate::vision::MediaAssets>> {
    use crate::vision::{MediaAssets, MediaTokens, Preprocessor};
    let Some(vision) = &spec.vision else { return Ok(None) };
    let read = |f: &str| find_in_snapshot(&spec.repo, f).ok().and_then(|p| std::fs::read_to_string(p).ok());
    if vision.config.padded() {
        let text = |id: u32| tokenizer.id_to_token(id).with_context(|| format!("no token {id}"));
        let padded = crate::vision_padded::PaddedConfig::from_vision(&vision.config)?;
        let tokens =
            MediaTokens { image: text(vision.tokens.image)?, video: String::new(), start: String::new(), end: String::new(), placeholder: vision.config.placeholder.clone(), ..MediaTokens::default() };
        return Ok(Some(MediaAssets { image: Preprocessor::unused(), video: Preprocessor::unused(), tokens, ids: vision.tokens.clone(), tiles: None, padded: Some(padded) }));
    }
    if vision.config.tile_grid() {
        let Some(image) = read("preprocessor_config.json") else { return Ok(None) };
        let text = |id: u32| tokenizer.id_to_token(id).with_context(|| format!("no token {id}"));
        let config = crate::vision::TileConfig::from_json(&image)?;
        let pan_and_scan = spec.runtime.vision.pan_and_scan.then(|| config.pan_and_scan());
        let tokens = MediaTokens {
            image: text(vision.tokens.image)?,
            video: String::new(),
            start: text(vision.tokens.start)?,
            end: text(vision.tokens.end)?,
            placeholder: vision.config.placeholder.clone(),
            wrap: vision.config.wrap.clone(),
            tile_tokens: vision.config.tokens_per_tile(),
            grid: match vision.config.grid_tokens.as_slice() {
                [x, y, g] => Some(crate::vision::GridTokens { tile_x: x.clone(), tile_y: y.clone(), global: g.clone() }),
                _ => None,
            },
        };
        let tiles = crate::vision::TileAssets { config, patch: vision.config.patch_size, pan_and_scan, canvas: vision.config.tiled() };
        return Ok(Some(MediaAssets { image: Preprocessor::unused(), video: Preprocessor::unused(), tokens, ids: vision.tokens.clone(), tiles: Some(tiles), padded: None }));
    }
    let (Some(image), Some(video)) = (read("preprocessor_config.json"), read("video_preprocessor_config.json")) else { return Ok(None) };
    let text = |id: u32| tokenizer.id_to_token(id).with_context(|| format!("no token {id}"));
    let tokens = MediaTokens { image: text(vision.tokens.image)?, video: text(vision.tokens.video)?, start: text(vision.tokens.start)?, end: text(vision.tokens.end)?, ..MediaTokens::default() };
    Ok(Some(MediaAssets { image: Preprocessor::from_json(&image)?, video: Preprocessor::from_json(&video)?, tokens, ids: vision.tokens.clone(), tiles: None, padded: None }))
}

pub fn render_prompt(chat: Option<&ChatTemplate>, messages: &[Value], template: Option<&Value>) -> Result<String> {
    match (chat, template) {
        (Some(t), Some(vars)) => t.render_with(messages, vars),
        _ => Ok(messages.iter().filter_map(|m| m["content"].as_str()).collect::<Vec<_>>().join("\n\n")),
    }
}

enum Device {
    Cuda(Runtime),
    #[cfg(feature = "wgpu")]
    Wgpu(crate::backends::dense::Dense<crate::backends::wgpu::Wgpu>),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(crate::backends::dense::Dense<crate::backends::metal::Metal>),
}

impl Device {
    fn load(spec: &Spec, max_ctx: usize) -> Result<Self> {
        match spec.runtime.backend {
            BackendChoice::Cuda => Ok(Device::Cuda(Runtime::load(spec, max_ctx)?)),
            BackendChoice::Wgpu => Self::wgpu(spec, max_ctx),
            BackendChoice::Metal => Self::metal(spec, max_ctx),
            BackendChoice::Auto if !crate::hardware::cuda_present() => Self::wgpu(spec, max_ctx),
            BackendChoice::Auto => match Runtime::load(spec, max_ctx) {
                Ok(rt) => Ok(Device::Cuda(rt)),
                Err(cuda) => Self::wgpu(spec, max_ctx).map_err(|wgpu| cuda.context(format!("wgpu fallback failed too: {wgpu:#}"))),
            },
        }
    }

    #[cfg(feature = "wgpu")]
    fn wgpu(spec: &Spec, max_ctx: usize) -> Result<Self> {
        let be = crate::backends::wgpu::Wgpu::new(spec.runtime.cache_dir.clone().or_else(|| Some(crate::jit::default_cache_dir())))?;
        Ok(Device::Wgpu(crate::backends::dense::Dense::load(be, spec, max_ctx)?))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn metal(spec: &Spec, max_ctx: usize) -> Result<Self> {
        let options = crate::backends::metal::MetalOptions {
            keep_warm_s: spec.runtime.keep_warm_s,
            nocopy_weights: spec.runtime.nocopy_weights,
            working_set_limit: None,
            graphs: spec.runtime.metal_icb,
            pipeline_depth: spec.runtime.pipeline_depth,
        };
        let be = crate::backends::metal::Metal::with_options(spec.runtime.cache_dir.clone().or_else(|| Some(crate::jit::default_cache_dir())), options)?;
        Ok(Device::Metal(crate::backends::dense::Dense::load(be, spec, max_ctx)?))
    }

    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    fn metal(_: &Spec, _: usize) -> Result<Self> {
        bail!("backend metal was requested but this build has no Metal support (macOS, build with --features metal)")
    }

    #[cfg(not(feature = "wgpu"))]
    fn wgpu(_: &Spec, _: usize) -> Result<Self> {
        bail!("backend wgpu was requested but this build has no wgpu support (build with --features wgpu)")
    }

    fn generate_with(&mut self, prompt: &[u32], new_tokens: usize, sampling: Sampling, stop: &[u32], chunked: bool, on_tokens: &mut dyn FnMut(&[u32]) -> bool) -> Result<crate::runtime::Generation> {
        match self {
            Device::Cuda(r) => r.generate_with(prompt, new_tokens, sampling, stop, chunked, on_tokens),
            #[cfg(feature = "wgpu")]
            Device::Wgpu(d) => d.generate_with(prompt, new_tokens, sampling, stop, chunked, on_tokens),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Device::Metal(d) => d.generate_with(prompt, new_tokens, sampling, stop, chunked, on_tokens),
        }
    }

    fn has_vision(&self) -> bool {
        match self {
            Device::Cuda(r) => r.has_vision(),
            #[cfg(feature = "wgpu")]
            Device::Wgpu(_) => false,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Device::Metal(_) => false,
        }
    }

    fn set_media(&mut self, plan: Option<&crate::vision::MediaPlan>) -> Result<()> {
        match self {
            Device::Cuda(r) => r.set_media(0, plan),
            #[cfg(feature = "wgpu")]
            Device::Wgpu(_) => bail!("the wgpu backend has no vision encoder"),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Device::Metal(_) => bail!("the metal backend has no vision encoder"),
        }
    }

    fn plan_media(&mut self, prompt: &[u32], media: &[crate::sched::MediaInput]) -> Result<std::sync::Arc<crate::vision::MediaPlan>> {
        match self {
            Device::Cuda(r) => r.plan_media(prompt, media),
            #[cfg(feature = "wgpu")]
            Device::Wgpu(_) => bail!("the wgpu backend has no vision encoder"),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Device::Metal(_) => bail!("the metal backend has no vision encoder"),
        }
    }

    fn prompt_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        match self {
            Device::Cuda(r) => r.prompt_logits(tokens),
            #[cfg(feature = "wgpu")]
            Device::Wgpu(d) => d.prompt_logits(tokens),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Device::Metal(d) => d.prompt_logits(tokens),
        }
    }
}

pub struct Engine {
    spec: Spec,
    tokenizer: Tokenizer,
    chat: Option<ChatTemplate>,
    runtime: Device,
    max_ctx: usize,
    stop: Vec<u32>,
    sampling: SamplingDefaults,
    media: Option<crate::vision::MediaAssets>,
}

impl Engine {
    pub fn load(model: &str, max_ctx: Option<usize>) -> Result<Self> {
        Self::load_with(model, max_ctx, None)
    }

    pub fn load_with_progress(model: &str, max_ctx: Option<usize>, runtime: Option<&crate::spec::RuntimeOptions>, progress: Option<crate::progress::Sink>) -> Result<Self> {
        crate::progress::with_sink(progress, || Self::load_with(model, max_ctx, runtime))
    }

    pub fn load_with(model: &str, max_ctx: Option<usize>, runtime: Option<&crate::spec::RuntimeOptions>) -> Result<Self> {
        let Assets { spec, tokenizer, chat, stop, sampling, media, .. } = Assets::load(model)?;
        let (spec, max_ctx) = native_spec(spec, max_ctx, runtime)?;
        tracing::info!(model, spec = %spec.name, max_ctx, "loading model");
        let runtime = Device::load(&spec, max_ctx)?;
        Ok(Self { spec, tokenizer, chat, runtime, max_ctx, stop, sampling, media })
    }

    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    pub fn sampling_defaults(&self) -> SamplingDefaults {
        self.sampling
    }

    pub fn tool_format(&self) -> crate::chat::ToolFormat {
        self.chat.as_ref().map(|c| c.tool_format()).unwrap_or_default()
    }

    pub fn thinking(&self) -> crate::chat::Thinking {
        self.chat.as_ref().map(|c| c.thinking()).unwrap_or_default()
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn tokens(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.tokenizer.encode(text, false).map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn encode_messages(&self, messages: &[Value], template: Option<&Value>) -> Result<Vec<u32>> {
        let text = render_prompt(self.chat.as_ref(), messages, template)?;
        self.tokens(&text)
    }

    fn fits(&self, prompt: usize, max_tokens: usize) -> Result<()> {
        if prompt + max_tokens > self.max_ctx {
            bail!("prompt of {prompt} tokens plus {max_tokens} new tokens exceeds the context of {}", self.max_ctx);
        }
        Ok(())
    }

    pub fn generate(&mut self, prompt: &str, max_tokens: usize, sampling: Sampling) -> Result<Reply> {
        let ids = self.tokens(prompt)?;
        self.run(ids, max_tokens, sampling, false, &mut |_| true)
    }

    pub fn chat(&mut self, messages: &[Value], template: Option<&Value>, max_tokens: usize, sampling: Sampling, on_text: &mut dyn FnMut(&str) -> bool) -> Result<Reply> {
        let ids = self.encode_messages(messages, template)?;
        self.run(ids, max_tokens, sampling, true, on_text)
    }

    fn run(&mut self, ids: Vec<u32>, max_tokens: usize, sampling: Sampling, streaming: bool, on_text: &mut dyn FnMut(&str) -> bool) -> Result<Reply> {
        let max_tokens = output_budget(max_tokens, ids.len(), self.max_ctx, 0, &self.sampling);
        self.fits(ids.len(), max_tokens)?;
        let mut so_far: Vec<u32> = Vec::new();
        let mut sent = String::new();
        let tokenizer = &self.tokenizer;
        let skip = self.chat.as_ref().is_none_or(|c| c.skips_special_tokens());
        let stop: &[u32] = if streaming { &self.stop } else { &[] };
        let g = self.runtime.generate_with(&ids, max_tokens, sampling, stop, streaming, &mut |fresh| {
            so_far.extend_from_slice(fresh);
            match tokenizer.decode(&so_far, skip) {
                Ok(text) if text.len() > sent.len() && text.starts_with(&sent) && !text.ends_with('\u{fffd}') => {
                    let more = on_text(&text[sent.len()..]);
                    sent = text;
                    more
                }
                _ => true,
            }
        })?;
        let text = self.tokenizer.decode(&g.tokens, skip).map_err(|e| anyhow::anyhow!("decode: {e}"))?;
        if text.len() > sent.len() && text.starts_with(&sent) {
            on_text(&text[sent.len()..]);
        }
        Ok(Reply { text, prompt_tokens: ids.len(), completion_tokens: g.tokens.len(), prefill_secs: g.prefill_secs, decode_secs: g.decode_secs, peak_device_bytes: g.peak_device_bytes })
    }

    pub fn accepts_media(&self) -> bool {
        self.media.is_some() && self.runtime.has_vision()
    }

    pub fn chat_media(
        &mut self,
        messages: &[Value],
        template: Option<&Value>,
        items: &[crate::vision::MediaItem],
        budget: crate::vision::MediaBudget,
        max_tokens: usize,
        sampling: Sampling,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<(Reply, usize)> {
        ensure_media(self.accepts_media())?;
        let media = self.media.as_ref().context("the model has no vision_config")?;
        let processed = media.process(items, budget)?;
        let text = render_prompt(self.chat.as_ref(), &strip_media_urls(messages), template)?;
        let ids = self.tokens(&media.expand(&text, &processed)?)?;
        let vision_tokens = ids.iter().filter(|&&t| t == media.ids.image || t == media.ids.video).count();
        let inputs: Vec<crate::sched::MediaInput> = processed.into_iter().zip(items).map(|(processed, item)| crate::sched::MediaInput { processed, hash: item.hash }).collect();
        let plan = self.runtime.plan_media(&ids, &inputs)?;
        self.runtime.set_media(Some(&plan))?;
        let reply = self.run(ids, max_tokens, sampling, true, on_text);
        self.runtime.set_media(None)?;
        Ok((reply?, vision_tokens))
    }

    pub fn logits(&mut self, prompt: &str) -> Result<PromptLogits> {
        let tokens = self.tokens(prompt)?;
        let values = self.runtime.prompt_logits(&tokens)?;
        Ok(PromptLogits { tokens, vocab: self.spec.dims.vocab, values })
    }
}

pub struct MediaPrompt {
    pub ids: Vec<u32>,
    pub media: Vec<crate::sched::MediaInput>,
    pub vision_tokens: usize,
}

pub fn encode_media_prompt(model: &str, messages: &[Value], template: Option<&Value>, items: &[crate::vision::MediaItem]) -> Result<MediaPrompt> {
    encode_media_prompt_with(resolve_spec(model)?, messages, template, items)
}

pub fn encode_media_prompt_with(spec: Spec, messages: &[Value], template: Option<&Value>, items: &[crate::vision::MediaItem]) -> Result<MediaPrompt> {
    let assets = Assets::for_spec(&spec.repo.clone(), spec)?;
    let (ids, media, vision_tokens) = assets.encode_media_messages(messages, template, items, Default::default())?;
    Ok(MediaPrompt { ids, media, vision_tokens })
}

pub struct MediaPromptAssets {
    tokenizer: Tokenizer,
    media: crate::vision::MediaAssets,
}

impl MediaPromptAssets {
    pub fn encode(&self, templated: &str, items: &[crate::vision::MediaItem]) -> Result<(Vec<u32>, Vec<crate::sched::MediaInput>, usize)> {
        let processed = self.media.process(items, Default::default())?;
        let ids = self.tokenizer.encode(self.media.expand(templated, &processed)?, false).map_err(|e| anyhow::anyhow!("tokenize: {e}"))?.get_ids().to_vec();
        let vision = ids.iter().filter(|&&t| t == self.media.ids.image || t == self.media.ids.video).count();
        let inputs = processed.into_iter().zip(items).map(|(processed, item)| crate::sched::MediaInput { processed, hash: item.hash }).collect();
        Ok((ids, inputs, vision))
    }
}

pub fn media_prompt_assets(spec: &Spec) -> Result<MediaPromptAssets> {
    let (tokenizer, media) = if crate::gguf::holds_gguf_tables(&spec.repo) {
        let assets = Assets::from_gguf(spec.clone())?;
        (assets.tokenizer, assets.media)
    } else {
        let tokenizer = without_truncation(Tokenizer::from_file(find_in_snapshot(&spec.repo, "tokenizer.json")?).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?)?;
        let media = media_assets(spec, &tokenizer)?;
        (tokenizer, media)
    };
    let media = media.context("the model has no vision_config or preprocessor configs")?;
    Ok(MediaPromptAssets { tokenizer, media })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tokenizer_json_truncation_limit_does_not_cut_prompts() {
        let json = r#"{"version":"1.0","truncation":{"direction":"Right","max_length":8,"strategy":"LongestFirst","stride":0},"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"a":0,"[UNK]":1},"unk_token":"[UNK]"}}"#;
        let text = "a ".repeat(40);
        let cut: Tokenizer = std::str::FromStr::from_str(json).unwrap();
        assert_eq!(cut.encode(text.as_str(), false).unwrap().get_ids().len(), 8);
        let fixed = without_truncation(cut).unwrap();
        assert_eq!(fixed.encode(text.as_str(), false).unwrap().get_ids().len(), 40);
    }

    #[test]
    fn unsupported_model_types_are_reported_as_unsupported_architecture() {
        let e = anyhow::anyhow!("model_type gemma3 is not supported");
        assert_eq!(failure_kind(&e), FailureKind::UnsupportedArchitecture);
    }

    #[test]
    fn sampling_defaults_come_from_generation_config() {
        let d = SamplingDefaults::from_generation_config(Some(r#"{"top_k": 20, "top_p": 0.95, "temperature": 1.0}"#));
        assert_eq!(d, SamplingDefaults { top_k: Some(20), top_p: Some(0.95), temperature: Some(1.0), ..Default::default() });
        assert_eq!(SamplingDefaults::from_generation_config(None), SamplingDefaults::default());
    }

    #[test]
    fn a_generation_config_without_sampling_is_greedy() {
        let d = SamplingDefaults::from_generation_config(Some(r#"{"do_sample": false, "temperature": 0.6}"#));
        assert_eq!(d.temperature, Some(0.0));
        assert_eq!(SamplingDefaults::from_generation_config(Some("{}")).temperature, None);
    }

    #[test]
    fn the_model_config_sets_the_maximum_context() {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen3.8-27b.config.json")).unwrap();
        assert_eq!(context_from_config(&text), Some(262144));
        assert_eq!(context_from_config(r#"{"max_position_embeddings": 40960}"#), Some(40960));
        assert_eq!(context_from_config(r#"{"max_position_embeddings": 8, "text_config": {"max_position_embeddings": 99}}"#), Some(99));
        assert_eq!(limit_context(262144, Some(262144)).unwrap(), 262144);
        let e = limit_context(262145, Some(262144)).unwrap_err().to_string();
        assert!(e.contains("262144") && e.contains("max_position_embeddings"), "{e}");
    }

    #[test]
    fn an_omitted_max_tokens_runs_until_the_context_is_full() {
        let none = SamplingDefaults::default();
        assert_eq!(output_budget(UNTIL_FULL, 1000, 262144, 0, &none), 261144);
        assert_eq!(output_budget(UNTIL_FULL, 1000, 262144, 2, &none), 261142);
        assert_eq!(output_budget(300, 1000, 262144, 0, &none), 300);
        let cfg = SamplingDefaults::from_generation_config(Some(r#"{"max_new_tokens": 4096}"#));
        assert_eq!(output_budget(UNTIL_FULL, 1000, 262144, 0, &cfg), 4096);
        assert_eq!(output_budget(UNTIL_FULL, 1000, 2000, 0, &cfg), 1000);
        let len = SamplingDefaults::from_generation_config(Some(r#"{"max_length": 5000}"#));
        assert_eq!(output_budget(UNTIL_FULL, 1000, 262144, 0, &len), 4000);
    }

    #[test]
    fn kv_paging_and_flat_offsets_do_not_overflow_i32_at_262144() {
        let ctx = 262144usize;
        let pages = ctx.div_ceil(crate::codegen::PAGE);
        let slots = 33usize;
        assert!(((slots + 1) * pages) < i32::MAX as usize);
        assert!(ctx * 3 * (slots + 1) < i32::MAX as usize);
        let spec = Spec::from_hf_config(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen3.8-27b.config.json")).unwrap()).unwrap();
        let block_elems = crate::runtime::kv_block_bytes(&spec, 2) / 4;
        assert!(block_elems * pages < u32::MAX as usize * 4);
        assert!(spec.attention.kv_heads * ctx * spec.attention.head_dim < i32::MAX as usize);
    }

    #[test]
    fn stop_ids_come_from_generation_config_eos_and_the_template_end_of_turn() {
        let vocab = |t: &str| match t {
            "<|im_end|>" => Some(151645),
            "<|endoftext|>" => Some(151643),
            "<|eot_id|>" => Some(9),
            _ => None,
        };
        let gen_cfg = r#"{"eos_token_id": [151645, 151643]}"#;
        let tok_cfg = r#"{"eos_token": "<|im_end|>", "chat_template": "{{ '<|im_start|>' }}{{ m }}<|im_end|>"}"#;
        assert_eq!(stop_ids(Some(gen_cfg), Some(tok_cfg), &vocab), vec![151643, 151645]);
        let only_tok = r#"{"eos_token": {"content": "<|endoftext|>"}, "chat_template": "<|eot_id|>"}"#;
        assert_eq!(stop_ids(None, Some(only_tok), &vocab), vec![9, 151643]);
        assert_eq!(stop_ids(Some(r#"{"eos_token_id": 2}"#), None, &vocab), vec![2]);
    }

    #[test]
    fn a_missing_checkpoint_is_model_not_found() {
        let e = anyhow::anyhow!("no model.safetensors for x/y under /tmp");
        assert_eq!(failure_kind(&e), FailureKind::ModelNotFound);
    }

    #[test]
    fn a_spec_path_that_does_not_exist_fails_to_load_without_a_gpu() {
        let e = Engine::load("/nonexistent/model.toml", None).err().unwrap();
        assert_eq!(failure_kind(&e), FailureKind::ModelNotFound, "{e:#}");
    }

    #[test]
    fn spec_files_resolve_by_path() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/specs/qwen3-0.6b.kir");
        assert_eq!(resolve_spec(path).unwrap().repo, "Qwen/Qwen3-0.6B");
    }
}
