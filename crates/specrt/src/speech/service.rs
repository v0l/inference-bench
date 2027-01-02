use super::decode::Options;
use super::transcribe::{Engine, HostTranscriber, Transcriber, Transcript};
use anyhow::{Context, Result, anyhow};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::mpsc::{Sender, channel};

fn transducer_plan(config: &str) -> Option<Result<super::transducer::TransducerPlan>> {
    let config = serde_json::from_str(config).ok()?;
    super::transducer::claims(&config).then(|| super::transducer::plan(&config))
}

pub fn transducer_support(config: &str) -> Option<Result<String>> {
    transducer_plan(config).map(|p| p.map(|p| p.spec.name))
}

pub fn is_speech_config(config: &str) -> bool {
    if let Some(plan) = transducer_plan(config) {
        return plan.is_ok();
    }
    crate::spec::Spec::from_hf_config_speech(config).is_ok_and(|s| s.speech_decode.is_some())
}

pub fn resolve_dir(model: &str) -> Option<PathBuf> {
    if let Ok(pack) = pack_source(model) {
        return Some(pack);
    }
    let config = crate::weights::find_in_snapshot(model, "config.json").ok()?;
    is_speech_config(&std::fs::read_to_string(&config).ok()?).then(|| config.parent().map(Path::to_path_buf)).flatten()
}

pub fn pack_source(model: &str) -> Result<PathBuf> {
    let local = Path::new(model);
    if super::transducer::pack::is_pack(local) && local.is_file() {
        return Ok(local.to_path_buf());
    }
    let parts: Vec<&str> = model.split('/').collect();
    let (repo, variant) = match parts.len() {
        2 => (model.to_string(), None),
        3 => (parts[..2].join("/"), Some(parts[2])),
        _ => return Err(anyhow::anyhow!("a language pack is named org/name or org/name/variant, got {model}")),
    };
    let snapshots = crate::weights::hub_dir().join(format!("models--{}", repo.replace('/', "--"))).join("snapshots");
    let mut found = Vec::new();
    for entry in std::fs::read_dir(&snapshots).map_err(|e| anyhow::anyhow!("no hub snapshots for {repo}: {e}"))?.flatten() {
        crate::weights::collect_pack_files(&entry.path(), &mut found)?;
    }
    found.sort();
    if let Some(want) = variant {
        if let Some(pack) = found.iter().find(|p| super::transducer::pack::stem(p) == want) {
            return Ok(pack.clone());
        }
        return Err(anyhow::anyhow!("no language pack {want} in {repo}: {}", found.iter().map(|p| super::transducer::pack::stem(p).to_string()).collect::<Vec<_>>().join(", ")));
    }
    if found.len() == 1 {
        return Ok(found.into_iter().next().unwrap());
    }
    if found.is_empty() {
        return Err(anyhow::anyhow!("no language pack in {repo}"));
    }
    Err(anyhow::anyhow!("pick a language pack variant for {repo}: {}", found.iter().map(|p| super::transducer::pack::stem(p).to_string()).collect::<Vec<_>>().join(", ")))
}

pub fn resample(pcm: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || pcm.is_empty() || from == 0 || to == 0 {
        return pcm.to_vec();
    }
    let ratio = f64::from(from) / f64::from(to);
    let len = (pcm.len() as f64 / ratio).floor() as usize;
    if ratio > 1.0 {
        let half = ratio / 2.0;
        return (0..len)
            .map(|i| {
                let centre = (i as f64 + 0.5) * ratio;
                let lo = ((centre - half).floor().max(0.0) as usize).min(pcm.len() - 1);
                let hi = ((centre + half).ceil() as usize).clamp(lo + 1, pcm.len());
                pcm[lo..hi].iter().sum::<f32>() / (hi - lo) as f32
            })
            .collect();
    }
    (0..len)
        .map(|i| {
            let at = i as f64 * ratio;
            let lo = (at as usize).min(pcm.len() - 1);
            let hi = (lo + 1).min(pcm.len() - 1);
            let t = (at - lo as f64) as f32;
            pcm[lo] * (1.0 - t) + pcm[hi] * t
        })
        .collect()
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Request {
    pub language: Option<String>,
    pub prompt: String,
    pub temperature: Option<f64>,
    pub task: Option<String>,
}

pub const LANGUAGE_KEY: &str = "speech.language";
pub const TASK_KEY: &str = "speech.task";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Defaults {
    pub language: Option<String>,
    pub task: Option<String>,
}

impl Defaults {
    pub fn from_overrides(overrides: &std::collections::BTreeMap<String, serde_json::Value>) -> Defaults {
        let text = |k: &str| overrides.get(k).and_then(|v| v.as_str()).map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty());
        Defaults { language: text(LANGUAGE_KEY), task: text(TASK_KEY) }
    }

    pub fn fill(&self, mut request: Request) -> Request {
        if request.language.as_deref().is_none_or(|l| l.trim().is_empty()) {
            request.language = self.language.clone();
        }
        if request.task.is_none() {
            request.task = self.task.clone();
        }
        request
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Facts {
    pub name: String,
    pub multilingual: bool,
    pub languages: Vec<String>,
    pub tasks: Vec<String>,
    pub sample_rate: u32,
    pub window_seconds: f64,
}

pub fn facts(source: &Path) -> Result<Facts> {
    let dir = if super::transducer::pack::is_pack(source) { super::transducer::pack::materialize(source)? } else { source.to_path_buf() };
    let text = std::fs::read_to_string(dir.join("config.json")).with_context(|| format!("{}/config.json", dir.display()))?;
    if let Some(plan) = transducer_plan(&text) {
        let plan = plan?;
        return Ok(Facts {
            name: plan.spec.name.clone(),
            multilingual: plan.languages.len() > 1,
            languages: plan.languages.iter().map(|l| l.code.clone()).collect(),
            tasks: Vec::new(),
            sample_rate: plan.spec.rate as u32,
            window_seconds: plan.window_seconds(),
        });
    }
    let spec = crate::spec::Spec::from_hf_config_speech(&text)?;
    let decode = spec.speech_decode.clone().with_context(|| format!("the {} family declares no [speech.decode] section", spec.name))?;
    let rules = super::decode::Rules::open(&dir, &decode)?;
    let plan = super::graph::plan_dir(&dir)?;
    let mut languages: Vec<String> = rules.languages.keys().map(|k| k.trim_start_matches("<|").trim_end_matches("|>").to_string()).collect();
    languages.sort();
    let tasks = match rules.multilingual {
        true => rules.tasks.keys().cloned().collect(),
        false => Vec::new(),
    };
    Ok(Facts { name: spec.name, multilingual: rules.multilingual, languages, tasks, sample_rate: plan.mel.rate as u32, window_seconds: plan.mel.samples as f64 / plan.mel.rate })
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Segment {
    pub id: usize,
    pub seek: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub tokens: Vec<u32>,
    pub temperature: f64,
    pub avg_logprob: f64,
    pub compression_ratio: f64,
    pub no_speech_prob: f64,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Heard {
    pub text: String,
    pub language: Option<String>,
    pub task: String,
    pub duration: f64,
    pub segments: Vec<Segment>,
    pub tokens: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct ServiceInfo {
    pub name: String,
    pub sample_rate: u32,
    pub window_seconds: f64,
    pub device: String,
    pub multilingual: bool,
}

pub trait Transcribe {
    fn info(&self) -> ServiceInfo;
    fn transcribe(&mut self, pcm: &[f32], request: &Request) -> Result<Heard>;
}

pub struct Text {
    tokenizer: Option<tokenizers::Tokenizer>,
}

impl Text {
    pub fn open(dir: &Path) -> Result<Text> {
        let path = dir.join("tokenizer.json");
        let tokenizer = match path.exists() {
            true => Some(tokenizers::Tokenizer::from_file(&path).map_err(|e| anyhow!("{}: {e}", path.display()))?),
            false => None,
        };
        Ok(Text { tokenizer })
    }

    pub fn decode(&self, tokens: &[u32], eot: u32) -> Result<String> {
        let words: Vec<u32> = tokens.iter().copied().filter(|t| *t < eot).collect();
        match &self.tokenizer {
            Some(t) => t.decode(&words, true).map_err(|e| anyhow!("tokenizer: {e}")),
            None => Ok(String::new()),
        }
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let t = self.tokenizer.as_ref().context("this model ships no tokenizer.json, so a prompt cannot be read")?;
        Ok(t.encode(format!(" {}", text.trim()), false).map_err(|e| anyhow!("tokenizer: {e}"))?.get_ids().to_vec())
    }
}

pub struct Hosted<E: Engine> {
    pub transcriber: Transcriber<E>,
    pub text: Text,
    pub name: String,
    pub device: String,
}

impl<E: Engine> Hosted<E> {
    pub fn options(&self, request: &Request, prompt: Vec<u32>, samples: usize) -> Options {
        let rules = &self.transcriber.rules;
        let language = request.language.clone().filter(|l| rules.multilingual && !l.trim().is_empty());
        let task = request.task.clone().filter(|t| rules.multilingual && rules.tasks.contains_key(t));
        Options {
            task: task.or_else(|| language.as_ref().map(|_| "transcribe".to_string())),
            language,
            timestamps: samples > self.transcriber.plan.mel.samples,
            temperatures: vec![request.temperature.unwrap_or(0.0).max(0.0)],
            prompt,
            ..Options::greedy()
        }
    }

    pub fn heard(&self, got: &Transcript, samples: usize) -> Result<Heard> {
        let rules = &self.transcriber.rules;
        let mut segments = Vec::new();
        for (s, &w) in got.segments.iter().zip(&got.segment_windows) {
            let window = &got.windows[w];
            let a = window.attempts.last().context("a window without an attempt")?;
            segments.push(Segment {
                id: segments.len(),
                seek: window.seek,
                start: s.start,
                end: s.end,
                text: self.text.decode(&s.tokens, rules.eot)?,
                tokens: s.tokens.clone(),
                temperature: a.temperature,
                avg_logprob: a.decision.avg_logprob,
                compression_ratio: a.decision.compression_ratio,
                no_speech_prob: a.decision.no_speech_prob.unwrap_or(0.0),
            });
        }
        let language =
            got.language.or_else(|| self.forced_language()).and_then(|id| rules.languages.iter().find(|(_, v)| **v == id).map(|(k, _)| k.trim_start_matches("<|").trim_end_matches("|>").to_string()));
        Ok(Heard {
            text: self.text.decode(&got.sequence, rules.eot)?.trim().to_string(),
            language: language.or_else(|| (!rules.multilingual).then(|| "en".to_string())),
            task: "transcribe".into(),
            duration: samples as f64 / self.transcriber.plan.mel.rate,
            segments,
            tokens: got.sequence.clone(),
        })
    }

    fn forced_language(&self) -> Option<u32> {
        self.transcriber.rules.forced.iter().find(|f| f.0 == 1).and_then(|f| f.1)
    }

    pub fn run(&self, pcm: &[f32], request: &Request) -> Result<Heard> {
        let prompt = self.text.encode(&request.prompt)?;
        let o = self.options(request, prompt, pcm.len());
        let got = self.transcriber.transcribe(pcm, &o)?;
        let mut heard = self.heard(&got, pcm.len())?;
        if heard.language.is_none() {
            heard.language = o.language.clone();
        }
        if let Some(t) = &o.task {
            heard.task = t.clone();
        }
        Ok(heard)
    }

    pub fn describe(&self) -> ServiceInfo {
        let m = &self.transcriber.plan.mel;
        ServiceInfo { name: self.name.clone(), sample_rate: m.rate as u32, window_seconds: m.samples as f64 / m.rate, device: self.device.clone(), multilingual: self.transcriber.rules.multilingual }
    }
}

impl<E: Engine> Transcribe for Hosted<E> {
    fn info(&self) -> ServiceInfo {
        self.describe()
    }

    fn transcribe(&mut self, pcm: &[f32], request: &Request) -> Result<Heard> {
        self.run(pcm, request)
    }
}

fn family_name(dir: &Path) -> Result<String> {
    let text = std::fs::read_to_string(dir.join("config.json")).with_context(|| format!("{}/config.json", dir.display()))?;
    Ok(crate::spec::Spec::from_hf_config_speech(&text)?.name)
}

struct OnCpu {
    hosted: Hosted<super::transcribe::HostEngine>,
    pool: rayon::ThreadPool,
}

impl Transcribe for OnCpu {
    fn info(&self) -> ServiceInfo {
        self.hosted.describe()
    }

    fn transcribe(&mut self, pcm: &[f32], request: &Request) -> Result<Heard> {
        self.pool.install(|| self.hosted.run(pcm, request))
    }
}

struct TransducerService {
    recognizer: super::transducer::Recognizer,
    pool: rayon::ThreadPool,
}

impl Transcribe for TransducerService {
    fn info(&self) -> ServiceInfo {
        let plan = &self.recognizer.model.plan;
        ServiceInfo { name: plan.spec.name.clone(), sample_rate: plan.spec.rate as u32, window_seconds: plan.window_seconds(), device: "CPU".into(), multilingual: plan.languages.len() > 1 }
    }

    fn transcribe(&mut self, pcm: &[f32], request: &Request) -> Result<Heard> {
        let plan = &self.recognizer.model.plan;
        anyhow::ensure!(request.prompt.trim().is_empty(), "the {} model takes no prompt", plan.spec.name);
        anyhow::ensure!(request.task.as_deref().is_none_or(|t| t == "transcribe"), "the {} model only transcribes", plan.spec.name);
        let language = plan.language(request.language.as_deref())?;
        let rate = plan.spec.rate as f64;
        let started = std::time::Instant::now();
        let pieces = self.pool.install(|| self.recognizer.transcribe(pcm, language))?;
        let duration = pcm.len() as f64 / rate;
        tracing::info!(seconds = duration, took = started.elapsed().as_secs_f64(), pieces = pieces.len(), "speech transcribed");
        let segments: Vec<Segment> = pieces
            .iter()
            .enumerate()
            .filter_map(|(id, p)| {
                let (first, last) = (p.words.first()?, p.words.last()?);
                Some(Segment {
                    id,
                    seek: p.tokens.first().map_or(0, |t| (t.frame as f64 * plan.frame_seconds() * 100.0).round() as usize),
                    start: first.start,
                    end: last.end,
                    text: p.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" "),
                    tokens: p.tokens.iter().map(|t| t.id).collect(),
                    temperature: 0.0,
                    avg_logprob: p.tokens.iter().map(|t| f64::from(t.logprob)).sum::<f64>() / p.tokens.len().max(1) as f64,
                    compression_ratio: 1.0,
                    no_speech_prob: 0.0,
                })
            })
            .collect();
        Ok(Heard {
            text: segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" "),
            language: Some(plan.languages[language].code.clone()),
            task: "transcribe".into(),
            duration,
            tokens: segments.iter().flat_map(|s| s.tokens.iter().copied()).collect(),
            segments,
        })
    }
}

fn open_transducer(dir: &Path) -> Result<Option<Box<dyn Transcribe>>> {
    let text = if super::transducer::pack::is_pack(dir) {
        super::transducer::pack::config_of(dir)?.to_string()
    } else {
        std::fs::read_to_string(dir.join("config.json")).with_context(|| format!("{}/config.json", dir.display()))?
    };
    if transducer_plan(&text).is_none() {
        return Ok(None);
    }
    Ok(Some(Box::new(TransducerService { recognizer: super::transducer::Recognizer::open(dir)?, pool: crate::hostcpu::pool()? })))
}

pub fn open_host(dir: &Path) -> Result<Box<dyn Transcribe>> {
    if let Some(t) = open_transducer(dir)? {
        return Ok(t);
    }
    let transcriber = HostTranscriber::open(dir, false)?;
    Ok(Box::new(OnCpu { hosted: Hosted { transcriber, text: Text::open(dir)?, name: family_name(dir)?, device: "CPU".into() }, pool: crate::hostcpu::pool()? }))
}

pub struct GpuHosted {
    inner: Hosted<super::gpu::GpuEngine>,
    _jit: crate::jit::Jit,
}

impl Transcribe for GpuHosted {
    fn info(&self) -> ServiceInfo {
        self.inner.describe()
    }

    fn transcribe(&mut self, pcm: &[f32], request: &Request) -> Result<Heard> {
        self.inner.run(pcm, request)
    }
}

pub fn open_gpu(dir: &Path, device: usize) -> Result<Box<dyn Transcribe>> {
    let ctx = crate::hardware::cuda_context(device)?;
    let jit = crate::jit::Jit::new(ctx.clone(), crate::jit::default_cache_dir())?;
    let transcriber = super::gpu::GpuTranscriber::open(&ctx.default_stream(), &jit, dir)?;
    let inner = Hosted { transcriber, text: Text::open(dir)?, name: family_name(dir)?, device: "GPU".into() };
    Ok(Box::new(GpuHosted { inner, _jit: jit }))
}

pub fn open(dir: &Path, device: usize) -> Result<Box<dyn Transcribe>> {
    if let Some(t) = open_transducer(dir)? {
        return Ok(t);
    }
    open_with(crate::hardware::cuda_present(), || open_gpu(dir, device), || open_host(dir), device)
}

fn open_with(cuda: bool, gpu: impl FnOnce() -> Result<Box<dyn Transcribe>>, host: impl FnOnce() -> Result<Box<dyn Transcribe>>, device: usize) -> Result<Box<dyn Transcribe>> {
    if !cuda {
        tracing::warn!("no NVIDIA driver for speech, transcribing on the CPU");
        return host();
    }
    match gpu() {
        Ok(t) => Ok(t),
        Err(e) if crate::hardware::cuda_context(device).is_err() => {
            tracing::warn!(error = %e, "no CUDA device for speech, transcribing on the CPU");
            host()
        }
        Err(e) => Err(e),
    }
}

type Job = (Vec<f32>, Request, Sender<Result<Heard>>);

pub struct Service {
    jobs: Mutex<Option<Sender<Job>>>,
    pub info: ServiceInfo,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    defaults: Mutex<Defaults>,
}

impl Service {
    pub fn spawn(make: impl FnOnce() -> Result<Box<dyn Transcribe>> + Send + 'static) -> Result<std::sync::Arc<Service>> {
        let (jobs, inbox) = channel::<Job>();
        let (ready_tx, ready) = channel();
        let thread = std::thread::Builder::new().name("speech-engine".into()).spawn(move || {
            let mut engine = match make() {
                Ok(e) => {
                    let _ = ready_tx.send(Ok(e.info()));
                    e
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            while let Ok((pcm, request, reply)) = inbox.recv() {
                let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.transcribe(&pcm, &request)));
                let _ = reply.send(out.unwrap_or_else(|_| Err(anyhow!("the speech engine panicked"))));
            }
        })?;
        let info = ready.recv().map_err(|_| anyhow!("the speech engine stopped while loading"))??;
        Ok(std::sync::Arc::new(Service { jobs: Mutex::new(Some(jobs)), info, thread: Mutex::new(Some(thread)), defaults: Mutex::new(Defaults::default()) }))
    }

    pub fn load(dir: &Path, device: usize) -> Result<std::sync::Arc<Service>> {
        let dir = dir.to_path_buf();
        let sink = crate::progress::current();
        Service::spawn(move || crate::progress::with_sink(sink, || open(&dir, device)))
    }

    pub fn load_on_host(dir: &Path) -> Result<std::sync::Arc<Service>> {
        let dir = dir.to_path_buf();
        Service::spawn(move || open_host(&dir))
    }

    pub fn set_defaults(&self, defaults: Defaults) {
        *self.defaults.lock().unwrap() = defaults;
    }

    pub fn defaults(&self) -> Defaults {
        self.defaults.lock().unwrap().clone()
    }

    pub fn transcribe(&self, pcm: Vec<f32>, rate: u32, request: Request) -> Result<Heard> {
        let request = self.defaults().fill(request);
        let pcm = resample(&pcm, rate, self.info.sample_rate);
        let (tx, rx) = channel();
        self.jobs.lock().unwrap().as_ref().context("the speech engine has stopped")?.send((pcm, request, tx)).map_err(|_| anyhow!("the speech engine has stopped"))?;
        rx.recv().map_err(|_| anyhow!("the speech engine has stopped"))?
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        self.jobs.lock().unwrap().take();
        if let Some(t) = self.thread.lock().unwrap().take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Stub;

    impl Transcribe for Stub {
        fn info(&self) -> ServiceInfo {
            unreachable!()
        }

        fn transcribe(&mut self, _: &[f32], _: &Request) -> Result<Heard> {
            unreachable!()
        }
    }

    #[test]
    fn a_repo_with_two_packs_picks_the_requested_variant_and_refuses_the_bare_repo() {
        let hub = crate::weights::hub_dir();
        let repo = hub.join("models--test--two-packs/snapshots/test");
        let _ = std::fs::remove_dir_all(&repo);
        let models = repo.join("models");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::write(models.join("en-ru-uk.tzf.gz"), b"TZF3").unwrap();
        std::fs::write(models.join("ja.tzf.gz"), b"TZF3").unwrap();
        assert_eq!(pack_source("test/two-packs/en-ru-uk").unwrap(), models.join("en-ru-uk.tzf.gz"));
        let err = pack_source("test/two-packs").unwrap_err();
        assert!(format!("{err:#}").contains("en-ru-uk") && format!("{err:#}").contains("ja"), "{err:#}");
        let _ = std::fs::remove_dir_all(hub.join("models--test--two-packs"));
    }

    #[test]
    fn a_repo_with_one_pack_loads_from_the_bare_repo_name() {
        let hub = crate::weights::hub_dir();
        let repo = hub.join("models--test--one-pack/snapshots/test");
        let _ = std::fs::remove_dir_all(&repo);
        let models = repo.join("models");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::write(models.join("ja.tzf.gz"), b"TZF3").unwrap();
        assert_eq!(pack_source("test/one-pack").unwrap(), models.join("ja.tzf.gz"));
        assert_eq!(pack_source("test/one-pack/ja").unwrap(), models.join("ja.tzf.gz"));
        let _ = std::fs::remove_dir_all(hub.join("models--test--one-pack"));
    }

    #[test]
    fn the_facts_of_a_whisper_folder_list_its_languages_and_tasks_without_loading_weights() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/speech/tiny-whisper");
        let f = facts(&dir).unwrap();
        assert!(f.multilingual);
        assert_eq!(f.languages, ["de", "en", "es", "fr"]);
        assert_eq!(f.tasks, ["transcribe", "translate"]);
        assert_eq!(f.sample_rate, 16_000);
        assert!(f.window_seconds > 0.0);
    }

    #[test]
    fn load_defaults_fill_only_what_the_request_leaves_out() {
        let mut o = std::collections::BTreeMap::new();
        o.insert(LANGUAGE_KEY.to_string(), serde_json::json!(" DE "));
        o.insert(TASK_KEY.to_string(), serde_json::json!("translate"));
        let d = Defaults::from_overrides(&o);
        assert_eq!((d.language.as_deref(), d.task.as_deref()), (Some("de"), Some("translate")));
        let filled = d.fill(Request::default());
        assert_eq!((filled.language.as_deref(), filled.task.as_deref()), (Some("de"), Some("translate")));
        let asked = d.fill(Request { language: Some("fr".into()), task: Some("transcribe".into()), ..Request::default() });
        assert_eq!((asked.language.as_deref(), asked.task.as_deref()), (Some("fr"), Some("transcribe")));
        assert_eq!(Defaults::from_overrides(&Default::default()).fill(Request::default()), Request::default());
    }

    #[test]
    fn without_the_driver_speech_opens_on_the_host_and_never_touches_cuda() {
        let host = open_with(false, || panic!("cuda touched"), || Ok(Box::new(Stub)), 0);
        assert!(host.is_ok());
    }

    #[test]
    fn resampling_keeps_the_length_ratio_and_a_constant_level() {
        let pcm = vec![0.5f32; 48_000];
        let down = resample(&pcm, 48_000, 16_000);
        assert_eq!(down.len(), 16_000);
        assert!(down.iter().all(|v| (v - 0.5).abs() < 1e-6));
        let up = resample(&vec![0.25f32; 8_000], 8_000, 16_000);
        assert_eq!(up.len(), 16_000);
        assert!(up.iter().all(|v| (v - 0.25).abs() < 1e-6));
        assert_eq!(resample(&pcm[..10], 16_000, 16_000), pcm[..10].to_vec());
    }
}
