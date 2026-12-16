use anyhow::{Context, Result};
use chrono::{DateTime, Local, Utc};
use flexi_logger::writers::{ArcFileLogWriter, FileLogWriter, FileLogWriterHandle};
use flexi_logger::{Cleanup, Criterion, FileSpec, LogfileSelector, Naming, WriteMode};
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::layer::{Context as LayerContext, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer, Registry, fmt, reload};

pub const LEVEL_ENV: &str = "INFERENCE_BENCH_LOG";
pub const FILE_PREFIX: &str = "inference-bench";
pub const LEVEL_TOML: &str = "level.toml";
pub const VOLUME_TOML: &str = include_str!("../log-volume.toml");
pub const BEHAVIOUR_ENV: &[&str] = &[
    LEVEL_ENV,
    "RUST_LOG",
    "INFERENCE_BENCH_DIR",
    "INFERENCE_BENCH_LOG_DIR",
    "INFERENCE_BENCH_SPECS_URL",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "HF_HOME",
    "HF_HUB_CACHE",
    "SPECRT_CACHE",
    "SPECRT_CHECKED",
    "SPECRT_COUNT",
    "SPECRT_NO_COOP",
    "SPECRT_NO_MADVISE",
    "WGPU_BACKEND",
    "VK_ICD_FILENAMES",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogFormat {
    #[default]
    Human,
    Json,
}

impl std::str::FromStr for LogFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "human" | "text" | "pretty" => Ok(Self::Human),
            "json" => Ok(Self::Json),
            other => Err(format!("unknown log format {other}, use human or json")),
        }
    }
}

#[derive(Debug, Clone, clap::Args, Default)]
pub struct LogArgs {
    #[arg(long, global = true, help = "Log filter such as info or specrt=debug,info (overrides INFERENCE_BENCH_LOG and RUST_LOG)")]
    pub log_level: Option<String>,
    #[arg(long, global = true, default_value = "human", help = "human or json")]
    pub log_format: LogFormat,
    #[arg(long, global = true, env = "INFERENCE_BENCH_LOG_DIR", help = "Write rolling log files here")]
    pub log_dir: Option<PathBuf>,
    #[arg(long, global = true, help = "Write rolling log files to the platform state directory")]
    pub log_file: bool,
    #[arg(long, global = true, help = "Log prompts at info level (otherwise only at trace)")]
    pub log_prompts: bool,
}

impl LogArgs {
    pub fn config(&self) -> LogConfig {
        let file = match (&self.log_dir, self.log_file) {
            (Some(dir), _) => Some(FileLog::in_dir(dir.clone())),
            (None, true) => Some(FileLog::in_dir(default_log_dir())),
            _ => None,
        };
        LogConfig { level: self.log_level.clone(), format: self.log_format, file, buffer: None, log_prompts: self.log_prompts }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
pub struct Volume {
    pub measured: String,
    pub history_days: usize,
    pub peak_day_bytes: u64,
    pub peak_minute_bytes: u64,
    pub median_active_minute_bytes: u64,
    pub mean_line_bytes: u64,
}

impl Volume {
    pub fn measured() -> Volume {
        toml::from_str(VOLUME_TOML).expect("log-volume.toml parses")
    }
}

pub fn keep_days_default() -> usize {
    Volume::measured().history_days
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rotation {
    pub file_bytes: u64,
    pub keep_files: usize,
    pub buffer_bytes: usize,
}

impl Rotation {
    pub fn derived(keep_days: usize) -> Self {
        let v = Volume::measured();
        let file_bytes = v.peak_day_bytes.next_power_of_two();
        let keep_files = keep_days.max(1);
        let buffer_bytes = v.peak_minute_bytes.div_ceil(60).next_power_of_two() as usize;
        Rotation { file_bytes, keep_files, buffer_bytes }
    }

    pub fn disk_bytes(&self) -> u64 {
        self.file_bytes * (self.keep_files as u64 + 1)
    }
}

#[derive(Debug, Clone)]
pub struct FileLog {
    pub dir: PathBuf,
    pub prefix: String,
    pub rotation: Rotation,
}

impl FileLog {
    pub fn in_dir(dir: PathBuf) -> Self {
        Self { dir, prefix: FILE_PREFIX.into(), rotation: Rotation::derived(keep_days_default()) }
    }

    pub fn keep_days(mut self, days: usize) -> Self {
        self.rotation = Rotation::derived(days);
        self
    }

    pub fn current(&self) -> PathBuf {
        self.dir.join(format!("{}_rCURRENT.log", self.prefix))
    }

    fn writer(&self) -> Result<(ArcFileLogWriter, FileLogWriterHandle)> {
        let spec = FileSpec::default().directory(&self.dir).basename(&self.prefix).suppress_timestamp().suffix("log");
        FileLogWriter::builder(spec)
            .rotate(Criterion::Size(self.rotation.file_bytes), Naming::Timestamps, Cleanup::KeepLogFiles(self.rotation.keep_files))
            .append()
            .write_mode(WriteMode::BufferAndFlushWith(self.rotation.buffer_bytes, Duration::from_secs(1)))
            .try_build_with_handle()
            .with_context(|| self.dir.display().to_string())
    }
}

#[derive(Debug, Clone, Default)]
pub struct LogConfig {
    pub level: Option<String>,
    pub format: LogFormat,
    pub file: Option<FileLog>,
    pub buffer: Option<LogBuffer>,
    pub log_prompts: bool,
}

pub fn default_log_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("INFERENCE_BENCH_LOG_DIR").filter(|d| !d.is_empty()) {
        return PathBuf::from(dir);
    }
    dirs::state_dir().or_else(dirs::data_local_dir).unwrap_or_else(std::env::temp_dir).join("inference-bench").join("logs")
}

pub fn current_log_path(dir: &Path) -> PathBuf {
    FileLog::in_dir(dir.to_path_buf()).current()
}

pub fn log_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<(PathBuf, std::time::SystemTime)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "log"))
        .filter_map(|p| Some((p.clone(), p.metadata().ok()?.modified().ok()?)))
        .collect();
    files.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    files.into_iter().map(|(p, _)| p).collect()
}

pub fn saved_level(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join(LEVEL_TOML)).ok()?;
    let spec = flexi_logger::LogSpecification::from_toml(text).ok()?;
    Some(spec.to_string().replace(' ', "")).filter(|s| !s.is_empty())
}

pub fn save_level(dir: &Path, level: &str) -> Result<()> {
    EnvFilter::try_new(level).with_context(|| format!("{level} is not a log filter"))?;
    let spec = flexi_logger::LogSpecification::parse(level).with_context(|| format!("{level} is not a log filter"))?;
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let mut text = Vec::new();
    spec.to_toml(&mut text)?;
    std::fs::write(dir.join(LEVEL_TOML), text).with_context(|| dir.display().to_string())
}

pub fn clear_level(dir: &Path) -> Result<()> {
    save_level(dir, "info")
}

pub fn filter_spec_from(flag: Option<&str>, ours: Option<&str>, rust_log: Option<&str>, saved: Option<&str>) -> String {
    [flag, ours, rust_log, saved].into_iter().flatten().map(str::trim).find(|s| !s.is_empty()).unwrap_or("info").to_string()
}

pub fn filter_spec(level: Option<&str>) -> String {
    let ours = std::env::var(LEVEL_ENV).ok();
    let rust = std::env::var("RUST_LOG").ok();
    let saved = saved_level(&default_log_dir());
    filter_spec_from(level, ours.as_deref(), rust.as_deref(), saved.as_deref())
}

fn env_filter(spec: &str) -> EnvFilter {
    EnvFilter::try_new(spec).unwrap_or_else(|_| EnvFilter::new("info"))
}

type FilterHandle = reload::Handle<EnvFilter, Registry>;

struct Installed {
    file: Option<ArcFileLogWriter>,
    path: Option<PathBuf>,
    filter: Option<FilterHandle>,
    spec: Mutex<String>,
    _watch: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

static INSTALLED: OnceLock<Installed> = OnceLock::new();

pub fn log_path() -> Option<PathBuf> {
    INSTALLED.get().and_then(|i| i.path.clone())
}

pub fn current_spec() -> Option<String> {
    INSTALLED.get().map(|i| i.spec.lock().unwrap().clone())
}

pub fn set_level(spec: &str) -> Result<()> {
    let filter = EnvFilter::try_new(spec).with_context(|| format!("{spec} is not a log filter"))?;
    let installed = INSTALLED.get().context("logging is not initialised")?;
    if let Some(h) = &installed.filter {
        h.reload(filter).map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    *installed.spec.lock().unwrap() = spec.to_string();
    tracing::info!(filter = spec, "log level changed");
    Ok(())
}

pub fn flush() {
    if let Some(mut f) = INSTALLED.get().and_then(|i| i.file.clone()) {
        let _ = std::io::Write::flush(&mut f);
    }
}

pub struct LogGuard {
    _file: Option<FileLogWriterHandle>,
}

impl Drop for LogGuard {
    fn drop(&mut self) {
        flush();
    }
}

type BoxedLayer = Box<dyn Layer<Registry> + Send + Sync>;

struct Built {
    layers: Vec<BoxedLayer>,
    guard: LogGuard,
    file: Option<ArcFileLogWriter>,
    path: Option<PathBuf>,
    filter: FilterHandle,
    spec: String,
}

fn build(config: &LogConfig) -> Result<Built> {
    let spec = filter_spec(config.level.as_deref());
    let (filter, handle) = reload::Layer::new(env_filter(&spec));
    let mut out: Vec<BoxedLayer> = Vec::new();
    let tty = std::io::stderr().is_terminal();
    out.push(match config.format {
        LogFormat::Human => fmt::layer().with_writer(std::io::stderr).with_ansi(tty).boxed(),
        LogFormat::Json => fmt::layer().json().with_current_span(false).with_writer(std::io::stderr).boxed(),
    });
    let (mut guard, mut file_writer, mut path) = (LogGuard { _file: None }, None, None);
    if let Some(file) = &config.file {
        let (writer, h) = file.writer()?;
        path = h.existing_log_files(&LogfileSelector::default().with_r_current()).ok().and_then(|f| f.into_iter().find(|p| p.to_string_lossy().contains("rCURRENT"))).or_else(|| Some(file.current()));
        let w = writer.clone();
        out.push(fmt::layer().json().with_current_span(false).with_ansi(false).with_writer(move || w.clone()).boxed());
        file_writer = Some(writer);
        guard = LogGuard { _file: Some(h) };
    }
    if let Some(buffer) = &config.buffer {
        out.push(buffer.clone().boxed());
    }
    Ok(Built { layers: vec![out.with_filter(filter).boxed()], guard, file: file_writer, path, filter: handle, spec })
}

pub fn layers(config: &LogConfig) -> Result<(Vec<BoxedLayer>, LogGuard)> {
    let b = build(config)?;
    Ok((b.layers, b.guard))
}

pub fn init(config: &LogConfig) -> Result<LogGuard> {
    let b = build(config)?;
    tracing_subscriber::registry().with(b.layers).try_init().map_err(|e| anyhow::anyhow!("logging already initialised: {e}"))?;
    let _ = INSTALLED.set(Installed { file: b.file, path: b.path, filter: Some(b.filter), spec: Mutex::new(b.spec), _watch: Mutex::new(None) });
    if let Some(file) = &config.file
        && config.level.is_none()
        && std::env::var(LEVEL_ENV).is_err()
        && std::env::var("RUST_LOG").is_err()
    {
        watch_level(&file.dir);
    }
    install_panic_hook();
    Ok(b.guard)
}

fn watch_level(dir: &Path) {
    let path = dir.join(LEVEL_TOML);
    let initial = saved_level(dir).and_then(|s| flexi_logger::LogSpecification::parse(&s).ok()).unwrap_or_else(flexi_logger::LogSpecification::info);
    let reload = Box::new(move |spec: flexi_logger::LogSpecification| {
        let text = spec.to_string().replace(' ', "");
        if current_spec().as_deref() != Some(text.as_str())
            && let Err(e) = set_level(&text)
        {
            tracing::warn!(error = %format!("{e:#}"), "the saved log level does not apply");
        }
    });
    match flexi_logger::trc::subscribe_to_specfile(&path, reload, initial) {
        Ok(w) => {
            if let Some(i) = INSTALLED.get() {
                *i._watch.lock().unwrap() = w.map(|w| Box::new(w) as Box<dyn std::any::Any + Send>);
            }
        }
        Err(e) => tracing::warn!(file = %path.display(), error = %e, "cannot watch the log level file"),
    }
}

pub fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let location = info.location().map(|l| l.to_string()).unwrap_or_default();
        let payload = info.payload();
        let message = payload.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| payload.downcast_ref::<String>().cloned()).unwrap_or_else(|| "panic".into());
        let backtrace = std::backtrace::Backtrace::force_capture().to_string();
        let thread = std::thread::current().name().unwrap_or("unnamed").to_string();
        tracing::error!(%location, %thread, %backtrace, "panic: {message}");
        eprintln!("panic in {thread} at {location}: {message}");
        flush();
    }));
}

#[derive(Debug, Clone, Default)]
pub struct Facts {
    pub app: String,
    pub version: String,
    pub git: String,
    pub gpus: Vec<String>,
    pub driver: Option<String>,
    pub host_ram: (u64, u64),
    pub data_dir: Option<PathBuf>,
    pub settings: Option<PathBuf>,
    pub cache: PathBuf,
    pub hub: PathBuf,
    pub env: Vec<(String, String)>,
    pub log: Option<PathBuf>,
    pub filter: String,
}

pub const GIT_HASH: &str = env!("INFERENCE_BENCH_GIT_HASH");

pub fn facts(app: &str, data_dir: Option<&Path>, settings: Option<&Path>) -> Facts {
    let gpus = crate::gpu::sample()
        .iter()
        .map(|g| format!("{} {} free {} of {} MiB", g.index.map(|i| i.to_string()).unwrap_or_default(), g.name, g.total_bytes.saturating_sub(g.used_bytes) >> 20, g.total_bytes >> 20))
        .collect();
    let host_ram = std::fs::read_to_string("/proc/meminfo").map_or((0, 0), |t| specrt::hardware::parse_meminfo(&t));
    Facts {
        app: app.into(),
        version: env!("CARGO_PKG_VERSION").into(),
        git: GIT_HASH.into(),
        gpus,
        driver: specrt::hardware::driver_version().map(|(a, b)| format!("CUDA {a}.{b}")),
        host_ram,
        data_dir: data_dir.map(Path::to_path_buf),
        settings: settings.map(Path::to_path_buf),
        cache: specrt::jit::default_cache_dir(),
        hub: specrt::weights::hub_dir(),
        env: BEHAVIOUR_ENV.iter().filter_map(|k| std::env::var(k).ok().map(|v| (k.to_string(), v))).collect(),
        log: log_path(),
        filter: current_spec().unwrap_or_else(|| filter_spec(None)),
    }
}

pub fn log_facts(f: &Facts) {
    let env = f.env.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ");
    tracing::info!(
        app = %f.app,
        version = %f.version,
        git = %f.git,
        os = std::env::consts::OS,
        arch = std::env::consts::ARCH,
        pid = std::process::id(),
        gpus = %f.gpus.join("; "),
        driver = %f.driver.clone().unwrap_or_else(|| "none".into()),
        host_ram_total_mib = f.host_ram.0 >> 20,
        host_ram_available_mib = f.host_ram.1 >> 20,
        data_dir = %f.data_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
        settings = %f.settings.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
        kernel_cache = %f.cache.display(),
        hub = %f.hub.display(),
        env = %env,
        log = %f.log.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "stderr only".into()),
        filter = %f.filter,
        "started"
    );
}

pub fn log_start(app: &str, data_dir: Option<&Path>, settings: Option<&Path>) {
    log_facts(&facts(app, data_dir, settings));
}

pub fn chain(e: &anyhow::Error) -> String {
    format!("{e:#}")
}

pub fn redact_key(key: &str) -> String {
    match key.len() {
        0 => String::new(),
        1..=8 => "***".into(),
        n => format!("{}...{} ({n} chars)", &key[..2], &key[n - 2..]),
    }
}

pub fn preview(text: &str, max: usize) -> String {
    let mut cut = max.min(text.len());
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    match cut < text.len() {
        true => format!("{}... ({} bytes)", &text[..cut], text.len()),
        false => text.to_string(),
    }
}

pub fn tail(path: &Path, lines: usize) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    let all: Vec<&str> = text.lines().collect();
    Ok(all[all.len().saturating_sub(lines)..].iter().map(|s| s.to_string()).collect())
}

pub fn human_line(json: &str) -> String {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else { return json.to_string() };
    let time = v["timestamp"].as_str().and_then(|t| DateTime::parse_from_rfc3339(t).ok()).map(|t| t.with_timezone(&Local).format("%m-%d %H:%M:%S%.3f").to_string()).unwrap_or_default();
    let mut s = format!("{time} {:>5} {}: {}", v["level"].as_str().unwrap_or(""), v["target"].as_str().unwrap_or(""), v["fields"]["message"].as_str().unwrap_or(""));
    let mut seen = std::collections::HashSet::new();
    let fields = v["fields"].as_object().into_iter().flatten().filter(|(k, _)| *k != "message");
    let spans = v["spans"].as_array().into_iter().flatten().filter_map(|s| s.as_object()).flatten().filter(|(k, _)| *k != "name");
    for (k, val) in fields.chain(spans) {
        if seen.insert(k.clone()) {
            let _ = write!(s, " {k}={}", val.as_str().map(String::from).unwrap_or_else(|| val.to_string()));
        }
    }
    s
}

#[derive(Debug, Clone)]
pub struct LogEntry {
    pub time: DateTime<Utc>,
    pub level: Level,
    pub target: String,
    pub message: String,
    pub fields: Vec<(String, String)>,
    pub spans: Vec<(String, String)>,
}

impl LogEntry {
    pub fn line(&self) -> String {
        let mut s = format!("{} {:>5} {}: {}", self.time.with_timezone(&Local).format("%H:%M:%S%.3f"), self.level, self.target, self.message);
        for (k, v) in self.spans.iter().filter(|(k, _)| !self.fields.iter().any(|(f, _)| f == k)).chain(self.fields.iter()) {
            let _ = write!(s, " {k}={v}");
        }
        s
    }

    pub fn field(&self, name: &str) -> Option<&str> {
        self.fields.iter().chain(self.spans.iter()).find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

#[derive(Debug, Clone)]
pub struct LogBuffer {
    inner: Arc<Mutex<VecDeque<LogEntry>>>,
    capacity: usize,
}

impl LogBuffer {
    pub fn new(capacity: usize) -> Self {
        Self { inner: Arc::default(), capacity: capacity.max(1) }
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        self.inner.lock().unwrap().clear();
    }

    pub fn push(&self, entry: LogEntry) {
        let mut q = self.inner.lock().unwrap();
        if q.len() == self.capacity {
            q.pop_front();
        }
        q.push_back(entry);
    }

    pub fn snapshot(&self, max_level: Level, search: &str) -> Vec<LogEntry> {
        let needle = search.to_lowercase();
        self.inner.lock().unwrap().iter().filter(|e| e.level <= max_level).filter(|e| needle.is_empty() || e.line().to_lowercase().contains(&needle)).cloned().collect()
    }

    pub fn text(&self, max_level: Level, search: &str) -> String {
        self.snapshot(max_level, search).iter().map(LogEntry::line).collect::<Vec<_>>().join("\n")
    }

    pub fn save(&self, path: &Path, max_level: Level, search: &str) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
        }
        std::fs::write(path, self.text(max_level, search)).with_context(|| path.display().to_string())
    }
}

#[derive(Default)]
struct Fields {
    message: String,
    fields: Vec<(String, String)>,
}

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        match field.name() {
            "message" => self.message = format!("{value:?}"),
            name => self.fields.push((name.to_string(), format!("{value:?}"))),
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        match field.name() {
            "message" => self.message = value.to_string(),
            name => self.fields.push((name.to_string(), value.to_string())),
        }
    }
}

struct SpanFields(Vec<(String, String)>);

impl<S> Layer<S> for LogBuffer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    fn on_new_span(&self, attrs: &tracing::span::Attributes<'_>, id: &tracing::span::Id, ctx: LayerContext<'_, S>) {
        let mut v = Fields::default();
        attrs.record(&mut v);
        if let Some(span) = ctx.span(id) {
            span.extensions_mut().insert(SpanFields(v.fields));
        }
    }

    fn on_record(&self, id: &tracing::span::Id, values: &tracing::span::Record<'_>, ctx: LayerContext<'_, S>) {
        let mut v = Fields::default();
        values.record(&mut v);
        if let Some(span) = ctx.span(id)
            && let Some(f) = span.extensions_mut().get_mut::<SpanFields>()
        {
            for (k, val) in v.fields {
                match f.0.iter_mut().find(|(name, _)| *name == k) {
                    Some(slot) => slot.1 = val,
                    None => f.0.push((k, val)),
                }
            }
        }
    }

    fn on_event(&self, event: &Event<'_>, ctx: LayerContext<'_, S>) {
        let mut v = Fields::default();
        event.record(&mut v);
        let spans = ctx.event_scope(event).map(|scope| scope.from_root().flat_map(|s| s.extensions().get::<SpanFields>().map(|f| f.0.clone()).unwrap_or_default()).collect()).unwrap_or_default();
        self.push(LogEntry { time: Utc::now(), level: *event.metadata().level(), target: event.metadata().target().to_string(), message: v.message, fields: v.fields, spans });
    }
}

#[cfg(test)]
pub fn test_logs() -> LogBuffer {
    static BUF: OnceLock<LogBuffer> = OnceLock::new();
    BUF.get_or_init(|| {
        let b = LogBuffer::new(20_000);
        let _ = tracing::subscriber::set_global_default(tracing_subscriber::registry().with(b.clone()));
        b
    })
    .clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn keys_are_never_shown_whole() {
        let shown = redact_key("sk-supersecretvalue");
        assert!(!shown.contains("supersecret"), "{shown}");
        assert_eq!(redact_key("abc"), "***");
    }

    #[test]
    fn previews_cut_on_a_character_boundary() {
        assert_eq!(preview("héllo wörld", 2), "h... (13 bytes)");
        assert_eq!(preview("short", 40), "short");
    }

    #[test]
    fn formats_parse() {
        assert_eq!("json".parse::<LogFormat>().unwrap(), LogFormat::Json);
        assert!("xml".parse::<LogFormat>().is_err());
    }

    #[test]
    fn the_filter_comes_from_the_flag_then_our_env_then_rust_log_then_the_saved_level() {
        assert_eq!(filter_spec_from(Some("debug"), Some("warn"), Some("error"), Some("trace")), "debug");
        assert_eq!(filter_spec_from(None, Some("warn"), Some("error"), Some("trace")), "warn");
        assert_eq!(filter_spec_from(None, Some(" "), Some("error"), Some("trace")), "error");
        assert_eq!(filter_spec_from(None, None, None, Some("trace")), "trace");
        assert_eq!(filter_spec_from(None, None, None, None), "info");
    }

    #[test]
    fn rotation_is_derived_from_the_measured_volume() {
        let v = Volume::measured();
        let r = Rotation::derived(v.history_days);
        assert!(r.file_bytes >= v.peak_day_bytes, "a file holds the measured peak day");
        assert_eq!(r.file_bytes, 16 << 20);
        assert_eq!(r.keep_files, v.history_days);
        assert!(r.buffer_bytes as u64 * 60 >= v.peak_minute_bytes, "the buffer holds a second of the worst measured minute");
        assert_eq!(Rotation::derived(0).keep_files, 1);
    }

    #[test]
    fn the_file_writer_rotates_by_size_and_keeps_the_set_count() {
        let dir = tempdir("rotate");
        let log = FileLog { dir: dir.clone(), prefix: "t".into(), rotation: Rotation { file_bytes: 200, keep_files: 2, buffer_bytes: 0 } };
        let (mut w, h) = log.writer().unwrap();
        for i in 0..20 {
            writeln!(w, "{i:03} {}", "x".repeat(60)).unwrap();
            w.flush().unwrap();
        }
        drop(h);
        let names: Vec<String> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
        assert_eq!(names.len(), 3, "current plus two rotated: {names:?}");
        assert!(log.current().exists(), "{names:?}");
        assert_eq!(log_files(&dir).len(), 3);
    }

    #[test]
    fn the_saved_level_round_trips_and_a_bad_filter_is_refused() {
        let dir = tempdir("level");
        assert_eq!(saved_level(&dir), None);
        save_level(&dir, "info,specrt=debug").unwrap();
        assert_eq!(saved_level(&dir).as_deref(), Some("info,specrt=debug"));
        assert!(save_level(&dir, "info,=[").is_err());
        clear_level(&dir).unwrap();
        assert_eq!(saved_level(&dir).as_deref(), Some("info"));
    }

    #[test]
    fn a_json_line_reads_as_one_human_line_with_its_span_fields() {
        let line = r#"{"timestamp":"2026-12-16T10:03:20.658783Z","level":"ERROR","fields":{"message":"load failed","step":"kernels"},"target":"inference_bench_core::engine","spans":[{"load_id":"load-1","name":"load"}]}"#;
        let h = human_line(line);
        assert!(h.contains("ERROR inference_bench_core::engine: load failed"), "{h}");
        assert!(h.contains("step=kernels") && h.contains("load_id=load-1"), "{h}");
        assert_eq!(human_line("not json"), "not json");
    }

    #[test]
    fn buffer_filters_by_level_and_search_and_is_bounded() {
        let b = LogBuffer::new(3);
        let sub = tracing_subscriber::registry().with(b.clone());
        tracing::subscriber::with_default(sub, || {
            let span = tracing::info_span!("request", request_id = "req-1");
            let _e = span.enter();
            tracing::info!(model = "m", "first");
            tracing::debug!("second");
            tracing::warn!("third needle");
            tracing::error!("fourth");
        });
        assert_eq!(b.len(), 3);
        let warnings = b.snapshot(Level::WARN, "");
        assert_eq!(warnings.len(), 2);
        assert_eq!(warnings[0].field("request_id"), Some("req-1"));
        assert_eq!(b.snapshot(Level::TRACE, "NEEDLE").len(), 1);
        assert!(b.text(Level::TRACE, "").contains("fourth"));
    }

    fn tempdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ib-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }
}
