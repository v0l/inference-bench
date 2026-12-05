use crate::chat::{ChatRequest, Message, Sampling};
use crate::media::{MediaItem, MediaKind};
use crate::result::{BackendError, ErrorKind, Generation};
use crate::target::{Capabilities, Request, Target};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use specrt::grammar::Schema;
use specrt::progress::{Sink, Stage};
use specrt::serve::{ServeOptions, SpeculativeOptions, Stats};
use specrt::spec::RuntimeOptions;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub const ENGINE_CHILD_ARG: &str = "--engine-child";

fn default_prefill_calls() -> usize {
    ServeOptions::default().prefill_calls_per_step
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServeWire {
    pub max_model_len: Option<usize>,
    pub max_num_seqs: usize,
    pub kv_cache_bytes: Option<u64>,
    pub kv_cache_tokens: Option<usize>,
    pub max_batched_tokens: usize,
    pub itl_target_ms: u64,
    pub step_cost: f64,
    pub whole_prompt_tokens: usize,
    pub min_prefill_tokens: usize,
    pub swap_space_gb: f64,
    pub admit_lookahead: usize,
    pub prefill_burst_tokens: usize,
    pub max_long_in_flight: usize,
    pub max_overtakes: usize,
    pub stall_budget_ms: u64,
    pub min_stall_chunk_tokens: usize,
    #[serde(default = "default_prefill_calls")]
    pub prefill_calls_per_step: usize,
    pub runtime: Option<RuntimeOptions>,
    pub speculative: SpeculativeOptions,
    pub placement: Option<specrt::placement::PlacementConfig>,
    pub watchdog_ms: Option<u64>,
    pub sessions: Option<specrt::sessions::SessionOptions>,
    pub tp: usize,
    pub grammar_cache: usize,
    pub solved: Option<Box<specrt::solve::Solved>>,
    #[serde(default)]
    pub decode_cpu: Option<usize>,
}

impl ServeWire {
    pub fn from_options(o: &ServeOptions) -> Self {
        Self {
            max_model_len: o.max_model_len,
            max_num_seqs: o.max_num_seqs,
            kv_cache_bytes: o.kv_cache_bytes,
            kv_cache_tokens: o.kv_cache_tokens,
            max_batched_tokens: o.max_batched_tokens,
            itl_target_ms: o.itl_target.as_millis() as u64,
            step_cost: o.step_cost,
            whole_prompt_tokens: o.whole_prompt_tokens,
            min_prefill_tokens: o.min_prefill_tokens,
            swap_space_gb: o.swap_space_gb,
            admit_lookahead: o.admit_lookahead,
            prefill_burst_tokens: o.prefill_burst_tokens,
            max_long_in_flight: o.max_long_in_flight,
            max_overtakes: o.max_overtakes,
            stall_budget_ms: o.stall_budget.as_millis() as u64,
            min_stall_chunk_tokens: o.min_stall_chunk_tokens,
            prefill_calls_per_step: o.prefill_calls_per_step,
            runtime: o.runtime.clone(),
            speculative: o.speculative,
            placement: o.placement.clone(),
            watchdog_ms: o.watchdog.map(|d| d.as_millis() as u64),
            sessions: o.sessions.clone(),
            tp: o.tp,
            grammar_cache: o.grammar_cache,
            solved: o.solved.clone(),
            decode_cpu: o.decode_cpu,
        }
    }

    pub fn options(&self) -> ServeOptions {
        ServeOptions {
            max_model_len: self.max_model_len,
            max_num_seqs: self.max_num_seqs,
            kv_cache_bytes: self.kv_cache_bytes,
            kv_cache_tokens: self.kv_cache_tokens,
            max_batched_tokens: self.max_batched_tokens,
            itl_target: Duration::from_millis(self.itl_target_ms),
            step_cost: self.step_cost,
            whole_prompt_tokens: self.whole_prompt_tokens,
            min_prefill_tokens: self.min_prefill_tokens,
            swap_space_gb: self.swap_space_gb,
            admit_lookahead: self.admit_lookahead,
            prefill_burst_tokens: self.prefill_burst_tokens,
            max_long_in_flight: self.max_long_in_flight,
            max_overtakes: self.max_overtakes,
            stall_budget: Duration::from_millis(self.stall_budget_ms),
            min_stall_chunk_tokens: self.min_stall_chunk_tokens,
            prefill_calls_per_step: self.prefill_calls_per_step,
            runtime: self.runtime.clone(),
            speculative: self.speculative,
            placement: self.placement.clone(),
            progress: None,
            watchdog: self.watchdog_ms.map(Duration::from_millis),
            sessions: self.sessions.clone(),
            tp: self.tp,
            grammar_cache: self.grammar_cache,
            solved: self.solved.clone(),
            decode_cpu: self.decode_cpu,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TargetWire {
    Serving(ServeWire),
    Native { max_ctx: Option<usize>, runtime: Option<RuntimeOptions> },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MediaWire {
    kind: MediaKind,
    data: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum SchemaWire {
    Object,
    Json(Value),
    Tools { xml: bool, tools: Vec<Value>, only: Option<String> },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatWire {
    messages: Vec<Message>,
    sampling: Sampling,
    use_template: bool,
    ignore_eos: bool,
    openai_messages: Option<Vec<Value>>,
    template_vars: Value,
    cache_salt: Option<String>,
    media: Vec<MediaWire>,
    media_max_pixels: Option<usize>,
    media_max_video_secs: Option<f64>,
    media_max_video_frames: Option<usize>,
    media_max_patches: Option<usize>,
    logprobs: Option<u32>,
    response_format: Option<SchemaWire>,
    continuation: Option<String>,
}

impl ChatWire {
    pub fn from_request(r: &ChatRequest) -> Self {
        let b64 = base64::engine::general_purpose::STANDARD;
        Self {
            messages: r.messages.clone(),
            sampling: r.sampling,
            use_template: r.use_template,
            ignore_eos: r.ignore_eos,
            openai_messages: r.openai_messages.clone(),
            template_vars: r.template_vars.clone(),
            cache_salt: r.cache_salt.clone(),
            media: r.media.iter().map(|m| MediaWire { kind: m.kind, data: b64.encode(m.bytes.as_slice()) }).collect(),
            media_max_pixels: r.media_max_pixels,
            media_max_video_secs: r.media_max_video_secs,
            media_max_video_frames: r.media_max_video_frames,
            media_max_patches: r.media_max_patches,
            logprobs: r.logprobs,
            response_format: r.response_format.as_ref().map(|s| match s {
                Schema::Object => SchemaWire::Object,
                Schema::Json(v) => SchemaWire::Json(v.clone()),
                Schema::Tools { xml, tools, only } => SchemaWire::Tools { xml: *xml, tools: tools.clone(), only: only.clone() },
            }),
            continuation: r.continuation.clone(),
        }
    }

    fn into_request(self, cancel: Arc<AtomicBool>, on_logprob: Option<crate::chat::LogprobSink>) -> Result<ChatRequest, BackendError> {
        let b64 = base64::engine::general_purpose::STANDARD;
        let mut media = Vec::new();
        for m in self.media {
            let bytes = b64.decode(m.data).map_err(|e| BackendError::new(ErrorKind::InvalidRequest, format!("media bytes: {e}")))?;
            media.push(MediaItem::new(m.kind, bytes));
        }
        let mut r = ChatRequest::new(self.messages, self.sampling);
        r.use_template = self.use_template;
        r.ignore_eos = self.ignore_eos;
        r.openai_messages = self.openai_messages;
        r.template_vars = self.template_vars;
        r.cache_salt = self.cache_salt;
        r.media = media;
        r.media_max_pixels = self.media_max_pixels;
        r.media_max_video_secs = self.media_max_video_secs;
        r.media_max_video_frames = self.media_max_video_frames;
        r.media_max_patches = self.media_max_patches;
        r.logprobs = self.logprobs;
        r.on_logprob = on_logprob;
        r.response_format = self.response_format.map(|s| match s {
            SchemaWire::Object => Schema::Object,
            SchemaWire::Json(v) => Schema::Json(v),
            SchemaWire::Tools { xml, tools, only } => Schema::Tools { xml, tools, only },
        });
        r.continuation = self.continuation;
        r.cancel = Some(cancel);
        Ok(r)
    }
}

#[derive(Debug, Serialize, Deserialize)]
enum ToChild {
    Load { model: String, target: TargetWire, heartbeat_ms: u64 },
    Chat { id: u64, request: ChatWire },
    Generate { id: u64, prompt: String, max_tokens: usize },
    Cancel { id: u64 },
    Shutdown,
}

#[derive(Debug, Serialize, Deserialize)]
enum ToParent {
    Beat { failure: Option<String>, stats: Option<Stats>, props: Option<Value> },
    Progress { stage: u8, done: u64, total: u64 },
    Loaded { caps: Capabilities, speculation: Option<String> },
    LoadFailed(BackendError),
    Text { id: u64, text: String },
    Logprob { id: u64, logprob: crate::chat::TokenLogprob },
    Done { id: u64, generation: Generation },
    Failed { id: u64, error: BackendError },
}

fn stage_code(s: Stage) -> u8 {
    match s {
        Stage::Kernels => 0,
        Stage::Weights => 1,
        Stage::KvCache => 2,
        Stage::CudaCompiler => 3,
    }
}

fn stage_of(code: u8) -> Stage {
    match code {
        0 => Stage::Kernels,
        1 => Stage::Weights,
        3 => Stage::CudaCompiler,
        _ => Stage::KvCache,
    }
}

pub type ChildBuild = Arc<dyn Fn(&TargetWire) -> Box<dyn Target> + Send + Sync>;

pub fn specrt_build() -> ChildBuild {
    Arc::new(|wire| match wire {
        TargetWire::Serving(w) => Box::new(crate::serving::ServingTarget::new(w.options())) as Box<dyn Target>,
        TargetWire::Native { max_ctx, runtime } => Box::new(crate::native::Native::with_runtime(*max_ctx, runtime.clone())),
    })
}

pub const STALL_ARG: &str = "--debug-stall-after-tokens";

static STALL_AFTER: AtomicU64 = AtomicU64::new(0);
static STALLED: AtomicBool = AtomicBool::new(false);

fn stall_forever() -> ! {
    STALLED.store(true, Ordering::SeqCst);
    loop {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

fn launch_stuck_kernel() -> anyhow::Result<()> {
    use cudarc::driver::sys::CUdevice_attribute as A;
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    let spin = kir::debug::SpinForever { threads: 1024 };
    let source = kir::cuda::emit_spin_forever(&spin).map_err(anyhow::Error::msg)?;
    let ctx = specrt::hardware::cuda_context(0)?;
    let f = specrt::jit::load_uncached(&ctx, &source)?.load_function(kir::debug::SPIN_FOREVER)?;
    let shared = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as u32;
    f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared as i32)?;
    let sms = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
    let stream = ctx.new_stream()?;
    let flag = stream.alloc_zeros::<i32>(1)?;
    let cfg = LaunchConfig { grid_dim: (sms * 4, 1, 1), block_dim: (spin.threads, 1, 1), shared_mem_bytes: shared };
    unsafe { stream.launch_builder(&f).arg(&flag).launch(cfg)? };
    std::mem::forget(flag);
    std::mem::forget(stream);
    tracing::warn!(sms, shared, "debug hook: launched a CUDA kernel that never finishes");
    Ok(())
}

fn stick_engine() {
    static LAUNCHED: AtomicBool = AtomicBool::new(false);
    if LAUNCHED.swap(true, Ordering::SeqCst) {
        return;
    }
    if let Err(e) = launch_stuck_kernel() {
        tracing::warn!(error = %format!("{e:#}"), "debug hook: no stuck kernel, stalling the child instead");
        stall_forever();
    }
}

pub fn run_if_engine_child() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some(ENGINE_CHILD_ARG) {
        if let Some(n) = args.iter().position(|a| a == STALL_ARG).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()) {
            STALL_AFTER.store(n, Ordering::SeqCst);
        }
        let _ = crate::logging::init(&crate::logging::LogConfig::default());
        run_child(specrt_build());
    }
}

fn send(m: &ToParent) {
    let mut line = serde_json::to_vec(m).expect("wire message serialises");
    line.push(b'\n');
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    if out.write_all(&line).and_then(|_| out.flush()).is_err() {
        std::process::exit(1);
    }
}

type Slot = Arc<Mutex<Option<Box<dyn Target>>>>;

fn no_model() -> BackendError {
    BackendError::failed("no model is loaded")
}

fn run_job(main: &Slot, job: impl FnOnce(&mut dyn Target) -> Result<Generation, BackendError>) -> Result<Generation, BackendError> {
    let shared = main.lock().unwrap().as_ref().and_then(|t| t.share());
    match shared {
        Some(mut t) => job(t.as_mut()),
        None => match main.lock().unwrap().as_mut() {
            Some(t) => job(t.as_mut()),
            None => Err(no_model()),
        },
    }
}

fn finish(id: u64, result: std::thread::Result<Result<Generation, BackendError>>, cancels: &Mutex<HashMap<u64, Arc<AtomicBool>>>) {
    cancels.lock().unwrap().remove(&id);
    send(&match result {
        Ok(Ok(generation)) => ToParent::Done { id, generation },
        Ok(Err(error)) => ToParent::Failed { id, error },
        Err(_) => ToParent::Failed { id, error: BackendError::failed("the engine panicked while serving the request") },
    });
}

pub fn run_child(build: ChildBuild) -> ! {
    let main: Slot = Arc::new(Mutex::new(None));
    let probe: Slot = Arc::new(Mutex::new(None));
    let beat_ms = Arc::new(AtomicU64::new(500));
    let cancels: Arc<Mutex<HashMap<u64, Arc<AtomicBool>>>> = Default::default();
    {
        let (probe, beat_ms) = (probe.clone(), beat_ms.clone());
        std::thread::spawn(move || {
            loop {
                if STALLED.load(Ordering::SeqCst) {
                    stall_forever();
                }
                let (failure, stats, props) = match probe.lock().unwrap().as_ref() {
                    Some(t) => (t.failure(), t.stats(), t.props()),
                    None => (None, None, None),
                };
                send(&ToParent::Beat { failure, stats, props });
                std::thread::sleep(Duration::from_millis(beat_ms.load(Ordering::Relaxed).max(10)));
            }
        });
    }
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let Ok(message) = serde_json::from_str::<ToChild>(&line) else {
            tracing::warn!("the engine child could not read a message from the app");
            continue;
        };
        match message {
            ToChild::Shutdown => break,
            ToChild::Cancel { id } => {
                if let Some(c) = cancels.lock().unwrap().get(&id) {
                    c.store(true, Ordering::Relaxed);
                }
            }
            ToChild::Load { model, target, heartbeat_ms } => {
                beat_ms.store(heartbeat_ms, Ordering::Relaxed);
                let mut t = build(&target);
                t.set_progress(Some(Sink::new(|p| send(&ToParent::Progress { stage: stage_code(p.stage), done: p.done, total: p.total }))));
                match t.load(&model) {
                    Ok(()) => {
                        let (caps, speculation) = (t.capabilities(), t.speculation());
                        *probe.lock().unwrap() = t.share();
                        *main.lock().unwrap() = Some(t);
                        send(&ToParent::Loaded { caps, speculation });
                    }
                    Err(e) => send(&ToParent::LoadFailed(e)),
                }
            }
            ToChild::Chat { id, request } => {
                let cancel = Arc::new(AtomicBool::new(false));
                cancels.lock().unwrap().insert(id, cancel.clone());
                let (main, cancels) = (main.clone(), cancels.clone());
                std::thread::spawn(move || {
                    let sink: crate::chat::LogprobSink = Arc::new(move |lp| send(&ToParent::Logprob { id, logprob: lp.clone() }));
                    let wanted = request.logprobs.is_some().then_some(sink);
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let request = request.into_request(cancel, wanted)?;
                        let mut pieces = 0u64;
                        run_job(&main, |t| {
                            t.chat(&request, &mut |text| {
                                pieces += 1;
                                send(&ToParent::Text { id, text: text.to_string() });
                                let limit = STALL_AFTER.load(Ordering::SeqCst);
                                if limit > 0 && pieces >= limit {
                                    stick_engine();
                                }
                            })
                        })
                    }));
                    finish(id, result, &cancels);
                });
            }
            ToChild::Generate { id, prompt, max_tokens } => {
                let (main, cancels) = (main.clone(), cancels.clone());
                std::thread::spawn(move || {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        run_job(&main, |t| t.generate(&Request { prompt, max_tokens }, &mut |text| send(&ToParent::Text { id, text: text.to_string() })))
                    }));
                    finish(id, result, &cancels);
                });
            }
        }
    }
    std::process::exit(0)
}

#[derive(Debug, Clone)]
pub struct ChildConfig {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub heartbeat: Duration,
    pub heartbeat_timeout: Duration,
    pub restart_attempts: usize,
    pub restart_wait: Duration,
    pub load_timeout: Duration,
    pub watchdog: Option<Duration>,
}

impl ChildConfig {
    pub fn new(program: PathBuf, args: Vec<String>) -> Self {
        Self {
            program,
            args,
            heartbeat: Duration::from_millis(500),
            heartbeat_timeout: Duration::from_secs(10),
            restart_attempts: 3,
            restart_wait: Duration::from_secs(300),
            load_timeout: Duration::from_secs(900),
            watchdog: None,
        }
    }

    pub fn current_exe() -> std::io::Result<Self> {
        Self::current_exe_stalling(None)
    }

    pub fn current_exe_stalling(stall_after_tokens: Option<usize>) -> std::io::Result<Self> {
        let mut args = vec![ENGINE_CHILD_ARG.to_string()];
        if let Some(n) = stall_after_tokens {
            args.extend([STALL_ARG.to_string(), n.to_string()]);
        }
        Ok(Self::new(std::env::current_exe()?, args))
    }
}

enum Event {
    Text(String),
    Logprob(crate::chat::TokenLogprob),
    Done(Generation),
    Failed(BackendError),
}

enum Phase {
    Idle,
    Loading,
    Ready,
    Restarting,
    Failed(String),
}

struct Proc {
    child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
}

struct State {
    phase: Phase,
    epoch: u64,
    proc: Option<Proc>,
    pending: HashMap<u64, Sender<Event>>,
    caps: Capabilities,
    speculation: Option<String>,
    stats: Option<Stats>,
    props: Option<Value>,
    last_beat: Instant,
    last_event: Instant,
    streaming: bool,
    child_failure: Option<String>,
    exited: bool,
    restarts: u64,
}

struct Setup {
    model: String,
    target: TargetWire,
}

struct Shared {
    cfg: ChildConfig,
    state: Mutex<State>,
    ready: Condvar,
    setup: Mutex<Option<Setup>>,
    progress: Mutex<Option<Sink>>,
    next_id: AtomicU64,
    shutdown: AtomicBool,
    monitor_started: AtomicBool,
}

struct Supervisor {
    shared: Arc<Shared>,
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        let proc = self.shared.state.lock().unwrap().proc.take();
        if let Some(p) = proc {
            kill(p);
        }
    }
}

fn kill(mut p: Proc) {
    let _ = p.child.kill();
    let _ = p.child.wait();
}

fn unavailable(message: impl Into<String>) -> BackendError {
    BackendError::new(ErrorKind::Unavailable, message)
}

fn write_line(stdin: &Mutex<ChildStdin>, m: &ToChild) -> std::io::Result<()> {
    let mut line = serde_json::to_vec(m).expect("wire message serialises");
    line.push(b'\n');
    let mut s = stdin.lock().unwrap();
    s.write_all(&line)?;
    s.flush()
}

const FIRST_PIECE_ALLOWANCE: u32 = 4;

fn child_args(args: &[String], first: bool) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == STALL_ARG && !first {
            it.next();
            continue;
        }
        out.push(a.clone());
    }
    out
}

impl Shared {
    fn start(self: &Arc<Self>, setup: &Setup) -> Result<(), BackendError> {
        let mut command = Command::new(&self.cfg.program);
        let first = self.state.lock().unwrap().epoch == 0;
        command.args(child_args(&self.cfg.args, first)).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit());
        let mut child = command.spawn().map_err(|e| BackendError::failed(format!("cannot start the engine process {}: {e}", self.cfg.program.display())))?;
        let stdout = child.stdout.take().expect("piped stdout");
        let stdin = Arc::new(Mutex::new(child.stdin.take().expect("piped stdin")));
        let (loaded_tx, loaded_rx) = channel();
        let epoch = {
            let mut st = self.state.lock().unwrap();
            st.epoch += 1;
            st.phase = Phase::Loading;
            st.last_beat = Instant::now();
            st.child_failure = None;
            st.exited = false;
            st.proc = Some(Proc { child, stdin: stdin.clone() });
            st.epoch
        };
        let shared = self.clone();
        std::thread::Builder::new()
            .name("engine-child-reader".into())
            .spawn(move || shared.read(epoch, stdout, loaded_tx))
            .map_err(|e| BackendError::failed(format!("cannot start the engine reader: {e}")))?;
        let load = ToChild::Load { model: setup.model.clone(), target: setup.target.clone(), heartbeat_ms: self.cfg.heartbeat.as_millis() as u64 };
        let outcome = match write_line(&stdin, &load) {
            Ok(()) => match loaded_rx.recv_timeout(self.cfg.load_timeout) {
                Ok(r) => r,
                Err(RecvTimeoutError::Timeout) => Err(BackendError::failed("the engine process did not finish loading in time")),
                Err(RecvTimeoutError::Disconnected) => Err(BackendError::failed("the engine process exited while loading")),
            },
            Err(e) => Err(BackendError::failed(format!("the engine process closed its input: {e}"))),
        };
        let mut st = self.state.lock().unwrap();
        match outcome {
            Ok((caps, speculation)) if st.epoch == epoch => {
                st.caps = caps;
                st.speculation = speculation;
                st.last_beat = Instant::now();
                st.phase = Phase::Ready;
                self.ready.notify_all();
                Ok(())
            }
            other => {
                let proc = st.proc.take();
                st.phase = Phase::Idle;
                drop(st);
                if let Some(p) = proc {
                    kill(p);
                }
                Err(other.err().unwrap_or_else(|| unavailable("the engine process was replaced while loading")))
            }
        }
    }

    fn read(self: Arc<Self>, epoch: u64, stdout: std::process::ChildStdout, loaded: Sender<Result<(Capabilities, Option<String>), BackendError>>) {
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            let Ok(message) = serde_json::from_str::<ToParent>(&line) else {
                tracing::warn!(line, "the engine process wrote something that is not a message");
                continue;
            };
            match message {
                ToParent::Beat { failure, stats, props } => {
                    let mut st = self.state.lock().unwrap();
                    if st.epoch == epoch {
                        st.last_beat = Instant::now();
                        st.child_failure = failure;
                        if stats.is_some() {
                            st.stats = stats;
                        }
                        if props.is_some() {
                            st.props = props;
                        }
                    }
                }
                ToParent::Progress { stage, done, total } => {
                    if let Some(sink) = self.progress.lock().unwrap().clone() {
                        sink.send(specrt::progress::Progress { stage: stage_of(stage), done, total });
                    }
                }
                ToParent::Loaded { caps, speculation } => {
                    let _ = loaded.send(Ok((caps, speculation)));
                }
                ToParent::LoadFailed(e) => {
                    let _ = loaded.send(Err(e));
                }
                ToParent::Text { id, text } => self.deliver(id, Event::Text(text)),
                ToParent::Logprob { id, logprob } => self.deliver(id, Event::Logprob(logprob)),
                ToParent::Done { id, generation } => self.finish(id, Event::Done(generation)),
                ToParent::Failed { id, error } => self.finish(id, Event::Failed(error)),
            }
        }
        let mut st = self.state.lock().unwrap();
        if st.epoch == epoch {
            st.exited = true;
        }
    }

    fn deliver(&self, id: u64, e: Event) {
        let tx = {
            let mut st = self.state.lock().unwrap();
            st.last_event = Instant::now();
            st.streaming = true;
            st.pending.get(&id).cloned()
        };
        if let Some(tx) = tx {
            let _ = tx.send(e);
        }
    }

    fn finish(&self, id: u64, e: Event) {
        let tx = {
            let mut st = self.state.lock().unwrap();
            st.last_event = Instant::now();
            st.streaming = false;
            st.pending.remove(&id)
        };
        if let Some(tx) = tx {
            let _ = tx.send(e);
        }
    }

    fn single_sequence_watchdog(&self) -> Option<Duration> {
        let single = matches!(self.setup.lock().unwrap().as_ref().map(|s| &s.target), Some(TargetWire::Native { .. }));
        self.cfg.watchdog.filter(|_| single)
    }

    fn monitor(self: Arc<Self>) {
        while !self.shutdown.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(50));
            let watchdog = self.single_sequence_watchdog();
            let reason = {
                let st = self.state.lock().unwrap();
                let silent = watchdog.map(|w| if st.streaming { w } else { w * FIRST_PIECE_ALLOWANCE }).filter(|w| !st.pending.is_empty() && st.last_event.elapsed() > *w);
                match st.phase {
                    Phase::Ready => match (&st.child_failure, st.exited, st.last_beat.elapsed() > self.cfg.heartbeat_timeout, silent) {
                        (Some(f), _, _, _) => Some(f.clone()),
                        (_, true, _, _) => Some("the engine process exited".to_string()),
                        (_, _, true, _) => Some(format!("{}: the engine process sent no sign of life for {} s", specrt::serve::HUNG_MARKER, self.cfg.heartbeat_timeout.as_secs())),
                        (_, _, _, Some(w)) => Some(format!("{}: no output for {:.1} s, the model must be reloaded", specrt::serve::HUNG_MARKER, w.as_secs_f64())),
                        _ => None,
                    },
                    _ => None,
                }
            };
            if let Some(reason) = reason {
                self.recover(&reason);
            }
        }
    }

    fn recover(self: &Arc<Self>, reason: &str) {
        let (proc, pending) = {
            let mut st = self.state.lock().unwrap();
            st.phase = Phase::Restarting;
            st.restarts += 1;
            st.child_failure = None;
            (st.proc.take(), std::mem::take(&mut st.pending))
        };
        tracing::error!(reason, "the engine process is being killed and restarted");
        if let Some(p) = proc {
            kill(p);
        }
        for (_, tx) in pending {
            let _ = tx.send(Event::Failed(unavailable(format!("{reason}. The engine was restarted, retry the request"))));
        }
        let setup = self.setup.lock().unwrap().take();
        let Some(setup) = setup else {
            self.fail("the engine process stopped and there is no model to reload");
            return;
        };
        let mut last = String::new();
        for attempt in 0..self.cfg.restart_attempts.max(1) {
            if self.shutdown.load(Ordering::SeqCst) {
                return;
            }
            match self.start(&setup) {
                Ok(()) => {
                    *self.setup.lock().unwrap() = Some(setup);
                    tracing::info!(attempt, "the engine process was restarted and the model reloaded");
                    return;
                }
                Err(e) => {
                    tracing::error!(attempt, error = %e, "the engine process did not come back");
                    last = e.message;
                    self.state.lock().unwrap().phase = Phase::Restarting;
                    std::thread::sleep(Duration::from_millis(200));
                }
            }
        }
        *self.setup.lock().unwrap() = Some(setup);
        self.fail(&format!("the engine process could not be restarted: {last}"));
    }

    fn fail(&self, reason: &str) {
        self.state.lock().unwrap().phase = Phase::Failed(reason.to_string());
        self.ready.notify_all();
    }

    fn submit(&self, build: impl FnOnce(u64) -> ToChild) -> Result<(u64, Receiver<Event>, Arc<Mutex<ChildStdin>>), BackendError> {
        let deadline = Instant::now() + self.cfg.restart_wait;
        let mut st = self.state.lock().unwrap();
        loop {
            match &st.phase {
                Phase::Ready => break,
                Phase::Idle => return Err(BackendError::failed("no model is loaded")),
                Phase::Failed(reason) => return Err(unavailable(reason.clone())),
                Phase::Loading | Phase::Restarting => {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return Err(unavailable("the engine is still restarting"));
                    }
                    st = self.ready.wait_timeout(st, left).unwrap().0;
                }
            }
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = channel();
        if st.pending.is_empty() {
            st.last_event = Instant::now();
            st.streaming = false;
        }
        st.pending.insert(id, tx);
        let stdin = st.proc.as_ref().expect("a ready engine has a process").stdin.clone();
        drop(st);
        let message = build(id);
        match write_line(&stdin, &message) {
            Ok(()) => Ok((id, rx, stdin)),
            Err(e) => {
                self.state.lock().unwrap().pending.remove(&id);
                Err(unavailable(format!("the engine process is not accepting requests: {e}")))
            }
        }
    }
}

pub struct ChildTarget {
    sup: Arc<Supervisor>,
    wire: TargetWire,
}

impl ChildTarget {
    pub fn new(cfg: ChildConfig, wire: TargetWire) -> Self {
        let state = State {
            phase: Phase::Idle,
            epoch: 0,
            proc: None,
            pending: HashMap::new(),
            caps: Capabilities::default(),
            speculation: None,
            stats: None,
            props: None,
            last_beat: Instant::now(),
            last_event: Instant::now(),
            streaming: false,
            child_failure: None,
            exited: false,
            restarts: 0,
        };
        let shared = Arc::new(Shared {
            cfg,
            state: Mutex::new(state),
            ready: Condvar::new(),
            setup: Mutex::new(None),
            progress: Mutex::new(None),
            next_id: AtomicU64::new(1),
            shutdown: AtomicBool::new(false),
            monitor_started: AtomicBool::new(false),
        });
        Self { sup: Arc::new(Supervisor { shared }), wire }
    }

    fn shared(&self) -> &Arc<Shared> {
        &self.sup.shared
    }

    pub fn restarts(&self) -> u64 {
        self.shared().state.lock().unwrap().restarts
    }

    pub fn pid(&self) -> Option<u32> {
        self.shared().state.lock().unwrap().proc.as_ref().map(|p| p.child.id())
    }

    fn collect(
        &self,
        id: u64,
        rx: Receiver<Event>,
        stdin: &Mutex<ChildStdin>,
        cancel: Option<&AtomicBool>,
        sink: Option<&crate::chat::LogprobSink>,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Generation, BackendError> {
        let mut cancel_sent = false;
        loop {
            if !cancel_sent && cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                cancel_sent = true;
                let _ = write_line(stdin, &ToChild::Cancel { id });
            }
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(Event::Text(t)) => on_text(&t),
                Ok(Event::Logprob(lp)) => {
                    if let Some(s) = sink {
                        s(&lp);
                    }
                }
                Ok(Event::Done(g)) => return Ok(g),
                Ok(Event::Failed(e)) => return Err(e),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Err(unavailable("the engine process was restarted, retry the request")),
            }
        }
    }
}

impl Target for ChildTarget {
    fn name(&self) -> &str {
        "specrt"
    }

    fn capabilities(&self) -> Capabilities {
        self.shared().state.lock().unwrap().caps
    }

    fn set_progress(&mut self, sink: Option<Sink>) {
        *self.shared().progress.lock().unwrap() = sink;
    }

    fn load(&mut self, model: &str) -> Result<(), BackendError> {
        let shared = self.shared().clone();
        let old = shared.state.lock().unwrap().proc.take();
        if let Some(p) = old {
            kill(p);
        }
        let setup = Setup { model: model.to_string(), target: self.wire.clone() };
        shared.start(&setup)?;
        *shared.setup.lock().unwrap() = Some(setup);
        if !shared.monitor_started.swap(true, Ordering::SeqCst) {
            let monitor = shared.clone();
            std::thread::Builder::new().name("engine-child-monitor".into()).spawn(move || monitor.monitor()).map_err(|e| BackendError::failed(format!("cannot start the engine monitor: {e}")))?;
        }
        Ok(())
    }

    fn generate(&mut self, request: &Request, on_text: &mut dyn FnMut(&str)) -> Result<Generation, BackendError> {
        let (prompt, max_tokens) = (request.prompt.clone(), request.max_tokens);
        let (id, rx, stdin) = self.shared().submit(|id| ToChild::Generate { id, prompt, max_tokens })?;
        self.collect(id, rx, &stdin, None, None, on_text)
    }

    fn chat(&mut self, request: &ChatRequest, on_text: &mut dyn FnMut(&str)) -> Result<Generation, BackendError> {
        let wire = ChatWire::from_request(request);
        let (id, rx, stdin) = self.shared().submit(|id| ToChild::Chat { id, request: wire })?;
        self.collect(id, rx, &stdin, request.cancel.as_deref(), request.on_logprob.as_ref(), on_text)
    }

    fn share(&self) -> Option<Box<dyn Target>> {
        Some(Box::new(ChildTarget { sup: self.sup.clone(), wire: self.wire.clone() }))
    }

    fn metrics(&self) -> Option<String> {
        let st = self.shared().state.lock().unwrap();
        let mut text = st.stats.as_ref().map(crate::serving::render).unwrap_or_default();
        text.push_str(&format!(
            "# HELP inference_engine_restarts_total Times the engine process was killed and restarted.\n# TYPE inference_engine_restarts_total counter\ninference_engine_restarts_total {}\n",
            st.restarts
        ));
        Some(text)
    }

    fn stats(&self) -> Option<Stats> {
        self.shared().state.lock().unwrap().stats.clone()
    }

    fn props(&self) -> Option<Value> {
        self.shared().state.lock().unwrap().props.clone()
    }

    fn speculation(&self) -> Option<String> {
        self.shared().state.lock().unwrap().speculation.clone()
    }

    fn failure(&self) -> Option<String> {
        match &self.shared().state.lock().unwrap().phase {
            Phase::Failed(r) => Some(r.clone()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_first_child_gets_the_stall_hook() {
        let args = ChildConfig::current_exe_stalling(Some(3)).unwrap().args;
        assert_eq!(child_args(&args, true), vec![ENGINE_CHILD_ARG, STALL_ARG, "3"]);
        assert_eq!(child_args(&args, false), vec![ENGINE_CHILD_ARG]);
    }

    #[test]
    fn a_chat_request_survives_the_wire() {
        let mut r = ChatRequest::new(vec![Message::new(crate::chat::Role::User, "hi")], Sampling { top_k: Some(5), seed: Some(9), ..Sampling::default() });
        r.cache_salt = Some("s".into());
        r.logprobs = Some(3);
        r.continuation = Some("so".into());
        r.response_format = Some(Schema::Json(serde_json::json!({"type": "object"})));
        r.media = vec![MediaItem::new(MediaKind::Image, vec![1, 2, 3])];
        let json = serde_json::to_string(&ChatWire::from_request(&r)).unwrap();
        let back = serde_json::from_str::<ChatWire>(&json).unwrap().into_request(Default::default(), None).unwrap();
        assert_eq!(back.messages, r.messages);
        assert_eq!(back.sampling, r.sampling);
        assert_eq!((back.cache_salt, back.logprobs, back.continuation), (Some("s".into()), Some(3), Some("so".into())));
        assert_eq!(back.response_format, r.response_format);
        assert_eq!(back.media, r.media);
    }

    #[test]
    fn serving_options_survive_the_wire() {
        let opts = ServeOptions {
            max_num_seqs: 4,
            kv_cache_bytes: Some(7),
            watchdog: Some(Duration::from_secs(9)),
            step_cost: 1.5,
            swap_space_gb: 2.0,
            admit_lookahead: 8,
            max_overtakes: 3,
            stall_budget: Duration::from_millis(40),
            tp: 2,
            grammar_cache: 9,
            sessions: Some(Default::default()),
            ..ServeOptions::default()
        };
        let json = serde_json::to_string(&TargetWire::Serving(ServeWire::from_options(&opts))).unwrap();
        let TargetWire::Serving(w) = serde_json::from_str(&json).unwrap() else { panic!() };
        assert_eq!(w.options(), opts);
    }
}
