use crate::result::BackendError;
use specrt::progress::{Progress, Sink, Stage};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tracing::Span;

pub const RESOLVE: &str = "resolving the model and planning";
pub const READY: &str = "ready";

pub fn next_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    format!("load-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed))
}

struct Step {
    name: String,
    at: Instant,
    done: u64,
    total: u64,
}

pub struct LoadLog {
    pub id: String,
    pub span: Span,
    started: Instant,
    step: Mutex<Option<Step>>,
}

impl LoadLog {
    pub fn start(model: &str, shown: &str, options: &str) -> Arc<LoadLog> {
        let id = next_id();
        let span = tracing::info_span!("load", load_id = %id, model = %model);
        span.in_scope(|| tracing::info!(shown = %shown, options = %options, "load started"));
        let log = Arc::new(LoadLog { id, span, started: Instant::now(), step: Mutex::new(None) });
        log.begin(RESOLVE, 0, 0);
        log
    }

    fn begin(&self, name: &str, done: u64, total: u64) {
        let mut step = self.step.lock().unwrap();
        if let Some(s) = step.as_mut().filter(|s| s.name == name) {
            s.done = done;
            s.total = total;
            return;
        }
        if let Some(prev) = step.take() {
            self.end(&prev);
        }
        self.span.in_scope(|| tracing::info!(step = %name, "load step started"));
        *step = Some(Step { name: name.to_string(), at: Instant::now(), done, total });
    }

    fn end(&self, s: &Step) {
        let secs = s.at.elapsed().as_secs_f64();
        self.span.in_scope(|| match s.total {
            0 => tracing::info!(step = %s.name, secs, "load step finished"),
            total => tracing::info!(step = %s.name, secs, done = s.done, total, gb_per_s = s.done as f64 / 1e9 / secs.max(1e-9), "load step finished"),
        });
    }

    pub fn progress(&self, p: Progress) {
        let (done, total) = match p.stage {
            Stage::Weights => (p.done, p.total),
            _ => (0, 0),
        };
        self.begin(p.stage.label(), done, total);
    }

    pub fn sink(self: &Arc<Self>, inner: Option<Sink>) -> Sink {
        let log = self.clone();
        Sink::new(move |p| {
            log.progress(p);
            if let Some(s) = &inner {
                s.send(p);
            }
        })
    }

    pub fn current_step(&self) -> String {
        self.step.lock().unwrap().as_ref().map(|s| s.name.clone()).unwrap_or_else(|| RESOLVE.into())
    }

    pub fn secs(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    pub fn ready(&self) {
        if let Some(s) = self.step.lock().unwrap().take() {
            self.end(&s);
        }
        self.span.in_scope(|| tracing::info!(secs = self.secs(), "load ready"));
    }

    pub fn failed(&self, e: &BackendError) -> BackendError {
        let step = self.step.lock().unwrap().take().map(|s| s.name).unwrap_or_else(|| RESOLVE.into());
        self.span.in_scope(|| tracing::error!(step = %step, kind = e.kind.label(), error = %e.message, secs = self.secs(), "load failed"));
        BackendError::new(e.kind, format!("{} ({})", e.message, self.reference()))
    }

    pub fn reference(&self) -> String {
        match crate::logging::log_path() {
            Some(p) => format!("{}, log {}", self.id, p.display()),
            None => self.id.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::result::ErrorKind;
    use tracing::Level;

    #[test]
    fn a_load_logs_each_step_with_its_duration_and_one_error_with_the_step_and_cause() {
        let b = crate::logging::test_logs();
        let id = {
            let log = LoadLog::start("m", "M", "ctx 4096");
            let sink = log.sink(None);
            sink.send(Progress { stage: Stage::Kernels, done: 0, total: 1 });
            sink.send(Progress { stage: Stage::Kernels, done: 1, total: 1 });
            sink.send(Progress { stage: Stage::Weights, done: 0, total: 100 });
            sink.send(Progress { stage: Stage::Weights, done: 100, total: 100 });
            sink.send(Progress { stage: Stage::KvCache, done: 0, total: 1 });
            let shown = log.failed(&BackendError::failed("kv: out of memory"));
            assert!(shown.message.contains(&log.id), "{}", shown.message);
            log.id.clone()
        };
        let all: Vec<_> = b.snapshot(Level::TRACE, "").into_iter().filter(|e| e.field("load_id") == Some(id.as_str())).collect();
        assert!(all.len() >= 8, "{all:?}");
        let starts: Vec<&str> = all.iter().filter(|e| e.message == "load step started").filter_map(|e| e.field("step")).collect();
        assert_eq!(starts, [RESOLVE, "compiling kernels", "reading weights", "allocating KV cache"]);
        assert_eq!(all.iter().filter(|e| e.message == "load step finished").count(), 3);
        let weights = all.iter().find(|e| e.message == "load step finished" && e.field("step") == Some("reading weights")).unwrap();
        assert_eq!(weights.field("done"), Some("100"));
        let errors: Vec<_> = all.iter().filter(|e| e.level == Level::ERROR).collect();
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].field("step"), Some("allocating KV cache"));
        assert_eq!(errors[0].field("error"), Some("kv: out of memory"));
        assert_eq!(errors[0].field("kind"), Some(ErrorKind::Failed.label()));
    }
}
