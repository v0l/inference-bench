use inference_bench_core::child::{ChildBuild, TargetWire, run_child};
use inference_bench_core::chat::ChatRequest;
use inference_bench_core::result::{BackendError, ErrorKind, Generation};
use inference_bench_core::target::{Capabilities, Request, Target};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Default)]
struct Fake {
    failure: Arc<Mutex<Option<String>>>,
}

impl Target for Fake {
    fn name(&self) -> &str {
        "fake-child"
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities { streaming: true, batched: true, ..Capabilities::default() }
    }

    fn load(&mut self, model: &str) -> Result<(), BackendError> {
        match model {
            "missing" => Err(BackendError::new(ErrorKind::ModelNotFound, "no such model")),
            _ => Ok(()),
        }
    }

    fn generate(&mut self, request: &Request, on_text: &mut dyn FnMut(&str)) -> Result<Generation, BackendError> {
        on_text(&request.prompt);
        Ok(Generation { text: request.prompt.clone(), completion_tokens: 1, ..Generation::default() })
    }

    fn chat(&mut self, request: &ChatRequest, on_text: &mut dyn FnMut(&str)) -> Result<Generation, BackendError> {
        let prompt = request.messages.last().map(|m| m.content.clone()).unwrap_or_default();
        match prompt.as_str() {
            "hang" => {
                on_text("partial ");
                let failure = self.failure.clone();
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(300));
                    *failure.lock().unwrap() = Some(format!("{}: no progress", specrt::serve::HUNG_MARKER));
                });
                loop {
                    std::thread::sleep(Duration::from_secs(3600));
                }
            }
            "crash" => std::process::exit(3),
            "stuck" => {
                on_text("partial ");
                loop {
                    std::thread::sleep(Duration::from_secs(3600));
                }
            }
            "freeze" => {
                unsafe extern "C" {
                    fn raise(sig: i32) -> i32;
                }
                unsafe { raise(19) };
                Ok(Generation::default())
            }
            _ => {
                let n = request.sampling.max_tokens;
                let mut text = String::new();
                for i in 0..n {
                    if request.cancelled() {
                        return Ok(Generation { text, completion_tokens: i as u64, ..Generation::default() });
                    }
                    let piece = format!("t{i} ");
                    on_text(&piece);
                    text.push_str(&piece);
                    if prompt == "slow" {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                Ok(Generation { text, completion_tokens: n as u64, ..Generation::default() })
            }
        }
    }

    fn share(&self) -> Option<Box<dyn Target>> {
        Some(Box::new(self.clone()))
    }

    fn failure(&self) -> Option<String> {
        self.failure.lock().unwrap().clone()
    }
}

fn main() {
    let build: ChildBuild = Arc::new(|_: &TargetWire| Box::new(Fake::default()) as Box<dyn Target>);
    run_child(build)
}
