use inference_bench_core::chat::{ChatRequest, Message, Role, Sampling};
use inference_bench_core::engine::{ChatEvent, Handle};
use inference_bench_core::result::{BackendError, ErrorKind, Generation};
use inference_bench_core::target::{Capabilities, Request, Target};

use crate::manager::{ModelSource, SourceModel};

fn source_model(l: inference_bench_core::engine::Loaded) -> SourceModel {
    let mut aliases = vec![l.model_id];
    aliases.extend(inference_bench_core::library::short_alias(&l.display));
    aliases.extend(l.served_names);
    SourceModel { id: l.display, aliases, slots: Some(l.max_num_seqs), kind: l.kind }
}

impl ModelSource for Handle {
    fn loaded(&self) -> Vec<SourceModel> {
        Handle::loaded_all(self).into_iter().map(source_model).collect()
    }

    fn tool_format(&self, id: &str) -> inference_bench_core::specrt_chat::ToolFormat {
        Handle::tools_of(self, id)
    }

    fn suspended(&self) -> Vec<SourceModel> {
        Handle::suspended_all(self).into_iter().map(source_model).collect()
    }

    fn suspend(&self, id: &str) -> bool {
        Handle::suspend_model(self, Some(id))
    }

    fn resume(&self, id: &str) -> Result<(), BackendError> {
        Handle::resume_model(self, Some(id))
    }

    fn duplex(&self, id: &str) -> Option<std::sync::Arc<inference_bench_core::specrt_duplex::service::Service>> {
        Handle::duplex_of(self, Some(id))
    }

    fn transcriber(&self, id: &str) -> Option<std::sync::Arc<inference_bench_core::specrt_speech::service::Service>> {
        Handle::transcriber_of(self, Some(id))
    }

    fn speaker(&self, id: &str) -> Option<std::sync::Arc<inference_bench_core::specrt_speech::tts::service::Service>> {
        Handle::speaker_of(self, Some(id))
    }
}

pub struct EngineBackend {
    handle: Handle,
    model: Option<String>,
}

impl EngineBackend {
    pub fn new(handle: Handle) -> Self {
        Self { handle, model: None }
    }

    pub fn bound(handle: Handle, model: &str) -> Self {
        Self { handle, model: Some(model.to_string()) }
    }

    fn loaded(&self) -> Option<inference_bench_core::engine::Loaded> {
        match &self.model {
            Some(m) => self.handle.loaded_named(m),
            None => self.handle.loaded(),
        }
    }
}

impl Target for EngineBackend {
    fn share(&self) -> Option<Box<dyn Target>> {
        Some(Box::new(EngineBackend { handle: self.handle.clone(), model: self.model.clone() }))
    }

    fn metrics(&self) -> Option<String> {
        match &self.model {
            Some(m) => self.handle.serving_metrics_of(m),
            None => self.handle.serving_metrics(),
        }
    }

    fn failure(&self) -> Option<String> {
        match &self.model {
            Some(m) => self.handle.failure_of(m),
            None => self.handle.failure(),
        }
    }

    fn name(&self) -> &str {
        "engine"
    }

    fn capabilities(&self) -> Capabilities {
        let loaded = self.loaded();
        let batched = loaded.as_ref().is_some_and(|l| l.max_num_seqs > 1);
        Capabilities {
            streaming: true,
            vision: loaded.as_ref().is_some_and(|l| l.vision),
            thinking: loaded.as_ref().map(|l| l.thinking).unwrap_or_default(),
            tools: loaded.as_ref().map(|l| l.tools.clone()).unwrap_or_default(),
            logprobs: batched,
            batched,
            kind: loaded.as_ref().map(|l| l.kind).unwrap_or_default(),
            ..Capabilities::default()
        }
    }

    fn media_info(&self) -> Option<inference_bench_core::specrt_media::MediaInfo> {
        self.loaded().and_then(|l| l.media)
    }

    fn generate_media(
        &mut self,
        job: &inference_bench_core::specrt_media::MediaJob,
        on_event: &mut dyn FnMut(inference_bench_core::specrt_media::MediaEvent) -> bool,
    ) -> Result<inference_bench_core::specrt_media::MediaOutput, BackendError> {
        use inference_bench_core::engine::MediaUpdate;
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let updates = self.handle.generate_media(self.model.as_deref(), job.clone(), cancel.clone());
        loop {
            match updates.recv() {
                Ok(MediaUpdate::Event(e)) => {
                    if !on_event(e) {
                        cancel.store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                }
                Ok(MediaUpdate::Done(o)) => return Ok(o),
                Ok(MediaUpdate::Failed(e)) => return Err(e),
                Err(_) => return Err(BackendError::failed("the engine has stopped")),
            }
        }
    }

    fn load(&mut self, model: &str) -> Result<(), BackendError> {
        match self.handle.loaded_named(model).or_else(|| self.handle.loaded()) {
            Some(l) => {
                self.model = Some(l.model_id);
                Ok(())
            }
            None => Err(BackendError::new(ErrorKind::ModelNotFound, "no model is loaded in the app")),
        }
    }

    fn generate(&mut self, request: &Request, on_text: &mut dyn FnMut(&str)) -> Result<Generation, BackendError> {
        let sampling = Sampling { temperature: 0.0, max_tokens: request.max_tokens, ..Sampling::default() };
        let mut chat = ChatRequest::new(vec![Message::new(Role::User, request.prompt.clone())], sampling);
        chat.use_template = false;
        self.chat(&chat, on_text)
    }

    fn chat(&mut self, request: &ChatRequest, on_text: &mut dyn FnMut(&str)) -> Result<Generation, BackendError> {
        let events = self.handle.chat_on(self.model.as_deref(), request.clone());
        loop {
            match events.recv() {
                Ok(ChatEvent::Text(t)) => on_text(&t),
                Ok(ChatEvent::Done(g)) => return Ok(g),
                Ok(ChatEvent::Failed(e)) => return Err(e),
                Err(_) => return Err(BackendError::failed("the engine has stopped")),
            }
        }
    }
}
