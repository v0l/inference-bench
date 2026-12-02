mod error;
mod managed;
mod multipart;

pub use error::Error;
pub use managed::{Managed, ManagedOptions, locate_tool};

use serde::Deserialize;
use serde_json::{Value, json};
use std::io::Read;
use std::path::Path;
use std::time::{Duration, Instant};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscribeOptions {
    pub model: Option<String>,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub temperature: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpeakOptions {
    pub model: Option<String>,
    pub voice: Option<String>,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Segment {
    #[serde(default)]
    pub start: f64,
    #[serde(default)]
    pub end: f64,
    #[serde(default)]
    pub text: String,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Transcript {
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub duration: f64,
    #[serde(default)]
    pub segments: Vec<Segment>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct SpeechModel {
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub size_mb: u64,
    #[serde(default)]
    pub installed: bool,
    #[serde(default)]
    pub default: bool,
    #[serde(default)]
    pub loaded: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Voice {
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub installed: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct DeviceStatus {
    #[serde(default)]
    pub device: String,
    #[serde(default)]
    pub reading_on: Option<String>,
    #[serde(default)]
    pub speaking_on: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct Health {
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub uptime_secs: u64,
    #[serde(default)]
    pub loaded_models: Vec<String>,
}

pub struct PcmStream {
    pub sample_rate: u32,
    body: ureq::BodyReader<'static>,
}

impl PcmStream {
    pub fn next_frame(&mut self, samples: usize) -> Result<Option<Vec<i16>>> {
        let mut bytes = vec![0u8; samples * 2];
        let mut got = 0;
        while got < bytes.len() {
            match self.body.read(&mut bytes[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) => return Err(Error::Stream(e.to_string())),
            }
        }
        got -= got % 2;
        if got == 0 {
            return Ok(None);
        }
        bytes.truncate(got);
        Ok(Some(bytes.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect()))
    }
}

#[derive(Clone)]
pub struct Client {
    base: String,
    key: Option<String>,
    agent: ureq::Agent,
}

impl Client {
    pub fn new(base: impl Into<String>) -> Client {
        let agent: ureq::Agent = ureq::Agent::config_builder().http_status_as_error(false).timeout_connect(Some(Duration::from_secs(5))).build().into();
        Client { base: base.into().trim_end_matches('/').to_string(), key: None, agent }
    }

    pub fn with_key(mut self, key: impl Into<String>) -> Client {
        self.key = Some(key.into());
        self
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    fn auth<B>(&self, mut req: ureq::RequestBuilder<B>) -> ureq::RequestBuilder<B> {
        if let Some(k) = &self.key {
            req = req.header("Authorization", &format!("Bearer {k}"));
        }
        req
    }

    fn checked(&self, resp: std::result::Result<ureq::http::Response<ureq::Body>, ureq::Error>) -> Result<ureq::http::Response<ureq::Body>> {
        let mut resp = resp.map_err(|e| Error::Unreachable { base: self.base.clone(), reason: e.to_string() })?;
        let code = resp.status().as_u16();
        if (200..300).contains(&code) {
            return Ok(resp);
        }
        let body = resp.body_mut().read_to_string().unwrap_or_default();
        let message = serde_json::from_str::<Value>(&body).ok().and_then(|v| v["error"]["message"].as_str().map(String::from)).unwrap_or(body);
        Err(Error::Server { status: code, message })
    }

    fn get_json<T: for<'de> Deserialize<'de>>(&self, path: &str) -> Result<T> {
        let mut resp = self.checked(self.auth(self.agent.get(self.url(path))).call())?;
        resp.body_mut().read_json().map_err(|e| Error::Decode(format!("{path}: {e}")))
    }

    pub fn health(&self) -> Result<Health> {
        self.get_json("/health")
    }

    pub fn wait_ready(&self, timeout: Duration) -> Result<Health> {
        let deadline = Instant::now() + timeout;
        loop {
            let last = match self.health() {
                Ok(h) if h.status == "ok" || h.status == "unloaded" => return Ok(h),
                Ok(h) => Error::NotReady { status: h.status },
                Err(e) => e,
            };
            if Instant::now() >= deadline {
                return Err(last);
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    pub fn models(&self) -> Result<Vec<SpeechModel>> {
        #[derive(Deserialize)]
        struct List {
            #[serde(default)]
            data: Vec<SpeechModel>,
        }
        Ok(self.get_json::<List>("/v1/audio/models")?.data)
    }

    pub fn voices(&self) -> Result<Vec<Voice>> {
        #[derive(Deserialize)]
        struct List {
            #[serde(default)]
            voices: Vec<Voice>,
        }
        Ok(self.get_json::<List>("/v1/audio/voices")?.voices)
    }

    pub fn status(&self) -> Result<DeviceStatus> {
        self.get_json("/v1/audio/status")
    }

    pub fn transcribe(&self, wav: &[u8], options: &TranscribeOptions) -> Result<Transcript> {
        let mut form = multipart::Form::new();
        form.text("response_format", "verbose_json");
        for (name, value) in [("model", options.model.clone()), ("language", options.language.clone()), ("prompt", options.prompt.clone()), ("temperature", options.temperature.map(|t| t.to_string()))]
        {
            if let Some(v) = value {
                form.text(name, &v);
            }
        }
        form.file("file", "speech.wav", "audio/wav", wav);
        let (content_type, body) = form.finish();
        let req = self.auth(self.agent.post(self.url("/v1/audio/transcriptions"))).header("Content-Type", &content_type);
        let mut resp = self.checked(req.send(&body[..]))?;
        resp.body_mut().read_json().map_err(|e| Error::Decode(format!("transcription: {e}")))
    }

    pub fn transcribe_file(&self, path: &Path, options: &TranscribeOptions) -> Result<Transcript> {
        let wav = std::fs::read(path).map_err(|e| Error::File { path: path.display().to_string(), reason: e.to_string() })?;
        self.transcribe(&wav, options)
    }

    fn speech_body(text: &str, options: &SpeakOptions, format: &str) -> Value {
        let mut body = json!({"input": text, "response_format": format});
        for (name, value) in [("model", options.model.as_deref()), ("voice", options.voice.as_deref())] {
            if let Some(v) = value {
                body[name] = json!(v);
            }
        }
        if let Some(s) = options.seed {
            body["seed"] = json!(s);
        }
        body
    }

    pub fn speak(&self, text: &str, options: &SpeakOptions) -> Result<Vec<u8>> {
        let req = self.auth(self.agent.post(self.url("/v1/audio/speech")));
        let mut resp = self.checked(req.send_json(Self::speech_body(text, options, "wav")))?;
        resp.body_mut().with_config().limit(1 << 30).read_to_vec().map_err(|e| Error::Stream(e.to_string()))
    }

    pub fn speak_to_file(&self, text: &str, options: &SpeakOptions, path: &Path) -> Result<()> {
        let wav = self.speak(text, options)?;
        std::fs::write(path, wav).map_err(|e| Error::File { path: path.display().to_string(), reason: e.to_string() })
    }

    pub fn speak_stream(&self, text: &str, options: &SpeakOptions) -> Result<PcmStream> {
        let req = self.auth(self.agent.post(self.url("/v1/audio/speech")));
        let resp = self.checked(req.send_json(Self::speech_body(text, options, "pcm")))?;
        let sample_rate = resp.headers().get("x-sample-rate").and_then(|v| v.to_str().ok()).and_then(|v| v.parse().ok()).unwrap_or(24_000);
        Ok(PcmStream { sample_rate, body: resp.into_body().into_reader() })
    }
}
