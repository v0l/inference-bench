use crate::App;
use crate::loadpage::{Action, Device, Page};
use eframe::egui;
use egui_bench::prelude::*;
use inference_bench_core::library::{LocalModel, human_size};
use specrt::media::{DEVICE_KEY, ModelKind};
use specrt::speech::service::{Facts, LANGUAGE_KEY, TASK_KEY};
use specrt::speech::tts::service::{SpeakerFacts, VOICE_KEY};

pub const AUTO: &str = "auto";

pub enum About {
    Listen(Result<Facts, String>),
    Speak(Result<SpeakerFacts, String>),
}

pub struct SpeechLoad {
    pub model: LocalModel,
    pub kind: ModelKind,
    pub facts: About,
    pub device: Device,
    pub language: String,
    pub task: String,
    pub voice: String,
    pub served_names: String,
}

pub fn serves(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Speech => "/v1/audio/speech",
        _ => "/v1/audio/transcriptions",
    }
}

fn default_name(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Speech => "tts-1",
        _ => "whisper-1",
    }
}

fn text_of(engine: &specrt::options::EngineChoice, key: &str) -> Option<String> {
    engine.overrides.get(key).and_then(|v| v.as_str()).map(str::to_string).filter(|s| !s.is_empty())
}

impl SpeechLoad {
    pub fn open(app: &App, model: &LocalModel) -> Self {
        let kind = model.kind;
        let facts = match kind {
            ModelKind::Speech => About::Speak(specrt::speech::tts::service::facts(&model.path).map_err(|e| format!("{e:#}"))),
            _ => About::Listen(specrt::speech::service::facts(&model.path).map_err(|e| format!("{e:#}"))),
        };
        let engine = app.settings.engine_for(&model.name);
        let cards = crate::loadpage::cards(app);
        let device = Device::from_override(engine.overrides.get(DEVICE_KEY))
            .filter(|d| match d {
                Device::Gpu(o) => cards.iter().any(|c| c.0 == *o),
                Device::Cpu => true,
            })
            .unwrap_or_else(|| crate::loadpage::freest(&cards).map_or(Device::Cpu, Device::Gpu));
        let model_voice = match &facts {
            About::Speak(Ok(f)) => f.default_voice.clone(),
            _ => String::new(),
        };
        let saved_names = app.settings.served_names_for(&model.name);
        Self {
            model: model.clone(),
            kind,
            device,
            language: text_of(&engine, LANGUAGE_KEY).unwrap_or_else(|| AUTO.into()),
            task: text_of(&engine, TASK_KEY).unwrap_or_else(|| "transcribe".into()),
            voice: text_of(&engine, VOICE_KEY).unwrap_or(model_voice),
            served_names: match saved_names.is_empty() {
                true => default_name(kind).into(),
                false => saved_names.join(", "),
            },
            facts,
        }
    }

    pub fn overrides(&self) -> std::collections::BTreeMap<String, serde_json::Value> {
        let mut o = std::collections::BTreeMap::new();
        o.insert(DEVICE_KEY.to_string(), self.device.to_override());
        match &self.facts {
            About::Listen(Ok(f)) => {
                if self.language != AUTO && f.multilingual {
                    o.insert(LANGUAGE_KEY.to_string(), serde_json::json!(self.language));
                }
                if self.task != "transcribe" && f.tasks.contains(&self.task) {
                    o.insert(TASK_KEY.to_string(), serde_json::json!(self.task));
                }
            }
            About::Speak(Ok(_)) if !self.voice.is_empty() => {
                o.insert(VOICE_KEY.to_string(), serde_json::json!(self.voice));
            }
            _ => {}
        }
        o
    }

    fn problem(&self) -> Option<&str> {
        match &self.facts {
            About::Listen(Err(e)) | About::Speak(Err(e)) => Some(e),
            _ => None,
        }
    }
}

fn listen_options(ui: &mut egui::Ui, d: &mut SpeechLoad) {
    let About::Listen(Ok(f)) = &d.facts else { return };
    section(ui, "transcription defaults", "used when a request leaves them out", |ui| {
        if f.multilingual {
            row_help(ui, "language", "Auto detects the language from the first window. A fixed language skips detection; a request's own language field still wins.", |ui| {
                ui.allocate_ui(egui::vec2(ui.available_width().clamp(120.0, 200.0), KEY_H), |ui| {
                    let options = std::iter::once((AUTO.to_string(), "auto detect".to_string())).chain(f.languages.iter().map(|l| (l.clone(), l.clone())));
                    choice(ui, "speech-language", &mut d.language, options);
                });
            });
        } else {
            reading(ui, "language", "english only");
        }
        if f.tasks.len() > 1 {
            row_help(ui, "task", "Translate writes English text from speech in any language the model knows.", |ui| {
                ui.allocate_ui(egui::vec2(ui.available_width().clamp(120.0, 200.0), KEY_H), |ui| {
                    choice(ui, "speech-task", &mut d.task, f.tasks.iter().map(|t| (t.clone(), t.clone())));
                });
            });
        }
        reading(ui, "decoding", "greedy, with temperature fallback");
        reading(ui, "timestamps", "per segment, in verbose_json");
    });
}

fn speak_options(ui: &mut egui::Ui, d: &mut SpeechLoad) {
    let About::Speak(Ok(f)) = &d.facts else { return };
    section(ui, "voice", "used when a request names no voice the model knows", |ui| {
        match f.voices.is_empty() {
            true => {
                reading(ui, "default voice", if f.default_voice.is_empty() { "none".to_string() } else { f.default_voice.clone() });
                hint(ui, "No voice catalogue is on disk yet: the model's own default voice is fetched on the first request.");
            }
            false => {
                row(ui, "default voice", |ui| {
                    ui.allocate_ui(egui::vec2(ui.available_width().clamp(120.0, 240.0), KEY_H), |ui| {
                        let options = f.voices.iter().map(|(v, on)| (v.name.clone(), if *on { v.label() } else { format!("{}, not downloaded", v.label()) }));
                        choice(ui, "speech-voice", &mut d.voice, options);
                    });
                });
                Line::new()
                    .legend("voices")
                    .column(ui, 120.0)
                    .value(format!("{} in {}", f.voices.len(), f.language))
                    .gap(10.0)
                    .note(format!("{} on disk", f.voices.iter().filter(|v| v.1).count()))
                    .wrapped(ui);
            }
        }
        reading(ui, "sample rate", format!("{} Hz", f.sample_rate));
        reading(ui, "format", "wav, or a pcm stream when the request asks");
    });
}

fn names_section(ui: &mut egui::Ui, d: &mut SpeechLoad) {
    section(ui, "names", "what clients send as model", |ui| {
        row_help(ui, "served names", "Comma separated. Any other name sent to this endpoint also reaches the loaded model.", |ui| {
            field(ui, &mut d.served_names, default_name(d.kind));
        });
    });
}

pub fn load_page(app: &mut App, ui: &mut egui::Ui) -> bool {
    let Some(mut d) = app.speech_load.take() else { return false };
    let cards = crate::loadpage::cards(app);
    let ready = d.problem().is_none();
    let page = Page { id: "speech-load", model: d.model.clone(), kind: d.kind, serves: serves(d.kind), replacing: !app.loaded_all().is_empty(), ready };
    let action = crate::loadpage::show(ui, &page, |ui| {
        if let Some(e) = d.problem().map(str::to_string) {
            status(ui, false, &e);
        }
        match d.kind {
            ModelKind::Speech => speak_options(ui, &mut d),
            _ => listen_options(ui, &mut d),
        }
        section(ui, "memory", "where the model runs", |ui| {
            crate::loadpage::device_row(ui, "speech-device", &mut d.device, &cards, true);
            let (place, free) = match d.device {
                Device::Gpu(_) => ("on the GPU", crate::loadpage::free_on(d.device, &cards)),
                Device::Cpu => ("in system memory", None),
            };
            crate::loadpage::memory(ui, "weights", d.model.size_bytes, place, free, place);
        });
        names_section(ui, &mut d);
        if d.kind == ModelKind::Transcription {
            hint(ui, &format!("Post a WAV file as multipart form data, up to {} per request.", human_size(inference_bench_core::media::MediaLimits::default().max_audio_bytes as u64)));
        }
    });
    match action {
        Action::Load => launch(app, &d),
        Action::Back => {}
        Action::Stay => app.speech_load = Some(d),
    }
    true
}

fn launch(app: &mut App, d: &SpeechLoad) {
    let mut engine = app.settings.engine_for(&d.model.name);
    for k in [DEVICE_KEY, LANGUAGE_KEY, TASK_KEY, VOICE_KEY] {
        engine.overrides.remove(k);
    }
    engine.overrides.extend(d.overrides());
    let names = crate::load::parse_names(&d.served_names);
    app.settings.model_engine.insert(d.model.name.clone(), engine.clone());
    app.settings.model_served_names.insert(d.model.name.clone(), names.clone());
    let _ = app.settings.save(&app.dir);
    app.load_model_placed(&d.model, 0, 1, None, names, engine, false);
    if app.tab == crate::Tab::Models {
        app.tab = crate::Tab::Chat;
    }
}

fn curl(kind: ModelKind, url: &str, name: &str) -> String {
    match kind {
        ModelKind::Speech => format!("curl {url}/v1/audio/speech -H 'content-type: application/json' -d '{{\"model\": \"{name}\", \"input\": \"Hello there.\"}}' -o hello.wav"),
        _ => format!("curl {url}/v1/audio/transcriptions -F model={name} -F file=@clip.wav"),
    }
}

fn fact(ui: &mut egui::Ui, legend: &str, value: Line, text: String) {
    let r = Line::new().legend(legend).hanging(ui, 120.0, value);
    r.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Label, true, format!("{legend} {text}")));
}

pub fn draw(app: &mut App, ui: &mut egui::Ui) {
    let Some(l) = app.loaded() else { return };
    let frame = egui::Frame::NONE.inner_margin(egui::Margin::symmetric(16, 10));
    egui::Panel::top("speech-header").frame(frame).show_inside(ui, |ui| crate::modelbar::draw(app, ui, false, |_| {}));
    let url = app.server.running.as_ref().map(|h| h.url());
    let handle = app.engine.handle();
    let device = match l.kind {
        ModelKind::Speech => handle.speaker_of(Some(&l.display)).map(|s| s.info.device.clone()),
        _ => handle.transcriber_of(Some(&l.display)).map(|s| s.info.device.clone()),
    };
    let defaults = match l.kind {
        ModelKind::Speech => handle.speaker_of(Some(&l.display)).map(|s| s.default_voice()).filter(|v| !v.is_empty()).map(|v| format!("voice {v}")),
        _ => handle
            .transcriber_of(Some(&l.display))
            .map(|s| s.defaults())
            .map(|d| format!("language {}, {}", d.language.unwrap_or_else(|| "auto".into()), d.task.unwrap_or_else(|| "transcribe".into()))),
    };
    let name = l.served_names.first().cloned().unwrap_or_else(|| default_name(l.kind).into());
    egui::CentralPanel::no_frame().show_inside(ui, |ui| {
        egui::Frame::NONE.inner_margin(egui::Margin::symmetric(12, 6)).show(ui, |ui| {
            let w = ui.available_width();
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.set_max_width(w.min(760.0));
                ui.spacing_mut().item_spacing.y = 8.0;
                section(ui, crate::kinds::label(l.kind), "an audio model, not a text chat", |ui| {
                    fact(ui, "model", Line::new().value(&l.display), l.display.clone());
                    if let Some(d) = &device {
                        fact(ui, "runs on", Line::new().value(d.to_lowercase()), d.to_lowercase());
                    }
                    if let Some(d) = &defaults {
                        fact(ui, "defaults", Line::new().value(d), d.clone());
                    }
                    if !l.served_names.is_empty() {
                        fact(ui, "names", Line::new().value(l.served_names.join(", ")), l.served_names.join(", "));
                    }
                });
                section(ui, "connect", serves(l.kind), |ui| match &url {
                    Some(u) => {
                        let address = format!("{u}{}", serves(l.kind));
                        fact(ui, "address", Line::new().measured(&address), address.clone());
                        let line = curl(l.kind, u, &name);
                        fact(ui, "try it", Line::new().value(&line), line.clone());
                    }
                    None => {
                        status(ui, false, &format!("the server is off: start it on the Server tab to open {}", serves(l.kind)));
                        if ui.add(Key::new("server tab").outline(VALUE).id_salt("speech-server")).clicked() {
                            app.tab = crate::Tab::Server;
                        }
                    }
                });
            });
        });
    });
}
