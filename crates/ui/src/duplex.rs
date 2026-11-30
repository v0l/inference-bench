use crate::App;
use eframe::egui;
use egui_bench::prelude::*;
use inference_bench_core::library::{LocalModel, human_size};
use specrt::duplex::service::{Footprint, footprint};

pub const MIN_CTX: usize = 512;
pub const MAX_CTX: usize = 262_144;

pub struct DuplexLoad {
    pub model: LocalModel,
    pub sessions: usize,
    pub ctx: usize,
    pub device: Option<usize>,
    pub footprint: Result<Footprint, String>,
}

pub fn is_duplex(m: &LocalModel) -> bool {
    inference_bench_core::library::is_duplex(m)
}

impl DuplexLoad {
    pub fn open(app: &App, model: &LocalModel) -> Self {
        let sessions = app.settings.model_seqs.get(&model.name).copied().unwrap_or(4).clamp(1, 32);
        let ctx = app.settings.model_ctx.get(&model.name).copied().unwrap_or(8192).clamp(MIN_CTX, MAX_CTX);
        let device = crate::loadpage::freest(&crate::loadpage::cards(app));
        Self { model: model.clone(), sessions, ctx, device, footprint: footprint(&model.path, ctx).map_err(|e| format!("{e:#}")) }
    }

    fn refresh(&mut self) {
        self.footprint = footprint(&self.model.path, self.ctx).map_err(|e| format!("{e:#}"));
    }
}

pub fn load_page(app: &mut App, ui: &mut egui::Ui) -> bool {
    let Some(mut d) = app.duplex_load.take() else { return false };
    let cards = crate::loadpage::cards(app);
    let free = d.device.and_then(|o| cards.iter().find(|c| c.0 == o)).map(|c| c.2).or_else(|| app.free_gpu_bytes());
    let page = crate::loadpage::Page { id: "duplex-load", model: d.model.clone(), kind: specrt::media::ModelKind::Duplex, serves: "/v1/duplex websocket, /v1/realtime", replacing: !app.loaded_all().is_empty(), ready: true };
    let action = crate::loadpage::show(ui, &page, |ui| {
        let mut changed = false;
        section(ui, "sessions", "conversations served at once", |ui| {
            row(ui, "sessions", |ui| {
                changed |= ui.add(egui::DragValue::new(&mut d.sessions).range(1..=32).speed(0.1)).changed();
            });
            row(ui, "context", |ui| {
                changed |= ui.add(egui::DragValue::new(&mut d.ctx).range(MIN_CTX..=MAX_CTX).speed(64.0)).changed();
            });
            if let Ok(f) = &d.footprint {
                let minutes = d.ctx as f64 * f.frame_seconds / 60.0;
                Line::new().legend("longest call").column(ui, 120.0).value(format!("{minutes:.0} min")).gap(10.0).note(format!("one position per {:.0} ms frame", f.frame_seconds * 1e3)).wrapped(ui);
            }
        });
        if changed {
            d.refresh();
        }
        section(ui, "memory", "where the model runs", |ui| {
            if !cards.is_empty() {
                let mut picked = crate::loadpage::Device::Gpu(d.device.unwrap_or(cards[0].0));
                crate::loadpage::device_row(ui, "duplex-gpu", &mut picked, &cards, false);
                if let crate::loadpage::Device::Gpu(o) = picked {
                    d.device = Some(o);
                }
            }
            match &d.footprint {
                Ok(f) => {
                    Line::new().legend("weights").column(ui, 120.0).value(human_size(f.weights)).wrapped(ui);
                    Line::new().legend("per session").column(ui, 120.0).value(human_size(f.per_session)).gap(10.0).note("KV for the context, recurrent and codec state").wrapped(ui);
                    crate::loadpage::memory(ui, "total", f.total(d.sessions), "", free, "on the GPU");
                }
                Err(e) => status(ui, false, e),
            }
        });
        hint(ui, "A duplex model talks and listens at once. Once loaded, start the server and connect a client to the /v1/duplex websocket: frames of 24 kHz PCM16 audio go both ways, the model's words come back as text events.");
    });
    match action {
        crate::loadpage::Action::Load => {
            app.settings.model_seqs.insert(d.model.name.clone(), d.sessions);
            app.settings.model_ctx.insert(d.model.name.clone(), d.ctx);
            let _ = app.settings.save(&app.dir);
            let mut engine = app.settings.engine_for(&d.model.name);
            if let Some(dev) = d.device {
                engine.overrides.insert(specrt::media::DEVICE_KEY.into(), serde_json::json!(dev));
            }
            app.load_model_placed(&d.model, d.ctx, d.sessions, None, Vec::new(), engine, false);
            if app.tab == crate::Tab::Models {
                app.tab = crate::Tab::Chat;
            }
        }
        crate::loadpage::Action::Back => {}
        crate::loadpage::Action::Stay => app.duplex_load = Some(d),
    }
    true
}

pub fn draw(app: &mut App, ui: &mut egui::Ui) {
    let Some(l) = app.loaded() else { return };
    let frame = egui::Frame::NONE.inner_margin(egui::Margin::symmetric(16, 10));
    egui::Panel::top("duplex-header").frame(frame).show_inside(ui, |ui| crate::modelbar::draw(app, ui, false, |_| {}));
    let url = app.server.running.as_ref().map(|h| h.url());
    egui::CentralPanel::no_frame().show_inside(ui, |ui| {
        egui::Frame::NONE.inner_margin(egui::Margin::symmetric(12, 6)).show(ui, |ui| {
            let w = ui.available_width();
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.set_max_width(w.min(760.0));
                ui.spacing_mut().item_spacing.y = 8.0;
                section(ui, "duplex speech", "a voice model, not a text chat", |ui| {
                    Line::new().legend("model").column(ui, 120.0).value(&l.display).wrapped(ui);
                    Line::new().legend("sessions").column(ui, 120.0).value(l.max_num_seqs.to_string()).wrapped(ui);
                    Line::new().legend("context").column(ui, 120.0).value(format!("{} frames", l.ctx)).wrapped(ui);
                    if let Some(landing) = app.landing(&l) {
                        Line::new().legend("gpu").column(ui, 120.0).value(landing.text.trim_start_matches("running on ")).wrapped(ui);
                    }
                });
                section(ui, "connect", "stream audio to it", |ui| {
                    match &url {
                        Some(u) => {
                            let ws = inference_bench_core::duplex_client::ws_url(u, "/v1/duplex");
                            Line::new().legend("websocket").column(ui, 120.0).value(&ws).wrapped(ui);
                            Line::new().legend("try it").column(ui, 120.0).value(format!("inference-bench duplex --url {u} --wav in.wav --out out.wav")).wrapped(ui);
                        }
                        None => {
                            status(ui, false, "the server is off: start it on the Server tab to open /v1/duplex");
                            if ui.add(Key::new("server tab").outline(VALUE).id_salt("duplex-server")).clicked() {
                                app.tab = crate::Tab::Server;
                            }
                        }
                    }
                });
                hint(ui, "Send a JSON start message with the card and voice, then 6400 byte frames of 24 kHz mono PCM16. The OpenAI Realtime subset is on /v1/realtime.");
            });
        });
    });
}
