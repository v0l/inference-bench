use crate::App;
use crate::shell::page;
use eframe::egui;
use egui_bench::prelude::*;
use inference_bench_core::engine::Handle;
use inference_bench_core::logging::LogBuffer;
use inference_bench_server::config::ServerConfig;
use inference_bench_server::engine_backend::EngineBackend;
use inference_bench_server::{Server, ServerHandle};
use specrt::placement::PlacementConfig;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tracing::Level;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Pane {
    Requests,
    Logs,
}

pub fn config_path(dir: &Path) -> PathBuf {
    dir.join("server.toml")
}

pub fn configured_placement(dir: &Path) -> Option<Result<PlacementConfig, String>> {
    let path = config_path(dir);
    if !path.is_file() {
        return None;
    }
    Some(match ServerConfig::load(&path) {
        Ok(c) if c.placement.devices.is_empty() => return None,
        Ok(c) => Ok(c.placement),
        Err(e) => Err(format!("{e:#}")),
    })
}

pub struct ServerState {
    pub running: Option<ServerHandle>,
    pub agent: Option<ServerHandle>,
    pub port_text: String,
    pub error: Option<String>,
    pub shown: usize,
    pub pane: Pane,
    pub span: crate::serving::Span,
    pub placement: Option<Result<PlacementConfig, String>>,
    placement_seen: Option<(Option<std::time::SystemTime>, Instant)>,
    runtime: tokio::runtime::Runtime,
}

impl Default for ServerState {
    fn default() -> Self {
        Self {
            running: None,
            agent: None,
            port_text: String::new(),
            error: None,
            shown: 0,
            pane: Pane::Requests,
            span: crate::serving::Span::Five,
            placement: None,
            placement_seen: None,
            runtime: tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().expect("tokio runtime"),
        }
    }
}

impl ServerState {
    fn launch(&self, engine: Handle, bind: String, key: &str, any_model_name: bool) -> anyhow::Result<ServerHandle> {
        let mut config = ServerConfig {
            bind,
            any_model_name,
            shutdown_grace_secs: 2,
            max_num_seqs: Some(inference_bench_core::engine::MAX_PARALLEL),
            specs: inference_bench_server::config::SpecsSection { auto_update: false, ..Default::default() },
            ..ServerConfig::default()
        };
        if !key.trim().is_empty() {
            config.api_keys = vec![key.trim().to_string()];
        }
        let source = engine.clone();
        config = config.with_thinking(engine.thinking());
        let factory = move |_: Option<usize>| Ok(Box::new(EngineBackend::new(engine.clone())) as Box<dyn inference_bench_core::target::Target>);
        self.runtime.block_on(Server::new(config).with_factory(factory).with_model_source(source).with_gpu_probe(std::sync::Arc::new(|| None)).start())
    }

    pub fn start(&mut self, engine: Handle, port: u16, key: &str, lan: bool, any_model_name: bool) {
        let bind = format!("{}:{port}", if lan { "0.0.0.0" } else { "127.0.0.1" });
        match self.launch(engine, bind, key, any_model_name) {
            Ok(h) => {
                self.running = Some(h);
                self.error = None;
            }
            Err(e) => self.error = Some(format!("cannot listen on port {port}: {e:#}")),
        }
    }

    pub fn ensure_agent_endpoint(&mut self, engine: Handle) -> Result<String, String> {
        if self.agent.is_none() {
            let h = self.launch(engine, "127.0.0.1:0".into(), "", false).map_err(|e| format!("agent endpoint: {e:#}"))?;
            self.agent = Some(h);
        }
        Ok(format!("{}/v1", self.agent.as_ref().map(|h| h.url()).unwrap_or_default()))
    }

    pub fn refresh_placement(&mut self, dir: &Path) {
        let modified = std::fs::metadata(config_path(dir)).and_then(|m| m.modified()).ok();
        if self.placement_seen.is_some_and(|(m, at)| m == modified && at.elapsed() < Duration::from_secs(5)) {
            return;
        }
        self.placement_seen = Some((modified, Instant::now()));
        self.placement = configured_placement(dir);
    }

    pub fn stop(&mut self) {
        if let Some(h) = self.running.take() {
            h.shutdown();
        }
    }
}

pub struct RequestLine {
    pub time: String,
    pub request: String,
    pub status: u16,
    pub ms: String,
}

pub fn request_lines(logs: &LogBuffer) -> Vec<RequestLine> {
    logs.snapshot(Level::INFO, "request finished")
        .iter()
        .rev()
        .map(|e| RequestLine {
            time: e.time.with_timezone(&chrono::Local).format("%H:%M:%S").to_string(),
            request: format!("{} {}", e.field("method").unwrap_or("?"), e.field("path").unwrap_or("?")),
            status: e.field("status").and_then(|s| s.parse().ok()).unwrap_or(0),
            ms: e.field("elapsed_ms").and_then(|s| s.parse::<f64>().ok()).map(|v| format!("{v:.0}")).unwrap_or_default(),
        })
        .collect()
}

fn served_names(app: &App) -> String {
    app.loaded_all().into_iter().map(|l| l.display).collect::<Vec<_>>().join(", ")
}

pub fn draw(app: &mut App, ui: &mut egui::Ui) {
    app.server.refresh_placement(&app.dir.clone());
    page(ui, "server", |ui| {
        crate::modelbar::draw(app, ui, false, |_| {});
        let running = app.server.running.is_some();
        let loaded = app.loaded();
        if app.server.port_text.is_empty() {
            app.server.port_text = app.settings.server.port.to_string();
        }
        card(
            ui,
            Some(if running { OK } else { ETCH }),
            |ui| {
                Line::new().legend("local server").show(ui);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    lamp(ui, if running { "running" } else { "stopped" }, running, false);
                });
            },
            |ui| {
                match (&app.server.running, &loaded) {
                    (Some(s), l) => {
                        let base = format!("{}/v1", s.url());
                        ui.horizontal(|ui| {
                            let line = Line::new().legend("address").measured(base.clone());
                            let line = match l {
                                Some(_) => line.gap(14.0).legend("model").value(served_names(app)),
                                None => line.gap(14.0).note("nothing loaded: select a model in the bar above"),
                            };
                            ui.allocate_ui(egui::vec2((ui.available_width() - 90.0).max(120.0), 0.0), |ui| {
                                line.wrapped(ui);
                            });
                            if ui.add(Key::new("copy").outline(VALUE)).clicked() {
                                ui.ctx().copy_text(base);
                            }
                        });
                    }
                    (None, l) => {
                        Line::new().legend("address").note("not listening").show(ui);
                        match l {
                            Some(_) => Line::new().legend("serving").value(served_names(app)).show(ui),
                            None => Line::new().legend("serving").note("nothing loaded: select a model in the bar above").show(ui),
                        };
                    }
                }
                ui.horizontal(|ui| {
                    if running {
                        if ui.add(Key::new("stop server").solid(FAULT).min_width(140.0)).clicked() {
                            app.server.stop();
                        }
                    } else {
                        let port = app.server.port_text.trim().parse::<u16>().ok();
                        if ui.add(Key::new("start server").solid(READOUT).enabled(port.is_some()).min_width(140.0)).clicked()
                            && let Some(p) = port
                        {
                            app.settings.server.port = p;
                            app.server.start(app.engine.handle(), p, &app.settings.server.api_key, app.settings.server.lan, app.settings.server.any_model_name);
                        }
                    }
                });
                if let Some(e) = &app.server.error {
                    status(ui, false, e);
                }
                if let Some(f) = loaded.as_ref().and_then(|l| app.engine.handle().failure_of(&l.display)) {
                    status(ui, false, &format!("model failed: {f}. Load it again from the model bar"));
                }
                if let Some(w) = loaded.as_ref().and_then(|l| app.landing(l)) {
                    if w.matches_plan {
                        Line::new().legend("gpus").value(w.text).show(ui);
                    } else {
                        status(ui, false, &format!("{}, not where the load dialog planned it", w.text));
                    }
                }
            },
        );
        section(ui, "settings", "applied the next time the server starts", |ui| {
            row(ui, "port", |ui| {
                field(ui, &mut app.server.port_text, "1234");
            });
            row(ui, "api key", |ui| {
                secret(ui, &mut app.settings.server.api_key);
            });
            switch(ui, "allow other machines", &mut app.settings.server.lan, "listen on all interfaces", "Off keeps it on 127.0.0.1.");
            row(ui, "max loaded models", |ui| {
                let mut n = app.settings.server.max_loaded_models;
                if ui.add(egui::DragValue::new(&mut n).range(1..=8)).changed() {
                    app.settings.server.max_loaded_models = n.max(1);
                    app.engine.set_max_loaded(n);
                    app.save_settings();
                }
                hint(ui, "1 swaps models on load. Higher keeps several loaded if they fit in memory.");
            });
            let mut any = app.settings.server.any_model_name;
            if switch(
                ui,
                "answer to any model name",
                &mut any,
                "Answer to any model name when one model is loaded",
                "Callers keep working when you switch models. With none or several loaded, unknown names still fail.",
            ) {
                app.settings.server.any_model_name = any;
                app.save_settings();
            }
        });
        if let Some(p) = app.server.placement.clone() {
            placement_section(ui, &p);
        }
        crate::loadedlist::draw(app, ui);
        if let Some(l) = &loaded {
            crate::running::draw(ui, l, app.loaded_all().len() > 1);
        }
        crate::tiers::draw(app, ui);
        crate::hardware::pipeline_section(app, ui);
        crate::serving::draw(app, ui);
        crate::sessions::draw(app, ui);
        let log = request_lines(&app.logs);
        let mut pane = app.server.pane;
        segments(ui, &mut pane, &[(Pane::Requests, "requests", Some(log.len())), (Pane::Logs, "logs", None)]);
        app.server.pane = pane;
        if pane == Pane::Logs {
            crate::logs::draw(app, ui);
            return;
        }
        section(ui, "request log", "newest first", |ui| {
            if log.is_empty() {
                note(ui, "no requests yet", LEGEND);
                return;
            }
            if ui.available_width() < 540.0 {
                for e in &log {
                    let tint = if e.status < 400 { OK } else { FAULT };
                    Line::new().legend(&e.time).gap(8.0).set(e.status.to_string()).tint(tint).gap(8.0).measured(format!("{} ms", e.ms)).wrapped(ui);
                    Line::new().value(e.request.clone()).wrapped(ui);
                }
                return;
            }
            let cols: [(&str, f32); 4] = [("time", 90.0), ("request", 280.0), ("status", 70.0), ("ms", 80.0)];
            Table::new(&cols, log.len()).show(ui, |i, p, rect, at| {
                let e = &log[i];
                let tint = if e.status < 400 { OK } else { FAULT };
                cell(p, rect, at(0), 90.0, &e.time, LEGEND);
                cell(p, rect, at(1), 280.0, &e.request, VALUE);
                cell(p, rect, at(2), 70.0, &e.status.to_string(), tint);
                cell(p, rect, at(3), 80.0, &e.ms, TRACE);
            });
        });
    });
}

fn placement_section(ui: &mut egui::Ui, placement: &Result<PlacementConfig, String>) {
    section(ui, "placement", "read only: edit server.toml in the data folder and restart the server", |ui| match placement {
        Err(e) => status(ui, false, e),
        Ok(p) => {
            note(ui, format!("objective {}, context {} per slot, {} slots", format!("{:?}", p.objective).to_lowercase(), p.context, p.slots), VALUE);
            for d in &p.devices {
                let place = d.address.as_ref().map_or("on this machine".to_string(), |a| format!("at {a}"));
                note(ui, format!("{} {:.0} GiB {place}", d.name, d.memory_gib), VALUE);
            }
            for (i, s) in p.stages.iter().enumerate() {
                note(ui, format!("stage {i} {} layers {} to {}", s.device, s.layers[0], s.layers[1]), LEGEND);
            }
        }
    });
}
