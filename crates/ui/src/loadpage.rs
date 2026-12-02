use eframe::egui;
use egui_bench::prelude::*;
use inference_bench_core::library::{LocalModel, human_size};
use specrt::media::ModelKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Stay,
    Load,
    Back,
}

pub struct Page<'a> {
    pub id: &'static str,
    pub model: LocalModel,
    pub kind: ModelKind,
    pub serves: &'a str,
    pub replacing: bool,
    pub ready: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Gpu(usize),
    Cpu,
}

impl Device {
    pub fn from_override(v: Option<&serde_json::Value>) -> Option<Device> {
        match v? {
            serde_json::Value::String(s) if s == specrt::media::ON_HOST => Some(Device::Cpu),
            serde_json::Value::Number(n) => n.as_u64().map(|d| Device::Gpu(d as usize)),
            _ => None,
        }
    }

    pub fn to_override(self) -> serde_json::Value {
        match self {
            Device::Gpu(d) => serde_json::json!(d),
            Device::Cpu => serde_json::json!(specrt::media::ON_HOST),
        }
    }
}

pub type Card = (usize, String, u64);

pub fn cards(app: &crate::App) -> Vec<Card> {
    app.inventory().local().filter(|c| c.selected).filter_map(|c| c.ordinal.map(|o| (o, c.short(), c.free_bytes))).collect()
}

pub fn freest(cards: &[Card]) -> Option<usize> {
    cards.iter().max_by_key(|c| c.2).map(|c| c.0)
}

fn facts(m: &LocalModel) -> String {
    [human_size(m.size_bytes), m.architecture.clone(), m.quant.clone()].into_iter().filter(|s| !s.is_empty() && s != "-").collect::<Vec<_>>().join("  ")
}

fn header(ui: &mut egui::Ui, p: &Page, back: &mut bool) {
    ui.horizontal(|ui| {
        if ui.add(Key::new("back").outline(VALUE).min_width(80.0).id_salt((p.id, "back"))).clicked() {
            *back = true;
        }
        ui.add_space(6.0);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 3.0;
            let title = format!("load {}", p.model.name).to_uppercase();
            let t = ui.add(egui::Label::new(egui::RichText::new(title).font(legend_font(16.0)).extra_letter_spacing(2.0).color(VALUE)).truncate());
            t.on_hover_text(p.model.name.clone());
            ui.horizontal_wrapped(|ui| {
                crate::kinds::badge(ui, p.kind);
                ui.add(egui::Label::new(Line::new().note(facts(&p.model)).size(11.0).job()).truncate());
            });
            if !p.serves.is_empty() {
                Line::new().legend("serves").value(p.serves).size(11.0).elided(ui);
            }
        });
    });
}

pub fn show(ui: &mut egui::Ui, p: &Page, body: impl FnOnce(&mut egui::Ui)) -> Action {
    let (mut go, mut back) = (false, false);
    if !ui.ctx().egui_wants_keyboard_input() && !egui::Popup::is_any_open(ui.ctx()) && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
        back = true;
    }
    egui::Panel::top(egui::Id::new((p.id, "head")))
        .frame(egui::Frame::NONE.fill(CHASSIS).inner_margin(egui::Margin { left: 12, right: 12, top: 10, bottom: 8 }))
        .show_inside(ui, |ui| header(ui, p, &mut back));
    egui::Panel::bottom(egui::Id::new((p.id, "foot"))).frame(egui::Frame::NONE.fill(WELL).inner_margin(egui::Margin::symmetric(12, 8))).show_inside(ui, |ui| {
        footer(ui, |ui| {
            let label = if p.replacing { "replace current" } else { "load model" };
            if ui.add(Key::new(label).solid(READOUT).enabled(p.ready).min_width(120.0).id_salt((p.id, "go"))).clicked() {
                go = true;
            }
            if ui.add(Key::new("cancel").outline(VALUE).min_width(100.0).id_salt((p.id, "cancel"))).clicked() {
                back = true;
            }
        });
    });
    egui::CentralPanel::no_frame().show_inside(ui, |ui| {
        egui::Frame::NONE.inner_margin(egui::Margin::symmetric(12, 6)).show(ui, |ui| {
            let w = ui.available_width();
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.set_max_width(w.min(760.0));
                ui.spacing_mut().item_spacing.y = 8.0;
                body(ui);
            });
        });
    });
    match (go, back) {
        (true, _) => Action::Load,
        (_, true) => Action::Back,
        _ => Action::Stay,
    }
}

pub fn device_row(ui: &mut egui::Ui, id: &str, device: &mut Device, cards: &[Card], cpu: bool) {
    let mut options: Vec<(Device, String)> = cards.iter().map(|(o, name, f)| (Device::Gpu(*o), format!("{name}, {} free", human_size(*f)))).collect();
    if cpu {
        options.push((Device::Cpu, "cpu, in system memory".into()));
    }
    if options.len() < 2 {
        let only = options.first().map(|o| o.1.clone()).unwrap_or_else(|| "cpu".into());
        reading(ui, "runs on", only);
        return;
    }
    row(ui, "runs on", |ui| {
        let wide = ui.available_width().clamp(120.0, 240.0);
        ui.allocate_ui(egui::vec2(wide, KEY_H), |ui| {
            choice(ui, id.to_string(), device, options);
        });
    });
}

pub fn memory(ui: &mut egui::Ui, legend: &str, need: u64, note: &str, free: Option<u64>, place: &str) {
    Line::new().legend(legend).column(ui, 120.0).set(human_size(need)).gap(10.0).note(note).wrapped(ui);
    match free {
        Some(f) if f >= need => status(ui, true, &format!("fits: {} free {place}", human_size(f))),
        Some(f) => status(ui, false, &format!("{} more than the {} free {place}", human_size(need - f), human_size(f))),
        None => {}
    }
}

pub fn free_on(device: Device, cards: &[Card]) -> Option<u64> {
    match device {
        Device::Gpu(o) => cards.iter().find(|c| c.0 == o).map(|c| c.2),
        Device::Cpu => None,
    }
}
