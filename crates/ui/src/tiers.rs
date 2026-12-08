use crate::App;
use eframe::egui;
use egui_bench::prelude::*;
use inference_bench_core::library::human_size;
use specrt::offload::{OffloadPlan, Tier};
use specrt::storage::PlanReport;

pub const PHONE_WIDTH: f32 = 560.0;

pub fn tier_cells(plan: &OffloadPlan) -> Vec<(&'static str, String)> {
    vec![("vram", human_size(plan.vram_bytes)), ("host ram", human_size(plan.host_bytes)), ("nvme", human_size(plan.nvme_bytes))]
}

pub fn layer_text(plan: &OffloadPlan) -> String {
    let streamed = plan.layers.iter().filter(|l| l.tier != Tier::Vram).count();
    format!("{streamed} of {} layers stream in, {} staging, {} per token", plan.layers.len(), human_size(plan.staging_bytes), human_size(plan.streamed_bytes_per_token()))
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatasetRow {
    pub dataset: String,
    pub tiers: Vec<(String, String)>,
    pub resident: u64,
    pub total: u64,
    pub per_token: u64,
    pub policy: String,
    pub partial: Vec<String>,
    pub source: Option<String>,
}

pub fn dataset_rows(plan: &PlanReport) -> Vec<DatasetRow> {
    let mut out: Vec<DatasetRow> = Vec::new();
    for r in &plan.rows {
        let tier = (r.tier.clone(), human_size(r.resident_bytes));
        match out.iter_mut().find(|d| d.dataset == r.dataset) {
            Some(d) => {
                d.tiers.push(tier);
                d.resident += r.resident_bytes;
                d.total += r.total_bytes;
                d.per_token += r.decode_bytes_per_token;
                if let Some(p) = &r.partial
                    && !d.partial.contains(p)
                {
                    d.partial.push(p.clone());
                }
                if let Some(m) = &r.miss_policy {
                    d.policy = m.clone();
                }
                d.source = d.source.take().or_else(|| r.source.clone());
            }
            None => out.push(DatasetRow {
                dataset: r.dataset.clone(),
                tiers: vec![tier],
                resident: r.resident_bytes,
                total: r.total_bytes,
                per_token: r.decode_bytes_per_token,
                policy: r.miss_policy.clone().unwrap_or_else(|| "whole".into()),
                partial: r.partial.iter().cloned().collect(),
                source: r.source.clone(),
            }),
        }
    }
    out
}

pub fn tiers_text(row: &DatasetRow) -> String {
    row.tiers.iter().map(|(t, b)| format!("{t} {b}")).collect::<Vec<_>>().join(", ")
}

pub fn bound_text(plan: &PlanReport) -> String {
    let b = &plan.decode;
    match (&b.link, b.tokens_per_second) {
        (Some(link), Some(tps)) => format!("decode {tps:.1} tokens per second over {link}, {}", b.note),
        _ => format!("decode {}", b.note),
    }
}

fn table(ui: &mut egui::Ui, rows: &[DatasetRow]) {
    let width = ui.available_width();
    let tiers_w = (width * 0.34).max(160.0);
    let columns = [("dataset", 130.0), ("tiers", tiers_w), ("resident of total", 150.0), ("per token", 90.0), ("plan", 80.0)];
    egui_bench::table::Table::new(&columns, rows.len()).show(ui, |i, p, row, at| {
        let r = &rows[i];
        egui_bench::table::cell(p, row, at(0), columns[0].1, &r.dataset, VALUE);
        egui_bench::table::cell(p, row, at(1), columns[1].1, &tiers_text(r), TRACE);
        egui_bench::table::cell(p, row, at(2), columns[2].1, &format!("{} of {}", human_size(r.resident), human_size(r.total)), VALUE);
        egui_bench::table::cell(p, row, at(3), columns[3].1, &human_size(r.per_token), TRACE);
        egui_bench::table::cell(p, row, at(4), columns[4].1, &r.policy, VALUE);
    });
}

fn cards(ui: &mut egui::Ui, rows: &[DatasetRow]) {
    for r in rows {
        card(
            ui,
            Some(TRACE),
            |ui| {
                ui.label(legend(&r.dataset));
            },
            |ui| {
                Line::new().legend("tiers").column(ui, 84.0).value(tiers_text(r)).wrapped(ui);
                Line::new().legend("resident").column(ui, 84.0).value(format!("{} of {}", human_size(r.resident), human_size(r.total))).wrapped(ui);
                Line::new().legend("per token").column(ui, 84.0).measured(human_size(r.per_token)).wrapped(ui);
                Line::new().legend("plan").column(ui, 84.0).value(r.policy.clone()).wrapped(ui);
                if let Some(s) = &r.source {
                    Line::new().legend("lives at").column(ui, 84.0).value(s.clone()).wrapped(ui);
                }
            },
        );
    }
}

pub fn storage_section(ui: &mut egui::Ui, name: &str, plan: &PlanReport) {
    let rows = dataset_rows(plan);
    section(ui, &format!("storage plan, {name}"), "every dataset and where the plan puts it", |ui| {
        if ui.available_width() >= PHONE_WIDTH {
            table(ui, &rows);
        } else {
            cards(ui, &rows);
        }
        for r in &rows {
            for p in &r.partial {
                hint(ui, p);
            }
            if let Some(s) = &r.source {
                hint(ui, &format!("{} lives at {s}", r.dataset));
            }
        }
        for (d, b) in &plan.unplaced {
            note(ui, format!("{d}: {} fits nowhere", human_size(*b)), FAULT);
        }
        note(ui, bound_text(plan), LEGEND);
    });
}

pub fn draw(app: &mut App, ui: &mut egui::Ui) {
    let handle = app.engine.handle();
    let stats: Vec<_> = app.loaded_all().into_iter().filter_map(|l| handle.serving_stats_of(&l.display).map(|s| (l.display, s))).collect();
    let plans: Vec<_> = stats.iter().filter_map(|(n, s)| s.offload_plan.clone().map(|p| (n.clone(), p))).collect();
    let storage: Vec<_> = stats.iter().filter_map(|(n, s)| s.storage_plan.clone().map(|p| (n.clone(), p))).collect();
    if plans.is_empty() && storage.is_empty() {
        return;
    }
    let visible = ui.ctx().content_rect().right() - ui.max_rect().left() - 12.0;
    ui.scope(|ui| {
        ui.set_max_width(ui.available_width().min(visible).max(120.0));
        if !plans.is_empty() {
            section(ui, "where the weights live", "per loaded model, from the offload plan", |ui| {
                for (name, plan) in &plans {
                    Line::new().legend("model").column(ui, 120.0).value(name.clone()).wrapped(ui);
                    for (label, value) in tier_cells(plan) {
                        Line::new().legend(label).column(ui, 120.0).value(value).wrapped(ui);
                    }
                    Line::new().legend("layers").column(ui, 120.0).value(layer_text(plan)).wrapped(ui);
                }
            });
        }
        for (name, plan) in &storage {
            ui.add_space(8.0);
            storage_section(ui, name, plan);
        }
    });
}
