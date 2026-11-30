use eframe::egui;
use egui_bench::prelude::*;
use inference_bench_core::library::LocalModel;
use specrt::media::ModelKind;
use std::collections::BTreeSet;

pub const ALL: [ModelKind; 6] = [ModelKind::Text, ModelKind::Transcription, ModelKind::Speech, ModelKind::Image, ModelKind::Video, ModelKind::Duplex];

pub fn label(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Text => "text",
        ModelKind::Transcription => "speech to text",
        ModelKind::Speech => "text to speech",
        ModelKind::Image => "image",
        ModelKind::Video => "video",
        ModelKind::Duplex => "duplex voice",
    }
}

fn filter_label(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Duplex => "duplex",
        k => label(k),
    }
}

pub fn badge(ui: &mut egui::Ui, kind: ModelKind) -> egui::Response {
    let r = chip(ui, label(kind), TRACE, false);
    r.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Label, true, format!("kind {}", label(kind))));
    r
}

pub fn shown(picked: &BTreeSet<ModelKind>, kind: ModelKind) -> bool {
    picked.is_empty() || picked.contains(&kind)
}

pub fn counts(models: &[&LocalModel]) -> Vec<(ModelKind, usize)> {
    ALL.iter().map(|k| (*k, models.iter().filter(|m| m.kind == *k).count())).collect()
}

fn filter_chip(ui: &mut egui::Ui, text: String, lit: bool) -> bool {
    let tint = if lit { READOUT } else { LEGEND };
    let r = chip(ui, &text, tint, lit).interact(egui::Sense::click());
    r.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::Button, true, lit, text.clone()));
    r.on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
}

pub fn chips(ui: &mut egui::Ui, picked: &mut BTreeSet<ModelKind>, options: &[(ModelKind, Option<usize>)]) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
        let total: Option<usize> = options.iter().map(|o| o.1).sum();
        let all = match total {
            Some(n) => format!("all {n}"),
            None => "all".to_string(),
        };
        if filter_chip(ui, all, picked.is_empty()) && !picked.is_empty() {
            picked.clear();
            changed = true;
        }
        for (kind, n) in options {
            let text = match n {
                Some(n) => format!("{} {n}", filter_label(*kind)),
                None => filter_label(*kind).to_string(),
            };
            if filter_chip(ui, text, picked.contains(kind)) {
                if !picked.remove(kind) {
                    picked.insert(*kind);
                }
                if picked.len() == options.len() {
                    picked.clear();
                }
                changed = true;
            }
        }
    });
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_has_its_own_label_and_an_empty_pick_shows_them_all() {
        let labels: BTreeSet<&str> = ALL.iter().map(|k| label(*k)).collect();
        assert_eq!(labels.len(), ALL.len());
        assert_eq!(label(ModelKind::Duplex), "duplex voice");
        assert!(ALL.iter().all(|k| shown(&BTreeSet::new(), *k)));
        let only: BTreeSet<ModelKind> = [ModelKind::Speech].into();
        assert!(shown(&only, ModelKind::Speech) && !shown(&only, ModelKind::Text));
    }
}
