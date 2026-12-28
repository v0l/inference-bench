use super::dataset::Dataset;
use super::plan::{Bound, StoragePlan};
use super::tier::Tier;
use serde::{Deserialize, Serialize};

pub const UNMEASURED: &str = "unmeasured";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReportRow {
    pub dataset: String,
    pub tier: String,
    pub card: Option<usize>,
    pub units: u64,
    pub resident_bytes: u64,
    #[serde(default)]
    pub reserved_bytes: u64,
    pub total_bytes: u64,
    pub fraction: f64,
    pub partial: Option<String>,
    pub miss_policy: Option<String>,
    pub decode_bytes_per_token: u64,
    pub prefill_bytes_per_token: u64,
    pub source: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundReport {
    pub link: Option<String>,
    pub tokens_per_second: Option<f64>,
    pub note: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanReport {
    pub rows: Vec<ReportRow>,
    pub unplaced: Vec<(String, u64)>,
    pub decode: BoundReport,
    pub prefill: BoundReport,
}

fn bound_report(b: &Bound) -> BoundReport {
    match b {
        Bound::Ceiling(c) => BoundReport { link: Some(c.link.label()), tokens_per_second: Some(c.tokens_per_second), note: c.note.clone() },
        Bound::Unmeasured(links) => {
            BoundReport { link: None, tokens_per_second: None, note: format!("{UNMEASURED}: no bandwidth for {}", links.iter().map(|t| t.label()).collect::<Vec<_>>().join(", ")) }
        }
        Bound::NoTraffic => BoundReport { link: None, tokens_per_second: None, note: "no traffic".into() },
    }
}

impl ReportRow {
    pub fn held_bytes(&self) -> u64 {
        self.reserved_bytes.max(self.resident_bytes)
    }
}

impl PlanReport {
    pub fn new(plan: &StoragePlan, sources: &[(Dataset, String)]) -> Self {
        let rows = plan
            .rows
            .iter()
            .map(|r| {
                let partial = plan.partial.iter().find(|p| p.dataset == r.dataset && p.card == r.card);
                ReportRow {
                    dataset: r.dataset.label().into(),
                    tier: r.tier.label(),
                    card: r.card,
                    units: r.units,
                    resident_bytes: r.bytes_resident,
                    reserved_bytes: r.bytes_reserved,
                    total_bytes: r.bytes_total,
                    fraction: r.fraction,
                    partial: partial.map(|p| p.summary.clone()),
                    miss_policy: partial.map(|p| p.policy.label().into()),
                    decode_bytes_per_token: r.decode_bytes_per_token,
                    prefill_bytes_per_token: r.prefill_bytes_per_token,
                    source: sources.iter().find(|(d, _)| *d == r.dataset).map(|(_, s)| s.clone()),
                }
            })
            .collect();
        PlanReport { rows, unplaced: plan.unplaced.iter().map(|(d, b)| (d.label().into(), *b)).collect(), decode: bound_report(&plan.decode_bound), prefill: bound_report(&plan.prefill_bound) }
    }

    pub fn text(&self) -> String {
        let mut o = format!("{:<20}{:<14}{:>12}{:>12}{:>7}{:>14}  {}\n", "dataset", "tier", "resident", "total", "of", "per token", "plan");
        for r in &self.rows {
            let plan = match (&r.partial, &r.miss_policy) {
                (Some(p), Some(m)) => format!("{p} [miss: {m}]"),
                _ => "whole".into(),
            };
            let source = r.source.as_ref().map_or(String::new(), |s| format!(" (from {s})"));
            o.push_str(&format!(
                "{:<20}{:<14}{:>12}{:>12}{:>6.0}%{:>14}  {plan}{source}\n",
                r.dataset,
                r.tier,
                human(r.resident_bytes),
                human(r.total_bytes),
                r.fraction * 100.0,
                human(r.decode_bytes_per_token)
            ));
        }
        for (d, b) in &self.unplaced {
            o.push_str(&format!("unplaced: {d} {}\n", human(*b)));
        }
        o.push_str(&format!("decode bound  {}\n", bound_line(&self.decode)));
        o.push_str(&format!("prefill bound {}\n", bound_line(&self.prefill)));
        o
    }
}

fn bound_line(b: &BoundReport) -> String {
    match (&b.link, b.tokens_per_second) {
        (Some(link), Some(tps)) => format!("{tps:.1} tok/s over {link} ({})", b.note),
        _ => b.note.clone(),
    }
}

pub fn human(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = bytes as f64;
    let mut i = 0;
    while v >= 1000.0 && i < UNITS.len() - 1 {
        v /= 1000.0;
        i += 1;
    }
    if i == 0 { format!("{bytes} B") } else { format!("{v:.1} {}", UNITS[i]) }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measured {
    pub dataset: Dataset,
    pub tier: Tier,
    pub resident_bytes: u64,
    pub hit_ratio: Option<f64>,
    pub moved_bytes: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanDiff {
    pub dataset: String,
    pub tier: String,
    pub planned_bytes: u64,
    pub measured_bytes: u64,
    pub delta_bytes: i64,
}

fn same_group(measured: Dataset, planned: &str) -> bool {
    match measured {
        Dataset::KvFull => [Dataset::KvFull, Dataset::KvWindow, Dataset::KvCompressed].iter().any(|d| d.label() == planned),
        d => d.label() == planned,
    }
}

pub fn plan_vs_measured(plan: &PlanReport, measured: &[Measured]) -> Vec<PlanDiff> {
    measured
        .iter()
        .map(|m| {
            let tier = m.tier.label();
            let planned: u64 = plan.rows.iter().filter(|r| r.tier == tier && same_group(m.dataset, &r.dataset)).map(|r| r.resident_bytes).sum();
            PlanDiff { dataset: m.dataset.label().into(), tier, planned_bytes: planned, measured_bytes: m.resident_bytes, delta_bytes: m.resident_bytes as i64 - planned as i64 }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(dataset: Dataset, tier: Tier, bytes: u64) -> ReportRow {
        ReportRow {
            dataset: dataset.label().into(),
            tier: tier.label(),
            card: None,
            units: 1,
            resident_bytes: bytes,
            reserved_bytes: bytes,
            total_bytes: bytes,
            fraction: 1.0,
            partial: None,
            miss_policy: None,
            decode_bytes_per_token: 0,
            prefill_bytes_per_token: 0,
            source: None,
        }
    }

    #[test]
    fn plan_vs_measured_diffs_fake_numbers() {
        let plan = PlanReport {
            rows: vec![row(Dataset::Experts, Tier::Vram(0), 1000), row(Dataset::KvFull, Tier::Vram(0), 300), row(Dataset::KvWindow, Tier::Vram(0), 100)],
            unplaced: vec![],
            decode: BoundReport { link: None, tokens_per_second: None, note: String::new() },
            prefill: BoundReport { link: None, tokens_per_second: None, note: String::new() },
        };
        let measured = [
            Measured { dataset: Dataset::Experts, tier: Tier::Vram(0), resident_bytes: 900, hit_ratio: Some(0.5), moved_bytes: Some(7) },
            Measured { dataset: Dataset::KvFull, tier: Tier::Vram(0), resident_bytes: 450, hit_ratio: None, moved_bytes: None },
        ];
        let d = plan_vs_measured(&plan, &measured);
        assert_eq!((d[0].planned_bytes, d[0].measured_bytes, d[0].delta_bytes), (1000, 900, -100));
        assert_eq!((d[1].planned_bytes, d[1].measured_bytes, d[1].delta_bytes), (400, 450, 50));
    }
}
