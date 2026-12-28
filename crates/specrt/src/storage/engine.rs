use super::extras::{extras_from_spec, extras_with_checkpoint};
use super::plan::{PlanParams, demands, plan};
use super::report::{PlanReport, ReportRow};
use super::tier::{Card, MachineCaps, MachineProfile};
use crate::anatomy::ModelAnatomy;
use crate::spec::Spec;
use crate::structure::Structure;

pub struct EnginePlanInput<'a> {
    pub spec: &'a Spec,
    pub structure: Option<&'a Structure>,
    pub ctx: usize,
    pub seqs: usize,
    pub prefill_chunk: usize,
    pub vram_free: u64,
    pub vram_budget: u64,
    pub host_budget: u64,
    pub table_dir: Option<&'a str>,
    pub checkpoint_dir: Option<&'a str>,
}

pub fn table_location(table_dir: Option<&str>, checkpoint_dir: Option<&str>) -> Option<String> {
    match (table_dir, checkpoint_dir) {
        (Some(d), _) => Some(format!("{d} (runtime.offload.table_dir)")),
        (None, Some(c)) => Some(format!("{c} (checkpoint shards)")),
        _ => None,
    }
}

pub fn plan_report(i: &EnginePlanInput) -> PlanReport {
    let mtp = i.spec.mtp.as_ref().map_or(0, |m| m.layers);
    let anatomy = ModelAnatomy::new(i.spec, mtp, Some(i.ctx));
    let extras = match i.structure {
        Some(s) => extras_with_checkpoint(i.spec, s, i.prefill_chunk),
        None => extras_from_spec(i.spec, i.prefill_chunk),
    };
    let params = PlanParams::new(i.ctx, i.seqs, i.prefill_chunk);
    let demands = demands(&anatomy, &extras, &params);
    let profile = MachineProfile::load(&MachineProfile::default_path()).ok().flatten();
    let ram = std::fs::read_to_string("/proc/meminfo").map_or(0, |t| crate::hardware::parse_meminfo(&t).1);
    let ram = if i.host_budget > 0 { ram.min(i.host_budget) } else { ram };
    let nvme_free = profile.as_ref().and_then(|p| p.nvme_path.as_ref()).map_or(0, |d| crate::sessions::available_bytes(std::path::Path::new(d)));
    let card = Card { free_bytes: i.vram_free, bandwidth_gbs: None, budget: (i.vram_budget > 0).then_some(i.vram_budget), context_overhead: 0 };
    let caps = MachineCaps { cards: vec![card], unified: false, ram_available: ram, vram_reserve: crate::offload::EXPERT_CACHE_HEADROOM, ram_reserve: 0, nvme_free, network_free: 0 };
    let tiers = super::machine::tiers_for(i.spec, &caps, profile.as_ref());
    let mut report = PlanReport::new(&plan(&demands, &tiers), &[]);
    if let Some(loc) = table_location(i.table_dir, i.checkpoint_dir) {
        mark_table_source(&mut report, &loc);
    }
    report
}

pub fn mark_table_source(report: &mut PlanReport, location: &str) {
    let engram = super::Dataset::Engram.label();
    for r in report.rows.iter_mut().filter(|r: &&mut ReportRow| r.dataset == engram) {
        r.source = Some(location.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{BoundReport, Dataset, Tier};

    fn report() -> PlanReport {
        let row = |d: Dataset| ReportRow {
            dataset: d.label().into(),
            tier: Tier::Nvme.label(),
            card: None,
            units: 1,
            resident_bytes: 1,
            reserved_bytes: 1,
            total_bytes: 1,
            fraction: 1.0,
            partial: None,
            miss_policy: None,
            decode_bytes_per_token: 0,
            prefill_bytes_per_token: 0,
            source: None,
        };
        let b = || BoundReport { link: None, tokens_per_second: None, note: String::new() };
        PlanReport { rows: vec![row(Dataset::Weights), row(Dataset::Engram)], unplaced: vec![], decode: b(), prefill: b() }
    }

    #[test]
    fn the_engram_row_says_where_the_table_lives() {
        assert_eq!(table_location(Some("/fast"), Some("/hub/snap")).unwrap(), "/fast (runtime.offload.table_dir)");
        assert_eq!(table_location(None, Some("/hub/snap")).unwrap(), "/hub/snap (checkpoint shards)");
        assert!(table_location(None, None).is_none());
        let mut r = report();
        mark_table_source(&mut r, "/fast (runtime.offload.table_dir)");
        assert_eq!(r.rows[1].source.as_deref(), Some("/fast (runtime.offload.table_dir)"));
        assert!(r.rows[0].source.is_none());
    }
}
