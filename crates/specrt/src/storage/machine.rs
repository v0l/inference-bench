use super::dataset::Dataset;
use super::extras::{extras_from_spec, extras_with_checkpoint};
use super::plan::{Demand, PlanParams, Stage, StoragePlan, demands, plan};
use super::report::PlanReport;
use super::tier::{Card, MachineCaps, MachineProfile, MachineTiers, Tier};
use crate::anatomy::ModelAnatomy;
use crate::spec::Spec;
use crate::structure::Structure;
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub const OPT_VRAM_BUDGET: &str = "runtime.offload.vram_budget";
pub const OPT_HOST_BUDGET: &str = "runtime.offload.host_budget";
pub const OPT_NVME_PATH: &str = "runtime.offload.nvme_path";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TierSource {
    pub ram_available: u64,
    pub nvme_free: u64,
    pub nvme_path: Option<String>,
    pub profile: Option<MachineProfile>,
    pub structure: Option<Structure>,
}

impl TierSource {
    pub fn local(structure: Option<Structure>) -> Self {
        let profile = MachineProfile::load(&MachineProfile::default_path()).ok().flatten();
        let ram = std::fs::read_to_string("/proc/meminfo").map_or(0, |t| crate::hardware::parse_meminfo(&t).1);
        let nvme_path = profile.as_ref().and_then(|p| p.nvme_path.clone());
        let nvme_free = nvme_path.as_deref().map_or(0, |d| crate::sessions::available_bytes(std::path::Path::new(d)));
        TierSource { ram_available: ram, nvme_free, nvme_path, profile, structure }
    }
}

pub struct MachineInput<'a> {
    pub spec: &'a Spec,
    pub source: &'a TierSource,
    pub cards: Vec<Card>,
    pub stages: Vec<Stage>,
    pub ctx: usize,
    pub seqs: usize,
    pub mtp: bool,
}

pub struct MachinePlan {
    pub plan: StoragePlan,
    pub tiers: MachineTiers,
    pub report: PlanReport,
    pub offload: BTreeMap<String, Value>,
}

impl MachinePlan {
    pub fn shortfall(&self) -> Option<String> {
        if self.plan.unplaced.is_empty() {
            return None;
        }
        let mut parts: Vec<String> = self.plan.unplaced.iter().map(|(d, b)| format!("{} of {}", super::report::human(*b), d.label())).collect();
        parts.sort();
        let ram = self.tiers.slots.iter().find(|s| s.tier == Tier::HostPinned).map_or(0, |s| s.capacity);
        let needs_ram = self.plan.unplaced.iter().any(|(d, _)| !d.legal_on(super::tier::TierKind::Nvme));
        let tier = match (self.tiers.slots.iter().find(|s| s.tier == Tier::Nvme), needs_ram) {
            (_, true) => format!("these cannot live on NVMe and host RAM ({} usable) and VRAM are full", super::report::human(ram)),
            (Some(s), false) => format!("the NVMe tier is full ({} free)", super::report::human(s.capacity)),
            (None, false) => "there is no NVMe tier (no NVMe folder in the machine profile: run hostbench --profile --nvme-tier)".to_string(),
        };
        Some(format!("{} fit on no tier: {tier}", parts.join(", ")))
    }
}

pub(super) fn tiers_for(spec: &Spec, caps: &MachineCaps, profile: Option<&MachineProfile>) -> MachineTiers {
    let tiers = MachineTiers::build(caps, profile);
    match &spec.stored {
        Some(s) => tiers.with_model_file(profile.and_then(|p| p.read_gbs_of(&s.file))),
        None => tiers,
    }
}

pub fn machine_plan(i: &MachineInput) -> MachinePlan {
    let mtp = if i.mtp { i.spec.mtp.as_ref().map_or(0, |m| m.layers) } else { 0 };
    let anatomy = ModelAnatomy::new(i.spec, mtp, Some(i.ctx));
    let chunk = crate::runtime::Layout::serving(i.spec, i.ctx, i.seqs, None).prefill_chunk;
    let extras = match &i.source.structure {
        Some(s) => extras_with_checkpoint(i.spec, s, chunk),
        None => extras_from_spec(i.spec, chunk),
    };
    let mut params = PlanParams::new(i.ctx, i.seqs, chunk);
    params.stages = i.stages.clone();
    let demands = demands(&anatomy, &extras, &params);
    let profile = i.source.profile.as_ref();
    let mut cards = i.cards.clone();
    for (k, c) in cards.iter_mut().enumerate() {
        if c.context_overhead == 0 {
            c.context_overhead = profile.and_then(|p| p.overhead_of(k)).unwrap_or(0);
        }
    }
    let caps = MachineCaps {
        cards,
        unified: false,
        ram_available: i.source.ram_available,
        vram_reserve: crate::offload::EXPERT_CACHE_HEADROOM,
        ram_reserve: i.spec.runtime.loader.host_budget_bytes(),
        nvme_free: i.source.nvme_free,
        network_free: 0,
    };
    let mut tiers = tiers_for(i.spec, &caps, profile);
    let local = tiers.slots.iter().find(|s| s.tier == Tier::Vram(0)).and_then(|s| s.gbs);
    if !i.stages.is_empty() {
        for s in tiers.slots.iter_mut().filter(|s| matches!(s.tier, Tier::PeerVram(_))) {
            s.gbs = local;
        }
    }
    let largest_layer = anatomy.layers.iter().map(|l| l.bytes - l.routed_bytes() - l.shared_bytes()).max().unwrap_or(0);
    let plan = plan(&demands, &tiers);
    let report = PlanReport::new(&plan, &[]);
    let offload = derive_offload(&plan, &caps, i.source, largest_layer);
    MachinePlan { plan, tiers, report, offload }
}

fn derive_offload(plan: &StoragePlan, caps: &MachineCaps, source: &TierSource, layer: u64) -> BTreeMap<String, Value> {
    let spills = |tier: &dyn Fn(Tier) -> bool| plan.rows.iter().any(|r| matches!(r.dataset, Dataset::Weights | Dataset::Experts) && r.units > 0 && tier(r.tier));
    let mut out = BTreeMap::new();
    if !spills(&|t| matches!(t, Tier::HostPinned | Tier::HostPageable | Tier::ModelFile | Tier::Nvme)) {
        return out;
    }
    let prefetch = crate::offload::OffloadSettings::default().prefetch_depth;
    let weights_off =
        plan.rows.iter().filter(|r| r.dataset == Dataset::Weights && matches!(r.tier, Tier::HostPinned | Tier::HostPageable | Tier::ModelFile | Tier::Nvme)).map(|r| r.bytes_resident).sum::<u64>();
    let staging = if weights_off > 0 { super::sizing::layer_staging(layer, prefetch) } else { 0 };
    let experts_off = plan.rows.iter().any(|r| r.dataset == Dataset::Experts && r.units > 0 && !matches!(r.tier, Tier::Vram(_) | Tier::PeerVram(_)));
    let headroom = if experts_off { caps.vram_reserve } else { 0 };
    let weights_on = |k: usize| {
        plan.rows
            .iter()
            .filter(|r| {
                r.tier.card() == Some(k) && !matches!(r.dataset, Dataset::KvFull | Dataset::KvWindow | Dataset::KvCompressed | Dataset::RecurrentState | Dataset::Activations | Dataset::Workspace)
            })
            .map(|r| r.bytes_reserved)
            .sum::<u64>()
    };
    let kv_on = |k: usize| {
        if experts_off {
            plan.rows.iter().filter(|r| r.tier.card() == Some(k) && matches!(r.dataset, Dataset::KvFull | Dataset::KvWindow | Dataset::KvCompressed)).map(|r| r.bytes_resident).sum::<u64>()
        } else {
            0
        }
    };
    let margin = if weights_off > 0 { layer / 2 } else { 0 };
    let budget = caps.cards.iter().enumerate().map(|(k, c)| (weights_on(k) + kv_on(k) + staging + headroom + margin + c.context_overhead).min(c.free_bytes)).min().unwrap_or(0);
    let host: u64 = plan.rows.iter().filter(|r| r.tier == Tier::HostPinned).map(|r| r.bytes_reserved).sum();
    let host_staging = if weights_off > 0 { super::sizing::host_layer_staging(layer, prefetch) } else { 0 };
    out.insert(OPT_VRAM_BUDGET.into(), json!(budget));
    out.insert(OPT_HOST_BUDGET.into(), json!((host + host_staging).max(1)));
    if spills(&|t| t == Tier::Nvme)
        && let Some(path) = &source.nvme_path
    {
        out.insert(OPT_NVME_PATH.into(), json!(path));
    }
    out
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SizeSplit {
    pub cards: usize,
    pub vram: u64,
    pub host: u64,
    pub nvme: u64,
    pub short: u64,
}

pub fn size_split(total_bytes: u64, card_free: &[u64], source: &TierSource, ram_reserve: u64) -> SizeSplit {
    let cards = card_free.iter().map(|&free_bytes| Card { free_bytes, bandwidth_gbs: None, budget: None, context_overhead: 0 }).collect();
    let caps =
        MachineCaps { cards, unified: false, ram_available: source.ram_available, vram_reserve: crate::offload::EXPERT_CACHE_HEADROOM, ram_reserve, nvme_free: source.nvme_free, network_free: 0 };
    let tiers = MachineTiers::build(&caps, source.profile.as_ref());
    let units = (total_bytes / 1_000_000_000).max(1);
    let p = plan(&[Demand::uniform(Dataset::Weights, total_bytes, units, total_bytes, 0)], &tiers);
    let on = |f: &dyn Fn(Tier) -> bool| p.rows.iter().filter(|r| f(r.tier)).map(|r| r.bytes_resident).sum::<u64>();
    SizeSplit {
        cards: p.rows.iter().filter(|r| r.tier.card().is_some() && r.units > 0).map(|r| r.tier).collect::<std::collections::BTreeSet<_>>().len(),
        vram: on(&|t| t.card().is_some()),
        host: on(&|t| matches!(t, Tier::HostPinned | Tier::HostPageable)),
        nvme: on(&|t| t == Tier::Nvme),
        short: p.unplaced.iter().map(|(_, b)| *b).sum(),
    }
}

pub fn expert_split(plan: &StoragePlan) -> (u64, u64, u64) {
    let units = |f: &dyn Fn(Tier) -> bool| plan.rows.iter().filter(|r| r.dataset == Dataset::Experts && f(r.tier)).map(|r| r.units).sum::<u64>();
    (units(&|t| matches!(t, Tier::Vram(_) | Tier::PeerVram(_))), units(&|t| matches!(t, Tier::HostPinned | Tier::HostPageable)), units(&|t| matches!(t, Tier::ModelFile | Tier::Nvme)))
}
