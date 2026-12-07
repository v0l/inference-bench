use super::dataset::{Dataset, MissPolicy};
use super::tier::{MachineTiers, Tier};
use crate::anatomy::{LayerKind, ModelAnatomy};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const CEILING_NOTE: &str = "ceiling, not a prediction";
pub const MAX_CHUNKS: usize = 4096;

pub fn chunk_units(d: &Demand, cap: usize) -> u64 {
    d.units.div_ceil(cap.max(1) as u64).max(1)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Demand {
    pub dataset: Dataset,
    pub bytes_total: u64,
    pub units: u64,
    pub unit_bytes: u64,
    pub touched_decode: u64,
    pub touched_prefill: u64,
    pub skew: Option<Vec<f64>>,
}

impl Demand {
    pub fn uniform(dataset: Dataset, bytes_total: u64, units: u64, touched_decode: u64, touched_prefill: u64) -> Self {
        let units = units.max(1);
        Demand { dataset, bytes_total, units, unit_bytes: bytes_total.div_ceil(units), touched_decode, touched_prefill, skew: None }
    }

    pub fn with_skew(mut self, weights: Vec<f64>) -> Self {
        self.skew = Some(weights);
        self
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Extras {
    pub window_tokens: Option<usize>,
    pub kv_per_token: Option<KvSplit>,
    pub engram_bytes: u64,
    pub engram_in_anatomy: u64,
    pub engram_row_bytes: u64,
    pub engram_rows_per_token: u64,
    pub ple_bytes: u64,
    pub ple_row_bytes: u64,
    pub hyper_bytes: u64,
    pub vision_bytes: u64,
    pub prompt_cache_bytes: u64,
    pub activations_bytes: u64,
    pub workspace_bytes: u64,
    pub embedding_row_bytes: u64,
    pub expert_entry_bytes: Option<u64>,
    pub expert_skew: Option<Vec<f64>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KvSplit {
    pub full: u64,
    pub window: u64,
    pub compressed: u64,
}

pub const BLOCK_BYTES: u64 = 1 << 20;

pub fn skew_from_hotlist(h: &crate::offload::ExpertHotlist, moe_layers: usize, experts: usize) -> Option<Vec<f64>> {
    if h.counts.len() != moe_layers || h.counts.iter().any(|l| l.len() != experts) || h.counts.iter().flatten().all(|&c| c == 0) {
        return None;
    }
    Some(h.counts.iter().flatten().map(|&c| c as f64).collect())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanParams {
    pub ctx: usize,
    pub seqs: usize,
    pub prefill_chunk: usize,
}

pub fn demands(a: &ModelAnatomy, x: &Extras, p: &PlanParams) -> Vec<Demand> {
    let mut out = Vec::new();
    let chunk = p.prefill_chunk.max(1) as u64;
    let seqs = p.seqs.max(1) as u64;
    let mut routed = a.moe.as_ref().map_or(0, |m| m.routed_bytes);
    let anatomy_routed = routed;
    if let (Some(m), Some(entry)) = (&a.moe, x.expert_entry_bytes) {
        routed = entry * (m.moe_layers * m.experts) as u64;
    }
    let shared = a.moe.as_ref().map_or(0, |m| a.layers.iter().map(|l| l.shared_bytes()).sum::<u64>() * (m.experts > 0) as u64);
    let layer_total: u64 = a.layers.iter().map(|l| l.bytes).sum();
    let weights = layer_total.saturating_sub(anatomy_routed).saturating_sub(shared).saturating_sub(x.engram_in_anatomy).saturating_sub(x.ple_bytes).saturating_sub(x.hyper_bytes);
    out.push(Demand::uniform(Dataset::Weights, weights, a.layers.len() as u64, weights, weights / chunk));
    if let Some(m) = &a.moe
        && routed > 0
    {
        let units = (m.moe_layers * m.experts).max(1) as u64;
        let active = m.active.unwrap_or(m.experts).min(m.experts) as u64;
        let touched = routed / m.experts.max(1) as u64 * active;
        let mut d = Demand::uniform(Dataset::Experts, routed, units, touched, routed / chunk);
        if let Some(w) = &x.expert_skew {
            d = d.with_skew(w.clone());
        }
        out.push(d);
    }
    if shared > 0 {
        out.push(Demand::uniform(Dataset::SharedExperts, shared, a.layers.len() as u64, shared, shared / chunk));
    }
    let embedding = 2 * a.embedding_params;
    let row = if x.embedding_row_bytes > 0 { x.embedding_row_bytes } else { embedding.div_ceil(a.embedding_params.max(1)) };
    let embed_touched = if a.head_tied { embedding } else { row };
    out.push(Demand::uniform(Dataset::Embedding, embedding, (embedding / row.max(1)).max(1), embed_touched, row));
    let head = crate::anatomy::quant_bytes(a.head_params, a.head_quant);
    if head > 0 {
        out.push(Demand::uniform(Dataset::Head, head, 1, head, head / chunk));
    }
    let kv_split = x.kv_per_token.unwrap_or_else(|| {
        let attn = a.count(LayerKind::Attention) as u64;
        let sliding = a.count(LayerKind::SlidingAttention) as u64;
        let layers = (attn + sliding).max(1);
        KvSplit { full: a.kv_bytes_per_token * attn / layers, window: a.kv_bytes_per_token * sliding / layers, compressed: 0 }
    });
    let ctx = p.ctx as u64;
    let window = x.window_tokens.map_or(ctx, |w| (w as u64).min(ctx));
    let kv = |dataset: Dataset, bytes_per_token: u64, tokens: u64, out: &mut Vec<Demand>| {
        let total = bytes_per_token * tokens * seqs;
        if total > 0 {
            out.push(Demand::uniform(dataset, total, tokens * seqs, bytes_per_token * tokens, bytes_per_token));
        }
    };
    kv(Dataset::KvFull, kv_split.full, ctx, &mut out);
    kv(Dataset::KvWindow, kv_split.window, window, &mut out);
    kv(Dataset::KvCompressed, kv_split.compressed, ctx, &mut out);
    if a.state_bytes_per_seq > 0 {
        let s = a.state_bytes_per_seq;
        out.push(Demand::uniform(Dataset::RecurrentState, s * seqs, seqs, s, s / chunk));
    }
    if x.engram_bytes > 0 {
        let rows = (x.engram_bytes / x.engram_row_bytes.max(1)).max(1);
        let touched = x.engram_rows_per_token * x.engram_row_bytes;
        out.push(Demand::uniform(Dataset::Engram, x.engram_bytes, rows, touched, touched));
    }
    if x.ple_bytes > 0 {
        let rows = (x.ple_bytes / x.ple_row_bytes.max(1)).max(1);
        out.push(Demand::uniform(Dataset::PleTable, x.ple_bytes, rows, x.ple_row_bytes, x.ple_row_bytes));
    }
    if x.hyper_bytes > 0 {
        out.push(Demand::uniform(Dataset::HyperConnection, x.hyper_bytes, a.layers.len() as u64, x.hyper_bytes, x.hyper_bytes / chunk));
    }
    if a.mtp_bytes > 0 {
        out.push(Demand::uniform(Dataset::Drafter, a.mtp_bytes, a.mtp_layers.max(1) as u64, a.mtp_bytes, a.mtp_bytes / chunk));
    }
    if x.vision_bytes > 0 {
        out.push(Demand::uniform(Dataset::VisionTower, x.vision_bytes, 1, 0, 0));
    }
    if x.prompt_cache_bytes > 0 {
        out.push(Demand::uniform(Dataset::PromptCache, x.prompt_cache_bytes, 1, 0, 0));
    }
    if x.activations_bytes > 0 {
        out.push(Demand::uniform(Dataset::Activations, x.activations_bytes, 1, 0, 0));
    }
    if x.workspace_bytes > 0 {
        out.push(Demand::uniform(Dataset::Workspace, x.workspace_bytes, 1, 0, 0));
    }
    out
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanRow {
    pub dataset: Dataset,
    pub tier: Tier,
    pub units: u64,
    pub bytes_resident: u64,
    pub bytes_total: u64,
    pub fraction: f64,
    pub decode_bytes_per_token: u64,
    pub prefill_bytes_per_token: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartialLoad {
    pub dataset: Dataset,
    pub total_units: u64,
    pub by_tier: Vec<(Tier, u64, u64)>,
    pub unplaced_units: u64,
    pub policy: MissPolicy,
    pub summary: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ceiling {
    pub link: Tier,
    pub seconds_per_token: f64,
    pub tokens_per_second: f64,
    pub note: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Bound {
    Ceiling(Ceiling),
    Unmeasured(Vec<Tier>),
    NoTraffic,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StoragePlan {
    pub rows: Vec<PlanRow>,
    pub partial: Vec<PartialLoad>,
    pub unplaced: Vec<(Dataset, u64)>,
    pub decode_by_tier: Vec<(Tier, u64)>,
    pub prefill_by_tier: Vec<(Tier, u64)>,
    pub decode_bound: Bound,
    pub prefill_bound: Bound,
}

impl StoragePlan {
    pub fn fits(&self) -> bool {
        self.unplaced.is_empty()
    }

    pub fn resident(&self, dataset: Dataset, tier: Tier) -> u64 {
        self.rows.iter().filter(|r| r.dataset == dataset && r.tier == tier).map(|r| r.bytes_resident).sum()
    }

    pub fn units_on(&self, dataset: Dataset, tier: Tier) -> u64 {
        self.rows.iter().filter(|r| r.dataset == dataset && r.tier == tier).map(|r| r.units).sum()
    }
}

struct Chunk {
    dataset: usize,
    index: usize,
    units: u64,
    traffic_decode: f64,
    traffic_prefill: f64,
    density: f64,
}

fn chunks_of(i: usize, d: &Demand, cap: usize) -> Vec<Chunk> {
    let step = chunk_units(d, cap);
    let n = d.units.div_ceil(step) as usize;
    let weights: Option<Vec<f64>> = match &d.skew {
        Some(w) if w.len() as u64 == d.units => {
            let mut w = w.clone();
            w.sort_by(|a, b| b.partial_cmp(a).unwrap());
            Some(w)
        }
        _ => None,
    };
    let sum: f64 = weights.as_ref().map_or(0.0, |w| w.iter().sum::<f64>().max(f64::MIN_POSITIVE));
    (0..n)
        .map(|c| {
            let lo = c as u64 * step;
            let hi = ((c as u64 + 1) * step).min(d.units);
            let share = match &weights {
                Some(w) => w[lo as usize..hi as usize].iter().sum::<f64>() / sum,
                None => (hi - lo) as f64 / d.units as f64,
            };
            let bytes = ((hi - lo) * d.unit_bytes) as f64;
            let traffic_decode = d.touched_decode as f64 * share;
            let density = if d.dataset.required_fast() {
                f64::INFINITY
            } else if bytes > 0.0 {
                traffic_decode / bytes
            } else {
                0.0
            };
            Chunk { dataset: i, index: c, units: hi - lo, traffic_decode, traffic_prefill: d.touched_prefill as f64 * share, density }
        })
        .collect()
}

#[derive(Default)]
struct Cell {
    units: u64,
    bytes: u64,
    decode: f64,
    prefill: f64,
}

pub fn plan(demands: &[Demand], tiers: &MachineTiers) -> StoragePlan {
    plan_capped(demands, tiers, MAX_CHUNKS)
}

pub fn plan_capped(demands: &[Demand], tiers: &MachineTiers, cap: usize) -> StoragePlan {
    let mut chunks: Vec<Chunk> = demands.iter().enumerate().flat_map(|(i, d)| chunks_of(i, d, cap)).collect();
    chunks.sort_by(|a, b| b.density.partial_cmp(&a.density).unwrap().then(demands[a.dataset].dataset.cmp(&demands[b.dataset].dataset)).then(a.index.cmp(&b.index)));
    let mut free: Vec<u64> = tiers.slots.iter().map(|s| s.capacity).collect();
    let mut left: Vec<u64> = demands.iter().map(|d| d.bytes_total).collect();
    let mut cells: BTreeMap<(Dataset, Tier), Cell> = BTreeMap::new();
    let mut unplaced_units: BTreeMap<Dataset, u64> = BTreeMap::new();
    for c in &chunks {
        let d = &demands[c.dataset];
        let mut todo = c.units;
        for (t, slot) in tiers.slots.iter().enumerate() {
            if todo == 0 {
                break;
            }
            if !d.dataset.legal_on(slot.tier.kind()) {
                continue;
            }
            let fit = free[t].checked_div(d.unit_bytes).unwrap_or(todo);
            let k = todo.min(fit);
            if k == 0 {
                continue;
            }
            let bytes = (k * d.unit_bytes).min(left[c.dataset]);
            free[t] -= bytes.min(free[t]);
            left[c.dataset] -= bytes;
            let frac = k as f64 / c.units as f64;
            let cell = cells.entry((d.dataset, slot.tier)).or_default();
            cell.units += k;
            cell.bytes += bytes;
            cell.decode += c.traffic_decode * frac;
            cell.prefill += c.traffic_prefill * frac;
            todo -= k;
        }
        if todo > 0 {
            *unplaced_units.entry(d.dataset).or_default() += todo;
        }
    }
    let mut rows = Vec::new();
    let mut decode_by: BTreeMap<Tier, f64> = BTreeMap::new();
    let mut prefill_by: BTreeMap<Tier, f64> = BTreeMap::new();
    for ((dataset, tier), cell) in &cells {
        let total = demands.iter().find(|d| d.dataset == *dataset).map_or(0, |d| d.bytes_total);
        *decode_by.entry(*tier).or_default() += cell.decode;
        *prefill_by.entry(*tier).or_default() += cell.prefill;
        rows.push(PlanRow {
            dataset: *dataset,
            tier: *tier,
            units: cell.units,
            bytes_resident: cell.bytes,
            bytes_total: total,
            fraction: if total == 0 { 1.0 } else { cell.bytes as f64 / total as f64 },
            decode_bytes_per_token: cell.decode.round() as u64,
            prefill_bytes_per_token: cell.prefill.round() as u64,
        });
    }
    let unplaced: Vec<(Dataset, u64)> = demands.iter().enumerate().filter(|(i, _)| left[*i] > 0).map(|(i, d)| (d.dataset, left[i])).collect();
    let partial = partials(demands, &rows, &unplaced_units);
    let decode_by_tier: Vec<(Tier, u64)> = decode_by.iter().map(|(t, b)| (*t, b.round() as u64)).collect();
    let prefill_by_tier: Vec<(Tier, u64)> = prefill_by.iter().map(|(t, b)| (*t, b.round() as u64)).collect();
    StoragePlan { rows, partial, unplaced, decode_bound: bound(&decode_by_tier, tiers), prefill_bound: bound(&prefill_by_tier, tiers), decode_by_tier, prefill_by_tier }
}

fn bound(by_tier: &[(Tier, u64)], tiers: &MachineTiers) -> Bound {
    let moving: Vec<&(Tier, u64)> = by_tier.iter().filter(|(_, b)| *b > 0).collect();
    if moving.is_empty() {
        return Bound::NoTraffic;
    }
    let unmeasured: Vec<Tier> = moving.iter().filter(|(t, _)| tiers.gbs(*t).is_none()).map(|(t, _)| *t).collect();
    if !unmeasured.is_empty() {
        return Bound::Unmeasured(unmeasured);
    }
    let (link, seconds) = moving.iter().map(|(t, b)| (*t, *b as f64 / (tiers.gbs(*t).unwrap() * 1e9))).fold((Tier::Network, 0.0), |acc, x| if x.1 > acc.1 { x } else { acc });
    Bound::Ceiling(Ceiling { link, seconds_per_token: seconds, tokens_per_second: 1.0 / seconds, note: CEILING_NOTE.into() })
}

fn partials(demands: &[Demand], rows: &[PlanRow], unplaced_units: &BTreeMap<Dataset, u64>) -> Vec<PartialLoad> {
    let mut out = Vec::new();
    for d in demands {
        let mine: Vec<&PlanRow> = rows.iter().filter(|r| r.dataset == d.dataset).collect();
        let off_vram = mine.iter().any(|r| !matches!(r.tier, Tier::Vram(_)));
        let missing = unplaced_units.get(&d.dataset).copied().unwrap_or(0);
        if !off_vram && missing == 0 && mine.len() <= 1 {
            continue;
        }
        let by_tier: Vec<(Tier, u64, u64)> = mine.iter().map(|r| (r.tier, r.units, r.bytes_resident)).collect();
        let parts: Vec<String> = by_tier.iter().map(|(t, u, _)| format!("{u} in {}", t.label())).collect();
        let mut summary = format!("{}: {} of {} {} ({})", d.dataset.label(), d.units - missing, d.units, d.dataset.unit(), parts.join(", "));
        if off_vram || missing > 0 {
            summary.push_str(&format!("; not resident in vram: {}", d.dataset.miss_policy().label()));
        }
        if missing > 0 {
            summary.push_str(&format!("; {missing} {} fit nowhere", d.dataset.unit()));
        }
        if d.dataset.access() == super::dataset::Access::HotSet {
            summary.push_str(if d.skew.is_some() { "; hot set from the stored hotlist" } else { "; uniform, no hotlist" });
        }
        out.push(PartialLoad { dataset: d.dataset, total_units: d.units, by_tier, unplaced_units: missing, policy: d.dataset.miss_policy(), summary });
    }
    out
}
