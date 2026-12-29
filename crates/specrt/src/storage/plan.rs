use super::dataset::{Access, Dataset, MissPolicy};
use super::tier::{MachineTiers, Tier, TierKind};
use crate::anatomy::{LayerKind, ModelAnatomy};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const CEILING_NOTE: &str = "ceiling, not a prediction";
pub const MAX_CHUNKS: usize = 16384;

pub fn chunk_units(d: &Demand, cap: usize) -> u64 {
    d.units.div_ceil(cap.max(1) as u64).max(1)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Demand {
    pub dataset: Dataset,
    pub card: Option<usize>,
    pub bytes_total: u64,
    pub units: u64,
    pub unit_bytes: u64,
    pub touched_decode: u64,
    pub touched_prefill: u64,
    pub skew: Option<Vec<f64>>,
    pub host_cache: u64,
    pub resident_first: bool,
    #[serde(default)]
    pub unit_sizes: Option<Vec<u64>>,
}

impl Demand {
    pub fn uniform(dataset: Dataset, bytes_total: u64, units: u64, touched_decode: u64, touched_prefill: u64) -> Self {
        let units = units.max(1);
        Demand { dataset, card: None, bytes_total, units, unit_bytes: bytes_total.div_ceil(units), touched_decode, touched_prefill, skew: None, host_cache: 0, resident_first: false, unit_sizes: None }
    }

    pub fn with_unit_sizes(mut self, slot: u64, sizes: Vec<u64>) -> Self {
        assert_eq!(sizes.len() as u64, self.units, "one size for each unit");
        assert_eq!(sizes.iter().sum::<u64>(), self.bytes_total, "the sizes add up to the dataset");
        self.unit_bytes = sizes.iter().copied().fold(slot, u64::max);
        self.unit_sizes = Some(sizes);
        self
    }

    pub fn with_skew(mut self, weights: Vec<f64>) -> Self {
        self.skew = Some(weights);
        self
    }

    pub fn on_card(mut self, card: Option<usize>) -> Self {
        self.card = card;
        self
    }

    pub fn with_host_cache(mut self, bytes: u64) -> Self {
        self.host_cache = bytes;
        self
    }

    pub fn resident_first(mut self) -> Self {
        self.resident_first = true;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stage {
    pub card: usize,
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvClass {
    Full,
    Window,
    Compressed,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvLayer {
    pub layer: usize,
    pub class: KvClass,
    pub bytes_per_token: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Extras {
    pub window_tokens: Option<usize>,
    pub kv_per_token: Option<KvSplit>,
    pub kv_layers: Vec<KvLayer>,
    pub engram_bytes: u64,
    pub engram_in_anatomy: u64,
    pub engram_by_layer: Vec<(usize, u64)>,
    pub engram_layers: Vec<usize>,
    pub engram_tables: u64,
    pub engram_row_cache_bytes: u64,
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
    pub expert_sizes: Vec<Vec<u64>>,
    pub drafter_bytes: u64,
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

#[derive(Clone, Debug, PartialEq)]
pub struct PlanParams {
    pub ctx: usize,
    pub seqs: usize,
    pub prefill_chunk: usize,
    pub stages: Vec<Stage>,
    pub kv_tokens: Option<usize>,
}

impl PlanParams {
    pub fn new(ctx: usize, seqs: usize, prefill_chunk: usize) -> Self {
        PlanParams { ctx, seqs, prefill_chunk, stages: Vec::new(), kv_tokens: None }
    }
}

fn kv_in_range(a: &ModelAnatomy, x: &Extras, start: usize, end: usize, total_layers: usize) -> KvSplit {
    if !x.kv_layers.is_empty() {
        let mut s = KvSplit::default();
        for k in x.kv_layers.iter().filter(|k| (start..end).contains(&k.layer)) {
            match k.class {
                KvClass::Full => s.full += k.bytes_per_token,
                KvClass::Window => s.window += k.bytes_per_token,
                KvClass::Compressed => s.compressed += k.bytes_per_token,
            }
        }
        return s;
    }
    let whole = x.kv_per_token.unwrap_or_else(|| {
        let attn = a.count(LayerKind::Attention) as u64;
        let sliding = a.count(LayerKind::SlidingAttention) as u64;
        let layers = (attn + sliding).max(1);
        KvSplit { full: a.kv_bytes_per_token * attn / layers, window: a.kv_bytes_per_token * sliding / layers, compressed: 0 }
    });
    let span = (end - start) as u64;
    let total = total_layers.max(1) as u64;
    KvSplit { full: whole.full * span / total, window: whole.window * span / total, compressed: whole.compressed * span / total }
}

pub fn demands(a: &ModelAnatomy, x: &Extras, p: &PlanParams) -> Vec<Demand> {
    let mut out = Vec::new();
    let chunk = p.prefill_chunk.max(1) as u64;
    let seqs = p.seqs.max(1) as u64;
    let total_layers = a.layers.len();
    let stages: Vec<(Option<usize>, usize, usize)> =
        if p.stages.is_empty() { vec![(None, 0, total_layers)] } else { p.stages.iter().map(|s| (Some(s.card), s.start, s.end.min(total_layers))).collect() };
    let first_card = stages.first().and_then(|s| s.0);
    let last_card = stages.last().and_then(|s| s.0);
    let moe_before = |layer: usize| a.layers[..layer].iter().filter(|l| l.moe).count();
    let entry = x.expert_entry_bytes;
    let experts_per_layer = a.moe.as_ref().map_or(0, |m| m.experts) as u64;
    let routed_of = |l: &crate::anatomy::LayerInfo| match (l.moe, entry) {
        (true, Some(e)) if x.expert_sizes.is_empty() => e * experts_per_layer,
        _ => l.routed_bytes(),
    };
    let ctx = p.ctx as u64;
    let window = x.window_tokens.map_or(ctx, |w| (w as u64).min(ctx));
    let hyper_per_layer = x.hyper_bytes / total_layers.max(1) as u64;
    for &(card, start, end) in &stages {
        let layers = &a.layers[start..end];
        let n = layers.len() as u64;
        let engram_here: u64 = x.engram_by_layer.iter().filter(|(l, _)| (start..end).contains(l)).map(|(_, b)| *b).sum();
        let routed: u64 = layers.iter().map(routed_of).sum();
        let shared: u64 = layers.iter().map(|l| l.shared_bytes()).sum();
        let hyper = hyper_per_layer * n;
        let layer_total: u64 = layers.iter().map(|l| l.bytes - l.routed_bytes()).sum();
        let weights = layer_total.saturating_sub(shared).saturating_sub(engram_here).saturating_sub(hyper);
        out.push(Demand::uniform(Dataset::Weights, weights, n, weights, weights / chunk).on_card(card));
        if let Some(m) = &a.moe
            && routed > 0
        {
            let moe_layers = layers.iter().filter(|l| l.moe).count() as u64;
            let units = (moe_layers * m.experts as u64).max(1);
            let active = m.active.unwrap_or(m.experts).min(m.experts) as u64;
            let touched = routed / units.max(1) * active * moe_layers;
            let mut d = Demand::uniform(Dataset::Experts, routed, units, touched, routed / chunk).on_card(card);
            let sizes: Vec<u64> = x.expert_sizes.iter().take(end).skip(start).flatten().copied().collect();
            if sizes.len() as u64 == units {
                d = d.with_unit_sizes(entry.unwrap_or(0), sizes);
            }
            if let Some(w) = &x.expert_skew {
                let lo = moe_before(start) * m.experts;
                let hi = lo + units as usize;
                if hi <= w.len() {
                    d = d.with_skew(w[lo..hi].to_vec());
                }
            }
            out.push(d);
        }
        if shared > 0 {
            out.push(Demand::uniform(Dataset::SharedExperts, shared, n, shared, shared / chunk).on_card(card));
        }
        if hyper > 0 {
            out.push(Demand::uniform(Dataset::HyperConnection, hyper, n, hyper, hyper / chunk).on_card(card));
        }
        let kv = kv_in_range(a, x, start, end, total_layers);
        let mut push_kv = |dataset: Dataset, bytes_per_token: u64, tokens: u64| {
            let cells = p.kv_tokens.map_or(tokens * seqs, |pool| (pool as u64).min(tokens * seqs));
            let total = bytes_per_token * cells;
            if total > 0 {
                out.push(Demand::uniform(dataset, total, cells, bytes_per_token * tokens.min(cells), bytes_per_token).on_card(card));
            }
        };
        push_kv(Dataset::KvFull, kv.full, ctx);
        push_kv(Dataset::KvWindow, kv.window, window);
        push_kv(Dataset::KvCompressed, kv.compressed, ctx);
        if a.state_bytes_per_seq > 0 {
            let s = a.state_bytes_per_seq * n / total_layers.max(1) as u64;
            out.push(Demand::uniform(Dataset::RecurrentState, s * seqs, seqs, s, s / chunk).on_card(card));
        }
        if x.workspace_bytes > 0 {
            out.push(Demand::uniform(Dataset::Workspace, x.workspace_bytes, 1, 0, 0).on_card(card));
        }
        if x.activations_bytes > 0 {
            out.push(Demand::uniform(Dataset::Activations, x.activations_bytes, 1, 0, 0).on_card(card));
        }
    }
    let embedding = a.embedding_bytes;
    let row = if x.embedding_row_bytes > 0 { x.embedding_row_bytes } else { embedding.div_ceil(a.embedding_params.max(1)) };
    let embed_touched = if a.head_tied { embedding } else { row };
    out.push(Demand::uniform(Dataset::Embedding, embedding, (embedding / row.max(1)).max(1), embed_touched, row).on_card(first_card).resident_first());
    let head = a.head_bytes;
    if head > 0 {
        out.push(Demand::uniform(Dataset::Head, head, 1, head, head / chunk).on_card(last_card).resident_first());
    }
    if x.engram_bytes > 0 {
        let rows = (x.engram_bytes / x.engram_row_bytes.max(1)).max(1);
        let touched = x.engram_rows_per_token * x.engram_row_bytes;
        out.push(Demand::uniform(Dataset::Engram, x.engram_bytes, rows, touched, touched).with_host_cache(x.engram_row_cache_bytes));
    }
    if x.ple_bytes > 0 {
        let rows = (x.ple_bytes / x.ple_row_bytes.max(1)).max(1);
        out.push(Demand::uniform(Dataset::PleTable, x.ple_bytes, rows, x.ple_row_bytes, x.ple_row_bytes));
    }
    if a.mtp_bytes > 0 {
        out.push(Demand::uniform(Dataset::Drafter, a.mtp_bytes, a.mtp_layers.max(1) as u64, a.mtp_bytes, a.mtp_bytes / chunk).on_card(last_card));
    } else if x.drafter_bytes > 0 {
        out.push(Demand::uniform(Dataset::Drafter, x.drafter_bytes, 1, 0, 0).on_card(last_card));
    }
    if x.vision_bytes > 0 {
        out.push(Demand::uniform(Dataset::VisionTower, x.vision_bytes, 1, 0, 0));
    }
    if x.prompt_cache_bytes > 0 {
        out.push(Demand::uniform(Dataset::PromptCache, x.prompt_cache_bytes, 1, 0, 0));
    }
    out
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanRow {
    pub dataset: Dataset,
    pub card: Option<usize>,
    pub tier: Tier,
    pub units: u64,
    pub bytes_resident: u64,
    #[serde(default)]
    pub bytes_reserved: u64,
    pub bytes_total: u64,
    pub fraction: f64,
    pub decode_bytes_per_token: u64,
    pub prefill_bytes_per_token: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartialLoad {
    pub dataset: Dataset,
    pub card: Option<usize>,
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

    pub fn units_of_card(&self, dataset: Dataset, card: Option<usize>) -> u64 {
        self.rows.iter().filter(|r| r.dataset == dataset && r.card == card).map(|r| r.units).sum()
    }

    pub fn units_on_card(&self, dataset: Dataset, card: usize) -> u64 {
        self.rows.iter().filter(|r| r.dataset == dataset && r.tier.card() == Some(card)).map(|r| r.units).sum()
    }

    pub fn residency_of(&self, dataset: Dataset) -> Option<kir::residency::Residency> {
        let mut by: Vec<(kir::residency::Residency, u64)> = Vec::new();
        for r in self.rows.iter().filter(|r| r.dataset == dataset && r.units > 0) {
            let Some(res) = r.tier.residency() else { continue };
            match by.iter_mut().find(|(k, _)| *k == res) {
                Some((_, b)) => *b += r.bytes_resident,
                None => by.push((res, r.bytes_resident)),
            }
        }
        by.into_iter().max_by_key(|(res, b)| (*b, std::cmp::Reverse(*res))).map(|(res, _)| res)
    }

    pub fn bytes_on_card(&self, card: usize) -> u64 {
        self.rows.iter().filter(|r| r.tier.card() == Some(card)).map(|r| r.bytes_reserved).sum()
    }
}

struct Chunk {
    dataset: usize,
    index: usize,
    units: u64,
    sizes: Option<Vec<u64>>,
    traffic_decode: f64,
    traffic_prefill: f64,
    density: f64,
}

fn chunks_of(i: usize, d: &Demand, cap: usize) -> Vec<Chunk> {
    let step = chunk_units(d, cap);
    let n = d.units.div_ceil(step) as usize;
    let skew = d.skew.as_ref().filter(|w| w.len() as u64 == d.units);
    let mut order: Vec<usize> = if skew.is_some() || d.unit_sizes.is_some() { (0..d.units as usize).collect() } else { Vec::new() };
    if let Some(w) = skew {
        order.sort_by(|&a, &b| w[b].partial_cmp(&w[a]).unwrap());
    }
    let weights: Option<Vec<f64>> = skew.map(|w| order.iter().map(|&i| w[i]).collect());
    let sizes: Option<Vec<u64>> = d.unit_sizes.as_ref().map(|s| order.iter().map(|&i| s[i]).collect());
    let sum: f64 = weights.as_ref().map_or(0.0, |w| w.iter().sum::<f64>().max(f64::MIN_POSITIVE));
    let read = |i: usize| weights.as_ref().map_or(1.0, |w| w[i]) * sizes.as_ref().map_or(1.0, |s| s[i] as f64);
    let read_sum: f64 = if sizes.is_some() { (0..d.units as usize).map(read).sum::<f64>().max(f64::MIN_POSITIVE) } else { 0.0 };
    (0..n)
        .map(|c| {
            let lo = c as u64 * step;
            let hi = ((c as u64 + 1) * step).min(d.units);
            let share = match &weights {
                Some(w) => w[lo as usize..hi as usize].iter().sum::<f64>() / sum,
                None => (hi - lo) as f64 / d.units as f64,
            };
            let bytes = ((hi - lo) * d.unit_bytes) as f64;
            let read_share = if sizes.is_some() { (lo as usize..hi as usize).map(read).sum::<f64>() / read_sum } else { share };
            let density = if d.dataset.required_fast() || d.resident_first {
                f64::INFINITY
            } else if bytes > 0.0 {
                d.touched_decode as f64 * share / bytes
            } else {
                0.0
            };
            Chunk {
                dataset: i,
                index: c,
                units: hi - lo,
                sizes: sizes.as_ref().map(|s| s[lo as usize..hi as usize].to_vec()),
                traffic_decode: d.touched_decode as f64 * read_share,
                traffic_prefill: d.touched_prefill as f64 * read_share,
                density,
            }
        })
        .collect()
}

#[derive(Default)]
struct Cell {
    units: u64,
    bytes: u64,
    reserved: u64,
    decode: f64,
    prefill: f64,
}

pub fn plan(demands: &[Demand], tiers: &MachineTiers) -> StoragePlan {
    plan_capped(demands, tiers, MAX_CHUNKS)
}

fn tier_allows(d: &Demand, tier: Tier) -> bool {
    match (d.card, tier.card()) {
        (Some(want), Some(have)) if want != have => false,
        (Some(_), Some(_)) => d.dataset.legal_on(TierKind::Vram) || d.dataset.legal_on(tier.kind()),
        _ => d.dataset.legal_on(tier.kind()),
    }
}

pub fn plan_capped(demands: &[Demand], tiers: &MachineTiers, cap: usize) -> StoragePlan {
    let mut chunks: Vec<Chunk> = demands.iter().enumerate().flat_map(|(i, d)| chunks_of(i, d, cap)).collect();
    chunks.sort_by(|a, b| {
        b.density
            .partial_cmp(&a.density)
            .unwrap()
            .then(demands[a.dataset].dataset.cmp(&demands[b.dataset].dataset))
            .then(demands[a.dataset].card.cmp(&demands[b.dataset].card))
            .then(a.index.cmp(&b.index))
    });
    let reserved_host: u64 = demands.iter().map(|d| d.host_cache).sum();
    let stage_cards: Vec<usize> = {
        let mut c: Vec<usize> = demands.iter().filter_map(|d| d.card).collect();
        c.sort();
        c.dedup();
        c
    };
    let host_index = tiers.slots.iter().position(|s| s.tier == Tier::HostPinned);
    let host_pool = host_index.map_or(0, |i| tiers.slots[i].capacity.saturating_sub(reserved_host).min(tiers.slots[i].budget.unwrap_or(u64::MAX)));
    let mut host_by_card: BTreeMap<usize, u64> = stage_cards.iter().map(|c| (*c, host_pool / stage_cards.len().max(1) as u64)).collect();
    let mut free: Vec<u64> = tiers
        .slots
        .iter()
        .map(|s| {
            let cap = if s.tier == Tier::HostPinned { host_pool } else { s.capacity };
            cap.min(s.budget.unwrap_or(u64::MAX))
        })
        .collect();
    let mut left: Vec<u64> = demands.iter().map(|d| d.bytes_total).collect();
    let mut cells: BTreeMap<(usize, Tier), Cell> = BTreeMap::new();
    let mut unplaced_units: BTreeMap<usize, u64> = BTreeMap::new();
    for c in &chunks {
        let d = &demands[c.dataset];
        let mut todo = c.units;
        for (t, slot) in tiers.slots.iter().enumerate() {
            if todo == 0 {
                break;
            }
            if !tier_allows(d, slot.tier) {
                continue;
            }
            let host_share = |by: &BTreeMap<usize, u64>| match d.card {
                Some(c) if slot.tier == Tier::HostPinned && by.contains_key(&c) => Some(by[&c]),
                _ => None,
            };
            let room = host_share(&host_by_card).map_or(free[t], |share| share.min(free[t]));
            let fit = room.checked_div(d.unit_bytes).unwrap_or(todo);
            let k = todo.min(fit);
            if k == 0 {
                continue;
            }
            let slots = (k * d.unit_bytes).min(left[c.dataset]);
            let (bytes, reserved) = match &c.sizes {
                None => (slots, slots),
                Some(s) => {
                    let from = (c.units - todo) as usize;
                    let bytes = s[from..from + k as usize].iter().sum();
                    (bytes, if slot.tier == Tier::ModelFile { bytes } else { k * d.unit_bytes })
                }
            };
            free[t] -= reserved.min(free[t]);
            if let (Some(card), Tier::HostPinned) = (d.card, slot.tier)
                && let Some(share) = host_by_card.get_mut(&card)
            {
                *share -= reserved.min(*share);
            }
            left[c.dataset] -= bytes;
            let frac = k as f64 / c.units as f64;
            let cell = cells.entry((c.dataset, slot.tier)).or_default();
            cell.units += k;
            cell.bytes += bytes;
            cell.reserved += reserved;
            cell.decode += c.traffic_decode * frac;
            cell.prefill += c.traffic_prefill * frac;
            todo -= k;
        }
        if todo > 0 {
            *unplaced_units.entry(c.dataset).or_default() += todo;
        }
    }
    let mut rows = Vec::new();
    let mut decode_by: BTreeMap<Tier, f64> = BTreeMap::new();
    let mut prefill_by: BTreeMap<Tier, f64> = BTreeMap::new();
    for ((di, tier), cell) in &cells {
        let d = &demands[*di];
        *decode_by.entry(*tier).or_default() += cell.decode;
        *prefill_by.entry(*tier).or_default() += cell.prefill;
        rows.push(PlanRow {
            dataset: d.dataset,
            card: d.card,
            tier: *tier,
            units: cell.units,
            bytes_resident: cell.bytes,
            bytes_reserved: cell.reserved,
            bytes_total: d.bytes_total,
            fraction: if d.bytes_total == 0 { 1.0 } else { cell.bytes as f64 / d.bytes_total as f64 },
            decode_bytes_per_token: cell.decode.round() as u64,
            prefill_bytes_per_token: cell.prefill.round() as u64,
        });
    }
    let unplaced: Vec<(Dataset, u64)> = demands.iter().enumerate().filter(|(i, _)| left[*i] > 0).map(|(i, d)| (d.dataset, left[i])).collect();
    let partial = partials(demands, &cells, &unplaced_units);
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

fn partials(demands: &[Demand], cells: &BTreeMap<(usize, Tier), Cell>, unplaced_units: &BTreeMap<usize, u64>) -> Vec<PartialLoad> {
    let mut out = Vec::new();
    for (i, d) in demands.iter().enumerate() {
        let mine: Vec<(&Tier, &Cell)> = cells.iter().filter(|((di, _), _)| *di == i).map(|((_, t), c)| (t, c)).collect();
        let off_vram = mine.iter().any(|(t, _)| !matches!(t, Tier::Vram(_)));
        let missing = unplaced_units.get(&i).copied().unwrap_or(0);
        if !off_vram && missing == 0 && mine.len() <= 1 && d.host_cache == 0 {
            continue;
        }
        let by_tier: Vec<(Tier, u64, u64)> = mine.iter().map(|(t, c)| (**t, c.units, c.bytes)).collect();
        let parts: Vec<String> = by_tier.iter().map(|(t, u, _)| format!("{u} in {}", t.label())).collect();
        let scope = d.card.map_or(String::new(), |c| format!(" on card {c}"));
        let mut summary = format!("{}{}: {} of {} {} ({})", d.dataset.label(), scope, d.units - missing, d.units, d.dataset.unit(), parts.join(", "));
        if off_vram || missing > 0 {
            summary.push_str(&format!("; not resident in vram: {}", d.dataset.miss_policy().label()));
        }
        if missing > 0 {
            summary.push_str(&format!("; {missing} {} fit nowhere", d.dataset.unit()));
        }
        if d.host_cache > 0 {
            summary.push_str(&format!("; row cache {} MB host pinned, hit ratio unmeasured", d.host_cache >> 20));
        }
        if d.dataset.access() == Access::HotSet && d.dataset == Dataset::Experts {
            summary.push_str(if d.skew.is_some() { "; hot set from the stored hotlist" } else { "; uniform, no hotlist" });
        }
        out.push(PartialLoad { dataset: d.dataset, card: d.card, total_units: d.units, by_tier, unplaced_units: missing, policy: d.dataset.miss_policy(), summary });
    }
    out
}

pub fn host_kind() -> TierKind {
    TierKind::HostPinned
}
