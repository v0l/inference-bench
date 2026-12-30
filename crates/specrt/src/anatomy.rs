use crate::spec::{Block, Quant, Spec};
use crate::stored::StoredLayer;

pub const DEFAULT_MAX_CONTEXT: usize = 262_144;

pub fn default_max_context(spec: &Spec) -> usize {
    crate::engine::model_max_context(spec).unwrap_or(DEFAULT_MAX_CONTEXT)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Attention,
    SlidingAttention,
    DeltaNet,
    Mlp,
}

impl LayerKind {
    pub fn label(self) -> &'static str {
        match self {
            LayerKind::Attention => "full attention",
            LayerKind::SlidingAttention => "sliding attention",
            LayerKind::DeltaNet => "gated delta-net",
            LayerKind::Mlp => "mlp only",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayerInfo {
    pub index: usize,
    pub kind: LayerKind,
    pub mixer_quant: Quant,
    pub mlp_quant: Quant,
    pub mixer_params: u64,
    pub mlp_params: u64,
    pub moe: bool,
    pub router_params: u64,
    pub routed_params: u64,
    pub routed_stored: Option<u64>,
    pub stored: Option<StoredLayer>,
    pub shared_params: u64,
    pub active_params: u64,
    pub active_bytes: u64,
    pub norm_params: u64,
    pub params: u64,
    pub bytes: u64,
}

impl LayerInfo {
    pub fn dense_params(&self) -> u64 {
        self.mlp_params - self.router_params - self.routed_params - self.shared_params
    }

    pub fn routed_bytes(&self) -> u64 {
        self.routed_stored.unwrap_or_else(|| quant_bytes(self.routed_params, self.mlp_quant))
    }

    pub fn shared_bytes(&self) -> u64 {
        self.stored.map_or_else(|| quant_bytes(self.shared_params, self.mlp_quant), |s| s.shared)
    }

    pub fn dense_bytes(&self) -> u64 {
        self.stored.map_or_else(|| quant_bytes(self.dense_params(), self.mlp_quant), |s| s.dense)
    }

    pub fn router_bytes(&self) -> u64 {
        self.stored.map_or(2 * self.router_params, |s| s.router)
    }

    pub fn mlp_bytes(&self) -> u64 {
        self.dense_bytes() + self.routed_bytes() + self.shared_bytes() + self.router_bytes()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MoeSummary {
    pub experts: usize,
    pub active: Option<usize>,
    pub expert_intermediate: usize,
    pub shared_intermediate: usize,
    pub moe_layers: usize,
    pub routed_params: u64,
    pub routed_bytes: u64,
    pub shared_params: u64,
    pub router_params: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Component {
    pub name: &'static str,
    pub params: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelAnatomy {
    pub name: String,
    pub layers: Vec<LayerInfo>,
    pub components: Vec<Component>,
    pub embedding_params: u64,
    pub embedding_bytes: u64,
    pub head_bytes: u64,
    pub head_params: u64,
    pub head_quant: Quant,
    pub head_tied: bool,
    pub mtp_layers: usize,
    pub mtp_params: u64,
    pub mtp_bytes: u64,
    pub moe: Option<MoeSummary>,
    pub total_params: u64,
    pub total_bytes: u64,
    pub decode_params: u64,
    pub decode_bytes: u64,
    pub kv_bytes_per_token: u64,
    pub state_bytes_per_seq: u64,
    pub max_context: usize,
}

pub fn quant_tag(q: Quant) -> &'static str {
    match q {
        Quant::Bf16 => "bf16",
        Quant::Q8 => "q8",
        Quant::Fp8Block128 => "fp8 block-128",
        Quant::Fp8Channel => "fp8 channel",
        Quant::Nvfp4G16 => "nvfp4 g16",
        Quant::Gguf => "gguf",
        Quant::Affine => "mlx affine",
        Quant::Mxfp8 => "mxfp8",
    }
}

pub fn quant_bytes(params: u64, q: Quant) -> u64 {
    let (num, den) = match q {
        Quant::Bf16 => (2, 1),
        Quant::Q8 | Quant::Fp8Channel => (1, 1),
        Quant::Fp8Block128 => (16386, 16384),
        Quant::Nvfp4G16 | Quant::Gguf | Quant::Affine => (9, 16),
        Quant::Mxfp8 => (33, 32),
    };
    (params * num).div_ceil(den)
}

struct Counts {
    quantised: u64,
    plain: u64,
}

pub fn attention_params(spec: &Spec) -> u64 {
    let c = attention_counts(spec);
    c.quantised + c.plain
}

fn attention_counts(spec: &Spec) -> Counts {
    let h = spec.dims.hidden as u64;
    let a = &spec.attention;
    let bias = if a.qkv_bias {
        (spec.qkv_rows() + spec.dims.hidden) as u64
    } else if a.o_bias {
        spec.dims.hidden as u64
    } else {
        0
    };
    let norms = match (a.qk_norm, a.qk_norm_full) {
        (true, true) => (spec.q_dim() + spec.kv_dim()) as u64,
        (true, false) if !a.qk_norm_unit => 2 * a.head_dim as u64,
        _ => 0,
    };
    let mut extra = Vec::new();
    for b in a.node.iter().flat_map(|n| n.bind.values()) {
        if let crate::graph::Bind::Weight { weight, len } = b
            && !extra.iter().any(|(w, _)| w == weight)
        {
            extra.push((weight.clone(), spec.weight_len(len).unwrap_or(0) as u64));
        }
    }
    let extra: u64 = extra.iter().map(|(_, n)| n).sum();
    Counts { quantised: spec.qkv_rows() as u64 * h + h * spec.o_dim() as u64, plain: bias + norms + extra }
}

fn mixer_counts(spec: &Spec, m: &crate::spec::Mixer) -> Counts {
    let h = spec.dims.hidden as u64;
    let dim = |s: &str| spec.weight_len(s).unwrap_or(0) as u64;
    let projections: u64 = m.projection.iter().filter(|p| p.present_in(Block::Linear)).map(|p| dim(&p.rows) * h).sum();
    let mut seen: Vec<&str> = Vec::new();
    let mut plain = 0;
    for b in m.node.iter().flat_map(|n| n.bind.values()) {
        if let crate::graph::Bind::Weight { weight, len } = b
            && !seen.contains(&weight.as_str())
        {
            seen.push(weight);
            plain += dim(len);
        }
    }
    Counts { quantised: projections + h * dim(&m.out_cols), plain }
}

fn delta_counts(spec: &Spec) -> Counts {
    let h = spec.dims.hidden as u64;
    if let Some(m) = &spec.mixer {
        return mixer_counts(spec, m);
    }
    let Some(la) = &spec.linear_attention else { return Counts { quantised: 0, plain: 0 } };
    let value = la.value_dim() as u64;
    let conv = la.conv_dim() as u64;
    let heads = la.value_heads as u64;
    Counts { quantised: conv * h + value * h + h * value, plain: 2 * heads * h + conv * la.conv_kernel as u64 + 2 * heads + la.value_head_dim as u64 }
}

struct MlpParts {
    dense: u64,
    routed: u64,
    shared: u64,
    router: u64,
    active_routed: u64,
    stored: Option<(u64, u64)>,
}

impl MlpParts {
    fn total(&self) -> u64 {
        self.dense + self.routed + self.shared + self.router
    }

    fn routed_bytes(&self, experts: Quant) -> u64 {
        self.stored.map_or_else(|| quant_bytes(self.routed, experts), |s| s.0)
    }

    fn active_routed_bytes(&self, experts: Quant) -> u64 {
        self.stored.map_or_else(|| quant_bytes(self.active_routed, experts), |s| s.1)
    }

    fn bytes(&self, q: Quant, experts: Quant) -> u64 {
        quant_bytes(self.dense, q) + self.routed_bytes(experts) + quant_bytes(self.shared, experts) + 2 * self.router
    }

    fn active(&self) -> u64 {
        self.dense + self.active_routed + self.shared + self.router
    }

    fn active_bytes(&self, q: Quant, experts: Quant) -> u64 {
        quant_bytes(self.dense, q) + self.active_routed_bytes(experts) + quant_bytes(self.shared, experts) + 2 * self.router
    }
}

pub fn expert_entry_bytes(spec: &Spec, m: &crate::spec::Moe) -> Option<u64> {
    if let Some(s) = &spec.stored {
        return s.largest_expert();
    }
    let up = if spec.mlp.mapped.is_some() { 1 } else { 2 };
    if let Some(t) = m.expert_trellis {
        let (h, i) = (m.width(spec.dims.hidden), m.expert_intermediate);
        return Some(up * t.linear_bytes(h, i) + t.linear_bytes(i, h));
    }
    m.expert_block.map(|b| {
        let params = (up + 1) * spec.dims.hidden as u64 * m.expert_intermediate as u64;
        params * b.elem.bits() as u64 / 8 + params / b.group.max(1) as u64
    })
}

pub fn expert_quant(spec: &Spec, q: Quant) -> Quant {
    match &spec.moe {
        Some(m) if matches!(q, Quant::Gguf | Quant::Q8) && !m.quantized_experts => Quant::Bf16,
        _ => q,
    }
}

fn mlp_parts(spec: &Spec, index: usize, force_moe: bool) -> MlpParts {
    let h = spec.dims.hidden as u64;
    match &spec.moe {
        Some(m) if force_moe || m.is_sparse(index) => {
            let matrices = if spec.mlp.mapped.is_some() { 2 } else { 3 };
            let held = m.local_experts();
            let routed = matrices * h * m.expert_intermediate as u64 * held as u64;
            let per_token = m.expected_active().unwrap_or(held).min(held) as u64;
            let stored = match spec.stored.as_ref().and_then(|s| s.layers.get(index)) {
                Some(l) => Some((l.routed, l.routed / held.max(1) as u64 * per_token)),
                None => m.expert_trellis.and(expert_entry_bytes(spec, m)).map(|e| (e * held as u64, e * per_token)),
            };
            MlpParts {
                dense: if m.parallel_dense { (spec.gate_up_rows() + spec.dims.intermediate) as u64 * h } else { 0 },
                routed,
                shared: matrices * h * m.shared_intermediate as u64,
                router: h * m.experts as u64 + if m.shared_intermediate > 0 && m.shared_gate { h } else { 0 },
                active_routed: routed / held.max(1) as u64 * per_token,
                stored,
            }
        }
        _ => MlpParts { dense: (spec.gate_up_rows() + spec.dims.intermediate) as u64 * h, routed: 0, shared: 0, router: 0, active_routed: 0, stored: None },
    }
}

fn layer(spec: &Spec, index: usize) -> LayerInfo {
    let kind = match spec.block(index) {
        Block::Linear => LayerKind::DeltaNet,
        Block::Mlp => LayerKind::Mlp,
        Block::Sliding | Block::Compressed | Block::Indexed => LayerKind::SlidingAttention,
        _ => LayerKind::Attention,
    };
    let mixer = match kind {
        _ if !spec.has_mixer(index) => Counts { quantised: 0, plain: 0 },
        LayerKind::Attention | LayerKind::SlidingAttention => attention_counts(spec),
        LayerKind::DeltaNet => delta_counts(spec),
        LayerKind::Mlp => Counts { quantised: 0, plain: 0 },
    };
    let quantized = spec.quantized_at_load();
    let mixer_quant = if quantized && kind != LayerKind::DeltaNet {
        spec.linear_quant("qkv", index)
    } else if quantized {
        spec.linear_quant("lin_in", index)
    } else {
        spec.quant
    };
    let mlp_quant = match spec.moe.as_ref() {
        _ if !quantized => spec.mlp_quant(index),
        Some(m) if m.is_sparse(index) => spec.expert_quant(index),
        _ => spec.served_mlp_quant(index),
    };
    let parts = if spec.has_mlp(index) { mlp_parts(spec, index, false) } else { MlpParts { dense: 0, routed: 0, shared: 0, router: 0, active_routed: 0, stored: None } };
    let mlp = parts.total();
    let norm_params = if spec.layers.split { 1 } else { 2 } * spec.dims.hidden as u64;
    let mixer_params = mixer.quantised + mixer.plain;
    let (residual_params, residual_bytes) = residual_counts(spec, index);
    let fixed = quant_bytes(mixer.quantised, mixer_quant) + 2 * mixer.plain + 2 * norm_params + residual_bytes;
    let stored = spec.stored.as_ref().and_then(|s| s.layers.get(index)).copied();
    let experts = expert_quant(spec, mlp_quant);
    LayerInfo {
        index,
        kind,
        mixer_quant,
        mlp_quant,
        mixer_params,
        mlp_params: mlp,
        moe: parts.routed > 0,
        router_params: parts.router,
        routed_params: parts.routed,
        routed_stored: parts.stored.map(|s| s.0),
        stored,
        shared_params: parts.shared,
        active_params: mixer_params + parts.active() + norm_params + residual_params,
        active_bytes: stored.map_or_else(|| fixed + parts.active_bytes(mlp_quant, experts), |s| s.resident() + parts.active_routed_bytes(experts)),
        norm_params,
        params: mixer_params + mlp + norm_params + residual_params,
        bytes: stored.map_or_else(|| fixed + parts.bytes(mlp_quant, experts), |s| s.total()),
    }
}

pub fn prelude_weight_bytes(spec: &Spec, index: usize) -> Vec<(String, u64)> {
    prelude_weights(spec, index).into_iter().map(|(w, _, bytes, _)| (w, bytes)).collect()
}

pub fn prelude_host_weights(spec: &Spec, index: usize) -> Vec<(String, u64, u64)> {
    let Some(p) = spec.prelude.as_ref() else { return Vec::new() };
    prelude_weights(spec, index).into_iter().filter(|(w, ..)| p.host.contains_key(w.as_str())).map(|(w, n, bytes, _)| (w, n, bytes)).collect()
}

pub fn host_table_bytes(spec: &Spec, index: usize) -> u64 {
    match &spec.stored {
        Some(s) => s.layers.get(index).map_or(0, |l| l.table),
        None => prelude_host_weights(spec, index).iter().map(|(.., bytes)| bytes).sum(),
    }
}

pub fn gated_residual_bytes(spec: &Spec) -> u64 {
    let len = |w: &str| spec.weight_len(w).unwrap_or(0) as u64;
    spec.gated_residual().map_or(0, |h| 2 * h.layer_weights().iter().map(|(_, l)| len(l)).sum::<u64>() * h.sites.len() as u64) * spec.layers.count as u64
}

fn prelude_weights(spec: &Spec, index: usize) -> Vec<(String, u64, u64, bool)> {
    let Some(p) = spec.prelude.as_ref().filter(|p| p.slot(index).is_some()) else { return Vec::new() };
    let table_width = if spec.quant == Quant::Bf16 && spec.mlp.quant.is_none() { 2 } else { 1 };
    p.weights()
        .into_iter()
        .map(|(w, l)| {
            let n = spec.weight_len(&l).unwrap_or(0) as u64;
            let table = n > 1 << 24;
            (w, n, n * if table { table_width } else { 2 }, table)
        })
        .collect()
}

fn residual_counts(spec: &Spec, index: usize) -> (u64, u64) {
    let len = |w: &str| spec.weight_len(w).unwrap_or(0) as u64;
    let gated: u64 = spec.gated_residual().map_or(0, |h| h.layer_weights().iter().map(|(_, l)| len(l)).sum::<u64>() * h.sites.len() as u64);
    let weights = prelude_weights(spec, index);
    let params = gated + weights.iter().map(|w| w.1).sum::<u64>();
    let bytes = 2 * gated + weights.iter().map(|w| w.2).sum::<u64>();
    (params, bytes)
}

fn mtp_counts(spec: &Spec, count: usize) -> (u64, u64) {
    if count == 0 {
        return (0, 0);
    }
    let h = spec.dims.hidden as u64;
    let attn = attention_counts(spec);
    let parts = mlp_parts(spec, 0, true);
    let mlp = parts.total();
    let norms = 5 * h;
    let fc = 2 * h * h;
    let params = attn.quantised + attn.plain + mlp + norms + fc;
    let bytes = quant_bytes(attn.quantised, spec.quant) + 2 * attn.plain + parts.bytes(spec.quant, expert_quant(spec, spec.quant)) + 2 * norms + 2 * fc;
    (params * count as u64, bytes * count as u64)
}

impl ModelAnatomy {
    pub fn new(spec: &Spec, mtp_layers: usize, max_context: Option<usize>) -> Self {
        let layers: Vec<LayerInfo> = (0..spec.layers.count).map(|i| layer(spec, i)).collect();
        let hidden = spec.dims.hidden as u64;
        let matrix = spec.dims.vocab as u64 * hidden;
        let head_quant = spec.lm_head_quant();
        let head_tied = spec.dims.tie_embeddings;
        let embedding_params = matrix;
        let head_params = if head_tied { 0 } else { spec.head_rows().len() as u64 * hidden };
        let file = spec.stored.as_deref();
        let head_bytes = file.map_or_else(|| if head_tied { 0 } else { quant_bytes(head_params, head_quant) }, |s| s.head);
        let embedding_bytes = file.map_or(2 * embedding_params, |s| s.embedding);
        let (mtp_params, mtp_bytes) = mtp_counts(spec, mtp_layers);
        let mtp_bytes = file.filter(|_| mtp_layers > 0).map_or(mtp_bytes, |s| s.drafter);

        let sum = |kind: LayerKind, f: fn(&LayerInfo) -> u64| layers.iter().filter(|l| l.kind == kind).map(f).sum::<u64>();
        let attn_params = layers.iter().filter(|l| l.kind != LayerKind::DeltaNet).map(|l| l.mixer_params).sum::<u64>();
        let delta_params = sum(LayerKind::DeltaNet, |l| l.mixer_params);
        let dense_total: u64 = layers.iter().map(|l| l.dense_params()).sum();
        let routed_total: u64 = layers.iter().map(|l| l.routed_params).sum();
        let shared_total: u64 = layers.iter().map(|l| l.shared_params).sum();
        let router_total: u64 = layers.iter().map(|l| l.router_params).sum();
        let norm_total: u64 = layers.iter().map(|l| l.norm_params).sum::<u64>() + hidden;
        let mixer_bytes = |delta: bool| -> u64 {
            layers
                .iter()
                .filter(|l| (l.kind == LayerKind::DeltaNet) == delta && l.mixer_params > 0)
                .map(|l| {
                    if let Some(s) = l.stored {
                        return s.mixer;
                    }
                    let c = if delta { delta_counts(spec) } else { attention_counts(spec) };
                    quant_bytes(c.quantised, l.mixer_quant) + 2 * c.plain
                })
                .sum()
        };
        let dense_bytes: u64 = layers.iter().map(|l| l.dense_bytes()).sum();
        let routed_bytes: u64 = layers.iter().map(|l| l.routed_bytes()).sum();
        let shared_bytes: u64 = layers.iter().map(|l| l.shared_bytes()).sum();
        let router_bytes: u64 = layers.iter().map(|l| l.router_bytes()).sum();
        let norm_bytes = file.map_or(2 * norm_total, |s| s.layers.iter().map(|l| l.norms).sum());

        let mut components = vec![Component { name: "embedding", params: embedding_params, bytes: embedding_bytes }];
        components.push(Component { name: "attention", params: attn_params, bytes: mixer_bytes(false) });
        if delta_params > 0 {
            components.push(Component { name: "delta-net", params: delta_params, bytes: mixer_bytes(true) });
        }
        if dense_total > 0 || routed_total == 0 {
            components.push(Component { name: "mlp", params: dense_total, bytes: dense_bytes });
        }
        if routed_total > 0 {
            components.push(Component { name: "experts", params: routed_total, bytes: routed_bytes });
            components.push(Component { name: "shared expert", params: shared_total, bytes: shared_bytes });
            components.push(Component { name: "router", params: router_total, bytes: router_bytes });
        }
        components.push(Component { name: "norms", params: norm_total, bytes: norm_bytes });
        let residual: (u64, u64) = (0..spec.layers.count).map(|i| residual_counts(spec, i)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        if residual.0 > 0 {
            let bytes = file.map_or(residual.1, |s| s.layers.iter().map(|l| l.residual + l.prelude + l.table).sum());
            components.push(Component { name: "residual streams and prelude", params: residual.0, bytes });
        }
        components.push(Component { name: "lm_head", params: head_params, bytes: head_bytes });
        if mtp_params > 0 {
            components.push(Component { name: "mtp", params: mtp_params, bytes: mtp_bytes });
        }

        let total_params = components.iter().map(|c| c.params).sum();
        let total_bytes = components.iter().map(|c| c.bytes).sum();
        let layer_params: u64 = layers.iter().map(|l| l.active_params).sum();
        let layer_bytes: u64 = layers.iter().map(|l| l.active_bytes).sum();
        let head_matrix = spec.head_rows().len() as u64 * hidden;
        let decode_params = layer_params + hidden + head_matrix;
        let decode_bytes = layer_bytes + file.filter(|_| !head_tied).map_or_else(|| 2 * hidden + quant_bytes(head_matrix, head_quant), |s| s.head);
        let moe = spec.moe.as_ref().map(|m| MoeSummary {
            experts: m.local_experts(),
            active: m.expected_active(),
            expert_intermediate: m.expert_intermediate,
            shared_intermediate: m.shared_intermediate,
            moe_layers: layers.iter().filter(|l| l.moe).count(),
            routed_params: routed_total,
            routed_bytes,
            shared_params: shared_total,
            router_params: router_total,
        });

        let kv_bytes_per_token = (crate::runtime::kv_block_bytes(spec, 1) / crate::codegen::PAGE) as u64;
        let state_bytes_per_seq = crate::state::sequence_bytes(spec);

        ModelAnatomy {
            name: spec.name.clone(),
            layers,
            components,
            embedding_params,
            embedding_bytes,
            head_bytes,
            head_params,
            head_quant,
            head_tied,
            mtp_layers,
            mtp_params,
            mtp_bytes,
            moe,
            total_params,
            total_bytes,
            decode_params,
            decode_bytes,
            kv_bytes_per_token,
            state_bytes_per_seq,
            max_context: max_context.unwrap_or_else(|| default_max_context(spec)),
        }
    }

    pub fn count(&self, kind: LayerKind) -> usize {
        self.layers.iter().filter(|l| l.kind == kind).count()
    }

    pub fn memory_at(&self, context: usize) -> u64 {
        self.total_bytes + self.kv_bytes_per_token * context as u64 + self.state_bytes_per_seq
    }

    pub fn decode_tokens_per_second(&self, bandwidth_bytes_per_second: f64) -> f64 {
        bandwidth_bytes_per_second / self.decode_bytes as f64
    }

    pub fn quant_mix(&self) -> Vec<(Quant, u64)> {
        let mut mix: Vec<(Quant, u64)> = Vec::new();
        let mut add = |q: Quant, bytes: u64| match mix.iter_mut().find(|(k, _)| *k == q) {
            Some(e) => e.1 += bytes,
            None => mix.push((q, bytes)),
        };
        for l in &self.layers {
            add(l.mixer_quant, l.stored.map_or_else(|| quant_bytes(l.mixer_params, l.mixer_quant), |s| s.mixer));
            add(l.mlp_quant, l.mlp_bytes() - l.router_bytes());
            if l.router_bytes() > 0 {
                add(Quant::Bf16, l.router_bytes());
            }
        }
        mix.sort_by_key(|(_, b)| std::cmp::Reverse(*b));
        mix
    }

    pub fn pattern(&self) -> String {
        self.layers
            .iter()
            .map(|l| match l.kind {
                LayerKind::Attention => 'A',
                LayerKind::SlidingAttention => 'S',
                LayerKind::DeltaNet => 'D',
                LayerKind::Mlp => 'M',
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::PAGE;
    use crate::runtime::kv_block_bytes;
    use std::path::Path;

    fn fixture(name: &str) -> Spec {
        Spec::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
    }

    fn qwen3() -> Spec {
        Spec::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("specs/qwen3-0.6b.kir")).unwrap()
    }

    fn moe_35b() -> Spec {
        let json = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.6-35b-a3b-fp8.config.json")).unwrap();
        let mut spec = Spec::describe_hf_config(&json).unwrap();
        let rows = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/qwen3.6-35b-a3b-fp8.json")).unwrap();
        spec.apply_structure(&crate::structure::Structure::from_json(&rows).unwrap());
        spec
    }

    fn component(a: &ModelAnatomy, name: &str) -> u64 {
        a.components.iter().find(|c| c.name == name).unwrap().params
    }

    #[test]
    fn qwen3_0_6b_total_matches_the_checkpoint_header() {
        let a = ModelAnatomy::new(&qwen3(), 0, None);
        let header_total: u64 = 751_632_384 - 151_936 * 1024;
        let off = a.total_params.abs_diff(header_total) as f64 / header_total as f64;
        assert!(off < 0.01, "{} vs {header_total}", a.total_params);
        assert_eq!(a.total_params, header_total);
        assert!(a.total_params.abs_diff(600_000_000) < 6_000_000);
        assert!(a.head_tied);
        assert_eq!(a.layers.len(), 28);
        assert!(a.layers.iter().all(|l| l.kind == LayerKind::Attention));
    }

    #[test]
    fn qwen3_8_27b_has_sixteen_attention_layers_in_a_three_to_one_rhythm() {
        let a = ModelAnatomy::new(&fixture("qwen3.8-27b-exact.toml"), 1, None);
        assert_eq!(a.layers.len(), 64);
        assert_eq!(a.count(LayerKind::Attention), 16);
        assert_eq!(a.count(LayerKind::DeltaNet), 48);
        for (i, l) in a.layers.iter().enumerate() {
            let expect = if i % 4 == 3 { LayerKind::Attention } else { LayerKind::DeltaNet };
            assert_eq!(l.kind, expect, "layer {i}");
        }
        assert_eq!(a.pattern().len(), 64);
        assert!(a.pattern().starts_with("DDDA"));
    }

    #[test]
    fn qwen3_8_27b_parameters_match_the_safetensors_headers() {
        let a = ModelAnatomy::new(&fixture("qwen3.8-27b-exact.toml"), 1, None);
        let layers: u64 = a.layers.iter().map(|l| l.params).sum();
        assert_eq!(layers, 24_353_196_544);
        assert_eq!(component(&a, "embedding"), 1_271_398_400);
        assert_eq!(component(&a, "lm_head"), 1_271_398_400);
        assert_eq!(component(&a, "mtp"), 424_699_392);
        assert_eq!(a.total_params, 27_320_697_856);
    }

    #[test]
    fn nvfp4_shrinks_the_mlp_only_below_quant_until() {
        let fp8 = ModelAnatomy::new(&fixture("qwen3.8-27b-exact.toml"), 0, None);
        let fp4 = ModelAnatomy::new(&fixture("qwen3.8-27b-nvfp4-exact.toml"), 0, None);
        assert_eq!(fp4.total_params, fp8.total_params);
        assert!(fp4.total_bytes < fp8.total_bytes);
        assert_eq!(fp4.layers[0].mlp_quant, Quant::Nvfp4G16);
        assert_eq!(fp4.layers[63].mlp_quant, Quant::Fp8Channel);
        assert_eq!(fp4.layers[55].mlp_quant, Quant::Nvfp4G16);
        assert_eq!(fp4.layers[56].mlp_quant, Quant::Fp8Channel);
        assert_eq!(fp4.head_quant, Quant::Bf16);
    }

    #[test]
    fn kv_and_state_bytes_follow_the_runtime_allocation() {
        for name in ["qwen3.8-27b-exact.toml", "qwen3.8-27b-nvfp4-exact.toml"] {
            let spec = fixture(name);
            let a = ModelAnatomy::new(&spec, 0, None);
            assert_eq!(a.kv_bytes_per_token as usize * PAGE, kv_block_bytes(&spec, 1), "{name}");
            assert_eq!(a.state_bytes_per_seq, crate::serve::slot_state_bytes(&spec), "{name}");
        }
        let small = qwen3();
        let a = ModelAnatomy::new(&small, 0, None);
        assert_eq!(a.kv_bytes_per_token as usize * PAGE, kv_block_bytes(&small, 1));
        assert_eq!(a.kv_bytes_per_token, 2 * 28 * 8 * 128 * 2);
        assert_eq!(a.state_bytes_per_seq, 0);
    }

    #[test]
    fn bytes_follow_the_quant_and_decode_reads_the_head_matrix() {
        let bf16 = ModelAnatomy::new(&qwen3(), 0, None);
        assert_eq!(bf16.total_bytes, bf16.total_params * 2);
        assert_eq!(bf16.decode_params, bf16.total_params);
        let fp8 = ModelAnatomy::new(&fixture("qwen3.8-27b-exact.toml"), 0, None);
        assert!(fp8.total_bytes < fp8.total_params * 2 * 6 / 10);
        assert!(fp8.decode_bytes <= fp8.total_bytes);
        assert_eq!(quant_bytes(32, Quant::Nvfp4G16), 18);
        assert_eq!(quant_bytes(10, Quant::Bf16), 20);
    }

    #[test]
    fn the_quant_mix_lists_every_format_by_weight_bytes() {
        let mixed = ModelAnatomy::new(&fixture("qwen3.8-27b-nvfp4-exact.toml"), 0, None).quant_mix();
        assert_eq!(mixed.iter().map(|m| m.0).collect::<Vec<_>>(), vec![Quant::Fp8Channel, Quant::Nvfp4G16]);
        let plain = ModelAnatomy::new(&fixture("qwen3.8-27b-exact.toml"), 0, None).quant_mix();
        assert_eq!(plain.len(), 1);
    }

    #[test]
    fn qwen3_6_35b_a3b_reads_as_a_moe_with_the_experts_of_its_config() {
        let spec = moe_35b();
        let m = spec.moe.as_ref().unwrap();
        assert_eq!((m.experts, m.active, m.expert_intermediate, m.shared_intermediate), (256, Some(8), 512, 512));
        assert_eq!(spec.dims.hidden, 2048);
        assert_eq!(spec.layers.count, 40);
        assert_eq!(spec.attention_layers(), 10);
        assert_eq!(spec.quant, Quant::Fp8Block128);
    }

    #[test]
    fn qwen3_6_35b_a3b_total_and_active_parameters_match_the_safetensors_headers() {
        let a = ModelAnatomy::new(&moe_35b(), 1, None);
        let layers: u64 = a.layers.iter().map(|l| l.params).sum();
        assert_eq!(layers, 33_643_489_920);
        assert_eq!(component(&a, "embedding"), 508_559_360);
        assert_eq!(component(&a, "lm_head"), 508_559_360);
        assert_eq!(component(&a, "experts"), 32_212_254_720);
        assert_eq!(component(&a, "mtp"), 844_640_768);
        assert_eq!(a.total_params, 34_660_610_688 + 844_640_768);
        let moe = a.moe.as_ref().unwrap();
        assert_eq!(moe.moe_layers, 40);
        assert_eq!(moe.routed_params, 32_212_254_720);
        let routed_active = 32_212_254_720 / 256 * 8;
        assert_eq!(a.decode_params, 34_660_610_688 - 508_559_360 - 32_212_254_720 + routed_active);
        assert!(a.decode_params.abs_diff(3_000_000_000) < 600_000_000, "{}", a.decode_params);
    }

    #[test]
    fn qwen3_6_35b_a3b_bytes_match_the_checkpoint_and_decode_reads_only_active_experts() {
        let a = ModelAnatomy::new(&moe_35b(), 0, None);
        let header_bytes: u64 = 35_707_978_496;
        assert!(a.total_bytes.abs_diff(header_bytes) * 1000 < header_bytes, "{} vs {header_bytes}", a.total_bytes);
        assert_eq!(a.moe.as_ref().unwrap().routed_bytes, 32_216_186_880);
        assert!(a.decode_bytes * 8 < a.total_bytes, "{} of {}", a.decode_bytes, a.total_bytes);
    }

    #[test]
    fn dense_models_have_no_moe_summary_and_decode_all_their_weights() {
        let a = ModelAnatomy::new(&fixture("qwen3.8-27b-exact.toml"), 0, None);
        assert!(a.moe.is_none());
        assert!(a.layers.iter().all(|l| !l.moe && l.active_params == l.params));
    }

    #[test]
    fn memory_grows_with_context_and_the_ceiling_follows_bandwidth() {
        let a = ModelAnatomy::new(&fixture("qwen3.8-27b-exact.toml"), 0, Some(65536));
        assert_eq!(a.max_context, 65536);
        assert_eq!(a.memory_at(2048) - a.memory_at(1024), a.kv_bytes_per_token * 1024);
        let tps = a.decode_tokens_per_second(a.decode_bytes as f64 * 40.0);
        assert!((tps - 40.0).abs() < 1e-9);
    }
}
