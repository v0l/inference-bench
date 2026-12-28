use super::plan::{BLOCK_BYTES, Extras, KvClass, KvLayer, KvSplit};
use crate::anatomy::{gated_residual_bytes, prelude_host_weights};
use crate::spec::{Block, Spec};

fn dtype_bytes(dtype: &str) -> u64 {
    match dtype {
        "F32" | "I32" | "U32" => 4,
        "BF16" | "F16" | "I16" | "U16" => 2,
        "F64" | "I64" | "U64" => 8,
        _ => 1,
    }
}

pub fn extras_with_checkpoint(spec: &Spec, structure: &crate::structure::Structure, prefill_chunk: usize) -> Extras {
    let mut x = extras_from_spec(spec, prefill_chunk);
    let (Some(p), Some(stack)) = (spec.prelude.as_ref().filter(|p| !p.host.is_empty()), structure.main()) else { return x };
    let (mut bytes, mut rows) = (0u64, 0u64);
    for layer in stack.layers.iter().filter(|l| p.layers.contains(&l.index)) {
        for g in layer.in_module(&p.module) {
            for t in &g.tensors {
                let elems: u64 = t.shape.iter().map(|&d| d as u64).product();
                let size = elems * dtype_bytes(&t.dtype);
                if size >= 1 << 30 {
                    bytes += size;
                    if t.leaf == "weight" {
                        rows += t.shape.first().copied().unwrap_or(0) as u64;
                    }
                }
            }
        }
    }
    if bytes > 0 && rows > 0 {
        x.engram_bytes = bytes;
        x.engram_row_bytes = (bytes / rows).max(1);
    }
    x
}

pub fn extras_from_spec(spec: &Spec, prefill_chunk: usize) -> Extras {
    let mut x = Extras { window_tokens: spec.layers.window.filter(|_| spec.layers.pattern.iter().any(|b| b.windowed())), ..Default::default() };
    x.kv_per_token = Some(kv_split(spec));
    x.kv_layers = kv_layers(spec);
    x.embedding_row_bytes = 2 * spec.dims.hidden as u64;
    x.expert_entry_bytes = spec.moe.as_ref().and_then(|m| crate::anatomy::expert_entry_bytes(spec, m));
    engram(spec, &mut x);
    ple(spec, &mut x);
    x.hyper_bytes = gated_residual_bytes(spec);
    x.vision_bytes = spec.vision.as_ref().map_or(0, vision_bytes);
    if let Some(s) = &spec.stored {
        from_file(spec, s, &mut x);
    }
    let pc = &spec.runtime.prefix_cache;
    if pc.enabled {
        let per_snapshot = crate::state::sequence_bytes(spec) + pc.snapshot_interval as u64 * crate::state::kv_block_bytes(spec, 1) as u64 / crate::codegen::PAGE as u64;
        x.prompt_cache_bytes = pc.max_snapshots as u64 * per_snapshot;
    }
    x.activations_bytes = prefill_activation_bytes(spec, prefill_chunk);
    x.workspace_bytes = BLOCK_BYTES;
    x
}

pub fn prefill_activation_bytes(spec: &Spec, prefill_chunk: usize) -> u64 {
    let chunk = (prefill_chunk + crate::runtime::step::row_capacity(1)) as u64;
    let hidden = spec.dims.hidden as u64;
    let streams = spec.hyper.as_ref().map_or(0, |h| h.streams as u64);
    let mix = spec.hyper.as_ref().map_or(0, |h| (2 + h.streams as u64) * h.streams as u64 + if h.carry { h.streams as u64 } else { 0 });
    let inter = spec.max_intermediate() as u64;
    let gate_up = if spec.mlp.stored_gate_up { 2 * inter } else { 0 };
    let planes = 2 * 2 * (hidden + spec.q_dim().max(spec.o_dim()) as u64 + inter);
    let floats = 1 + hidden + streams * hidden + mix + spec.qkv_rows() as u64 + gate_up;
    chunk * (4 * floats + planes)
}

fn kv_layers(spec: &Spec) -> Vec<KvLayer> {
    let mut out = Vec::new();
    let mut attention_index = 0;
    for layer in 0..spec.layers.count {
        if !spec.owns_kv(layer) {
            continue;
        }
        let bytes_per_token = crate::state::kv_bytes_per_token_at(spec, attention_index);
        attention_index += 1;
        let class = match spec.block(layer) {
            Block::Sliding => KvClass::Window,
            Block::Compressed | Block::Indexed => KvClass::Compressed,
            _ => KvClass::Full,
        };
        out.push(KvLayer { layer, class, bytes_per_token });
    }
    out
}

fn kv_split(spec: &Spec) -> KvSplit {
    let mut s = KvSplit::default();
    let mut attention_index = 0;
    for layer in 0..spec.layers.count {
        if !spec.owns_kv(layer) {
            continue;
        }
        let bytes = crate::state::kv_bytes_per_token_at(spec, attention_index);
        attention_index += 1;
        match spec.block(layer) {
            Block::Sliding => s.window += bytes,
            Block::Compressed | Block::Indexed => s.compressed += bytes,
            _ => s.full += bytes,
        }
    }
    s
}

fn engram(spec: &Spec, x: &mut Extras) {
    let Some(p) = spec.prelude.as_ref().filter(|p| !p.host.is_empty()) else { return };
    let mut total_rows = 0u64;
    let mut touched = 0.0;
    for &layer in &p.layers {
        for (weight, elems, bytes) in prelude_host_weights(spec, layer) {
            let Some(rows) = p.host.get(&weight) else { continue };
            let row_elems = crate::state::dim(spec, &rows.row).unwrap_or(1).max(1) as u64;
            let per_token = p.int_scratch.get(&rows.index).and_then(|e| crate::state::dim(spec, e).ok()).unwrap_or(1) as u64;
            let row_bytes = bytes as f64 * row_elems as f64 / elems.max(1) as f64;
            x.engram_bytes += bytes;
            x.engram_in_anatomy += bytes;
            x.engram_by_layer.push((layer, bytes));
            x.engram_tables += 1;
            total_rows += elems / row_elems;
            touched += per_token as f64 * row_bytes;
        }
    }
    x.engram_row_cache_bytes = super::row_cache_bytes(spec.runtime.offload.row_cache_mb, x.engram_tables);
    if let Some(row) = x.engram_bytes.checked_div(total_rows) {
        x.engram_row_bytes = row.max(1);
        x.engram_rows_per_token = (touched / x.engram_row_bytes as f64).round() as u64;
    }
}

fn from_file(spec: &Spec, s: &crate::stored::StoredSizes, x: &mut Extras) {
    x.expert_sizes = if s.largest_expert().is_some() { s.experts.clone() } else { Vec::new() };
    x.hyper_bytes = s.residual();
    x.vision_bytes = s.projector;
    x.drafter_bytes = s.drafter;
    x.engram_bytes = s.table();
    x.engram_in_anatomy = x.engram_bytes;
    x.engram_by_layer = s.layers.iter().enumerate().filter(|(_, l)| l.table > 0).map(|(i, l)| (i, l.table)).collect();
    x.engram_tables = x.engram_by_layer.len() as u64;
    x.engram_row_bytes = s.table_row.max(1);
    x.engram_row_cache_bytes = super::row_cache_bytes(spec.runtime.offload.row_cache_mb, x.engram_tables);
    let reads = |p: &crate::spec::Prelude| -> u64 {
        let rows = p.host.values().filter(|r| !r.scale);
        rows.map(|r| p.int_scratch.get(&r.index).and_then(|e| crate::state::dim(spec, e).ok()).unwrap_or(1) as u64).sum()
    };
    x.engram_rows_per_token = spec.prelude.as_ref().map_or(0, reads) * x.engram_tables;
}

fn ple(spec: &Spec, x: &mut Extras) {
    let Some(p) = spec.per_layer() else { return };
    let Some(len) = p.weights("head").into_iter().filter_map(|(_, l)| crate::state::dim(spec, &l).ok()).max() else { return };
    x.ple_bytes = 2 * len as u64;
    x.ple_row_bytes = 2 * len as u64 / spec.dims.vocab.max(1) as u64;
}

fn vision_bytes(v: &crate::vision::Vision) -> u64 {
    let c = &v.config;
    let (h, i) = (c.hidden_size as u64, c.intermediate_size as u64);
    2 * c.depth as u64 * (4 * h * h + 2 * h * i)
}
