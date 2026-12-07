use super::plan::{BLOCK_BYTES, Extras, KvSplit};
use crate::anatomy::{gated_residual_bytes, prelude_host_weights};
use crate::spec::{Block, Spec};

pub fn extras_from_spec(spec: &Spec, prefill_chunk: usize) -> Extras {
    let mut x = Extras { window_tokens: spec.layers.window.filter(|_| spec.layers.pattern.iter().any(|b| b.windowed())), ..Default::default() };
    x.kv_per_token = Some(kv_split(spec));
    engram(spec, &mut x);
    ple(spec, &mut x);
    x.hyper_bytes = gated_residual_bytes(spec);
    x.vision_bytes = spec.vision.as_ref().map_or(0, vision_bytes);
    let pc = &spec.runtime.prefix_cache;
    if pc.enabled {
        let per_snapshot = crate::state::sequence_bytes(spec) + pc.snapshot_interval as u64 * crate::state::kv_block_bytes(spec, 1) as u64 / crate::codegen::PAGE as u64;
        x.prompt_cache_bytes = pc.max_snapshots as u64 * per_snapshot;
    }
    let hidden = spec.dims.hidden as u64;
    let streams = spec.hyper.as_ref().map(|h| h.streams as u64).or(spec.gated_residual().map(|g| g.streams as u64)).unwrap_or(1);
    let ffn = spec.moe.as_ref().map_or(spec.dims.intermediate as u64, |m| (m.expert_intermediate as u64 * m.active.unwrap_or(1) as u64).max(spec.dims.intermediate as u64));
    x.activations_bytes = 2 * prefill_chunk as u64 * (streams * hidden + ffn);
    x.workspace_bytes = BLOCK_BYTES;
    x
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
            total_rows += elems / row_elems;
            touched += per_token as f64 * row_bytes;
        }
    }
    if total_rows > 0 {
        x.engram_row_bytes = (x.engram_bytes / total_rows).max(1);
        x.engram_rows_per_token = (touched / x.engram_row_bytes as f64).round() as u64;
    }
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
