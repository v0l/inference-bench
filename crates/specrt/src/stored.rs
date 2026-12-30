use crate::basalt::Pack;
use crate::gguf::Naming;
use crate::spec::Spec;
use anyhow::{Result, ensure};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoredLayer {
    pub mixer: u64,
    pub norms: u64,
    pub dense: u64,
    pub shared: u64,
    pub router: u64,
    pub residual: u64,
    pub prelude: u64,
    pub table: u64,
    pub routed: u64,
}

impl StoredLayer {
    pub fn total(&self) -> u64 {
        self.resident() + self.table + self.routed
    }

    pub fn resident(&self) -> u64 {
        self.mixer + self.norms + self.dense + self.shared + self.router + self.residual + self.prelude
    }

    fn part(&mut self, spec: &Spec, hf: &str) -> &mut u64 {
        let within = |module: &str| hf.strip_prefix(module).is_some_and(|rest| rest.starts_with('.'));
        if spec.gated_residual().is_some_and(|h| h.sites.iter().any(|s| hf.starts_with(s.as_str()))) {
            &mut self.residual
        } else if spec.prelude.as_ref().is_some_and(|p| within(&p.module)) {
            &mut self.prelude
        } else if spec.moe.as_ref().is_some_and(|m| within(&format!("mlp.{}", m.shared_module))) {
            &mut self.shared
        } else if within("mlp.gate") {
            &mut self.router
        } else if within("mlp.experts") || hf.contains("_exps.") {
            &mut self.routed
        } else if within("mlp") {
            &mut self.dense
        } else if within("input_layernorm") || within("post_attention_layernorm") {
            &mut self.norms
        } else {
            &mut self.mixer
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StoredSizes {
    pub file: PathBuf,
    pub layers: Vec<StoredLayer>,
    pub experts: Vec<Vec<u64>>,
    pub embedding: u64,
    pub head: u64,
    pub table_row: u64,
    pub drafter: u64,
    pub projector: u64,
}

impl StoredSizes {
    pub fn read(pack: &Pack, naming: Option<&Naming>, spec: &Spec) -> Result<StoredSizes> {
        let count = spec.layers.count;
        let mut out = StoredSizes {
            file: pack.parts()[0].to_path_buf(),
            layers: vec![StoredLayer::default(); count],
            experts: vec![Vec::new(); count],
            table_row: pack.table_row_bytes().unwrap_or(0),
            drafter: pack.drafter_bytes(),
            projector: pack.projector_bytes(),
            ..Default::default()
        };
        let embedding = naming.and_then(|n| n.family.names.get("model.embed_tokens.weight"));
        let mut table = 0;
        for t in pack.tensors() {
            let layer = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')).and_then(|(i, tail)| Some((i.parse::<usize>().ok()?, tail)));
            match layer {
                _ if pack.table_section() == Some(t.section.as_str()) => table += t.bytes,
                _ if pack.is_companion(&t.section) => {}
                Some((index, tail)) if index < count => {
                    let hf = naming.and_then(|n| n.family.layer.iter().find(|(_, stored)| *stored == tail)).map_or(tail, |(hf, _)| hf.as_str());
                    *out.layers[index].part(spec, hf) += t.bytes;
                }
                Some(_) => out.drafter += t.bytes,
                None if embedding == Some(&t.name) => out.embedding += t.bytes,
                None => out.head += t.bytes,
            }
        }
        if table > 0 {
            let holders: Vec<usize> = spec.prelude.iter().flat_map(|p| p.layers.iter().copied()).filter(|&l| l < count).collect();
            ensure!(!holders.is_empty(), "the pack holds a {table} byte row table and the model has no layer that reads it");
            let share = table / holders.len() as u64;
            for (i, &l) in holders.iter().enumerate() {
                out.layers[l].table = if i == 0 { table - share * (holders.len() as u64 - 1) } else { share };
            }
        }
        if let Some(layout) = pack.expert_layout()? {
            for e in &layout.experts {
                ensure!(e.layer < count, "the pack holds experts for layer {}, the model has {count} layers", e.layer);
                out.experts[e.layer].push(e.bytes);
                out.layers[e.layer].routed += e.bytes;
            }
        }
        Ok(out)
    }

    pub fn total(&self) -> u64 {
        self.layers.iter().map(StoredLayer::total).sum::<u64>() + self.embedding + self.head + self.drafter + self.projector
    }

    pub fn largest_expert(&self) -> Option<u64> {
        self.experts.iter().flatten().copied().max()
    }

    pub fn residual(&self) -> u64 {
        self.layers.iter().map(|l| l.residual).sum()
    }

    pub fn table(&self) -> u64 {
        self.layers.iter().map(|l| l.table).sum()
    }

    pub fn rank(&self, full: &Spec, own: &Spec, tp: usize) -> StoredSizes {
        let tp = tp.max(1) as u64;
        let scaled = |bytes: u64, own: u64, full: u64| if full == 0 { bytes } else { (bytes as u128 * own as u128).div_ceil(full as u128) as u64 };
        let (mixer_own, mixer_full) = (crate::anatomy::attention_params(own), crate::anatomy::attention_params(full));
        let range = own.moe.as_ref().and_then(|m| m.local).map(|r| (r.first, r.first + r.count));
        let experts: Vec<Vec<u64>> = self
            .experts
            .iter()
            .map(|e| match range {
                Some((from, to)) => e.get(from..to).map(<[u64]>::to_vec).unwrap_or_default(),
                None => e.iter().map(|b| b.div_ceil(tp)).collect(),
            })
            .collect();
        let layers = self
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| StoredLayer {
                mixer: scaled(l.mixer, mixer_own, mixer_full),
                dense: l.dense.div_ceil(tp),
                shared: if range.is_some() { l.shared } else { l.shared.div_ceil(tp) },
                routed: match experts.get(i) {
                    Some(e) if !e.is_empty() => e.iter().sum(),
                    _ => l.routed.div_ceil(tp),
                },
                ..*l
            })
            .collect();
        StoredSizes { layers, experts, head: scaled(self.head, own.head_rows().len() as u64, full.head_rows().len() as u64), ..self.clone() }
    }

    pub fn stage(&self, start: usize, end: usize) -> StoredSizes {
        StoredSizes {
            layers: self.layers[start..end].to_vec(),
            experts: self.experts[start..end].to_vec(),
            drafter: if end == self.layers.len() { self.drafter } else { 0 },
            projector: if start == 0 { self.projector } else { 0 },
            ..self.clone()
        }
    }
}
