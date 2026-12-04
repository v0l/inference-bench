use crate::spec::Spec;
use anyhow::Result;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockPlan {
    pub layers: usize,
    pub block: usize,
    pub noise_token: usize,
    pub markov_rank: usize,
    pub targets: Vec<usize>,
    pub window: usize,
    pub ring: usize,
    pub hidden: usize,
    pub draft_tokens: usize,
}

impl BlockPlan {
    pub fn from_spec(spec: &Spec) -> Option<BlockPlan> {
        let (m, b) = spec.block_drafter()?;
        let h = spec.hyper.as_ref()?;
        Some(BlockPlan {
            layers: m.layers,
            block: b.size,
            noise_token: b.noise_token,
            markov_rank: b.markov_rank,
            targets: h.taps.clone(),
            window: h.tap_rows,
            ring: spec.tap_ring_rows(),
            hidden: spec.dims.hidden,
            draft_tokens: m.draft_tokens,
        })
    }

    pub fn ring_cell(&self, slot: usize, pos: usize, tap: usize) -> usize {
        ((slot * self.ring + pos % self.ring) * self.targets.len() + tap) * self.hidden
    }

    pub fn ring_floats(&self, slots: usize) -> usize {
        slots * self.ring * self.targets.len() * self.hidden
    }
}

#[derive(Clone, Debug)]
pub struct TapRing {
    plan: BlockPlan,
    cells: Vec<f32>,
}

impl TapRing {
    pub fn new(plan: BlockPlan, slots: usize) -> TapRing {
        let cells = vec![0.0; plan.ring_floats(slots)];
        TapRing { plan, cells }
    }

    pub fn write(&mut self, slot: usize, pos: usize, tap: usize, row: &[f32]) {
        let at = self.plan.ring_cell(slot, pos, tap);
        self.cells[at..at + self.plan.hidden].copy_from_slice(row);
    }

    pub fn window_rows(&self, slot: usize, pos: usize) -> Result<Vec<Vec<Vec<f32>>>> {
        let p = &self.plan;
        let first = (pos + 1).saturating_sub(p.window);
        Ok((first..=pos).map(|r| (0..p.targets.len()).map(|t| self.cells[p.ring_cell(slot, r, t)..p.ring_cell(slot, r, t) + p.hidden].to_vec()).collect()).collect())
    }
}

pub fn accepted_prefix(drafts: &[u32], target_greedy: &[u32]) -> usize {
    drafts.iter().zip(target_greedy).take_while(|(d, t)| d == t).count()
}

pub type TapWindow = Vec<Vec<Vec<f32>>>;

#[derive(Clone, Debug, PartialEq)]
pub struct Drafted {
    pub tokens: Vec<u32>,
    pub confidence: Vec<f32>,
}

pub trait BlockDrafter {
    fn draft(&mut self, slot: usize, taps: &TapWindow, pos: usize, token: u32) -> Result<Drafted>;
}

pub trait BlockTarget {
    fn tap_window(&mut self, slot: usize, pos: usize) -> Result<TapWindow>;
    fn greedy_after(&mut self, slot: usize, pos: usize, token: u32, drafts: &[u32]) -> Result<Vec<u32>>;
    fn commit(&mut self, slot: usize, pos: usize, token: u32, emitted: &[u32], drafts: &[u32]) -> Result<()>;
}

pub fn accept_block<T: BlockTarget + ?Sized>(target: &mut T, slot: usize, pos: usize, token: u32, drafts: &[u32], max_accept: usize) -> Result<Vec<u32>> {
    let k = drafts.len();
    let greedy = target.greedy_after(slot, pos, token, drafts)?;
    anyhow::ensure!(greedy.len() == k + 1, "the target returned {} tokens for k = {k}", greedy.len());
    let accepted = accepted_prefix(drafts, &greedy[..k]).min(max_accept);
    let emitted = greedy[..=accepted].to_vec();
    target.commit(slot, pos, token, &emitted, drafts)?;
    Ok(emitted)
}

pub fn verify_block<T: BlockTarget, D: BlockDrafter + ?Sized>(target: &mut T, drafter: &mut D, slot: usize, pos: usize, token: u32, k: usize, max_accept: usize) -> Result<Vec<u32>> {
    anyhow::ensure!(pos >= 1, "a block draft needs a computed token before it");
    let taps = target.tap_window(slot, pos - 1)?;
    let drafted = drafter.draft(slot, &taps, pos - 1, token)?;
    anyhow::ensure!(drafted.tokens.len() >= k, "the drafter returned {} tokens for k = {k}", drafted.tokens.len());
    accept_block(target, slot, pos, token, &drafted.tokens[..k], max_accept)
}

pub fn verify_joint<J: BlockDrafter + BlockTarget>(joint: &mut J, slot: usize, pos: usize, token: u32, k: usize, max_accept: usize) -> Result<Vec<u32>> {
    anyhow::ensure!(pos >= 1, "a block draft needs a computed token before it");
    let taps = joint.tap_window(slot, pos - 1)?;
    let drafted = joint.draft(slot, &taps, pos - 1, token)?;
    anyhow::ensure!(drafted.tokens.len() >= k, "the drafter returned {} tokens for k = {k}", drafted.tokens.len());
    accept_block(joint, slot, pos, token, &drafted.tokens[..k], max_accept)
}

pub struct HostDrafter {
    config: crate::draft_block::BlockDraftConfig,
    tensors: crate::draft_block::Tensors,
}

impl HostDrafter {
    pub fn new(config: crate::draft_block::BlockDraftConfig, tensors: crate::draft_block::Tensors) -> HostDrafter {
        HostDrafter { config, tensors }
    }
}

impl BlockDrafter for HostDrafter {
    fn draft(&mut self, _slot: usize, taps: &TapWindow, pos: usize, token: u32) -> Result<Drafted> {
        let c = &self.config;
        let first = crate::draft_block::window_start(c, pos);
        anyhow::ensure!(taps.len() == pos + 1 - first, "{} tapped rows for the window {first}..={pos}", taps.len());
        let per_target: Vec<Vec<f32>> = (0..c.targets.len()).map(|t| taps.iter().flat_map(|row| row[t].iter().cloned()).collect()).collect();
        let round = crate::draft_block::draft_window(c, &self.tensors, &per_target, first, token as usize, pos)?;
        Ok(Drafted { tokens: round.ids[1..].iter().map(|&i| i as u32).collect(), confidence: round.confidence })
    }
}

pub mod stages {
    use crate::draft_block::{BlockDraftConfig, Tensors, inv_freq, matvec, rms, rope};
    use anyhow::Result;

    pub fn block_in(c: &BlockDraftConfig, t: &Tensors, ring: &[Vec<Vec<f32>>], ids: &[usize]) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let h = c.hidden_size;
        let proj = t.get("mtp.0.main_proj.weight")?;
        let norm = t.get("mtp.0.main_norm.weight")?;
        let main: Vec<Vec<f32>> = ring
            .iter()
            .map(|row| {
                let joined: Vec<f32> = row.iter().flat_map(|tap| tap.iter().cloned()).collect();
                rms(&matvec(proj, h, joined.len(), &joined), Some(norm), c.rms_norm_eps)
            })
            .collect();
        let embed = t.get("embed.weight")?;
        let streams = ids.iter().map(|id| (0..c.hc_mult).flat_map(|_| embed[id * h..(id + 1) * h].iter().cloned()).collect()).collect();
        Ok((main, streams))
    }

    pub fn block_kv(c: &BlockDraftConfig, t: &Tensors, layer: &str, rows: &[(usize, &[f32])]) -> Result<Vec<Vec<f32>>> {
        let a = format!("{layer}.attn");
        let wkv = t.get(&format!("{a}.wkv.weight"))?;
        let kv_norm = t.get(&format!("{a}.kv_norm.weight"))?;
        let inv = inv_freq(c.qk_rope_head_dim, c.rope_theta);
        Ok(rows
            .iter()
            .map(|(pos, x)| {
                let kv = matvec(wkv, c.head_dim, c.hidden_size, x);
                let mut kv = rms(&kv, Some(kv_norm), c.rms_norm_eps);
                rope(&mut kv, c.qk_rope_head_dim, *pos, &inv, false);
                kv
            })
            .collect())
    }

    pub fn block_q(c: &BlockDraftConfig, t: &Tensors, layer: &str, rows: &[(usize, &[f32])]) -> Result<Vec<Vec<f32>>> {
        let a = format!("{layer}.attn");
        let q_a = t.get(&format!("{a}.wq_a.weight"))?;
        let q_norm = t.get(&format!("{a}.q_norm.weight"))?;
        let q_b = t.get(&format!("{a}.wq_b.weight"))?;
        let inv = inv_freq(c.qk_rope_head_dim, c.rope_theta);
        let ql = q_norm.len();
        Ok(rows
            .iter()
            .map(|(pos, x)| {
                let qa = matvec(q_a, ql, c.hidden_size, x);
                let qr = rms(&qa, Some(q_norm), c.rms_norm_eps);
                let mut q = matvec(q_b, c.num_attention_heads * c.head_dim, ql, &qr);
                for h in 0..c.num_attention_heads {
                    rope(&mut q[h * c.head_dim..(h + 1) * c.head_dim], c.qk_rope_head_dim, *pos, &inv, false);
                }
                q
            })
            .collect())
    }

    pub fn block_out_attention(c: &BlockDraftConfig, t: &Tensors, layer: &str, attended: &[Vec<f32>], first_pos: usize) -> Result<Vec<Vec<f32>>> {
        let a = format!("{layer}.attn");
        let (heads, hd) = (c.num_attention_heads, c.head_dim);
        let inv = inv_freq(c.qk_rope_head_dim, c.rope_theta);
        let wo_a = t.get(&format!("{a}.wo_a.weight"))?;
        let wo_b = t.get(&format!("{a}.wo_b.weight"))?;
        let g = c.o_groups;
        let per_group = heads * hd / g;
        let o_rank = wo_a.len() / (g * per_group);
        Ok(attended
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let mut row = row.clone();
                for h in 0..heads {
                    rope(&mut row[h * hd..(h + 1) * hd], c.qk_rope_head_dim, first_pos + i, &inv, true);
                }
                let mut z = vec![0f32; g * o_rank];
                for gi in 0..g {
                    for o in 0..o_rank {
                        let w = &wo_a[(gi * o_rank + o) * per_group..(gi * o_rank + o + 1) * per_group];
                        z[gi * o_rank + o] = w.iter().zip(&row[gi * per_group..(gi + 1) * per_group]).map(|(a, b)| a * b).sum();
                    }
                }
                matvec(wo_b, c.hidden_size, g * o_rank, &z)
            })
            .collect())
    }

    pub fn block_out_head(c: &BlockDraftConfig, t: &Tensors, hidden: &[f32]) -> Result<Vec<f32>> {
        let last = format!("mtp.{}", c.layers - 1);
        let final_norm = t.get(&format!("{last}.norm.weight"))?;
        let head = t.get("head.weight")?;
        Ok(matvec(head, c.vocab_size, c.hidden_size, &rms(hidden, Some(final_norm), c.rms_norm_eps)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> BlockPlan {
        BlockPlan { layers: 2, block: 5, noise_token: 3, markov_rank: 4, targets: vec![3, 4], window: 8, ring: 13, hidden: 2, draft_tokens: 4 }
    }

    fn row(v: f32) -> Vec<f32> {
        vec![v, v + 0.5]
    }

    fn verify_writes(ring: &mut TapRing, pos: usize, rows: usize, value: impl Fn(usize) -> f32) {
        for j in 0..rows {
            for t in 0..2 {
                ring.write(0, pos + j, t, &row(value(pos + j) + t as f32 * 100.0));
            }
        }
    }

    #[test]
    fn a_rejected_block_is_overwritten_before_the_next_round_reads_the_window() {
        let mut ring = TapRing::new(plan(), 1);
        verify_writes(&mut ring, 0, 20, |p| p as f32);
        let pos = 19;
        let drafts = [7u32, 8, 9, 10];
        let target = [7u32, 8, 99, 10];
        let accepted = accepted_prefix(&drafts, &target);
        assert_eq!(accepted, 2);
        verify_writes(&mut ring, pos, 5, |p| 1000.0 + p as f32);
        let next = pos + accepted;
        let rows = ring.window_rows(0, next).unwrap();
        assert_eq!(rows.len(), 8);
        let first = next + 1 - 8;
        for (i, r) in rows.iter().enumerate() {
            let p = first + i;
            let want = if p >= pos { 1000.0 } else { 0.0 } + p as f32;
            assert_eq!(r[0], row(want), "position {p}");
            assert_eq!(r[1], row(want + 100.0), "position {p}");
        }
        verify_writes(&mut ring, next, 5, |p| 2000.0 + p as f32);
        let after = next + 2;
        let rows = ring.window_rows(0, after).unwrap();
        for (i, r) in rows.iter().enumerate() {
            let p = after + 1 - 8 + i;
            let want = if p >= next {
                2000.0
            } else if p >= pos {
                1000.0
            } else {
                0.0
            } + p as f32;
            assert_eq!(r[0], row(want), "position {p}");
        }
    }

    #[test]
    fn the_accepted_prefix_stops_at_the_first_mismatch() {
        assert_eq!(accepted_prefix(&[1, 2, 3], &[1, 2, 3]), 3);
        assert_eq!(accepted_prefix(&[1, 2, 3], &[1, 9, 3]), 1);
        assert_eq!(accepted_prefix(&[1, 2, 3], &[9, 2, 3]), 0);
    }

    #[test]
    fn the_ring_cell_is_the_cell_of_the_tap_kernel() {
        let p = plan();
        assert_eq!(p.ring_cell(1, 17, 1), ((13 + 17 % 13) * 2 + 1) * 2);
    }
}
