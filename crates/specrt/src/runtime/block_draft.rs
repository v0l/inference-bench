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

pub fn verify_block<T: BlockTarget, D: BlockDrafter + ?Sized>(target: &mut T, drafter: &mut D, slot: usize, pos: usize, token: u32, k: usize, max_accept: usize) -> Result<Vec<u32>> {
    anyhow::ensure!(pos >= 1, "a block draft needs a computed token before it");
    let taps = target.tap_window(slot, pos - 1)?;
    let drafted = drafter.draft(slot, &taps, pos - 1, token)?;
    anyhow::ensure!(drafted.tokens.len() >= k, "the drafter returned {} tokens for k = {k}", drafted.tokens.len());
    let drafts = &drafted.tokens[..k];
    let greedy = target.greedy_after(slot, pos, token, drafts)?;
    anyhow::ensure!(greedy.len() == k + 1, "the target returned {} tokens for k = {k}", greedy.len());
    let accepted = accepted_prefix(drafts, &greedy[..k]).min(max_accept);
    let emitted = greedy[..=accepted].to_vec();
    target.commit(slot, pos, token, &emitted, drafts)?;
    Ok(emitted)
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
