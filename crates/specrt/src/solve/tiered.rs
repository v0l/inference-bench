use super::{Kind, Opt, Search, Solved, TYPICAL_REQUEST};
use crate::anatomy::ModelAnatomy;
use crate::options::Profile;
use crate::placement::{Objective, Placement, Spill, cut_refusal, evaluate_spilled};
use crate::spec::Spec;
use crate::storage::{Card, Dataset, MachineInput, MachinePlan, OPT_HOST_BUDGET, PlanRow, Stage as PlanStage, StoragePlan, Tier, TierSource, expert_split, machine_plan};

fn layer_count(search: &Search) -> usize {
    ModelAnatomy::new(search.req.spec, 0, None).layers.len()
}

fn tier_summary(mp: &MachinePlan) -> String {
    let (vram, host, disk) = expert_split(&mp.plan);
    let place = if mp.tiers.slots.iter().any(|s| s.tier == Tier::ModelFile) { "in the model file" } else { "on NVMe" };
    format!("experts {vram} in VRAM, {host} in host RAM, {disk} {place}")
}

fn tables_off_card(spec: &Spec, plan: &StoragePlan, stage: &PlanStage) -> u64 {
    let tables = |l: usize| crate::anatomy::host_table_bytes(spec, l);
    let total: u64 = (0..spec.layers.count).map(tables).sum();
    let off: u64 = plan.rows.iter().filter(|r| r.dataset == Dataset::Engram && r.tier.card() != Some(stage.card)).map(|r| r.bytes_resident).sum();
    let here: u64 = (stage.start..stage.end).map(tables).sum();
    (here as u128 * off as u128 / total.max(1) as u128) as u64
}

impl Search<'_> {
    fn cards(&self, source: &TierSource) -> Vec<Card> {
        let measured = source.profile.as_ref().is_some_and(|p| p.vram_gbs.is_some());
        self.devices.iter().map(|d| Card { free_bytes: d.memory_bytes, bandwidth_gbs: (!measured).then_some(d.bandwidth / 1e9), budget: None, context_overhead: 0 }).collect()
    }

    fn pipeline_stages(&self) -> Vec<PlanStage> {
        let n = layer_count(self);
        let total: u128 = self.devices.iter().map(|d| d.memory_bytes as u128).sum::<u128>().max(1);
        let mut out = Vec::new();
        let (mut start, mut acc) = (0usize, 0u128);
        for (i, d) in self.devices.iter().enumerate() {
            acc += d.memory_bytes as u128;
            let rest = self.devices.len() - 1 - i;
            let wanted = if rest == 0 { n } else { ((n as u128 * acc / total) as usize).clamp(start + 1, n - rest) };
            let spec = self.req.spec;
            let prelude = spec.prelude.as_ref().map_or(&[][..], |p| &p.layers);
            let whole = |from: usize, to: usize| cut_refusal(&spec.name, prelude, |l| spec.reads_span(l), from, to).is_none();
            let legal = |end: &usize| *end == n || (whole(start, *end) && whole(*end, n));
            let end = (start + 1..=n - rest).filter(legal).min_by_key(|end| end.abs_diff(wanted)).unwrap_or(wanted);
            out.push(PlanStage { card: i, start, end });
            start = end;
        }
        out
    }

    fn tier_stages(&self, kind: Kind) -> Option<Vec<PlanStage>> {
        match kind {
            Kind::Single(i) => Some(vec![PlanStage { card: i, start: 0, end: layer_count(self) }]),
            Kind::Pipeline if self.devices.len() <= layer_count(self) => Some(self.pipeline_stages()),
            _ => None,
        }
    }

    fn spills(&self, spec: &Spec, mp: &MachinePlan, stages: &[PlanStage]) -> Vec<Spill> {
        stages
            .iter()
            .map(|s| {
                let off: Vec<&PlanRow> = mp.plan.rows.iter().filter(|r| r.card == Some(s.card) && !matches!(r.tier, Tier::Vram(_) | Tier::PeerVram(_))).collect();
                let moved = |r: &&&PlanRow| matches!(r.dataset, Dataset::Weights | Dataset::Experts | Dataset::SharedExperts | Dataset::HyperConnection);
                Spill {
                    offloaded_bytes: off.iter().filter(moved).map(|r| r.bytes_resident).sum::<u64>() + tables_off_card(spec, &mp.plan, s),
                    streamed_secs: off.iter().map(|r| mp.tiers.gbs(r.tier).map_or(0.0, |g| r.decode_bytes_per_token as f64 / (g * 1e9))).sum(),
                }
            })
            .collect()
    }

    fn tiered_group(&self, source: &TierSource, o: &Opt, need: usize, context: usize, (first, tp): (usize, usize)) -> Result<(Placement, MachinePlan), String> {
        let spec = self.rank_spec(o, context, tp).map_err(|e| format!("{e:#}"))?;
        let cards = self.cards(source);
        let card = cards[first..first + tp].iter().min_by_key(|c| c.free_bytes).cloned().ok_or("an empty tensor parallel group")?;
        let share = TierSource { ram_available: source.ram_available / tp as u64, nvme_free: source.nvme_free / tp as u64, ..source.clone() };
        let stages = vec![PlanStage { card: 0, start: 0, end: layer_count(self) }];
        let mut mp = machine_plan(&MachineInput { spec: &spec, source: &share, cards: vec![card], stages: stages.clone(), ctx: context, seqs: o.slots, mtp: o.mtp, kv_tokens: Some(need) });
        if let Some(why) = mp.shortfall() {
            return Err(why);
        }
        if let Some(host) = mp.offload.get_mut(OPT_HOST_BUDGET) {
            *host = serde_json::json!(host.as_u64().unwrap_or(0) * tp as u64);
        }
        let model = self.rank_model(o, need, context, tp).map_err(|e| format!("{e:#}"))?;
        let spills = self.spills(&spec, &mp, &stages);
        let placement = evaluate_spilled(&model, &self.devices, &[(first, first + tp - 1, 0, layer_count(self))], &spills, Objective::Throughput).map_err(|e| format!("{e:#}"))?;
        Ok((placement, mp))
    }

    pub(super) fn tiered(&self, source: &TierSource) -> Result<Solved, String> {
        let context = self.requested_context();
        let o = self.options(true).into_iter().next().ok_or("no options to plan with")?;
        let bpt = self.kv_bytes_per_token(o.dtype, context).max(1);
        let need = self.pinned_pool().map(|b| (b / bpt) as usize).unwrap_or(context + (o.slots - 1) * TYPICAL_REQUEST);
        let spec = self.kv_spec(o.dtype, context);
        let model = self.model(&o, need, context);
        let mut last = String::from("no placement fits");
        let mut best: Option<(u64, Kind, Placement, MachinePlan)> = None;
        let asked = self.pinned_tp().is_some_and(|n| n > 1);
        for &kind in &self.kinds {
            if let Kind::Tp(first, tp) = kind {
                if asked {
                    match self.tiered_group(source, &o, need, context, (first, tp)) {
                        Ok((p, mp)) => best = Some((p.stages.iter().map(|s| s.offloaded_bytes * s.tp as u64).sum(), kind, p, mp)),
                        Err(why) => last = why,
                    }
                }
                continue;
            }
            let Some(stages) = self.tier_stages(kind) else { continue };
            let mp = machine_plan(&MachineInput { spec: &spec, source, cards: self.cards(source), stages: stages.clone(), ctx: context, seqs: o.slots, mtp: o.mtp, kv_tokens: Some(need) });
            if let Some(why) = mp.shortfall() {
                tracing::info!(stages = stages.len(), card = stages[0].card, %why, "offload placement rejected");
                last = why;
                continue;
            }
            let groups: Vec<(usize, usize, usize, usize)> = stages.iter().map(|s| (s.card, s.card, s.start, s.end)).collect();
            let placement = match evaluate_spilled(&model, &self.devices, &groups, &self.spills(self.req.spec, &mp, &stages), Objective::Throughput) {
                Ok(p) => p,
                Err(e) => {
                    tracing::info!(stages = stages.len(), card = stages[0].card, why = %format!("{e:#}"), "offload placement rejected");
                    last = format!("{e:#}");
                    continue;
                }
            };
            let off: u64 = placement.stages.iter().map(|s| s.offloaded_bytes).sum();
            if best.as_ref().is_none_or(|b| off < b.0) {
                best = Some((off, kind, placement, mp));
            }
            if self.req.mode == Profile::LowMemory {
                break;
            }
        }
        let (_, kind, placement, mp) = best.ok_or(last)?;
        let mut s = self.assemble(&o, kind, placement, need, context, bpt, true);
        s.options.extend(mp.offload.clone());
        s.reasons.push(format!("tiered: {}", tier_summary(&mp)));
        s.storage = Some(mp.report);
        Ok(s)
    }

    pub(super) fn attach(&self, s: &mut Solved, source: &TierSource) {
        if s.placement.stages.iter().any(|x| x.tp > 1) {
            return;
        }
        let stages: Vec<PlanStage> = s.placement.stages.iter().map(|x| PlanStage { card: x.device, start: x.start, end: x.end }).collect();
        let spec = self.kv_spec(s.kv_dtype, s.context);
        let mp = machine_plan(&MachineInput {
            spec: &spec,
            source,
            cards: self.cards(source),
            stages,
            ctx: s.context,
            seqs: s.slots,
            mtp: s.mtp,
            kv_tokens: Some((s.kv_pool_bytes / self.kv_bytes_per_token(s.kv_dtype, s.context).max(1)) as usize),
        });
        s.storage = Some(mp.report);
    }
}
