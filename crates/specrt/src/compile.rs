use crate::fusion::{self, CaptureSection, Costs, FusionReport, Part, Probe, Section, SectionFusion, Unit};
use crate::gemm;
use crate::plan::{Buf, Emitted, Fused, Op, Phase, Plan, QuantSource, Weight, weight_kind};
use crate::signature::{Count, Contract, Declared, Signature, Tensor, check_contract, contract, key, Place, Signer, layers_using, ranked};
use crate::spec::Spec;
use crate::tp::Shard;
use anyhow::{Result, bail};
use kir::gemm::Epilogue;
use std::collections::{BTreeMap, BTreeSet};

pub const PARTITION: &str = "partition";
pub const GEMV_LAYOUT: &str = "gemv_layout";
pub const FUSE: &str = "fuse";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Planes,
    Gemv,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub shards: BTreeMap<String, Shard>,
    pub fuse: bool,
    pub family: Family,
    pub context: usize,
    pub capture_groups: bool,
    pub probe: Option<Probe>,
}

impl Options {
    pub fn planes(context: usize) -> Options {
        Options { shards: BTreeMap::new(), fuse: true, family: Family::Planes, context, capture_groups: false, probe: None }
    }

    pub fn ranked(shards: BTreeMap<String, Shard>, fuse: bool, context: usize) -> Options {
        Options { shards, fuse, family: Family::Planes, context, capture_groups: false, probe: None }
    }

    pub fn gemv(context: usize) -> Options {
        Options { shards: BTreeMap::new(), fuse: true, family: Family::Gemv, context, capture_groups: false, probe: None }
    }
}

pub fn partition(ops: &[Op], shards: &BTreeMap<String, Shard>) -> Vec<Op> {
    let mut out = Vec::with_capacity(ops.len() + 4);
    for op in ops {
        match *op {
            Op::Linear { weight, quant, input, output: Buf::X } if shards.get(weight.name()).is_some_and(|s| s.needs_allreduce()) => {
                out.push(Op::Linear { weight, quant, input, output: Buf::Partial });
                out.push(Op::AllReduce);
            }
            Op::MoeCombine if !shards.is_empty() => {
                out.push(Op::MoeCombine);
                out.push(Op::AllReduce);
            }
            op => out.push(op),
        }
    }
    out
}

fn writes_x(signer: &Signer, op: &Op, layer: usize) -> Result<bool> {
    Ok(signer.signature(op, layer)?.writes.iter().any(|t| t.place == Place::Buf(Buf::X)))
}

fn row_form(b: Buf) -> Buf {
    match b {
        Buf::XnPlanes => Buf::Xn,
        Buf::AttnPlanes => Buf::Attn,
        Buf::ActPlanes => Buf::Act,
        Buf::GdnPlanes => Buf::Gdn,
        b => b,
    }
}

pub fn gemv_layout(signer: &Signer, ops: &[Op], layer: usize) -> Result<Vec<Op>> {
    #[derive(PartialEq)]
    enum Alias {
        None,
        X,
        Stale,
    }
    let mut alias = Alias::None;
    let mut out = Vec::with_capacity(ops.len());
    for op in ops {
        let read = |b: Buf, alias: &Alias| -> Result<Buf> {
            let b = row_form(b);
            Ok(match (b, alias) {
                (Buf::Xn, Alias::X) => Buf::X,
                (Buf::Xn, Alias::Stale) => bail!("pass {GEMV_LAYOUT}: {} reads a copy of x that later ops changed", op.label()),
                (b, _) => b,
            })
        };
        let lowered = match *op {
            Op::Split { from: Buf::X, into } if row_form(into) == Buf::Xn => {
                alias = Alias::X;
                continue;
            }
            Op::Splice => continue,
            Op::Norm { which, into } => {
                alias = Alias::None;
                Op::Norm { which, into: row_form(into) }
            }
            Op::Linear { weight, quant, input, output } => Op::Linear { weight, quant, input: read(input, &alias)?, output: row_form(output) },
            Op::DecodeAttention => Op::StepAttention,
            Op::GdnDecode => Op::GdnStep,
            Op::Embed | Op::Clear { .. } | Op::NormAdd { .. } | Op::ScaledAdd { .. } | Op::QkNorm | Op::LogitScale | Op::LogitSoftcap | Op::MoeRoute | Op::MoeExperts | Op::MoeCombine | Op::MoeCombineInto { .. } => *op,
            ref other => bail!("pass {GEMV_LAYOUT}: {} has no single row form", other.label()),
        };
        if alias == Alias::X && writes_x(signer, &lowered, layer)? {
            alias = Alias::Stale;
        }
        out.push(lowered);
    }
    Ok(out)
}

struct Ctx<'a> {
    spec: &'a Spec,
    target: &'a kir::Target,
    opts: &'a Options,
    ops: &'a [Op],
    layers: &'a [usize],
    writes_x: Vec<bool>,
    joins: Vec<(&'static str, u32)>,
}

impl Ctx<'_> {
    fn gemvs(&self, weight: Weight, quant: QuantSource, normed: bool, store: bool, act: bool) -> Option<Vec<(usize, Emitted)>> {
        let mut out: Vec<(usize, Emitted)> = Vec::new();
        for &l in self.layers {
            let e = gemm::emit_gemv(self.spec, self.target, weight.name(), weight_kind(quant.resolve_for(self.spec, l, weight)), normed, store, act)?;
            out.push((l, e));
        }
        if out.windows(2).all(|w| w[0].1 == w[1].1) {
            out.truncate(1);
        }
        Some(out)
    }

    fn fused(members: Vec<Op>, emitted: Vec<(usize, Emitted)>) -> Op {
        Op::Fused(Fused::intern(Fused { members, emitted }))
    }

    fn allreduce_norm(&self, which: crate::plan::NormKind) -> Option<Op> {
        use kir::allreduce::{AllReduceKernel, Dtype, Mode};
        let mode = Mode::AddRmsNorm { width: self.spec.dims.hidden as u32, eps: self.spec.norm.eps as f32 };
        let k = AllReduceKernel::new(self.target, 2, Dtype::F32, mode, 1).ok()?;
        let e = Emitted { kernel: gemm::intern(&crate::allreduce::kernel_name(mode, Dtype::F32)), params: k.params(), threads: k.threads, rows: self.spec.dims.hidden, rows_per_block: self.spec.dims.hidden, blocks_per_sm: None };
        Some(Ctx::fused(vec![Op::AllReduce, Op::Norm { which, into: Buf::XnPlanes }], vec![(0, e)]))
    }

    fn joined(&self, kernel: &str, members: Vec<Op>) -> Option<Op> {
        let la = self.spec.linear_attention.as_ref()?;
        let (k, threads) = self.joins.iter().copied().find(|(k, _)| *k == kernel)?;
        let (rows, per) = if kernel == crate::codegen::DELTA_CONV_QK_NORM { (la.conv_dim(), threads as usize) } else { (la.value_dim(), la.value_dim()) };
        let params: &'static [&'static str] = if kernel == crate::codegen::DELTA_CONV_QK_NORM { &["lin", "conv_w", "conv_state", "slot", "mix", "qn", "kn"] } else { &["o", "lin", "norm_w", "out_hi", "out_lo", "q", "scale"] };
        Some(Ctx::fused(members, vec![(0, Emitted { kernel: k, params, threads, rows, rows_per_block: per, blocks_per_sm: None })]))
    }

    fn delta(&self, a: usize, b: usize, units: &[&Unit]) -> Option<(usize, Vec<Op>)> {
        if self.opts.family != Family::Planes || b != a + 1 {
            return None;
        }
        match (self.ops[a], self.ops[b]) {
            (Op::GdnConv, Op::GdnQkNorm) if units.iter().all(|u| u.part == Part::Whole) && units.iter().any(|u| u.op == a) => Some((b, vec![self.joined(crate::codegen::DELTA_CONV_QK_NORM, vec![Op::GdnConv, Op::GdnQkNorm])?])),
            (Op::GdnGatedNorm, linear @ Op::Linear { weight: Weight::LinOut, input: Buf::GdnPlanes, .. }) => {
                let quant = units.iter().filter(|u| u.op == b).all(|u| u.part == Part::Quant);
                (quant && units.iter().any(|u| u.op == b)).then_some(())?;
                Some((b, vec![self.joined(crate::codegen::DELTA_GATED_NORM_QUANT, vec![Op::GdnGatedNorm, linear])?]))
            }
            _ => None,
        }
    }

    fn whole(&self, ops: &[usize]) -> bool {
        matches!(ops, [a, b] if self.opts.family == Family::Planes && matches!((self.ops[*a], self.ops[*b]), (Op::GdnConv, Op::GdnQkNorm) | (Op::GdnGatedNorm, Op::Linear { .. })))
    }

    fn emit(&self, units: &[&Unit]) -> Option<(usize, Vec<Op>)> {
        let ops: BTreeSet<usize> = units.iter().map(|u| u.op).collect();
        let ops: Vec<usize> = ops.into_iter().collect();
        let parts: Vec<Part> = units.iter().map(|u| u.part).collect();
        let gemv = self.opts.family == Family::Gemv;
        match ops[..] {
            [i] => match self.ops[i] {
                Op::Linear { .. } if gemv => self.single(i),
                op => Some((i, vec![op])),
            },
            [a, b] => match (self.ops[a], self.ops[b]) {
                (Op::AllReduce, Op::Norm { which, into: Buf::XnPlanes }) if self.opts.fuse && b == a + 1 => Some((b, vec![self.allreduce_norm(which)?])),
                (norm @ Op::Norm { into: Buf::Xn, .. }, linear @ Op::Linear { weight, quant, input: Buf::Xn, .. }) if gemv && !self.writes_x[a + 1..b].contains(&true) => {
                    let mine: Vec<Part> = units.iter().filter(|u| u.op == b).map(|u| u.part).collect();
                    let whole = mine.contains(&Part::Main) && mine.iter().all(|p| matches!(p, Part::Main | Part::Act));
                    let emitted = self.gemvs(weight, quant, true, false, mine.contains(&Part::Act)).filter(|_| whole)?;
                    Some((b, vec![Ctx::fused(vec![norm, linear], emitted)]))
                }
                (clear @ Op::Clear { buf }, linear @ Op::Linear { weight, quant, output, .. }) if gemv && output == buf => {
                    let whole = parts.contains(&Part::Main) && parts.contains(&Part::Residual) && parts.iter().all(|p| matches!(p, Part::Whole | Part::Main | Part::Residual));
                    let emitted = self.gemvs(weight, quant, false, true, false).filter(|_| whole)?;
                    Some((b, vec![Ctx::fused(vec![clear, linear], emitted)]))
                }
                _ => self.delta(a, b, units),
            },
            _ => None,
        }
    }

    fn launches(&self, units: &[&Unit]) -> Option<usize> {
        let ops: BTreeSet<usize> = units.iter().map(|u| u.op).collect();
        if let [i] = ops.into_iter().collect::<Vec<_>>()[..] {
            let act = units.iter().any(|u| u.part == Part::Act);
            let whole = match self.ops[i] {
                Op::Linear { weight, quant, .. } if self.opts.family == Family::Gemv => self.gemvs(weight, quant, false, false, act).is_some(),
                _ => true,
            };
            return Some(if whole { 1 } else { units.iter().map(|u| u.launches).sum() });
        }
        self.emit(units).map(|_| 1)
    }

    fn unfused(&self, i: usize, out: &mut Vec<Op>) -> Result<()> {
        let op = self.ops[i];
        if !matches!(op, Op::Linear { .. }) || self.opts.family == Family::Planes {
            out.push(op);
            return Ok(());
        }
        let Some((_, ops)) = self.single(i) else {
            bail!("pass {GEMV_LAYOUT}: no gemv kernel runs {} on its own", op.label());
        };
        out.extend(ops);
        Ok(())
    }

    fn single(&self, i: usize) -> Option<(usize, Vec<Op>)> {
        let Op::Linear { weight, quant, input, output } = self.ops[i] else { return None };
        let emitted = self.gemvs(weight, quant, false, false, false)?;
        if gemm::linear_shape(self.spec, weight.name()).epi == Epilogue::Act && output == Buf::Act {
            return Some((i, vec![Ctx::fused(vec![Op::Linear { weight, quant, input, output: Buf::GateUp }], emitted), Op::Swiglu]));
        }
        Some((i, vec![Ctx::fused(vec![self.ops[i]], emitted)]))
    }
}

#[allow(clippy::too_many_arguments)]
fn fuse(spec: &Spec, signer: &Signer, target: &kir::Target, costs: &Costs, opts: &Options, phase: Phase, name: String, layers: &[usize], ops: &[Op]) -> Result<(Vec<Op>, Option<SectionFusion>)> {
    let layer = layers.first().copied().unwrap_or(0);
    if ops.is_empty() {
        return Ok((Vec::new(), None));
    }
    let writes_x = ops.iter().map(|o| writes_x(signer, o, layer)).collect::<Result<Vec<bool>>>()?;
    let joins = if opts.family == Family::Planes && phase == Phase::Prefill && opts.shards.is_empty() { crate::codegen::delta_joins(spec, target).map(|ks| ks.iter().map(|k| (k.name, k.threads)).collect()).unwrap_or_default() } else { Vec::new() };
    let ctx = Ctx { spec, target, opts, ops, layers, writes_x, joins };
    let emits = |units: &[&Unit]| ctx.launches(units);
    let count = Count::new(phase, if phase == Phase::Prefill { prefill_tokens(spec, opts) } else { 1 }, opts.context);
    let section = Section { name, repeats: layers.len(), phase, layer, ops };
    let fused = fusion::fuse_ops_probed(spec, signer, target, count, costs, section, Some(&emits), opts.probe)?;
    let mut at: BTreeMap<usize, Vec<Op>> = BTreeMap::new();
    let mut dropped: BTreeSet<usize> = BTreeSet::new();
    for g in fused.groups.iter().filter(|g| g.ops.len() > 1) {
        let units: Vec<&Unit> = g.members.iter().map(|&u| &fused.units[u]).collect();
        let complete = fused.units.iter().filter(|u| g.ops.contains(&u.op)).count() == units.len() || ctx.whole(&g.ops);
        let Some((pos, emitted)) = ctx.emit(&units).filter(|_| complete) else {
            bail!("pass {FUSE}: the passes emit no kernel for group [{}]", g.units.join(" + "));
        };
        dropped.extend(g.ops.iter().copied().filter(|&o| o != pos));
        at.insert(pos, emitted);
    }
    let mut out = Vec::with_capacity(ops.len());
    for i in 0..ops.len() {
        match at.get(&i) {
            Some(f) => out.extend(f.iter().copied()),
            None if dropped.contains(&i) => {}
            None => ctx.unfused(i, &mut out)?,
        }
    }
    Ok((out, Some(fused)))
}

fn prefill_tokens(spec: &Spec, opts: &Options) -> usize {
    spec.runtime.prefill_chunk.unwrap_or(PREFILL_TOKENS).min(opts.context.max(1))
}

const PREFILL_TOKENS: usize = 2048;

fn sections_mut<'p>(spec: &Spec, plan: &'p mut Plan) -> Vec<(String, Vec<usize>, &'p mut Vec<Op>)> {
    let count = spec.layers.count;
    let Plan { head, blocks, tail, mtp, mtp_head, .. } = plan;
    let mut out = vec![("head".to_string(), vec![0], head)];
    for b in blocks.iter_mut() {
        let used = layers_using(spec, &b.layers, b.sparse, b.tail);
        let mut kinds: Vec<&str> = used.iter().map(|&i| spec.block(i).name()).collect();
        kinds.sort_unstable();
        kinds.dedup();
        out.push((format!("layer {}{}{}", kinds.join("|"), if b.sparse { " moe" } else { "" }, if b.tail { " shared" } else { "" }), used, &mut b.ops));
    }
    out.push(("tail".to_string(), vec![count.saturating_sub(1)], tail));
    out.push(("mtp".to_string(), vec![count], mtp));
    out.push(("mtp head".to_string(), vec![count], mtp_head));
    out
}

pub fn partition_plan(spec: &Spec, mut plan: Plan, shards: &BTreeMap<String, Shard>) -> Plan {
    for (_, _, ops) in sections_mut(spec, &mut plan) {
        *ops = partition(ops, shards);
    }
    plan
}

pub fn compile(spec: &Spec, plan: Plan, target: &kir::Target, opts: &Options) -> Result<Plan> {
    compile_traced(spec, plan, target, opts).map(|(plan, _)| plan)
}

pub fn compile_traced(spec: &Spec, plan: Plan, target: &kir::Target, opts: &Options) -> Result<(Plan, FusionReport)> {
    let authored = contract(&Signer::new(spec)?.ranked(ranked(&plan)), spec, &plan)?;
    let shards = !opts.shards.is_empty();
    let mut declared = Declared { shards, planes_as_rows: false, no_media: false };
    let mut plan = partition_plan(spec, plan, &opts.shards);
    let signer = Signer::new(spec)?.ranked(ranked(&plan));
    keeps(&authored, &signer, spec, &plan, PARTITION, declared)?;
    if opts.family == Family::Gemv {
        for (_, layers, ops) in sections_mut(spec, &mut plan) {
            *ops = gemv_layout(&signer, ops, layers.first().copied().unwrap_or(0))?;
        }
        declared.planes_as_rows = true;
        declared.no_media = true;
        keeps(&authored, &signer, spec, &plan, GEMV_LAYOUT, declared)?;
    }
    let costs = Costs::for_target(target);
    let phase = plan.phase;
    let mut report = FusionReport { phase, count: Count::new(phase, 1, opts.context), costs, sections: Vec::new(), capture: Vec::new() };
    if opts.family == Family::Planes && !opts.fuse {
        return Ok((plan, report));
    }
    for (name, layers, ops) in sections_mut(spec, &mut plan) {
        let (fused, section) = fuse(spec, &signer, target, &costs, opts, phase, name, &layers, ops)?;
        *ops = fused;
        report.sections.extend(section.filter(|_| !layers.is_empty()));
    }
    keeps(&authored, &signer, spec, &plan, FUSE, declared)?;
    if opts.capture_groups {
        for (name, layers, ops) in sections_mut(spec, &mut plan) {
            let groups = capture_groups(&signer, ops, layers.first().copied().unwrap_or(0))?;
            if !groups.is_empty() {
                report.capture.push(CaptureSection { name, groups: groups.into_iter().map(|g| g.into_iter().map(|i| (i, ops[i].label())).collect()).collect() });
            }
        }
    }
    Ok((plan, report))
}

fn keeps(authored: &Contract, signer: &Signer, spec: &Spec, plan: &Plan, pass: &str, declared: Declared) -> Result<()> {
    check_contract(pass, authored, &contract(signer, spec, plan)?, declared)
}

pub fn capture_groups(signer: &Signer, ops: &[Op], layer: usize) -> Result<Vec<Vec<usize>>> {
    let mut sigs = Vec::with_capacity(ops.len());
    for op in ops {
        sigs.push(signer.signature(op, layer)?);
    }
    let places = |w: &[Tensor]| w.iter().map(|t| key(&t.place)).collect::<Vec<Place>>();
    let touches = |a: &Signature, b: &Signature| {
        let (aw, bw, ar, br) = (places(&a.writes), places(&b.writes), places(&a.reads), places(&b.reads));
        aw.iter().any(|p| bw.contains(p) || br.contains(p)) || bw.iter().any(|p| ar.contains(p))
    };
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut run: Vec<usize> = Vec::new();
    for (i, sig) in sigs.iter().enumerate() {
        let launches = matches!(ops[i], Op::Fused(f) if f.linear().is_some());
        if launches && run.iter().all(|&j| !touches(&sigs[j], sig)) {
            run.push(i);
            continue;
        }
        if run.len() > 1 {
            out.push(std::mem::take(&mut run));
        }
        run.clear();
        if launches {
            run.push(i);
        }
    }
    if run.len() > 1 {
        out.push(run);
    }
    Ok(out)
}

fn single_plan(spec: &Spec) -> Plan {
    let mut plan = Plan::build(spec, Phase::Decode, true);
    plan.mtp.clear();
    plan.mtp_head.clear();
    plan
}

pub fn single(spec: &Spec, target: &kir::Target, context: usize) -> Result<Plan> {
    compile(spec, single_plan(spec), target, &Options::gemv(context))
}

pub fn single_traced(spec: &Spec, target: &kir::Target, context: usize) -> Result<(Plan, FusionReport)> {
    compile_traced(spec, single_plan(spec), target, &Options { capture_groups: true, ..Options::gemv(context) })
}

pub fn single_probed(spec: &Spec, target: &kir::Target, context: usize, probe: Probe) -> Result<(Plan, FusionReport)> {
    compile_traced(spec, single_plan(spec), target, &Options { probe: Some(probe), ..Options::gemv(context) })
}
