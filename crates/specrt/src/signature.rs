use crate::graph::Bind;
use crate::plan::{Buf, NormKind, Op, Phase, Plan, Weight, weight_kind};
use crate::spec::{KvDtype, Quant, Spec};
use anyhow::{Context, Result, bail};
use kir::gemm::Epilogue;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Elementwise,
    RowReduce,
    Gemm,
    Attention,
    Scan,
    Gather,
    GridReduce,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    F32,
    Bf16,
    Planes,
    I32,
    Weight(Quant),
    Paged(KvDtype),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    RowMajor,
    Planes,
    Paged,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Rows {
    Tokens,
    Out,
    Seqs,
    Context,
    Pairs(usize),
    Experts { total: usize, top_k: usize },
    Fixed(usize),
    Image,
    Text,
    Joint,
    Latent,
    Grid(usize),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Place {
    Buf(Buf),
    Local(String),
    Weight(String),
    Cache(String),
    State(String),
    Input(&'static str),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub place: Place,
    pub rows: Rows,
    pub cols: usize,
    pub form: Form,
    pub layout: Layout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaShape {
    pub head: usize,
    pub key_dim: usize,
    pub value_heads: usize,
    pub value_head: usize,
    pub conv_width: usize,
    pub history: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Signature {
    pub class: Class,
    pub reads: Vec<Tensor>,
    pub writes: Vec<Tensor>,
}

pub const GRID_LEVELS: usize = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Count {
    pub tokens: usize,
    pub out: usize,
    pub seqs: usize,
    pub context: usize,
    pub image: usize,
    pub text: usize,
    pub grid: [usize; GRID_LEVELS],
}

impl Count {
    pub fn new(phase: Phase, tokens: usize, context: usize) -> Count {
        match phase {
            Phase::Prefill => Count { tokens, out: 1, seqs: 1, context, ..Count::default() },
            Phase::Decode | Phase::Verify => Count { tokens, out: tokens, seqs: tokens, context, ..Count::default() },
            Phase::Forward => Count { tokens, out: tokens, seqs: 1, context, ..Count::default() },
        }
    }

    pub fn grids(levels: &[usize]) -> Count {
        let mut c = Count::new(Phase::Prefill, 0, 0);
        for (g, l) in c.grid.iter_mut().zip(levels) {
            *g = *l;
        }
        c
    }

    pub(crate) fn rows(&self, r: Rows) -> usize {
        match r {
            Rows::Tokens => self.tokens,
            Rows::Out => self.out,
            Rows::Seqs => self.seqs,
            Rows::Context => self.context * self.seqs,
            Rows::Pairs(p) => self.tokens * p,
            Rows::Experts { total, top_k } => total.min(self.tokens * top_k),
            Rows::Fixed(n) => n,
            Rows::Image => self.image * self.seqs,
            Rows::Text => self.text * self.seqs,
            Rows::Joint => (self.image + self.text) * self.seqs,
            Rows::Latent => self.image,
            Rows::Grid(l) => self.grid.get(l).copied().unwrap_or(0),
        }
    }
}

impl Form {
    fn layout(self) -> Layout {
        match self {
            Form::Planes => Layout::Planes,
            Form::Paged(_) => Layout::Paged,
            Form::F32 | Form::Bf16 | Form::I32 | Form::Weight(_) => Layout::RowMajor,
        }
    }

    pub fn label(self) -> String {
        match self {
            Form::F32 => "f32".into(),
            Form::Bf16 => "bf16".into(),
            Form::Planes => "bf16 hi/lo planes".into(),
            Form::I32 => "i32".into(),
            Form::Weight(q) => crate::anatomy::quant_tag(q).into(),
            Form::Paged(KvDtype::F16) => "paged bf16".into(),
            Form::Paged(KvDtype::Fp8) => "paged fp8 with scales".into(),
        }
    }
}

impl Tensor {
    pub(crate) fn new(place: Place, rows: Rows, cols: usize, form: Form) -> Tensor {
        Tensor { place, rows, cols, form, layout: form.layout() }
    }

    fn buf(b: Buf, rows: Rows, cols: usize) -> Tensor {
        Tensor::new(Place::Buf(b), rows, cols, if b.is_planes() { Form::Planes } else { Form::F32 })
    }

    fn weight(name: impl Into<String>, rows: usize, cols: usize, form: Form) -> Tensor {
        Tensor::new(Place::Weight(name.into()), Rows::Fixed(rows), cols, form)
    }

    pub fn bytes(&self, c: &Count) -> u64 {
        let elems = (c.rows(self.rows) * self.cols) as u64;
        match self.form {
            Form::F32 | Form::I32 | Form::Planes => 4 * elems,
            Form::Bf16 => 2 * elems,
            Form::Weight(q) => crate::anatomy::quant_bytes(elems, q),
            Form::Paged(_) => elems,
        }
    }

    pub fn describe(&self) -> String {
        let place = match &self.place {
            Place::Buf(b) => b.label().to_string(),
            Place::Local(n) | Place::Weight(n) | Place::Cache(n) | Place::State(n) => n.clone(),
            Place::Input(n) => n.to_string(),
        };
        format!("{place} [{:?} x {}] {}", self.rows, self.cols, self.form.label())
    }
}

fn class_of(body: &kir::Body) -> Class {
    use kir::rows::RowBody;
    match body {
        kir::Body::RmsNorm { .. } | kir::Body::RmsNormSegment { .. } | kir::Body::AddRmsNorm { .. } | kir::Body::NormAdd { .. } => Class::RowReduce,
        kir::Body::Pointwise { .. } | kir::Body::Add { .. } | kir::Body::GatedActivation { .. } => Class::Elementwise,
        kir::Body::Compose(c) if c.sum.is_some() => Class::RowReduce,
        kir::Body::Compose(_) => Class::Elementwise,
        kir::Body::Scan(_) => Class::Attention,
        kir::Body::Rows(r) => match r {
            RowBody::HeadRms { .. } | RowBody::LayerNorm { .. } | RowBody::BlockRes { mode: kir::rows::ResMode::Mix, .. } => Class::RowReduce,
            RowBody::BlockRes { .. } => Class::Elementwise,
            RowBody::SpanRope { .. } => Class::Elementwise,
            RowBody::StateWrite { .. }
            | RowBody::RingWrite { .. }
            | RowBody::BlockPool { .. }
            | RowBody::IndexTopk { .. }
            | RowBody::PoolTopk { .. }
            | RowBody::GroupPool { .. }
            | RowBody::GroupTopk { .. } => Class::Gather,
            RowBody::HeadMatvec { .. } => Class::Gemm,
            RowBody::HyperPre { .. } | RowBody::HyperHead { .. } => Class::RowReduce,
            RowBody::HyperPost { .. } | RowBody::HyperExpand { .. } | RowBody::HyperMean { .. } | RowBody::HyperTap { .. } => Class::Elementwise,
            RowBody::MarkovBias { .. } => Class::Elementwise,
            RowBody::BlockGather { .. } => Class::Gather,
            RowBody::ConfidenceHead { .. } => Class::RowReduce,
        },
        kir::Body::Recurrence(_) => Class::Scan,
        kir::Body::Head(_) => Class::Elementwise,
        kir::Body::Nest(n) if n.reduces.is_empty() => Class::Elementwise,
        kir::Body::Nest(_) => Class::RowReduce,
        kir::Body::Ir(_) => Class::Gather,
        kir::Body::Seq(kir::recur::SeqBody::Conv { .. }) => Class::Scan,
        kir::Body::Seq(kir::recur::SeqBody::GroupNorm { .. } | kir::recur::SeqBody::GroupMap(_) | kir::recur::SeqBody::GroupJoin(_)) => Class::RowReduce,
        kir::Body::Seq(kir::recur::SeqBody::TokenHash(_)) => Class::Gather,
        kir::Body::Seq(kir::recur::SeqBody::GroupSum { .. } | kir::recur::SeqBody::GroupUpdate { .. }) => Class::Elementwise,
    }
}

pub struct Signer<'a> {
    spec: &'a Spec,
    described: Vec<Option<kir::Kernel>>,
    mixer: Vec<kir::Kernel>,
    gated: Vec<kir::Kernel>,
    prelude: Vec<kir::Kernel>,
    per_layer: Vec<kir::Kernel>,
    inputs: Vec<kir::Kernel>,
    ranked: bool,
}

impl<'a> Signer<'a> {
    pub fn new(spec: &'a Spec) -> Result<Signer<'a>> {
        let target = crate::codegen::default_target();
        let ctx = crate::engine::DEFAULT_CTX;
        Ok(Signer {
            spec,
            described: crate::codegen::described_kernels(spec, 1, ctx, &target)?,
            mixer: crate::codegen::mixer_kernels(spec, 1, ctx, &target)?,
            gated: crate::codegen::gated_kernels(spec, &target)?,
            prelude: crate::codegen::prelude_kernels(spec, ctx, &target)?,
            per_layer: crate::codegen::per_layer_kernels(spec, &target)?,
            inputs: crate::codegen::input_kernels(spec, &target)?,
            ranked: false,
        })
    }

    pub fn ranked(self, ranked: bool) -> Signer<'a> {
        Signer { ranked, ..self }
    }

    fn input_node(&self, node: u8) -> Result<Signature> {
        let p = self.spec.inputs.as_ref().context("[inputs]")?;
        let Some(kernel) = self.inputs.get(node as usize) else { bail!("input node {node} has no kernel") };
        let defaults = |name: &str| -> Option<Tensor> {
            match name {
                "x" => Some(self.x()),
                "tokens" => Some(Tensor::new(Place::Input("tokens"), Rows::Tokens, 1, Form::I32)),
                other => p.width_of(other).map(|w| Tensor::new(Place::Input(kir::desc::intern_public(other)), Rows::Tokens, w, Form::F32)),
            }
        };
        let mut sig = self.bound_stage(kernel, &p.node[node as usize], &p.scratch, &defaults)?;
        sig.class = Class::RowReduce;
        Ok(sig)
    }

    fn per_layer_node(&self, node: u8, stage: u8, layer: usize) -> Result<Signature> {
        let p = self.spec.per_layer().context("[per_layer]")?;
        let _ = p;
        let Some(kernel) = self.per_layer.get(node as usize) else { bail!("per layer node {node} has no kernel") };
        let spec_node: &crate::graph::Node = &self.spec.per_layer().context("[per_layer]")?.node[node as usize];
        let head = stage == crate::plan::PLE_HEAD;
        let defaults = |name: &str| -> Option<Tensor> {
            match name {
                "x" => Some(self.x()),
                "tokens" => Some(Tensor::new(Place::Input("tokens"), Rows::Tokens, 1, Form::I32)),
                "streams" => self.spec.gated_residual().map(|h| Tensor::new(Place::Local("streams".into()), Rows::Tokens, h.width(self.hidden()), Form::F32)),
                _ => None,
            }
        };
        let scratch = &self.spec.per_layer().context("[per_layer]")?.scratch;
        let mut sig = self.bound_stage(kernel, spec_node, scratch, &defaults)?;
        let _ = layer;
        if !head {
            sig.reads.retain(|t| t.place != Place::Buf(Buf::X));
            sig.writes.retain(|t| t.place != Place::Buf(Buf::X));
            sig.writes.push(self.x());
            sig.reads.push(self.x());
        }
        Ok(sig)
    }

    fn bound_stage(&self, kernel: &kir::Kernel, node: &crate::graph::Node, scratch: &BTreeMap<String, String>, defaults: &dyn Fn(&str) -> Option<Tensor>) -> Result<Signature> {
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        for param in kernel.params.iter().filter(|p| p.role != kir::Role::Value) {
            let t = match node.bind.get(param.name) {
                Some(crate::graph::Bind::Weight { weight, len }) => Tensor::weight(weight.clone(), 1, self.spec.weight_len(len)?, Form::F32),
                Some(crate::graph::Bind::Buffer { buffer }) => match scratch.get(buffer) {
                    Some(w) => Tensor::new(Place::Local(buffer.clone()), Rows::Tokens, crate::state::dim(self.spec, w)?, Form::F32),
                    None => defaults(buffer).with_context(|| format!("no buffer {buffer:?}"))?,
                },
                Some(crate::graph::Bind::Name(_) | crate::graph::Bind::Number(_)) => continue,
                Some(crate::graph::Bind::State { state }) => bail!("per layer node binds state {state:?}, which per layer nodes do not take"),
                None => defaults(param.name).with_context(|| format!("{} has no binding for {}", kernel.name, param.name))?,
            };
            match param.access {
                kir::Access::Read => reads.push(t),
                kir::Access::Write => writes.push(t),
            }
        }
        Ok(Signature { class: Class::Elementwise, reads, writes })
    }

    fn hidden(&self) -> usize {
        self.spec.dims.hidden
    }

    fn x(&self) -> Tensor {
        Tensor::buf(Buf::X, Rows::Tokens, self.hidden())
    }

    fn norm_weight(&self, which: NormKind) -> Tensor {
        Tensor::weight(which.tensor(), 1, self.hidden(), Form::F32)
    }

    fn stored(&self, s: &crate::state::State) -> KvDtype {
        if s.stored_fp8(self.spec) { KvDtype::Fp8 } else { KvDtype::F16 }
    }

    pub(crate) fn caches(&self, layer: usize, rows: Rows) -> Vec<Tensor> {
        let at = self.spec.kv_index(layer);
        crate::state::positional(self.spec)
            .filter(|s| s.layers == crate::state::Layers::Attention && s.keeps(self.spec, Some(layer)))
            .map(|s| Tensor::new(Place::Cache(s.name.clone()), rows, s.token_layer_bytes(self.spec, at, 1), Form::Paged(self.stored(s))))
            .collect()
    }

    pub(crate) fn qk_weights(&self) -> Vec<Tensor> {
        let a = &self.spec.attention;
        if a.qk_norm && !a.qk_norm_unit && !a.qk_norm_full {
            vec![Tensor::weight("self_attn.q_norm.weight", 1, a.head_dim, Form::F32), Tensor::weight("self_attn.k_norm.weight", 1, a.head_dim, Form::F32)]
        } else {
            Vec::new()
        }
    }

    pub(crate) fn qkv(&self) -> Tensor {
        Tensor::buf(Buf::Qkv, Rows::Tokens, self.spec.qkv_rows())
    }

    fn rope(&self, layer: usize) -> (Vec<Tensor>, Vec<Tensor>) {
        let mut reads = vec![self.qkv()];
        reads.extend(self.qk_weights());
        let mut writes = vec![self.qkv()];
        writes.extend(self.caches(layer, Rows::Tokens));
        (reads, writes)
    }

    fn attention(&self, layer: usize, rope: bool, out: Tensor) -> Signature {
        let (mut reads, mut writes) = if rope { self.rope(layer) } else { (vec![self.qkv()], Vec::new()) };
        reads.extend(self.caches(layer, Rows::Context));
        writes.push(out);
        Signature { class: Class::Attention, reads, writes }
    }

    fn linear(&self, weight: Weight, quant: crate::plan::QuantSource, input: Buf, output: Buf, layer: usize) -> Signature {
        let s = crate::gemm::linear_shape(self.spec, weight.name());
        let q = quant.resolve_for(self.spec, layer, weight);
        if weight == Weight::MtpFcHidden {
            let width = self.spec.draft_width();
            let streams = Tensor::new(Place::Local("streams".into()), Rows::Tokens, width, Form::F32);
            let reads = vec![Tensor::buf(input, Rows::Tokens, width), Tensor::weight(weight.name(), weight.rows(self.spec), s.k, Form::Weight(q)), streams.clone()];
            return Signature { class: Class::Gemm, reads, writes: vec![streams] };
        }
        let head = matches!(weight, Weight::LmHead | Weight::MtpHead);
        let rows = if weight == Weight::LmHead { Rows::Out } else { Rows::Tokens };
        let out_cols = match s.epi {
            _ if head => self.spec.dims.head.as_ref().map_or(self.spec.dims.vocab, |h| h.rows),
            Epilogue::Act if output.holds_activation() => self.spec.gate_up_out(s.n),
            _ => s.n,
        };
        let mut reads = vec![Tensor::buf(input, rows, s.k), Tensor::weight(weight.name(), weight.rows(self.spec), s.k, Form::Weight(q))];
        if s.bias {
            reads.push(Tensor::weight(format!("{}.bias", weight.name()), 1, s.n, Form::F32));
        }
        let out = Tensor::buf(output, rows, out_cols);
        if s.epi == Epilogue::Residual {
            reads.push(out.clone());
        }
        Signature { class: Class::Gemm, reads, writes: vec![out] }
    }

    fn bound(
        &self,
        kernel: &kir::Kernel,
        bind: &BTreeMap<String, Bind>,
        scratch: &BTreeMap<String, String>,
        ints: &BTreeMap<String, String>,
        defaults: &dyn Fn(&str) -> Option<Tensor>,
    ) -> Result<Signature> {
        let (mut reads, mut writes): (Vec<Tensor>, Vec<Tensor>) = (Vec::new(), Vec::new());
        let dim = |s: &str| crate::state::dim_at(self.spec, s, crate::engine::DEFAULT_CTX);
        let mut planes_out = false;
        for p in kernel.params.iter().filter(|p| p.role != kir::Role::Value) {
            let t = match bind.get(p.name) {
                Some(Bind::Weight { weight, len }) => Tensor::weight(weight.clone(), 1, self.spec.weight_len(len)?, Form::F32),
                Some(Bind::Buffer { buffer }) => match buffer.as_str() {
                    "qkv" => self.qkv(),
                    "attn" => Tensor::buf(Buf::Attn, Rows::Tokens, self.spec.q_dim().max(self.spec.o_dim())),
                    "mix" => Tensor::buf(Buf::Mix, Rows::Tokens, self.spec.mix_in_rows()),
                    name if ints.contains_key(name) => Tensor::new(Place::Local(name.into()), Rows::Tokens, dim(&ints[name])?, Form::I32),
                    name => match scratch.get(name) {
                        Some(w) => Tensor::new(Place::Local(name.into()), Rows::Tokens, dim(w)?, Form::F32),
                        None => bail!("{} binds {name:?}, which is no buffer", kernel.name),
                    },
                },
                Some(Bind::State { state }) => match crate::state::named(self.spec, state) {
                    Some(s) if s.positional() => Tensor::new(
                        Place::Cache(state.clone()),
                        if p.access == kir::Access::Write { Rows::Tokens } else { Rows::Context },
                        s.token_layer_bytes(self.spec, 0, 1),
                        Form::Paged(self.stored(s)),
                    ),
                    Some(s) => Tensor::new(Place::State(state.clone()), Rows::Seqs, s.elements(self.spec)?, Form::F32),
                    None => bail!("{} binds state {state:?}, which the spec does not declare", kernel.name),
                },
                Some(Bind::Number(_) | Bind::Name(_)) => continue,
                None if matches!(p.name, "out_hi" | "out_lo") => {
                    if !planes_out {
                        planes_out = true;
                        if let Some(t) = defaults("out_planes") {
                            writes.push(t);
                        }
                    }
                    continue;
                }
                None => match defaults(p.name) {
                    Some(t) => t,
                    None => continue,
                },
            };
            match (&t.place, p.access) {
                (Place::State(_), _) => {
                    reads.push(t.clone());
                    writes.push(t);
                }
                (_, kir::Access::Read) => reads.push(t),
                (_, kir::Access::Write) => writes.push(t),
            }
        }
        Ok(Signature { class: class_of(&kernel.body), reads, writes })
    }

    fn described(&self, node: u8, layer: usize) -> Result<Signature> {
        let a = &self.spec.attention;
        let Some(Some(kernel)) = self.described.get(node as usize) else { bail!("attention node {node} has no described kernel") };
        let caches = self.caches(layer, Rows::Context);
        let defaults = |name: &str| -> Option<Tensor> {
            match name {
                "qkv" => Some(self.qkv()),
                "out_planes" => Some(Tensor::buf(Buf::AttnPlanes, Rows::Tokens, self.spec.o_dim())),
                "k_cache" => caches.first().cloned(),
                "v_cache" => caches.get(1).or(caches.first()).cloned(),
                "block_table" | "pos" | "slots" => Some(Tensor::new(Place::Input("positions"), Rows::Tokens, 1, Form::I32)),
                _ => None,
            }
        };
        self.bound(kernel, &a.node[node as usize].bind, &a.scratch, &a.int_scratch, &defaults)
    }

    fn mixed(&self, node: u8) -> Result<Signature> {
        let Some(m) = &self.spec.mixer else { bail!("a mixer node needs [mixer]") };
        let Some(kernel) = self.mixer.get(node as usize) else { bail!("mixer node {node} has no kernel") };
        let defaults = |name: &str| -> Option<Tensor> {
            match name {
                "out_planes" => Some(Tensor::buf(Buf::MixPlanes, Rows::Tokens, self.spec.mix_out_cols())),
                "slots" => Some(Tensor::new(Place::Input("positions"), Rows::Tokens, 1, Form::I32)),
                _ => None,
            }
        };
        self.bound(kernel, &m.node[node as usize].bind, &m.scratch, &BTreeMap::new(), &defaults)
    }

    fn gated_node(&self, node: u8, site: u8) -> Result<Signature> {
        let Some(h) = self.spec.gated_residual() else { bail!("a gated node needs a [gated_residual]") };
        let Some(kernel) = self.gated.get(node as usize) else { bail!("gated node {node} has no kernel") };
        let module = h.sites.get(site as usize).unwrap_or(&h.module).clone();
        let mut bind = h.node[node as usize].bind.clone();
        for b in bind.values_mut() {
            if let Bind::Weight { weight, .. } = b {
                *weight = if module == crate::spec::GATED_ROOT { weight.clone() } else { format!("{module}.{weight}") };
            }
        }
        let streams = Tensor::new(Place::Local("streams".into()), Rows::Tokens, h.width(self.hidden()), Form::F32);
        let mut sig = Signature { class: class_of(&kernel.body), reads: Vec::new(), writes: Vec::new() };
        let mut planes = false;
        for p in kernel.params.iter().filter(|p| p.role != kir::Role::Value) {
            let t = match &bind[p.name] {
                Bind::Weight { weight, len } => Tensor::weight(weight.clone(), 1, self.spec.weight_len(len)?, Form::F32),
                Bind::Buffer { buffer } if buffer == "x" => self.x(),
                Bind::Buffer { buffer } if buffer == "streams" => streams.clone(),
                Bind::Buffer { buffer } if buffer == "gate_up" => Tensor::buf(Buf::GateUp, Rows::Tokens, crate::gemm::linear_shape(self.spec, "gate_up").n),
                Bind::Buffer { buffer } if matches!(buffer.as_str(), "act_hi" | "act_lo") => {
                    if planes {
                        continue;
                    }
                    planes = true;
                    Tensor::buf(Buf::ActPlanes, Rows::Tokens, self.spec.dims.intermediate)
                }
                Bind::Buffer { buffer } => Tensor::new(Place::Local(buffer.clone()), Rows::Tokens, crate::state::dim(self.spec, &h.scratch[buffer])?, Form::F32),
                _ => bail!("gated node {node} binds {:?} to a state or a number", p.name),
            };
            match p.access {
                kir::Access::Read => sig.reads.push(t),
                kir::Access::Write => {
                    if p.name == "x" && h.node[node as usize].op != "expand" && kernel.params.iter().any(|q| q.name == "a") {
                        sig.reads.push(t.clone());
                    }
                    sig.writes.push(t)
                }
            }
        }
        Ok(sig)
    }

    fn prelude_node(&self, node: u8) -> Result<Signature> {
        let Some(p) = &self.spec.prelude else { bail!("a prelude node needs [prelude]") };
        let Some(kernel) = self.prelude.get(node as usize) else { bail!("prelude node {node} has no kernel") };
        let mut bind = p.node[node as usize].bind.clone();
        for b in bind.values_mut() {
            if let Bind::Weight { weight, .. } = b {
                *weight = format!("{}.{weight}", p.module);
            }
        }
        let width = self.spec.gated_residual().map(|h| h.width(self.hidden())).or(self.spec.hyper.as_ref().map(|h| h.streams * self.hidden())).unwrap_or(1);
        let streams_place = if self.spec.gated_residual().is_none() && self.spec.hyper.is_some() {
            Tensor::buf(Buf::Streams, Rows::Tokens, width)
        } else {
            Tensor::new(Place::Local("streams".into()), Rows::Tokens, width, Form::F32)
        };
        let mut sig = Signature { class: class_of(&kernel.body), reads: Vec::new(), writes: Vec::new() };
        for q in kernel.params.iter().filter(|q| q.role != kir::Role::Value) {
            let t = match bind.get(q.name) {
                Some(Bind::Weight { weight, len }) => {
                    let form = match p.stored_as(&weight[p.module.len() + 1..]).map(|(_, d)| d) {
                        Some("bf16") => Form::Bf16,
                        Some("fp8") => Form::Weight(crate::spec::Quant::Fp8Block128),
                        _ if p.int_weights.values().any(|t| *t == weight[p.module.len() + 1..]) || p.token_map.as_ref().is_some_and(|t| t.weight == weight[p.module.len() + 1..]) => Form::I32,
                        _ => Form::F32,
                    };
                    Tensor::weight(weight.clone(), 1, self.spec.weight_len(len)?, form)
                }
                Some(Bind::Buffer { buffer }) => match buffer.as_str() {
                    "x" => self.x(),
                    "streams" => streams_place.clone(),
                    "tokens" => Tensor::new(Place::Input("tokens"), Rows::Tokens, 1, Form::I32),
                    name if p.int_scratch.contains_key(name) => Tensor::new(Place::Local(name.into()), Rows::Tokens, crate::state::dim(self.spec, &p.int_scratch[name])?, Form::I32),
                    name => Tensor::new(Place::Local(name.into()), Rows::Tokens, crate::state::dim(self.spec, &p.scratch[name])?, Form::F32),
                },
                Some(Bind::State { state }) => {
                    let s = crate::state::named(self.spec, state).ok_or_else(|| anyhow::anyhow!("prelude node {node} binds state {state:?}, which the spec does not declare"))?;
                    let t = Tensor::new(Place::State(state.clone()), Rows::Seqs, s.elements(self.spec)?, Form::F32);
                    sig.reads.push(t.clone());
                    sig.writes.push(t);
                    continue;
                }
                _ if q.name == "slots" => Tensor::new(Place::Input("positions"), Rows::Tokens, 1, Form::I32),
                _ => continue,
            };
            match q.access {
                kir::Access::Read => sig.reads.push(t),
                kir::Access::Write => sig.writes.push(t),
            }
        }
        Ok(sig)
    }

    pub(crate) fn delta_shape(&self) -> Option<DeltaShape> {
        let la = self.spec.linear_attention.as_ref()?;
        Some(DeltaShape {
            head: la.key_head_dim,
            key_dim: la.key_heads * la.key_head_dim,
            value_heads: la.value_heads,
            value_head: la.value_head_dim,
            conv_width: la.conv_dim(),
            history: la.conv_kernel - 1,
        })
    }

    pub(crate) fn gdn_local(&self, name: &str) -> Tensor {
        let la = self.spec.linear_attention.as_ref().expect("delta-net ops need [linear_attention]");
        let cols = match name {
            "delta mix" => la.conv_dim(),
            "delta qn" | "delta kn" => la.key_heads * la.key_head_dim,
            "delta g" | "delta beta" => la.value_heads,
            _ => la.value_dim(),
        };
        Tensor::new(Place::Local(name.into()), Rows::Tokens, cols, Form::F32)
    }

    fn gdn_prefill(&self, op: &Op) -> Signature {
        let Some(la) = &self.spec.linear_attention else {
            return Signature { class: Class::Scan, reads: Vec::new(), writes: Vec::new() };
        };
        let state = |name: &str| -> Vec<Tensor> {
            crate::state::sequence(self.spec)
                .filter(|s| s.layers == crate::state::Layers::Linear && s.name == name)
                .map(|s| Tensor::new(Place::State(s.name.clone()), Rows::Seqs, s.elements(self.spec).unwrap_or(0), Form::F32))
                .collect()
        };
        let local = |n: &str| self.gdn_local(n);
        let lin = Tensor::buf(Buf::PreLin, Rows::Tokens, la.in_proj_rows());
        let sig = |class, reads, writes| Signature { class, reads, writes };
        match op {
            Op::GdnConv => {
                let conv = state("conv");
                let mut reads = vec![lin, Tensor::weight("linear_attn.conv1d.weight", la.conv_dim(), la.conv_kernel, Form::F32)];
                reads.extend(conv.iter().cloned());
                let mut writes = vec![local("delta mix")];
                writes.extend(conv);
                sig(Class::Scan, reads, writes)
            }
            Op::GdnQkNorm => sig(Class::RowReduce, vec![local("delta mix")], vec![local("delta qn"), local("delta kn")]),
            Op::GdnGates => sig(
                Class::Elementwise,
                vec![
                    Tensor::buf(Buf::PreBa, Rows::Tokens, la.ba_rows()),
                    Tensor::weight("linear_attn.A_log", 1, la.value_heads, Form::F32),
                    Tensor::weight("linear_attn.dt_bias", 1, la.value_heads, Form::F32),
                ],
                vec![local("delta g"), local("delta beta")],
            ),
            Op::GdnScan => {
                let ssm = state("ssm");
                let mut reads = vec![local("delta qn"), local("delta kn"), local("delta mix"), local("delta g"), local("delta beta")];
                reads.extend(ssm.iter().cloned());
                let mut writes = vec![local("delta o")];
                writes.extend(ssm);
                sig(Class::Scan, reads, writes)
            }
            _ => sig(
                Class::RowReduce,
                vec![local("delta o"), lin, Tensor::weight("linear_attn.norm.weight", 1, la.value_head_dim, Form::F32)],
                vec![Tensor::buf(Buf::GdnPlanes, Rows::Tokens, la.value_dim())],
            ),
        }
    }

    fn gdn(&self) -> Signature {
        let Some(la) = &self.spec.linear_attention else {
            return Signature { class: Class::Scan, reads: Vec::new(), writes: Vec::new() };
        };
        let states: Vec<Tensor> = crate::state::sequence(self.spec)
            .filter(|s| s.layers == crate::state::Layers::Linear)
            .map(|s| Tensor::new(Place::State(s.name.clone()), Rows::Seqs, s.elements(self.spec).unwrap_or(0), Form::F32))
            .collect();
        let mut reads = vec![
            Tensor::buf(Buf::PreLin, Rows::Tokens, la.in_proj_rows()),
            Tensor::buf(Buf::PreBa, Rows::Tokens, la.ba_rows()),
            Tensor::weight("linear_attn.conv1d.weight", la.conv_dim(), la.conv_kernel, Form::F32),
            Tensor::weight("linear_attn.A_log", 1, la.value_heads, Form::F32),
            Tensor::weight("linear_attn.dt_bias", 1, la.value_heads, Form::F32),
            Tensor::weight("linear_attn.norm.weight", 1, la.value_head_dim, Form::F32),
        ];
        reads.extend(states.iter().cloned());
        let mut writes = states;
        writes.push(Tensor::buf(Buf::GdnPlanes, Rows::Tokens, la.value_dim()));
        Signature { class: Class::Scan, reads, writes }
    }

    fn moe(&self, op: &Op, layer: usize) -> Signature {
        let h = self.hidden();
        let Some(m) = &self.spec.moe else {
            return Signature { class: Class::Gemm, reads: Vec::new(), writes: Vec::new() };
        };
        let rows = Tensor::new(Place::Local("moe rows".into()), Rows::Tokens, h, Form::F32);
        let routes = Tensor::new(Place::Local("moe routes".into()), Rows::Pairs(m.pairs()), 2, Form::I32);
        let outs = Tensor::new(Place::Local("moe outputs".into()), Rows::Pairs(m.pairs()), h, Form::F32);
        let q = self.spec.expert_quant(layer);
        match op {
            Op::MoeRoute => Signature {
                class: Class::Gemm,
                reads: vec![self.x(), self.norm_weight(NormKind::PostAttention), Tensor::weight("mlp.gate.weight", m.experts, h, Form::Bf16)],
                writes: vec![rows, routes],
            },
            Op::MoeExperts => {
                let matrices = if self.spec.mlp.mapped.is_some() { 2 } else { 3 };
                let mut reads = vec![
                    rows,
                    routes,
                    Tensor::new(Place::Weight("mlp.experts".into()), Rows::Experts { total: m.local_experts(), top_k: m.top_k() }, matrices * m.expert_intermediate * h, Form::Weight(q)),
                ];
                if m.shared_intermediate > 0 {
                    reads.push(Tensor::weight("mlp.shared_expert", 1, matrices * m.shared_intermediate * h, Form::Weight(q)));
                }
                Signature { class: Class::Gemm, reads, writes: vec![outs] }
            }
            _ => {
                let target = match op {
                    Op::MoeCombineInto { into: Buf::Latent } => Tensor::buf(Buf::Latent, Rows::Tokens, m.width(h)),
                    Op::MoeCombineInto { into } => Tensor::buf(*into, Rows::Tokens, h),
                    _ if self.ranked => Tensor::buf(Buf::Partial, Rows::Tokens, h),
                    _ => self.x(),
                };
                Signature { class: Class::Gather, reads: vec![outs, routes, target.clone()], writes: vec![target] }
            }
        }
    }

    fn fused(&self, members: &[Op], layer: usize) -> Result<Signature> {
        let sigs = members.iter().map(|m| self.signature(m, layer)).collect::<Result<Vec<_>>>()?;
        let kept = |p: &Place| matches!(p, Place::Buf(Buf::X | Buf::Partial | Buf::Logits | Buf::MtpLogits | Buf::GdnPlanes) | Place::Local(_) | Place::Cache(_) | Place::State(_));
        let mut reads: Vec<Tensor> = Vec::new();
        let mut writes: Vec<Tensor> = Vec::new();
        for (i, s) in sigs.iter().enumerate() {
            for r in &s.reads {
                let inner = sigs[..i].iter().any(|e| e.writes.iter().any(|w| key(&w.place) == key(&r.place)));
                if !inner && !reads.contains(r) {
                    reads.push(r.clone());
                }
            }
            for w in &s.writes {
                let consumed = sigs[i + 1..].iter().any(|l| l.reads.iter().any(|r| key(&r.place) == key(&w.place)));
                if (!consumed || kept(&w.place)) && !writes.contains(w) {
                    writes.retain(|o| key(&o.place) != key(&w.place));
                    writes.push(w.clone());
                }
            }
        }
        let class = [Class::Gemm, Class::Attention, Class::RowReduce].into_iter().find(|c| sigs.iter().any(|s| s.class == *c)).unwrap_or(sigs.first().map_or(Class::Elementwise, |s| s.class));
        Ok(Signature { class, reads, writes })
    }

    pub fn signature(&self, op: &Op, layer: usize) -> Result<Signature> {
        let spec = self.spec;
        let h = self.hidden();
        let tokens_in = Tensor::new(Place::Input("tokens"), Rows::Tokens, 1, Form::I32);
        let sig = |class, reads, writes| Signature { class, reads, writes };
        Ok(match *op {
            Op::PerLayer { node, stage } => self.per_layer_node(node, stage, layer)?,
            Op::Input { node } => self.input_node(node)?,
            Op::Embed => sig(Class::Gather, vec![tokens_in, Tensor::new(Place::Weight("embed_tokens.weight".into()), Rows::Tokens, h, Form::Bf16)], vec![self.x()]),
            Op::Splice => sig(Class::Gather, vec![Tensor::new(Place::Input("media"), Rows::Tokens, h, Form::F32)], vec![self.x()]),
            Op::Norm { which, into } => {
                let rows = if which == NormKind::Final && into.is_planes() { Rows::Out } else { Rows::Tokens };
                sig(Class::RowReduce, vec![Tensor::buf(Buf::X, rows, h), self.norm_weight(which)], vec![Tensor::buf(into, rows, h)])
            }
            Op::NormAdd { which, from, into } => {
                sig(Class::RowReduce, vec![Tensor::buf(from, Rows::Tokens, h), self.norm_weight(which), Tensor::buf(into, Rows::Tokens, h)], vec![Tensor::buf(into, Rows::Tokens, h)])
            }
            Op::Clear { buf } => sig(Class::Elementwise, Vec::new(), vec![Tensor::buf(buf, Rows::Tokens, h)]),
            Op::Split { from, into } => sig(Class::Elementwise, vec![Tensor::buf(from, Rows::Tokens, h)], vec![Tensor::buf(into, Rows::Tokens, h)]),
            Op::QkNorm => sig(
                Class::RowReduce,
                vec![self.qkv(), Tensor::weight("self_attn.q_norm.weight", 1, spec.q_dim(), Form::F32), Tensor::weight("self_attn.k_norm.weight", 1, spec.kv_dim(), Form::F32)],
                vec![self.qkv()],
            ),
            Op::ScaledAdd { from } => sig(Class::Elementwise, vec![self.x(), Tensor::buf(from, Rows::Tokens, h)], vec![self.x()]),
            Op::LogitScale | Op::LogitSoftcap => {
                let logits = Tensor::buf(Buf::Logits, Rows::Out, spec.dims.vocab);
                sig(Class::Elementwise, vec![logits.clone()], vec![logits])
            }
            Op::Linear { weight, quant, input, output } => self.linear(weight, quant, input, output, layer),
            Op::Fused(f) => self.fused(&f.members, layer)?,
            Op::StepAttention => self.attention(layer, true, Tensor::buf(Buf::Attn, Rows::Tokens, spec.q_dim())),
            Op::GdnStep => {
                let mut s = self.gdn();
                if let Some(planes) = s.writes.iter_mut().find(|t| t.place == Place::Buf(Buf::GdnPlanes)) {
                    *planes = Tensor::buf(Buf::Gdn, Rows::Tokens, planes.cols);
                }
                s
            }
            Op::KvRope | Op::QkRope | Op::DecodeRope => {
                let (reads, writes) = self.rope(layer);
                sig(Class::Elementwise, reads, writes)
            }
            Op::Flash => self.attention(layer, false, Tensor::buf(Buf::AttnPlanes, Rows::Tokens, spec.q_dim())),
            Op::FlashLegacy => self.attention(layer, false, Tensor::buf(Buf::Attn, Rows::Tokens, spec.q_dim())),
            Op::DecodeAttention => self.attention(layer, true, Tensor::buf(Buf::AttnPlanes, Rows::Tokens, spec.q_dim())),
            Op::Kernel { node } => self.described(node, layer)?,
            Op::MixKernel { node } => self.mixed(node)?,
            Op::Gated { node, site } => self.gated_node(node, site)?,
            Op::Prelude { node } => self.prelude_node(node)?,
            Op::Swiglu => sig(Class::Elementwise, vec![Tensor::buf(Buf::GateUp, Rows::Tokens, 2 * spec.dims.intermediate)], vec![Tensor::buf(Buf::Act, Rows::Tokens, spec.dims.intermediate)]),
            Op::GdnDecode | Op::GdnVerify => self.gdn(),
            Op::GdnConv | Op::GdnQkNorm | Op::GdnGates | Op::GdnScan | Op::GdnGatedNorm => self.gdn_prefill(op),
            Op::MtpIn if spec.streamed_mtp() => {
                let width = spec.draft_width();
                sig(
                    Class::Gather,
                    vec![
                        tokens_in,
                        Tensor::new(Place::Input("hidden"), Rows::Tokens, width, Form::F32),
                        Tensor::new(Place::Weight("embed_tokens.weight".into()), Rows::Tokens, h, Form::Bf16),
                        Tensor::weight("mtp norms", 1, h + width, Form::F32),
                    ],
                    vec![Tensor::buf(Buf::FcPlanes, Rows::Tokens, h), Tensor::buf(Buf::DraftPlanes, Rows::Tokens, width)],
                )
            }
            Op::MtpGather if spec.streamed_mtp() => {
                let streams = Tensor::new(Place::Local("streams".into()), Rows::Tokens, spec.draft_width(), Form::F32);
                sig(Class::Gather, vec![streams.clone()], vec![streams])
            }
            Op::MtpIn => sig(
                Class::Gather,
                vec![
                    tokens_in,
                    Tensor::new(Place::Input("hidden"), Rows::Tokens, h, Form::F32),
                    Tensor::new(Place::Weight("embed_tokens.weight".into()), Rows::Tokens, h, Form::Bf16),
                    Tensor::weight("mtp norms", 2, h, Form::F32),
                ],
                vec![Tensor::buf(Buf::FcPlanes, Rows::Tokens, 2 * h)],
            ),
            Op::MtpGather => sig(Class::Gather, vec![self.x()], vec![Tensor::new(Place::Local("draft rows".into()), Rows::Tokens, h, Form::F32)]),
            Op::MtpNorm => sig(
                Class::RowReduce,
                vec![Tensor::new(Place::Local("draft rows".into()), Rows::Tokens, h, Form::F32), Tensor::weight("mtp norm", 1, h, Form::F32)],
                vec![Tensor::buf(Buf::XnPlanes, Rows::Tokens, h)],
            ),
            Op::MtpDraft => sig(Class::RowReduce, vec![Tensor::buf(Buf::MtpLogits, Rows::Tokens, spec.dims.vocab)], vec![Tensor::new(Place::Local("drafts".into()), Rows::Tokens, 1, Form::I32)]),
            Op::BlockIn => {
                let taps = spec.hyper.as_ref().map_or(1, |h| h.taps.len().max(1));
                let streams = spec.hyper.as_ref().map_or(1, |h| h.streams);
                sig(
                    Class::Gather,
                    vec![Tensor::new(Place::State("hyper tap".into()), Rows::Seqs, taps * h, Form::F32), Tensor::weight("main proj", h, taps * h, Form::Bf16)],
                    vec![Tensor::new(Place::Local("main rows".into()), Rows::Tokens, h, Form::F32), Tensor::new(Place::Local("streams".into()), Rows::Tokens, streams * h, Form::F32)],
                )
            }
            Op::BlockKv => sig(
                Class::Gemm,
                vec![Tensor::buf(Buf::Xn, Rows::Tokens, h), Tensor::weight("block kv", spec.attention.head_dim, h, Form::Bf16)],
                vec![Tensor::new(Place::Local("peers".into()), Rows::Tokens, spec.attention.head_dim, Form::F32)],
            ),
            Op::BlockQ => sig(
                Class::Gemm,
                vec![Tensor::buf(Buf::Xn, Rows::Tokens, h), Tensor::weight("block q", spec.q_dim(), h, Form::Bf16)],
                vec![Tensor::new(Place::Local("block q".into()), Rows::Tokens, spec.q_dim(), Form::F32)],
            ),
            Op::BlockHead => sig(
                Class::Gemm,
                vec![Tensor::new(Place::Local("streams".into()), Rows::Tokens, spec.draft_width(), Form::F32), Tensor::weight("lm head", spec.dims.vocab, h, Form::Bf16)],
                vec![Tensor::new(Place::Local("drafts".into()), Rows::Tokens, 1, Form::I32)],
            ),
            Op::BlockOut => sig(
                Class::Attention,
                vec![Tensor::new(Place::Local("block q".into()), Rows::Tokens, spec.q_dim(), Form::F32), Tensor::new(Place::Local("peers".into()), Rows::Tokens, spec.attention.head_dim, Form::F32)],
                vec![self.x()],
            ),
            Op::MoeRoute | Op::MoeExperts | Op::MoeCombine | Op::MoeCombineInto { .. } => self.moe(op, layer),
            Op::AllReduce => {
                let partial = Tensor::buf(Buf::Partial, Rows::Tokens, h);
                sig(Class::Elementwise, vec![partial.clone(), self.x()], vec![self.x(), partial])
            }
            Op::HyperExpand | Op::HyperPre { .. } | Op::HyperPost | Op::HyperMean | Op::HyperTap | Op::HyperHead => {
                let n = spec.hyper.as_ref().map_or(1, |hc| hc.streams);
                let streams = Tensor::buf(Buf::Streams, Rows::Tokens, n * h);
                let mix = Tensor::new(Place::Local("hyper weights".into()), Rows::Tokens, (2 + n) * n, Form::F32);
                let carried = spec.hyper.as_ref().is_some_and(|hc| hc.carry);
                let carry = Tensor::new(Place::Local("hyper carry".into()), Rows::Tokens, n, Form::F32);
                let with = |mut v: Vec<Tensor>| {
                    if carried {
                        v.push(carry.clone());
                    }
                    v
                };
                match *op {
                    Op::HyperExpand => sig(Class::Elementwise, vec![self.x()], with(vec![streams])),
                    Op::HyperPre { .. } => sig(Class::RowReduce, with(vec![streams, Tensor::weight("hyper fn", (2 + n) * n, n * h, Form::Bf16)]), with(vec![self.x(), mix])),
                    Op::HyperPost => sig(Class::Elementwise, vec![self.x(), mix, streams.clone()], vec![streams]),
                    Op::HyperMean => sig(Class::Elementwise, with(vec![streams]), vec![self.x()]),
                    Op::HyperTap => sig(Class::Elementwise, vec![streams], vec![Tensor::new(Place::State("hyper tap".into()), Rows::Seqs, 1, Form::F32)]),
                    _ => sig(Class::Elementwise, vec![streams], vec![self.x()]),
                }
            }
            Op::Dit(_) => bail!("{} is a denoiser op; sign it with denoiser::Signer", op.label()),
            Op::BlockRes { stage } => {
                use crate::plan::ResStage;
                let blocks = spec.block_residual.as_ref().map_or(1, |r| r.blocks(spec.layers.count));
                let prefix = Tensor::new(Place::Local("residual prefix".into()), Rows::Tokens, h, Form::F32);
                let stack = Tensor::new(Place::Local("residual stack".into()), Rows::Tokens, blocks * h, Form::F32);
                let score = Tensor::weight("block residual score", 1, h, Form::F32);
                match stage {
                    ResStage::Enter if layer == 0 => sig(Class::RowReduce, vec![self.x()], vec![prefix, stack, self.x()]),
                    ResStage::Enter => sig(Class::RowReduce, vec![self.x(), prefix.clone(), stack.clone(), score], vec![prefix, stack, self.x()]),
                    ResStage::Mixed => sig(Class::RowReduce, vec![self.x(), prefix.clone(), stack, score], vec![prefix, self.x()]),
                    ResStage::Tail => sig(Class::RowReduce, vec![prefix, stack, score], vec![self.x()]),
                    ResStage::Done => sig(Class::Elementwise, vec![self.x(), prefix.clone()], vec![prefix, self.x()]),
                }
            }
            Op::LatentNorm => {
                let w = spec.moe.as_ref().map_or(h, |m| m.width(h));
                sig(Class::RowReduce, vec![Tensor::buf(Buf::Latent, Rows::Tokens, w), Tensor::weight("latent norm", 1, w, Form::F32)], vec![Tensor::buf(Buf::LatentPlanes, Rows::Tokens, w)])
            }
            Op::PositionAdd => {
                let table = spec.dims.positions.clone().context("position_add needs [embedding] positions")?;
                sig(Class::Gather, vec![Tensor::new(Place::Input("positions"), Rows::Tokens, 1, Form::I32), Tensor::new(Place::Weight(table), Rows::Tokens, h, Form::F32), self.x()], vec![self.x()])
            }
            Op::CrossKv => {
                let c = spec.cross.as_ref().context("cross_kv needs a [cross] section")?;
                let s = self.linear(Weight::CrossKv, crate::plan::QuantSource::Attn, Buf::Xn, Buf::Qkv, layer);
                let source = Tensor::new(Place::Input("encoder states"), Rows::Fixed(c.rows), h, Form::F32);
                sig(Class::Gemm, std::iter::once(source).chain(s.reads.into_iter().skip(1)).collect(), vec![self.cross_state(c)?])
            }
            Op::CrossAttention { .. } => {
                let c = spec.cross.as_ref().context("cross attention needs a [cross] section")?;
                sig(Class::Attention, vec![Tensor::buf(Buf::Qkv, Rows::Tokens, spec.q_dim()), self.cross_state(c)?], vec![Tensor::buf(Buf::AttnPlanes, Rows::Tokens, spec.q_dim())])
            }
        })
    }

    fn cross_state(&self, c: &crate::spec::Cross) -> Result<Tensor> {
        let s = crate::state::named(self.spec, &c.state).with_context(|| format!("[cross] state {:?} is not a declared [[state]]", c.state))?;
        anyhow::ensure!(s.per == crate::state::Per::Sequence, "[cross] state {:?} must be per sequence", c.state);
        Ok(Tensor::new(Place::State(c.state.clone()), Rows::Seqs, s.elements(self.spec)?, Form::F32))
    }
}

pub struct Section<'p> {
    pub name: String,
    pub layer: usize,
    pub repeats: usize,
    pub ops: &'p [Op],
}

pub fn speech_signature(plan: &crate::speech::SpeechPlan, op: &crate::speech::SpeechOp) -> Signature {
    use crate::speech::SpeechOp as S;
    let m = &plan.mel;
    let (fr, freqs) = (m.frames, m.freqs());
    let local = |n: &str, rows: usize, cols: usize| Tensor::new(Place::Local(n.into()), Rows::Fixed(rows), cols, Form::F32);
    let weight = |n: String, rows: usize, cols: usize| Tensor::weight(n, rows, cols, Form::F32);
    let sig = |class, reads, writes| Signature { class, reads, writes };
    let first_conv = plan.ops.iter().position(|x| matches!(x, S::Conv { .. }));
    match op {
        S::Frames => sig(Class::Gather, vec![Tensor::new(Place::Input("pcm"), Rows::Fixed(1), m.samples, Form::F32)], vec![local("frames", fr, m.n_fft)]),
        S::Dft => sig(Class::Gemm, vec![local("frames", fr, m.n_fft), weight("dft table".into(), 2 * freqs, m.n_fft)], vec![local("spectrum", fr, 2 * freqs)]),
        S::Power => sig(Class::Elementwise, vec![local("spectrum", fr, 2 * freqs)], vec![local("power", fr, freqs)]),
        S::Bank => sig(Class::Gemm, vec![local("power", fr, freqs), weight("mel bank".into(), m.bins, freqs)], vec![local("mel", fr, m.bins)]),
        S::Log => sig(Class::Elementwise, vec![local("mel", fr, m.bins)], vec![local("mel", fr, m.bins)]),
        S::Max => sig(Class::GridReduce, vec![local("mel", fr, m.bins)], vec![local("mel max", 1, 1)]),
        S::Scale => sig(Class::Elementwise, vec![local("mel", fr, m.bins), local("mel max", 1, 1)], vec![local("mel", fr, m.bins)]),
        S::Conv { weight: w, cin, cout, k, t_in, t_out, .. } => {
            let input = if plan.ops.iter().position(|x| x == op) == first_conv { local("mel", *t_in, *cin) } else { local("stem", *t_in, *cin) };
            sig(Class::Gemm, vec![input, weight(format!("{}.{w}.weight", plan.root), *cout, cin * k), weight(format!("{}.{w}.bias", plan.root), 1, *cout)], vec![local("stem", *t_out, *cout)])
        }
        S::Gelu { rows, width } => sig(Class::Elementwise, vec![local("stem", *rows, *width)], vec![local("stem", *rows, *width)]),
    }
}

pub fn validate_speech(plan: &crate::speech::SpeechPlan) -> Result<()> {
    let mut defined: BTreeMap<Place, Tensor> = BTreeMap::new();
    for (i, op) in plan.ops.iter().enumerate() {
        let s = speech_signature(plan, op);
        for r in s.reads.iter().filter(|r| matches!(r.place, Place::Local(_))) {
            let w = defined.get(&r.place).with_context(|| format!("speech node {i} ({}) reads {} before any node writes it", op.label(), r.describe()))?;
            if (w.rows, w.cols) != (r.rows, r.cols) {
                bail!("speech node {i} ({}) reads {}, the last write was {}", op.label(), r.describe(), w.describe());
            }
        }
        for w in s.writes {
            defined.insert(w.place.clone(), w);
        }
    }
    let out = defined.get(&Place::Local("stem".into())).context("the speech plan never writes the stem")?;
    if (out.rows, out.cols) != (Rows::Fixed(plan.positions), plan.width) {
        bail!("the stem is {}, the encoder reads {} positions of {}", out.describe(), plan.positions, plan.width);
    }
    Ok(())
}

pub(crate) fn layers_using(spec: &Spec, layers: &[String], sparse: bool, tail: bool) -> Vec<usize> {
    (0..spec.layers.count)
        .filter(|&i| spec.shares_kv(i) == tail && layers.iter().any(|l| l == spec.block(i).name()) && spec.moe.as_ref().is_some_and(|m| m.is_sparse(i) && spec.has_mlp(i)) == sparse)
        .collect()
}

pub fn sections<'p>(spec: &Spec, plan: &'p Plan) -> Vec<Section<'p>> {
    let mut out = vec![Section { name: "head".into(), layer: 0, repeats: 1, ops: &plan.head }];
    for b in &plan.blocks {
        let used = layers_using(spec, &b.layers, b.sparse, b.tail);
        let Some(&first) = used.first() else { continue };
        let mut kinds: Vec<&str> = used.iter().map(|&i| spec.block(i).name()).collect();
        kinds.sort_unstable();
        kinds.dedup();
        let name = format!("layer {}{}{}", kinds.join("|"), if b.sparse { " moe" } else { "" }, if b.tail { " shared" } else { "" });
        out.push(Section { name, layer: first, repeats: used.len(), ops: &b.ops });
    }
    out.push(Section { name: "tail".into(), layer: spec.layers.count.saturating_sub(1), repeats: 1, ops: &plan.tail });
    out.push(Section { name: "mtp".into(), layer: spec.layers.count, repeats: 1, ops: &plan.mtp });
    out.push(Section { name: "mtp head".into(), layer: spec.layers.count, repeats: 1, ops: &plan.mtp_head });
    out
}

pub(crate) fn ranked(plan: &Plan) -> bool {
    let all = plan.head.iter().chain(plan.blocks.iter().flat_map(|b| &b.ops)).chain(&plan.tail).chain(&plan.mtp).chain(&plan.mtp_head);
    all.into_iter().any(|o| *o == Op::AllReduce || matches!(o, Op::Fused(f) if f.members.contains(&Op::AllReduce)))
}

fn rows_fit(read: Rows, written: Rows) -> bool {
    read == written || (read == Rows::Out && written == Rows::Tokens)
}

pub(crate) fn key(place: &Place) -> Place {
    match place {
        Place::Buf(Buf::XnPlanes) => Place::Buf(Buf::Xn),
        Place::Buf(Buf::AttnPlanes) => Place::Buf(Buf::Attn),
        Place::Buf(Buf::ActPlanes) => Place::Buf(Buf::Act),
        p => p.clone(),
    }
}

fn check(defined: &mut BTreeMap<Place, Tensor>, section: &str, index: usize, op: &Op, sig: &Signature) -> Result<()> {
    let at = || format!("{section} node {index} ({} {op:?})", op.label());
    for r in sig.reads.iter().filter(|r| matches!(r.place, Place::Buf(_) | Place::Local(_))) {
        let Some(w) = defined.get(&key(&r.place)) else { bail!("{}: reads {} before any node writes it", at(), r.describe()) };
        if w.form != r.form || w.layout != r.layout {
            bail!("{}: form mismatch, reads {} but it was written as {}", at(), r.describe(), w.describe());
        }
        if w.cols != r.cols || !rows_fit(r.rows, w.rows) {
            bail!("{}: shape mismatch, reads {} but it was written as {}", at(), r.describe(), w.describe());
        }
    }
    for w in &sig.writes {
        defined.insert(key(&w.place), w.clone());
    }
    Ok(())
}

pub fn validate_plan(plan: &Plan, spec: &Spec) -> Result<()> {
    let signer = Signer::new(spec)?.ranked(ranked(plan));
    validate_with(&signer, plan, spec)
}

pub fn validate_with(signer: &Signer, plan: &Plan, spec: &Spec) -> Result<()> {
    let mut entry: BTreeMap<Place, Tensor> = BTreeMap::new();
    entry.insert(Place::Buf(Buf::Partial), Tensor::buf(Buf::Partial, Rows::Tokens, spec.dims.hidden));
    if plan.head.is_empty() {
        entry.insert(Place::Buf(Buf::X), Tensor::buf(Buf::X, Rows::Tokens, spec.dims.hidden));
    }
    let walk = |defined: &mut BTreeMap<Place, Tensor>, name: &str, layer: usize, ops: &[Op]| -> Result<()> {
        for (i, op) in ops.iter().enumerate() {
            let sig = signer.signature(op, layer).map_err(|e| anyhow::anyhow!("{name} node {i} ({op:?}): {e:#}"))?;
            check(defined, name, i, op, &sig)?;
        }
        Ok(())
    };
    walk(&mut entry, "head", 0, &plan.head)?;
    let mut carried: BTreeMap<Place, Tensor> = BTreeMap::new();
    let mut last = entry.clone();
    for i in 0..spec.layers.count {
        let sparse = spec.moe.as_ref().is_some_and(|m| m.is_sparse(i) && spec.has_mlp(i));
        let block = spec.block(i);
        let mut defined = entry.clone();
        defined.extend(carried.clone());
        walk(&mut defined, &format!("layer {i} ({}{})", block.name(), if sparse { ", moe" } else { "" }), i, plan.layer_for(block, sparse, spec.shares_kv(i)))?;
        carried.extend(defined.iter().filter(|(p, _)| matches!(p, Place::Local(_))).map(|(p, t)| (p.clone(), t.clone())));
        last = defined;
    }
    walk(&mut last, "tail", spec.layers.count.saturating_sub(1), &plan.tail)?;
    let mut draft = entry;
    draft.remove(&Place::Buf(Buf::X));
    walk(&mut draft, "mtp", spec.layers.count, &plan.mtp)?;
    walk(&mut draft, "mtp head", spec.layers.count, &plan.mtp_head)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Declared {
    pub planes_as_rows: bool,
    pub shards: bool,
    pub no_media: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct Terms {
    origin: String,
    label: String,
    writes: Vec<Tensor>,
    accumulators: Vec<Tensor>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SectionContract {
    pub name: String,
    ops: Vec<Terms>,
    casts: Vec<(String, Tensor)>,
    chains: Vec<(Place, String, Vec<String>)>,
    boundary: Vec<(String, Tensor)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Contract {
    pub sections: Vec<SectionContract>,
}

const ALLREDUCE: &str = "allreduce";
const ZERO: &str = "zero";

fn origin(op: &Op) -> String {
    match *op {
        Op::Linear { weight, .. } => weight.name().into(),
        Op::Fused(f) => f.members.iter().find(|m| matches!(m, Op::Linear { .. })).or(f.members.first()).map(origin).unwrap_or_default(),
        Op::StepAttention => Op::DecodeAttention.label(),
        Op::GdnStep => Op::GdnDecode.label(),
        Op::AllReduce => ALLREDUCE.into(),
        ref o => o.label(),
    }
}

fn row_key(place: &Place) -> Place {
    match place {
        Place::Buf(b) => Place::Buf(match b {
            Buf::XnPlanes => Buf::Xn,
            Buf::AttnPlanes => Buf::Attn,
            Buf::ActPlanes => Buf::Act,
            Buf::GdnPlanes => Buf::Gdn,
            Buf::MixPlanes => Buf::Mix,
            Buf::LatentPlanes => Buf::Latent,
            b => *b,
        }),
        p => p.clone(),
    }
}

fn rounds(form: Form) -> bool {
    matches!(form, Form::Bf16 | Form::Planes | Form::Paged(_) | Form::Weight(_))
}

fn in_place(t: &Tensor) -> bool {
    matches!(t.place, Place::Buf(_) | Place::Local(_) | Place::State(_))
}

fn accumulates(k: &Place) -> bool {
    matches!(k, Place::Buf(Buf::X | Buf::Branch | Buf::Partial | Buf::Latent | Buf::Streams | Buf::Merged))
}

fn section_contract(signer: &Signer, name: String, layer: usize, ops: &[Op]) -> Result<SectionContract> {
    let mut out = SectionContract { name, ops: Vec::new(), casts: Vec::new(), chains: Vec::new(), boundary: Vec::new() };
    let mut written: Vec<Place> = Vec::new();
    let mut pending: Vec<String> = Vec::new();
    let mut live: BTreeMap<Place, (String, Tensor)> = BTreeMap::new();
    for op in ops {
        let sig = signer.signature(op, layer).with_context(|| format!("{} ({op:?})", op.label()))?;
        let o = origin(op);
        let label = op.label();
        for r in &sig.reads {
            let k = row_key(&r.place);
            let outside = matches!(r.place, Place::Input(_) | Place::Weight(_) | Place::Cache(_) | Place::State(_)) || (matches!(r.place, Place::Buf(b) if b != Buf::Partial) && !written.contains(&k));
            if outside && !out.boundary.iter().any(|(_, t)| row_key(&t.place) == k && t.form == r.form) {
                out.boundary.push((label.clone(), r.clone()));
            }
        }
        let mut accumulators = Vec::new();
        for w in &sig.writes {
            let k = row_key(&w.place);
            if rounds(w.form) {
                out.casts.push((label.clone(), w.clone()));
            }
            if matches!(w.place, Place::Buf(_) | Place::Cache(_) | Place::State(_)) {
                live.insert(k.clone(), (label.clone(), w.clone()));
            }
            if !written.contains(&k) {
                written.push(k.clone());
            }
            if !in_place(w) {
                continue;
            }
            let read = sig.reads.iter().any(|r| row_key(&r.place) == k);
            if !accumulates(&k) {
                if read {
                    accumulators.push(w.clone());
                }
                continue;
            }
            if o == ALLREDUCE {
                if k == Place::Buf(Buf::X) {
                    let chain = chain(&mut out.chains, &k, w);
                    if chain.last().is_some_and(|s| s == ZERO) {
                        chain.pop();
                    }
                    chain.append(&mut pending);
                }
                continue;
            }
            if k == Place::Buf(Buf::Partial) {
                pending.push(o.clone());
                if read {
                    accumulators.push(w.clone());
                }
                continue;
            }
            let chain = chain(&mut out.chains, &k, w);
            let fresh = chain.last().is_some_and(|s| s == ZERO);
            if read && fresh {
                *chain.last_mut().unwrap() = o.clone();
            } else if read {
                chain.push(o.clone());
                accumulators.push(w.clone());
            } else {
                chain.clear();
                chain.push(if matches!(op, Op::Clear { .. }) { ZERO.into() } else { o.clone() });
            }
        }
        out.ops.push(Terms { origin: o, label, writes: sig.writes, accumulators });
    }
    out.boundary.extend(live.into_values().filter(|(_, t)| matches!(t.place, Place::Buf(Buf::X | Buf::Logits | Buf::MtpLogits) | Place::Cache(_) | Place::State(_))));
    Ok(out)
}

fn chain<'c>(chains: &'c mut Vec<(Place, String, Vec<String>)>, k: &Place, w: &Tensor) -> &'c mut Vec<String> {
    let at = match chains.iter().position(|(p, _, _)| p == k) {
        Some(at) => at,
        None => {
            chains.push((k.clone(), w.describe().split(" [").next().unwrap_or_default().to_string(), Vec::new()));
            chains.len() - 1
        }
    };
    &mut chains[at].2
}

pub fn contract(signer: &Signer, spec: &Spec, plan: &Plan) -> Result<Contract> {
    let mut out = Vec::new();
    for s in sections(spec, plan) {
        out.push(section_contract(signer, s.name, s.layer, s.ops)?);
    }
    Ok(Contract { sections: out })
}

fn same_form(a: &Tensor, b: &Tensor, d: Declared) -> bool {
    a.form == b.form || (d.planes_as_rows && matches!((a.form, b.form), (Form::Planes, Form::F32) | (Form::F32, Form::Planes)))
}

fn same_place(a: &Tensor, b: &Tensor, d: Declared) -> bool {
    let (pa, pb) = (row_key(&a.place), row_key(&b.place));
    let x_or_partial = |p: &Place| matches!(p, Place::Buf(Buf::X | Buf::Partial));
    pa == pb || (d.shards && x_or_partial(&pa) && x_or_partial(&pb))
}

fn list(ts: &[Tensor]) -> String {
    if ts.is_empty() { "nothing".into() } else { ts.iter().map(Tensor::describe).collect::<Vec<_>>().join(", ") }
}

fn check_section(before: &SectionContract, after: &SectionContract, d: Declared) -> std::result::Result<(), (String, String)> {
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    for op in &after.ops {
        let n = seen.entry(op.origin.as_str()).or_insert(0);
        let model = before.ops.iter().filter(|b| b.origin == op.origin).nth(*n);
        *n += 1;
        for w in op.writes.iter().filter(|w| matches!(w.place, Place::Buf(_) | Place::Local(_))) {
            let declared: Vec<&Tensor> = before.ops.iter().flat_map(|b| &b.writes).filter(|b| row_key(&b.place) == row_key(&w.place)).collect();
            if let Some(first) = declared.first()
                && !declared.iter().any(|b| same_form(w, b, d))
            {
                return Err((op.label.clone(), format!("tensor dtype: writes {}, the model declares {}", w.describe(), first.describe())));
            }
        }
        if let Some(m) = model {
            let kept = |ts: &[Tensor]| -> Vec<Tensor> { ts.iter().filter(|t| !(d.shards && matches!(row_key(&t.place), Place::Buf(Buf::Partial | Buf::X)))).cloned().collect() };
            let (ma, oa) = (kept(&m.accumulators), kept(&op.accumulators));
            let same = ma.len() == oa.len() && ma.iter().zip(&oa).all(|(a, b)| same_place(a, b, d) && same_form(a, b, d));
            if !same {
                return Err((op.label.clone(), format!("accumulator: accumulates into {}, the model declares {}", list(&oa), list(&ma))));
            }
        }
    }
    let mut left: Vec<&(String, Tensor)> = after.casts.iter().collect();
    for (label, cast) in &before.casts {
        match left.iter().position(|(_, t)| row_key(&t.place) == row_key(&cast.place) && same_form(t, cast, d)) {
            Some(at) => {
                left.remove(at);
            }
            None if d.planes_as_rows && cast.form == Form::Planes => {}
            None => return Err((label.clone(), format!("cast: the model writes {}, the plan dropped it", cast.describe()))),
        }
    }
    if let Some((label, cast)) = left.into_iter().find(|(_, t)| !before.casts.iter().any(|(_, b)| row_key(&b.place) == row_key(&t.place) && b.form == t.form)) {
        return Err((label.clone(), format!("cast: writes {}, which the model does not declare", cast.describe())));
    }
    for (place, name, model) in &before.chains {
        let plan = after.chains.iter().find(|(p, _, _)| p == place).map_or(&[][..], |(_, _, c)| &c[..]);
        if model.len() <= 1 && plan.len() <= 1 {
            continue;
        }
        if plan != &model[..] {
            let at = model.iter().zip(plan).position(|(a, b)| a != b).unwrap_or(model.len().min(plan.len()));
            let op = plan.get(at).or(model.get(at)).cloned().unwrap_or_default();
            return Err((op, format!("reduction order into {name}: the model adds {}, the plan adds {}", model.join(", "), plan.join(", "))));
        }
    }
    for (label, t) in &after.boundary {
        if !before.boundary.iter().any(|(_, b)| same_place(t, b, d) && same_form(t, b, d)) {
            return Err((label.clone(), format!("boundary: touches {}, which the model does not", t.describe())));
        }
    }
    for (label, t) in &before.boundary {
        if d.no_media && t.place == Place::Input("media") {
            continue;
        }
        if !after.boundary.iter().any(|(_, b)| same_place(t, b, d) && same_form(t, b, d)) {
            return Err((label.clone(), format!("boundary: the model touches {}, the plan does not", t.describe())));
        }
    }
    Ok(())
}

pub fn check_contract(pass: &str, before: &Contract, after: &Contract, declared: Declared) -> Result<()> {
    if before.sections.len() != after.sections.len() {
        bail!("pass {pass}: the plan has {} sections, the model {}", after.sections.len(), before.sections.len());
    }
    for (b, a) in before.sections.iter().zip(&after.sections) {
        if let Err((op, what)) = check_section(b, a, declared) {
            bail!("pass {pass}: {}, op {op}: {what}", a.name);
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpCost {
    pub label: String,
    pub class: Class,
    pub read: u64,
    pub written: u64,
    pub launches: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SectionCost {
    pub name: String,
    pub repeats: usize,
    pub ops: Vec<OpCost>,
    pub read: u64,
    pub written: u64,
    pub launches: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlanReport {
    pub phase: Phase,
    pub count: Count,
    pub sections: Vec<SectionCost>,
}

fn linear_launches(spec: &Spec, weight: Weight, quant: crate::plan::QuantSource, layer: usize, tokens: usize, target: &kir::Target, listed: usize) -> usize {
    use crate::codegen::{BatchShape, GemmPath};
    let kind = weight_kind(spec, quant.resolve_for(spec, layer, weight));
    let Ok(choice) = crate::codegen::select(spec, target, weight.name(), tokens, kind) else { return listed };
    let s = crate::gemm::linear_shape(spec, weight.name());
    let unsplit = match choice.path {
        GemmPath::F8b | GemmPath::F4b => choice.kernel.as_ref().and_then(|k| k.batch_shape()).unwrap_or(BatchShape::for_tokens(tokens)).splits(target, s.n, s.k) == 1,
        GemmPath::F8s | GemmPath::F4s => choice.kernel.as_ref().and_then(|k| k.swap_shape()).is_some_and(|w| w.splits(target, s.n, s.k) == 1),
        GemmPath::Ggr => BatchShape::for_ggml(tokens).ggml_splits(target, s.n, s.k) == 1,
        _ => false,
    };
    if choice.reduce.is_some() && unsplit { listed - 1 } else { listed }
}

impl Signer<'_> {
    pub(crate) fn launches(&self, op: &Op, phase: Phase, layer: usize, count: &Count, target: &kir::Target) -> usize {
        let spec = self.spec;
        let tokens = if matches!(op, Op::Linear { weight: Weight::LmHead, .. }) { count.out } else { count.tokens };
        let listed = op.kernels(spec, layer, tokens, target).len();
        match *op {
            Op::Linear { weight, quant, .. } => linear_launches(spec, weight, quant, layer, tokens, target, listed),
            Op::Kernel { node } => {
                let tiled = self.described.get(node as usize).and_then(Option::as_ref).is_some_and(|k| k.tile_scan()) && crate::codegen::described_tiles(&spec.attention.node[node as usize]);
                if tiled && phase != Phase::Prefill { 2 } else { listed }
            }
            Op::MixKernel { node } => {
                let rows_per_seq = count.tokens / count.seqs.max(1);
                let chunked = spec.runtime.chunked_scan && self.mixer.get(node as usize).and_then(|k| k.chunk_form()).is_some_and(|f| rows_per_seq >= f.min_rows as usize);
                if chunked { 3 } else { listed }
            }
            Op::MoeRoute if spec.moe.as_ref().is_some_and(|m| m.input_scaled) => listed + 1,
            _ => listed,
        }
    }
}

pub fn plan_report(spec: &Spec, phase: Phase, count: Count, target: &kir::Target) -> Result<PlanReport> {
    report_of(spec, &Plan::build(spec, phase, true), count, target)
}

pub fn compiled_report(spec: &Spec, plan: &Plan, count: Count, target: &kir::Target) -> Result<PlanReport> {
    report_of(spec, plan, count, target)
}

fn report_of(spec: &Spec, plan: &Plan, count: Count, target: &kir::Target) -> Result<PlanReport> {
    let phase = plan.phase;
    let signer = Signer::new(spec)?.ranked(ranked(plan));
    let mut sections = Vec::new();
    for s in sections_of(spec, plan) {
        let mut ops = Vec::new();
        for op in s.ops {
            let sig = signer.signature(op, s.layer)?;
            let read = sig.reads.iter().map(|t| t.bytes(&count)).sum();
            let written = sig.writes.iter().map(|t| t.bytes(&count)).sum();
            ops.push(OpCost { label: op.label(), class: sig.class, read, written, launches: signer.launches(op, phase, s.layer, &count, target) });
        }
        let (read, written, launches) = ops.iter().fold((0, 0, 0), |a, o| (a.0 + o.read, a.1 + o.written, a.2 + o.launches));
        sections.push(SectionCost { name: s.name, repeats: s.repeats, ops, read, written, launches });
    }
    Ok(PlanReport { phase, count, sections })
}

fn sections_of<'p>(spec: &Spec, plan: &'p Plan) -> Vec<Section<'p>> {
    sections(spec, plan).into_iter().filter(|s| !s.ops.is_empty()).collect()
}

impl PlanReport {
    pub fn section(&self, name: &str) -> Option<&SectionCost> {
        self.sections.iter().find(|s| s.name == name)
    }

    pub fn total(&self) -> (u64, u64, usize) {
        self.sections.iter().fold((0, 0, 0), |a, s| (a.0 + s.read * s.repeats as u64, a.1 + s.written * s.repeats as u64, a.2 + s.launches * s.repeats))
    }

    pub fn render(&self) -> String {
        let c = &self.count;
        let mut out = format!("plan {:?} tokens {} context {}\n", self.phase, c.tokens, c.context);
        for s in &self.sections {
            out.push_str(&format!("\n== {} (x{})\n", s.name, s.repeats));
            for (i, o) in s.ops.iter().enumerate() {
                out.push_str(&format!("{i:>3} {:<28} {:<11} read {:>12} write {:>12} launches {}\n", o.label, format!("{:?}", o.class), o.read, o.written, o.launches));
            }
            out.push_str(&format!("    {:<28} {:<11} read {:>12} write {:>12} launches {}\n", "total", "", s.read, s.written, s.launches));
        }
        let (read, written, launches) = self.total();
        out.push_str(&format!("\nstep total read {read} write {written} launches {launches}\n"));
        out
    }
}
