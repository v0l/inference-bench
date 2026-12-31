use super::{BatchBuffers, DeviceAttn, DeviceLayer, DeviceMatrix, DeviceMixer, GemmOut, Planes, Runtime, grid};
use crate::executor::PlanBackend;
use crate::graph::Bind;
use crate::plan::{Buf, NormKind, Op, Phase, Plan, Weight};
use crate::spec::{Block, Spec};
use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{CudaSlice, LaunchConfig};
use std::ops::Range;

const HOT_REPIN_EVERY: u64 = 64;

pub(super) struct Plans {
    pub prefill: Plan,
    pub decode: Plan,
    pub verify: Plan,
    pub single: std::result::Result<Plan, String>,
}

impl Plans {
    pub fn compile(spec: &Spec, tensor_core: bool, target: &kir::Target, opts: &crate::compile::Options, role: super::StageRole) -> Result<Self> {
        let build = |phase| -> Result<Plan> { Ok(Self::staged(crate::compile::compile(spec, Plan::build(spec, phase, tensor_core), target, opts)?, role)) };
        let single = crate::compile::single(spec, target, opts.context).map(|p| Self::staged(p, role)).map_err(|e| format!("{e:#}"));
        Ok(Plans { prefill: build(Phase::Prefill)?, decode: build(Phase::Decode)?, verify: build(Phase::Verify)?, single })
    }

    fn staged(mut plan: Plan, role: super::StageRole) -> Plan {
        if !role.first {
            plan.head.clear();
        }
        if !role.last {
            plan.tail.clear();
        }
        plan
    }
}

pub(super) struct Run<'a> {
    pub n: usize,
    pub tokens: &'a CudaSlice<i32>,
    pub logits: &'a CudaSlice<f32>,
    pub rows: Range<usize>,
    pub bb: Option<&'a BatchBuffers>,
    pub start: Option<usize>,
    pub qlen: usize,
    pub windows: Option<&'a [usize]>,
    pub mtp: Option<super::mtp::MtpArgs<'a>>,
}

pub(super) struct PreludeGeom<'a> {
    pub first_row: usize,
    pub seqs: usize,
    pub rows_per_seq: usize,
    pub slot_base: i32,
    pub slot_step: i32,
    pub slots: cudarc::driver::CudaView<'a, i32>,
}

pub(super) struct PreludeBufs<'a> {
    pub tokens: cudarc::driver::CudaView<'a, i32>,
    pub scratch: &'a std::collections::BTreeMap<String, CudaSlice<f32>>,
    pub ints: &'a std::collections::BTreeMap<String, CudaSlice<i32>>,
}

impl PlanBackend<Run<'_>> for Runtime {
    fn layers(&self) -> usize {
        self.layers.len()
    }

    fn block(&self, layer: usize) -> Block {
        self.spec.block(layer)
    }

    fn sparse(&self, layer: usize) -> bool {
        self.layers[layer].moe.is_some()
    }

    fn tail(&self, layer: usize) -> bool {
        self.spec.shares_kv(layer)
    }

    fn run_op(&self, op: &Op, layer: Option<usize>, run: &Run<'_>) -> Result<()> {
        self.run_one(op, layer.map(|i| &self.layers[i]), run)
    }

    fn enter_layer(&self, layer: usize) -> Result<()> {
        if let Some(hb) = &self.gated
            && let Some(t) = hb.trace.lock().unwrap().as_ref()
            && let Some(delta) = t.inject.get(&layer)
        {
            let mut b = self.launcher(self.kernel("residual_add"));
            let hidden = self.spec.dims.hidden;
            b.arg(&hb.streams).arg(delta).arg(&hb.streams);
            let config = LaunchConfig { grid_dim: (grid(hidden, 256), (delta.len() / hidden) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(config) }?;
        }
        match &self.streamer {
            Some(s) => s.enter(layer, &self.stream),
            None => Ok(()),
        }
    }

    fn leave_layer(&self, layer: usize) -> Result<()> {
        Runtime::leave_layer(self, layer)
    }
}

impl Runtime {
    pub(super) fn run_one(&self, op: &Op, layer: Option<&DeviceLayer>, run: &Run) -> Result<()> {
        let n = run.n;
        match *op {
            Op::Embed => self.embed_rows(run),
            Op::Splice => match run.start {
                Some(start) => self.splice_media(self.seq as usize, start, run.n, 0),
                None => Ok(()),
            },
            Op::Norm { which, into } => self.norm_op(which, into, layer, run),
            Op::NormAdd { which, from, into } => self.norm_add_op(which, from, into, layer, run),
            Op::Clear { buf } => self.clear_op(buf, run),
            Op::LogitSoftcap => self.softcap_op(run, "logit_softcap"),
            Op::LogitScale => self.softcap_op(run, "logit_scale"),
            Op::Split { from, into } if layer.is_none() && self.gated.is_some() => self.split_rows_op(from, into, run),
            Op::Split { from, into } => self.split_op(from, into, run),
            Op::QkNorm => self.qk_norm_op(self.attn_of(layer), run.n),
            Op::ScaledAdd { from } => self.scaled_add_op(from, run),
            Op::Linear { weight, input, output, .. } => self.linear_op(weight, input, output, layer, run),
            Op::KvRope => self.attn_rope_rows(self.attn_of(layer), n, 0),
            Op::QkRope => self.qk_rope_legacy(self.attn_of(layer), n),
            Op::Flash => self.attn_flash_rows(self.attn_of(layer), n, 0),
            Op::FlashLegacy => self.flash_legacy(self.attn_of(layer), n),
            Op::DecodeAttention => self.attn_decode_rows(self.attn_of(layer), run.bb.expect("decode runs carry batch buffers"), n, run.qlen),
            Op::DecodeRope => self.decode_rope_rows(self.attn_of(layer), run.bb.expect("decode runs carry batch buffers"), n),
            Op::Kernel { node } if !self.spec.layer_on(self.spec.attention.node[node as usize].on.as_deref(), layer.and_then(|l| self.attn_layer(l))) => Ok(()),
            Op::Kernel { node } => self.kernel_op(node, self.attn_of(layer), run),
            Op::MixKernel { node } => self.mix_kernel_op(node, layer.expect("mixer ops run inside a layer"), run),
            Op::Gated { node, site } => self.gated_op(node, site, layer, run),
            Op::Prelude { node } => self.prelude_op(node, layer, run),
            Op::Swiglu => self.swiglu_legacy(n),
            Op::GdnConv | Op::GdnQkNorm | Op::GdnGates | Op::GdnScan | Op::GdnGatedNorm => self.gdn_prefill_op(*op, self.gdn_of(layer), n, 0),
            Op::GdnDecode => self.gdn_decode_rows(self.gdn_of(layer), &run.bb.expect("decode runs carry batch buffers").slots, n),
            Op::GdnVerify => self.gdn_verify_op(self.gdn_of(layer), run),
            Op::MtpIn | Op::MtpGather | Op::MtpNorm | Op::MtpDraft => self.mtp_op(op, run),
            Op::BlockIn | Op::BlockKv | Op::BlockQ | Op::BlockOut | Op::BlockHead => bail!("{} runs in the block drafter", op.label()),
            Op::MoeRoute => self.moe_route(layer.expect("moe runs inside a layer"), &self.pre.x, run.tokens, n),
            Op::MoeExperts => self.moe_experts(layer.expect("moe runs inside a layer"), n),
            Op::MoeCombine => self.moe_combine(if self.comm.is_some() { &self.partial } else { &self.pre.x }, n),
            Op::MoeCombineInto { into } => self.moe_combine(self.f32_buf(into, run), n),
            Op::AllReduce => self.allreduce_op(n),
            Op::Fused(f) if f.members.first() == Some(&Op::AllReduce) => self.allreduce_norm_op(f.norm().context("a fused allreduce runs with its norm")?, layer, n),
            Op::Fused(f) if matches!(f.members.first(), Some(Op::GdnConv | Op::GdnGatedNorm)) => self.gdn_joined_op(f, layer, run),
            Op::Fused(_) | Op::StepAttention | Op::GdnStep => unreachable!("{} runs on the single row plan", op.label()),
            Op::HyperExpand | Op::HyperPre { .. } | Op::HyperPost | Op::HyperMean | Op::HyperTap | Op::HyperHead => self.hyper_op(op, layer, n, run),
            Op::PerLayer { node, stage } => self.per_layer_op(node, stage, layer, run),
            Op::Input { node } => self.input_op(node, run),
            Op::Dit(_) => anyhow::bail!("{} runs in the denoiser, not the token runtime", op.label()),
            Op::BlockRes { stage } => self.block_res_op(stage, layer, run),
            Op::LatentNorm => self.latent_norm_op(layer, run),
            Op::PositionAdd | Op::CrossKv | Op::CrossAttention { .. } => bail!("{} runs in the speech decoder runner, not the token runtime", op.label()),
        }
    }

    fn input_op(&self, node: u8, run: &Run) -> Result<()> {
        let ib = self.inputs.as_ref().context("the spec has no [inputs]")?;
        let p = self.spec.inputs.as_ref().expect("input buffers need [inputs]");
        let launch = &ib.launch[node as usize];
        let spec_node = &p.node[node as usize];
        let numbers: Vec<(i32, f32)> = launch
            .params
            .iter()
            .map(|q| match spec_node.bind.get(q.name) {
                Some(Bind::Number(v)) => (*v as i32, *v as f32),
                _ => (0, 0.0),
            })
            .collect();
        let mut b = self.launcher(self.kernel(launch.name));
        for (i, param) in launch.params.iter().enumerate() {
            match spec_node.bind.get(param.name) {
                Some(Bind::Weight { weight, .. }) => b.arg(ib.weights.get(weight).with_context(|| format!("no input weight {weight}"))?),
                Some(Bind::Buffer { buffer }) if buffer == "x" => b.arg(&self.pre.x),
                Some(Bind::Buffer { buffer }) if buffer == "tokens" => b.arg(run.tokens),
                Some(Bind::Buffer { buffer }) => b.arg(ib.streams.get(buffer).or_else(|| ib.scratch.get(buffer)).with_context(|| format!("no input buffer {buffer:?}"))?),
                Some(Bind::Number(_)) if param.ty == kir::Scalar::F32 => b.arg(&numbers[i].1),
                Some(Bind::Number(_)) => b.arg(&numbers[i].0),
                _ => bail!("param {:?} of {} is not bound to a buffer, weight or number", param.name, launch.name),
            };
        }
        let dim = |symbol: &String| -> Result<u32> {
            Ok(match symbol.as_str() {
                "rows" => run.n as u32,
                other => crate::state::dim_with(&self.spec, other, &[("warps", (launch.threads / 32).max(1) as usize)])? as u32,
            })
        };
        let dims = spec_node.grid.iter().map(dim).collect::<Result<Vec<_>>>()?;
        let config = LaunchConfig { grid_dim: (dims[0], dims.get(1).copied().unwrap_or(1), dims.get(2).copied().unwrap_or(1)), block_dim: (launch.threads, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn per_layer_op(&self, node: u8, stage: u8, layer: Option<&DeviceLayer>, run: &Run) -> Result<()> {
        let pb = self.ple.as_ref().context("the spec has no [per_layer]")?;
        let p = self.spec.per_layer().expect("per layer buffers need a [per_layer]");
        let launch = &pb.launch[node as usize];
        let spec_node = &p.node[node as usize];
        let head = stage == crate::plan::PLE_HEAD;
        let weights = if head { &pb.head } else { &layer.expect("a per layer node runs inside a layer").ple };
        let at: i32 = if head { 0 } else { layer.expect("a per layer node runs inside a layer").ple_at };
        let numbers: Vec<i32> = launch
            .params
            .iter()
            .map(|p| match spec_node.bind.get(p.name) {
                Some(Bind::Number(v)) => *v as i32,
                _ => 0,
            })
            .collect();
        let mut b = self.launcher(self.kernel(launch.name));
        for (i, param) in launch.params.iter().enumerate() {
            match spec_node.bind.get(param.name) {
                Some(Bind::Weight { weight, .. }) => {
                    b.arg(weights.get(weight).with_context(|| format!("no per layer weight {weight}"))?);
                }
                Some(Bind::Buffer { buffer }) if buffer == "x" => {
                    b.arg(&self.pre.x);
                }
                Some(Bind::Buffer { buffer }) if buffer == "tokens" => {
                    b.arg(run.tokens);
                }
                Some(Bind::Buffer { buffer }) if buffer == "streams" => {
                    b.arg(&self.gated.as_ref().context("a per layer node binds streams, which needs a [gated_residual]")?.streams);
                }
                Some(Bind::Buffer { buffer }) => {
                    b.arg(pb.scratch.get(buffer).with_context(|| format!("no per layer scratch {buffer:?}"))?);
                }
                Some(Bind::Name(n)) if n == "layer" => {
                    b.arg(&at);
                }
                Some(Bind::Number(_)) => {
                    b.arg(&numbers[i]);
                }
                _ => bail!("param {:?} of {} is not bound to a buffer, weight or number", param.name, launch.name),
            }
        }
        let dim = |symbol: &String| -> Result<u32> {
            Ok(match symbol.as_str() {
                "rows" => run.n as u32,
                other => crate::state::dim_with(&self.spec, other, &[("warps", (launch.threads / 32).max(1) as usize)])? as u32,
            })
        };
        let dims = spec_node.grid.iter().map(dim).collect::<Result<Vec<_>>>()?;
        let config = LaunchConfig { grid_dim: (dims[0], dims.get(1).copied().unwrap_or(1), dims.get(2).copied().unwrap_or(1)), block_dim: (launch.threads, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn hyper_tap(&self, layer: Option<&DeviceLayer>, n: usize, run: &Run) -> Result<()> {
        let h = self.spec.hyper.as_ref().context("hyper_tap needs [hyper]")?;
        let at = layer.context("hyper tap runs inside a layer")?.ple_at;
        let tap = h.taps.iter().position(|&t| t as i32 == at).map_or(-1, |p| p as i32);
        let (slots, pos, pos_step, row_step, base) = match run.bb {
            Some(bb) => (&bb.slots, &bb.pos, 1i32, 0i32, 0i32),
            None => (&self.buf.zero_slots, &self.buf.pos, 0, 1, self.seq),
        };
        let mut b = self.launcher(self.kernel("hyper_tap"));
        b.arg(&self.pre.streams).arg(&self.tap).arg(pos).arg(&tap).arg(&pos_step).arg(&row_step).arg(slots).arg(&base);
        unsafe { b.launch(LaunchConfig { grid_dim: (1, n as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }

    pub(super) fn hyper_op(&self, op: &Op, layer: Option<&DeviceLayer>, n: usize, run: &Run) -> Result<()> {
        if *op == Op::HyperTap {
            return self.hyper_tap(layer, n, run);
        }
        let carry = self.spec.hyper.as_ref().is_some_and(|h| h.carry);
        let (name, threads) = match (*op, carry) {
            (Op::HyperExpand, false) => ("hyper_expand", 128),
            (Op::HyperExpand, true) => ("hyper_carry_expand", 128),
            (Op::HyperPre { .. }, false) => ("hyper_pre", 256),
            (Op::HyperPre { .. }, true) => ("hyper_carry_pre", 256),
            (Op::HyperPost, _) => ("hyper_post", 128),
            (Op::HyperHead, _) => ("hyper_head", 256),
            (_, false) => ("hyper_mean", 128),
            (_, true) => ("hyper_carry_mean", 128),
        };
        let mut b = self.launcher(self.kernel(name));
        match *op {
            Op::HyperExpand => b.arg(&self.pre.x).arg(&self.pre.streams),
            Op::HyperPre { site } => {
                let w = &layer.context("hyper pre runs inside a layer")?.hyper;
                let at = 3 * site as usize;
                ensure!(w.len() >= at + 3, "the layer has no hyper weights for site {site}");
                b.arg(&self.pre.streams).arg(&w[at]).arg(&w[at + 1]).arg(&w[at + 2]).arg(&self.pre.x).arg(&self.pre.hyper_mix)
            }
            Op::HyperPost => b.arg(&self.pre.x).arg(&self.pre.hyper_mix).arg(&self.pre.streams),
            Op::HyperHead => {
                let w = |n: &str| self.hyper_head.get(n).with_context(|| format!("no hyper head weight {n}"));
                b.arg(&self.pre.streams).arg(w("hc_head_fn")?).arg(w("hc_head_base")?).arg(w("hc_head_scale")?).arg(&self.pre.x)
            }
            _ => b.arg(&self.pre.streams).arg(&self.pre.x),
        };
        if carry && !matches!(op, Op::HyperPost | Op::HyperHead) {
            b.arg(&self.pre.hyper_carry);
        }
        let blocks = match *op {
            Op::HyperPre { .. } | Op::HyperHead => {
                b.arg(&self.pre.hyper_part).arg(&self.pre.hyper_count);
                kir::rows::hyper_splits(&self.target, (self.spec.hyper.as_ref().map_or(1, |h| h.streams) * self.spec.dims.hidden) as u32)
            }
            Op::HyperPost => kir::rows::hyper_splits(&self.target, self.spec.dims.hidden as u32),
            _ => 1,
        };
        unsafe { b.launch(LaunchConfig { grid_dim: (blocks, n as u32, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }

    fn kernel_op(&self, node: u8, l: &DeviceAttn, run: &Run) -> Result<()> {
        let launch = self.described.get(node as usize).and_then(Option::as_ref).context("attention node has no described kernel")?;
        let spec_node = &self.spec.attention.node[node as usize];
        let (table, slots, pos, pos_step, row_step) = match run.bb {
            Some(bb) => (self.buf.block_table.as_view(), &bb.slots, &bb.pos, 1i32, 0i32),
            None => (self.slot_table(self.seq as usize), &self.buf.zero_slots, &self.buf.pos, 0, 1),
        };
        let numbers = |bind: &Bind| -> Result<f64> {
            Ok(match bind {
                Bind::Number(v) => *v,
                Bind::Name(n) => match n.as_str() {
                    "window" => l.window as f64,
                    "nope" => f64::from(u8::from(l.nope)),
                    "kind_layer" => f64::from(l.kind_kv),
                    slot if slot.contains('@') => self.spec.state_slot(slot, l.layer)? as f64,
                    other => match self.spec.layer_value(other, l.layer) {
                        Some(v) => v,
                        None => *self
                            .spec
                            .attention
                            .params
                            .get(other)
                            .with_context(|| format!("{other:?} is not window, nope, kind_layer, a state@value slot, a layer value or an [attention.params] entry"))?,
                    },
                },
                Bind::Weight { .. } | Bind::Buffer { .. } | Bind::State { .. } => bail!("a weight, buffer or state binding is not a number"),
            })
        };
        let mut ints = vec![0i32; launch.params.len()];
        let mut floats = vec![0f32; launch.params.len()];
        for (i, p) in launch.params.iter().enumerate().filter(|(_, p)| p.role == kir::Role::Value) {
            let v = match p.name {
                "layer" => match spec_node.bind.get("layer") {
                    Some(b) => numbers(b)?,
                    None => f64::from(l.kv),
                },
                "pages" => self.pages as f64,
                "pos_step" => f64::from(pos_step),
                "row_step" => f64::from(row_step),
                kir::scan::SLOT_BASE => f64::from(if run.bb.is_some() { 0 } else { self.seq }),
                name => numbers(spec_node.bind.get(name).with_context(|| format!("param {name:?} is not bound"))?)?,
            };
            ints[i] = v as i32;
            floats[i] = v as f32;
        }
        let a = &self.spec.attention;
        let tiled = launch.tile && !self.scan_tile_off.load(std::sync::atomic::Ordering::Relaxed) && crate::codegen::described_tiles(spec_node);
        let tile_name = tiled.then(|| format!("{}{}", launch.name, if run.bb.is_none() { "_mma" } else { "_mma_dec" }));
        let which = match (tiled, run.bb.is_none()) {
            (true, true) => 0,
            (true, false) => 1,
            _ => 2,
        };
        self.scan_launches[which].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let build = |name: &str| {
            let mut b = self.launcher(self.kernel(name));
            for (i, p) in launch.params.iter().enumerate() {
                match (p.role, p.name) {
                    (kir::Role::Value, _) => match p.ty {
                        kir::Scalar::F32 => b.arg(&floats[i]),
                        _ => b.arg(&ints[i]),
                    },
                    (kir::Role::Weight, name) => match spec_node.bind.get(name) {
                        Some(Bind::Weight { weight, .. }) => match l.packed.get(weight) {
                            Some(blocks) => b.arg(blocks),
                            None => b.arg(l.extra.get(weight).with_context(|| format!("layer has no {weight} tensor"))?),
                        },
                        _ => bail!("param {name:?} is not bound to a weight"),
                    },
                    (_, name) if spec_node.bind.contains_key(name) => match &spec_node.bind[name] {
                        Bind::Buffer { buffer } => match buffer.as_str() {
                            "qkv" => b.arg(&self.pre.qkv),
                            "attn" => b.arg(&self.pre.attn),
                            other => match self.int_scratch.get(other) {
                                Some(ints) => b.arg(ints),
                                None => b.arg(self.scratch.get(other).with_context(|| format!("no scratch buffer {other:?}"))?),
                            },
                        },
                        Bind::State { state } if self.windows.iter().any(|s| s.name == *state) => {
                            b.arg(&self.windows.iter().find(|s| s.name == *state).with_context(|| format!("no per sequence state {state:?}"))?.slice)
                        }
                        Bind::State { state } => {
                            let at = crate::state::positional(&self.spec).position(|s| s.name == *state).with_context(|| format!("no per token state {state:?}"))?;
                            b.arg(&self.buf.caches[at])
                        }
                        _ => bail!("param {name:?} of {} is bound to a number", launch.name),
                    },
                    (_, "qkv") => b.arg(&self.pre.qkv),
                    (_, "k_cache") => b.arg(self.buf.k_cache()),
                    (_, "v_cache") => b.arg(self.buf.v_cache()),
                    (_, "block_table") => b.arg(&table),
                    (_, "pos") => b.arg(pos),
                    (_, "slots") => b.arg(slots),
                    (_, "out_hi") => b.arg(&self.pre.attn_planes.hi),
                    (_, "out_lo") => b.arg(&self.pre.attn_planes.lo),
                    (_, kir::rows::RowBody::SPLIT_SCRATCH) => b.arg(&self.split_scratch.scores),
                    (_, name) => bail!("kernel {} has an unknown buffer param {name:?}", launch.name),
                };
            }
            Ok::<_, anyhow::Error>(b)
        };
        let mut b = build(tile_name.as_deref().unwrap_or(launch.name))?;
        if tiled {
            let rows = crate::codegen::flash_rows(a.head_dim, self.kv_planes);
            let tokens = run.n as i32;
            let splits = crate::codegen::decode_splits(self.max_ctx) as i32;
            let config = if let Some(bb) = run.bb {
                b.arg(&bb.part_acc).arg(&bb.part_ml).arg(&splits);
                LaunchConfig { grid_dim: (a.kv_heads as u32, run.n as u32, splits as u32), block_dim: (128, 1, 1), shared_mem_bytes: self.smem["flash_mma"] }
            } else {
                b.arg(&tokens);
                LaunchConfig { grid_dim: (grid(run.n, rows), a.heads as u32, 1), block_dim: (rows as u32 * 2, 1, 1), shared_mem_bytes: self.smem["flash_mma"] }
            };
            unsafe { b.launch(config) }?;
            if let Some(bb) = run.bb {
                let mut c = self.launcher(self.kernel("batch_decode_combine"));
                c.arg(&bb.part_acc).arg(&bb.part_ml).arg(&self.pre.qkv).arg(&bb.pos).arg(&1i32).arg(&splits).arg(&self.pre.attn_planes.hi).arg(&self.pre.attn_planes.lo);
                unsafe { c.launch(super::combine_config(&self.spec, run.n)) }?;
            }
            return Ok(());
        }
        let split = launch.split.as_ref().filter(|_| run.n <= self.split_scratch.rows);
        let dim = |symbol: &String| -> Result<u32> {
            let a = &self.spec.attention;
            Ok(match symbol.as_str() {
                "heads" => a.heads as u32,
                "kv_heads" => a.kv_heads as u32,
                "rows" => run.n as u32,
                crate::spec::SPLITS_SYMBOL => split.map_or(1, |s| s.splits),
                other => crate::state::dim_with(&self.spec, other, &[("warps", (launch.threads / 32).max(1) as usize)])? as u32,
            })
        };
        let dims = spec_node.grid.iter().map(dim).collect::<Result<Vec<_>>>()?;
        let config = LaunchConfig { grid_dim: (dims[0], dims.get(1).copied().unwrap_or(1), dims.get(2).copied().unwrap_or(1)), block_dim: (launch.threads, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        if let Some(s) = split.filter(|_| spec_node.grid.iter().any(|g| g == crate::spec::SPLITS_SYMBOL)) {
            let mut m = build(&s.merge)?;
            let config = LaunchConfig { grid_dim: (1, dims.get(1).copied().unwrap_or(1), dims.get(2).copied().unwrap_or(1)), block_dim: (launch.threads, 1, 1), shared_mem_bytes: 0 };
            unsafe { m.launch(config) }?;
            self.split_scratch.launches.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }

    fn mix_kernel_op(&self, node: u8, layer: &DeviceLayer, run: &Run) -> Result<()> {
        let DeviceMixer::Described(d) = &layer.mixer else { unreachable!("mixer op on a layer without a described mixer") };
        let mb = self.mixer.as_ref().expect("a described mixer has buffers");
        let m = self.spec.mixer.as_ref().expect("a described mixer has a spec");
        let launch = &self.mixer_launch[node as usize];
        let spec_node = &m.node[node as usize];
        let (seqs, rows_per_seq, slot_base, slot_step, slots) = match run.bb {
            Some(bb) if run.n > 0 => (run.n / run.qlen.max(1), run.qlen.max(1), 0, 1, &bb.slots),
            _ => (1, run.n, self.seq, 0, &self.buf.zero_slots),
        };
        let number = |b: &Bind| -> Result<f64> {
            Ok(match b {
                Bind::Number(v) => *v,
                Bind::Name(n) => *m.params.get(n).with_context(|| format!("{n:?} is not a [mixer.params] entry"))?,
                _ => bail!("a weight, buffer or state binding is not a number"),
            })
        };
        let mut ints = vec![0i32; launch.params.len()];
        let mut floats = vec![0f32; launch.params.len()];
        for (i, p) in launch.params.iter().enumerate().filter(|(_, p)| p.role == kir::Role::Value) {
            let v = match p.name {
                "layer" => f64::from(d.slot),
                "slot_base" => f64::from(slot_base),
                "slot_step" => f64::from(slot_step),
                "rows_per_seq" => rows_per_seq as f64,
                name => number(spec_node.bind.get(name).with_context(|| format!("param {name:?} is not bound"))?)?,
            };
            ints[i] = v as i32;
            floats[i] = v as f32;
        }
        let launch_one = |name: &str, config: LaunchConfig, chunked: bool| -> Result<()> {
            let mut b = self.launcher(self.kernel(name));
            for (i, p) in launch.params.iter().enumerate() {
                match (p.role, p.name) {
                    (kir::Role::Value, _) => match p.ty {
                        kir::Scalar::F32 => b.arg(&floats[i]),
                        _ => b.arg(&ints[i]),
                    },
                    (_, "slots") => b.arg(slots),
                    (_, "out_hi") => b.arg(&mb.planes.hi),
                    (_, "out_lo") => b.arg(&mb.planes.lo),
                    (_, name) => match spec_node.bind.get(name) {
                        Some(Bind::Weight { weight, .. }) => b.arg(d.extra.get(weight).with_context(|| format!("layer has no {weight} tensor"))?),
                        Some(Bind::Buffer { buffer }) if buffer == "mix" => b.arg(&mb.mix),
                        Some(Bind::Buffer { buffer }) => b.arg(mb.scratch.get(buffer).with_context(|| format!("no mixer scratch {buffer:?}"))?),
                        Some(Bind::State { state }) => b.arg(&*mb.states.iter().find(|s| s.name == *state).with_context(|| format!("no sequence state {state:?}"))?.slice),
                        _ => bail!("param {name:?} of {} is not bound to a buffer", launch.name),
                    },
                };
            }
            if chunked {
                b.arg(&mb.chunk_state).arg(&mb.chunk_decay);
            }
            unsafe { b.launch(config) }?;
            Ok(())
        };
        let dim = |symbol: &String| -> Result<u32> {
            Ok(match symbol.as_str() {
                "rows" => run.n as u32,
                "seqs" => seqs as u32,
                other => crate::state::dim_with(&self.spec, other, &[("warps", (launch.threads / 32).max(1) as usize)])? as u32,
            })
        };
        let dims = spec_node.grid.iter().map(dim).collect::<Result<Vec<_>>>()?;
        if let Some(f) = launch.chunk.as_ref().filter(|f| rows_per_seq >= f.min_rows as usize) {
            let block = (f.threads, 1, 1);
            let tiles = LaunchConfig { grid_dim: (dims[0], rows_per_seq.div_ceil(f.rows as usize) as u32, seqs as u32), block_dim: block, shared_mem_bytes: f.state_smem };
            launch_one(f.state, tiles, true)?;
            launch_one(f.carry, LaunchConfig { grid_dim: (dims[0], seqs as u32, f.state_floats.div_ceil(f.threads)), block_dim: block, shared_mem_bytes: 0 }, true)?;
            return launch_one(f.out, LaunchConfig { grid_dim: (dims[0], tiles.grid_dim.1 * f.subs, seqs as u32), shared_mem_bytes: f.out_smem, ..tiles }, true);
        }
        let config = LaunchConfig { grid_dim: (dims[0], dims.get(1).copied().unwrap_or(1), dims.get(2).copied().unwrap_or(1)), block_dim: (launch.threads, 1, 1), shared_mem_bytes: 0 };
        launch_one(launch.name, config, false)
    }

    fn comm(&self) -> &crate::allreduce::Comm {
        self.comm.as_ref().expect("allreduce ops run on a tensor parallel rank")
    }

    fn gdn_joined_op(&self, f: &crate::plan::Fused, layer: Option<&DeviceLayer>, run: &Run) -> Result<()> {
        let g = self.gdn_of(layer);
        let n = run.n;
        match f.members[..] {
            [Op::GdnConv, Op::GdnQkNorm] => self.gdn_conv_qk_norm(g, f.at(0).context("a joined conv has its kernel")?.threads, n),
            [Op::GdnGatedNorm, Op::Linear { weight, input, output, .. }] => {
                if !self.gdn_norm_quant(g, weight, f.at(0).context("a joined norm has its kernel")?.threads, n)? {
                    self.gdn_prefill_op(Op::GdnGatedNorm, g, n, 0)?;
                    return self.linear_op(weight, input, output, layer, run);
                }
                let (w, bias) = self.weight_of(weight, layer);
                let out = match output {
                    Buf::ActPlanes => GemmOut::Planes(&self.pre.act_planes),
                    other => GemmOut::F32(self.f32_buf(other, run)),
                };
                self.tc_quantised(weight.name(), w, bias, out, weight.rows(&self.spec), n)
            }
            _ => bail!("no runtime for the fused group {:?}", f.members),
        }
    }

    fn allreduce_op(&self, rows: usize) -> Result<()> {
        let n = rows * self.spec.dims.hidden;
        self.comm().add_into(&self.stream, &self.partial.slice(..n), &self.pre.x.slice(..n), n)
    }

    fn allreduce_norm_op(&self, which: NormKind, layer: Option<&DeviceLayer>, rows: usize) -> Result<()> {
        let n = rows * self.spec.dims.hidden;
        let weight = self.norm_weight(which, layer);
        let planes = &self.pre.xn_planes;
        self.comm().allreduce_add_norm(&self.stream, &self.partial.slice(..n), &self.pre.x.slice(..n), weight, &planes.hi.slice(..n), &planes.lo.slice(..n), rows)
    }

    pub(super) fn attn_of<'a>(&self, layer: Option<&'a DeviceLayer>) -> &'a DeviceAttn {
        match &layer.expect("attention ops run inside a layer").mixer {
            DeviceMixer::Attention(a) => a,
            _ => unreachable!("attention op on a linear layer"),
        }
    }

    fn attn_layer(&self, layer: &DeviceLayer) -> Option<usize> {
        match &layer.mixer {
            DeviceMixer::Attention(a) => Some(a.layer),
            _ => None,
        }
    }

    pub(super) fn gdn_of<'a>(&self, layer: Option<&'a DeviceLayer>) -> &'a super::DeviceGdn {
        match &layer.expect("linear ops run inside a layer").mixer {
            DeviceMixer::Linear(g) => g,
            _ => unreachable!("linear op on an attention layer"),
        }
    }

    fn described_of<'a>(&self, layer: Option<&'a DeviceLayer>) -> &'a super::DeviceDescribed {
        match &layer.expect("mixer ops run inside a layer").mixer {
            DeviceMixer::Described(d) => d,
            _ => unreachable!("mixer op on a layer without a described mixer"),
        }
    }

    fn embed_rows(&self, run: &Run) -> Result<()> {
        let hidden = self.spec.dims.hidden;
        let mut b = self.launcher(self.kernel("embed"));
        b.arg(&self.embed).arg(run.tokens).arg(&self.pre.x);
        let config = LaunchConfig { grid_dim: (grid(hidden, 256), run.n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    pub(super) fn norm_weight<'a>(&'a self, which: NormKind, layer: Option<&'a DeviceLayer>) -> &'a CudaSlice<f32> {
        let l = || layer.expect("layer norm runs inside a layer");
        match which {
            NormKind::Input => &l().ln1,
            NormKind::PostAttention => &l().ln2,
            NormKind::PreMlp => l().ln_pre_mlp.as_ref().expect("a sandwich layer has a pre mlp norm"),
            NormKind::PostMlp => l().ln_post_mlp.as_ref().expect("a sandwich layer has a post mlp norm"),
            NormKind::PostDense => l().moe_norms().0,
            NormKind::PostExperts => l().moe_norms().1,
            NormKind::Cross => unreachable!("cross attention norms run in the speech decoder runner"),
            NormKind::Final => &self.norm,
        }
    }

    fn norm_op(&self, which: NormKind, into: Buf, layer: Option<&DeviceLayer>, run: &Run) -> Result<()> {
        let pre = &self.pre;
        let hidden = self.spec.dims.hidden;
        let weight = self.norm_weight(which, layer);
        match into {
            Buf::XnPlanes if which == NormKind::Final => {
                let x = pre.x.slice(run.rows.start * hidden..run.rows.end * hidden);
                self.rms_split(&x, weight, &pre.xn_planes, run.rows.len())
            }
            Buf::XnPlanes => self.rms_split(&pre.x.as_view(), weight, &pre.xn_planes, run.n),
            Buf::Xn => self.rmsnorm_rows(&pre.x, weight, &pre.xn, run.n),
            other => unreachable!("norm into {}", other.label()),
        }
    }

    fn norm_add_op(&self, which: NormKind, from: Buf, into: Buf, layer: Option<&DeviceLayer>, run: &Run) -> Result<()> {
        let weight = self.norm_weight(which, layer);
        let mut b = self.launcher(self.kernel("norm_add"));
        let delta = self.f32_buf(from, run);
        let target = self.f32_buf(into, run);
        b.arg(delta).arg(weight).arg(target).arg(target);
        unsafe { b.launch(super::cfg(run.n as u32, 1024)) }?;
        Ok(())
    }

    fn clear_op(&self, buf: Buf, run: &Run) -> Result<()> {
        let hidden = self.spec.dims.hidden;
        let target = self.f32_buf(buf, run);
        let mut b = self.launcher(self.kernel("clear_branch"));
        b.arg(target).arg(target);
        let config = LaunchConfig { grid_dim: (grid(hidden, 256), run.n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn split_rows_op(&self, from: Buf, into: Buf, run: &Run) -> Result<()> {
        let hidden = self.spec.dims.hidden;
        let planes = self.planes(into);
        let source = self.f32_buf(from, run).slice(run.rows.start * hidden..run.rows.end * hidden);
        let count = (run.rows.len() * hidden) as i32;
        let mut b = self.launcher(self.kernel("split_rows"));
        b.arg(&source).arg(&planes.hi).arg(&planes.lo).arg(&count);
        unsafe { b.launch(super::cfg(super::grid(count as usize, 512), 256)) }?;
        Ok(())
    }

    fn gated_op(&self, node: u8, site: u8, layer: Option<&DeviceLayer>, run: &Run) -> Result<()> {
        let hb = self.gated.as_ref().expect("a gated residual has buffers");
        let h = self.spec.gated_residual().expect("a gated residual");
        let launch = &hb.launch[node as usize];
        let spec_node = &h.node[node as usize];
        let weights = match layer {
            _ if site == crate::plan::GATED_DRAFT => self.mtp_mixer(),
            Some(l) if site != crate::plan::GATED_MODULE => &l.gated[site as usize],
            _ => &hb.head,
        };
        let at = layer.map_or(0, |l| l.ple_at.max(0) as usize);
        let values: Vec<(i32, f32)> = launch
            .params
            .iter()
            .map(|p| {
                let v = match spec_node.bind.get(p.name) {
                    Some(Bind::Number(v)) => *v,
                    Some(Bind::Name(n)) => h.layer_value(n, at).unwrap_or(0.0),
                    _ => 0.0,
                };
                (v as i32, v as f32)
            })
            .collect();
        let mut b = self.launcher(self.kernel(launch.name));
        for (i, p) in launch.params.iter().enumerate() {
            match spec_node.bind.get(p.name) {
                Some(Bind::Weight { weight, .. }) => b.arg(weights.get(weight).with_context(|| format!("no hyper weight {weight}"))?),
                Some(Bind::Buffer { buffer }) if buffer == "x" => b.arg(&self.pre.x),
                Some(Bind::Buffer { buffer }) if buffer == "streams" => b.arg(&hb.streams),
                Some(Bind::Buffer { buffer }) if buffer == "gate_up" => b.arg(&self.pre.gate_up),
                Some(Bind::Buffer { buffer }) if buffer == "act_hi" => b.arg(&self.pre.act_planes.hi),
                Some(Bind::Buffer { buffer }) if buffer == "act_lo" => b.arg(&self.pre.act_planes.lo),
                Some(Bind::Buffer { buffer }) => b.arg(hb.scratch.get(buffer).with_context(|| format!("no hyper scratch {buffer:?}"))?),
                Some(Bind::Number(_) | Bind::Name(_)) if p.ty == kir::Scalar::F32 => b.arg(&values[i].1),
                Some(Bind::Number(_) | Bind::Name(_)) => b.arg(&values[i].0),
                _ => bail!("param {:?} of {} is not bound to a buffer, weight or value", p.name, launch.name),
            };
        }
        let dim = |symbol: &String| -> Result<u32> {
            Ok(match symbol.as_str() {
                "rows" => run.n as u32,
                other => crate::state::dim_with(&self.spec, other, &[("warps", (launch.threads / 32).max(1) as usize)])? as u32,
            })
        };
        let dims = spec_node.grid.iter().map(dim).collect::<Result<Vec<_>>>()?;
        let config = LaunchConfig { grid_dim: (dims[0], dims.get(1).copied().unwrap_or(1), dims.get(2).copied().unwrap_or(1)), block_dim: (launch.threads, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn prelude_op(&self, node: u8, layer: Option<&DeviceLayer>, run: &Run) -> Result<()> {
        if layer.and_then(|l| l.prelude.as_ref()).is_none() {
            return Ok(());
        }
        let pb = self.prelude.as_ref().expect("a prelude has buffers");
        let verify_slots = if run.qlen > 1 && run.mtp.is_none() { self.mtp_seq_slots().or_else(|| self.block_seq_slots()) } else { None };
        if let (Some(windows), Some(slots)) = (run.windows.filter(|w| w.iter().any(|&n| n != run.qlen)), &verify_slots) {
            let p = self.spec.prelude.as_ref().expect("a prelude");
            if super::mtp::stateful_nodes(p).contains(&(node as usize)) {
                let mut at = 0;
                for (i, &rows) in windows.iter().enumerate() {
                    let geom = PreludeGeom { first_row: at, seqs: 1, rows_per_seq: rows, slot_base: 0, slot_step: 1, slots: slots.slice(i..i + 1) };
                    let buffers = PreludeBufs { tokens: run.tokens.slice(at..at + rows), scratch: &pb.scratch, ints: &pb.int_scratch };
                    self.prelude_launch(node, layer.expect("a prelude layer"), &geom, &buffers)?;
                    at += rows;
                }
                return Ok(());
            }
            let geom = PreludeGeom { first_row: 0, seqs: 1, rows_per_seq: run.n, slot_base: 0, slot_step: 1, slots: run.bb.expect("verify rows").slots.as_view() };
            let buffers = PreludeBufs { tokens: run.tokens.as_view(), scratch: &pb.scratch, ints: &pb.int_scratch };
            return self.prelude_launch(node, layer.expect("a prelude layer"), &geom, &buffers);
        }
        let geom = match run.bb {
            Some(_) if run.n > 0 && verify_slots.is_some() => {
                PreludeGeom { first_row: 0, seqs: run.n / run.qlen, rows_per_seq: run.qlen, slot_base: 0, slot_step: 1, slots: verify_slots.expect("checked") }
            }
            Some(bb) if run.n > 0 => PreludeGeom { first_row: 0, seqs: run.n / run.qlen.max(1), rows_per_seq: run.qlen.max(1), slot_base: 0, slot_step: 1, slots: bb.slots.as_view() },
            _ => PreludeGeom { first_row: 0, seqs: 1, rows_per_seq: run.n, slot_base: self.seq, slot_step: 0, slots: self.buf.zero_slots.as_view() },
        };
        let buffers = PreludeBufs { tokens: run.tokens.as_view(), scratch: &pb.scratch, ints: &pb.int_scratch };
        self.prelude_launch(node, layer.expect("a prelude layer"), &geom, &buffers)
    }

    fn stage_host_rows(&self, hosted: &[&super::HostRuntime], geom: &PreludeGeom, buffers: &PreludeBufs) -> Result<()> {
        let p = self.spec.prelude.as_ref().expect("a prelude");
        let rows = geom.seqs * geom.rows_per_seq;
        let mut bytes = Vec::new();
        let mut ids_host: Vec<i32> = Vec::new();
        let mut read_for = String::new();
        for h in hosted {
            let ids = buffers.ints.get(&h.table.index).with_context(|| format!("no prelude ids {:?}", h.table.index))?;
            if read_for != h.table.index {
                let width = crate::state::dim(&self.spec, p.int_scratch.get(&h.table.index).context("host index is not an int scratch")?)?;
                self.stream.synchronize()?;
                ids_host = self.stream.clone_dtoh(&ids.slice(..rows * width))?;
                read_for.clone_from(&h.table.index);
            }
            h.rows.gather(&ids_host, &mut bytes)?;
            if h.gathers.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % HOT_REPIN_EVERY == HOT_REPIN_EVERY - 1 {
                let rows = h.rows.clone();
                tracing::info!(table = %h.table.name, stats = ?rows.stats(), cached_rows = rows.capacity_rows(), "host row cache");
                std::thread::spawn(move || {
                    let _ = rows.pin_hot(rows.capacity_rows() / 2);
                });
            }
            let mut staging = h.staging.lock().expect("host staging lock");
            if staging.as_ref().is_none_or(|s| s.len() < bytes.len()) {
                *staging = Some(self.stream.alloc_zeros(bytes.len())?);
            }
            let dst = staging.as_mut().expect("allocated");
            self.stream.memcpy_htod(&bytes, &mut dst.slice_mut(..bytes.len()))?;
            let mut iota = h.iota.lock().expect("host iota lock");
            if iota.as_ref().is_none_or(|s| s.len() < ids_host.len()) {
                let seq: Vec<i32> = (0..ids_host.len() as i32).collect();
                *iota = Some(self.stream.clone_htod(&seq)?);
            }
        }
        Ok(())
    }

    pub(super) fn prelude_launch(&self, node: u8, layer: &DeviceLayer, geom: &PreludeGeom, buffers: &PreludeBufs) -> Result<()> {
        let (slot, weights) = layer.prelude.as_ref().map(|(s, w)| (*s, w)).context("a prelude layer")?;
        let layer = Some(layer);
        let pb = self.prelude.as_ref().expect("a prelude has buffers");
        let p = self.spec.prelude.as_ref().expect("a prelude");
        let launch = &pb.launch[node as usize];
        let spec_node = &p.node[node as usize];
        let hosted: Vec<&super::HostRuntime> =
            layer.map_or(Vec::new(), |l| l.prelude_host.iter().filter(|h| spec_node.bind.values().any(|b| matches!(b, Bind::Weight { weight, .. } if *weight == h.table.weight))).collect());
        if !hosted.is_empty() {
            self.stage_host_rows(&hosted, geom, buffers)?;
        }
        let staging: Vec<std::sync::MutexGuard<'_, Option<CudaSlice<u8>>>> = hosted.iter().map(|h| h.staging.lock().expect("host staging lock")).collect();
        let iota = hosted.first().map(|h| h.iota.lock().expect("host iota lock"));
        let variant = crate::codegen::prelude_slot_kernel(launch.name, slot as usize);
        let name = if self.kernels.contains_key(variant.as_str()) { variant.as_str() } else { launch.name };
        let from = |widths: &std::collections::BTreeMap<String, String>, name: &str| -> Result<usize> {
            if geom.first_row == 0 {
                return Ok(0);
            }
            Ok(geom.first_row * crate::state::dim(&self.spec, widths.get(name).with_context(|| format!("no prelude scratch {name:?}"))?)?)
        };
        let ints: std::collections::BTreeMap<&str, cudarc::driver::CudaView<'_, i32>> =
            buffers.ints.iter().map(|(n, b)| Ok((n.as_str(), b.slice(from(&p.int_scratch, n)?..)))).collect::<Result<_>>()?;
        let scratch: std::collections::BTreeMap<&str, cudarc::driver::CudaView<'_, f32>> =
            buffers.scratch.iter().map(|(n, b)| Ok((n.as_str(), b.slice(from(&p.scratch, n)?..)))).collect::<Result<_>>()?;
        let mut b = self.launcher(self.kernel(name));
        let mut values: Vec<(i32, f32)> = Vec::with_capacity(launch.params.len());
        for q in &launch.params {
            let v = match q.name {
                "layer" => f64::from(slot),
                "slot_base" => f64::from(geom.slot_base),
                "slot_step" => f64::from(geom.slot_step),
                "rows_per_seq" => geom.rows_per_seq as f64,
                name => match spec_node.bind.get(name) {
                    Some(Bind::Number(v)) => *v,
                    Some(Bind::Name(n)) => *p.params.get(n).with_context(|| format!("{n:?} is not a [prelude.params] entry"))?,
                    _ => 0.0,
                },
            };
            values.push((v as i32, v as f32));
        }
        for (q, (int, float)) in launch.params.iter().zip(&values) {
            match (q.role, spec_node.bind.get(q.name)) {
                (kir::Role::Value, _) => match q.ty {
                    kir::Scalar::F32 => b.arg(float),
                    _ => b.arg(int),
                },
                (_, Some(Bind::Weight { weight, .. })) if hosted.iter().any(|h| h.table.weight == *weight) => {
                    let at = hosted.iter().position(|h| h.table.weight == *weight).expect("checked");
                    b.arg(staging[at].as_ref().context("host rows were not staged")?)
                }
                (_, Some(Bind::Weight { weight, .. })) => match (layer.and_then(|l| l.prelude_stored.get(weight)), layer.and_then(|l| l.prelude_ints.get(weight))) {
                    (Some(stored), _) => b.arg(stored),
                    (None, Some(ints)) => b.arg(ints),
                    (None, None) => b.arg(weights.get(weight).with_context(|| format!("layer has no prelude weight {weight}"))?),
                },
                (_, Some(Bind::Buffer { buffer })) => match buffer.as_str() {
                    "x" => b.arg(&self.pre.x),
                    "streams" => match &self.gated {
                        Some(g) => b.arg(&g.streams),
                        None if self.spec.hyper.is_some() => b.arg(&self.pre.streams),
                        None => bail!("[prelude] streams needs a [gated_residual] or [hyper]"),
                    },
                    "tokens" => b.arg(&buffers.tokens),
                    other if hosted.iter().any(|h| h.table.index == other) => b.arg(iota.as_ref().and_then(|g| g.as_ref()).context("host rows were not staged")?),
                    other => match ints.get(other) {
                        Some(ints) => b.arg(ints),
                        None => b.arg(scratch.get(other).with_context(|| format!("no prelude scratch {other:?}"))?),
                    },
                },
                (_, Some(Bind::State { state })) => b.arg(&pb.states.iter().find(|s| s.name == *state).with_context(|| format!("no prelude state {state:?}"))?.slice),
                (_, None) if q.name == "slots" => b.arg(&geom.slots),
                _ => bail!("param {:?} of {} is not bound to a buffer, state or weight", q.name, launch.name),
            };
        }
        let dim = |symbol: &String| -> Result<u32> {
            Ok(match symbol.as_str() {
                "rows" => (geom.seqs * geom.rows_per_seq) as u32,
                "seqs" => geom.seqs as u32,
                other => crate::state::dim_with(&self.spec, other, &[("warps", (launch.threads / 32).max(1) as usize)])? as u32,
            })
        };
        let dims = spec_node.grid.iter().map(dim).collect::<Result<Vec<_>>>()?;
        let config = LaunchConfig { grid_dim: (dims[0], dims.get(1).copied().unwrap_or(1), dims.get(2).copied().unwrap_or(1)), block_dim: (launch.threads, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn split_op(&self, from: Buf, into: Buf, run: &Run) -> Result<()> {
        let planes = self.planes(into);
        let source = self.f32_buf(from, run);
        let count = (run.n * self.spec.dims.hidden) as i32;
        let mut b = self.launcher(self.kernel("split_rows"));
        b.arg(source).arg(&planes.hi).arg(&planes.lo).arg(&count);
        unsafe { b.launch(super::cfg(super::grid(count as usize, 512), 256)) }?;
        Ok(())
    }

    fn qk_norm_op(&self, l: &DeviceAttn, n: usize) -> Result<()> {
        let (q, k) = (l.q_norm.as_ref().expect("full-width qk norm has weights"), l.k_norm.as_ref().expect("full-width qk norm has weights"));
        for (name, w) in [("q_norm_rows", q), ("k_norm_rows", k)] {
            let mut b = self.launcher(self.kernel(name));
            b.arg(&self.pre.qkv).arg(w).arg(&self.pre.qkv);
            unsafe { b.launch(super::cfg(n as u32, 1024)) }?;
        }
        Ok(())
    }

    fn scaled_add_op(&self, from: Buf, run: &Run) -> Result<()> {
        let hidden = self.spec.dims.hidden;
        let delta = self.f32_buf(from, run);
        let mut b = self.launcher(self.kernel("residual_add"));
        b.arg(&self.pre.x).arg(delta).arg(&self.pre.x);
        let config = LaunchConfig { grid_dim: (grid(hidden, 256), run.n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn softcap_op(&self, run: &Run, name: &str) -> Result<()> {
        let vocab = self.spec.dims.vocab;
        let mut b = self.launcher(self.kernel(name));
        b.arg(run.logits).arg(run.logits);
        let config = LaunchConfig { grid_dim: (grid(vocab, 256), run.rows.len() as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn planes(&self, b: Buf) -> &Planes {
        match b {
            Buf::XnPlanes => &self.pre.xn_planes,
            Buf::AttnPlanes => &self.pre.attn_planes,
            Buf::ActPlanes => &self.pre.act_planes,
            Buf::GdnPlanes => &self.gdn.as_ref().expect("linear layers have gdn buffers").planes,
            Buf::MixPlanes => &self.mixer.as_ref().expect("a described mixer has buffers").planes,
            Buf::FcPlanes => self.mtp_fc_planes(),
            Buf::LatentPlanes => &self.latent_bufs().latent_planes,
            Buf::DraftPlanes => self.mtp_draft_planes(),
            other => unreachable!("{} is not a plane pair", other.label()),
        }
    }

    fn f32_buf<'a>(&'a self, b: Buf, run: &Run<'a>) -> &'a CudaSlice<f32> {
        let gdn = || self.gdn.as_ref().expect("linear layers have gdn buffers");
        match b {
            Buf::X => &self.pre.x,
            Buf::Xn => &self.pre.xn,
            Buf::Branch => &self.pre.branch,
            Buf::Merged => &self.pre.merged,
            Buf::Qkv => &self.pre.qkv,
            Buf::Attn => &self.pre.attn,
            Buf::GateUp => &self.pre.gate_up,
            Buf::Act => &self.pre.act,
            Buf::PreLin => &gdn().pre_lin,
            Buf::PreBa => &gdn().pre_ba,
            Buf::Mix => &self.mixer.as_ref().expect("a described mixer has buffers").mix,
            Buf::Logits => run.logits,
            Buf::MtpLogits => self.mtp_logits(),
            Buf::Partial => &self.partial,
            Buf::Latent => &self.latent_bufs().latent,
            Buf::Streams => match &self.gated {
                Some(hb) => &hb.streams,
                None => &self.pre.streams,
            },
            other => unreachable!("{} is not an f32 buffer", other.label()),
        }
    }

    pub(super) fn weight_of<'a>(&'a self, weight: Weight, layer: Option<&'a DeviceLayer>) -> (&'a DeviceMatrix, Option<&'a CudaSlice<f32>>) {
        let attn = || self.attn_of(layer);
        let gdn = || self.gdn_of(layer);
        let layer_of = || layer.expect("layer weights need a layer");
        match weight {
            Weight::Qkv => (&attn().qkv, attn().qkv_bias.as_ref()),
            Weight::O => (&attn().o, attn().o_bias.as_ref()),
            Weight::GateUp | Weight::GateUpWide => (&layer_of().gate_up, None),
            Weight::Down | Weight::DownWide => (&layer_of().down, None),
            Weight::LinIn => (&gdn().in_proj, None),
            Weight::LinBa => (&gdn().ba, None),
            Weight::LinOut => (&gdn().out, None),
            Weight::MixIn => (&self.described_of(layer).in_proj, None),
            Weight::MixOut => (&self.described_of(layer).out, None),
            Weight::LmHead => (&self.lm_head, None),
            Weight::MtpQkv => (&attn().qkv, None),
            Weight::MtpO => (&attn().o, None),
            Weight::MtpGateUp => (&layer_of().gate_up, None),
            Weight::MtpDown => (&layer_of().down, None),
            Weight::MtpFc | Weight::MtpFcHidden | Weight::MtpHead => (self.mtp_weight(weight), None),
            Weight::LatentDown => (&self.latent_of(layer).down, None),
            Weight::LatentUp => (&self.latent_of(layer).up, None),
            Weight::SharedGateUp => (&self.latent_of(layer).shared_gate_up, None),
            Weight::SharedDown => (&self.latent_of(layer).shared_down, None),
            Weight::CrossQ | Weight::CrossKv | Weight::CrossO => unreachable!("cross attention weights run in the speech decoder runner"),
        }
    }

    fn residual_of(&self) -> &super::ResidualBuffers {
        self.residual.as_ref().expect("block residual ops need [block_residual] buffers")
    }

    pub(super) fn latent_bufs(&self) -> &super::LatentBuffers {
        self.latent.as_ref().expect("latent expert ops need [moe] latent buffers")
    }

    fn latent_of<'a>(&self, layer: Option<&'a DeviceLayer>) -> &'a super::DeviceLatent {
        layer.and_then(|l| l.latent.as_ref()).expect("latent expert ops run on a latent moe layer")
    }

    fn block_res_op(&self, stage: crate::plan::ResStage, layer: Option<&DeviceLayer>, run: &Run) -> Result<()> {
        use crate::plan::ResStage;
        let rb = self.residual_of();
        let r = self.spec.block_residual.as_ref().expect("a block residual spec");
        let config = LaunchConfig { grid_dim: (1, run.n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let copy = |name: &str| -> Result<()> {
            let mut b = self.launcher(self.kernel(name));
            b.arg(&self.pre.x).arg(&rb.prefix);
            unsafe { b.launch(config) }?;
            Ok(())
        };
        let mix = |w: &CudaSlice<f32>, count: i32| -> Result<()> {
            let mut b = self.launcher(self.kernel("block_res_mix"));
            b.arg(&rb.stack).arg(&rb.prefix).arg(w).arg(&self.pre.x).arg(&count);
            unsafe { b.launch(config) }?;
            Ok(())
        };
        let global = layer.map(|l| l.global);
        match stage {
            ResStage::Enter => {
                let i = global.context("block residual enter runs inside a layer")?;
                let l = layer.context("block residual enter runs inside a layer")?;
                let done = (i.div_ceil(r.size)) as i32;
                if i == 0 {
                    copy("block_res_set")?;
                } else {
                    mix(&l.residual[0], done)?;
                }
                if r.opens(i) {
                    let mut b = self.launcher(self.kernel("block_res_push"));
                    let slot = (i / r.size) as i32;
                    b.arg(&rb.stack).arg(&rb.prefix).arg(&slot);
                    unsafe { b.launch(config) }?;
                }
                Ok(())
            }
            ResStage::Mixed => {
                let i = global.context("block residual mixed runs inside a layer")?;
                let l = layer.context("block residual mixed runs inside a layer")?;
                copy(if r.opens(i) { "block_res_set" } else { "block_res_add" })?;
                mix(&l.residual[1], (i / r.size + 1) as i32)
            }
            ResStage::Done => copy("block_res_out"),
            ResStage::Tail => mix(&rb.head, r.blocks(self.spec.layers.count) as i32),
        }
    }

    fn latent_norm_op(&self, layer: Option<&DeviceLayer>, run: &Run) -> Result<()> {
        let lb = self.latent_bufs();
        if !self.spec.latent_normed() {
            let count = (run.n * self.spec.moe.as_ref().map_or(0, |m| m.width(self.spec.dims.hidden))) as i32;
            let mut b = self.launcher(self.kernel("split_rows"));
            b.arg(&lb.latent).arg(&lb.latent_planes.hi).arg(&lb.latent_planes.lo).arg(&count);
            unsafe { b.launch(super::cfg(super::grid(count as usize, 512), 256)) }?;
            return Ok(());
        }
        let mut b = self.launcher(self.kernel("latent_norm"));
        b.arg(&lb.latent).arg(&lb.latent).arg(&self.latent_of(layer).norm).arg(&lb.latent_planes.hi).arg(&lb.latent_planes.lo);
        unsafe { b.launch(LaunchConfig { grid_dim: (1, run.n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }

    fn linear_op(&self, weight: Weight, input: Buf, output: Buf, layer: Option<&DeviceLayer>, run: &Run) -> Result<()> {
        let (w, bias) = self.weight_of(weight, layer);
        if matches!(weight, Weight::LmHead | Weight::MtpHead)
            && let Some(part) = &self.head_part
        {
            return self.sharded_head(weight, w, input, output, part, run);
        }
        let rows = weight.rows(&self.spec);
        let hidden = self.spec.dims.hidden;
        let head = weight == Weight::LmHead;
        let tokens = if head {
            run.rows.len()
        } else if weight == Weight::MtpFcHidden {
            run.n * self.spec.draft_width() / hidden
        } else {
            run.n
        };
        if input.is_planes() {
            let planes = self.planes(input);
            let x = if head { planes.rows(0, tokens, hidden) } else { planes.all() };
            let out = match output {
                Buf::ActPlanes => GemmOut::Planes(&self.pre.act_planes),
                other => GemmOut::F32(self.f32_buf(other, run)),
            };
            let name = if weight == Weight::MtpHead { self.mtp_head_kernel() } else { weight.name() };
            return self.tc(name, w, bias, x, out, rows, tokens);
        }
        let out = self.f32_buf(output, run);
        let name = format!("{}_gemm", weight.name());
        let x = self.f32_buf(input, run);
        if head {
            let view = x.slice(run.rows.start * hidden..run.rows.end * hidden);
            return self.gemm(&name, w, bias, &view, out, rows, tokens);
        }
        self.gemm(&name, w, bias, &x.as_view(), out, rows, tokens)
    }

    pub(super) fn sharded_head(&self, weight: Weight, w: &DeviceMatrix, input: Buf, output: Buf, part: &CudaSlice<f32>, run: &Run) -> Result<()> {
        anyhow::ensure!(input.is_planes(), "a vocabulary sharded head reads the tensor core planes");
        let comm = self.comm();
        let (hidden, vocab, own) = (self.spec.dims.hidden, self.spec.dims.vocab, self.spec.head_rows().len());
        let each = comm.gather_each().context("a vocabulary sharded head needs the gather kernel")?;
        let tokens = if weight == Weight::LmHead { run.rows.len() } else { run.n };
        let batch = (part.len() / each).min(comm.capacity_bytes() / (each * 4)).max(1);
        let planes = self.planes(input);
        let out = self.f32_buf(output, run);
        let name = if weight == Weight::MtpHead { self.mtp_head_kernel() } else { weight.name() };
        let mut at = 0;
        while at < tokens {
            let n = (tokens - at).min(batch);
            self.tc(name, w, None, planes.rows(at, at + n, hidden), GemmOut::F32(part), own, n)?;
            comm.gather_rows(&self.stream, &part.slice(..n * own), &out.slice(at * vocab..(at + n) * vocab), n)?;
            at += n;
        }
        Ok(())
    }

    fn qk_rope_legacy(&self, l: &DeviceAttn, n: usize) -> Result<()> {
        let a = &self.spec.attention;
        let pre = &self.pre;
        let buf = &self.buf;
        let table = self.slot_table(self.seq as usize);
        let (pages, mm_stride) = (self.pages as i32, self.max_ctx as i32);
        let mut b = self.launcher(self.kernel("qk_norm_rope"));
        b.arg(&pre.qkv)
            .arg(l.q_norm.as_ref().unwrap_or(&buf.dummy))
            .arg(l.k_norm.as_ref().unwrap_or(&buf.dummy))
            .arg(buf.k_cache())
            .arg(buf.v_cache())
            .arg(&table)
            .arg(&buf.pos)
            .arg(&buf.zero_slots)
            .arg(&l.kv)
            .arg(&0i32)
            .arg(&pages)
            .arg(&mm_stride)
            .arg(&self.mm_meta)
            .arg(&self.mm_table)
            .arg(&self.seq);
        let config = LaunchConfig { grid_dim: ((a.heads + 2 * a.kv_heads) as u32, n as u32, 1), block_dim: (a.head_dim.max(32) as u32, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn flash_legacy(&self, l: &DeviceAttn, n: usize) -> Result<()> {
        let a = &self.spec.attention;
        let pre = &self.pre;
        let buf = &self.buf;
        let table = self.slot_table(self.seq as usize);
        let ntok = n as i32;
        let mut b = self.launcher(self.kernel("flash_attention"));
        b.arg(&pre.qkv).arg(buf.k_cache()).arg(buf.v_cache()).arg(&table).arg(&buf.pos).arg(&l.kv).arg(&pre.attn).arg(&ntok).arg(&l.window);
        let config = LaunchConfig { grid_dim: (grid(n, 16), a.heads as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: self.smem["flash_attention"] };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn swiglu_legacy(&self, n: usize) -> Result<()> {
        let inter = self.spec.dims.intermediate;
        let pre = &self.pre;
        let mut b = self.launcher(self.kernel("swiglu"));
        b.arg(&pre.gate_up).arg(&pre.act);
        let config = LaunchConfig { grid_dim: (grid(inter, 256), n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }
}
