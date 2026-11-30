use super::step::{DecodeRow, MaskTarget, Stepper, params};
use super::{DeviceMixer, GemmOut, Runtime, Sampling, cfg, grid};
use anyhow::{Result, ensure};
use cudarc::driver::LaunchConfig;

pub struct PrefillPart<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    pub start: usize,
    pub sample: Option<(Sampling, u32)>,
}

impl Runtime {
    pub fn fused_speculate(
        &mut self,
        st: &mut Stepper,
        rows: &[super::SpecRow],
        k: usize,
        part: PrefillPart<'_>,
    ) -> Result<(Vec<Vec<u32>>, Option<u32>)> {
        ensure!(self.comm.is_none(), "a tensor parallel rank runs decode and prefill as separate steps");
        ensure!(self.spec.mixer.is_none() && self.spec.hyper.is_none() && self.spec.gated_residual().is_none() && !self.spec.layers.split, "a described mixer, hyper-connections, a gated residual or mlp-only layer runs prefill and decode as separate steps");
        self.check_round(rows, k)?;
        let live = rows.len();
        let k1 = k + 1;
        let nv = live * k1;
        let np = part.tokens.len();
        let n = nv + np;
        ensure!(np >= 1 && n <= self.chunk, "fused speculative step of {n} rows");
        ensure!(part.slot < self.slots, "slot {} out of {}", part.slot, self.slots);
        ensure!(part.start + np <= self.max_ctx, "prefill past max_ctx");
        ensure!(rows.iter().all(|r| r.slot != part.slot), "speculative row in the prefilling slot");
        if part.start == 0 {
            self.reset_slot(part.slot)?;
        }
        self.settle(rows.iter().map(|r| r.slot).chain([part.slot]))?;
        self.stage_round(rows, k, live)?;
        self.round_head(live, k)?;
        let prompt: Vec<i32> = part.tokens.iter().map(|&t| t as i32).collect();
        self.verify_tokens_to_prompt_rows(nv)?;
        self.stream.memcpy_htod(&prompt, &mut self.pre.tokens.slice_mut(nv..n))?;
        self.stream.memcpy_htod(&[part.start as i32], &mut self.buf.pos)?;
        let sampled = part.sample.is_some();
        self.seq = part.slot as i32;
        let ran = self.fused_speculative_layers(nv, k1, np, sampled, part.start);
        self.seq = 0;
        ran?;
        self.save_prompt_hidden(nv, np)?;
        self.round_tail(live, k)?;
        self.mtp_prompt_rows(part.slot, np, part.start, nv)?;
        let first = match part.sample {
            Some((sampling, step)) => {
                self.verify_logits_to_prefill(nv)?;
                self.stream.memcpy_htod(&params(sampling, step), &mut st.params.slice_mut(..6))?;
                let mut b = self.launcher(self.kernel("sample_rows"));
                b.arg(&self.buf.logits).arg(&st.bb.tokens).arg(&st.params);
                unsafe { b.launch(cfg(1, 1024)) }?;
                Some(self.stream.clone_dtoh(&st.bb.tokens.slice(..1))?[0] as u32)
            }
            None => None,
        };
        let emitted = self.finish_round(rows, live, k)?;
        Ok((emitted, first))
    }

    fn fused_speculative_layers(&self, nv: usize, k1: usize, np: usize, sampled: bool, start: usize) -> Result<()> {
        let s = &self.spec;
        let hidden = s.dims.hidden;
        let n = nv + np;
        let pre = &self.pre;
        let bb = self.verify_buffers();
        let mut b = self.launcher(self.kernel("embed"));
        b.arg(&self.embed).arg(&pre.tokens).arg(&pre.x);
        let config = LaunchConfig { grid_dim: (grid(hidden, 256), n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        self.splice_media(self.seq as usize, start, np, nv)?;
        let run = super::exec::Run { n: nv, tokens: &bb.tokens, logits: &bb.logits, rows: 0..nv, bb: Some(bb), start: None, qlen: k1, mtp: None };
        for (i, layer) in self.layers.iter().enumerate() {
            self.enter_layer(i)?;
            self.rms_split(&pre.x.as_view(), &layer.ln1, &pre.xn_planes, n)?;
            match &layer.mixer {
                DeviceMixer::Described(_) | DeviceMixer::None => unreachable!("a described mixer is refused above"),
                DeviceMixer::Linear(g) => {
                    let gb = self.gdn.as_ref().expect("linear layers have gdn buffers");
                    let la = &gb.la;
                    self.tc("lin_in", &g.in_proj, None, pre.xn_planes.all(), GemmOut::F32(&gb.pre_lin), la.in_proj_rows(), n)?;
                    self.tc("lin_ba", &g.ba, None, pre.xn_planes.all(), GemmOut::F32(&gb.pre_ba), la.ba_rows(), n)?;
                    self.gdn_verify_op(g, &run)?;
                    self.gdn_prefill_rows(g, np, nv)?;
                    self.tc("lin_out", &g.out, None, gb.planes.all(), GemmOut::F32(&pre.x), hidden, n)?;
                }
                DeviceMixer::Attention(l) => {
                    self.tc("qkv", &l.qkv, l.qkv_bias.as_ref(), pre.xn_planes.all(), GemmOut::F32(&pre.qkv), s.qkv_rows(), n)?;
                    self.attn_decode_rows(l, bb, nv, k1)?;
                    self.attn_prefill_rows(l, np, nv)?;
                    self.tc("o", &l.o, l.o_bias.as_ref(), pre.attn_planes.all(), GemmOut::F32(&pre.x), hidden, n)?;
                }
            }
            self.mlp_rows(layer, n)?;
            self.add_deepstack(i, self.seq as usize, start, np, nv)?;
            self.leave_layer(i)?;
        }
        let (hi, lo) = (pre.xn_planes.hi.as_view(), pre.xn_planes.lo.as_view());
        self.rms_split_into(&pre.x.as_view(), &self.norm, &hi, &lo, nv)?;
        let head_rows = if sampled {
            let last = pre.x.slice((n - 1) * hidden..n * hidden);
            let hi = pre.xn_planes.hi.slice(nv * hidden..(nv + 1) * hidden);
            let lo = pre.xn_planes.lo.slice(nv * hidden..(nv + 1) * hidden);
            self.rms_split_into(&last, &self.norm, &hi, &lo, 1)?;
            nv + 1
        } else {
            nv
        };
        self.tc("lm_head", &self.lm_head, None, pre.xn_planes.all(), GemmOut::F32(&bb.logits), s.dims.vocab, head_rows)
    }

    pub fn fused_step(
        &mut self,
        st: &mut Stepper,
        rows: &[DecodeRow],
        part: PrefillPart<'_>,
    ) -> Result<(Vec<u32>, Option<u32>)> {
        ensure!(self.use_mma, "serving needs the tensor core path");
        ensure!(self.comm.is_none(), "a tensor parallel rank runs decode and prefill as separate steps");
        ensure!(self.spec.mixer.is_none() && self.spec.hyper.is_none() && self.spec.gated_residual().is_none() && !self.spec.layers.split, "a described mixer, hyper-connections, a gated residual or mlp-only layer runs prefill and decode as separate steps");
        let nd = rows.len();
        let np = part.tokens.len();
        let n = nd + np;
        ensure!(nd >= 1 && nd <= self.slots, "{nd} decode rows for {} slots", self.slots);
        ensure!(np >= 1 && n <= self.chunk, "fused step of {n} rows");
        ensure!(part.slot < self.slots, "slot {} out of {}", part.slot, self.slots);
        ensure!(part.start + np <= self.max_ctx, "prefill past max_ctx");
        ensure!(rows.iter().all(|r| r.slot < self.slots && r.pos < self.max_ctx), "decode row out of range");
        ensure!(rows.iter().all(|r| r.slot != part.slot), "decode row in the prefilling slot");
        if part.start == 0 {
            self.reset_slot(part.slot)?;
        }
        self.settle(rows.iter().map(|r| r.slot).chain([part.slot]))?;
        let ids: Vec<i32> =
            rows.iter().map(|r| r.token as i32).chain(part.tokens.iter().map(|&t| t as i32)).collect();
        let pos: Vec<i32> = rows.iter().map(|r| r.pos as i32).collect();
        let slots: Vec<i32> = rows.iter().map(|r| r.slot as i32).collect();
        let mut p: Vec<i32> = rows.iter().flat_map(|r| params(r.sampling, r.step)).collect();
        let sampled = part.sample.is_some();
        if let Some((sampling, step)) = part.sample {
            p.extend(params(sampling, step));
        }
        self.stream.memcpy_htod(&ids, &mut self.pre.tokens.slice_mut(..n))?;
        self.stream.memcpy_htod(&pos, &mut st.bb.pos.slice_mut(..nd))?;
        self.stream.memcpy_htod(&slots, &mut st.bb.slots.slice_mut(..nd))?;
        self.stream.memcpy_htod(&[part.start as i32], &mut self.buf.pos)?;
        self.stream.memcpy_htod(&p, &mut st.params.slice_mut(..p.len()))?;
        self.seq = part.slot as i32;
        let ran = self.fused_layers(st, nd, np, sampled, part.start);
        self.seq = 0;
        ran?;
        let out_rows = nd + usize::from(sampled);
        self.apply_masks(st, out_rows, nd, MaskTarget::Fused)?;
        let mut b = self.launcher(self.kernel("sample_rows"));
        b.arg(&st.bb.logits).arg(&st.bb.tokens).arg(&st.params);
        unsafe { b.launch(cfg(out_rows as u32, 1024)) }?;
        let out = self.stream.clone_dtoh(&st.bb.tokens.slice(..out_rows))?;
        let decoded = out[..nd].iter().map(|&t| t as u32).collect();
        Ok((decoded, sampled.then(|| out[nd] as u32)))
    }

    fn fused_layers(&self, st: &Stepper, nd: usize, np: usize, sampled: bool, start: usize) -> Result<()> {
        let s = &self.spec;
        let hidden = s.dims.hidden;
        let n = nd + np;
        let pre = &self.pre;
        let bb = &st.bb;
        let mut b = self.launcher(self.kernel("embed"));
        b.arg(&self.embed).arg(&pre.tokens).arg(&pre.x);
        let config = LaunchConfig {
            grid_dim: (grid(hidden, 256), n as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { b.launch(config) }?;
        self.splice_media(self.seq as usize, start, np, nd)?;
        for (i, layer) in self.layers.iter().enumerate() {
            self.enter_layer(i)?;
            self.rms_split(&pre.x.as_view(), &layer.ln1, &pre.xn_planes, n)?;
            match &layer.mixer {
                DeviceMixer::Described(_) | DeviceMixer::None => unreachable!("a described mixer is refused above"),
                DeviceMixer::Linear(g) => {
                    let gb = self.gdn.as_ref().expect("linear layers have gdn buffers");
                    let la = &gb.la;
                    self.tc("lin_in", &g.in_proj, None, pre.xn_planes.all(), GemmOut::F32(&gb.pre_lin), la.in_proj_rows(), n)?;
                    self.tc("lin_ba", &g.ba, None, pre.xn_planes.all(), GemmOut::F32(&gb.pre_ba), la.ba_rows(), n)?;
                    self.gdn_decode_rows(g, &bb.slots, nd)?;
                    self.gdn_prefill_rows(g, np, nd)?;
                    self.tc("lin_out", &g.out, None, gb.planes.all(), GemmOut::F32(&pre.x), hidden, n)?;
                }
                DeviceMixer::Attention(l) => {
                    self.tc(
                        "qkv",
                        &l.qkv,
                        l.qkv_bias.as_ref(),
                        pre.xn_planes.all(),
                        GemmOut::F32(&pre.qkv),
                        s.qkv_rows(),
                        n,
                    )?;
                    self.attn_decode_rows(l, bb, nd, 1)?;
                    self.attn_prefill_rows(l, np, nd)?;
                    self.tc("o", &l.o, l.o_bias.as_ref(), pre.attn_planes.all(), GemmOut::F32(&pre.x), hidden, n)?;
                }
            }
            self.mlp_rows(layer, n)?;
            self.add_deepstack(i, self.seq as usize, start, np, nd)?;
            self.leave_layer(i)?;
        }
        let (hi, lo) = (pre.xn_planes.hi.as_view(), pre.xn_planes.lo.as_view());
        self.rms_split_into(&pre.x.as_view(), &self.norm, &hi, &lo, nd)?;
        let head_rows = if sampled {
            let last = pre.x.slice((n - 1) * hidden..n * hidden);
            let hi = pre.xn_planes.hi.slice(nd * hidden..(nd + 1) * hidden);
            let lo = pre.xn_planes.lo.slice(nd * hidden..(nd + 1) * hidden);
            self.rms_split_into(&last, &self.norm, &hi, &lo, 1)?;
            nd + 1
        } else {
            nd
        };
        self.tc(
            "lm_head",
            &self.lm_head,
            None,
            pre.xn_planes.all(),
            GemmOut::F32(&bb.logits),
            s.dims.vocab,
            head_rows,
        )
    }

    pub fn step_logits(&self, st: &Stepper, from: usize, rows: usize) -> Result<Vec<f32>> {
        let vocab = self.spec.dims.vocab;
        Ok(self.stream.clone_dtoh(&st.bb.logits.slice(from * vocab..(from + rows) * vocab))?)
    }

    pub fn prefill_logits(&self) -> Result<Vec<f32>> {
        Ok(self.stream.clone_dtoh(&self.buf.logits)?)
    }
}
