use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

fn default_eps() -> f32 {
    1e-6
}

#[derive(Clone, Debug, Deserialize)]
pub struct BlockDraftConfig {
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub o_groups: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub swiglu_limit: f32,
    pub sliding_window: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    #[serde(default = "default_eps")]
    pub hc_eps: f32,
    pub routed_scaling_factor: f32,
    pub num_hidden_layers: usize,
    #[serde(rename = "num_nextn_predict_layers")]
    pub layers: usize,
    #[serde(rename = "dspark_block_size")]
    pub block: usize,
    #[serde(rename = "dspark_noise_token_id")]
    pub noise_token: usize,
    #[serde(rename = "dspark_target_layer_ids")]
    pub targets: Vec<usize>,
    #[serde(rename = "dspark_n_routed_experts")]
    pub experts: usize,
    #[serde(rename = "dspark_num_experts_per_tok")]
    pub active: usize,
    pub vocab_size: usize,
}

impl BlockDraftConfig {
    pub fn from_hf(json: &str) -> Result<Self> {
        let top: serde_json::Value = serde_json::from_str(json)?;
        let text = top.get("text_config").unwrap_or(&top);
        serde_json::from_value(text.clone()).context("block draft config")
    }
}

pub struct Tensors {
    map: HashMap<String, Vec<f32>>,
}

impl Tensors {
    pub fn empty() -> Self {
        Self { map: HashMap::new() }
    }

    pub fn insert(&mut self, name: String, values: Vec<f32>) {
        self.map.insert(name, values);
    }

    pub fn load(path: &Path, wanted: impl Fn(&str) -> bool) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let st = SafeTensors::deserialize(&bytes)?;
        let mut map = HashMap::new();
        for (name, view) in st.tensors() {
            if !wanted(&name) {
                continue;
            }
            let raw = view.data();
            let v: Vec<f32> = match view.dtype() {
                Dtype::BF16 => raw.chunks_exact(2).map(|c| crate::weights::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
                Dtype::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                other => anyhow::bail!("{name}: dtype {other:?} is not read by the block draft reference"),
            };
            map.insert(name, v);
        }
        Ok(Self { map })
    }

    pub fn get(&self, name: &str) -> Result<&[f32]> {
        self.map.get(name).map(|v| v.as_slice()).with_context(|| format!("missing tensor {name}"))
    }
}

pub fn wants(name: &str) -> bool {
    name.starts_with("mtp.") || name == "embed.weight" || name == "head.weight"
}

pub fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows).map(|r| w[r * cols..(r + 1) * cols].iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

pub fn rms(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    x.iter().enumerate().map(|(i, v)| v * inv * w.map_or(1.0, |w| w[i])).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn inv_freq(rot: usize, theta: f32) -> Vec<f32> {
    (0..rot / 2).map(|i| 1.0 / theta.powf(2.0 * i as f32 / rot as f32)).collect()
}

pub fn rope(x: &mut [f32], rot: usize, pos: usize, inv: &[f32], inverse: bool) {
    let start = x.len() - rot;
    for (i, f) in inv.iter().enumerate() {
        let (mut s, c) = (pos as f32 * f).sin_cos();
        if inverse {
            s = -s;
        }
        let (a, b) = (x[start + 2 * i], x[start + 2 * i + 1]);
        x[start + 2 * i] = a * c - b * s;
        x[start + 2 * i + 1] = b * c + a * s;
    }
}

struct Mix {
    pre: Vec<f32>,
    post: Vec<f32>,
    comb: Vec<f32>,
}

fn hc_mixes(c: &BlockDraftConfig, t: &Tensors, layer: &str, site: &str, streams: &[f32]) -> Result<Mix> {
    let n = c.hc_mult;
    let fn_w = t.get(&format!("{layer}.hc_{site}_fn"))?;
    let base = t.get(&format!("{layer}.hc_{site}_base"))?;
    let scale = t.get(&format!("{layer}.hc_{site}_scale"))?;
    let m = (2 + n) * n;
    let inv = 1.0 / (streams.iter().map(|v| v * v).sum::<f32>() / streams.len() as f32 + c.rms_norm_eps).sqrt();
    let mix: Vec<f32> = matvec(fn_w, m, streams.len(), streams).iter().map(|v| v * inv).collect();
    let pre = (0..n).map(|i| sigmoid(mix[i] * scale[0] + base[i]) + c.hc_eps).collect();
    let post = (0..n).map(|i| 2.0 * sigmoid(mix[n + i] * scale[1] + base[n + i])).collect();
    let mut comb = vec![0f32; n * n];
    for j in 0..n {
        let row: Vec<f32> = (0..n).map(|k| mix[2 * n + j * n + k] * scale[2] + base[2 * n + j * n + k]).collect();
        let top = row.iter().cloned().fold(f32::MIN, f32::max);
        let exp: Vec<f32> = row.iter().map(|v| (v - top).exp()).collect();
        let sum: f32 = exp.iter().sum();
        for k in 0..n {
            comb[j * n + k] = exp[k] / sum + c.hc_eps;
        }
    }
    let over_rows = |comb: &mut [f32]| {
        for k in 0..n {
            let s: f32 = (0..n).map(|j| comb[j * n + k]).sum::<f32>() + c.hc_eps;
            for j in 0..n {
                comb[j * n + k] /= s;
            }
        }
    };
    let over_cols = |comb: &mut [f32]| {
        for j in 0..n {
            let s: f32 = comb[j * n..(j + 1) * n].iter().sum::<f32>() + c.hc_eps;
            for k in 0..n {
                comb[j * n + k] /= s;
            }
        }
    };
    over_rows(&mut comb);
    for _ in 1..c.hc_sinkhorn_iters {
        over_cols(&mut comb);
        over_rows(&mut comb);
    }
    Ok(Mix { pre, post, comb })
}

fn collapse(c: &BlockDraftConfig, pre: &[f32], streams: &[f32]) -> Vec<f32> {
    let h = c.hidden_size;
    (0..h).map(|d| (0..c.hc_mult).map(|j| pre[j] * streams[j * h + d]).sum()).collect()
}

fn expand(c: &BlockDraftConfig, mix: &Mix, y: &[f32], streams: &[f32]) -> Vec<f32> {
    let (n, h) = (c.hc_mult, c.hidden_size);
    let mut out = vec![0f32; n * h];
    for k in 0..n {
        for d in 0..h {
            let carried: f32 = (0..n).map(|j| mix.comb[j * n + k] * streams[j * h + d]).sum();
            out[k * h + d] = mix.post[k] * y[d] + carried;
        }
    }
    out
}

fn gated_mlp(c: &BlockDraftConfig, t: &Tensors, prefix: &str, x: &[f32]) -> Result<Vec<f32>> {
    let (h, inter) = (c.hidden_size, c.moe_intermediate_size);
    let g = matvec(t.get(&format!("{prefix}.w1.weight"))?, inter, h, x);
    let u = matvec(t.get(&format!("{prefix}.w3.weight"))?, inter, h, x);
    let act: Vec<f32> = g
        .iter()
        .zip(&u)
        .map(|(g, u)| {
            let g = g.min(c.swiglu_limit);
            let u = u.clamp(-c.swiglu_limit, c.swiglu_limit);
            g * sigmoid(g) * u
        })
        .collect();
    Ok(matvec(t.get(&format!("{prefix}.w2.weight"))?, h, inter, &act))
}

fn routed_ffn(c: &BlockDraftConfig, t: &Tensors, layer: &str, x: &[f32]) -> Result<Vec<f32>> {
    let f = format!("{layer}.ffn");
    let logits = matvec(t.get(&format!("{f}.gate.weight"))?, c.experts, c.hidden_size, x);
    let scores: Vec<f32> = logits.iter().map(|l| (if *l > 20.0 { *l } else { l.exp().ln_1p() }).sqrt()).collect();
    let bias = t.get(&format!("{f}.gate.bias"))?;
    let mut order: Vec<usize> = (0..c.experts).collect();
    order.sort_by(|a, b| (scores[*b] + bias[*b]).partial_cmp(&(scores[*a] + bias[*a])).unwrap().then(a.cmp(b)));
    let chosen = &order[..c.active];
    let total: f32 = chosen.iter().map(|e| scores[*e]).sum::<f32>() + 1e-20;
    let mut out = gated_mlp(c, t, &format!("{f}.shared_experts"), x)?;
    for e in chosen {
        let y = gated_mlp(c, t, &format!("{f}.experts.{e}"), x)?;
        let w = scores[*e] / total * c.routed_scaling_factor;
        for (o, v) in out.iter_mut().zip(y) {
            *o += w * v;
        }
    }
    Ok(out)
}

pub struct AttentionTrace {
    pub queries: Vec<Vec<f32>>,
    pub window_keys: Vec<Vec<f32>>,
    pub block_keys: Vec<Vec<f32>>,
    pub sinks: Vec<f32>,
    pub scale: f32,
    pub attended: Vec<Vec<f32>>,
}

pub fn attention_trace(c: &BlockDraftConfig, t: &Tensors, layer: &str, x: &[Vec<f32>], main_x: &[Vec<f32>], pos: usize) -> Result<AttentionTrace> {
    let a = format!("{layer}.attn");
    let (heads, hd, rot, eps) = (c.num_attention_heads, c.head_dim, c.qk_rope_head_dim, c.rms_norm_eps);
    let inv = inv_freq(rot, c.rope_theta);
    let (wkv, kv_norm) = (t.get(&format!("{a}.wkv.weight"))?, t.get(&format!("{a}.kv_norm.weight"))?);
    let kv_of = |row: &[f32], p: usize| {
        let mut kv = rms(&matvec(wkv, hd, c.hidden_size, row), Some(kv_norm), eps);
        rope(&mut kv, rot, p, &inv, false);
        kv
    };
    let lo = (pos + 1).saturating_sub(c.sliding_window);
    let window_keys: Vec<Vec<f32>> = (lo..=pos).map(|p| kv_of(&main_x[p], p)).collect();
    let block_pos: Vec<usize> = (0..x.len()).map(|i| pos + 1 + i).collect();
    let block_keys: Vec<Vec<f32>> = x.iter().enumerate().map(|(i, row)| kv_of(row, block_pos[i])).collect();
    let keys: Vec<&Vec<f32>> = window_keys.iter().chain(block_keys.iter()).collect();
    let q_a = t.get(&format!("{a}.wq_a.weight"))?;
    let q_norm = t.get(&format!("{a}.q_norm.weight"))?;
    let q_b = t.get(&format!("{a}.wq_b.weight"))?;
    let ql = q_norm.len();
    let sinks = t.get(&format!("{a}.attn_sink"))?;
    let mut queries = Vec::new();
    let mut attended_rows = Vec::new();
    for (i, row) in x.iter().enumerate() {
        let qr = rms(&matvec(q_a, ql, c.hidden_size, row), Some(q_norm), eps);
        let mut q = matvec(q_b, heads * hd, ql, &qr);
        let mut attended = vec![0f32; heads * hd];
        for h in 0..heads {
            let qh = &mut q[h * hd..(h + 1) * hd];
            rope(qh, rot, block_pos[i], &inv, false);
            let mut s: Vec<f32> = keys.iter().map(|k| qh.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f32>() * (hd as f32).powf(-0.5)).collect();
            s.push(sinks[h]);
            let top = s.iter().cloned().fold(f32::MIN, f32::max);
            let e: Vec<f32> = s.iter().map(|v| (v - top).exp()).collect();
            let sum: f32 = e.iter().sum();
            for (k, key) in keys.iter().enumerate() {
                for d in 0..hd {
                    attended[h * hd + d] += e[k] / sum * key[d];
                }
            }
        }
        queries.push(q);
        attended_rows.push(attended);
    }
    Ok(AttentionTrace { queries, window_keys, block_keys, sinks: sinks.to_vec(), scale: (hd as f32).powf(-0.5), attended: attended_rows })
}

pub fn block_attention(c: &BlockDraftConfig, t: &Tensors, layer: &str, x: &[Vec<f32>], main_x: &[Vec<f32>], pos: usize) -> Result<Vec<Vec<f32>>> {
    let trace = attention_trace(c, t, layer, x, main_x, pos)?;
    attention_out(c, t, layer, trace, pos)
}

pub fn attention_out(c: &BlockDraftConfig, t: &Tensors, layer: &str, trace: AttentionTrace, pos: usize) -> Result<Vec<Vec<f32>>> {
    let a = format!("{layer}.attn");
    let (heads, hd, rot) = (c.num_attention_heads, c.head_dim, c.qk_rope_head_dim);
    let inv = inv_freq(rot, c.rope_theta);
    let g = c.o_groups;
    let wo_a = t.get(&format!("{a}.wo_a.weight"))?;
    let wo_b = t.get(&format!("{a}.wo_b.weight"))?;
    let per_group = heads * hd / g;
    let o_rank = wo_a.len() / (g * per_group);
    let mut out = Vec::new();
    for (i, mut attended) in trace.attended.into_iter().enumerate() {
        for h in 0..heads {
            rope(&mut attended[h * hd..(h + 1) * hd], rot, pos + 1 + i, &inv, true);
        }
        let mut z = vec![0f32; g * o_rank];
        for gi in 0..g {
            for o in 0..o_rank {
                let w = &wo_a[(gi * o_rank + o) * per_group..(gi * o_rank + o + 1) * per_group];
                z[gi * o_rank + o] = w.iter().zip(&attended[gi * per_group..(gi + 1) * per_group]).map(|(a, b)| a * b).sum();
            }
        }
        out.push(matvec(wo_b, c.hidden_size, g * o_rank, &z));
    }
    Ok(out)
}

pub struct Round {
    pub ids: Vec<usize>,
    pub logits: Vec<Vec<f32>>,
    pub confidence: Vec<f32>,
    pub hidden: Vec<Vec<f32>>,
    pub base_logits: Vec<Vec<f32>>,
    pub markov_rank: usize,
    pub traces: Vec<AttentionTrace>,
}

pub fn draft_round(c: &BlockDraftConfig, t: &Tensors, taps: &[Vec<f32>], rows: usize, token: usize, pos: usize) -> Result<Round> {
    ensure!(taps.len() == c.targets.len(), "{} taps for {} target layers", taps.len(), c.targets.len());
    ensure!(pos < rows, "position {pos} is past the {rows} tapped rows");
    draft_window(c, t, taps, 0, token, pos)
}

pub fn window_start(c: &BlockDraftConfig, pos: usize) -> usize {
    (pos + 1).saturating_sub(c.sliding_window)
}

pub fn main_rows(c: &BlockDraftConfig, t: &Tensors, taps: &[Vec<f32>], first: usize, pos: usize) -> Result<Vec<Vec<f32>>> {
    let lo = window_start(c, pos);
    let h = c.hidden_size;
    let proj = t.get("mtp.0.main_proj.weight")?;
    let norm = t.get("mtp.0.main_norm.weight")?;
    Ok((0..=pos)
        .map(|r| {
            if r < lo {
                return Vec::new();
            }
            let at = r - first;
            let joined: Vec<f32> = taps.iter().flat_map(|tap| tap[at * h..(at + 1) * h].iter().cloned()).collect();
            rms(&matvec(proj, h, joined.len(), &joined), Some(norm), c.rms_norm_eps)
        })
        .collect())
}

pub fn draft_window(c: &BlockDraftConfig, t: &Tensors, taps: &[Vec<f32>], first: usize, token: usize, pos: usize) -> Result<Round> {
    draft_window_with(c, t, taps, first, token, pos, &mut |_, _| {})
}

fn flat(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

pub fn draft_window_with(c: &BlockDraftConfig, t: &Tensors, taps: &[Vec<f32>], first: usize, token: usize, pos: usize, sink: &mut dyn FnMut(&str, Vec<f32>)) -> Result<Round> {
    ensure!(taps.len() == c.targets.len(), "{} taps for {} target layers", taps.len(), c.targets.len());
    let lo = window_start(c, pos);
    ensure!(first <= lo, "tapped rows start at {first}, the window starts at {lo}");
    let (h, n, block) = (c.hidden_size, c.hc_mult, c.block);
    ensure!(taps.iter().all(|tap| tap.len() >= (pos + 1 - first) * h), "a tap holds fewer than {} rows", pos + 1 - first);
    let main_x = main_rows(c, t, taps, first, pos)?;
    sink("main_x", flat(&main_x[lo..]));
    let embed = t.get("embed.weight")?;
    let mut ids = vec![c.noise_token; block];
    ids[0] = token;
    let mut streams: Vec<Vec<f32>> = ids.iter().map(|id| (0..n).flat_map(|_| embed[id * h..(id + 1) * h].iter().cloned()).collect()).collect();
    sink("streams0", flat(&streams));
    let mut carry: Vec<Vec<f32>> = (0..block).map(|_| (0..n).map(|j| if j == 0 { 1.0 } else { 0.0 }).collect()).collect();
    let mut traces = Vec::new();
    for s in 0..c.layers {
        let layer = format!("mtp.{s}");
        let attn_norm = t.get(&format!("{layer}.attn_norm.weight"))?;
        let ffn_norm = t.get(&format!("{layer}.ffn_norm.weight"))?;
        let mixes: Vec<Mix> = streams.iter().map(|st| hc_mixes(c, t, &layer, "attn", st)).collect::<Result<_>>()?;
        sink(&format!("l{s}.streams_in"), flat(&streams));
        sink(&format!("l{s}.mix_attn"), mixes.iter().zip(&carry).flat_map(|(m, held)| held.iter().chain(&m.post).chain(&m.comb).copied().collect::<Vec<_>>()).collect());
        sink(&format!("l{s}.x_attn"), streams.iter().zip(&carry).flat_map(|(st, pre)| collapse(c, pre, st)).collect());
        let normed: Vec<Vec<f32>> = streams.iter().zip(&carry).map(|(st, pre)| rms(&collapse(c, pre, st), Some(attn_norm), c.rms_norm_eps)).collect();
        let trace = attention_trace(c, t, &layer, &normed, &main_x, pos)?;
        sink(&format!("l{s}.q"), flat(&trace.queries));
        sink(&format!("l{s}.peers"), flat(&trace.window_keys.iter().chain(trace.block_keys.iter()).cloned().collect::<Vec<_>>()));
        sink(&format!("l{s}.attn"), flat(&trace.attended));
        traces.push(AttentionTrace {
            queries: trace.queries.clone(),
            window_keys: trace.window_keys.clone(),
            block_keys: trace.block_keys.clone(),
            sinks: trace.sinks.clone(),
            scale: trace.scale,
            attended: trace.attended.clone(),
        });
        let y = attention_out(c, t, &layer, trace, pos)?;
        sink(&format!("l{s}.y"), flat(&y));
        sink(&format!("l{s}.x_post"), streams.iter().zip(&carry).zip(&y).flat_map(|((st, pre), y)| collapse(c, pre, st).iter().zip(y).map(|(a, b)| a + b).collect::<Vec<_>>()).collect());
        streams = streams.iter().zip(&mixes).zip(&y).map(|((st, mix), y)| expand(c, mix, y, st)).collect();
        sink(&format!("l{s}.streams_attn"), flat(&streams));
        carry = mixes.into_iter().map(|m| m.pre).collect();
        let mixes: Vec<Mix> = streams.iter().map(|st| hc_mixes(c, t, &layer, "ffn", st)).collect::<Result<_>>()?;
        sink(&format!("l{s}.mix_ffn"), mixes.iter().zip(&carry).flat_map(|(m, held)| held.iter().chain(&m.post).chain(&m.comb).copied().collect::<Vec<_>>()).collect());
        sink(&format!("l{s}.x_ffn"), streams.iter().zip(&carry).flat_map(|(st, pre)| collapse(c, pre, st)).collect());
        let mut next = Vec::new();
        let mut ffn = Vec::new();
        for (r, st) in streams.iter().enumerate() {
            let x = rms(&collapse(c, &carry[r], st), Some(ffn_norm), c.rms_norm_eps);
            let y = routed_ffn(c, t, &layer, &x)?;
            next.push(expand(c, &mixes[r], &y, st));
            ffn.push(y);
        }
        sink(&format!("l{s}.ffn_y"), flat(&ffn));
        streams = next;
        sink(&format!("l{s}.streams"), flat(&streams));
        carry = mixes.into_iter().map(|m| m.pre).collect();
    }
    let last = format!("mtp.{}", c.layers - 1);
    let rank = t.get(&format!("{last}.markov_head.embed.weight"))?.len() / c.vocab_size;
    let markov_embed = t.get(&format!("{last}.markov_head.embed.weight"))?;
    let markov_head = t.get(&format!("{last}.markov_head.head.weight"))?;
    let confidence_w = t.get(&format!("{last}.confidence_head.proj.weight"))?;
    let final_norm = t.get(&format!("{last}.norm.weight"))?;
    let head = t.get("head.weight")?;
    let mut out_ids = vec![token];
    let mut logits = Vec::new();
    let mut confidence = Vec::new();
    let mut hidden = Vec::new();
    let mut base_logits = Vec::new();
    for r in 0..block {
        let x = collapse(c, &carry[r], &streams[r]);
        let mut l = matvec(head, c.vocab_size, h, &rms(&x, Some(final_norm), c.rms_norm_eps));
        base_logits.push(l.clone());
        hidden.push(x.clone());
        let e = &markov_embed[out_ids[r] * rank..(out_ids[r] + 1) * rank];
        for (v, b) in l.iter_mut().zip(matvec(markov_head, c.vocab_size, rank, e)) {
            *v += b;
        }
        let joined: Vec<f32> = x.iter().chain(e.iter()).cloned().collect();
        confidence.push(joined.iter().zip(confidence_w).map(|(a, b)| a * b).sum());
        let best = l.iter().enumerate().fold((0, f32::MIN), |m, (i, v)| if *v > m.1 { (i, *v) } else { m }).0;
        out_ids.push(best);
        logits.push(l);
    }
    sink("hidden", flat(&hidden));
    sink("base_logits", flat(&base_logits));
    sink("logits", flat(&logits));
    sink("confidence", confidence.clone());
    Ok(Round { ids: out_ids, logits, confidence, hidden, base_logits, markov_rank: rank, traces })
}
