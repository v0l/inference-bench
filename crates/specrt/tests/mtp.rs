use specrt::runtime::{DecodeRow, Layout, Runtime, Sampling, SpecRow};
use specrt::spec::{Quant, Spec};
use std::path::{Path, PathBuf};

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn ref_dir() -> PathBuf {
    std::env::var_os("SPECRT_REF_DIR").map(PathBuf::from).unwrap_or_else(|| root().join("out"))
}

fn floats(name: &str) -> Vec<f32> {
    let bytes = std::fs::read(ref_dir().join(name)).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn meta(name: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(ref_dir().join(name)).unwrap()).unwrap()
}

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn spec(k: usize) -> Spec {
    let dir = root().join("tests/fixtures/tiny-qwen3.5-mtp");
    let mut s = Spec::from_hf_config(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    s.name = "tiny-qwen3.5-mtp".into();
    s.repo = dir.display().to_string();
    s.runtime.split_activations = Some(true);
    s.mtp.as_mut().unwrap().draft_tokens = k;
    s.mtp.as_mut().unwrap().graph = true;
    s.mtp.as_mut().unwrap().head_quant = Some(Quant::Bf16);
    s
}

const DRAFT_HEADS: [Quant; 2] = [Quant::Fp8Channel, Quant::Nvfp4G16];

fn spec_with_head(k: usize, head: Quant) -> Spec {
    let mut s = spec(k);
    s.mtp.as_mut().unwrap().head_quant = Some(head);
    s
}

#[test]
fn tiny_mtp_fixture_derives_an_mtp_block() {
    let s = spec(2);
    let m = s.mtp.clone().unwrap();
    assert_eq!((m.layers, m.draft_tokens, m.speculate), (1, 2, true));
    assert_eq!(s.kv_layers(), s.attention_layers() + 1);
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/reference.py tiny-mtp output"]
fn tiny_mtp_draft_logits_match_the_torch_reference() {
    let s = spec(2);
    let m = meta("tinymtp-prompt.json");
    let prompt = ids(&m["tokens"]);
    let mut rt = Runtime::load(&s, 512).unwrap();
    let (logits, drafts) = rt.mtp_prompt_logits(&prompt).unwrap();
    let want = floats("tinymtp-prompt.chain.bin");
    let err = max_abs(&logits, &want);
    let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    eprintln!("mtp chained draft logits max abs {err:e} (scale {scale})");
    assert!(err <= 1e-3 * scale.max(1.0), "{err}");
    assert_eq!(drafts[0] as u64, m["draft"].as_u64().unwrap());
    assert_eq!(drafts[1] as u64, m["chain_draft"].as_u64().unwrap());
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn drafts_after_speculative_steps_equal_drafts_from_a_fresh_prefill_of_the_same_prefix() {
    let s = spec(3);
    let ps = prompts();
    let want = plain_greedy(&s, &ps[..4]);
    let mut rt = Runtime::load_layout(&s, layout(1)).unwrap();
    tables(&mut rt, 1);
    let mut st = rt.stepper().unwrap();
    let mut fresh = Runtime::load_layout(&s, layout(1)).unwrap();
    tables(&mut fresh, 1);
    for (p, w) in ps.iter().zip(&want) {
        let mut out = vec![rt.prefill_slot(&mut st, 0, p, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()];
        for step in 0..6 {
            if step % 2 == 1 {
                let k = 3;
                let have = out.len();
                let mut d: Vec<u32> = (0..k).map(|j| w[have + j]).collect();
                d[step % k] = (d[step % k] + 1) % 1024;
                rt.set_drafts(0, &d).unwrap();
            }
            let row = SpecRow { slot: 0, token: *out.last().unwrap(), pos: p.len() + out.len() - 1, sampling: Sampling::GREEDY, step: out.len() as u32, max_accept: 3 };
            out.extend(rt.speculate(&[row]).unwrap().remove(0));
            let prefix: Vec<u32> = p.iter().chain(&out[..out.len() - 1]).copied().collect();
            let (_, again) = fresh.mtp_prompt_logits(&prefix).unwrap();
            assert_eq!(rt.drafts(0), again, "drafts after step {step} with {} tokens", out.len());
        }
    }
}

fn chi_square_of(counts: &[u64], probs: &[f64], total: u64) -> (f64, usize) {
    let mut chi = 0.0;
    let mut bins = 0usize;
    let (mut rest_obs, mut rest_exp) = (0.0, 0.0);
    for (c, p) in counts.iter().zip(probs) {
        let e = p * total as f64;
        if e >= 5.0 {
            chi += (*c as f64 - e).powi(2) / e;
            bins += 1;
        } else {
            rest_obs += *c as f64;
            rest_exp += e;
        }
    }
    if rest_exp > 0.0 {
        chi += (rest_obs - rest_exp).powi(2) / rest_exp.max(1e-9);
        bins += 1;
    }
    (chi, bins.saturating_sub(1))
}

fn softmax(row: &[f32], t: f32) -> Vec<f64> {
    let m = row.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
    let e: Vec<f64> = row.iter().map(|&v| (((v - m) / t) as f64).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

fn argmax_row(row: &[f64]) -> u32 {
    (0..row.len()).fold(0, |b, i| if row[i] > row[b] { i } else { b }) as u32
}

fn target_after(plain: &Spec, prefix: &[u32], t: f32) -> Vec<f64> {
    let mut rt = Runtime::load(plain, 512).unwrap();
    let l = rt.prompt_logits(prefix).unwrap();
    let vocab = plain.dims.vocab;
    softmax(&l[(prefix.len() - 1) * vocab..prefix.len() * vocab], t)
}

fn check_distribution(name: &str, counts: &[u64], target: &[f64], draft: u32, accepted: u64) {
    let total: u64 = counts.iter().sum();
    let (chi, dof) = chi_square_of(counts, target, total);
    let z = (chi - dof as f64) / (2.0 * dof.max(1) as f64).sqrt();
    let rate = accepted as f64 / total as f64;
    let p = target[draft as usize];
    eprintln!("{name}: {total} samples, chi-square {chi:.1} on {dof} dof (z {z:.2}), accept rate {rate:.3} for p(draft) {p:.3}");
    assert!(dof >= 3, "{name}: too few bins to test");
    assert!(z < 4.0, "{name}: the emitted token does not follow the target distribution");
    assert!((rate - p).abs() < 4.0 * (p * (1.0 - p) / total as f64).sqrt() + 1e-3, "{name}: accept rate {rate}, want {p}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn rejection_sampling_follows_the_target_distribution_at_both_draft_positions() {
    rejection_sampling_follows_the_target(spec(2));
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn rejection_sampling_follows_the_target_distribution_with_each_quantised_draft_head() {
    for head in DRAFT_HEADS {
        rejection_sampling_follows_the_target(spec_with_head(2, head));
    }
}

fn rejection_sampling_follows_the_target(s: Spec) {
    let t = 0.3f32;
    let p: Vec<u32> = prompt(3);
    let mut plain = s.clone();
    plain.mtp.as_mut().unwrap().speculate = false;
    let first = argmax_row(&target_after(&plain, &p, 1.0));
    let ext: Vec<u32> = p.iter().copied().chain([first]).collect();
    let target0 = target_after(&plain, &ext, t);
    let mode0 = argmax_row(&target0);
    let ext2: Vec<u32> = ext.iter().copied().chain([mode0]).collect();
    let target1 = target_after(&plain, &ext2, t);
    let mode1 = argmax_row(&target1);
    let runs = 4000u64;
    let vocab = s.dims.vocab;
    let mut rt = Runtime::load_layout(&s, layout(1)).unwrap();
    tables(&mut rt, 1);
    let mut st = rt.stepper().unwrap();
    let low = (mode0 + 1) % vocab as u32;
    for (d0, name) in [(mode0, "position 0, the mode drafted"), (low, "position 0, another token drafted")] {
        let mut c0 = vec![0u64; vocab];
        let mut c1 = vec![0u64; vocab];
        let (mut a0, mut a1) = (0u64, 0u64);
        for seed in 0..runs {
            rt.prefill_slot(&mut st, 0, &p, 0, None).unwrap();
            rt.set_drafts(0, &[d0, mode1]).unwrap();
            let sampling = Sampling::new(t, (seed as u32).wrapping_mul(2654435761).wrapping_add(17));
            let row = SpecRow { slot: 0, token: first, pos: p.len(), sampling, step: 1, max_accept: 2 };
            let out = rt.speculate(&[row]).unwrap().remove(0);
            c0[out[0] as usize] += 1;
            a0 += u64::from(out.len() >= 2);
            if d0 == mode0 && out.len() >= 2 {
                c1[out[1] as usize] += 1;
                a1 += u64::from(out.len() == 3);
            }
        }
        check_distribution(name, &c0, &target0, d0, a0);
        if d0 == mode0 {
            check_distribution("position 1 after accepting position 0", &c1, &target1, mode1, a1);
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn scheduled_speculation_matches_single_sequence_greedy_and_counts_drafts() {
    use specrt::sched::{Config, Event, GpuExecutor, Request, Scheduler};
    let s = spec(2);
    let ps: Vec<Vec<u32>> = (0..12).map(|i| prompt(i * 3 + 1)).collect();
    let want = plain_greedy(&s, &ps);
    for cap in [None, Some(3)] {
        let mut sp = s.clone();
        sp.mtp.as_mut().unwrap().max_batch = cap;
        let pages = 512usize.div_ceil(specrt::codegen::PAGE);
        let lay = Layout { max_ctx: 512, slots: 6, kv_blocks: 6 * pages, prefill_chunk: 64, kv_planes: 1, kv_headroom: 0, state_on_demand: true };
        let rt = Runtime::load_layout(&sp, lay).unwrap();
        let mut sched = Scheduler::new(GpuExecutor::new(rt).unwrap(), Config { max_num_seqs: 6, max_batched_tokens: 128, ..Config::default() });
        let ids: Vec<u64> = ps
            .iter()
            .map(|p| sched.submit(Request { prompt: p.clone(), max_tokens: NEW, sampling: Sampling::GREEDY, stop: vec![], salt: String::new(), media: Vec::new(), grammar: None }).unwrap())
            .collect();
        let mut got: std::collections::HashMap<u64, Vec<u32>> = Default::default();
        let (mut drafted, mut accepted) = (0, 0);
        while !sched.idle() {
            let mut events = Vec::new();
            let r = sched.step(&mut events).unwrap();
            drafted += r.drafted;
            accepted += r.accepted;
            for e in events {
                if let Event::Token { id, token } = e {
                    got.entry(id).or_default().push(token);
                }
            }
        }
        let stats = sched.exec.rt.spec_stats();
        eprintln!("cap {cap:?}: {} speculative steps, drafted {drafted}, accepted {accepted}", stats.steps);
        assert!(stats.steps > 0 && drafted as u64 == stats.drafted);
        let pos = stats.position_accepted;
        assert_eq!(pos.iter().sum::<u64>(), stats.accepted);
        assert_eq!(pos.iter().sum::<u64>(), accepted as u64);
        assert!(pos[0] <= stats.rows && pos[1] <= pos[0] && pos[2] == 0 && pos[3] == 0, "{pos:?} of {} rows", stats.rows);
        let ordered: Vec<Vec<u32>> = ids.iter().map(|id| got[id].clone()).collect();
        check(&format!("scheduled, cap {cap:?}"), &ordered, &want);
        assert_eq!(sched.blocks_used(), 0);
    }
}

const PROMPTS: usize = 20;
const NEW: usize = 128;

fn prompt(i: usize) -> Vec<u32> {
    let len = 5 + (i * 37) % 120;
    (0..len as u32).map(|j| (j * 131 + i as u32 * 977 + 7) % 1024).collect()
}

fn layout(slots: usize) -> Layout {
    let pages = 512usize.div_ceil(specrt::codegen::PAGE);
    Layout { max_ctx: 512, slots, kv_blocks: slots * pages, prefill_chunk: 128, kv_planes: 1, kv_headroom: 0, state_on_demand: false }
}

fn tables(rt: &mut Runtime, slots: usize) {
    let pages = 512usize.div_ceil(specrt::codegen::PAGE) as u32;
    for s in 0..slots {
        let blocks: Vec<u32> = (0..pages).map(|p| (s as u32 * pages + p * 7) % (slots as u32 * pages)).collect();
        rt.set_block_table(s, &blocks).unwrap();
    }
}

fn plain_greedy(s: &Spec, prompts: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let mut plain = s.clone();
    plain.mtp.as_mut().unwrap().speculate = false;
    let mut rt = Runtime::load_layout(&plain, layout(1)).unwrap();
    tables(&mut rt, 1);
    let mut st = rt.stepper().unwrap();
    prompts
        .iter()
        .map(|p| {
            let mut out = vec![rt.prefill_slot(&mut st, 0, p, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()];
            while out.len() < NEW {
                let row = DecodeRow { slot: 0, token: *out.last().unwrap(), pos: p.len() + out.len() - 1, sampling: Sampling::GREEDY, step: out.len() as u32 };
                out.push(rt.decode(&mut st, &[row]).unwrap()[0]);
            }
            out
        })
        .collect()
}

fn plain_sampled(s: &Spec, prompts: &[Vec<u32>], t: f32) -> Vec<Vec<u32>> {
    let mut plain = s.clone();
    plain.mtp.as_mut().unwrap().speculate = false;
    let mut rt = Runtime::load_layout(&plain, layout(1)).unwrap();
    tables(&mut rt, 1);
    let mut st = rt.stepper().unwrap();
    prompts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let sampling = Sampling::new(t, 1000 + i as u32);
            let mut out = vec![rt.prefill_slot(&mut st, 0, p, 0, Some((sampling, 0))).unwrap().unwrap()];
            while out.len() < NEW {
                let row = DecodeRow { slot: 0, token: *out.last().unwrap(), pos: p.len() + out.len() - 1, sampling, step: out.len() as u32 };
                out.push(rt.decode(&mut st, &[row]).unwrap()[0]);
            }
            out
        })
        .collect()
}

fn speculative_sampled(s: &Spec, prompts: &[Vec<u32>], want: &[Vec<u32>], t: f32, wrong: bool) -> (Vec<Vec<u32>>, u64) {
    let k = s.mtp.as_ref().unwrap().draft_tokens;
    let mut rt = Runtime::load_layout(s, layout(1)).unwrap();
    tables(&mut rt, 1);
    let mut st = rt.stepper().unwrap();
    let mut outs = Vec::new();
    for (i, (p, w)) in prompts.iter().zip(want).enumerate() {
        let sampling = Sampling::new(t, 1000 + i as u32);
        let mut out = vec![rt.prefill_slot(&mut st, 0, p, 0, Some((sampling, 0))).unwrap().unwrap()];
        while out.len() < NEW {
            let have = out.len();
            if wrong {
                let mut d: Vec<u32> = (0..k).map(|j| w.get(have + j).copied().unwrap_or(0)).collect();
                let at = (have + i) % (k + 1);
                if at < k {
                    d[at] = (d[at] + 1) % 1024;
                }
                rt.set_drafts(0, &d).unwrap();
            }
            let row = SpecRow { slot: 0, token: *out.last().unwrap(), pos: p.len() + have - 1, sampling, step: have as u32, max_accept: NEW - have - 1 };
            out.extend(rt.speculate(&[row]).unwrap().remove(0));
        }
        out.truncate(NEW);
        outs.push(out);
    }
    (outs, rt.spec_stats().accepted)
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn speculative_sampling_is_identical_to_plain_sampling() {
    let ps = prompts();
    for t in [0.3f32, 1.0] {
        for k in 1..=3 {
            let s = spec(k);
            let want = plain_sampled(&s, &ps, t);
            let (got, accepted) = speculative_sampled(&s, &ps, &want, t, false);
            eprintln!("T {t}, k = {k}, MTP drafts: accepted {accepted}");
            check(&format!("MTP drafts, T {t}, k = {k}"), &got, &want);
            let (got, _) = speculative_sampled(&s, &ps, &want, t, true);
            check(&format!("wrong drafts, T {t}, k = {k}"), &got, &want);
        }
    }
}

fn cached_turns(s: &Spec, cache: bool) -> (Vec<Vec<u32>>, Vec<usize>, usize) {
    use specrt::sched::{Config, Event, GpuExecutor, Request, Scheduler};
    use specrt::spec::PrefixCacheOptions;
    let lay = Layout { max_ctx: 512, slots: 3, kv_blocks: 3 * 32, prefill_chunk: 64, kv_planes: 1, kv_headroom: 0, state_on_demand: true };
    let rt = Runtime::load_layout(s, lay).unwrap();
    let prefix_cache = PrefixCacheOptions { enabled: cache, snapshot_interval: 32, max_snapshots: 8, max_blocks: 0, async_snapshots: true };
    let mut sched = Scheduler::new(GpuExecutor::new(rt).unwrap(), Config { max_num_seqs: 3, max_batched_tokens: 128, prefix_cache, ..Config::default() });
    let mut prompt = prompt(5);
    let (mut outs, mut cached) = (Vec::new(), Vec::new());
    for turn in 0..4u32 {
        let id = sched.submit(Request { prompt: prompt.clone(), max_tokens: 24, sampling: Sampling::GREEDY, stop: vec![], salt: String::new(), media: Vec::new(), grammar: None }).unwrap();
        let mut got = Vec::new();
        while !sched.idle() {
            let mut events = Vec::new();
            sched.step(&mut events).unwrap();
            for e in events {
                match e {
                    Event::Token { id: i, token } if i == id => got.push(token),
                    Event::Finished { id: i, cached_tokens, .. } if i == id => cached.push(cached_tokens),
                    _ => {}
                }
            }
        }
        prompt.extend(&got);
        prompt.extend((0..17u32).map(|j| (j * 53 + turn * 31 + 9) % 1024));
        outs.push(got);
    }
    (outs, cached, sched.exec.rt.spec_stats().steps as usize)
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_prefix_cache_hit_with_speculation_on_gives_the_output_of_a_run_without_the_cache() {
    let s = spec(2);
    let (off, off_cached, off_steps) = cached_turns(&s, false);
    let (on, on_cached, on_steps) = cached_turns(&s, true);
    assert!(off_steps > 0 && on_steps > 0, "speculation ran");
    assert_eq!(off_cached, vec![0, 0, 0, 0]);
    assert_eq!(on, off, "greedy output with the cache equals the run without it");
    assert_eq!(on_cached[0], 0);
    assert!(on_cached[1..].iter().all(|&c| c > 0), "every next turn hit the previous one: {on_cached:?}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_cached_state_includes_the_draft_layer_kv_and_pending_hidden() {
    let s = spec(2);
    let (off, _, _) = cached_turns(&s, false);
    let mut sync = s.clone();
    sync.runtime.prefix_cache.async_snapshots = false;
    let (on_sync, cached, _) = cached_turns(&sync, true);
    assert_eq!(on_sync, off);
    assert!(cached[1..].iter().all(|&c| c > 0));
}

enum Drafts {
    Mtp,
    Oracle(usize),
    Wrong(usize),
    Random(u64),
}

fn speculative_greedy(s: &Spec, prompts: &[Vec<u32>], want: &[Vec<u32>], drafts: Drafts, batch: usize) -> (Vec<Vec<u32>>, f64) {
    let (outs, mean, _) = speculative_run(s, prompts, want, drafts, batch);
    (outs, mean)
}

fn speculative_run(s: &Spec, prompts: &[Vec<u32>], want: &[Vec<u32>], drafts: Drafts, batch: usize) -> (Vec<Vec<u32>>, f64, specrt::runtime::SpecStats) {
    speculative_run_mode(s, prompts, want, drafts, batch, true)
}

fn speculative_run_mode(s: &Spec, prompts: &[Vec<u32>], want: &[Vec<u32>], drafts: Drafts, batch: usize, graphs: bool) -> (Vec<Vec<u32>>, f64, specrt::runtime::SpecStats) {
    let k = s.mtp.as_ref().unwrap().draft_tokens;
    let mut rt = Runtime::load_layout(s, layout(batch)).unwrap();
    rt.set_speculative_graphs(graphs);
    tables(&mut rt, batch);
    let mut st = rt.stepper().unwrap();
    let mut outs = Vec::new();
    let mut rng = match drafts {
        Drafts::Random(seed) => seed,
        _ => 1,
    };
    for group in prompts.chunks(batch).zip(want.chunks(batch)) {
        let (ps, ws) = group;
        let mut out: Vec<Vec<u32>> = Vec::new();
        for (slot, p) in ps.iter().enumerate() {
            out.push(vec![rt.prefill_slot(&mut st, slot, p, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()]);
        }
        loop {
            let live: Vec<usize> = (0..ps.len()).filter(|&i| out[i].len() < NEW).collect();
            if live.is_empty() {
                break;
            }
            for &i in &live {
                let have = out[i].len();
                let forced: Option<Vec<u32>> = match drafts {
                    Drafts::Mtp => None,
                    Drafts::Oracle(wrong_at) | Drafts::Wrong(wrong_at) => {
                        let mut d: Vec<u32> = (0..k).map(|j| ws[i].get(have + j).copied().unwrap_or(0)).collect();
                        let at = if let Drafts::Wrong(_) = drafts { (have + i) % (k + 1) } else { wrong_at };
                        if at < k {
                            d[at] = (d[at] + 1) % 1024;
                        }
                        Some(d)
                    }
                    Drafts::Random(_) => Some(
                        (0..k)
                            .map(|_| {
                                rng ^= rng << 13;
                                rng ^= rng >> 7;
                                rng ^= rng << 17;
                                (rng % 1024) as u32
                            })
                            .collect(),
                    ),
                };
                if let Some(d) = forced {
                    rt.set_drafts(i, &d).unwrap();
                }
            }
            let rows: Vec<SpecRow> = live
                .iter()
                .map(|&i| SpecRow {
                    slot: i,
                    token: *out[i].last().unwrap(),
                    pos: ps[i].len() + out[i].len() - 1,
                    sampling: Sampling::GREEDY,
                    step: out[i].len() as u32,
                    max_accept: NEW - out[i].len() - 1,
                })
                .collect();
            let emitted = rt.speculate(&rows).unwrap();
            for (&i, e) in live.iter().zip(emitted) {
                out[i].extend(e);
            }
        }
        for o in &mut out {
            o.truncate(NEW);
        }
        outs.extend(out);
    }
    let st = rt.spec_stats();
    let mean = 1.0 + st.accepted as f64 / st.rows.max(1) as f64;
    (outs, if st.drafted == 0 { 0.0 } else { mean }, st)
}

fn check(name: &str, got: &[Vec<u32>], want: &[Vec<u32>]) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let first = g.iter().zip(w).position(|(a, b)| a != b);
        assert_eq!(g, w, "{name}: prompt {i} differs first at token {first:?}");
    }
}

fn prompts() -> Vec<Vec<u32>> {
    (0..PROMPTS).map(prompt).collect()
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn speculative_greedy_is_identical_to_plain_greedy_for_128_tokens_over_20_prompts() {
    for k in 1..=3 {
        let s = spec(k);
        let ps = prompts();
        let want = plain_greedy(&s, &ps);
        let (got, mean) = speculative_greedy(&s, &ps, &want, Drafts::Mtp, 1);
        eprintln!("k = {k}: mean acceptance length {mean:.3} with the MTP drafts");
        check(&format!("MTP drafts, k = {k}"), &got, &want);
        let (got, mean) = speculative_greedy(&s, &ps, &want, Drafts::Oracle(k), 1);
        assert!(mean > k as f64 + 0.8, "oracle drafts accept almost everything: {mean}");
        check(&format!("oracle drafts, k = {k}"), &got, &want);
        for at in 0..k {
            let (got, _) = speculative_greedy(&s, &ps, &want, Drafts::Oracle(at), 1);
            check(&format!("draft {at} forced wrong, k = {k}"), &got, &want);
        }
        let (got, _) = speculative_greedy(&s, &ps, &want, Drafts::Wrong(0), 1);
        check(&format!("rejection position rotating, k = {k}"), &got, &want);
        let (got, mean) = speculative_greedy(&s, &ps, &want, Drafts::Random(k as u64 * 77 + 1), 1);
        assert!(mean < 1.1, "random drafts are almost always rejected: {mean}");
        check(&format!("random drafts, k = {k}"), &got, &want);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn speculative_greedy_is_identical_to_plain_greedy_with_each_quantised_draft_head() {
    let ps = prompts();
    for head in DRAFT_HEADS {
        for k in 1..=3 {
            let s = spec_with_head(k, head);
            let want = plain_greedy(&s, &ps);
            for batch in [1, 4] {
                let (got, mean) = speculative_greedy(&s, &ps, &want, Drafts::Mtp, batch);
                eprintln!("{head:?} draft head, k = {k}, batch {batch}: mean acceptance length {mean:.3}");
                check(&format!("{head:?} draft head, k = {k}, batch {batch}"), &got, &want);
            }
            let (got, _) = speculative_greedy(&s, &ps, &want, Drafts::Wrong(0), 1);
            check(&format!("{head:?} draft head, rejection position rotating, k = {k}"), &got, &want);
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_draft_head_never_touches_the_target_logits() {
    let base = spec(2);
    let p = prompt(5);
    let want = Runtime::load(&base, 512).unwrap().prompt_logits(&p).unwrap();
    for head in DRAFT_HEADS {
        let s = spec_with_head(2, head);
        let mut rt = Runtime::load(&s, 512).unwrap();
        let got = rt.prompt_logits(&p).unwrap();
        assert!(want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "{head:?} draft head changed the target logits");
        let (draft_logits, _) = rt.mtp_prompt_logits(&p).unwrap();
        let (base_logits, _) = Runtime::load(&base, 512).unwrap().mtp_prompt_logits(&p).unwrap();
        assert!(draft_logits.iter().zip(&base_logits).any(|(a, b)| a.to_bits() != b.to_bits()), "{head:?} draft head is not used for draft logits");
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn batched_speculation_with_different_accept_counts_matches_plain_greedy() {
    let s = spec(2);
    let ps = prompts();
    let want = plain_greedy(&s, &ps);
    for batch in [4, 5, 8] {
        let (got, mean) = speculative_greedy(&s, &ps, &want, Drafts::Mtp, batch);
        eprintln!("batch {batch}: mean acceptance length {mean:.3}");
        check(&format!("batch {batch}"), &got, &want);
        let (got, _) = speculative_greedy(&s, &ps, &want, Drafts::Wrong(0), batch);
        check(&format!("batch {batch}, staggered rejections"), &got, &want);
        let (got, mean) = speculative_greedy(&s, &ps, &want, Drafts::Oracle(2), batch);
        assert!(mean > 2.8, "oracle drafts in a batch: {mean}");
        check(&format!("batch {batch}, oracle drafts"), &got, &want);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn per_position_acceptance_counts_follow_the_forced_wrong_draft_position() {
    let s = spec(2);
    let ps: Vec<Vec<u32>> = prompts().into_iter().take(4).collect();
    let want = plain_greedy(&s, &ps);
    let (_, _, all) = speculative_run(&s, &ps, &want, Drafts::Oracle(2), 1);
    let capped = 2 * ps.len() as u64;
    assert!(all.position_accepted[0] + capped >= all.rows && all.position_accepted[1] + capped >= all.rows, "{all:?}");
    let (_, _, second_wrong) = speculative_run(&s, &ps, &want, Drafts::Oracle(1), 1);
    assert!(second_wrong.position_accepted[0] + capped >= second_wrong.rows, "{second_wrong:?}");
    assert_eq!(second_wrong.position_accepted[1], 0);
    let (_, _, first_wrong) = speculative_run(&s, &ps, &want, Drafts::Oracle(0), 1);
    assert_eq!(first_wrong.position_accepted, [0; 4]);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn eager_speculation_matches_plain_greedy_alone_and_in_a_batch() {
    let s = spec(2);
    let ps = prompts();
    let want = plain_greedy(&s, &ps);
    for batch in [1, 3] {
        let (got, _, _) = speculative_run_mode(&s, &ps, &want, Drafts::Mtp, batch, false);
        check(&format!("eager, batch {batch}"), &got, &want);
        let (got, _, _) = speculative_run_mode(&s, &ps, &want, Drafts::Wrong(0), batch, false);
        check(&format!("eager, batch {batch}, staggered rejections"), &got, &want);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_snapshot_taken_right_after_a_speculative_round_holds_the_committed_state() {
    let s = spec(2);
    let ps: Vec<Vec<u32>> = prompts().into_iter().take(4).collect();
    let want = plain_greedy(&s, &ps);
    for blocking in [true, false] {
        let mut rt = Runtime::load_layout(&s, layout(1)).unwrap();
        tables(&mut rt, 1);
        let mut st = rt.stepper().unwrap();
        for (i, (p, w)) in ps.iter().zip(&want).enumerate() {
            let mut out = vec![rt.prefill_slot(&mut st, 0, p, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()];
            for _ in 0..3 + i {
                let row = SpecRow { slot: 0, token: *out.last().unwrap(), pos: p.len() + out.len() - 1, sampling: Sampling::GREEDY, step: out.len() as u32, max_accept: NEW - out.len() - 1 };
                out.extend(rt.speculate(&[row]).unwrap().remove(0));
            }
            let snap = if blocking { rt.snapshot_state_blocking(0).unwrap() } else { rt.snapshot_state(0).unwrap() };
            let at = out.len();
            for _ in 0..3 {
                let row = SpecRow { slot: 0, token: *out.last().unwrap(), pos: p.len() + out.len() - 1, sampling: Sampling::GREEDY, step: out.len() as u32, max_accept: NEW - out.len() - 1 };
                out.extend(rt.speculate(&[row]).unwrap().remove(0));
            }
            out.truncate(at);
            rt.restore_state(0, &snap).unwrap();
            while out.len() < NEW {
                let row = DecodeRow { slot: 0, token: *out.last().unwrap(), pos: p.len() + out.len() - 1, sampling: Sampling::GREEDY, step: out.len() as u32 };
                out.push(rt.decode(&mut st, &[row]).unwrap()[0]);
            }
            check(&format!("prompt {i}, blocking {blocking}"), &[out], std::slice::from_ref(w));
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn plain_decode_after_speculation_in_the_same_slot_matches_plain_greedy() {
    for defer in [true, false] {
        plain_decode_after_speculation(defer);
    }
}

fn plain_decode_after_speculation(defer: bool) {
    let mut s = spec(2);
    s.mtp.as_mut().unwrap().defer_commit = defer;
    let ps: Vec<Vec<u32>> = prompts().into_iter().take(6).collect();
    let want = plain_greedy(&s, &ps);
    let mut rt = Runtime::load_layout(&s, layout(3)).unwrap();
    tables(&mut rt, 3);
    let mut st = rt.stepper().unwrap();
    for (g, (ps, ws)) in ps.chunks(3).zip(want.chunks(3)).enumerate() {
        let mut out: Vec<Vec<u32>> = ps.iter().enumerate().map(|(i, p)| vec![rt.prefill_slot(&mut st, i, p, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()]).collect();
        let mut round = 0;
        while out.iter().any(|o| o.len() < NEW) {
            let live: Vec<usize> = (0..ps.len()).filter(|&i| out[i].len() < NEW).collect();
            let speculating: Vec<usize> = live.iter().copied().filter(|&i| (round + i) % 3 != 0).collect();
            let plain: Vec<usize> = live.iter().copied().filter(|i| !speculating.contains(i)).collect();
            if !speculating.is_empty() {
                let rows: Vec<SpecRow> = speculating
                    .iter()
                    .map(|&i| SpecRow {
                        slot: i,
                        token: *out[i].last().unwrap(),
                        pos: ps[i].len() + out[i].len() - 1,
                        sampling: Sampling::GREEDY,
                        step: out[i].len() as u32,
                        max_accept: NEW - out[i].len() - 1,
                    })
                    .collect();
                for (&i, e) in speculating.iter().zip(rt.speculate(&rows).unwrap()) {
                    out[i].extend(e);
                }
            }
            if !plain.is_empty() {
                let rows: Vec<DecodeRow> =
                    plain.iter().map(|&i| DecodeRow { slot: i, token: *out[i].last().unwrap(), pos: ps[i].len() + out[i].len() - 1, sampling: Sampling::GREEDY, step: out[i].len() as u32 }).collect();
                for (&i, t) in plain.iter().zip(rt.decode(&mut st, &rows).unwrap()) {
                    out[i].push(t);
                }
            }
            round += 1;
        }
        for o in &mut out {
            o.truncate(NEW);
        }
        check(&format!("group {g}, defer {defer}"), &out, ws);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_speculative_round_synchronises_the_stream_at_most_once() {
    let s = spec(2);
    let ps = prompts();
    for graphs in [true, false] {
        let mut rt = Runtime::load_layout(&s, layout(3)).unwrap();
        tables(&mut rt, 3);
        rt.set_speculative_graphs(graphs);
        let mut st = rt.stepper().unwrap();
        let mut out: Vec<Vec<u32>> = (0..3).map(|i| vec![rt.prefill_slot(&mut st, i, &ps[i], 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()]).collect();
        for round in 0..8 {
            let rows: Vec<SpecRow> = (0..3)
                .map(|i| SpecRow { slot: i, token: *out[i].last().unwrap(), pos: ps[i].len() + out[i].len() - 1, sampling: Sampling::GREEDY, step: out[i].len() as u32, max_accept: 2 })
                .collect();
            let before = rt.stream_syncs();
            let emitted = rt.speculate(&rows).unwrap();
            let used = rt.stream_syncs() - before;
            assert!(used <= 1, "graphs {graphs}, round {round}: {used} synchronisations");
            for (i, e) in emitted.into_iter().enumerate() {
                out[i].extend(e);
            }
        }
        let sizes = rt.captured_speculation_sizes();
        assert_eq!(sizes, if graphs { vec![4] } else { Vec::new() });
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn speculation_with_fp8_kv_is_identical_to_plain_greedy_with_fp8_kv() {
    let mut s = spec(2);
    s.runtime.kv_dtype = specrt::spec::KvDtype::Fp8;
    let ps = prompts();
    let want = plain_greedy(&s, &ps);
    for batch in [1, 4] {
        let (got, mean) = speculative_greedy(&s, &ps, &want, Drafts::Mtp, batch);
        eprintln!("fp8 kv, batch {batch}: mean acceptance length {mean:.3}");
        check(&format!("fp8 kv, batch {batch}"), &got, &want);
        let (got, _) = speculative_greedy(&s, &ps, &want, Drafts::Wrong(0), batch);
        check(&format!("fp8 kv, batch {batch}, staggered rejections"), &got, &want);
        let (got, mean) = speculative_greedy(&s, &ps, &want, Drafts::Oracle(2), batch);
        assert!(mean > 2.8, "oracle drafts: {mean}");
        check(&format!("fp8 kv, batch {batch}, oracle drafts"), &got, &want);
    }
}

fn moe_spec(k: usize) -> Spec {
    let dir = root().join("tests/fixtures/tiny-qwen3.5-moe-mtp");
    let mut s = Spec::from_hf_config(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    s.name = "tiny-qwen3.5-moe-mtp".into();
    s.repo = dir.display().to_string();
    s.runtime.split_activations = Some(true);
    s.mtp.as_mut().unwrap().draft_tokens = k;
    s.mtp.as_mut().unwrap().graph = true;
    s.mtp.as_mut().unwrap().head_quant = Some(Quant::Bf16);
    s
}

#[test]
fn moe_with_an_mtp_layer_is_runnable() {
    let s = moe_spec(2);
    assert!(s.moe.is_some() && s.speculative().is_some());
    s.runnable().unwrap();
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn moe_speculative_greedy_is_identical_to_plain_greedy() {
    for k in 1..=2 {
        let s = moe_spec(k);
        let ps: Vec<Vec<u32>> = (0..6).map(prompt).collect();
        let want = plain_greedy(&s, &ps);
        let (got, mean) = speculative_greedy(&s, &ps, &want, Drafts::Mtp, 1);
        eprintln!("moe k = {k}: mean acceptance length {mean:.3}");
        check(&format!("moe MTP drafts, k = {k}"), &got, &want);
        let (got, mean) = speculative_greedy(&s, &ps, &want, Drafts::Oracle(k), 4);
        assert!(mean > k as f64 + 0.8, "{mean}");
        check(&format!("moe oracle drafts, k = {k}"), &got, &want);
    }
}

fn spec_rows(out: &[Vec<u32>], slots: &[usize], lens: &[usize]) -> Vec<SpecRow> {
    slots
        .iter()
        .enumerate()
        .map(|(j, &s)| SpecRow { slot: s, token: *out[j].last().unwrap(), pos: lens[j] + out[j].len() - 1, sampling: Sampling::GREEDY, step: out[j].len() as u32, max_accept: 100 })
        .collect()
}

fn mixed_trace(fused: bool, k: usize) -> (Vec<Vec<u32>>, Vec<Vec<u32>>, u32) {
    let s = spec(k);
    let mut rt = Runtime::load_layout(&s, layout(4)).unwrap();
    tables(&mut rt, 4);
    let mut st = rt.stepper().unwrap();
    let decoders = [0usize, 1];
    let ps: Vec<Vec<u32>> = decoders.iter().map(|&i| prompt(i + 3)).collect();
    let lens: Vec<usize> = ps.iter().map(Vec::len).collect();
    let mut out: Vec<Vec<u32>> = ps.iter().zip(decoders).map(|(p, slot)| vec![rt.prefill_slot(&mut st, slot, p, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()]).collect();
    let long = prompt(9);
    let chunks = [(0usize, &long[..40]), (40, &long[40..])];
    let mut first = None;
    for (start, chunk) in chunks {
        let last = start + chunk.len() == long.len();
        let sample = last.then_some((Sampling::GREEDY, 0));
        let rows = spec_rows(&out, &decoders, &lens);
        let (emitted, t) = if fused {
            let part = specrt::runtime::PrefillPart { slot: 3, tokens: chunk, start, sample };
            rt.fused_speculate(&mut st, &rows, k, part).unwrap()
        } else {
            let e = rt.speculate_k(&rows, k).unwrap();
            (e, rt.prefill_slot(&mut st, 3, chunk, start, sample).unwrap())
        };
        for (o, e) in out.iter_mut().zip(emitted) {
            o.extend(e);
        }
        first = t.or(first);
    }
    let mut all = decoders.to_vec();
    all.push(3);
    let mut lens3 = lens.clone();
    lens3.push(long.len());
    out.push(vec![first.unwrap()]);
    for _ in 0..8 {
        let rows = spec_rows(&out, &all, &lens3);
        for (o, e) in out.iter_mut().zip(rt.speculate(&rows).unwrap()) {
            o.extend(e);
        }
    }
    let drafts = all.iter().map(|&s| rt.drafts(s)).collect();
    (out, drafts, first.unwrap())
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_fused_speculative_step_with_a_prompt_chunk_is_identical_to_the_split_steps() {
    for k in 1..=2 {
        let split = mixed_trace(false, k);
        let fused = mixed_trace(true, k);
        assert_eq!(fused.2, split.2, "first token, k = {k}");
        assert_eq!(fused.0, split.0, "tokens, k = {k}");
        assert_eq!(fused.1, split.1, "drafts, k = {k}");
    }
}
