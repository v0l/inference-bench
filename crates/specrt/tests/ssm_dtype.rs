use specrt::runtime::{DecodeRow, Layout, Runtime, Sampling, SpecRow};
use specrt::spec::{Quant, Spec, SsmDtype};
use std::path::{Path, PathBuf};

const HALF: [SsmDtype; 2] = [SsmDtype::Bf16, SsmDtype::F16];

fn fixture_dir(dir: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(dir)
}

fn spec_for(dir: &str, dtype: SsmDtype) -> Spec {
    let json = std::fs::read_to_string(fixture_dir(dir).join("config.json")).unwrap();
    let mut s = Spec::from_hf_config(&json).unwrap();
    s.name = dir.into();
    s.repo = fixture_dir(dir).display().to_string();
    s.runtime.split_activations = Some(true);
    s.runtime.ssm_dtype = dtype;
    if let Some(m) = s.mtp.as_mut() {
        m.head_quant = Some(Quant::Bf16);
        m.graph = true;
    }
    s
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let m = x.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let z = x.iter().map(|v| (*v as f64 - m).exp()).sum::<f64>().ln();
    x.iter().map(|v| *v as f64 - m - z).collect()
}

fn kl(reference: &[f32], got: &[f32]) -> f64 {
    let (p, q) = (log_softmax(reference), log_softmax(got));
    p.iter().zip(&q).map(|(lp, lq)| lp.exp() * (lp - lq)).sum()
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn tokens(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 7) % 1024).collect()
}

fn layout(max_ctx: usize, slots: usize) -> Layout {
    let pages = max_ctx.div_ceil(specrt::codegen::PAGE);
    Layout { max_ctx, slots, kv_blocks: slots * pages, prefill_chunk: 512, kv_planes: 1, kv_headroom: 0, state_on_demand: false }
}

fn load(s: &Spec, max_ctx: usize, slots: usize) -> Runtime {
    let mut rt = Runtime::load_layout(s, layout(max_ctx, slots)).unwrap();
    let pages = max_ctx.div_ceil(specrt::codegen::PAGE) as u32;
    for slot in 0..slots {
        rt.set_block_table(slot, &(0..pages).map(|p| slot as u32 * pages + p).collect::<Vec<_>>()).unwrap();
    }
    rt
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_16_bit_state_tracks_the_f32_state_through_prefill_and_decode() {
    let prompt = tokens(1024, 3);
    let tail = tokens(64, 11);
    for dir in ["tiny-qwen3.5", "tiny-qwen3.5-27b"] {
        let run = |d: SsmDtype| {
            let mut rt = load(&spec_for(dir, d), 2048, 1);
            let logits = rt.prefill_then_decode(&prompt, &tail).unwrap();
            (logits, rt.linear_states().unwrap())
        };
        let (base, base_state) = run(SsmDtype::F32);
        let vocab = base.len() / (tail.len() + 1);
        let scale = base_state.state.iter().fold(0f32, |m, v| m.max(v.abs()));
        for d in HALF {
            let (got, state) = run(d);
            assert_eq!(state.state.len(), base_state.state.len());
            let err = max_abs(&state.state, &base_state.state);
            let rows: Vec<f64> = base.chunks(vocab).zip(got.chunks(vocab)).map(|(a, b)| kl(a, b)).collect();
            let agree = base.chunks(vocab).zip(got.chunks(vocab)).filter(|(a, b)| argmax(a) == argmax(b)).count();
            let worst = rows.iter().cloned().fold(0.0, f64::max);
            eprintln!("{dir} {d:?}: state max abs {err:.2e} (state max {scale:.3}), kl mean {:.2e} max {worst:.2e}, top1 {agree}/{}", rows.iter().sum::<f64>() / rows.len() as f64, rows.len());
            assert!(err <= 0.05 * scale, "{dir} {d:?}: {err}");
            assert!(worst < 0.01, "{dir} {d:?}: kl {worst}");
            assert!(agree + 1 >= rows.len(), "{dir} {d:?}: top1 {agree}/{}", rows.len());
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn chunked_prefill_and_recurrent_decode_agree_on_a_16_bit_state() {
    let prompt = tokens(1024, 5);
    for d in HALF {
        let mut rt = load(&spec_for("tiny-qwen3.5", d), 2048, 1);
        rt.prompt_logits(&prompt).unwrap();
        let chunked = rt.linear_states().unwrap();
        rt.trace_decode(&prompt).unwrap();
        let recurrent = rt.linear_states().unwrap();
        let scale = recurrent.state.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = max_abs(&chunked.state, &recurrent.state);
        eprintln!("{d:?}: chunked against recurrent state {err:.2e} (max {scale:.3})");
        assert!(err <= 0.05 * scale, "{d:?}: {err}");
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_16_bit_state_snapshot_restores_the_exact_state() {
    for d in HALF {
        let s = spec_for("tiny-qwen3.5", d);
        let mut rt = load(&s, 1024, 2);
        let mut st = rt.stepper().unwrap();
        let p = tokens(200, 9);
        let first = rt.prefill_slot(&mut st, 0, &p, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap();
        let snap = rt.snapshot_state_blocking(0).unwrap();
        let bytes = rt.state_slot_bytes();
        assert_eq!(snap.ssm().len() * 4, specrt::state::sequence_bytes_per_layer(&s, specrt::state::Layers::Linear) as usize * s.linear_layers() - snap.conv().len() * 4);
        assert_eq!(bytes, (snap.conv().len() + snap.ssm().len()) * 4);
        let decode = |rt: &mut Runtime, st: &mut specrt::runtime::Stepper, slot: usize| {
            let mut out = vec![first];
            for i in 0..24 {
                let row = DecodeRow { slot, token: out[i], pos: p.len() + i, sampling: Sampling::GREEDY, step: i as u32 + 1 };
                out.push(rt.decode(st, &[row]).unwrap()[0]);
            }
            out
        };
        let want = decode(&mut rt, &mut st, 0);
        rt.restore_state(1, &snap).unwrap();
        rt.restore_state(0, &snap).unwrap();
        let again = decode(&mut rt, &mut st, 0);
        assert_eq!(again, want, "{d:?}: decode after a restore");
        assert_eq!(rt.snapshot_state_blocking(1).unwrap().ssm(), snap.ssm(), "{d:?}: a restored slot holds the snapshot bits");
    }
}

fn greedy(s: &Spec, p: &[u32], new: usize, speculate: bool) -> (Vec<u32>, Vec<f32>) {
    let mut rt = load(s, 1024, 1);
    let mut st = rt.stepper().unwrap();
    let mut out = vec![rt.prefill_slot(&mut st, 0, p, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()];
    let mut gaps = vec![f32::INFINITY];
    while out.len() < new {
        if speculate {
            let row = SpecRow { slot: 0, token: *out.last().unwrap(), pos: p.len() + out.len() - 1, sampling: Sampling::GREEDY, step: out.len() as u32, max_accept: new - out.len() - 1 };
            out.extend(rt.speculate(&[row]).unwrap().remove(0));
        } else {
            let row = DecodeRow { slot: 0, token: *out.last().unwrap(), pos: p.len() + out.len() - 1, sampling: Sampling::GREEDY, step: out.len() as u32 };
            out.push(rt.decode(&mut st, &[row]).unwrap()[0]);
            let mut l = rt.step_logits(&st, 0, 1).unwrap();
            l.sort_by(|a, b| b.total_cmp(a));
            gaps.push(l[0] - l[1]);
        }
    }
    out.truncate(new);
    (out, gaps)
}

const NEAR_TIE: f32 = 1e-2;

#[test]
#[ignore = "needs a CUDA GPU"]
fn speculation_on_a_16_bit_state_matches_plain_greedy_on_the_same_state() {
    for d in [SsmDtype::Bf16, SsmDtype::F16] {
        for defer in [true, false] {
            let mut s = spec_for("tiny-qwen3.5-mtp", d);
            s.mtp.as_mut().unwrap().draft_tokens = 2;
            s.mtp.as_mut().unwrap().defer_commit = defer;
            let mut plain = s.clone();
            plain.mtp.as_mut().unwrap().speculate = false;
            let mut same = 0;
            for i in 0..8 {
                let p = tokens(20 + 31 * i, i as u32);
                let (want, gaps) = greedy(&plain, &p, 96, false);
                let (got, _) = greedy(&s, &p, 96, true);
                match got.iter().zip(&want).position(|(a, b)| a != b) {
                    None => same += 1,
                    Some(at) => {
                        eprintln!("{d:?} defer {defer} prompt {i}: first difference at {at}, plain top two {:.2e} apart", gaps[at]);
                        assert!(d == SsmDtype::Bf16 && gaps[at] < NEAR_TIE, "{d:?} defer {defer} prompt {i}: differs at {at} where the top two logits are {} apart", gaps[at]);
                    }
                }
            }
            eprintln!("{d:?} defer {defer}: {same} of 8 prompts identical for 96 tokens");
            assert!(same >= 6, "{d:?} defer {defer}: {same} of 8");
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_bf16_state_drifts_within_the_bound_over_16k_tokens_on_the_tiny_27b_fixture() {
    let len = 16384;
    let steps = 32;
    let all = tokens(len + steps, 17);
    let run = |d: SsmDtype| {
        let mut rt = load(&spec_for("tiny-qwen3.5-27b", d), len + steps + 16, 1);
        let mut logits = Vec::new();
        for at in [1024, 4096, 8192, len] {
            let l = rt.prefill_then_decode(&all[..at], &all[at..at + steps]).unwrap();
            logits.push(l);
        }
        (logits, rt.linear_states().unwrap())
    };
    let (base, base_state) = run(SsmDtype::F32);
    let (got, state) = run(SsmDtype::Bf16);
    let vocab = base[0].len() / (steps + 1);
    let scale = base_state.state.iter().fold(0f32, |m, v| m.max(v.abs()));
    let err = max_abs(&state.state, &base_state.state);
    for (at, (b, g)) in [1024, 4096, 8192, len].iter().zip(base.iter().zip(&got)) {
        let rows: Vec<f64> = b.chunks(vocab).zip(g.chunks(vocab)).map(|(x, y)| kl(x, y)).collect();
        let agree = b.chunks(vocab).zip(g.chunks(vocab)).filter(|(x, y)| argmax(x) == argmax(y)).count();
        let worst = rows.iter().cloned().fold(0.0, f64::max);
        eprintln!("at {at}: kl mean {:.2e} max {worst:.2e}, top1 {agree}/{}", rows.iter().sum::<f64>() / rows.len() as f64, rows.len());
        assert!(worst < 0.01, "at {at}: kl {worst}");
        assert!(agree + 1 >= rows.len(), "at {at}: top1 {agree}/{}", rows.len());
    }
    eprintln!("after {len} tokens: state max abs {err:.2e} (state max {scale:.3})");
    assert!(err <= 0.05 * scale, "{err}");
}
