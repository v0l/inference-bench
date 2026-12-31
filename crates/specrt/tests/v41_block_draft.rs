use specrt::draft_block::{BlockDraftConfig, Tensors, draft_window_with, wants, window_start};
use specrt::family::Registry as Families;
use specrt::runtime::block_draft::{BlockDrafter, BlockPlan, TapWindow};
use specrt::runtime::step::DecodeRow;
use specrt::runtime::{Layout, Runtime, Sampling, SpecRow};
use specrt::spec::Spec;
use std::path::{Path, PathBuf};

const V41: &str = "tiny-deepseek-v41";
const STAGE_BOUND: f32 = 2e-3;
const LOGITS_BOUND: f32 = 1e-2;
const CONFIDENCE_BOUND: f32 = 1e-2;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

fn dspark(name: &str) -> Vec<u8> {
    std::fs::read(fixture("v41_dspark").join(name)).unwrap()
}

fn floats(name: &str) -> Vec<f32> {
    dspark(name).chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn meta() -> serde_json::Value {
    serde_json::from_slice(&dspark("dspark.json")).unwrap()
}

fn ref_meta() -> serde_json::Value {
    let dir = std::env::var_os("SPECRT_REF_DIR").map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("out"));
    serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{V41}.ref.json"))).unwrap()).unwrap()
}

fn spec() -> Spec {
    let json = std::fs::read_to_string(fixture(V41).join("config.json")).unwrap();
    let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &json).unwrap_or_else(|e| panic!("{e:#}"));
    spec.name = V41.into();
    spec.repo = fixture(V41).display().to_string();
    spec.mtp.as_mut().unwrap().speculate = true;
    spec
}

fn layout(slots: usize) -> Layout {
    let pages = 512usize.div_ceil(specrt::codegen::PAGE);
    Layout { max_ctx: 512, slots, kv_blocks: slots * pages, prefill_chunk: 128, kv_planes: 1, kv_headroom: 0, state_on_demand: false }
}

fn tables(rt: &mut Runtime, slots: usize) {
    let pages = 512usize.div_ceil(specrt::codegen::PAGE) as u32;
    for s in 0..slots {
        let blocks: Vec<u32> = (0..pages).map(|p| s as u32 * pages + p).collect();
        rt.set_block_table(s, &blocks).unwrap();
    }
}

fn host() -> (BlockDraftConfig, Tensors) {
    let fixture = fixture(V41);
    let config = BlockDraftConfig::from_hf(&std::fs::read_to_string(fixture.join("config.json")).unwrap()).unwrap();
    (config, Tensors::load(&fixture.join("model.safetensors"), wants).unwrap())
}

fn prompt_and_greedy() -> (Vec<u32>, Vec<u32>) {
    let m = ref_meta();
    let ids = |k: &str| -> Vec<u32> { m[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect() };
    (ids("tokens"), ids("greedy"))
}

type Corrupt = Box<dyn Fn(&[u32]) -> Vec<u32>>;

fn worst(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / scale
}

fn has_device() -> bool {
    specrt::hardware::cuda_present() && specrt::hardware::cuda_context(0).is_ok()
}

fn gpu_runtime(slots: usize) -> Option<Runtime> {
    if !has_device() {
        eprintln!("no CUDA device, skipped");
        return None;
    }
    let mut rt = Runtime::load_layout(&spec(), layout(slots)).unwrap_or_else(|e| panic!("{e:#}"));
    tables(&mut rt, slots);
    Some(rt)
}

#[test]
#[ignore = "needs a CUDA GPU and the dspark fixtures; run through scripts/gpu-window.sh on GPU1"]
fn the_tap_ring_equals_the_dspark_taps_after_a_prefill() {
    let Some(mut rt) = gpu_runtime(1) else { return };
    let (tokens, _) = prompt_and_greedy();
    let m = meta();
    let rows = m["rows"].as_u64().unwrap() as usize;
    let (c, _) = host();
    let plan = BlockPlan::from_spec(&spec()).unwrap();
    assert_eq!(tokens.len() + 32, rows + 1);
    let mut st = rt.stepper().unwrap();
    rt.prefill_slot(&mut st, 0, &tokens[..tokens.len().min(128)], 0, None).unwrap();
    let taps = floats("dspark.taps.bin");
    let h = c.hidden_size;
    let last = tokens.len() - 1;
    let mut first_bad: Option<String> = None;
    let mut report = Vec::new();
    for t in 0..c.targets.len() {
        let mut w = 0f32;
        for p in last + 1 - plan.window.min(last + 1)..=last {
            let got = rt.tap_row_host(0, p, t).unwrap();
            let want = &taps[t * rows * h + p * h..t * rows * h + (p + 1) * h];
            w = w.max(worst(&got, want));
        }
        report.push(format!("tap {t} (layer {}): worst {w:e}", c.targets[t]));
        if w > STAGE_BOUND && first_bad.is_none() {
            first_bad = Some(format!("tap {t} (layer {})", c.targets[t]));
        }
    }
    println!("{}", report.join("\n"));
    assert!(first_bad.is_none(), "first failing tap: {first_bad:?}\n{}", report.join("\n"));
}

#[test]
#[ignore = "needs a CUDA GPU and the dspark fixtures; run through scripts/gpu-window.sh on GPU1"]
fn every_block_draft_stage_and_the_draft_tokens_match_the_host_reference() {
    let Some(mut rt) = gpu_runtime(1) else { return };
    let (c, t) = host();
    let m = meta();
    let rows = m["rows"].as_u64().unwrap() as usize;
    let h = c.hidden_size;
    let all = floats("dspark.taps.bin");
    let per_target: Vec<Vec<f32>> = (0..c.targets.len()).map(|k| all[k * rows * h..(k + 1) * rows * h].to_vec()).collect();
    let mut failures = Vec::new();
    for (j, round) in m["rounds"].as_array().unwrap().iter().enumerate() {
        let pos = round["pos"].as_u64().unwrap() as usize;
        let token = round["token"].as_u64().unwrap() as u32;
        let first = window_start(&c, pos);
        let window: TapWindow = (first..=pos).map(|r| (0..c.targets.len()).map(|k| per_target[k][r * h..(r + 1) * h].to_vec()).collect()).collect();
        let mut want_stages: Vec<(String, Vec<f32>)> = Vec::new();
        let want = draft_window_with(&c, &t, &per_target, 0, token as usize, pos, &mut |n, v| want_stages.push((n.to_string(), v))).unwrap();
        rt.set_block_dump(true);
        let mut drafter = specrt::runtime::block_device::DeviceBlockDrafter { rt: &mut rt };
        let got = drafter.draft(0, &window, pos, token).unwrap_or_else(|e| panic!("round {j}: {e:#}"));
        let dump = rt.take_block_dump();
        let mut first_bad: Option<String> = None;
        let mut lines = Vec::new();
        for (name, want_values) in &want_stages {
            let Some((_, have)) = dump.iter().find(|(n, _)| n == name) else {
                lines.push(format!("  {name}: not dumped"));
                first_bad.get_or_insert(name.clone());
                continue;
            };
            let w = if have.len() == want_values.len() { worst(have, want_values) } else { f32::INFINITY };
            let bound = if name == "logits" || name == "base_logits" {
                LOGITS_BOUND
            } else if name == "confidence" {
                CONFIDENCE_BOUND
            } else {
                STAGE_BOUND
            };
            lines.push(format!("  {name}: worst {w:e} ({} values)", want_values.len()));
            if w > bound && have.len() == want_values.len() && have.len() % 5 == 0 {
                let per = have.len() / 5;
                let rows: Vec<String> = (0..5).map(|r| format!("{:.2e}", worst(&have[r * per..(r + 1) * per], &want_values[r * per..(r + 1) * per]))).collect();
                lines.push(format!("    per row {}", rows.join(" ")));
            }
            if w > bound && first_bad.is_none() {
                first_bad = Some(name.clone());
            }
        }
        println!("round {j} pos {pos}:\n{}", lines.join("\n"));
        let want_ids: Vec<u32> = round["ids"].as_array().unwrap().iter().skip(1).map(|v| v.as_u64().unwrap() as u32).collect();
        let host_ids: Vec<u32> = want.ids[1..].iter().map(|&i| i as u32).collect();
        assert_eq!(host_ids, want_ids, "round {j}: the host reference disagrees with dspark.json");
        let conf_worst = worst(&got.confidence, &want.confidence);
        println!("round {j}: tokens {:?} want {want_ids:?}, confidence worst {conf_worst:e}", got.tokens);
        if first_bad.is_some() || got.tokens != want_ids {
            failures.push(format!("round {j}: first failing stage {first_bad:?}; tokens {:?} vs {want_ids:?}", got.tokens));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn greedy_without_draft(prompt: &[u32], n: usize) -> Vec<u32> {
    let mut rt = gpu_runtime(1).expect("cuda");
    let mut st = rt.stepper().unwrap();
    let mut out = vec![rt.prefill_slot(&mut st, 0, prompt, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()];
    while out.len() < n {
        let row = DecodeRow { slot: 0, token: *out.last().unwrap(), pos: prompt.len() + out.len() - 1, sampling: Sampling::GREEDY, step: out.len() as u32 };
        out.push(rt.decode(&mut st, &[row]).unwrap()[0]);
    }
    out
}

#[test]
#[ignore = "needs a CUDA GPU and the dspark fixtures; run alongside GLM on GPU1 through gpu-run"]
fn verification_accepts_the_true_prefix_and_rolls_back_after_a_wrong_draft_on_the_gpu() {
    if !has_device() {
        eprintln!("no CUDA device, skipped");
        return;
    }
    let (prompt, reference) = prompt_and_greedy();
    let n = reference.len().min(20);
    let plain = greedy_without_draft(&prompt, n);
    let k = 4usize;
    let wrong = |t: u32| (t + 1) % 1000;
    let cases: [(&str, Corrupt, usize); 3] = [
        ("accept all", Box::new(|truth| truth.to_vec()), k),
        ("reject at 2", Box::new(move |truth| truth.iter().enumerate().map(|(i, &t)| if i == 2 { wrong(t) } else { t }).collect()), 2),
        ("accept none", Box::new(move |truth| truth.iter().map(|&t| wrong(t)).collect()), 0),
    ];
    for (name, make, want_accepted) in cases {
        let mut rt = gpu_runtime(1).expect("cuda");
        let mut st = rt.stepper().unwrap();
        let mut out = vec![rt.prefill_slot(&mut st, 0, &prompt, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()];
        let mut accepted_total = 0;
        while out.len() + k < n {
            let at = out.len();
            let truth = &plain[at..at + k];
            let drafts = make(truth);
            let row = SpecRow { slot: 0, token: *out.last().unwrap(), pos: prompt.len() + at - 1, sampling: Sampling::GREEDY, step: at as u32, max_accept: k };
            let emitted = rt.block_verify(&[row], &[drafts]).unwrap().remove(0);
            assert_eq!(emitted.len() - 1, want_accepted, "{name}: accepted prefix");
            assert_eq!(emitted, plain[at..at + emitted.len()].to_vec(), "{name}: emitted tokens are the greedy ones");
            accepted_total += emitted.len() - 1;
            out.extend(emitted);
        }
        println!("{name}: {} tokens, {accepted_total} drafted tokens accepted", out.len());
        assert_eq!(out, plain[..out.len()].to_vec(), "{name}: output equals greedy decode without the draft");
        let tail_row = DecodeRow { slot: 0, token: *out.last().unwrap(), pos: prompt.len() + out.len() - 1, sampling: Sampling::GREEDY, step: out.len() as u32 };
        let next = rt.decode(&mut st, &[tail_row]).unwrap()[0];
        assert_eq!(next, plain[out.len()], "{name}: the KV after the round continues the greedy stream");
    }
}

#[test]
#[ignore = "needs a CUDA GPU and the dspark fixtures; run alongside GLM on GPU1 through gpu-run"]
fn sequences_that_accept_different_draft_counts_verify_in_one_pass() {
    let (prompt, reference) = prompt_and_greedy();
    let n = reference.len().min(20);
    let prompts = [prompt.clone(), prompt[..prompt.len() - 5].to_vec(), prompt[..prompt.len() - 9].to_vec()];
    let plain: Vec<Vec<u32>> = prompts.iter().map(|p| greedy_without_draft(p, n)).collect();
    let slots = prompts.len();
    let mut rt = Runtime::load_layout(&spec(), layout(slots)).unwrap();
    tables(&mut rt, slots);
    let mut st = rt.stepper().unwrap();
    let mut out: Vec<Vec<u32>> = (0..slots).map(|s| vec![rt.prefill_slot(&mut st, s, &prompts[s], 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()]).collect();
    let k = 3;
    while out.iter().all(|o| o.len() + k < n) {
        let rows: Vec<SpecRow> = (0..slots)
            .map(|s| SpecRow { slot: s, token: *out[s].last().unwrap(), pos: prompts[s].len() + out[s].len() - 1, sampling: Sampling::GREEDY, step: out[s].len() as u32, max_accept: k })
            .collect();
        let drafts: Vec<Vec<u32>> = (0..slots).map(|s| (0..k).map(|j| plain[s][out[s].len() + j] ^ u32::from(j >= s)).collect()).collect();
        let drafts: Vec<Vec<u32>> = if (out[0].len() / 2).is_multiple_of(2) { drafts } else { drafts.into_iter().enumerate().map(|(s, d)| d[..(s + 1).min(k)].to_vec()).collect() };
        for (s, emitted) in rt.block_verify(&rows, &drafts).unwrap().into_iter().enumerate() {
            assert_eq!(emitted.len() - 1, s, "sequence {s} accepts its true prefix");
            out[s].extend(emitted);
        }
    }
    for (o, p) in out.iter().zip(&plain) {
        assert_eq!(o[..], p[..o.len()]);
    }
}

#[test]
#[ignore = "needs a CUDA GPU and the dspark fixtures; run alongside GLM on GPU1 through gpu-run"]
fn greedy_output_is_identical_with_and_without_the_block_draft() {
    if !has_device() {
        eprintln!("no CUDA device, skipped");
        return;
    }
    let (prompt, reference) = prompt_and_greedy();
    let n = reference.len().min(24);
    let plain = greedy_without_draft(&prompt, n);
    assert_eq!(plain, reference[..n].to_vec(), "greedy decode without the draft disagrees with the reference");
    let mut rt = gpu_runtime(1).expect("cuda");
    let k = rt.block_draft_tokens().expect("the spec has a block drafter");
    let mut st = rt.stepper().unwrap();
    let mut out = vec![rt.prefill_slot(&mut st, 0, &prompt, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()];
    let (mut rounds, mut accepted) = (0usize, 0usize);
    while out.len() < n {
        let row = SpecRow { slot: 0, token: *out.last().unwrap(), pos: prompt.len() + out.len() - 1, sampling: Sampling::GREEDY, step: out.len() as u32, max_accept: k.min(n - out.len()) };
        let emitted = rt.block_speculate(&[row], k).unwrap().remove(0);
        rounds += 1;
        accepted += emitted.len() - 1;
        out.extend(emitted);
    }
    out.truncate(n);
    println!("{rounds} rounds, {accepted} drafted tokens accepted of {}", rounds * k);
    assert_eq!(out, plain, "greedy output differs with the block draft");
}

#[test]
#[ignore = "needs a CUDA GPU and the dspark fixtures; run alongside GLM on GPU1 through gpu-run"]
fn sequences_drafted_together_get_the_drafts_they_get_alone() {
    use specrt::runtime::block_device::DraftRow;
    let (prompt, _) = prompt_and_greedy();
    let prompts = [prompt.clone(), prompt[..3].to_vec(), prompt[4..prompt.len() - 7].to_vec(), prompt[..prompt.len() / 2].to_vec()];
    let slots = prompts.len();
    let run = |batches: &[Vec<usize>], rounds: usize| -> Vec<Vec<(Vec<u32>, Vec<f32>)>> {
        let mut rt = Runtime::load_layout(&spec(), layout(slots)).unwrap();
        tables(&mut rt, slots);
        let mut st = rt.stepper().unwrap();
        let mut last: Vec<u32> = (0..slots).map(|s| rt.prefill_slot(&mut st, s, &prompts[s], 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()).collect();
        let mut got = vec![Vec::new(); slots];
        for round in 0..rounds {
            for batch in batches {
                let rows: Vec<DraftRow> = batch.iter().map(|&s| DraftRow { slot: s, pos: prompts[s].len() + round - 1, token: last[s] }).collect();
                for (&s, d) in batch.iter().zip(rt.block_draft_batch(&rows).unwrap()) {
                    got[s].push((d.tokens, d.confidence));
                }
            }
            let rows: Vec<DecodeRow> = (0..slots).map(|s| DecodeRow { slot: s, token: last[s], pos: prompts[s].len() + round, sampling: Sampling::GREEDY, step: round as u32 + 1 }).collect();
            last = rt.decode(&mut st, &rows).unwrap();
        }
        got
    };
    let alone = run(&[vec![0], vec![1], vec![2], vec![3]], 40);
    for batches in [vec![vec![3, 0, 2, 1]], vec![vec![2, 1], vec![0, 3]]] {
        for (s, (got, want)) in run(&batches, 40).iter().zip(&alone).enumerate() {
            for (round, (g, w)) in got.iter().zip(want).enumerate() {
                assert_eq!(g.0, w.0, "sequence {s} round {round} in {batches:?}");
                assert!(worst(&g.1, &w.1) < CONFIDENCE_BOUND, "sequence {s} round {round}: {:?} against {:?}", g.1, w.1);
            }
        }
    }
}
