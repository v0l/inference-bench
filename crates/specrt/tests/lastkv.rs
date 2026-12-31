use specrt::prefix::StateSnapshot;
use specrt::runtime::{DecodeRow, Layout, Runtime, Sampling};
use specrt::spec::Spec;
use std::path::{Path, PathBuf};

const NAME: &str = "tiny-lastkv";
const WINDOW_ROUNDING: f32 = 4e-3;
const MAX_CTX: usize = 256;
const WINDOW: usize = 8;
const READERS: [usize; 2] = [1, 3];
const OWNER: usize = 2;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(NAME)
}

fn engine() -> Spec {
    let text = std::fs::read_to_string(fixture().join("config.json")).unwrap();
    let mut s = Spec::from_hf_config_serving(&text).unwrap_or_else(|e| panic!("{e:#}"));
    s.repo = fixture().display().to_string();
    s.runtime.split_activations = Some(true);
    s
}

struct Reference {
    tokens: Vec<u32>,
    greedy: Vec<u32>,
    vocab: usize,
    prefill: Vec<f32>,
    decode: Vec<f32>,
}

fn reference() -> Reference {
    let dir = fixture().join("reference");
    let m: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{NAME}.json"))).unwrap()).unwrap();
    let ids = |k: &str| -> Vec<u32> { m[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect() };
    let floats = |part: &str| -> Vec<f32> { std::fs::read(dir.join(format!("{NAME}.{part}.bin"))).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect() };
    Reference { tokens: ids("tokens"), greedy: ids("greedy"), vocab: m["vocab"].as_u64().unwrap() as usize, prefill: floats("prefill"), decode: floats("decode") }
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn pages() -> usize {
    MAX_CTX / specrt::codegen::PAGE
}

fn runtime(slots: usize, chunk: usize) -> Runtime {
    runtime_of(&engine(), slots, chunk)
}

fn runtime_of(s: &Spec, slots: usize, chunk: usize) -> Runtime {
    let layout = Layout { max_ctx: MAX_CTX, slots, kv_blocks: slots * pages(), prefill_chunk: chunk, kv_planes: 2, kv_headroom: 0, state_on_demand: false };
    Runtime::load_layout(s, layout).unwrap_or_else(|e| panic!("{e:#}"))
}

fn host_the_table(s: &mut Spec, min_bytes: u64) {
    let rows = specrt::spec::HostRows { index: "ple_ids".into(), row: "ple_head_dim".into(), scale: false, min_bytes };
    s.prelude.as_mut().unwrap().host.insert("ple_embedding.ngram_embedding.weight".into(), rows);
}

#[test]
#[ignore = "needs a GPU"]
fn a_sharded_table_kept_on_the_host_gives_the_same_tokens() {
    let r = reference();
    let mut s = engine();
    host_the_table(&mut s, 0);
    let mut rt = runtime_of(&s, 1, WINDOW);
    let first = prefill(&mut rt, 0, &r.tokens, 0, WINDOW);
    assert_eq!(decode(&mut rt, 0, first, r.tokens.len(), r.greedy.len() - 1), r.greedy);
}

const REAL: &str = "ZefanCai/LastKV-Qwen4-Preview";
const REAL_BASE: &str = "Qwen/Qwen4-35B-A3B";
const REAL_CTX: usize = 8192;

struct RealRun {
    agree: usize,
    gaps: Vec<f32>,
}

fn divergence(want: &[f32], got: &[f32]) -> f32 {
    let log_p = |x: &[f32]| -> Vec<f64> {
        let top = x.iter().copied().fold(f32::MIN, f32::max) as f64;
        let total = x.iter().map(|v| (*v as f64 - top).exp()).sum::<f64>().ln() + top;
        x.iter().map(|v| *v as f64 - total).collect()
    };
    let (p, q) = (log_p(want), log_p(got));
    p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum::<f64>() as f32
}

fn real_run(repo: &str, tokens: &[u32], forced: &[u32], logits: Option<&[f32]>, fp8: bool) -> RealRun {
    let mut s = specrt::engine::resolve_spec(repo).unwrap();
    if fp8 {
        s = compressed(s, Some(0));
    }
    host_the_table(&mut s, 1 << 30);
    s.mtp = None;
    s.runtime.split_activations = Some(true);
    let layout = Layout { max_ctx: REAL_CTX, slots: 1, kv_blocks: REAL_CTX / specrt::codegen::PAGE, prefill_chunk: 2048, kv_planes: 1, kv_headroom: 0, state_on_demand: false };
    let mut rt = Runtime::load_layout(&s, layout).unwrap_or_else(|e| panic!("{e:#}"));
    let chunk = rt.prefill_chunk_limit();
    let kv = specrt::state::kv_block_bytes(&s, 1) / specrt::codegen::PAGE;
    let window: u64 = specrt::state::sequence(&s).filter(|x| specrt::state::windowed(x)).map(|x| x.sequence_bytes(&s) as u64).sum();
    println!("{repo}: {kv} KV bytes per token, {window} window bytes per sequence, weights {:.2} GB", rt.weight_bytes as f64 / 1e9);
    let t = std::time::Instant::now();
    let first = prefill(&mut rt, 0, tokens, 0, chunk);
    println!("{repo}: prefill {} tokens in {:.3} s", tokens.len(), t.elapsed().as_secs_f64());
    let vocab = s.dims.vocab;
    let mut st = rt.stepper().unwrap();
    let mut got = vec![first];
    let mut gaps = Vec::new();
    for step in 0..forced.len() - 1 {
        let row = DecodeRow { slot: 0, token: forced[step], pos: tokens.len() + step, sampling: Sampling::GREEDY, step: step as u32 + 1 };
        got.push(rt.decode(&mut st, &[row]).unwrap()[0]);
        if let Some(want) = logits {
            let row = rt.step_logits(&st, 0, 1).unwrap();
            gaps.push(divergence(&want[(step + 1) * vocab..(step + 2) * vocab], &row));
        }
    }
    for round in 0..4 {
        rt.reset_slot(0).unwrap();
        let first = prefill(&mut rt, 0, tokens, 0, chunk);
        let t = std::time::Instant::now();
        decode(&mut rt, 0, first, tokens.len(), 256);
        println!("{repo}: round {round} decode {:.1} tok/s", 256.0 / t.elapsed().as_secs_f64());
    }
    for (step, (a, b)) in got.iter().zip(forced).enumerate().filter(|(_, (a, b))| a != b) {
        println!("{repo}: step {step} gives {a}, the reference {b}");
    }
    RealRun { agree: got.iter().zip(forced).filter(|(a, b)| a == b).count(), gaps }
}

fn real_reference() -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let dir = PathBuf::from(std::env::var("LASTKV_REAL_REF_DIR").expect("LASTKV_REAL_REF_DIR from scripts/lastkv_real_reference.py"));
    let m: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("lastkv.json")).unwrap()).unwrap();
    let ids = |k: &str| -> Vec<u32> { m[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect() };
    let logits = std::fs::read(dir.join("lastkv.logits.bin")).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    (ids("tokens"), ids("greedy"), logits)
}

#[test]
#[ignore = "needs a CUDA GPU with 80 GB free and LASTKV_REAL_REF_DIR"]
fn the_real_checkpoint_agrees_with_the_torch_reference() {
    let (tokens, greedy, logits) = real_reference();
    let run = real_run(REAL, &tokens, &greedy, Some(&logits), false);
    let worst = run.gaps.iter().copied().fold(0.0, f32::max);
    let mean = run.gaps.iter().sum::<f32>() / run.gaps.len() as f32;
    println!("{REAL}: {} of {} tokens agree, KL mean {mean:.2e} max {worst:.2e}", run.agree, greedy.len());
    assert!(run.agree * 100 >= greedy.len() * 95, "{} of {} tokens agree", run.agree, greedy.len());
}

#[test]
#[ignore = "needs a CUDA GPU with 80 GB free and LASTKV_REAL_REF_DIR"]
fn the_real_checkpoint_with_fp8_kv_agrees_with_the_torch_reference() {
    let (tokens, greedy, logits) = real_reference();
    let run = real_run(REAL, &tokens, &greedy, Some(&logits), true);
    let worst = run.gaps.iter().copied().fold(0.0, f32::max);
    let mean = run.gaps.iter().sum::<f32>() / run.gaps.len() as f32;
    println!("{REAL} fp8 KV: {} of {} tokens agree, KL mean {mean:.2e} max {worst:.2e}", run.agree, greedy.len());
    assert!(run.agree * 100 >= greedy.len() * 95, "{} of {} tokens agree", run.agree, greedy.len());
}

#[test]
#[ignore = "needs a CUDA GPU with 80 GB free and LASTKV_REAL_REF_DIR"]
fn the_real_base_model_measures_the_same_prompt() {
    let (tokens, greedy, _) = real_reference();
    let run = real_run(REAL_BASE, &tokens, &greedy, None, false);
    println!("{REAL_BASE}: {} of {} tokens agree with LastKV", run.agree, greedy.len());
}

fn prefill(rt: &mut Runtime, slot: usize, tokens: &[u32], from: usize, chunk: usize) -> u32 {
    let mut st = rt.stepper().unwrap();
    let mut start = from;
    loop {
        let end = (start + chunk).min(tokens.len());
        let last = end == tokens.len();
        let out = rt.prefill_slot(&mut st, slot, &tokens[start..end], start, last.then_some((Sampling::GREEDY, 0))).unwrap();
        if last {
            return out.unwrap();
        }
        start = end;
    }
}

fn decode(rt: &mut Runtime, slot: usize, first: u32, at: usize, steps: usize) -> Vec<u32> {
    let mut st = rt.stepper().unwrap();
    let mut out = vec![first];
    for step in 0..steps {
        let row = DecodeRow { slot, token: *out.last().unwrap(), pos: at + step, sampling: Sampling::GREEDY, step: step as u32 + 1 };
        out.push(rt.decode(&mut st, &[row]).unwrap()[0]);
    }
    out
}

#[test]
fn only_the_owner_keeps_paged_keys_and_values_and_the_readers_keep_a_window() {
    let s = engine();
    let state = |n: &str| specrt::state::named(&s, n).unwrap_or_else(|| panic!("no state {n}"));
    for name in ["k", "v"] {
        assert_eq!(state(name).layer_count(&s), 1, "{name} is kept by layer {OWNER} only");
        assert_eq!(state(name).slot(&s, OWNER), Some(0));
    }
    for (i, layer) in READERS.into_iter().enumerate() {
        assert_eq!(state("k").slot(&s, layer), None);
        assert_eq!(state("near_k").slot(&s, layer), Some(i));
        assert_eq!(s.state_slot("k@kv_from", layer).unwrap(), 0);
        assert_eq!(s.reads_span(layer), (layer.min(OWNER), layer.max(OWNER)));
    }
    let a = &s.attention;
    let shared = 2 * a.kv_heads * a.head_dim * 2;
    let index = s.attention_layers() * 2 * 64 * 2;
    assert_eq!(specrt::state::kv_block_bytes(&s, 1), (shared + index) * specrt::codegen::PAGE);
}

fn compressed(mut s: Spec, f16_layers: Option<usize>) -> Spec {
    s.runtime.kv_dtype = specrt::spec::KvDtype::Fp8;
    s.runtime.kv_f16_layers = f16_layers;
    s
}

fn shared_kv_bytes(s: &Spec) -> usize {
    ["k", "v"].iter().map(|n| specrt::state::named(s, n).unwrap().block_bytes(s, 1)).sum::<usize>() / specrt::codegen::PAGE
}

#[test]
fn fp8_kv_compresses_the_shared_layer_and_leaves_the_index_keys_alone() {
    let released = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/lastkv-qwen4-preview/config.json")).unwrap();
    for s in [engine(), Spec::from_hf_config_serving(&released).unwrap()] {
        let fp8 = compressed(s.clone(), Some(0));
        specrt::state::validate(&fp8).unwrap_or_else(|e| panic!("{e:#}"));
        let row = s.attention.head_dim;
        let rows = 2 * s.attention.kv_heads;
        assert_eq!((shared_kv_bytes(&s), shared_kv_bytes(&fp8)), (rows * row * 2, rows * (row + 4)));
        let whole = |s: &Spec| specrt::state::kv_block_bytes(s, 1) / specrt::codegen::PAGE;
        eprintln!("{}: K and V {} to {} bytes per token, with the index keys {} to {}", s.name, shared_kv_bytes(&s), shared_kv_bytes(&fp8), whole(&s), whole(&fp8));
        assert_eq!(whole(&s) - whole(&fp8), shared_kv_bytes(&s) - shared_kv_bytes(&fp8));
        let by_layer: u64 = (0..fp8.attention_layers()).map(|i| specrt::state::kv_bytes_per_token_at(&fp8, i)).sum();
        assert_eq!(by_layer as usize, whole(&fp8));
        assert_eq!(whole(&compressed(s.clone(), Some(s.attention_layers()))), whole(&s));
        specrt::codegen::described_kernels(&fp8, 1, 8192, &kir::Target::sm_120()).unwrap_or_else(|e| panic!("{e:#}"));
    }
}

fn f16_bits(v: f32) -> u16 {
    let sign = if v.is_sign_negative() { 0x8000 } else { 0 };
    let a = v.abs();
    assert!(a < 65504.0);
    if a < 2f32.powi(-14) {
        return sign | (a * 2f32.powi(24)).round_ties_even() as u16;
    }
    let exp = (a.to_bits() >> 23) as i32 - 127;
    let steps = (a * 2f32.powi(10 - exp)).round_ties_even() as u16;
    sign | ((((exp + 14) as u16) << 10) + steps)
}

fn widened(s: &Spec, blocks: usize, stored: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut at = 0;
    for state in specrt::state::positional(s) {
        let bytes = blocks * state.block_bytes(s, 1);
        let part = &stored[at..at + bytes];
        at += bytes;
        if !state.stored_fp8(s) {
            out.extend(part);
            continue;
        }
        let (heads, width) = state.rows_and_width(s).unwrap();
        let rows = heads * specrt::codegen::PAGE;
        for layer in part.chunks_exact(rows * (width + 4)) {
            let (values, scales) = layer.split_at(rows * width);
            for (row, scale) in values.chunks_exact(width).zip(scales.as_chunks::<4>().0) {
                let scale = f32::from_le_bytes(*scale);
                out.extend(row.iter().flat_map(|&b| f16_bits(specrt::weights::e4m3_to_f32(b) * scale).to_le_bytes()));
            }
        }
    }
    assert_eq!(at, stored.len());
    out
}

#[test]
#[ignore = "needs a GPU"]
fn fp8_kernels_read_the_same_keys_and_values_as_f16_kernels_given_the_widened_cache() {
    let r = reference();
    let fp8 = compressed(engine(), Some(0));
    let blocks: Vec<u32> = (0..pages() as u32).collect();
    let layout = Layout { max_ctx: MAX_CTX, slots: 1, kv_blocks: pages(), prefill_chunk: WINDOW, kv_planes: 1, kv_headroom: 0, state_on_demand: false };
    let mut small = Runtime::load_layout(&fp8, layout).unwrap();
    let mut wide = Runtime::load_layout(&engine(), layout).unwrap();
    small.set_block_table(0, &blocks).unwrap();
    wide.set_block_table(0, &blocks).unwrap();
    prefill(&mut small, 0, &r.tokens, 0, WINDOW);
    prefill(&mut wide, 0, &r.tokens, 0, WINDOW);
    let (k, rest) = small.save_kv_blocks(&blocks).unwrap();
    wide.load_kv_blocks(&blocks, &widened(&fp8, blocks.len(), &[k, rest].concat()), &[]).unwrap();
    let snap = small.snapshot_state_blocking(0).unwrap();
    wide.restore_state(0, &snap).unwrap();
    let row = DecodeRow { slot: 0, token: r.greedy[0], pos: r.tokens.len(), sampling: Sampling::GREEDY, step: 1 };
    let step = |rt: &mut Runtime| {
        let mut st = rt.stepper().unwrap();
        rt.decode(&mut st, &[row]).unwrap();
        rt.step_logits(&st, 0, 1).unwrap()
    };
    let (got, want) = (step(&mut small), step(&mut wide));
    let (gap, worst) = (divergence(&want, &got), max_diff(&want, &got));
    eprintln!("same cache, fp8 against f16 kernels: KL {gap:.2e}, max abs {worst:.2e}");
    assert!(gap < 1e-3, "KL {gap}");
}

#[test]
#[ignore = "needs a GPU"]
fn fp8_shared_kv_resumes_from_a_cached_prefix_and_from_the_host_with_the_same_tokens() {
    let r = reference();
    let s = compressed(engine(), Some(0));
    let shared: Vec<u32> = (0..pages() as u32).collect();
    let away: Vec<u32> = (pages() as u32..2 * pages() as u32).rev().collect();
    let other: Vec<u32> = r.tokens.iter().rev().copied().collect();
    let steps = r.greedy.len() - 1;
    let cut = 48;
    let mut rt = runtime_of(&s, 2, WINDOW);
    rt.set_block_table(0, &shared).unwrap();
    rt.set_block_table(1, &away).unwrap();
    let first = prefill(&mut rt, 0, &r.tokens, 0, WINDOW);
    let straight = decode(&mut rt, 0, first, r.tokens.len(), steps);

    prefill(&mut rt, 0, &r.tokens[..cut], 0, WINDOW);
    let snap = rt.snapshot_state_blocking(0).unwrap();
    let parked = rt.park(0, &shared).unwrap();
    for slot in [0, 1] {
        rt.reset_slot(slot).unwrap();
        prefill(&mut rt, slot, &other, 0, WINDOW);
    }
    rt.resume(1, &away, &parked).unwrap();
    let first = prefill(&mut rt, 1, &r.tokens, cut, WINDOW);
    assert_eq!(decode(&mut rt, 1, first, r.tokens.len(), steps), straight, "resumed from the host");

    rt.set_block_table(0, &away).unwrap();
    rt.restore_state(0, &snap).unwrap();
    let first = prefill(&mut rt, 0, &r.tokens, cut, WINDOW);
    assert_eq!(decode(&mut rt, 0, first, r.tokens.len(), steps), straight, "resumed from the cached prefix");
}

#[test]
fn the_released_config_keeps_one_layer_of_keys_and_values_and_builds_every_kernel() {
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/lastkv-qwen4-preview/config.json")).unwrap();
    let s = Spec::from_hf_config_serving(&text).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(s.refused_part("text").is_none(), "{:?}", s.refused_part("text"));
    let bytes = |names: &[&str]| -> usize { names.iter().map(|n| specrt::state::named(&s, n).unwrap().block_bytes(&s, 1)).sum::<usize>() / specrt::codegen::PAGE };
    assert_eq!(bytes(&["k", "v"]), 2048);
    assert_eq!(bytes(&["index_raw", "index_pool"]), 10 * 2 * 128 * 2);
    assert_eq!(s.chunk_cap(), 2048);
    for layer in [3, 7, 11, 15, 19, 23, 31, 35, 39] {
        assert_eq!(s.reads_span(layer), (layer.min(27), layer.max(27)));
    }
    let kernels = specrt::codegen::described_kernels(&s, 1, 8192, &kir::Target::sm_120()).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(kernels.iter().flatten().any(|k| k.name == "kv_share_attention"));
}

#[test]
fn the_default_server_options_serve_it_and_asking_for_drafts_says_why_not() {
    use specrt::serve::SpeculativeOptions;
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/lastkv-qwen4-preview/config.json")).unwrap();
    let s = Spec::from_hf_config_serving(&text).unwrap();
    let mut plain = s.clone();
    SpeculativeOptions::default().apply(&mut plain).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(plain.speculative().is_none());
    plain.validate().unwrap_or_else(|e| panic!("{e:#}"));
    let mut drafts = s.clone();
    let why = SpeculativeOptions { enabled: Some(true), ..Default::default() }.apply(&mut drafts).and_then(|_| drafts.validate()).map(|_| String::new()).unwrap_or_else(|e| format!("{e:#}"));
    eprintln!("mtp in the config: {}, drafts on: {why:?}", s.mtp.is_some());
    assert!(s.mtp.is_none() || why.contains("mtp"), "{why:?}");
}

#[test]
fn a_window_needs_delta_net_layers_to_be_saved_with_and_a_cross_state_does_not() {
    let mut s = engine();
    assert!(specrt::state::keeps_windows(&s));
    s.linear_attention = None;
    let why = format!("{:#}", specrt::state::validate(&s).unwrap_err());
    assert!(why.contains("delta-net"), "{why}");
    let whisper = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/speech/tiny-whisper/config.json")).unwrap();
    let w = Spec::from_hf_config_speech(&whisper).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(!specrt::state::keeps_windows(&w));
}

#[test]
fn a_cut_that_parts_a_reader_from_its_owner_is_refused() {
    let s = engine();
    let model = specrt::placement::CostModel::new(&s, MAX_CTX, 1);
    assert!(model.stage_fit_error(0, 4).is_none());
    for (start, end) in [(2, 4), (0, 3)] {
        assert!(model.stage_fit_error(start, end).is_none(), "every reader in {start}..{end} has its owner beside it");
    }
    for (start, end) in [(0, 2), (3, 4)] {
        let why = model.stage_fit_error(start, end).unwrap_or_else(|| panic!("{start}..{end} was allowed"));
        assert!(why.contains("another stage"), "{why}");
    }
    assert!(specrt::tp::supports(&s, 2).is_err());
}

#[test]
fn variants_the_kernels_do_not_run_are_refused_by_name() {
    let text = std::fs::read_to_string(fixture().join("config.json")).unwrap();
    for (key, value) in [("lastkv_prev_chunk_mode", "\"blend\""), ("lastkv_use_cross_head_dual_donor", "false"), ("lastkv_use_dyn_adapter", "false")] {
        let mut config: serde_json::Value = serde_json::from_str(&text).unwrap();
        config["text_config"][key] = serde_json::from_str(value).unwrap();
        let refused = match Spec::from_hf_config_serving(&config.to_string()) {
            Err(e) => format!("{e:#}"),
            Ok(s) => s.refused_part("text").map(|r| r.to_string()).unwrap_or_default(),
        };
        assert!(refused.contains(key), "{key} = {value}: {refused:?}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn shared_kv_matches_the_reference_forward_in_prefill_and_decode() {
    let r = reference();
    let mut rt = runtime(1, WINDOW);
    let mut st = rt.stepper().unwrap();
    let mut worst = 0f32;
    for start in (0..r.tokens.len()).step_by(WINDOW) {
        let end = (start + WINDOW).min(r.tokens.len());
        let first = rt.prefill_slot(&mut st, 0, &r.tokens[start..end], start, Some((Sampling::GREEDY, 0))).unwrap().unwrap();
        let got = rt.prefill_logits().unwrap();
        let d = max_diff(&got, &r.prefill[(end - 1) * r.vocab..end * r.vocab]);
        eprintln!("prefill to {end}: max abs {d:e}");
        worst = worst.max(d);
        if end == r.tokens.len() {
            assert_eq!(first, r.greedy[0]);
        }
    }
    for (step, want) in r.decode.chunks(r.vocab).enumerate() {
        let row = DecodeRow { slot: 0, token: r.greedy[step], pos: r.tokens.len() + step, sampling: Sampling::GREEDY, step: step as u32 + 1 };
        let next = rt.decode(&mut st, &[row]).unwrap();
        let d = max_diff(&rt.step_logits(&st, 0, 1).unwrap(), want);
        eprintln!("decode {step}: max abs {d:e}");
        worst = worst.max(d);
        assert_eq!(next[0], r.greedy[step + 1], "decode step {step}");
    }
    assert!(worst < WINDOW_ROUNDING, "max abs {worst}");
}

#[test]
#[ignore = "needs a GPU"]
fn a_chunk_wider_than_the_window_is_split_to_it() {
    let r = reference();
    let rt = runtime(1, 128);
    assert_eq!(rt.prefill_chunk_limit(), WINDOW);
    drop(rt);
    for chunk in [1, 3, WINDOW] {
        let mut rt = runtime(1, 128);
        let first = prefill(&mut rt, 0, &r.tokens, 0, chunk);
        assert_eq!(decode(&mut rt, 0, first, r.tokens.len(), r.greedy.len() - 1), r.greedy, "chunk {chunk}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_cached_prefix_resumes_in_another_slot_with_the_readers_window() {
    let r = reference();
    let mut rt = runtime(2, WINDOW);
    let shared: Vec<u32> = (0..pages() as u32).collect();
    let spare: Vec<u32> = (pages() as u32..2 * pages() as u32).collect();
    let cut = 48;
    rt.set_block_table(0, &shared).unwrap();
    prefill(&mut rt, 0, &r.tokens[..cut], 0, WINDOW);
    let snap: StateSnapshot = rt.snapshot_state_blocking(0).unwrap();
    let queued = rt.snapshot_state_async(0).unwrap();
    assert_eq!(snap.pending(), queued.pending(), "both snapshot paths hold the same window");
    rt.set_block_table(0, &spare).unwrap();
    rt.reset_slot(0).unwrap();
    let other: Vec<u32> = r.tokens.iter().rev().copied().collect();
    prefill(&mut rt, 0, &other, 0, WINDOW);
    rt.set_block_table(1, &shared).unwrap();
    rt.restore_state(1, &snap).unwrap();
    let first = prefill(&mut rt, 1, &r.tokens, cut, 5);
    assert_eq!(decode(&mut rt, 1, first, r.tokens.len(), r.greedy.len() - 1), r.greedy);
}

#[test]
#[ignore = "needs a GPU"]
fn a_sequence_parked_on_the_host_or_disk_resumes_with_the_shared_kv_and_the_window() {
    let r = reference();
    let disk = std::env::temp_dir().join(format!("lastkv-swap-{}", std::process::id()));
    std::fs::create_dir_all(&disk).unwrap();
    for nvme in [None, Some(disk.display().to_string())] {
        let mut s = engine();
        s.runtime.offload.nvme_path = nvme.clone();
        let mut rt = runtime_of(&s, 2, WINDOW);
        let home: Vec<u32> = (0..pages() as u32).collect();
        let away: Vec<u32> = (pages() as u32..2 * pages() as u32).rev().collect();
        rt.set_block_table(0, &home).unwrap();
        rt.set_block_table(1, &away).unwrap();
        let first = prefill(&mut rt, 0, &r.tokens, 0, WINDOW);
        let before = decode(&mut rt, 0, first, r.tokens.len(), 2);
        let parked = rt.park(0, &home).unwrap();
        let window: usize = specrt::state::sequence(&s).filter(|x| specrt::state::windowed(x)).map(|x| x.sequence_bytes(&s)).sum();
        assert!(parked.bytes >= home.len() * specrt::state::kv_block_bytes(&s, 2) + window, "{} bytes parked", parked.bytes);
        let other: Vec<u32> = r.tokens.iter().rev().copied().collect();
        for slot in [0, 1] {
            rt.reset_slot(slot).unwrap();
            prefill(&mut rt, slot, &other, 0, WINDOW);
        }
        rt.resume(1, &away, &parked).unwrap();
        let after = decode(&mut rt, 1, *before.last().unwrap(), r.tokens.len() + 2, r.greedy.len() - 3);
        assert_eq!([&before[..2], &after[..]].concat(), r.greedy, "swap to {nvme:?}");
    }
    std::fs::remove_dir_all(&disk).unwrap();
}

fn turns(cache: bool) -> (Vec<Vec<u32>>, Vec<usize>) {
    use specrt::sched::{Config, Event, GpuExecutor, Request, Scheduler};
    let layout = Layout { max_ctx: MAX_CTX, slots: 2, kv_blocks: 3 * pages(), prefill_chunk: 64, kv_planes: 1, kv_headroom: 0, state_on_demand: true };
    let rt = Runtime::load_layout(&engine(), layout).unwrap();
    let prefix_cache = specrt::spec::PrefixCacheOptions { enabled: cache, snapshot_interval: 16, max_snapshots: 8, max_blocks: 0, async_snapshots: true };
    let mut sched = Scheduler::new(GpuExecutor::new(rt).unwrap(), Config { max_num_seqs: 2, max_batched_tokens: 128, prefix_cache, ..Config::default() });
    let mut prompt = reference().tokens;
    let (mut outs, mut cached) = (Vec::new(), Vec::new());
    for turn in 0..4u32 {
        let id = sched.submit(Request { prompt: prompt.clone(), max_tokens: 12, sampling: Sampling::GREEDY, stop: vec![], salt: String::new(), media: Vec::new(), grammar: None }).unwrap();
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
        prompt.extend((0..17u32).map(|j| (j * 53 + turn * 31 + 9) % 500 + 2));
        outs.push(got);
    }
    (outs, cached)
}

#[test]
#[ignore = "needs a GPU"]
fn served_turns_reuse_the_cached_prefix_and_keep_their_output() {
    let (off, none) = turns(false);
    let (on, cached) = turns(true);
    assert_eq!(none, vec![0; 4]);
    assert!(cached[1..].iter().all(|&c| c > 0), "every next turn hit the previous one: {cached:?}");
    assert_eq!(on, off);
}

#[test]
#[ignore = "needs a GPU"]
fn two_sequences_decode_side_by_side_with_their_own_windows() {
    let r = reference();
    let other: Vec<u32> = r.tokens.iter().rev().copied().collect();
    let alone = {
        let mut rt = runtime(1, WINDOW);
        let first = prefill(&mut rt, 0, &other, 0, WINDOW);
        decode(&mut rt, 0, first, other.len(), 4)
    };
    let mut rt = runtime(2, WINDOW);
    rt.set_block_table(0, &(0..pages() as u32).rev().collect::<Vec<_>>()).unwrap();
    rt.set_block_table(1, &(pages() as u32..2 * pages() as u32).collect::<Vec<_>>()).unwrap();
    let mut out = [vec![prefill(&mut rt, 0, &r.tokens, 0, WINDOW)], vec![prefill(&mut rt, 1, &other, 0, 7)]];
    let mut st = rt.stepper().unwrap();
    for step in 0..4 {
        let rows: Vec<DecodeRow> =
            out.iter().enumerate().map(|(slot, o)| DecodeRow { slot, token: *o.last().unwrap(), pos: r.tokens.len() + step, sampling: Sampling::GREEDY, step: step as u32 + 1 }).collect();
        for (o, t) in out.iter_mut().zip(rt.decode(&mut st, &rows).unwrap()) {
            o.push(t);
        }
    }
    assert_eq!(out[0], r.greedy[..5]);
    assert_eq!(out[1], alone);
}
