use specrt::prefix::StateSnapshot;
use specrt::runtime::{DecodeRow, Layout, Runtime, Sampling};
use specrt::spec::Spec;
use std::path::{Path, PathBuf};

const NAME: &str = "tiny-lastkv";
const TOLERANCE: f32 = 2e-3;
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
    let layout = Layout { max_ctx: MAX_CTX, slots, kv_blocks: slots * pages(), prefill_chunk: chunk, kv_planes: 2, kv_headroom: 0, state_on_demand: false };
    Runtime::load_layout(&engine(), layout).unwrap_or_else(|e| panic!("{e:#}"))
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
    assert!(worst < TOLERANCE, "max abs {worst}");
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
