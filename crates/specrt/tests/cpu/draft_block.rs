use serde_json::Value;
use specrt::draft_block::*;
use std::path::{Path, PathBuf};

const LOGITS_BOUND: f32 = 1e-5;
const CONFIDENCE_BOUND: f32 = 1e-5;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn floats(name: &str) -> Vec<f32> {
    std::fs::read(root().join("v41_dspark").join(name)).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn setup() -> (BlockDraftConfig, Tensors, Value) {
    let fixture = root().join("tiny-deepseek-v41");
    let config = BlockDraftConfig::from_hf(&std::fs::read_to_string(fixture.join("config.json")).unwrap()).unwrap();
    let tensors = Tensors::load(&fixture.join("model.safetensors"), wants).unwrap();
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(root().join("v41_dspark/dspark.json")).unwrap()).unwrap();
    (config, tensors, meta)
}

fn split_taps(all: &[f32], targets: usize, rows: usize, h: usize) -> Vec<Vec<f32>> {
    (0..targets).map(|t| all[t * rows * h..(t + 1) * rows * h].to_vec()).collect()
}

#[test]
fn block_draft_round_matches_the_torch_oracle() {
    let (c, t, meta) = setup();
    let rows = meta["rows"].as_u64().unwrap() as usize;
    let taps = split_taps(&floats("dspark.taps.bin"), c.targets.len(), rows, c.hidden_size);
    let mut worst = 0f32;
    let mut worst_conf = 0f32;
    for (j, round) in meta["rounds"].as_array().unwrap().iter().enumerate() {
        let pos = round["pos"].as_u64().unwrap() as usize;
        let token = round["token"].as_u64().unwrap() as usize;
        let got = draft_round(&c, &t, &taps, rows, token, pos).unwrap();
        let want_ids: Vec<usize> = round["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        assert_eq!(got.ids, want_ids, "round {j} draft tokens");
        let want = floats(&format!("dspark.{j}.logits.bin"));
        for (r, row) in got.logits.iter().enumerate() {
            for (v, w) in row.iter().zip(&want[r * c.vocab_size..(r + 1) * c.vocab_size]) {
                worst = worst.max((v - w).abs());
            }
        }
        for (g, w) in got.confidence.iter().zip(round["confidence"].as_array().unwrap()) {
            worst_conf = worst_conf.max((g - w.as_f64().unwrap() as f32).abs());
        }
    }
    println!("worst logits {worst:e} worst confidence {worst_conf:e}");
    assert!(worst < LOGITS_BOUND, "logits differ from torch by {worst}");
    assert!(worst_conf < CONFIDENCE_BOUND, "confidence differs from torch by {worst_conf}");
}

fn scan_reference(q: &[f32], window: &[Vec<f32>], peers: &[Vec<f32>], sink: f32, scale: f32, warps: usize) -> Vec<f32> {
    let hd = q.len();
    let mut state = vec![(f32::NEG_INFINITY, 0f32, vec![0f32; hd]); warps];
    let keys: Vec<&Vec<f32>> = window.iter().chain(peers.iter()).collect();
    for (t, key) in keys.iter().enumerate() {
        let (m, l, acc) = &mut state[t % warps];
        let s = q.iter().zip(key.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
        let m_new = m.max(s);
        let corr = if *m == f32::NEG_INFINITY { 0.0 } else { (*m - m_new).exp() };
        let p = (s - m_new).exp();
        *l = *l * corr + p;
        for d in 0..hd {
            acc[d] = acc[d] * corr + p * key[d];
        }
        *m = m_new;
    }
    let live = || state.iter().filter(|s| s.0 != f32::NEG_INFINITY);
    let top = state.iter().fold(sink, |t, s| t.max(s.0));
    let denom = (sink - top).exp() + live().map(|s| s.1 * (s.0 - top).exp()).sum::<f32>();
    (0..hd).map(|d| live().map(|s| s.2[d] * (s.0 - top).exp()).sum::<f32>() / denom).collect()
}

#[test]
fn block_scan_with_peers_matches_the_block_attention_of_the_draft() {
    let (c, t, meta) = setup();
    let rows = meta["rows"].as_u64().unwrap() as usize;
    let h = c.hidden_size;
    let main_x: Vec<Vec<f32>> = (0..rows).map(|r| (0..h).map(|d| ((r * 31 + d * 7) % 23) as f32 / 23.0 - 0.5).collect()).collect();
    let x: Vec<Vec<f32>> = (0..c.block).map(|r| (0..h).map(|d| ((r * 17 + d * 5) % 19) as f32 / 19.0 - 0.5).collect()).collect();
    let pos = meta["rounds"][0]["pos"].as_u64().unwrap() as usize;
    let trace = attention_trace(&c, &t, "mtp.0", &x, &main_x, pos).unwrap();
    let hd = c.head_dim;
    let mut worst = 0f32;
    for (i, q) in trace.queries.iter().enumerate() {
        for head in 0..c.num_attention_heads {
            let want = &trace.attended[i][head * hd..(head + 1) * hd];
            let got = scan_reference(&q[head * hd..(head + 1) * hd], &trace.window_keys, &trace.block_keys, trace.sinks[head], trace.scale, 4);
            for (g, w) in got.iter().zip(want) {
                worst = worst.max((g - w).abs());
            }
        }
    }
    println!("worst scan against block attention {worst:e}");
    assert!(worst < LOGITS_BOUND, "scan reference differs from the draft block attention by {worst}");
    assert_eq!(trace.block_keys.len(), c.block);
}
