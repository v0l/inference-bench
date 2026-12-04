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
