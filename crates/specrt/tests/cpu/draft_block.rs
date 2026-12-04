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

fn markov_kernel(base: &[f32], head: &[f32], embed: &[f32], prev: usize, rank: usize) -> Vec<f32> {
    let e = &embed[prev * rank..(prev + 1) * rank];
    base.iter().enumerate().map(|(v, b)| b + (0..rank).map(|r| head[v * rank + r] * e[r]).sum::<f32>()).collect()
}

fn confidence_kernel(x: &[f32], embed: &[f32], proj: &[f32], prev: usize, rank: usize) -> f32 {
    let e = &embed[prev * rank..(prev + 1) * rank];
    x.iter().zip(proj).map(|(a, b)| a * b).sum::<f32>() + e.iter().zip(&proj[x.len()..]).map(|(a, b)| a * b).sum::<f32>()
}

#[test]
fn markov_and_confidence_kernels_match_the_draft_round() {
    let (c, t, meta) = setup();
    let rows = meta["rows"].as_u64().unwrap() as usize;
    let taps = split_taps(&floats("dspark.taps.bin"), c.targets.len(), rows, c.hidden_size);
    let last = format!("mtp.{}", c.layers - 1);
    let embed = t.get(&format!("{last}.markov_head.embed.weight")).unwrap();
    let head = t.get(&format!("{last}.markov_head.head.weight")).unwrap();
    let proj = t.get(&format!("{last}.confidence_head.proj.weight")).unwrap();
    let (mut worst, mut worst_conf) = (0f32, 0f32);
    for round in meta["rounds"].as_array().unwrap() {
        let pos = round["pos"].as_u64().unwrap() as usize;
        let token = round["token"].as_u64().unwrap() as usize;
        let got = draft_round(&c, &t, &taps, rows, token, pos).unwrap();
        for r in 0..c.block {
            let biased = markov_kernel(&got.base_logits[r], head, embed, got.ids[r], got.markov_rank);
            let conf = confidence_kernel(&got.hidden[r], embed, proj, got.ids[r], got.markov_rank);
            worst = biased.iter().zip(&got.logits[r]).fold(worst, |w, (a, b)| w.max((a - b).abs()));
            worst_conf = worst_conf.max((conf - got.confidence[r]).abs());
        }
    }
    println!("worst markov {worst:e} worst confidence {worst_conf:e}");
    assert!(worst < LOGITS_BOUND && worst_conf < CONFIDENCE_BOUND);
}

#[test]
fn the_host_drafter_through_the_trait_gives_the_dspark_rounds_from_a_window_of_taps() {
    use specrt::runtime::block_draft::{BlockDrafter, HostDrafter};
    let (c, t, meta) = setup();
    let rows = meta["rows"].as_u64().unwrap() as usize;
    let h = c.hidden_size;
    let all = split_taps(&floats("dspark.taps.bin"), c.targets.len(), rows, h);
    let mut drafter = HostDrafter::new(c.clone(), t);
    for round in meta["rounds"].as_array().unwrap() {
        let pos = round["pos"].as_u64().unwrap() as usize;
        let token = round["token"].as_u64().unwrap() as u32;
        let first = window_start(&c, pos);
        let window: Vec<Vec<Vec<f32>>> = (first..=pos).map(|r| (0..c.targets.len()).map(|k| all[k][r * h..(r + 1) * h].to_vec()).collect()).collect();
        let got = drafter.draft(0, &window, pos, token).unwrap();
        let want: Vec<u32> = round["ids"].as_array().unwrap().iter().skip(1).map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(got.tokens, want);
        for (g, w) in got.confidence.iter().zip(round["confidence"].as_array().unwrap()) {
            assert!((g - w.as_f64().unwrap() as f32).abs() < CONFIDENCE_BOUND);
        }
    }
}

fn v41_spec() -> specrt::spec::Spec {
    let json = std::fs::read_to_string(root().join("tiny-deepseek-v41/config.json")).unwrap();
    specrt::spec::Spec::from_hf_config_serving(&json).unwrap()
}

#[test]
fn the_block_drafter_kernels_compile_with_nvrtc_without_a_device() {
    if specrt::hardware::skip_without_nvrtc() {
        return;
    }
    use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
    let module = specrt::codegen::Module::generate_kv(&v41_spec(), 256, 1, &kir::Target::sm_120()).unwrap_or_else(|e| panic!("{e:#}"));
    let opts = CompileOptions { arch: Some("compute_120"), options: vec!["--std=c++17".to_string()], ..Default::default() };
    let ptx = compile_ptx_with_opts(&module.source, opts).unwrap_or_else(|e| panic!("{e:?}")).to_src();
    for name in ["markov_bias", "confidence_head", "v41_block_attn"] {
        assert!(module.kernels.contains(&name) && ptx.contains(name), "{name}");
    }
}

#[test]
fn the_v41_spec_reads_a_block_drafter_from_its_family_and_config() {
    let spec = v41_spec();
    let (m, b) = spec.block_drafter().expect("block drafter");
    let (c, _, _) = setup();
    assert_eq!((m.layers, b.size, b.noise_token, b.markov_rank), (c.layers, c.block, c.noise_token, 32));
    assert!(spec.speculative().is_none(), "the chained draft path stays off");
    assert!(m.layout.is_none());
}

#[test]
fn a_block_drafter_without_taps_or_with_too_many_draft_tokens_is_refused() {
    let mut spec = v41_spec();
    spec.mtp.as_mut().unwrap().draft_tokens = 5;
    let e = spec.validate().unwrap_err().to_string();
    assert!(e.contains("below the block size"), "{e}");
    let mut spec = v41_spec();
    spec.hyper.as_mut().unwrap().taps.clear();
    let e = spec.validate().unwrap_err().to_string();
    assert!(e.contains("taps"), "{e}");
}
