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

#[test]
fn the_block_drafter_module_holds_every_stage_kernel_in_plan_order() {
    let module = specrt::codegen::Module::generate_kv(&v41_spec(), 256, 1, &kir::Target::sm_120()).unwrap_or_else(|e| panic!("{e:#}"));
    let at = |n: &str| module.source.find(&format!("{n}(")).unwrap_or_else(|| panic!("{n} is not in the module"));
    for n in specrt::codegen::BLOCK_DRAFT_KERNELS {
        assert!(module.kernels.contains(&n), "{n}");
        at(n);
    }
    let rope = module.source.split("block_kv_rope(").nth(1).unwrap();
    assert!(rope.contains("ROT_SPAN"), "the kv rope stage is a span rope");
}

#[test]
fn the_block_draft_plan_runs_the_ops_in_the_order_of_the_host_reference() {
    use specrt::plan::{Op, Phase, Plan};
    let spec = v41_spec();
    let plan = Plan::build(&spec, Phase::Decode, true);
    let ops = &plan.block_draft;
    let at = |op: &Op| ops.iter().position(|o| o == op).unwrap_or_else(|| panic!("{op:?} is not in the block draft plan"));
    assert!(at(&Op::BlockIn) < at(&Op::HyperExpand));
    assert!(at(&Op::HyperExpand) < at(&Op::HyperPre { site: 0 }));
    assert!(at(&Op::HyperPre { site: 0 }) < at(&Op::BlockQ));
    assert!(at(&Op::BlockQ) < at(&Op::BlockKv));
    assert!(at(&Op::BlockKv) < at(&Op::BlockOut));
    assert!(at(&Op::BlockOut) < at(&Op::HyperPost));
    assert!(at(&Op::HyperPost) < at(&Op::HyperPre { site: 1 }));
    assert!(at(&Op::HyperPre { site: 1 }) < at(&Op::MoeRoute));
    assert!(at(&Op::MoeRoute) < at(&Op::MoeExperts) && at(&Op::MoeExperts) < at(&Op::MoeCombine));
    assert_eq!(ops.iter().filter(|o| **o == Op::HyperPost).count(), 2);
    assert_eq!(ops.last(), Some(&Op::BlockHead), "the head runs once, after the last hyper post");
    assert!(at(&Op::HyperMean) < at(&Op::BlockHead), "the carry mean collapses the streams before the head");
    assert!(plan.mtp.is_empty() && plan.mtp_head.is_empty(), "the chained draft lists stay empty");
}

#[test]
fn models_without_a_block_drafter_have_an_empty_block_draft_plan() {
    use specrt::plan::{Phase, Plan};
    let json = std::fs::read_to_string(root().join("tiny-qwen3.5-mtp/config.json")).unwrap();
    let spec = specrt::spec::Spec::from_hf_config_serving(&json).unwrap();
    assert!(Plan::build(&spec, Phase::Decode, true).block_draft.is_empty());
    let mut off = v41_spec();
    off.mtp = None;
    assert!(Plan::build(&off, Phase::Decode, true).block_draft.is_empty());
}

#[test]
fn the_block_drafter_weights_of_every_mtp_layer_resolve_on_the_tiny_fixture() {
    let spec = v41_spec();
    let ck = specrt::weights::Checkpoint::open(&root().join("tiny-deepseek-v41")).unwrap().renamed(&spec.tensors);
    let w = ck.block_draft(&spec).unwrap_or_else(|e| panic!("{e:#}"));
    let (c, t, _) = setup();
    assert_eq!(w.layers.len(), c.layers);
    let h = c.hidden_size;
    assert_eq!(w.main_proj.floats().unwrap().len(), h * c.targets.len() * h);
    assert_eq!(w.main_norm.len(), h);
    let rank = spec.block_drafter().unwrap().1.markov_rank;
    assert_eq!(w.markov_head.len(), c.vocab_size * rank);
    assert_eq!(w.confidence.len(), h + rank);
    for (s, layer) in w.layers.iter().enumerate() {
        assert_eq!(layer.ln1.len(), h);
        assert_eq!(layer.hyper.len(), 6);
        assert!(layer.moe.is_some());
        let sinks = layer.extra.iter().find(|(n, _)| n == "sinks").map(|(_, v)| v.clone()).unwrap();
        assert_eq!(sinks.as_slice(), t.get(&format!("mtp.{s}.attn.attn_sink")).unwrap());
        let q_a = layer.matrices.iter().find(|(n, _)| n == "q_a_proj").map(|(_, v)| v.floats().unwrap()).unwrap();
        assert_eq!(q_a.as_slice(), t.get(&format!("mtp.{s}.attn.wq_a.weight")).unwrap());
    }
    assert_eq!(w.markov_embed.as_slice(), t.get(&format!("mtp.{}.markov_head.embed.weight", c.layers - 1)).unwrap());
}

#[test]
fn a_model_without_mtp_has_no_block_drafter_weights_to_load() {
    let json = std::fs::read_to_string(root().join("tiny-qwen3.5-mtp/config.json")).unwrap();
    let spec = specrt::spec::Spec::from_hf_config_serving(&json).unwrap();
    assert!(spec.block_drafter().is_none());
    let ck = specrt::weights::Checkpoint::open(&root().join("tiny-qwen3.5-mtp")).unwrap();
    assert!(ck.block_draft(&spec).is_err());
}

#[test]
fn ring_spans_cover_every_row_once_across_the_wrap() {
    use specrt::runtime::block_device::ring_spans;
    for ring in 1..9 {
        for start in 0..20 {
            for rows in 0..=ring {
                let got: Vec<(usize, usize)> = ring_spans(start, rows, ring).into_iter().flat_map(|(from, to)| to.enumerate().map(move |(i, cell)| (from + i, cell))).collect();
                let want: Vec<(usize, usize)> = (0..rows).map(|i| (i, (start + i) % ring)).collect();
                assert_eq!(got, want, "start {start} rows {rows} ring {ring}");
            }
        }
    }
}

#[test]
fn the_drafter_owns_an_f32_normed_input_buffer_because_the_shared_one_is_one_element_on_the_tensor_core_path() {
    use specrt::runtime::block_device::{Dims, float_table};
    use specrt::runtime::block_draft::BlockPlan;
    let spec = v41_spec();
    let d = Dims::new(&spec, &BlockPlan::from_spec(&spec).unwrap(), 3).unwrap();
    let table: std::collections::BTreeMap<_, _> = float_table(&d).into_iter().collect();
    assert_eq!(table.get("xn"), Some(&(3 * d.n * d.hidden)), "the normed block rows of every sequence have their own buffer");
    let plan = specrt::plan::Plan::build(&spec, specrt::plan::Phase::Decode, true);
    let norm = plan.block_draft.iter().find_map(|o| match o {
        specrt::plan::Op::Norm { into, .. } => Some(*into),
        _ => None,
    });
    assert_eq!(norm, Some(specrt::plan::Buf::Xn), "the plan norms into Xn, which the drafter redirects");
}

#[test]
fn the_device_stage_table_names_every_stage_the_host_reference_emits_with_the_same_size() {
    use specrt::runtime::block_device::{Dims, float_table, stage_names};
    use specrt::runtime::block_draft::BlockPlan;
    let (c, t, meta) = setup();
    let spec = v41_spec();
    let plan = BlockPlan::from_spec(&spec).unwrap();
    let d = Dims::new(&spec, &plan, 1).unwrap();
    let rows = meta["rows"].as_u64().unwrap() as usize;
    let pos = meta["rounds"][0]["pos"].as_u64().unwrap() as usize;
    let token = meta["rounds"][0]["token"].as_u64().unwrap() as usize;
    let taps = split_taps(&floats("dspark.taps.bin"), c.targets.len(), rows, c.hidden_size);
    let mut seen: Vec<(String, usize)> = Vec::new();
    draft_window_with(&c, &t, &taps, 0, token, pos, &mut |name, v| seen.push((name.to_string(), v.len()))).unwrap();
    let want = stage_names(c.layers);
    let got: Vec<&str> = seen.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(got, want.iter().map(String::as_str).collect::<Vec<_>>(), "the host emits the stages in the order of the device table");
    let size = |n: &str| seen.iter().find(|(s, _)| s == n).unwrap().1;
    let table: std::collections::BTreeMap<_, _> = float_table(&d).into_iter().collect();
    let live = (pos + 1).min(d.window);
    assert_eq!(size("main_x"), live * d.hidden);
    assert_eq!(size("streams0"), d.n * d.streams * d.hidden);
    for s in 0..c.layers {
        assert_eq!(size(&format!("l{s}.q")), table["q"]);
        assert_eq!(size(&format!("l{s}.peers")), (live + d.n) * d.head_dim);
        assert_eq!(size(&format!("l{s}.attn")), table["o_heads"]);
        assert_eq!(size(&format!("l{s}.y")), d.n * d.hidden);
        assert_eq!(size(&format!("l{s}.streams")), d.n * d.streams * d.hidden);
    }
    assert_eq!(size("base_logits"), table["logits"]);
    assert_eq!(size("confidence"), table["conf"]);
}

fn v41_spec() -> specrt::spec::Spec {
    let json = std::fs::read_to_string(root().join("tiny-deepseek-v41/config.json")).unwrap();
    let mut spec = specrt::spec::Spec::from_hf_config_serving(&json).unwrap();
    spec.mtp.as_mut().unwrap().speculate = true;
    spec
}

#[test]
fn a_v41_spec_drafts_by_default_and_loads_no_drafter_when_speculation_is_off() {
    let json = std::fs::read_to_string(root().join("tiny-deepseek-v41/config.json")).unwrap();
    let on = specrt::spec::Spec::from_hf_config_serving(&json).unwrap();
    assert!(on.block_drafter().is_some());
    assert!(on.speculative().is_none());
    let mut spec = on.clone();
    specrt::serve::SpeculativeOptions { enabled: Some(false), ..Default::default() }.apply(&mut spec).unwrap();
    assert!(spec.block_drafter().is_none(), "a V4.1 checkpoint must not need its mtp tensors with speculation off");
    let plan = specrt::plan::Plan::build(&spec, specrt::plan::Phase::Decode, true);
    assert!(plan.block_draft.is_empty());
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
    let size = spec.block_drafter().unwrap().1.size;
    let asked = |k| specrt::serve::SpeculativeOptions { draft_tokens: Some(specrt::serve::DraftTokens::Fixed(k)), ..Default::default() };
    asked(size).apply(&mut spec).unwrap();
    let e = format!("{:#}", asked(size + 1).apply(&mut spec).unwrap_err());
    assert!(e.contains(&format!("draft_tokens must be 1 to {size}, not {}", size + 1)), "{e}");
    specrt::serve::SpeculativeOptions::default().apply(&mut spec).unwrap();
    assert_eq!(spec.mtp.as_ref().unwrap().draft_tokens, size, "auto drafts the whole block");
    let mut spec = v41_spec();
    spec.hyper.as_mut().unwrap().taps.clear();
    let e = spec.validate().unwrap_err().to_string();
    assert!(e.contains("taps"), "{e}");
}

mod stages {
    use super::*;
    use specrt::runtime::block_draft::stages;

    fn tap_window(c: &BlockDraftConfig, rows: usize, pos: usize) -> Vec<Vec<Vec<f32>>> {
        let taps = split_taps(&floats("dspark.taps.bin"), c.targets.len(), rows, c.hidden_size);
        let h = c.hidden_size;
        (window_start(c, pos)..=pos).map(|r| (0..c.targets.len()).map(|k| taps[k][r * h..(r + 1) * h].to_vec()).collect()).collect()
    }

    fn worst(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs())).fold(0.0, f32::max)
    }

    fn setup_round() -> (BlockDraftConfig, Tensors, usize, usize, usize) {
        let (c, t, meta) = setup();
        let rows = meta["rows"].as_u64().unwrap() as usize;
        let pos = meta["rounds"][0]["pos"].as_u64().unwrap() as usize;
        let token = meta["rounds"][0]["token"].as_u64().unwrap() as usize;
        (c, t, rows, pos, token)
    }

    fn synthetic(c: &BlockDraftConfig, rows: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let h = c.hidden_size;
        let main_x = (0..rows).map(|r| (0..h).map(|d| ((r * 31 + d * 7) % 23) as f32 / 23.0 - 0.5).collect()).collect();
        let x = (0..c.block).map(|r| (0..h).map(|d| ((r * 17 + d * 5) % 19) as f32 / 19.0 - 0.5).collect()).collect();
        (main_x, x)
    }

    #[test]
    fn block_in_matches_the_main_rows_and_the_embedded_streams_of_the_draft() {
        let (c, t, rows, pos, token) = setup_round();
        let ring = tap_window(&c, rows, pos);
        let mut ids = vec![c.noise_token; c.block];
        ids[0] = token;
        let (main, streams) = stages::block_in(&c, &t, &ring, &ids).unwrap();
        let taps = split_taps(&floats("dspark.taps.bin"), c.targets.len(), rows, c.hidden_size);
        let want = main_rows(&c, &t, &taps, 0, pos).unwrap();
        let w = worst(&main, &want[window_start(&c, pos)..]);
        let embed = t.get("embed.weight").unwrap();
        let h = c.hidden_size;
        for (r, s) in streams.iter().enumerate() {
            for k in 0..c.hc_mult {
                assert_eq!(&s[k * h..(k + 1) * h], &embed[ids[r] * h..(ids[r] + 1) * h]);
            }
        }
        println!("worst block_in {w:e}");
        assert!(w < LOGITS_BOUND);
    }

    #[test]
    fn block_kv_and_block_q_match_the_keys_and_queries_of_the_draft_attention() {
        let (c, t, rows, pos, _) = setup_round();
        let (main_x, x) = synthetic(&c, rows);
        let trace = attention_trace(&c, &t, "mtp.0", &x, &main_x, pos).unwrap();
        let lo = window_start(&c, pos);
        let window: Vec<(usize, &[f32])> = (lo..=pos).map(|p| (p, main_x[p].as_slice())).collect();
        let block: Vec<(usize, &[f32])> = (0..c.block).map(|i| (pos + 1 + i, x[i].as_slice())).collect();
        let peers: Vec<(usize, &[f32])> = window.iter().chain(block.iter()).cloned().collect();
        let kv = stages::block_kv(&c, &t, "mtp.0", &peers).unwrap();
        let want: Vec<Vec<f32>> = trace.window_keys.iter().chain(trace.block_keys.iter()).cloned().collect();
        let (wk, wq) = (worst(&kv, &want), worst(&stages::block_q(&c, &t, "mtp.0", &block).unwrap(), &trace.queries));
        println!("worst block_kv {wk:e} block_q {wq:e}");
        assert!(wk < LOGITS_BOUND && wq < LOGITS_BOUND);
    }

    #[test]
    fn block_out_matches_the_attention_output_and_the_head_logits_of_the_draft() {
        let (c, t, rows, pos, token) = setup_round();
        let (main_x, x) = synthetic(&c, rows);
        let trace = attention_trace(&c, &t, "mtp.0", &x, &main_x, pos).unwrap();
        let got = stages::block_out_attention(&c, &t, "mtp.0", &trace.attended, pos + 1).unwrap();
        let want = block_attention(&c, &t, "mtp.0", &x, &main_x, pos).unwrap();
        let w = worst(&got, &want);
        let taps = split_taps(&floats("dspark.taps.bin"), c.targets.len(), rows, c.hidden_size);
        let round = draft_round(&c, &t, &taps, rows, token, pos).unwrap();
        let head = stages::block_out_head(&c, &t, &round.hidden[0]).unwrap();
        let wh = head.iter().zip(&round.base_logits[0]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("worst block_out attention {w:e} head {wh:e}");
        assert!(w < LOGITS_BOUND && wh < LOGITS_BOUND);
    }
}
