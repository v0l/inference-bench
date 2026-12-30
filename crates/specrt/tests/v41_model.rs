use specrt::family::Registry as Families;
use specrt::plan::{Op, Phase, Plan};
use specrt::runtime::Runtime;
use specrt::spec::{Block, Spec};
use std::path::{Path, PathBuf};

const V41: &str = "tiny-deepseek-v41";

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

fn config() -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(fixture(V41).join("config.json")).unwrap()).unwrap()
}

fn spec() -> Spec {
    let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &config().to_string()).unwrap_or_else(|e| panic!("{e:#}"));
    spec.name = V41.into();
    spec.repo = fixture(V41).display().to_string();
    spec
}

fn text(key: &str) -> Vec<usize> {
    config()["text_config"][key].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect()
}

#[test]
fn the_nested_text_config_reads_ratios_one_and_two_as_layer_kinds() {
    let spec = spec();
    spec.runnable().unwrap_or_else(|e| panic!("{e:#}"));
    let ratios = text("compress_ratios");
    let want: Vec<Block> = ratios[..spec.layers.count].iter().map(|r| if *r == 0 { Block::Sliding } else { Block::Indexed }).collect();
    assert_eq!(spec.layers.pattern, want);
    for (l, r) in ratios[..spec.layers.count].iter().enumerate() {
        assert_eq!(spec.layer_value("ratio", l), Some(*r as f64), "layer {l}");
    }
    let hyper = spec.hyper.as_ref().unwrap();
    assert!(hyper.carry && hyper.head.is_none());
    assert!(spec.vision.as_ref().is_some_and(|v| v.config.padded()), "the padded vision tower is read");
}

#[test]
fn shared_layers_read_the_kv_and_index_state_of_the_source_below_them() {
    let spec = spec();
    let kv = text("kv_source_layer_ids");
    let index = text("index_source_layer_ids");
    let comp = specrt::state::named(&spec, "comp").unwrap();
    assert_eq!(comp.layer_count(&spec), kv.len(), "only kv sources keep compressed entries");
    for l in 0..spec.layers.count {
        if spec.layer_value("ratio", l) == Some(0.0) {
            continue;
        }
        let source = *kv.iter().filter(|&&s| s <= l).max().unwrap();
        let slot = kv.iter().position(|&s| s == source).unwrap();
        assert_eq!(spec.state_slot("comp@kv_from", l).unwrap(), slot, "layer {l} reads layer {source}");
        assert_eq!(spec.layer_value("index_from", l), Some(*index.iter().filter(|&&s| s <= l).max().unwrap() as f64));
        assert_eq!(spec.reads_from(l), source.min(*index.iter().filter(|&&s| s <= l).max().unwrap()));
    }
}

#[test]
fn a_stage_cut_never_separates_a_reader_from_its_source() {
    let spec = spec();
    let kv = text("kv_source_layer_ids");
    let reader = (kv[0] + 1..spec.layers.count).find(|&l| spec.layer_value("ratio", l).unwrap() > 0.0 && !kv.contains(&l)).unwrap();
    let device = |name: &str| -> specrt::placement::DeviceConfig { toml::from_str(&format!("name = \"{name}\"\nmemory_gib = 64.0\nbandwidth_gbs = 1000.0\ntflops = 100.0\n")).unwrap() };
    let place = |cut: usize| {
        let mut c: specrt::placement::PlacementConfig = toml::from_str("").unwrap();
        c.devices = vec![device("a"), device("b")];
        c.stages = vec![specrt::placement::StageConfig { device: "a".into(), layers: [0, cut] }, specrt::placement::StageConfig { device: "b".into(), layers: [cut, spec.layers.count] }];
        c.place(&spec)
    };
    let err = place(reader).expect_err("a cut just above the source splits the reader from it");
    assert!(format!("{err:#}").contains("reads state of layer") || format!("{err:#}").contains("prelude layer"), "{err:#}");
    let mut spec = spec;
    spec.prelude = None;
    let place = |cut: usize| {
        let mut c: specrt::placement::PlacementConfig = toml::from_str("").unwrap();
        c.devices = vec![device("a"), device("b")];
        c.stages = vec![specrt::placement::StageConfig { device: "a".into(), layers: [0, cut] }, specrt::placement::StageConfig { device: "b".into(), layers: [cut, spec.layers.count] }];
        c.place(&spec)
    };
    let err = place(reader).expect_err("a cut just above the source splits the reader from it");
    assert!(format!("{err:#}").contains("reads state of layer"), "{err:#}");
    let safe = (1..spec.layers.count).find(|&cut| (cut..spec.layers.count).all(|l| spec.reads_from(l) >= cut)).expect("a cut that keeps every reader with its source");
    place(safe).unwrap_or_else(|e| panic!("cut at {safe}: {e:#}"));
}

#[test]
fn the_plan_runs_engram_before_the_attention_mix_and_carries_the_pre_mix() {
    let spec = spec();
    for phase in [Phase::Prefill, Phase::Decode] {
        let plan = Plan::build(&spec, phase, true);
        assert_eq!(plan.head.last(), Some(&Op::HyperExpand), "{phase:?}");
        assert_eq!(plan.tail.first(), Some(&Op::HyperMean), "{phase:?}");
        let ops = plan.layer_of(Block::Indexed, true);
        let first_pre = ops.iter().position(|o| matches!(o, Op::HyperPre { .. })).unwrap();
        assert!(ops[..first_pre].iter().any(|o| matches!(o, Op::Prelude { .. })), "{phase:?}");
        specrt::signature::validate_plan(&plan, &spec).unwrap_or_else(|e| panic!("{phase:?}: {e:#}"));
    }
}

#[test]
fn a_spec_with_described_attention_emits_only_the_rope_kv_stock_kernels() {
    let spec = spec();
    assert!(!spec.attention.node.is_empty());
    let kernels = specrt::codegen::attention_kernels(&spec, 1, 2048, &kir::Target::sm_120()).unwrap();
    assert!(kernels.is_empty());
    let module = specrt::codegen::Module::generate_kv(&spec, 2048, 1, &kir::Target::sm_120()).unwrap();
    for stock in ["attention_split", "attention_reduce", "flash_attention", "flash_mma", "batch_decode_attention", "batch_decode_combine", "decode_step_combine"] {
        assert!(!module.kernels.contains(&stock), "{stock} is emitted for a described attention spec");
    }
    assert!(module.kernels.contains(&"qk_norm_rope") && module.kernels.contains(&"kv_norm_rope"));
}

#[test]
fn a_context_shorter_than_index_topk_still_builds_the_module() {
    let mut config = config();
    config["text_config"]["index_topk"] = serde_json::json!(512);
    config["text_config"]["candidate_topk_blocks"] = serde_json::json!(2048);
    config["text_config"]["candidate_block_size"] = serde_json::json!(8);
    let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &config.to_string()).unwrap_or_else(|e| panic!("{e:#}"));
    spec.name = V41.into();
    spec.repo = fixture(V41).display().to_string();
    specrt::codegen::Module::generate_kv(&spec, 128, 1, &kir::Target::sm_120()).unwrap_or_else(|e| panic!("{e:#}"));
}

#[test]
fn the_module_builds_every_v41_kernel_from_descriptions() {
    let module = specrt::codegen::Module::generate_kv(&spec(), 256, 1, &kir::Target::sm_120()).unwrap_or_else(|e| panic!("{e:#}"));
    for k in ["hyper_carry_pre", "hyper_carry_expand", "hyper_carry_mean", "hyper_tap", "v41_pool", "v41_topk", "v41_attn", "v41_engram_hash", "v41_engram_gate"] {
        assert!(module.kernels.contains(&k) && module.source.contains(&format!("{k}(")), "{k}");
    }
}

#[test]
fn the_spec_taps_the_dspark_target_layers_with_a_window_ring() {
    let spec = spec();
    let hyper = spec.hyper.as_ref().unwrap();
    assert_eq!(hyper.taps, text("dspark_target_layer_ids"));
    assert_eq!(hyper.tap_rows, config()["text_config"]["sliding_window"].as_u64().unwrap() as usize);
    let plan = specrt::plan::Plan::build(&spec, Phase::Prefill, true);
    let taps = plan.blocks.iter().flat_map(|b| b.ops.iter()).filter(|o| **o == Op::HyperTap).count();
    assert!(taps > 0, "the layer blocks carry the tap op");
}

#[test]
fn the_engram_hash_ids_equal_the_reference() {
    let dir = std::env::var_os("SPECRT_REF_DIR").map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("out"));
    let Ok(text) = std::fs::read_to_string(dir.join(format!("{V41}.ref.json"))) else { return };
    let meta: serde_json::Value = serde_json::from_str(&text).unwrap();
    let json = std::fs::read_to_string(fixture(V41).join("tokenizer.json")).unwrap();
    let spec = spec();
    let normalizer = &spec.prelude.as_ref().unwrap().token_map.as_ref().unwrap().normalizer;
    let (map, size) = specrt::weights::build_token_map(&json, normalizer).unwrap();
    let want: Vec<i32> = meta["token_map"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
    assert_eq!(map, want);
    assert_eq!(size, config()["text_config"]["engram_compressed_vocab_size"].as_u64().unwrap() as usize);
}

fn reference() -> (Vec<u32>, Vec<u32>, usize, Vec<f32>) {
    let dir = std::env::var_os("SPECRT_REF_DIR").map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("out"));
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{V41}.ref.json"))).unwrap()).unwrap();
    let ids = |k: &str| -> Vec<u32> { meta[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect() };
    let bytes = std::fs::read(dir.join(format!("{V41}.ref.bin"))).unwrap();
    let logits = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    (ids("tokens"), ids("greedy"), meta["vocab"].as_u64().unwrap() as usize, logits)
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_deepseek_v41.py output in SPECRT_REF_DIR"]
fn the_v41_model_matches_the_reference() {
    let (tokens, greedy, vocab, want) = reference();
    let mut rt = Runtime::load_batched(&spec(), 256, 1).unwrap();
    let ours = rt.prompt_logits(&tokens).unwrap();
    assert_eq!(ours.len(), want.len());
    let max_abs = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("{V41} prefill max_abs {max_abs}");
    assert!(max_abs < 5e-2, "max abs diff {max_abs}");
    let top = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    for r in 0..tokens.len() {
        let span = r * vocab..(r + 1) * vocab;
        assert_eq!(top(&ours[span.clone()]), top(&want[span]), "row {r}");
    }
    let got = rt.generate_batch(std::slice::from_ref(&tokens), greedy.len()).unwrap();
    assert_eq!(got.tokens[0], greedy, "decode greedy");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_split_index_topk_merges_several_filled_parts_like_the_one_block_writer() {
    let s = spec();
    let tokens: Vec<u32> = (0..1500u32).map(|i| (i * 37 + i / 7 + 11) % 200 + 3).collect();
    let mut short = Runtime::load_batched(&s, 2048, 1).unwrap();
    let want = short.generate_batch(std::slice::from_ref(&tokens), 48).unwrap();
    assert_eq!(short.split_launches(), 0);
    drop(short);
    let mut long = Runtime::load_batched(&s, 32_768, 1).unwrap();
    let got = long.generate_batch(std::slice::from_ref(&tokens), 48).unwrap();
    assert!(long.split_launches() > 0);
    assert_eq!(got.tokens[0], want.tokens[0]);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_split_index_topk_decodes_the_same_tokens_as_the_one_block_writer() {
    let s = spec();
    let tokens: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % 200 + 3).collect();
    let mut short = Runtime::load_batched(&s, 256, 1).unwrap();
    let want = short.generate_batch(std::slice::from_ref(&tokens), 24).unwrap();
    assert_eq!(short.split_launches(), 0, "256 keys keep the scores in shared memory");
    drop(short);
    let mut long = Runtime::load_batched(&s, 32_768, 1).unwrap();
    let got = long.generate_batch(std::slice::from_ref(&tokens), 24).unwrap();
    assert!(long.split_launches() > 0, "a 32768 key context streams and launches the split writer and its merge");
    assert_eq!(got.tokens[0], want.tokens[0], "split decode greedy equals the one block writer");
}

fn miss(spec: &Spec, what: &str) {
    let (tokens, _, _, want) = reference();
    let mut rt = Runtime::load_batched(spec, 256, 1).unwrap();
    let ours = rt.prompt_logits(&tokens).unwrap();
    let max_abs = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("{V41} {what} max_abs {max_abs}");
    assert!(max_abs > 0.5, "{what}: still within {max_abs} of the reference, so the check does not reach it");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_deepseek_v41.py output in SPECRT_REF_DIR"]
fn without_engram_the_model_misses_the_reference() {
    let mut spec = spec();
    spec.prelude = None;
    miss(&spec, "no engram");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_deepseek_v41.py output in SPECRT_REF_DIR"]
fn without_candidate_blocks_the_model_misses_the_reference() {
    let mut spec = spec();
    spec.attention.layer_values.get_mut("cand_mode").unwrap().fill(0.0);
    miss(&spec, "no candidate blocks");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_deepseek_v41.py output in SPECRT_REF_DIR"]
fn without_the_carried_pre_mix_the_model_misses_the_reference() {
    let mut spec = spec();
    spec.hyper.as_mut().unwrap().carry = false;
    miss(&spec, "no carried pre mix");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_deepseek_v41.py output in SPECRT_REF_DIR"]
fn reading_the_wrong_kv_source_misses_the_reference() {
    let mut spec = spec();
    let first = text("kv_source_layer_ids")[0] as f64;
    for v in spec.attention.layer_values.get_mut("kv_from").unwrap() {
        if *v > first {
            *v = first;
        }
    }
    miss(&spec, "wrong kv source");
}
