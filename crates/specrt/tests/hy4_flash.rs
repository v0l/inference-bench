use serde_json::Value;
use specrt::spec::{Block, Spec};
use std::path::{Path, PathBuf};

const NAME: &str = "tiny-hy4-flash";

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(NAME)
}

fn config() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture().join("config.json")).unwrap()).unwrap()
}

fn popular(dir: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/popular").join(dir).join("config.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn without_engram(mut v: Value) -> Value {
    let t = v["text_config"].as_object_mut().unwrap();
    t.remove("engram_layer_ids");
    t.insert("engram_n_embed_per_ngram".into(), 0.into());
    v
}

fn spec_of(v: &Value) -> Spec {
    let mut spec = Spec::from_hf_config_serving(&v.to_string()).unwrap_or_else(|e| panic!("{e:#}"));
    spec.repo = fixture().display().to_string();
    spec
}

fn engine_spec() -> Spec {
    spec_of(&without_engram(config()))
}

#[test]
fn the_released_flash_configs_serve_text_and_name_what_they_refuse() {
    let registry = specrt::family::active();
    assert_eq!(registry.for_model_type("hy_v4_flash").map(|f| f.name.as_str()), Some("hy_v4_flash"));
    for repo in ["tencent__Hy4-flash", "tencent__Hy4-flash-FP8", "tencent__Hy4-flash-base"] {
        let spec = Spec::from_hf_config_serving(&popular(repo).to_string()).unwrap_or_else(|e| panic!("{repo}: {e:#}"));
        spec.runnable().unwrap_or_else(|e| panic!("{repo}: {e:#}"));
        assert_eq!(spec.layers.count, 42);
        assert_eq!(spec.prelude.as_ref().map(|p| p.layers.clone()), Some(vec![1, 11, 21, 31]), "{repo}");
        assert_eq!(spec.prelude.as_ref().unwrap().lists["engram_table_rows"][0], vec![164_994_380.0], "the layer 2 table rows are the sum of its head primes");
        assert_eq!((spec.attention.params["heads_s"], spec.attention.params["heads_i"]), (64.0, 32.0));
        assert_eq!(spec.moe.as_ref().unwrap().width(3072), 1536);
        for phase in [specrt::plan::Phase::Prefill, specrt::plan::Phase::Decode] {
            specrt::signature::validate_plan(&specrt::plan::Plan::build(&spec, phase, true), &spec).unwrap_or_else(|e| panic!("{repo} {phase:?}: {e:#}"));
        }
    }
    let base = Spec::from_hf_config_serving(&popular("tencent__Hy4-flash-base").to_string()).unwrap();
    assert_eq!(base.prelude.as_ref().unwrap().params["engram_fp8"], 1.0, "the base checkpoint reads its Engram rows through the fp8 round trip");
}

#[test]
fn the_tiny_spec_reads_ihc_mla_per_kind_and_latent_experts() {
    let spec = engine_spec();
    assert_eq!(spec.layers.pattern, vec![Block::Sliding, Block::Indexed, Block::Sliding, Block::Sliding, Block::Indexed]);
    let h = spec.gated_residual().expect("iHC as a gated residual");
    assert_eq!((h.streams, h.sites.clone()), (4, vec!["hc_attn".to_string(), "hc_mlp".to_string()]));
    let a = &spec.attention;
    assert_eq!((a.params["heads_s"], a.params["heads_i"], a.params["o_w"]), (4.0, 2.0, 128.0));
    assert_eq!(spec.o_cols_in(Block::Sliding), 128);
    assert_eq!(spec.o_cols_in(Block::Indexed), 64);
    assert_eq!(spec.qkv_rows(), 64 + 64 + 16 + 128 + 32 + 4);
    let m = spec.moe.as_ref().unwrap();
    assert_eq!((m.experts, m.top_k(), m.expert_intermediate, m.width(128), m.shared_intermediate), (8, 2, 32, 64, 32));
    assert!(m.latent.as_ref().unwrap().norm.is_none());
    assert_eq!(m.dense_layers, vec![0]);
    assert_eq!(m.gated.as_ref().unwrap().params["limit"], 1.5);
    assert!(spec.mlp.gated.is_none(), "the dense and shared MLPs keep plain SwiGLU");
    assert_eq!(spec.layers.window, Some(8));
}

#[test]
fn the_plan_validates_and_the_module_builds() {
    use specrt::plan::{Op, Phase, Plan};
    let spec = engine_spec();
    for phase in [Phase::Prefill, Phase::Decode] {
        let plan = Plan::build(&spec, phase, true);
        for (block, sparse) in [(Block::Sliding, false), (Block::Sliding, true), (Block::Indexed, true)] {
            let ops = plan.layer_of(block, sparse);
            assert!(!ops.is_empty(), "{phase:?} {block:?} {sparse}");
            assert_eq!(ops.contains(&Op::LatentNorm), sparse, "{phase:?} {block:?}");
        }
        specrt::signature::validate_plan(&plan, &spec).unwrap_or_else(|e| panic!("{phase:?}: {e:#}"));
    }
    let module = specrt::codegen::Module::generate_kv(&spec, 256, 1, &kir::Target::sm_120()).unwrap_or_else(|e| panic!("{e:#}"));
    for k in ["ihc_mix", "ihc_coef_pre", "ihc_coef_post", "ihc_collapse", "ihc_add", "ihc_head_coef", "hy4_swa_attention", "hy4_dsa_attention", "hy4_index_topk", "hy4_ik_pool", "hy4_out_gate"] {
        assert!(module.kernels.contains(&k) && module.source.contains(&format!("{k}(")), "{k}");
    }
    assert!(module.source.contains("#define EXPERT_GATED_BODY(g, u) (") && module.source.contains("fminf(g, 1.5e0f)"), "the clamp reaches the routed experts");
}

#[test]
fn the_engram_prelude_runs_on_layers_1_and_3_with_per_layer_hash_constants() {
    let mut spec = spec_of(&config());
    let ck = specrt::weights::Checkpoint::for_repo(&spec.repo).unwrap().renamed(&spec.tensors);
    ck.complete_prelude(&mut spec, 0).unwrap_or_else(|e| panic!("{e:#}"));
    let p = spec.prelude.as_ref().expect("engram as a prelude");
    assert_eq!(p.layers, vec![1, 3]);
    assert_eq!(p.lists["engram_vocab"], vec![vec![300.0], vec![300.0]], "the compressed vocab is max(lookup_table) + 1 per layer");
    assert_eq!(p.lists["engram_layer"], vec![vec![2.0], vec![4.0]]);
    let module = specrt::codegen::Module::generate_kv(&spec, 256, 1, &kir::Target::sm_120()).unwrap_or_else(|e| panic!("{e:#}"));
    for k in ["engram_hash", "engram_hash_s1", "engram_gather", "engram_gate"] {
        assert!(module.kernels.contains(&k), "{k}");
    }
    let m = meta();
    let mult = |layer: &str| -> Vec<u64> { m["engram"][layer]["multipliers"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect() };
    for (k, layer) in [("engram_hash", "2"), ("engram_hash_s1", "4")] {
        let at = module.source.find(&format!("{k}(")).unwrap();
        let body = &module.source[at..at + module.source[at..].find("\n}\n").unwrap()];
        for v in mult(layer) {
            assert!(body.contains(&format!("{v}ull")), "{k} folds the transformers multiplier {v} of layer {layer}");
        }
    }
    for phase in [specrt::plan::Phase::Prefill, specrt::plan::Phase::Decode] {
        specrt::signature::validate_plan(&specrt::plan::Plan::build(&spec, phase, true), &spec).unwrap_or_else(|e| panic!("{phase:?}: {e:#}"));
    }
}

#[test]
fn the_engram_hash_matches_transformers_ids_on_both_engram_layers() {
    let mut spec = spec_of(&config());
    let ck = specrt::weights::Checkpoint::for_repo(&spec.repo).unwrap().renamed(&spec.tensors);
    ck.complete_prelude(&mut spec, 0).unwrap();
    let want: Value = serde_json::from_str(&std::fs::read_to_string(fixture().join("reference").join(format!("{NAME}.engram_ids.json"))).unwrap()).unwrap();
    let tokens: Vec<i64> = meta()["tokens"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    let registry = specrt::kir_kernel::Registry::active();
    for (slot, (layer, global)) in [("2", 1usize), ("4", 3)].into_iter().enumerate() {
        let shape = specrt::codegen::prelude_symbols_at(&spec, 256, slot);
        let k = registry.get("engram_hash").unwrap().build(&kir::Target::sm_120(), &shape).unwrap_or_else(|e| panic!("{e}"));
        let kir::Body::Seq(kir::recur::SeqBody::TokenHash(h)) = &k.body else { panic!("engram_hash is a token hash") };
        let map: Vec<i64> = ck.ints(&format!("model.layers.{global}.engram_layer.lookup_table")).unwrap().into_iter().map(i64::from).collect();
        let mut history = vec![2i64; 2];
        let got = h.eval_mapped(&tokens, &mut history, &map).unwrap();
        let expect: Vec<i64> = want[layer].as_array().unwrap().iter().flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_i64().unwrap())).collect();
        assert_eq!(got, expect, "layer {layer}");
    }
}

#[test]
fn the_fixture_checkpoint_uses_the_released_tensor_names() {
    let bytes = std::fs::read(fixture().join("model.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let shape = |name: &str| st.tensor(name).unwrap_or_else(|_| panic!("{name} missing")).shape().to_vec();
    assert_eq!(shape("model.layers.0.hc_attn_layer.hc_pre.hc_fn"), vec![8, 512]);
    assert_eq!(shape("model.hc_head.hc_head_fn"), vec![4, 512]);
    assert_eq!(shape("model.layers.1.self_attn.linear_gate.weight"), vec![64, 128]);
    assert_eq!(shape("model.layers.0.self_attn.linear_gate.weight"), vec![128, 128]);
    assert_eq!(shape("model.layers.1.mlp.experts.gate_up_proj"), vec![8, 64, 64]);
    assert_eq!(shape("model.layers.1.mlp.routed_expert_down_proj.weight"), vec![64, 128]);
    assert_eq!(shape("model.layers.1.self_attn.compressed_indexer.intra_group_ape"), vec![4, 32]);
    assert_eq!(shape("model.layers.1.engram_layer.lookup_table"), vec![500]);
    let size: u64 = std::fs::read_dir(fixture()).unwrap().flatten().chain(std::fs::read_dir(fixture().join("reference")).unwrap().flatten()).map(|e| e.metadata().unwrap().len()).sum();
    assert!(size < 5 * 1024 * 1024, "{size} bytes");
}

const TOLERANCE: f32 = 5e-4;

fn floats(file: &str) -> Vec<f32> {
    let bytes = std::fs::read(fixture().join("reference").join(file)).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn meta() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture().join("reference").join(format!("{NAME}.ref.json"))).unwrap()).unwrap()
}

fn ids(m: &Value, key: &str) -> Vec<u32> {
    m[key].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

fn gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn scale(a: &[f32]) -> f32 {
    a.iter().fold(0.0f32, |m, x| m.max(x.abs()))
}

fn top(row: &[f32]) -> u32 {
    row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

fn check_engine(spec: &Spec, suffix: &str) -> Vec<String> {
    use specrt::runtime::{DecodeRow, Runtime, Sampling};
    let m = meta();
    let (tokens, greedy) = (ids(&m, "tokens"), ids(&m, &format!("greedy{suffix}")));
    let vocab = 512;
    let mut rt = Runtime::load_batched(spec, 256, 1).unwrap_or_else(|e| panic!("{e:#}"));
    let trace = rt.trace_streams(&tokens, &Default::default()).unwrap_or_else(|e| panic!("{e:#}"));
    let saved = floats(&format!("{NAME}{suffix}.hidden.streams.bin"));
    let per = tokens.len() * 4 * 128;
    let mut failed = Vec::new();
    for layer in 0..5 {
        let want = &saved[layer * per..(layer + 1) * per];
        let g = gap(&trace.layers[layer * per..(layer + 1) * per], want);
        eprintln!("{suffix} layer {layer} streams max abs {g:e} (values up to {:.2})", scale(want));
        if g > TOLERANCE * scale(want).max(1.0) {
            let rows: Vec<(usize, f32)> =
                (0..tokens.len()).map(|r| (r, gap(&trace.layers[layer * per + r * 512..layer * per + (r + 1) * 512], &want[r * 512..(r + 1) * 512]))).filter(|(_, d)| *d > 1e-3).collect();
            eprintln!("{suffix} layer {layer} rows off: {rows:?}");
            failed.push(format!("layer {layer} streams {g}"));
        }
    }
    let prefill = floats(&format!("{NAME}{suffix}.ref.bin"));
    let p = gap(&trace.logits, &prefill) / scale(&prefill);
    eprintln!("{suffix} prefill logits max abs relative to the largest logit {p:e} (logits up to {:.1})", scale(&prefill));
    if p > TOLERANCE {
        failed.push(format!("prefill relative {p}"));
    }
    let tops: Vec<u32> = trace.logits.chunks(vocab).map(top).collect();
    if tops != prefill.chunks(vocab).map(top).collect::<Vec<_>>() {
        failed.push("prefill argmax per row".into());
    }
    let decode = floats(&format!("{NAME}{suffix}.decode.logits.bin"));
    let mut st = rt.stepper().unwrap();
    let first = rt.prefill_slot(&mut st, 0, &tokens, 0, Some((Sampling::GREEDY, 0))).unwrap();
    if first != Some(greedy[0]) {
        failed.push(format!("served prefill greedy {first:?}, reference {}", greedy[0]));
    }
    for step in 0..4 {
        let row = DecodeRow { slot: 0, token: greedy[step], pos: tokens.len() + step, sampling: Sampling::GREEDY, step: step as u32 + 1 };
        let next = rt.decode(&mut st, &[row]).unwrap();
        let got = rt.step_logits(&st, 0, 1).unwrap();
        let want = &decode[step * vocab..(step + 1) * vocab];
        let d = gap(&got, want) / scale(want);
        eprintln!("{suffix} decode step {} relative {d:e}, greedy {} (reference {})", step + 1, next[0], greedy[step + 1]);
        if d > TOLERANCE {
            failed.push(format!("decode step {} relative {d}", step + 1));
        }
        if next[0] != greedy[step + 1] {
            failed.push(format!("decode step {} greedy {} reference {}", step + 1, next[0], greedy[step + 1]));
        }
    }
    failed
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn each_hy4_piece_is_needed_to_match_the_reference() {
    use specrt::runtime::Runtime;
    let m = meta();
    let tokens = ids(&m, "tokens");
    let saved = floats(&format!("{NAME}.hidden.streams.bin"));
    let per = tokens.len() * 4 * 128;
    let miss = |spec: Spec, layer: usize| -> f32 {
        let mut rt = Runtime::load_batched(&spec, 256, 1).unwrap_or_else(|e| panic!("{e:#}"));
        let t = rt.trace_streams(&tokens, &Default::default()).unwrap();
        gap(&t.layers[layer * per..(layer + 1) * per], &saved[layer * per..(layer + 1) * per])
    };
    let mut unclamped = spec_of(&config());
    unclamped.moe.as_mut().unwrap().gated = None;
    let mut no_engram = spec_of(&config());
    no_engram.prelude = None;
    let mut full = spec_of(&config());
    for n in full.attention.node.iter_mut().filter(|n| n.kernel.as_deref() == Some("hy4_dsa_attention")) {
        n.bind.remove("idx");
        n.kernel = Some("hy4_swa_attention".into());
        n.bind.insert("window".into(), specrt::graph::Bind::Number(0.0));
    }
    let mut magnitude = spec_of(&config());
    magnitude.gated_residual.as_mut().unwrap().params.insert("hc_magnitude".into(), 1.0);
    let mut failed = Vec::new();
    for (what, spec, layer) in [
        ("routed experts without the SwiGLU clamp", unclamped, 1),
        ("no Engram memory", no_engram, 1),
        ("indexed layers attending to every key", full, 4),
        ("iHC post magnitude 1 in place of hc_magnitude", magnitude, 0),
    ] {
        let g = miss(spec, layer);
        eprintln!("{what}: layer {layer} streams max abs {g}");
        if g < 100.0 * TOLERANCE {
            failed.push(format!("{what} still matches ({g})"));
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn with_the_engram_fp8_round_trip_the_engine_matches_transformers() {
    let mut v = config();
    v["text_config"]["engram_fp8_embedding"] = true.into();
    let failed = check_engine(&spec_of(&v), ".fp8");
    assert!(failed.is_empty(), "{failed:?}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn with_engram_the_engine_matches_transformers_on_streams_prefill_and_four_decode_steps() {
    let failed = check_engine(&spec_of(&config()), "");
    assert!(failed.is_empty(), "{failed:?}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn without_engram_the_engine_matches_transformers_on_streams_prefill_and_four_decode_steps() {
    let failed = check_engine(&engine_spec(), ".noengram");
    assert!(failed.is_empty(), "{failed:?}");
}
