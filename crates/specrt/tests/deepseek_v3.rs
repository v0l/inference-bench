use specrt::family::Registry as Families;
use specrt::plan::{Op, Phase, Plan};
use specrt::runtime::Runtime;
use specrt::spec::{Block, RouterAct, Spec};
use std::path::{Path, PathBuf};

const LITE: &str = "tiny-glm4-moe-lite";
const V3: &str = "tiny-deepseek-v3";
const V32: &str = "tiny-deepseek-v32";
const V3_FP8: &str = "tiny-deepseek-v3-fp8";

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn fixture(name: &str) -> PathBuf {
    root().join("tests/fixtures").join(name)
}

fn popular(repo: &str) -> String {
    std::fs::read_to_string(root().join("tests/fixtures/popular").join(repo).join("config.json")).unwrap()
}

fn serving(json: &str) -> Spec {
    Spec::from_hf_config_serving_in(Families::embedded(), json).unwrap_or_else(|e| panic!("{e:#}"))
}

fn spec(name: &str) -> Spec {
    let mut spec = serving(&std::fs::read_to_string(fixture(name).join("config.json")).unwrap());
    spec.name = name.into();
    spec.repo = fixture(name).display().to_string();
    spec
}

fn kernels(spec: &Spec) -> Vec<&str> {
    spec.attention.node.iter().filter_map(|n| n.kernel.as_deref()).collect()
}

const LORA_MLA: [&str; 8] = ["mla_q_lora_norm_e6", "mla_kv_lora_norm_e6", "dsa_q_b", "dsa_rope_q", "dsa_rope_k", "dsa_latent_write", "dsa_absorb_q", "mla_lora_attention"];

#[test]
fn glm_4_7_flash_is_q_lora_mla_with_sigmoid_biased_experts_and_one_nextn_layer() {
    let spec = serving(&popular("zai-org__GLM-4.7-Flash"));
    assert_eq!((spec.layers.count, spec.dims.hidden, spec.attention.heads, spec.attention.head_dim), (47, 2048, 20, 256));
    assert_eq!(spec.qkv_rows(), 768 + 512 + 64);
    assert_eq!(spec.o_dim(), 20 * 256);
    assert_eq!(spec.rotary_dim(), 64);
    assert_eq!(&kernels(&spec)[..8], LORA_MLA);
    let moe = spec.moe.as_ref().unwrap();
    assert_eq!((moe.experts, moe.top_k(), moe.groups, moe.topk_group, moe.routed_scale), (64, 4, 0, 0, 1.8));
    assert_eq!((moe.router, moe.score_bias, moe.norm_topk, moe.shared_slots(), moe.dense_layers.clone()), (RouterAct::Sigmoid, true, true, 1, vec![0]));
    assert_eq!(spec.speculative().map(|m| m.layers), Some(1));
    assert_eq!(spec.mtp_layout().layer, "model.layers.47");
    assert!((spec.attention.params["softmax_scale"] - 1.0 / 256f64.sqrt()).abs() < 1e-12);
    spec.validate().unwrap();
    spec.runnable().unwrap();
}

#[test]
fn deepseek_v3_and_r1_read_group_limited_routing_three_dense_layers_and_the_yarn_mscale() {
    for repo in ["deepseek-ai__DeepSeek-V3", "deepseek-ai__DeepSeek-R1", "deepseek-ai__DeepSeek-R1-0528", "deepseek-ai__DeepSeek-V3.1"] {
        let spec = serving(&popular(repo));
        assert_eq!(spec.quant, specrt::spec::Quant::Fp8Block128, "{repo}");
        assert_eq!(spec.qkv_rows(), 1536 + 512 + 64, "{repo}");
        let moe = spec.moe.as_ref().unwrap();
        assert_eq!((moe.experts, moe.top_k(), moe.groups, moe.topk_group, moe.routed_scale, moe.dense_layers.clone()), (256, 8, 8, 4, 2.5, vec![0, 1, 2]), "{repo}");
        let mscale = 0.1 * 40f64.ln() + 1.0;
        assert!((spec.attention.params["softmax_scale"] - mscale * mscale / 192f64.sqrt()).abs() < 1e-9, "{repo}");
        assert_eq!(spec.speculative().map(|m| m.layers), Some(1), "{repo}");
        spec.validate().unwrap();
    }
}

#[test]
fn deepseek_v3_2_adds_the_dsa_indexer_with_half_split_rope_on_every_layer() {
    let spec = serving(&popular("deepseek-ai__DeepSeek-V3.2"));
    assert_eq!(spec.quant, specrt::spec::Quant::Fp8Block128);
    assert_eq!(spec.qkv_rows(), 1536 + 512 + 64 + 128 + 64);
    assert_eq!(spec.state.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), vec!["latent", "index_key"]);
    assert_eq!(spec.attention.params["index_topk"], 2048.0);
    let k = kernels(&spec);
    assert!(k.contains(&"v32_index_rope_q") && k.contains(&"v32_index_rope_k") && k.contains(&"dsa_attention"), "{k:?}");
    assert!(!k.contains(&"dsa_index_rope_q") && !k.contains(&"mla_lora_attention"), "{k:?}");
    let moe = spec.moe.as_ref().unwrap();
    assert_eq!((moe.groups, moe.topk_group), (8, 4));
    spec.validate().unwrap();
}

#[test]
fn kimi_k2_and_the_k2_5_text_model_are_the_v3_shape_with_384_experts_and_no_nextn() {
    for repo in ["moonshotai__Kimi-K2.5", "moonshotai__Kimi-K2.6", "moonshotai__Kimi-K2-Instruct-0905", "nvidia__Kimi-K2.5-NVFP4"] {
        let spec = serving(&popular(repo));
        let moe = spec.moe.as_ref().unwrap();
        assert_eq!((moe.experts, moe.top_k(), moe.groups, moe.dense_layers.clone()), (384, 8, 0, vec![0]), "{repo}");
        assert_eq!((spec.attention.heads, spec.qkv_rows()), (64, 1536 + 512 + 64), "{repo}");
        assert!(spec.vision.is_none() && spec.mtp.is_none(), "{repo}");
        spec.validate().unwrap();
    }
}

#[test]
fn a_config_with_rope_interleave_off_is_refused_by_name() {
    let mut v: serde_json::Value = serde_json::from_str(&popular("zai-org__GLM-4.7-Flash")).unwrap();
    v["rope_interleave"] = serde_json::json!(false);
    let e = Spec::from_hf_config_serving_in(Families::embedded(), &v.to_string()).unwrap_err();
    assert!(format!("{e:#}").contains("rope_interleave"), "{e:#}");
}

#[test]
fn the_tiny_fixtures_build_their_modules_with_no_binary_support() {
    for name in [LITE, V3, V32] {
        let spec = spec(name);
        spec.runnable().unwrap();
        let module = specrt::codegen::Module::generate_kv(&spec, 256, 1, &kir::Target::sm_120()).unwrap();
        for k in kernels(&spec) {
            assert!(module.kernels.contains(&k) && module.source.contains(&format!("{k}(")), "{name} {k}");
        }
        assert!(module.source.contains("constexpr bool MOE_BIAS = true;") && module.source.contains("constexpr bool MOE_SIGMOID = true;"), "{name}");
        let plan = Plan::build(&spec, Phase::Decode, true);
        let block = spec.layers.pattern[0];
        assert!(plan.layer(block).iter().any(|o| matches!(o, Op::Kernel { .. })) && !plan.layer(block).contains(&Op::Flash), "{name}");
    }
    let module = specrt::codegen::Module::generate_kv(&spec(V32), 256, 1, &kir::Target::sm_120()).unwrap();
    assert!(module.source.contains("float b = v[i + ROT_SPAN / 2];"), "the v3.2 indexer rope is half split");
    let groups = specrt::codegen::Module::generate_kv(&spec(V3), 256, 1, &kir::Target::sm_120()).unwrap();
    assert!(groups.source.contains("constexpr int MOE_GROUPS = 4;") && groups.source.contains("constexpr int MOE_TOPK_GROUP = 2;"));
}

#[test]
fn the_tiny_checkpoints_load_q_lora_weights_the_score_bias_and_the_nextn_layer() {
    for name in [LITE, V3, V32] {
        let spec = spec(name);
        let ck = specrt::weights::Checkpoint::open(&fixture(name)).unwrap();
        let w = ck.layer(&spec, 1).unwrap();
        assert_eq!(w.moe.unwrap().score_bias.unwrap().len(), spec.moe.as_ref().unwrap().experts, "{name}");
        let specrt::weights::Mixer::Attention(a) = &w.mixer else { panic!("attention") };
        assert!(a.extra.iter().any(|(n, _)| n == "q_b_proj.weight") && a.extra.iter().any(|(n, _)| n == "q_a_layernorm.weight"), "{name}");
        if spec.speculative().is_some() {
            assert!(ck.mtp(&spec).unwrap().layer.moe.is_some(), "{name}");
        }
    }
}

fn reference(name: &str) -> (Vec<u32>, Vec<u32>, usize, Vec<f32>) {
    let dir = std::env::var_os("SPECRT_REF_DIR").map(PathBuf::from).unwrap_or_else(|| root().join("out"));
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{name}.ref.json"))).unwrap()).unwrap();
    let ids = |k: &str| -> Vec<u32> { meta[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect() };
    let bytes = std::fs::read(dir.join(format!("{name}.ref.bin"))).unwrap();
    let logits = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    (ids("tokens"), ids("greedy"), meta["vocab"].as_u64().unwrap() as usize, logits)
}

fn close(name: &str, tolerance: f32) {
    let (tokens, greedy, vocab, want) = reference(name);
    let mut spec = spec(name);
    spec.mlp.act_quant = specrt::spec::ActQuant::None;
    spec.mlp.up_act_planes = 1;
    spec.mlp.down_act_planes = 1;
    if let Some(m) = spec.mtp.as_mut() {
        m.speculate = false;
    }
    let mut rt = Runtime::load_batched(&spec, 256, 1).unwrap();
    let ours = rt.prompt_logits(&tokens).unwrap();
    assert_eq!(ours.len(), want.len());
    let max_abs = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("{name} prefill max_abs {max_abs}");
    assert!(max_abs < tolerance, "{name} max abs diff {max_abs}");
    let top = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    for r in 0..tokens.len() {
        let span = r * vocab..(r + 1) * vocab;
        assert_eq!(top(&ours[span.clone()]), top(&want[span]), "{name} row {r}");
    }
    let got = rt.generate_batch(std::slice::from_ref(&tokens), greedy.len()).unwrap();
    assert_eq!(got.tokens[0], greedy, "{name} decode greedy");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn glm4_moe_lite_q_lora_mla_matches_transformers() {
    close(LITE, 5e-2);
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn deepseek_v3_group_limited_routing_matches_transformers() {
    close(V3, 5e-2);
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn deepseek_v32_half_split_indexer_matches_transformers() {
    close(V32, 5e-2);
}

fn with_nextn(name: &str) -> Spec {
    let mut spec = spec(name);
    spec.mlp.act_quant = specrt::spec::ActQuant::None;
    spec.mlp.up_act_planes = 1;
    spec.mlp.down_act_planes = 1;
    spec.mtp.as_mut().expect("the nextn layer is an [mtp] block").head_quant = Some(specrt::spec::Quant::Bf16);
    spec
}

fn nextn_drafts_match(name: &str) {
    let dir = std::env::var_os("SPECRT_REF_DIR").map(PathBuf::from).unwrap_or_else(|| root().join("out"));
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{name}.mtp.json"))).unwrap()).unwrap();
    let prompt: Vec<u32> = meta["tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let want: Vec<f32> = std::fs::read(dir.join(format!("{name}.mtp.chain.bin"))).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let mut rt = Runtime::load(&with_nextn(name), 512).unwrap();
    let (logits, drafts) = rt.mtp_prompt_logits(&prompt).unwrap();
    let err = logits.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    eprintln!("{name} nextn chained draft logits max abs {err:e} (scale {scale})");
    assert!(err <= 1e-2 * scale.max(1.0), "{err}");
    assert_eq!(drafts[0] as u64, meta["draft"].as_u64().unwrap());
    assert_eq!(drafts[1] as u64, meta["chain_draft"].as_u64().unwrap());
}

fn speculative_greedy_equals_plain(name: &str) {
    use specrt::runtime::{DecodeRow, Layout, SpecRow};
    use specrt::runtime::Sampling;
    let pages = 512usize.div_ceil(specrt::codegen::PAGE);
    let layout = Layout { max_ctx: 512, slots: 1, kv_blocks: pages, prefill_chunk: 128, kv_planes: 1, kv_headroom: 0, state_on_demand: false };
    let blocks: Vec<u32> = (0..pages as u32).collect();
    let prompt: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % 512).collect();
    let new = 48;
    let mut plain = with_nextn(name);
    plain.mtp.as_mut().unwrap().speculate = false;
    let mut rt = Runtime::load_layout(&plain, layout.clone()).unwrap();
    rt.set_block_table(0, &blocks).unwrap();
    let mut st = rt.stepper().unwrap();
    let mut want = vec![rt.prefill_slot(&mut st, 0, &prompt, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()];
    while want.len() < new {
        let row = DecodeRow { slot: 0, token: *want.last().unwrap(), pos: prompt.len() + want.len() - 1, sampling: Sampling::GREEDY, step: want.len() as u32 };
        want.push(rt.decode(&mut st, &[row]).unwrap()[0]);
    }
    let mut rt = Runtime::load_layout(&with_nextn(name), layout).unwrap();
    rt.set_block_table(0, &blocks).unwrap();
    let mut st = rt.stepper().unwrap();
    let mut got = vec![rt.prefill_slot(&mut st, 0, &prompt, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()];
    while got.len() < new {
        let row = SpecRow { slot: 0, token: *got.last().unwrap(), pos: prompt.len() + got.len() - 1, sampling: Sampling::GREEDY, step: got.len() as u32, max_accept: 2 };
        got.extend(rt.speculate(&[row]).unwrap().remove(0));
    }
    got.truncate(new);
    assert_eq!(got, want, "{name}");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn the_mla_nextn_layers_draft_what_transformers_drafts() {
    nextn_drafts_match(LITE);
    nextn_drafts_match(V3);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn mla_speculative_greedy_equals_plain_greedy() {
    speculative_greedy_equals_plain(LITE);
    speculative_greedy_equals_plain(V3);
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn deepseek_v3_block_fp8_with_a_64_wide_head_matches_the_dequantised_reference() {
    let mut spec = spec(V3_FP8);
    assert_eq!((spec.quant, spec.mlp.act_quant), (specrt::spec::Quant::Fp8Block128, specrt::spec::ActQuant::Fp8));
    assert_eq!((spec.attention.head_dim, spec.o_dim()), (64, 128));
    spec.mlp.act_quant = specrt::spec::ActQuant::None;
    let (tokens, greedy, vocab, want) = reference(V3_FP8);
    let mut rt = Runtime::load_batched(&spec, 256, 1).unwrap();
    let ours = rt.prompt_logits(&tokens).unwrap();
    let max_abs = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("{V3_FP8} prefill max_abs {max_abs}");
    assert!(max_abs < 5e-2, "{max_abs}");
    let top = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    for r in 0..tokens.len() {
        assert_eq!(top(&ours[r * vocab..(r + 1) * vocab]), top(&want[r * vocab..(r + 1) * vocab]), "row {r}");
    }
    let got = rt.generate_batch(std::slice::from_ref(&tokens), greedy.len()).unwrap();
    assert_eq!(got.tokens[0], greedy, "decode greedy");
}

#[test]
fn the_dense_layers_of_the_tiny_fixtures_come_from_first_k_dense_replace() {
    assert_eq!(spec(LITE).moe.unwrap().dense_layers, vec![0]);
    assert_eq!(spec(V3).moe.unwrap().dense_layers, vec![0]);
    assert_eq!(spec(V32).layers.pattern, vec![Block::Dense]);
}
