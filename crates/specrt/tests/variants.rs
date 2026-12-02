use specrt::family::Registry as Families;
use specrt::plan::{Op, Phase, Plan};
use specrt::runtime::{Runtime, Sampling};
use specrt::spec::{Block, Spec};
use std::path::{Path, PathBuf};

const SINKS: &str = "tiny-sinks";
const CHUNKED: &str = "tiny-chunked";
const MLA: &str = "tiny-deepseek-v2";
const MLA_MOE: &str = "tiny-deepseek-v2-moe";
const GLM: &str = "tiny-glm4-moe";
const OSS: &str = "tiny-gpt-oss";
const DSA: &str = "tiny-glm-dsa";

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn fixture(name: &str) -> PathBuf {
    root().join("tests/fixtures").join(name)
}

fn spec(name: &str) -> Spec {
    let json = std::fs::read_to_string(fixture(name).join("config.json")).unwrap();
    let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &json).unwrap();
    spec.name = name.into();
    spec.repo = fixture(name).display().to_string();
    spec
}

fn reference(name: &str) -> (Vec<u32>, Vec<u32>, usize, Vec<f32>) {
    let dir = std::env::var_os("SPECRT_REF_DIR").map(PathBuf::from).unwrap_or_else(|| root().join("out"));
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{name}.ref.json"))).unwrap()).unwrap();
    let ids = |k: &str| -> Vec<u32> { meta[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect() };
    let bytes = std::fs::read(dir.join(format!("{name}.ref.bin"))).unwrap();
    let logits = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    (ids("tokens"), ids("greedy"), meta["vocab"].as_u64().unwrap() as usize, logits)
}

fn kernel_nodes(spec: &Spec, phase: Phase) -> Vec<Op> {
    let plan = Plan::build(spec, phase, true);
    [Block::Full, Block::Sliding].iter().flat_map(|b| plan.layer(*b).iter().copied()).filter(|op| matches!(op, Op::Kernel { .. })).collect()
}

#[test]
fn the_sinks_config_becomes_kernel_nodes_from_the_family_toml() {
    let spec = spec(SINKS);
    assert_eq!(spec.layers.pattern, vec![Block::Sliding, Block::Full]);
    assert_eq!(spec.attention.params["softcap"], 8.0);
    let prefill = Plan::build(&spec, Phase::Prefill, true);
    assert!(!prefill.layer(Block::Full).contains(&Op::Flash));
    assert!(!kernel_nodes(&spec, Phase::Prefill).is_empty() && !kernel_nodes(&spec, Phase::Decode).is_empty());
    let node = &spec.attention.node[1];
    assert_eq!(node.kernel.as_deref(), Some("attn_sinks"));
}

#[test]
fn the_chunked_config_maps_chunks_nope_and_temperature_from_the_config() {
    let spec = spec(CHUNKED);
    assert_eq!(spec.layers.pattern, vec![Block::Sliding, Block::Full]);
    assert_eq!(spec.layers.window, Some(16));
    assert_eq!(spec.rope.nope_layers, vec![1, 3]);
    assert_eq!(spec.attention.params["attn_scale"], 0.5);
    assert_eq!(spec.attention.params["floor_scale"], 16.0);
    assert_eq!(spec.attention.params["tuning"], 1.0);
}

#[test]
fn both_variant_modules_build_with_no_binary_support() {
    for name in [SINKS, CHUNKED] {
        let module = specrt::codegen::Module::generate_kv(&spec(name), 256, 1, &kir::Target::sm_120()).unwrap();
        let kernel = if name == SINKS { "attn_sinks" } else { "attn_chunked" };
        assert!(module.kernels.contains(&kernel), "{name}");
        assert!(module.source.contains(&format!("{kernel}(")), "{name}");
    }
}

fn close(name: &str, tolerance: f32) {
    let (tokens, greedy, vocab, want) = reference(name);
    let mut spec = spec(name);
    spec.mlp.act_quant = specrt::spec::ActQuant::None;
    spec.mlp.up_act_planes = 1;
    spec.mlp.down_act_planes = 1;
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
    let _ = Sampling::GREEDY;
}

#[test]
fn the_deepseek_config_becomes_a_latent_cache_and_mla_nodes_from_the_family_toml() {
    let spec = spec(MLA);
    assert_eq!(spec.state.len(), 1);
    let latent = specrt::state::named(&spec, "latent").unwrap();
    assert_eq!(latent.dims(&spec).unwrap(), vec![1, 96 + 32]);
    assert_eq!(specrt::runtime::kv_block_bytes(&spec, 1), 4 * 128 * 2 * 16);
    assert_eq!(specrt::anatomy::ModelAnatomy::new(&spec, 0, None).kv_bytes_per_token, 4 * 128 * 2);
    assert_eq!(spec.qkv_rows(), 4 * 64 + 96 + 32);
    assert_eq!(spec.o_dim(), 4 * 64);
    assert!((spec.attention.params["softmax_scale"] - 1.0 / 64f64.sqrt()).abs() < 1e-12);
    let prefill = Plan::build(&spec, Phase::Prefill, true);
    assert!(!prefill.layer(Block::Dense).contains(&Op::Flash));
    assert!(!kernel_nodes(&spec, Phase::Decode).is_empty());
    let ops = Plan::build(&spec, Phase::Decode, true);
    assert_eq!(ops.layer(Block::Dense).iter().filter(|o| matches!(o, Op::Kernel { .. })).count(), 7);
}

#[test]
fn the_real_deepseek_v2_lite_config_reads_the_yarn_mscale_from_rope_scaling() {
    let json = std::fs::read_to_string(root().join("tests/fixtures/deepseek-v2-lite.config.json")).unwrap();
    let spec = Spec::from_hf_config_serving_in(Families::embedded(), &json).unwrap();
    let mscale = 0.1 * 0.707 * 40f64.ln() + 1.0;
    assert!((spec.attention.params["softmax_scale"] - mscale * mscale / 192f64.sqrt()).abs() < 1e-9);
    assert_eq!(spec.rotary_dim(), 64);
}

#[test]
fn the_deepseek_moe_config_reads_wide_shared_experts_and_the_routed_scale_from_the_family_toml() {
    let spec = spec(MLA_MOE);
    let moe = spec.moe.as_ref().unwrap();
    assert_eq!((moe.experts, moe.top_k(), moe.expert_intermediate, moe.shared_intermediate), (8, 2, 256, 512));
    assert_eq!((moe.shared_slots(), moe.pairs(), moe.shared_gate, moe.norm_topk, moe.routed_scale), (2, 4, false, false, 1.0));
    assert_eq!(moe.shared_module, "shared_experts");
    assert_eq!(moe.dense_layers, vec![0]);
    spec.runnable().unwrap();
    let module = specrt::codegen::Module::generate_kv(&spec, 256, 1, &kir::Target::sm_120()).unwrap();
    assert!(module.source.contains("constexpr int MOE_SHARED = 2;") && module.source.contains("constexpr int MOE_PAIRS = 4;"));
}

#[test]
fn the_deepseek_moe_checkpoint_loads_the_wide_shared_mlp_as_slots() {
    let spec = spec(MLA_MOE);
    let ck = specrt::weights::Checkpoint::open(&fixture(MLA_MOE)).unwrap();
    let w = ck.layer(&spec, 1).unwrap().moe.unwrap();
    let (h, inter) = (spec.dims.hidden, 256);
    let specrt::weights::Stacked::Bf16(gate) = &w.gate else { panic!("bf16") };
    let specrt::weights::Stacked::Bf16(down) = &w.down else { panic!("bf16") };
    assert_eq!((gate.len(), down.len()), (10 * inter * h, 10 * h * inter));
    assert!(w.shared_gate.is_none());
    let whole = ck.bf16("model.layers.1.mlp.shared_experts.down_proj.weight", &[h, 2 * inter]).unwrap();
    let second = &down[9 * h * inter..];
    assert_eq!(second[0], whole[inter]);
    assert_eq!(second[inter], whole[2 * inter + inter]);
}

#[test]
fn the_mla_module_builds_with_no_binary_support() {
    let module = specrt::codegen::Module::generate_kv(&spec(MLA), 256, 1, &kir::Target::sm_120()).unwrap();
    for k in ["mla_latent_norm", "mla_rope_q", "mla_rope_k", "mla_latent_write", "mla_absorb_q", "mla_attention", "mla_expand_v"] {
        assert!(module.kernels.contains(&k), "{k}");
        assert!(module.source.contains(&format!("{k}(")), "{k}");
    }
    assert!(module.source.contains("float a = v[2 * i];"), "the rope is pair style");
    assert!(module.source.contains("constexpr int QK = 128;") && module.source.contains("constexpr int VD = 96;"), "split QK and V widths");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn mla_absorbed_over_the_latent_cache_matches_transformers() {
    close(MLA, 5e-2);
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn deepseek_moe_with_wide_shared_experts_matches_transformers() {
    close(MLA_MOE, 5e-2);
}

fn log_softmax(row: &[f32]) -> Vec<f64> {
    let max = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let sum: f64 = row.iter().map(|&v| (v as f64 - max).exp()).sum();
    row.iter().map(|&v| v as f64 - max - sum.ln()).collect()
}

#[test]
#[ignore = "needs a CUDA GPU, the cached deepseek-ai/DeepSeek-V2-Lite checkpoint and scripts/families_real.py f32 output in SPECRT_REF_DIR"]
fn real_deepseek_v2_lite_matches_transformers_f32() {
    let name = "deepseek-v2-lite";
    let home = std::env::var_os("HF_HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/huggingface"));
    let snapshots = home.join("hub/models--deepseek-ai--DeepSeek-V2-Lite/snapshots");
    let snapshot = std::fs::read_dir(&snapshots).unwrap().flatten().map(|e| e.path()).find(|p| p.join("config.json").exists()).unwrap();
    let json = std::fs::read_to_string(snapshot.join("config.json")).unwrap();
    let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &json).unwrap();
    spec.name = name.into();
    spec.repo = snapshot.display().to_string();
    let (tokens, greedy, vocab, logits) = reference(name);
    let rows = logits.len() / vocab;
    spec.mlp.act_quant = specrt::spec::ActQuant::None;
    spec.mlp.up_act_planes = 1;
    spec.mlp.down_act_planes = 1;
    let mut rt = Runtime::load_batched(&spec, 512, 1).unwrap();
    let ours = rt.prompt_logits(&tokens).unwrap();
    let first = tokens.len() - rows;
    let top = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
    let mut worst_kl = 0f64;
    for r in 0..rows {
        let a = &ours[(first + r) * vocab..(first + r + 1) * vocab];
        let b = &logits[r * vocab..(r + 1) * vocab];
        let (la, lb) = (log_softmax(a), log_softmax(b));
        let kl: f64 = lb.iter().zip(&la).map(|(q, p)| q.exp() * (q - p)).sum();
        eprintln!("{name} row {r} kl {kl}");
        worst_kl = worst_kl.max(kl);
        assert_eq!(top(a), top(b), "{name} row {r} top-1");
    }
    assert!(worst_kl < 0.02, "{name} kl {worst_kl}");
    let got = rt.generate_batch(std::slice::from_ref(&tokens), greedy.len()).unwrap();
    let same = got.tokens[0].iter().zip(&greedy).take_while(|(a, b)| a == b).count();
    eprintln!("{name} greedy prefix {same}/{}", greedy.len());
    assert_eq!(same, greedy.len(), "{name} greedy diverged after {same}");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn sinks_with_soft_cap_and_window_match_transformers() {
    close(SINKS, 5e-2);
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn chunked_nope_with_temperature_matches_transformers() {
    close(CHUNKED, 5e-2);
}

#[test]
fn the_glm_config_reads_groups_scaling_bias_and_sigmoid_from_the_family_toml() {
    let spec = spec(GLM);
    let moe = spec.moe.as_ref().unwrap();
    assert_eq!((moe.experts, moe.top_k(), moe.groups, moe.topk_group), (8, 2, 2, 1));
    assert_eq!((moe.router, moe.score_bias, moe.norm_topk, moe.routed_scale), (specrt::spec::RouterAct::Sigmoid, true, true, 1.5));
    assert_eq!((moe.shared_slots(), moe.shared_gate, moe.dense_layers.clone()), (1, false, vec![0]));
    assert!(spec.attention.qk_norm);
    spec.runnable().unwrap();
    let module = specrt::codegen::Module::generate_kv(&spec, 256, 1, &kir::Target::sm_120()).unwrap();
    for c in ["constexpr int MOE_GROUPS = 2;", "constexpr int MOE_TOPK_GROUP = 1;", "constexpr bool MOE_BIAS = true;", "constexpr bool MOE_SIGMOID = true;"] {
        assert!(module.source.contains(c), "{c}");
    }
}

#[test]
fn the_glm_checkpoint_loads_the_score_bias() {
    let spec = spec(GLM);
    let ck = specrt::weights::Checkpoint::open(&fixture(GLM)).unwrap();
    let w = ck.layer(&spec, 1).unwrap().moe.unwrap();
    assert_eq!(w.score_bias.unwrap().len(), 8);
}

#[test]
fn a_dense_moe_config_has_no_groups_or_bias() {
    let spec = spec(MLA_MOE);
    let moe = spec.moe.as_ref().unwrap();
    assert_eq!((moe.groups, moe.topk_group, moe.score_bias), (0, 0, false));
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn group_limited_sigmoid_routing_with_score_bias_matches_transformers() {
    close(GLM, 5e-2);
}

#[test]
fn the_gpt_oss_config_reads_biases_clamp_and_mxfp4_experts_from_the_family_toml() {
    let spec = spec(OSS);
    let moe = spec.moe.as_ref().unwrap();
    assert_eq!((moe.experts, moe.top_k(), moe.router_bias, moe.expert_bias, moe.norm_topk), (8, 2, true, true, true));
    assert_eq!((moe.router_module.as_str(), moe.expert_block, moe.shared_slots()), ("router", Some(specrt::dequant::MXFP4), 0));
    assert!(spec.attention.qkv_bias && spec.attention.o_bias);
    let gated = spec.mlp.gated.as_ref().unwrap();
    assert_eq!((gated.params["alpha"], gated.params["limit"]), (1.702, 2.5));
    assert_eq!(spec.layers.window, Some(16));
    spec.runnable().unwrap();
    let module = specrt::codegen::Module::generate_kv(&spec, 256, 1, &kir::Target::sm_120()).unwrap();
    for c in ["constexpr bool MOE_ROUTER_BIAS = true;", "constexpr bool MOE_EBIAS = true;", "fminf(g, 2.5e0f)"] {
        assert!(module.source.contains(c), "{c}");
    }
}

#[test]
fn the_real_gpt_oss_20b_config_loads_as_mxfp4_experts_with_a_k_tail() {
    let json = std::fs::read_to_string(root().join("tests/fixtures/gpt-oss-20b.config.json")).unwrap();
    let spec = Spec::from_hf_config_serving_in(Families::embedded(), &json).unwrap();
    let moe = spec.moe.as_ref().unwrap();
    assert_eq!((spec.dims.hidden, moe.expert_intermediate, moe.experts, moe.top_k()), (2880, 2880, 32, 4));
    assert_eq!(moe.expert_block, Some(specrt::dequant::MXFP4));
    assert_eq!((spec.mlp.act_quant, spec.mlp.up_act_planes, spec.mlp.down_act_planes), (specrt::spec::ActQuant::Fp4, 2, 2));
    spec.validate().unwrap();
}

#[test]
fn the_gpt_oss_checkpoint_decodes_mxfp4_experts_and_loads_every_bias() {
    let spec = spec(OSS);
    let ck = specrt::weights::Checkpoint::open(&fixture(OSS)).unwrap();
    let w = ck.layer(&spec, 0).unwrap();
    let m = w.moe.unwrap();
    let (h, inter, e) = (256, 256, 8);
    let specrt::weights::Stacked::Block { packed, scales } = &m.gate else { panic!("packed") };
    assert_eq!((packed.len(), scales.len()), (e * inter * h / 2, e * inter * h / 32));
    assert_eq!((m.router_bias.unwrap().len(), m.gate_up_bias.unwrap().len(), m.down_bias.unwrap().len()), (e, e * 2 * inter, e * h));
    let specrt::weights::Mixer::Attention(a) = &w.mixer else { panic!("attention") };
    assert_eq!(a.o_bias.as_ref().unwrap().len(), h);
    assert!(a.extra.iter().any(|(n, v)| n == "sinks" && v.len() == 4));
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn gpt_oss_sinks_clamped_swiglu_and_mxfp4_experts_match_transformers() {
    close(OSS, 5e-2);
}

#[test]
fn the_dsa_config_reads_indexer_layers_states_and_nodes_from_the_family_toml() {
    let spec = spec(DSA);
    assert_eq!(spec.layers.pattern, vec![Block::Full, Block::Shared]);
    assert_eq!(spec.state.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), vec!["latent", "index_key"]);
    assert_eq!(specrt::state::named(&spec, "index_key").unwrap().dims(&spec).unwrap(), vec![1, 64]);
    assert_eq!(spec.attention.params["index_topk"], 8.0);
    assert!((spec.attention.params["index_scale"] - 0.125).abs() < 1e-12);
    assert!((spec.attention.params["index_w_scale"] - 0.5f64.sqrt() / 2.0).abs() < 1e-12);
    assert_eq!(spec.qkv_rows(), 64 + 128 + 64 + 8);
    let plan = Plan::build(&spec, Phase::Prefill, true);
    let kernels = |block: Block| plan.layer(block).iter().filter(|o| matches!(o, Op::Kernel { .. })).count();
    assert_eq!((kernels(Block::Full), kernels(Block::Shared)), (15, 9));
}

#[test]
fn the_dsa_module_builds_with_no_binary_support() {
    let module = specrt::codegen::Module::generate_kv(&spec(DSA), 256, 1, &kir::Target::sm_120()).unwrap();
    for k in [
        "dsa_q_norm",
        "dsa_latent_norm",
        "dsa_q_b",
        "dsa_rope_q",
        "dsa_latent_write",
        "dsa_absorb_q",
        "dsa_index_q",
        "dsa_index_rope_q",
        "dsa_index_k_norm",
        "dsa_index_rope_k",
        "dsa_index_write",
        "dsa_index_topk",
        "dsa_attention",
    ] {
        assert!(module.kernels.contains(&k), "{k}");
        assert!(module.source.contains(&format!("{k}(")), "{k}");
    }
    assert!(module.source.contains("sel_hit"), "the scan keeps only indexed keys");
    assert!(module.source.contains("rsqrtf(kir_block_sum(sq, scratch)"), "the indexer key uses a layernorm");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn dsa_indexer_with_a_shared_layer_matches_transformers() {
    close(DSA, 5e-2);
}

#[test]
#[ignore = "needs an sm_120 GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn gpt_oss_block_scaled_mma_experts_match_the_packed_gemv_experts() {
    let (tokens, _, vocab, _) = reference(OSS);
    let mut mma = spec(OSS);
    mma.mlp.act_quant = specrt::spec::ActQuant::Fp4;
    let mut gemv = spec(OSS);
    gemv.mlp.act_quant = specrt::spec::ActQuant::None;
    gemv.mlp.up_act_planes = 1;
    gemv.mlp.down_act_planes = 1;
    let mut rt_mma = Runtime::load_batched(&mma, 256, 1).unwrap();
    let mut rt_gemv = Runtime::load_batched(&gemv, 256, 1).unwrap();
    let a = rt_mma.prompt_logits(&tokens).unwrap();
    let b = rt_gemv.prompt_logits(&tokens).unwrap();
    let time = |rt: &mut Runtime| {
        let start = std::time::Instant::now();
        for _ in 0..50 {
            rt.prompt_logits(&tokens).unwrap();
        }
        start.elapsed().as_secs_f64() * 20.0
    };
    eprintln!("gpt-oss prefill of {} tokens: mma {:.2} ms, gemv {:.2} ms", tokens.len(), time(&mut rt_mma), time(&mut rt_gemv));
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>();
    let cosine = dot(&a, &b) / (dot(&a, &a).sqrt() * dot(&b, &b).sqrt());
    eprintln!("gpt-oss mma vs gemv cosine {cosine} over {} rows of {vocab}", tokens.len());
    assert!(a.iter().all(|v| v.is_finite()) && cosine > 0.8, "cosine {cosine}");
}

fn glm_with_nextn() -> Spec {
    let mut spec = spec(GLM);
    spec.mlp.act_quant = specrt::spec::ActQuant::None;
    spec.mlp.up_act_planes = 1;
    spec.mlp.down_act_planes = 1;
    let m = spec.mtp.as_mut().expect("the nextn layer is an [mtp] block");
    m.head_quant = Some(specrt::spec::Quant::Bf16);
    spec
}

#[test]
fn the_glm_nextn_layer_is_a_plain_attention_mtp_block_named_by_the_family_layout() {
    let spec = glm_with_nextn();
    spec.validate().unwrap();
    spec.runnable().unwrap();
    assert!(spec.linear_attention.is_none() && !spec.attention.output_gate);
    let layout = spec.mtp_layout();
    assert_eq!((layout.layer.as_str(), layout.fc.as_str()), ("model.layers.4", "model.layers.4.eh_proj.weight"));
    assert_eq!(layout.head.as_deref(), Some("model.layers.4.shared_head.head.weight"));
    assert_eq!(spec.kv_layers(), spec.attention_layers() + 1);
    let ck = specrt::weights::Checkpoint::open(&fixture(GLM)).unwrap();
    let w = ck.mtp(&spec).unwrap();
    assert!(w.layer.moe.is_some());
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn glm_nextn_draft_logits_match_transformers() {
    let dir = std::env::var_os("SPECRT_REF_DIR").map(PathBuf::from).unwrap_or_else(|| root().join("out"));
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{GLM}.mtp.json"))).unwrap()).unwrap();
    let prompt: Vec<u32> = meta["tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let floats = |name: &str| -> Vec<f32> { std::fs::read(dir.join(name)).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect() };
    let mut rt = Runtime::load(&glm_with_nextn(), 512).unwrap();
    let (logits, drafts) = rt.mtp_prompt_logits(&prompt).unwrap();
    let want = floats(&format!("{GLM}.mtp.chain.bin"));
    let err = logits.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    eprintln!("glm nextn chained draft logits max abs {err:e} (scale {scale})");
    assert!(err <= 1e-2 * scale.max(1.0), "{err}");
    assert_eq!(drafts[0] as u64, meta["draft"].as_u64().unwrap());
    assert_eq!(drafts[1] as u64, meta["chain_draft"].as_u64().unwrap());
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn glm_speculative_greedy_equals_plain_greedy_and_reports_acceptance() {
    use specrt::runtime::{DecodeRow, Layout, SpecRow};
    let pages = 512usize.div_ceil(specrt::codegen::PAGE);
    let layout = Layout { max_ctx: 512, slots: 1, kv_blocks: pages, prefill_chunk: 128, kv_planes: 1, kv_headroom: 0, state_on_demand: false };
    let blocks: Vec<u32> = (0..pages as u32).collect();
    let prompt: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % 512).collect();
    let new = 48;
    let mut plain = glm_with_nextn();
    plain.mtp.as_mut().unwrap().speculate = false;
    let mut rt = Runtime::load_layout(&plain, layout).unwrap();
    rt.set_block_table(0, &blocks).unwrap();
    let mut st = rt.stepper().unwrap();
    let mut want = vec![rt.prefill_slot(&mut st, 0, &prompt, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()];
    while want.len() < new {
        let row = DecodeRow { slot: 0, token: *want.last().unwrap(), pos: prompt.len() + want.len() - 1, sampling: Sampling::GREEDY, step: want.len() as u32 };
        want.push(rt.decode(&mut st, &[row]).unwrap()[0]);
    }
    let mut rt = Runtime::load_layout(&glm_with_nextn(), layout).unwrap();
    rt.set_block_table(0, &blocks).unwrap();
    let mut st = rt.stepper().unwrap();
    let mut got = vec![rt.prefill_slot(&mut st, 0, &prompt, 0, Some((Sampling::GREEDY, 0))).unwrap().unwrap()];
    while got.len() < new {
        let row = SpecRow { slot: 0, token: *got.last().unwrap(), pos: prompt.len() + got.len() - 1, sampling: Sampling::GREEDY, step: got.len() as u32, max_accept: 2 };
        got.extend(rt.speculate(&[row]).unwrap().remove(0));
    }
    got.truncate(new);
    assert_eq!(got, want);
    let stats = rt.spec_stats();
    eprintln!("glm speculation: {} steps, {} of {} drafts accepted", stats.steps, stats.accepted, stats.drafted);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn sinks_scan_scalar_versus_tile_speed() {
    let mut spec = spec(SINKS);
    spec.mlp.act_quant = specrt::spec::ActQuant::None;
    spec.mlp.up_act_planes = 1;
    spec.mlp.down_act_planes = 1;
    let vocab = spec.dims.vocab as u32;
    let mut rt = Runtime::load_batched(&spec, 2304, 1).unwrap();
    for len in [512usize, 2048] {
        let prompt: Vec<u32> = (0..len as u32).map(|i| i.wrapping_mul(2654435761) % vocab).collect();
        let mut time = |tile: bool| {
            rt.set_scan_tile(tile);
            let g = rt.generate_batch(std::slice::from_ref(&prompt), 64).unwrap();
            (g.prefill_secs * 1e3, g.decode_secs * 1e3)
        };
        let (mut sa, mut sb, mut sc) = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
        time(false);
        time(true);
        for _ in 0..5 {
            let (a, b, c) = (time(false), time(true), time(false));
            sa = (sa.0 + a.0, sa.1 + a.1);
            sb = (sb.0 + b.0, sb.1 + b.1);
            sc = (sc.0 + c.0, sc.1 + c.1);
        }
        let n = 5.0;
        eprintln!(
            "len {len}: scalar prefill {:.2} ms decode {:.2} ms | tile prefill {:.2} ms decode {:.2} ms | scalar again prefill {:.2} ms decode {:.2} ms | A/A prefill {:.3} decode {:.3} | tile/scalar prefill {:.3} decode {:.3}",
            sa.0 / n,
            sa.1 / n,
            sb.0 / n,
            sb.1 / n,
            sc.0 / n,
            sc.1 / n,
            sc.0 / sa.0,
            sc.1 / sa.1,
            sb.0 / sa.0,
            sb.1 / sa.1
        );
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn split_tile_decode_over_a_long_context_matches_the_scalar_scan() {
    for name in [SINKS, CHUNKED] {
        let mut spec = spec(name);
        spec.mlp.act_quant = specrt::spec::ActQuant::None;
        spec.mlp.up_act_planes = 1;
        spec.mlp.down_act_planes = 1;
        let vocab = spec.dims.vocab as u32;
        let mut rt = Runtime::load_batched(&spec, 1024, 2).unwrap();
        let prompts: Vec<Vec<u32>> = (0..2u32).map(|s| (0..700u32).map(|i| (i + s).wrapping_mul(2654435761) % vocab).collect()).collect();
        rt.set_scan_tile(false);
        let scalar = rt.generate_batch(&prompts, 24).unwrap();
        rt.set_scan_tile(true);
        let tile = rt.generate_batch(&prompts, 24).unwrap();
        assert_eq!(tile.tokens, scalar.tokens, "{name}");
    }
}

fn decode_through_tile_scan(name: &str, batch: usize) {
    let (tokens, greedy, _, _) = reference(name);
    let mut spec = spec(name);
    spec.mlp.act_quant = specrt::spec::ActQuant::None;
    spec.mlp.up_act_planes = 1;
    spec.mlp.down_act_planes = 1;
    assert!(tokens.len() > 16, "the prompt crosses the first KV page");
    let a = &spec.attention;
    assert!(a.heads / a.kv_heads <= 16 && !spec.runtime.kv_dtype.is_fp8());
    let mut rt = Runtime::load_batched(&spec, 256, batch).unwrap();
    let prompts = vec![tokens.clone(); batch];
    let got = rt.generate_batch(&prompts, greedy.len()).unwrap();
    for (i, g) in got.tokens.iter().enumerate() {
        assert_eq!(*g, greedy, "{name} batch {batch} seq {i}");
    }
    let [prefill, decode, scalar] = rt.scan_launches();
    eprintln!("{name} batch {batch} tile prefill {prefill} tile decode {decode} scalar {scalar}");
    assert!(prefill > 0 && decode > 0 && scalar == 0, "{name}: prefill {prefill} decode {decode} scalar {scalar}");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn sinks_tile_decode_matches_transformers_at_batch_1_and_3() {
    decode_through_tile_scan(SINKS, 1);
    decode_through_tile_scan(SINKS, 3);
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn chunked_tile_decode_matches_transformers_at_batch_1_and_3() {
    decode_through_tile_scan(CHUNKED, 1);
    decode_through_tile_scan(CHUNKED, 3);
}

#[test]
fn a_checkpoint_without_its_nextn_layer_loads_with_speculation_off() {
    use safetensors::SafeTensors;
    let full = spec(GLM);
    let ck = specrt::weights::Checkpoint::for_repo(&full.repo).unwrap();
    let mut kept = full.clone();
    assert!(!ck.drop_absent_mtp(&mut kept) && kept.mtp.is_some(), "the tiny fixture carries model.layers.4");
    let bytes = std::fs::read(fixture(GLM).join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let views: Vec<_> = st.tensors().into_iter().filter(|(n, _)| !n.starts_with("model.layers.4.")).collect();
    let dir = std::env::temp_dir().join(format!("specrt-glm-no-nextn-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
    std::fs::copy(fixture(GLM).join("config.json"), dir.join("config.json")).unwrap();
    let mut stripped = full.clone();
    stripped.repo = dir.display().to_string();
    let ck = specrt::weights::Checkpoint::for_repo(&stripped.repo).unwrap();
    assert!(ck.mtp(&stripped).is_err());
    assert!(ck.drop_absent_mtp(&mut stripped) && stripped.mtp.is_none());
    let resolved = specrt::engine::resolve_spec(&dir.display().to_string()).unwrap();
    assert!(resolved.mtp.is_none(), "the engine serves it without speculation");
    std::fs::remove_dir_all(&dir).unwrap();
}
