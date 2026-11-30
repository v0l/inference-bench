use specrt::family::Registry as Families;
use specrt::plan::{Op, Phase, Plan};
use specrt::runtime::Runtime;
use specrt::spec::{Block, RouterAct, Spec};
use std::path::{Path, PathBuf};

const V4: &str = "tiny-deepseek-v4";

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

fn spec() -> Spec {
    let json = std::fs::read_to_string(fixture(V4).join("config.json")).unwrap();
    let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &json).unwrap_or_else(|e| panic!("{e:#}"));
    spec.name = V4.into();
    spec.repo = fixture(V4).display().to_string();
    spec
}

#[test]
fn the_full_model_reads_mhc_hash_routing_and_the_router_activation_from_the_config() {
    let spec = spec();
    spec.runnable().unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(spec.layers.pattern, vec![Block::Sliding, Block::Indexed]);
    let hyper = spec.hyper.as_ref().expect("hc_mult names hyper-connections");
    assert_eq!((hyper.streams, hyper.sinkhorn_iters, hyper.sites.len()), (2, 20, 2));
    assert_eq!(hyper.head.as_deref(), Some("hc_head"));
    let moe = spec.moe.as_ref().unwrap();
    assert_eq!((moe.router, moe.score_bias, moe.hash_layers, moe.experts, moe.active), (RouterAct::Sqrtsoftplus, true, 1, 4, Some(2)));
    assert!(moe.is_hashed(0) && !moe.is_hashed(1));
}

#[test]
fn the_plan_runs_hyper_connections_around_attention_and_collapses_with_the_head() {
    let spec = spec();
    for phase in [Phase::Prefill, Phase::Decode] {
        let plan = Plan::build(&spec, phase, true);
        assert_eq!(plan.head.last(), Some(&Op::HyperExpand), "{phase:?}");
        assert_eq!(plan.tail.first(), Some(&Op::HyperHead), "{phase:?}");
        for b in [Block::Sliding, Block::Indexed] {
            let ops = plan.layer_of(b, true);
            assert_eq!(ops.iter().filter(|o| matches!(o, Op::HyperPre { .. })).count(), 2, "{b:?}");
            assert_eq!(ops.iter().filter(|o| matches!(o, Op::HyperPost)).count(), 2, "{b:?}");
        }
        specrt::signature::validate_plan(&plan, &spec).unwrap_or_else(|e| panic!("{phase:?}: {e:#}"));
    }
}

#[test]
fn the_module_builds_the_head_the_router_and_every_v4_kernel_from_descriptions() {
    let module = specrt::codegen::Module::generate_kv(&spec(), 256, 1, &kir::Target::sm_120()).unwrap_or_else(|e| panic!("{e:#}"));
    for k in ["hyper_head", "hyper_pre", "hyper_post", "hyper_expand", "v4_csa_attn", "v4_swa_attn", "moe_route"] {
        assert!(module.kernels.contains(&k) && module.source.contains(&format!("{k}(")), "{k}");
    }
    assert!(module.source.contains("constexpr bool MOE_SOFTPLUS = true;") && module.source.contains("constexpr bool MOE_HASH = true;"));
}

fn reference() -> (Vec<u32>, Vec<u32>, usize, Vec<f32>) {
    let dir = std::env::var_os("SPECRT_REF_DIR").map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("out"));
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{V4}.ref.json"))).unwrap()).unwrap();
    let ids = |k: &str| -> Vec<u32> { meta[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect() };
    let bytes = std::fs::read(dir.join(format!("{V4}.ref.bin"))).unwrap();
    let logits = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    (ids("tokens"), ids("greedy"), meta["vocab"].as_u64().unwrap() as usize, logits)
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_variants.py output in SPECRT_REF_DIR"]
fn the_full_v4_model_matches_transformers() {
    let (tokens, greedy, vocab, want) = reference();
    let mut rt = Runtime::load_batched(&spec(), 256, 1).unwrap();
    let ours = rt.prompt_logits(&tokens).unwrap();
    assert_eq!(ours.len(), want.len());
    let max_abs = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("{V4} prefill max_abs {max_abs}");
    assert!(max_abs < 5e-2, "max abs diff {max_abs}");
    let top = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    for r in 0..tokens.len() {
        let span = r * vocab..(r + 1) * vocab;
        assert_eq!(top(&ours[span.clone()]), top(&want[span]), "row {r}");
    }
    let got = rt.generate_batch(std::slice::from_ref(&tokens), greedy.len()).unwrap();
    assert_eq!(got.tokens[0], greedy, "decode greedy");
}
