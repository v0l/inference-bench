use kir::Target;
use kir::desc::{Description, Shape};
use std::path::PathBuf;

const STAGES: [(&str, &str); 11] = [
    ("block_gather", include_str!("../../specrt/specs/block_gather.kir")),
    ("block_main_proj", include_str!("../../specrt/specs/block_main_proj.kir")),
    ("block_main_norm", include_str!("../../specrt/specs/block_main_norm.kir")),
    ("block_kv_proj", include_str!("../../specrt/specs/block_kv_proj.kir")),
    ("block_kv_norm", include_str!("../../specrt/specs/block_kv_norm.kir")),
    ("block_q_a", include_str!("../../specrt/specs/block_q_a.kir")),
    ("block_q_a_norm", include_str!("../../specrt/specs/block_q_a_norm.kir")),
    ("block_q_b", include_str!("../../specrt/specs/block_q_b.kir")),
    ("block_o_a", include_str!("../../specrt/specs/block_o_a.kir")),
    ("block_o_b", include_str!("../../specrt/specs/block_o_b.kir")),
    ("markov_bias", include_str!("../../specrt/specs/markov_bias.kir")),
];

fn golden(name: &str, actual: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/block_stages").join(name);
    if std::env::var_os("KIR_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, actual).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("missing golden {name}, run with KIR_BLESS=1"));
    assert_eq!(actual, want, "golden {name} differs");
}

fn shape() -> Shape {
    Shape::new()
        .num("hidden", 256.0)
        .num("heads", 4.0)
        .num("head_dim", 64.0)
        .num("rotary_dim", 16.0)
        .num("q_lora_rank", 64.0)
        .num("o_groups", 2.0)
        .num("o_lora_rank", 32.0)
        .num("vocab", 512.0)
        .num("markov_rank", 32.0)
        .num("norm_eps", 1e-6)
        .num("tap_count", 3.0)
        .num("tap_window", 21.0)
        .num("kv_layers", 1.0)
        .num("rope_theta", 10000.0)
        .num("rope_kind", 0.0)
        .num("rope_factor", 1.0)
        .num("rope_low", 1.0)
        .num("rope_high", 1.0)
        .num("rope_original", 0.0)
        .num("rope_mscale", 1.0)
        .nums("rope_freq_factors", &[])
        .flag("rope_interleaved", true)
        .num("max_context", 256.0)
        .num("qkv_row", 384.0)
}

fn source(text: &str) -> String {
    let text = kirlang::convert::normalize(text).unwrap();
    let k = Description::parse(&text).unwrap().build(&Target::sm_120(), &shape()).unwrap_or_else(|e| panic!("{e}"));
    kir::cuda::emit_module(&[k]).unwrap().into_string()
}

#[test]
fn the_output_projection_adds_onto_the_collapsed_residual_that_hyper_post_subtracts() {
    let out = source(STAGES[9].1);
    assert!(out.contains("block_o_b("), "{out}");
    assert!(out.contains("] += acc;"), "hyper_post reads x as collapsed plus the projection, so the projection accumulates: {out}");
    let other = source(STAGES[8].1);
    assert!(other.contains("] = acc;") && !other.contains("+= acc"), "the other projections still overwrite: {other}");
}

#[test]
fn every_block_stage_kernel_source_is_golden() {
    for (name, text) in STAGES {
        golden(&format!("{name}_sm120.cu"), &source(text));
    }
}

#[test]
fn the_projection_stages_read_the_widths_of_the_draft_block() {
    let proj = source(STAGES[1].1);
    assert!(proj.contains("block_main_proj("), "{proj}");
    let q_b = source(STAGES[7].1);
    assert!(q_b.contains("block_q_b("), "{q_b}");
    let o_a = source(STAGES[8].1);
    assert!(o_a.contains("block_o_a("), "{o_a}");
}
