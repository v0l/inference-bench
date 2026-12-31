use kir::Target;
use kir::desc::{Description, Shape};
use std::path::PathBuf;

const SPEC: &str = include_str!("../../specrt/specs/v41_block_attn.kir");

fn golden(name: &str, actual: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/block_attn").join(name);
    if std::env::var_os("KIR_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, actual).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("missing golden {name}, run with KIR_BLESS=1"));
    assert_eq!(actual, want, "golden {name} differs");
}

fn shape() -> Shape {
    Shape::new().num("heads", 4.0).num("head_dim", 64.0).num("kv_layers", 1.0).num("draft_block", 5.0).num("draft_window", 16.0)
}

fn source() -> String {
    let k = Description::parse(&kirlang::convert::normalize(SPEC).unwrap()).unwrap().build(&Target::sm_120(), &shape()).unwrap();
    kir::cuda::emit_module(&[k]).unwrap().to_string()
}

const MAIN: &str = include_str!("../../specrt/specs/v41_attn.kir");

#[test]
fn the_main_v41_attention_source_is_unchanged_by_the_peers_option() {
    let shape = Shape::new().num("heads", 4.0).num("head_dim", 64.0).num("kv_layers", 2.0).num("comp_layers", 2.0).num("index_topk", 8.0);
    let k = Description::parse(&kirlang::convert::normalize(MAIN).unwrap()).unwrap().build(&Target::sm_120(), &shape).unwrap();
    golden("v41_attn_sm120.cu", &kir::cuda::emit_module(&[k]).unwrap());
}

#[test]
fn the_block_attention_source_is_golden() {
    golden("v41_block_attn_sm120.cu", &source());
}

#[test]
fn block_keys_follow_the_window_and_stay_visible_to_every_row_of_the_block() {
    let src = source();
    assert!(src.contains("const float* ring = peer_kv + (size_t)slots[row] * 16 * QK;"), "each sequence reads its own slot: {src}");
    assert!(src.contains("const float* fresh = block_kv + ((size_t)row / 5) * 5 * QK;"), "each sequence reads its own block: {src}");
    assert!(src.contains("for (int j = warp; j < 21; j += SCAN_WARPS)"), "{src}");
    assert!(src.contains("if (j < 16 && j > q_pos_i) continue;"), "ring cells no position has reached are skipped: {src}");
    assert!(src.contains("const int t = j < 16 ? q_pos_i - (q_pos_i - j) % 16 : q_pos_i + 1 + j - 16;"), "{src}");
    assert!(src.contains("for (int t = warp; t <= -1; t += SCAN_WARPS)"), "no paged scan: {src}");
    assert!(src.contains("const int q_pos_i = pos[row * pos_step] + row * row_step;"), "{src}");
    let peers = src.split("const float* fresh").nth(1).unwrap();
    assert!(!peers.split("if (lane == 0)").next().unwrap().contains("if (!("), "the window mask must not gate block keys");
    assert!(src.contains("float sink_logit = sinks[head];"), "{src}");
}

#[test]
fn bad_peer_sources_are_refused_with_the_kernel_name() {
    let t = Target::sm_120();
    let err = |text: &str| Description::parse(text).unwrap().build(&t, &shape()).unwrap_err();
    assert!(err(&kirlang::convert::normalize(SPEC).unwrap().replace("keys = \"peer_kv\"", "keys = \"nope\"")).contains("peer keys"));
    assert!(err(&kirlang::convert::normalize(SPEC).unwrap().replace("count = \"draft_window + draft_block\"", "count = 0")).contains("positive count"));
}
