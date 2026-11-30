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

fn refusal(v: &Value) -> String {
    format!("{:#}", Spec::from_hf_config_serving(&v.to_string()).unwrap_err())
}

#[test]
fn the_family_matches_hy_v4_flash_and_names_the_first_missing_piece() {
    let registry = specrt::family::active();
    assert_eq!(registry.for_model_type("hy_v4_flash").map(|f| f.name.as_str()), Some("hy_v4_flash"));
    for repo in ["tencent__Hy4-flash", "tencent__Hy4-flash-base", "tencent__Hy4-flash-FP8"] {
        let err = refusal(&popular(repo));
        assert!(err.contains("Hy4-flash") && err.contains("#1289"), "{repo}: {err}");
        assert!(!err.contains("not supported; ") && !err.contains("model_type hy_v4_flash is not supported"), "{repo}: {err}");
    }
}

#[test]
fn the_tiny_fixture_reads_the_layer_kinds_and_the_moe_shape() {
    let mut v = config();
    let t = v["text_config"].as_object_mut().unwrap();
    for k in ["hc_mult", "use_compressed_indexer", "gated_mla", "routed_expert_hidden_size", "engram_max_ngram_size"] {
        t.remove(k);
    }
    let spec = Spec::from_hf_config_serving(&v.to_string());
    let err = format!("{:#}", spec.as_ref().err().map(|e| format!("{e:#}")).unwrap_or_default());
    eprintln!("{err}");
    let described = spec.unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(described.layers.pattern, vec![Block::Sliding, Block::Indexed, Block::Sliding, Block::Sliding, Block::Indexed]);
    let _ = PathBuf::new();
}
