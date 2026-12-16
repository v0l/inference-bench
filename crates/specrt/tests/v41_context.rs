use specrt::family::Registry as Families;
use specrt::spec::Spec;
use std::path::Path;

fn v41() -> Spec {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/popular/deepseek-ai__DeepSeek-V4.1-Flash-1017");
    let json = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let mut s = Spec::from_hf_config_serving_in(Families::embedded(), &json).unwrap_or_else(|e| panic!("{e:#}"));
    s.repo = dir.display().to_string();
    s
}

#[test]
fn v41_kernels_build_at_the_trained_context_of_1m_tokens() {
    let s = v41();
    let ctx = specrt::engine::native_max_context(&s).unwrap();
    specrt::codegen::described_kernels(&s, 1, ctx, &kir::Target::sm_120()).unwrap_or_else(|e| panic!("{ctx}: {e:#}"));
}
