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

fn builds(spec: &Spec, ctx: usize) -> Result<(), String> {
    specrt::codegen::described_kernels(spec, 1, ctx, &kir::Target::sm_120()).map(|_| ()).map_err(|e| format!("{e:#}"))
}

#[test]
fn v41_topk_at_the_trained_context_fails_today() {
    let s = v41();
    assert_eq!(specrt::engine::native_max_context(&s), Some(1_048_576));
    let e = builds(&s, 1_048_576).unwrap_err();
    assert!(e.contains("v41_topk") || e.contains("index_topk"), "{e}");
    eprintln!("1M: {e}");
    builds(&s, 8192).unwrap();
    eprintln!("12000: {:?}", builds(&s, 12_000));
    let (mut lo, mut hi) = (8192usize, 1_048_576usize);
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if builds(&s, mid).is_ok() { lo = mid } else { hi = mid }
    }
    eprintln!("largest context that builds: {lo}");
}
