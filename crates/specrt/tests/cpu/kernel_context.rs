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

fn topk_source(spec: &Spec, ctx: usize, target: &kir::Target) -> Result<String, String> {
    let k = specrt::codegen::described_kernels(spec, 1, ctx, target).map_err(|e| format!("{e:#}"))?.into_iter().flatten().find(|k| k.name == "v41_topk").unwrap();
    kir::cuda::emit_module(&[k]).map(kir::KirSource::into_string)
}

#[test]
fn v41_topk_builds_at_the_trained_context_with_scores_streamed() {
    let s = v41();
    assert_eq!(specrt::engine::native_max_context(&s), Some(1_048_576));
    let t = kir::Target::sm_120();
    for ctx in [8192, 9829, 12_000, 131_072, 1_048_576] {
        let src = topk_source(&s, ctx, &t).unwrap_or_else(|e| panic!("{ctx}: {e}"));
        let streamed = src.contains("__shared__ float kv[");
        assert_eq!(streamed, kir::rows::index_topk_streams(&t, ctx as u32 + 1, 2048, 8), "{ctx}");
        assert!(!streamed || !src.contains("__shared__ float score[MAX_KEYS]"), "{ctx}");
    }
    assert!(topk_source(&s, 4096, &t).unwrap().contains("__shared__ float score[MAX_KEYS]"), "short contexts keep every score in shared memory");
    for ctx in [16_384, 131_072, 1_048_576] {
        let m = specrt::codegen::Module::generate_kv(&s, ctx, 1, &t).unwrap_or_else(|e| panic!("{ctx}: {e:#}"));
        assert!(m.kernels.contains(&"v41_topk"), "{ctx}");
    }
}

#[test]
fn index_topk_shared_memory_errors_name_the_derived_bytes_and_their_source() {
    let s = v41();
    let tiny = kir::Target { smem_static: 4096, ..kir::Target::sm_120() };
    let e = topk_source(&s, 1_048_576, &tiny).unwrap_err();
    assert!(e.contains("4194312 bytes") || e.contains("bytes of shared memory per block"), "{e}");
    assert!(e.contains("4096 bytes of static shared memory per block") && e.contains(kir::target::FAKE_DEVICE), "{e}");
}
