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
        let splits = kir::rows::index_topk_split(&t, ctx as u32 + 1, 256, 2048, 8, streamed);
        if !streamed {
            assert_eq!(splits, 1, "ctx {ctx}: one block per row");
        }
    }
    assert_eq!(kir::rows::index_topk_split(&t, 4096, 256, 2048, 8, false), 1, "4096 keys stay one block per row");
    assert!(topk_source(&s, 4096, &t).unwrap().contains("__shared__ float score[MAX_KEYS]"), "short contexts keep every score in shared memory");
    for ctx in [16_384, 131_072, 1_048_576] {
        let m = specrt::codegen::Module::generate_kv(&s, ctx, 1, &t).unwrap_or_else(|e| panic!("{ctx}: {e:#}"));
        assert!(m.kernels.contains(&"v41_topk"), "{ctx}");
    }
}

#[test]
fn the_streamed_index_topk_splits_its_key_range_over_blocks_and_merges_the_partial_lists() {
    let t = kir::Target::sm_120();
    let splits = kir::rows::index_topk_split(&t, 1_048_576, 256, 2048, 8, true);
    assert!(splits > 1, "a streamed index_topk at 1048576 keys splits the range over {splits} blocks, one block per row is the 2.7 s per row writer");
    assert!(splits <= t.sm_count, "the split count is clamped to the {sm} SMs", sm = t.sm_count);
    let scratch = kir::rows::index_topk_scratch_bytes(&t, 256, 512, 2048, 8, splits);
    assert!(scratch > 0, "the per row scratch is sized from the spec");
    assert_eq!(kir::rows::index_topk_split(&t, 4096, 256, 2048, 8, false), 1, "a non streamed index_topk stays one block per row");
}

#[test]
fn the_index_topk_dot_takes_the_tensor_core_tile_only_where_the_device_and_shape_allow() {
    let t = kir::Target::sm_120();
    assert!(kir::rows::index_topk_tile(&t, 32, 128, 256, 512, 2048, 8), "the V4.1 shape tiles on sm_120");
    assert!(!kir::rows::index_topk_tile(&t.without_feature(kir::Feature::Mma16816), 32, 128, 256, 512, 2048, 8), "no mma, scalar dot");
    assert!(!kir::rows::index_topk_tile(&t, 4, 32, 256, 64, 24, 8), "4 heads do not fill a 16 row tile");
    assert!(!kir::rows::index_topk_tile(&t, 32, 120, 256, 512, 2048, 8), "120 dims are not a multiple of the k step");
    let s = v41();
    let src = topk_source(&s, 1_048_576, &t).unwrap();
    assert!(src.contains("mma_f16(acc[mt][nt]") && src.contains("__shared__ float ksc[256]"), "the V4.1 module emits the tile");
    let scalar = topk_source(&s, 1_048_576, &t.without_feature(kir::Feature::Mma16816)).unwrap();
    assert!(!scalar.contains("ksc[") && scalar.contains("for (int h = 0; h < HEADS; h++)"), "the fallback keeps the scalar loop");
}

#[test]
fn the_v41_module_launches_the_split_writer_and_its_merge_at_1m_keys() {
    let s = v41();
    let t = kir::Target::sm_120();
    let k = specrt::codegen::described_kernels(&s, 1, 1_048_576, &t).unwrap().into_iter().flatten().find(|k| k.name == "v41_topk").unwrap();
    let split = k.split_launch().expect("v41_topk at 1048576 keys launches the split form");
    assert_eq!(split.splits, kir::rows::index_topk_split(&t, 1_048_577, 256, 2048, 8, true));
    assert_eq!(split.row_floats, kir::rows::index_topk_scratch_bytes(&t, 256, 512, 2048, 8, split.splits));
    assert_eq!(split.merge, "v41_topk_split_merge");
    let m = specrt::codegen::Module::generate_kv(&s, 1_048_576, 1, &t).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(m.kernels.contains(&"v41_topk_split_merge"), "the merge is loaded with the module");
    let short = specrt::codegen::described_kernels(&s, 1, 4096, &t).unwrap().into_iter().flatten().find(|k| k.name == "v41_topk").unwrap();
    assert!(short.split_launch().is_none(), "4096 keys stay one block per row");
    let node = s.attention.node.iter().find(|n| n.kernel.as_deref() == Some("v41_topk")).unwrap();
    assert_eq!(node.grid[0], specrt::spec::SPLITS_SYMBOL, "the spec grid takes the derived split count");
}

#[test]
fn index_topk_shared_memory_errors_name_the_derived_bytes_and_their_source() {
    let s = v41();
    let tiny = kir::Target { smem_static: 4096, ..kir::Target::sm_120() };
    let e = topk_source(&s, 1_048_576, &tiny).unwrap_err();
    assert!(e.contains("4194312 bytes") || e.contains("bytes of shared memory per block"), "{e}");
    assert!(e.contains("4096 bytes of static shared memory per block") && e.contains(kir::target::FAKE_DEVICE), "{e}");
}

fn card() -> specrt::placement::DeviceConfig {
    specrt::placement::DeviceConfig {
        name: "box/gpu1".into(),
        memory_gib: 95.0,
        bandwidth_gbs: 1792.0,
        tflops: 500.0,
        ordinal: None,
        address: None,
        reserve_gib: None,
        link: Default::default(),
        offload: None,
        host: Some("box".into()),
        peer: None,
        wgpu: false,
    }
}

fn plan(spec: &Spec, ctx: usize, t: &kir::Target) -> anyhow::Result<specrt::solve::Solved> {
    let devices = [card(), card()];
    let source = specrt::storage::TierSource { ram_available: 256 << 30, nvme_free: 1500 << 30, nvme_path: Some("/nvme/experts".into()), ..Default::default() };
    let req = specrt::solve::PlacementRequest {
        mode: specrt::options::Profile::MaxPerformance,
        target: specrt::solve::Target { context: Some(ctx), memory: None, slots: Some(1) },
        pins: Default::default(),
        devices: &devices,
        spec,
        tiers: Some(&source),
    };
    specrt::solve::solve_on(&req, std::slice::from_ref(t))
}

fn no_stream() -> kir::Target {
    let t = kir::Target::sm_120();
    let need = kir::rows::index_topk_stream(&t, 256, 512, 2048, 8).unwrap().bytes;
    kir::Target { smem_static: need - 1, ..t }
}

#[test]
fn the_plan_refuses_a_context_the_index_topk_kernel_cannot_build_and_names_it() {
    let s = v41();
    let small = no_stream();
    let bound = specrt::solve::kernel_bound(&s, std::slice::from_ref(&small), 1_048_576);
    let why = bound.limit.clone().expect("a device too small for the streamed path binds the context");
    assert!(why.starts_with(&format!("limited by the v41_topk kernel: at most {} tokens", bound.max)), "{why}");
    assert!(why.contains(&format!("{} bytes of static shared memory per block", small.smem_static)), "{why}");
    let e = format!("{:#}", plan(&s, 1_048_576, &small).unwrap_err());
    assert!(e.contains("context 1048576 is refused") && e.contains("v41_topk"), "{e}");
    let fitted = plan(&s, bound.max, &small).unwrap_or_else(|e| panic!("the bound itself plans: {e:#}"));
    assert_eq!(fitted.context, bound.max);
}

#[test]
fn the_real_device_figures_plan_v41_at_its_trained_context() {
    let s = v41();
    let t = kir::Target::sm_120();
    let bound = specrt::solve::kernel_bound(&s, std::slice::from_ref(&t), 1_048_576);
    assert_eq!(bound, specrt::solve::KernelBound { max: 1_048_576, limit: None });
    let p = plan(&s, 1_048_576, &t).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(p.context, 1_048_576);
    assert!(!p.reasons.iter().any(|r| r.contains("kernel")), "{:?}", p.reasons);
}

#[test]
fn a_model_without_kernel_row_limits_keeps_its_memory_plan() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-qwen3.5");
    let mut s = Spec::from_hf_config(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    s.repo = dir.display().to_string();
    let native = specrt::engine::model_max_context(&s).unwrap();
    let small = no_stream();
    assert_eq!(specrt::solve::kernel_bound(&s, std::slice::from_ref(&small), native), specrt::solve::KernelBound { max: native, limit: None });
    let a = plan(&s, native, &small).unwrap();
    let b = plan(&s, native, &kir::Target::sm_120()).unwrap();
    assert_eq!((a.context, a.slots, a.kv_pool_bytes, a.reasons), (b.context, b.slots, b.kv_pool_bytes, b.reasons));
}
