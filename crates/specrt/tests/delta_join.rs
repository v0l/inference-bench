use specrt::spec::Spec;
use std::path::Path;

fn noise(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

fn gpu_module(spec: &Spec) -> (std::sync::Arc<cudarc::driver::CudaStream>, std::sync::Arc<cudarc::driver::CudaModule>, specrt::codegen::Module) {
    let ctx = cudarc::driver::CudaContext::new(0).expect("a CUDA device");
    let (major, minor) = (
        ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrap(),
        ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrap(),
    );
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    let module = specrt::codegen::Module::generate_kv(spec, 4096, 1, &target).unwrap();
    let arch: &'static str = Box::leak(format!("compute_{major}{minor}{}", if module.arch_features { "a" } else { "" }).into_boxed_str());
    let opts = cudarc::nvrtc::CompileOptions { arch: Some(arch), options: vec!["--std=c++17".into()], ..Default::default() };
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(module.source.as_str(), opts).unwrap();
    let stream = ctx.default_stream();
    let m = ctx.load_module(ptx).unwrap();
    (stream, m, module)
}

fn bits_differ<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn joined_delta_kernels_are_bit_identical_to_the_kernels_they_replace() {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    let mut spec = nvfp4_27b();
    spec.runtime.delta_joins = true;
    let la = spec.linear_attention.clone().unwrap();
    let (stream, m, module) = gpu_module(&spec);
    let f = |n: &str| m.load_function(n).unwrap();
    let cfg = |grid: (u32, u32), threads: u32| LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
    let n = 37usize;
    let (conv, inr, kd, vd) = (la.conv_dim(), la.in_proj_rows(), la.key_heads * la.key_head_dim, la.value_dim());
    let lin = stream.clone_htod(&noise(n * inr, 1, 6.0)).unwrap();
    let w = stream.clone_htod(&noise(conv * la.conv_kernel, 2, 1.0)).unwrap();
    let slots = 3usize;
    let state = stream.clone_htod(&noise(slots * conv * (la.conv_kernel - 1), 3, 4.0)).unwrap();
    let slot = 2i32;
    let (mix_a, mix_b) = (stream.alloc_zeros::<f32>(n * conv).unwrap(), stream.alloc_zeros::<f32>(n * conv).unwrap());
    let (qa, qb, ka, kb) =
        (stream.alloc_zeros::<f32>(n * kd).unwrap(), stream.alloc_zeros::<f32>(n * kd).unwrap(), stream.alloc_zeros::<f32>(n * kd).unwrap(), stream.alloc_zeros::<f32>(n * kd).unwrap());
    let k = f("gdn_conv_prefill");
    let mut b = stream.launch_builder(&k);
    let ntok = n as i32;
    b.arg(&lin).arg(&w).arg(&state).arg(&mix_a).arg(&slot).arg(&ntok);
    unsafe { b.launch(cfg((conv.div_ceil(256) as u32, n.div_ceil(8) as u32), 256)) }.unwrap();
    let k = f("delta_qk_norm");
    let mut b = stream.launch_builder(&k);
    b.arg(&mix_a).arg(&qa).arg(&ka);
    unsafe { b.launch(cfg((la.key_heads as u32, n as u32), la.key_head_dim as u32)) }.unwrap();
    let k = f(specrt::codegen::DELTA_CONV_QK_NORM);
    let mut b = stream.launch_builder(&k);
    b.arg(&lin).arg(&w).arg(&state).arg(&slot).arg(&mix_b).arg(&qb).arg(&kb);
    unsafe { b.launch(cfg(((conv / 256) as u32, n as u32), 256)) }.unwrap();
    let get = |s: &cudarc::driver::CudaSlice<f32>| stream.clone_dtoh(s).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
    assert_eq!(bits_differ(&get(&mix_a), &get(&mix_b)), 0, "mix");
    assert_eq!(bits_differ(&get(&qa), &get(&qb)), 0, "qn");
    assert_eq!(bits_differ(&get(&ka), &get(&kb)), 0, "kn");

    let o = stream.clone_htod(&noise(n * vd, 4, 3.0)).unwrap();
    let norm = stream.clone_htod(&noise(la.value_head_dim, 5, 2.0)).unwrap();
    let planes = || (stream.alloc_zeros::<u16>(n * vd).unwrap(), stream.alloc_zeros::<u16>(n * vd).unwrap(), stream.alloc_zeros::<u8>(n * vd).unwrap(), stream.alloc_zeros::<f32>(n).unwrap());
    let ((ha, la_, qa8, sa), (hb, lb, qb8, sb)) = (planes(), planes());
    let k = f("delta_gated_norm");
    let mut b = stream.launch_builder(&k);
    b.arg(&o).arg(&lin).arg(&norm).arg(&ha).arg(&la_);
    unsafe { b.launch(cfg((la.value_heads as u32, n as u32), (la.value_head_dim / 2) as u32)) }.unwrap();
    let width = vd as i32;
    let k = f("quant_rows_fp8_token");
    let mut b = stream.launch_builder(&k);
    b.arg(&ha).arg(&la_).arg(&qa8).arg(&sa).arg(&width);
    unsafe { b.launch(cfg((n as u32, 1), 256)) }.unwrap();
    let joined = module.kernels.contains(&specrt::codegen::DELTA_GATED_NORM_QUANT);
    assert!(joined);
    let threads = specrt::codegen::delta_joins(&spec, &kir::Target::sm_120()).unwrap().iter().find(|k| k.name == specrt::codegen::DELTA_GATED_NORM_QUANT).unwrap().threads;
    let k = f(specrt::codegen::DELTA_GATED_NORM_QUANT);
    let mut b = stream.launch_builder(&k);
    b.arg(&o).arg(&lin).arg(&norm).arg(&hb).arg(&lb).arg(&qb8).arg(&sb);
    unsafe { b.launch(cfg((1, n as u32), threads)) }.unwrap();
    assert_eq!(bits_differ(&stream.clone_dtoh(&ha).unwrap(), &stream.clone_dtoh(&hb).unwrap()), 0, "hi");
    assert_eq!(bits_differ(&stream.clone_dtoh(&la_).unwrap(), &stream.clone_dtoh(&lb).unwrap()), 0, "lo");
    assert_eq!(bits_differ(&stream.clone_dtoh(&qa8).unwrap(), &stream.clone_dtoh(&qb8).unwrap()), 0, "q");
    assert_eq!(bits_differ(&get(&sa), &get(&sb)), 0, "scale");
}

fn nvfp4_27b() -> Spec {
    Spec::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.8-27b-nvfp4.toml")).unwrap()
}

fn source(spec: &Spec, name: &str) -> String {
    let ks = specrt::codegen::delta_joins(spec, &kir::Target::sm_120()).unwrap();
    let k = ks.iter().find(|k| k.name == name).unwrap_or_else(|| panic!("no {name}"));
    kir::cuda::emit_module(std::slice::from_ref(k)).unwrap().to_string()
}

#[test]
fn the_join_pass_builds_conv_and_qk_norm_as_one_kernel() {
    let src = source(&nvfp4_27b(), specrt::codegen::DELTA_CONV_QK_NORM);
    if std::env::var_os("JOIN_PRINT").is_some() {
        println!("{src}");
    }
    assert!(src.contains("__launch_bounds__(256) delta_conv_qk_norm("), "{src}");
    assert!(src.contains("kir_group_sum("), "{src}");
    assert!(src.contains("__syncthreads();"), "{src}");
}

#[test]
fn the_join_pass_builds_gated_norm_and_token_quant_as_one_kernel() {
    let src = source(&nvfp4_27b(), specrt::codegen::DELTA_GATED_NORM_QUANT);
    if std::env::var_os("JOIN_PRINT").is_some() {
        println!("{src}");
    }
    assert!(src.contains("__launch_bounds__(1024) delta_gated_norm_quant("), "{src}");
    assert!(src.contains("kir_block_max("), "{src}");
    assert!(src.contains("f32x2_to_e4m3x2("), "{src}");
}

#[test]
fn the_compiled_planes_prefill_plan_runs_both_delta_joins() {
    let mut s = nvfp4_27b();
    s.runtime.delta_joins = true;
    let t = kir::Target::sm_120();
    let plan = specrt::compile::compile(&s, specrt::plan::Plan::build(&s, specrt::plan::Phase::Prefill, true), &t, &specrt::compile::Options::planes(4096).with_delta_joins(true)).unwrap();
    let ops = plan.layer(specrt::spec::Block::Linear);
    let kernels: Vec<&str> = ops
        .iter()
        .filter_map(|o| match o {
            specrt::plan::Op::Fused(f) => Some(f.emitted[0].1.kernel),
            _ => None,
        })
        .collect();
    assert_eq!(kernels, [specrt::codegen::DELTA_CONV_QK_NORM, specrt::codegen::DELTA_GATED_NORM_QUANT], "{ops:?}");
    assert!(!ops.contains(&specrt::plan::Op::GdnConv) && !ops.contains(&specrt::plan::Op::GdnGatedNorm));
    specrt::signature::validate_plan(&plan, &s).unwrap();
    let module = specrt::codegen::Module::generate_kv(&s, 4096, 1, &t).unwrap();
    for k in kernels {
        assert!(module.kernels.contains(&k), "{k} is not in the module");
    }
}

#[test]
fn tiny_hybrid_fixtures_get_the_joins_their_quant_allows() {
    let t = kir::Target::sm_120();
    for (dir, want) in [("tiny-qwen3.5", 1), ("tiny-qwen3.5-27b", 1), ("tiny-qwen3.5-nvfp4", 1), ("tiny-qwen3.5-moe", 1)] {
        let json = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(dir).join("config.json")).unwrap();
        let mut s = Spec::from_hf_config(&json).unwrap();
        s.runtime.delta_joins = true;
        let plan = specrt::compile::compile(&s, specrt::plan::Plan::build(&s, specrt::plan::Phase::Prefill, true), &t, &specrt::compile::Options::planes(4096).with_delta_joins(true)).unwrap();
        let fused = plan.layer(specrt::spec::Block::Linear).iter().filter(|o| matches!(o, specrt::plan::Op::Fused(_))).count();
        assert_eq!(fused, want, "{dir}");
    }
}

#[test]
fn the_joins_are_off_unless_the_runtime_asks_for_them() {
    let s = nvfp4_27b();
    let t = kir::Target::sm_120();
    assert!(!s.runtime.delta_joins);
    let plan = specrt::compile::compile(&s, specrt::plan::Plan::build(&s, specrt::plan::Phase::Prefill, true), &t, &specrt::compile::Options::planes(4096)).unwrap();
    assert_eq!(plan, specrt::plan::Plan::build(&s, specrt::plan::Phase::Prefill, true));
    let module = specrt::codegen::Module::generate_kv(&s, 4096, 1, &t).unwrap();
    assert!(!module.kernels.contains(&specrt::codegen::DELTA_CONV_QK_NORM) && !module.kernels.contains(&specrt::codegen::DELTA_GATED_NORM_QUANT));
}

#[test]
fn the_join_pass_refuses_a_consumer_that_sums_over_the_whole_row() {
    let t = kir::Target::sm_120();
    let mut s = nvfp4_27b();
    s.runtime.delta_joins = true;
    let r = specrt::kir_kernel::Registry::active();
    let sym = specrt::codegen::delta_symbols(&s);
    let norm = r.get("delta_gated_norm").unwrap().build(&t, &sym).unwrap();
    let qk = r.get("delta_qk_norm").unwrap().build(&t, &sym).unwrap();
    assert!(kir::group::join_rows(&t, "bad", &norm, &qk, &[("mix", "out_hi")], 48).is_err());
}
