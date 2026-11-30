use specrt::codegen::Module;
use specrt::jit::{arch_name, cache_key, prebuilt_key_for};
use specrt::prebuild::{GPUS, Gpu, keys};
use specrt::runtime::Layout;
use specrt::serve::{ServeOptions, serving_modules};
use specrt::spec::Spec;
use std::path::{Path, PathBuf};

fn fixture(dir: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(dir)
}

fn spec_for(dir: &str) -> Spec {
    let json = std::fs::read_to_string(fixture(dir).join("config.json")).unwrap();
    let mut spec = Spec::from_hf_config(&json).unwrap();
    spec.name = dir.into();
    spec.repo = fixture(dir).display().to_string();
    spec
}

fn opts() -> ServeOptions {
    ServeOptions { max_model_len: Some(512), max_num_seqs: 4, ..ServeOptions::default() }
}

fn expected_key(module: &Module, arch: &str) -> String {
    cache_key(&module.source, arch, &["--std=c++17".to_string(), format!("kir={}", module.kir_hash), "prebuilt".to_string()])
}

#[test]
fn prebuilt_keys_equal_the_keys_a_serving_load_computes() {
    for dir in ["tiny-qwen3.5", "tiny-mistral", "tiny-qwen3.5-moe", "tiny-gemma3"] {
        let spec = spec_for(dir);
        for gpu in GPUS {
            let written = keys(&serving_modules(&spec, &opts(), &gpu.target()).unwrap(), gpu);
            let layout = opts().layout(&spec);
            let loaded = Module::generate_kv(&spec, layout.max_ctx, layout.kv_planes, &gpu.target()).unwrap();
            let arch = arch_name(gpu.compute_capability, loaded.arch_features);
            assert_eq!(written[0], expected_key(&loaded, &arch), "{dir} on {}", gpu.name);
            assert_eq!(written[0], prebuilt_key_for(&loaded, gpu.compute_capability), "{dir} on {}", gpu.name);
        }
    }
}

#[test]
fn prebuilt_keys_equal_the_keys_a_native_load_computes() {
    let spec = spec_for("tiny-qwen3.5");
    let gpu = Gpu::parse("rtx-pro-6000").unwrap();
    let written = keys(&specrt::engine::native_modules(&spec, Some(512), None, &gpu.target()).unwrap(), &gpu);
    let layout = Layout::contiguous(512, 1);
    let loaded = Module::generate_kv(&spec, layout.max_ctx, layout.kv_planes, &gpu.target()).unwrap();
    assert_eq!(written, vec![prebuilt_key_for(&loaded, gpu.compute_capability)]);
    let serving = keys(&serving_modules(&spec, &opts(), &gpu.target()).unwrap(), &gpu);
    assert_ne!(written, serving, "native loads two KV planes, serving one");
}

#[test]
fn every_gpu_gets_its_own_key() {
    let spec = spec_for("tiny-qwen3.5");
    let all: Vec<(String, String)> = GPUS.iter().map(|g| (g.name.to_string(), keys(&serving_modules(&spec, &opts(), &g.target()).unwrap(), g).remove(0))).collect();
    for (i, a) in all.iter().enumerate() {
        for b in &all[i + 1..] {
            assert_ne!(a.1, b.1, "{} and {}", a.0, b.0);
        }
    }
}

#[test]
fn arch_specific_modules_use_the_a_variant_on_blackwell_only() {
    let real = Spec::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.8-27b-nvfp4.toml")).unwrap();
    let gpu = Gpu::parse("rtx-pro-6000").unwrap();
    let m = Module::generate_kv(&real, 8192, 1, &gpu.target()).unwrap();
    assert!(m.arch_features);
    assert_eq!(arch_name(gpu.compute_capability, m.arch_features), "compute_120a");
    assert_eq!(arch_name((12, 1), true), "compute_121a");
    assert_eq!(arch_name((9, 0), true), "compute_90");
    assert_eq!(arch_name((8, 9), false), "compute_89");
}

#[test]
fn gpus_parse_by_name_or_by_shape() {
    assert_eq!(Gpu::parse("h100-sxm").unwrap().compute_capability, (9, 0));
    let custom = Gpu::parse("sm_121:48:101376").unwrap();
    assert_eq!((custom.compute_capability, custom.sms, custom.smem), ((12, 1), 48, 101_376));
    assert!(Gpu::parse("sm_80").is_err());
    assert!(Gpu::parse("b200").is_err());
    for g in GPUS {
        let cc = g.compute_capability.0 * 10 + g.compute_capability.1;
        assert!([80, 89, 90, 120].contains(&cc), "{} is sm_{cc}", g.name);
    }
}
