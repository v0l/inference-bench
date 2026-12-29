#[allow(dead_code)]
#[path = "cpu/compile_plan.rs"]
mod compile_plan;

#[test]
#[ignore = "needs NVRTC"]
fn every_scan_module_compiles_with_every_kv_dtype() {
    let target = kir::Target::sm_120();
    let mut compiled = 0;
    let mut bad = Vec::new();
    for (name, base) in compile_plan::all_specs() {
        for (kv, planes) in [(specrt::spec::KvDtype::F16, 1), (specrt::spec::KvDtype::F16, 2), (specrt::spec::KvDtype::Fp8, 1)] {
            let mut spec = base.clone();
            spec.runtime.kv_dtype = kv;
            let Ok(kernels) = specrt::codegen::described_kernels(&spec, planes, 256, &target) else { continue };
            if !kernels.iter().flatten().any(|k| matches!(k.body, kir::Body::Scan(_))) {
                continue;
            }
            let module = specrt::codegen::Module::generate_kv(&spec, 256, planes, &target).unwrap();
            let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_120"), options: vec!["--std=c++17".to_string()], ..Default::default() };
            if let Err(e) = cudarc::nvrtc::compile_ptx_with_opts(module.source.as_str(), opts) {
                let text = format!("{e:?}");
                let first = text.find("error").map_or(text.as_str(), |i| &text[i..]);
                bad.push(format!("{name} {kv:?} planes {planes}: {}", first.chars().take(160).collect::<String>()));
            }
            compiled += 1;
        }
    }
    assert!(bad.is_empty(), "{} of {compiled} modules do not compile\n{}", bad.len(), bad.join("\n"));
    assert!(compiled > 0);
}
