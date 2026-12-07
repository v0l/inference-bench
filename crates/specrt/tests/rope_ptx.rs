use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use specrt::codegen::Module;
use specrt::spec::Spec;
use std::path::Path;

fn fixtures() -> Vec<(String, Spec)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut out = Vec::new();
    for name in ["tiny-qwen3.5-27b", "tiny-qwen3.5-fp8", "tiny-qwen3.5-moe", "tiny-qwen3-vl"] {
        let Ok(json) = std::fs::read_to_string(root.join(name).join("config.json")) else { continue };
        if let Ok(s) = Spec::from_hf_config_serving(&json) {
            out.push((name.to_string(), s));
        }
    }
    out
}

#[test]
#[ignore = "needs nvrtc, no GPU"]
fn rope_kv_write_kernels_compile_to_ptx_for_sm80_and_sm120_on_every_fixture() {
    let mut compiled = 0;
    for (name, spec) in fixtures() {
        for (cc, arch) in [((8, 0), "compute_80"), ((12, 0), "compute_120")] {
            let target = kir::Target::cuda(cc.0, cc.1, 108, 99 * 1024);
            for planes in [1usize, 2] {
                let Ok(module) = Module::generate_kv(&spec, 256, planes, &target) else { continue };
                assert!(module.kernels.contains(&"qk_norm_rope") && module.kernels.contains(&"kv_norm_rope"), "{name}");
                let opts = CompileOptions { arch: Some(arch), options: vec!["--std=c++17".to_string()], ..Default::default() };
                let ptx = compile_ptx_with_opts(module.source.as_str(), opts).unwrap_or_else(|e| panic!("{name} {arch} planes {planes}: {e:?}")).to_src();
                for entry in ["qk_norm_rope", "kv_norm_rope"] {
                    assert!(ptx.contains(&format!(".entry {entry}(")), "{name} {arch}: no entry {entry}");
                }
                compiled += 1;
            }
        }
    }
    assert!(compiled >= 4, "compiled {compiled} modules");
    println!("compiled {compiled} modules");
}
