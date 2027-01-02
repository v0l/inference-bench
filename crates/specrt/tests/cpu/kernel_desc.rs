use specrt::kir_kernel::Registry;
use specrt::spec::{Checked, Spec, check};
use std::path::Path;

fn targets() -> Vec<kir::Target> {
    vec![kir::Target::sm_120(), kir::Target::sm_80()]
}

fn attention_shape(spec: &Spec, kv_planes: usize, max_ctx: usize) -> kir::attention::AttentionShape {
    specrt::codegen::attention_shape(spec, kv_planes, max_ctx)
}

fn families() -> [(kir::attention::Family, &'static [&'static str]); 4] {
    [
        (kir::attention::Family::SplitDecode, &["attention_split", "attention_reduce"]),
        (kir::attention::Family::FlashLegacy, &["flash_attention"]),
        (kir::attention::Family::FlashMma, &["flash_mma"]),
        (kir::attention::Family::GroupedDecode, &["batch_decode_attention", "batch_decode_combine", "decode_step_combine"]),
    ]
}

fn specs() -> Vec<Spec> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut out = Vec::new();
    for (file, _) in [("specs/qwen3-0.6b.kir", 1), ("tests/fixtures/tiny-qwen3.5-27b/config.json", 1), ("tests/fixtures/tiny-qwen3.5-fp8/config.json", 1)] {
        let mut spec = if file.ends_with(".kir") {
            Spec::load(&root.join(file)).unwrap()
        } else {
            let mut s = Spec::from_hf_config(&std::fs::read_to_string(root.join(file)).unwrap()).unwrap();
            s.name = file.rsplit('/').nth(1).unwrap().to_string();
            s
        };
        if file.contains("tiny") {
            spec.layers.count = spec.layers.pattern.len();
            spec.mtp = None;
        }
        out.push(spec.for_kv_context(8192));
    }
    out
}

#[test]
fn every_attention_kernel_equals_its_description_per_target() {
    for spec in specs() {
        let shape = attention_shape(&spec, 1, 8192);
        for t in targets() {
            for (family, names) in families() {
                for name in names {
                    let rust = kir::attention::AttentionKernel::new(&t, family, shape.clone()).unwrap();
                    let d = kir::desc::Description::attention(name).unwrap();
                    let data = d.build_attention(&t, &specrt::codegen::attention_symbols(&spec, 1, 8192)).unwrap();
                    assert_eq!(data, rust, "{name} {}", spec.name);
                    assert_eq!(data.hash(), rust.hash(), "{name} {}", spec.name);
                }
            }
        }
    }
}

#[test]
fn codegen_attention_kernels_come_from_descriptions() {
    let target = kir::Target::sm_120();
    for spec in specs() {
        for planes in [1usize, 2] {
            let want = specrt::codegen::attention_kernels(&spec, planes, 8192, &target).unwrap();
            let shape = attention_shape(&spec, planes, 8192);
            assert_eq!(want.len(), 7);
            assert_eq!(specrt::codegen::rope_kernels(&spec, planes, 8192, &target).unwrap().len(), 2);
            for k in &want {
                assert_eq!(k.shape, shape, "{} planes {planes}", k.family.block());
            }
            for f in kir::attention::Family::ALL {
                assert!(want.iter().any(|k| k.family == f), "missing {f:?}");
            }
        }
    }
}

#[test]
fn turing_target_selects_the_scalar_attention_path() {
    let turing = kir::Target::cuda(7, 5, 30, 64 * 1024);
    assert!(!turing.has(kir::Feature::Mma16816));
    for spec in specs().into_iter().filter(|s| s.attention.head_dim <= 128) {
        let kernels = specrt::codegen::attention_kernels(&spec, 1, 8192, &turing).unwrap();
        let families: Vec<_> = kernels.iter().map(|k| k.family).collect();
        assert!(!families.contains(&kir::attention::Family::FlashMma));
        assert!(!families.contains(&kir::attention::Family::GroupedDecode));
        assert!(families.contains(&kir::attention::Family::FlashLegacy));
        assert!(families.contains(&kir::attention::Family::SplitDecode));
        if spec.linear_attention.is_some() {
            continue;
        }
        let module = specrt::codegen::Module::generate_kv(&spec, 8192, 1, &turing).unwrap();
        for gone in ["flash_mma", "batch_decode_attention", "batch_decode_combine", "decode_step_combine"] {
            assert!(!module.kernels.contains(&gone), "{gone}");
        }
        assert!(module.kernels.contains(&"flash_attention"));
    }
}

#[test]
fn embedded_kernel_descriptions_parse_and_are_delivered() {
    let registry = Registry::embedded();
    assert!(registry.descriptions().count() >= 2);
    for name in ["qk_norm_rope", "kv_norm_rope"] {
        assert!(registry.get(name).is_some(), "{name}");
    }
    for (name, _) in kir::desc::ATTENTION {
        assert!(kir::desc::Description::attention(name).is_ok(), "{name}");
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("specs");
    for name in ["qk_norm_rope", "kv_norm_rope"] {
        let text = std::fs::read_to_string(dir.join(format!("{name}.kir"))).unwrap();
        assert!(matches!(check(&text), Ok(Checked::Kernel(_))), "{name}");
    }
}

#[test]
fn a_kernel_description_is_never_a_model_spec() {
    let text = kir::desc::ATTENTION[0].1;
    assert!(Spec::parse(text).is_err());
    assert!(matches!(check(text), Ok(Checked::Kernel(_))));
}

#[test]
fn a_downloaded_kernel_description_installs_into_the_registry() {
    let extra = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("specs/qk_norm_rope.kir")).unwrap();
    let registry = Registry::from_texts([extra.as_str()]).unwrap();
    assert_eq!(registry.descriptions().count(), 1);
    assert!(registry.get("qk_norm_rope").is_some());
    assert!(registry.get("kv_norm_rope").is_none());
}

#[test]
fn an_edit_to_an_imported_file_changes_the_jit_key() {
    let kernel =
        "import \"../kernels/act.kir\";\nkernel k over t < dim(x, 0) per nest threads 256 {\n    param x: f32 activation read;\n    param y: f32 activation write;\n    y[t] = swoosh(x[t]);\n}\n";
    let key = |act: &str| {
        let lookup = |p: &str| match p {
            "specs/k.kir" => Some(kernel.to_string()),
            "kernels/act.kir" => Some(act.to_string()),
            _ => None,
        };
        specrt::nest_cuda::module(&specrt::nest_program::Program::link("specs/k.kir", &lookup).unwrap()).unwrap().kir_hash
    };
    assert_eq!(key("fn swoosh(v) = max(v, 1);\n"), key("fn swoosh(v) = max(v, 1);\n"));
    assert_ne!(key("fn swoosh(v) = max(v, 1);\n"), key("fn swoosh(v) = max(v, 2);\n"));
}

#[test]
fn a_spec_file_on_disk_resolves_the_imports_beside_it() {
    let dir = std::env::temp_dir().join(format!("specrt-import-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("specs")).unwrap();
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    std::fs::write(dir.join("kernels/act.kir"), "fn swoosh(v) = max(v, 0);\n").unwrap();
    let file = dir.join("specs/mine.kir");
    std::fs::write(&file, "import \"../kernels/act.kir\";\nkernel mine over width per group threads 32 {\n    param x: f32 activation read;\n    param y: f32 activation write;\n    let v = x[row * width + i];\n    y[row * width + i] = swoosh(v);\n}\n").unwrap();
    let text = specrt::spec::read(&file).unwrap();
    assert!(matches!(check(&text), Ok(Checked::Kernel(name)) if name == "mine"));
    assert!(Registry::from_texts([text.as_str()]).unwrap().get("mine").is_some());
    std::fs::remove_dir_all(&dir).unwrap();
}
