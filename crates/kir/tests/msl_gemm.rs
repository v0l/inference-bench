use kir::gemm::{Epilogue, GemmShape, KernelInstance, Kind, Mainloop, Tile, WeightFormat};
use kir::heavy::{Family, Heavy, Problem};
use kir::{Activation, Target};
use std::path::PathBuf;

fn golden(name: &str, actual: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden").join(name);
    if std::env::var_os("KIR_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, actual).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("missing golden {name}, run with KIR_BLESS=1"));
    assert_eq!(actual, want, "golden {name} differs");
}

fn apple7() -> Target {
    Target::named("apple7").unwrap()
}

fn heavy(name: &str, wf: WeightFormat, n: usize, k: usize, epi: Epilogue, bias: bool) -> Heavy {
    let mut h = Heavy::new(name, Family::Tile { wf, split: false, token_major: false }, Problem { n, k, act: Activation::Silu }, None);
    h.epilogue = kir::heavy::epilogue(epi, bias, n).unwrap();
    h
}

#[test]
fn simdgroup_gemm_goldens() {
    let t = apple7();
    for (wf, tag) in [(WeightFormat::Bf16, "bf16"), (WeightFormat::Ggml, "ggml")] {
        for (epi, bias, e) in [(Epilogue::Store, false, "store"), (Epilogue::Residual, true, "residual_bias"), (Epilogue::Act, false, "act")] {
            let k = heavy(&format!("gemm_{tag}_{e}"), wf, 4096, 4096, epi, bias).compile(&t, "test").unwrap();
            golden(&format!("msl_gemm/{tag}_{e}.metal"), &kir::msl_gemm::emit(&k).unwrap().source);
        }
    }
}

#[test]
fn the_neural_accel_mainloop_is_matmul2d_on_family_10_only() {
    let t = Target::named("apple10").unwrap();
    for (epi, bias, e) in [(Epilogue::Store, false, "store"), (Epilogue::Residual, true, "residual_bias"), (Epilogue::Act, false, "act")] {
        let k = heavy(&format!("gemm_bf16_{e}"), WeightFormat::Bf16, 4096, 4096, epi, bias).compile(&t, "test").unwrap();
        assert!(k.needs().contains(&kir::Feature::NeuralAccel));
        let src = kir::msl_gemm::emit(&k).unwrap().source;
        assert!(src.contains("matmul2d<desc") && !src.contains("simdgroup_multiply_accumulate"));
        golden(&format!("msl_gemm/neural_bf16_{e}.metal"), &src);
    }
    let k = heavy("g", WeightFormat::Ggml, 4096, 4096, Epilogue::Store, false).compile(&t, "test").unwrap();
    golden("msl_gemm/neural_ggml_store.metal", &kir::msl_gemm::emit(&k).unwrap().source);
    let old = heavy("g", WeightFormat::Bf16, 4096, 4096, Epilogue::Store, false).compile(&apple7(), "test").unwrap();
    assert!(!old.needs().contains(&kir::Feature::NeuralAccel));
    assert!(!kir::msl_gemm::emit(&old).unwrap().source.contains("matmul2d"));
}

#[test]
fn the_tile_is_a_formula_over_the_target_smem() {
    let k = heavy("g", WeightFormat::Bf16, 4096, 4096, Epilogue::Store, false).compile(&apple7(), "test").unwrap();
    let Kind::Tile { main: Mainloop::Simdgroup { tile, half }, .. } = k.kind else { panic!("simdgroup mainloop") };
    assert!(half);
    assert_eq!((tile.bm, tile.bn), (64, 64));
    assert_eq!(k.threads, 128);
    let small = Target { smem_limit: 12 * 1024, ..apple7() };
    let k = heavy("g", WeightFormat::Bf16, 4096, 4096, Epilogue::Store, false).compile(&small, "test").unwrap();
    let Kind::Tile { main: Mainloop::Simdgroup { tile, .. }, .. } = k.kind else { panic!("simdgroup mainloop") };
    assert_eq!((tile.bm, tile.bn), (64, 32));
}

#[test]
fn the_simdgroup_mainloop_is_refused_where_it_cannot_run() {
    let shape = GemmShape::new(4096, 4096, Epilogue::Store, false);
    let err = KernelInstance::gemm(&Target::sm_120(), "g", shape, WeightFormat::Bf16, Tile::SMALL, false, false);
    assert!(err.is_ok());
    let err = KernelInstance::gemm(&apple7(), "g", shape, WeightFormat::Fp4, Tile::SMALL, false, false).unwrap_err();
    assert!(err.to_string().contains("no nvfp4 decoder"), "{err}");
    let err = KernelInstance::gemm(&apple7(), "g", GemmShape::new(4096, 100, Epilogue::Store, false), WeightFormat::Bf16, Tile::SMALL, false, false).unwrap_err();
    assert!(err.to_string().contains("multiple of 32"), "{err}");
}

#[test]
fn the_source_does_not_depend_on_the_shape() {
    let t = apple7();
    let a = kir::msl_gemm::emit(&heavy("g", WeightFormat::Bf16, 4096, 4096, Epilogue::Store, false).compile(&t, "t").unwrap()).unwrap().source;
    let b = kir::msl_gemm::emit(&heavy("g", WeightFormat::Bf16, 1000, 3584, Epilogue::Store, false).compile(&t, "t").unwrap()).unwrap().source;
    assert_eq!(a, b);
}
