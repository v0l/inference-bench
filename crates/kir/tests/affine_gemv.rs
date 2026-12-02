use kir::dequant::{Affine, Pack};
use kir::gemm::{Epilogue, WeightFormat};
use kir::gemv::{Gemv, GemvKernel};
use kir::heavy::{self, Family, Heavy, Problem, Slot};
use kir::{Activation, Scalar, Target};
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

fn bare(name: &str, a: Affine, n: usize, k: usize, epi: Epilogue, bias: bool) -> Heavy {
    let mut h = Heavy::new(name, Family::Gemv { wf: WeightFormat::Affine(a) }, Problem { n, k, act: Activation::Silu }, None);
    h.epilogue = heavy::epilogue(epi, bias, n).unwrap();
    h
}

fn mlx4() -> Affine {
    Affine::mlx(4, 64, Scalar::F16)
}

fn linear(a: Affine, n: usize, k: usize) -> Gemv {
    Gemv::Linear { decoder: WeightFormat::Affine(a).decoder_text(), n, k, bias: false, residual: false }
}

#[test]
fn the_decoder_name_round_trips_every_description() {
    for bits in [2u8, 3, 4, 5, 6, 8] {
        for group in [32u16, 64, 128] {
            for scale in [Scalar::F32, Scalar::Bf16, Scalar::F16] {
                let a = Affine::mlx(bits, group, scale);
                assert_eq!(WeightFormat::from_decoder(&WeightFormat::Affine(a).decoder_text()), Some(WeightFormat::Affine(a)));
            }
        }
    }
    assert_eq!(Affine::from_name("DecAffine_b4_g64_f16_bias_xyz"), None);
    assert_eq!(Affine::from_name("DecBf16"), None);
}

#[test]
fn heavy_lowers_an_affine_gemv_on_cuda_and_msl() {
    let cuda = Target::sm_120();
    let h = bare("aff", mlx4(), 4096, 4096, Epilogue::Store, false);
    let k = h.lower_gemv(&cuda).unwrap();
    assert!(matches!(&k.op, Gemv::Linear { decoder, .. } if decoder == "DecAffine_b4_g64_f16_bias_lsb"));
    assert!(k.emit().unwrap().contains("linear_w<DecAffine_b4_g64_f16_bias_lsb, 4096, 4096"));
    let msl = h.lower_gemv(&apple7()).unwrap();
    golden("affine_gemv/linear_b4_g64_f16.cu", &kir::gemv::emit_gemvs(std::slice::from_ref(&k)).unwrap().into_string());
    golden("affine_gemv/linear_b4_g64_f16.metal", &msl.emit().unwrap());
}

#[test]
fn the_mac_fixture_kernels_are_goldens() {
    for (bits, group) in [(3u8, 32u16), (3, 64), (4, 32), (4, 64), (6, 32), (6, 64)] {
        let k = GemvKernel::new(&apple7(), &format!("affine_b{bits}_g{group}"), linear(Affine::mlx(bits, group, Scalar::F16), 24, 128)).unwrap();
        golden(&format!("affine_gemv/tiny_b{bits}_g{group}.metal"), &k.emit().unwrap());
    }
}

#[test]
fn the_norm_prologue_folds_into_an_affine_gemv_on_both_targets() {
    for t in [Target::sm_120(), apple7()] {
        let h = bare("aff_norm", Affine::mlx(3, 32, Scalar::Bf16), 4096, 4096, Epilogue::Store, false).attach(&t, "prologue_attach", Slot::Prologue, heavy::norm_prologue()).unwrap();
        let k = h.compile_gemv(&t, "test").unwrap();
        assert!(matches!(k.op, Gemv::Norm { .. }));
        k.emit().unwrap();
    }
}

#[test]
fn msl_factors_the_bias_out_of_the_group_dot() {
    let k = GemvKernel::new(&apple7(), "aff", linear(mlx4(), 64, 128)).unwrap();
    assert!(k.emit().unwrap().contains("aff_scale(s, prow + g) * qx + aff_scale(s, prow + K / AFF_GROUP + g) * xs"));
    assert_eq!(k.msl().unwrap().buffers.iter().map(|b| b.name).collect::<Vec<_>>(), ["w", "s", "x", "out"]);
}

#[test]
fn msl_spells_the_awq_nibble_order() {
    let awq = Affine { order: Pack::Awq, ..mlx4() };
    let k = GemvKernel::new(&apple7(), "aff", linear(awq, 64, 128)).unwrap();
    assert!(k.emit().unwrap().contains("(j & 7u) >> 1u"));
}

#[test]
fn a_k_that_is_not_a_multiple_of_the_group_is_refused_with_the_number() {
    for t in [Target::sm_120(), apple7()] {
        let err = GemvKernel::new(&t, "aff", linear(mlx4(), 64, 96)).unwrap_err();
        assert!(err.contains("k 96"), "{err}");
    }
}
