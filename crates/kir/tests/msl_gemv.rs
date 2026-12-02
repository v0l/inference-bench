use kir::gemm::{Epilogue, WeightFormat};
use kir::gemv::{Gemv, GemvKernel};
use kir::heavy::{self, Family, Heavy, Problem, Slot};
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

fn kernel(name: &str, op: Gemv) -> GemvKernel {
    GemvKernel::new(&apple7(), name, op).unwrap()
}

fn linear(decoder: &str, bias: bool, residual: bool) -> Gemv {
    Gemv::Linear { decoder: decoder.into(), n: 4096, k: 4096, bias, residual }
}

fn bare(name: &str, family: Family, n: usize, k: usize, epi: Epilogue, bias: bool) -> Heavy {
    let mut h = Heavy::new(name, family, Problem { n, k, act: Activation::Silu }, None);
    h.epilogue = heavy::epilogue(epi, bias, n).unwrap();
    h
}

#[test]
fn bf16_gemv_goldens() {
    golden("msl_gemv/linear_bf16.metal", &kernel("linear_bf16", linear("DecBf16", false, false)).emit().unwrap());
    golden("msl_gemv/linear_bf16_bias_residual.metal", &kernel("linear_bf16_bias_residual", linear("DecBf16", true, true)).emit().unwrap());
}

#[test]
fn ggml_gemv_goldens() {
    golden("msl_gemv/linear_ggml.metal", &kernel("linear_ggml", linear("DecGgml", false, false)).emit().unwrap());
}

#[test]
fn the_source_does_not_depend_on_the_shape() {
    for decoder in ["DecBf16", "DecGgml"] {
        let a = kernel("g", Gemv::Linear { decoder: decoder.into(), n: 4096, k: 4096, bias: false, residual: false }).emit().unwrap();
        let b = kernel("g", Gemv::Linear { decoder: decoder.into(), n: 1000, k: 3584, bias: false, residual: false }).emit().unwrap();
        assert_eq!(a, b);
        assert!(a.contains("[[function_constant(0)]]") && a.contains("[[function_constant(1)]]"));
    }
}

#[test]
fn geometry_is_a_formula_over_the_target() {
    let k = kernel("g", linear("DecBf16", false, false)).msl().unwrap();
    assert_eq!(k.threads, 4 * 32);
    assert_eq!(k.rows_per_threadgroup, 4);
    assert_eq!(k.buffers.iter().map(|b| b.name).collect::<Vec<_>>(), ["w", "x", "out"]);
    let g = kernel("g", linear("DecGgml", true, false)).msl().unwrap();
    assert_eq!(g.rows_per_threadgroup, 8);
    assert_eq!(g.buffers.iter().map(|b| b.name).collect::<Vec<_>>(), ["w", "rows", "bias", "x", "out"]);
}

#[test]
fn unsupported_decoders_are_refused_by_name() {
    let err = GemvKernel::new(&apple7(), "q", linear("DecFp8", false, false)).unwrap_err();
    assert_eq!(err, "q: gemv has no Msl lowering");
}

#[test]
fn the_norm_prologue_and_act_epilogue_come_from_heavy() {
    let t = apple7();
    for (wf, tag) in [(WeightFormat::Bf16, "bf16"), (WeightFormat::Ggml, "ggml")] {
        let norm = bare(&format!("norm_{tag}"), Family::Gemv { wf }, 4096, 4096, Epilogue::Store, false).attach(&t, "prologue_attach", Slot::Prologue, heavy::norm_prologue()).unwrap();
        let k = norm.compile_gemv(&t, "test").unwrap();
        assert!(matches!(k.op, Gemv::Norm { .. }));
        golden(&format!("msl_gemv/norm_{tag}.metal"), &k.emit().unwrap());
        let act = heavy::epilogue_into(Epilogue::Act, false, 2 * 4096, heavy::OUT).unwrap();
        let gu = bare(&format!("gate_up_{tag}"), Family::Gemv { wf }, 2 * 4096, 4096, Epilogue::Store, false)
            .attach(&t, "prologue_attach", Slot::Prologue, heavy::norm_prologue())
            .unwrap()
            .attach(&t, "epilogue_attach", Slot::Epilogue, act)
            .unwrap();
        let k = gu.compile_gemv(&t, "test").unwrap();
        assert!(matches!(k.op, Gemv::GateUpAct { .. }));
        golden(&format!("msl_gemv/gate_up_act_{tag}.metal"), &k.emit().unwrap());
    }
}

#[test]
fn the_ggml_family_lowers_to_msl_through_heavy() {
    let t = apple7();
    for (epi, bias, tag) in [(Epilogue::Store, false, "store"), (Epilogue::Residual, true, "residual_bias")] {
        let h = bare(&format!("ggml_{tag}"), Family::GgmlGemv { split: false }, 4096, 4096, epi, bias);
        let k = h.compile_gemv(&t, "test").unwrap();
        assert!(matches!(k.op, Gemv::Linear { .. }));
        golden(&format!("msl_gemv/ggml_family_{tag}.metal"), &k.emit().unwrap());
    }
}

#[test]
fn cuda_lowering_of_the_same_heavy_is_unchanged() {
    let cuda = Target::sm_120();
    let h = bare("g", Family::Gemv { wf: WeightFormat::Bf16 }, 4096, 4096, Epilogue::Store, false);
    assert!(h.lower_gemv(&cuda).unwrap().emit().unwrap().contains("linear_w<DecBf16"));
}

#[test]
fn a_prologue_that_does_not_fit_threadgroup_memory_is_refused() {
    let t = Target { smem_limit: 1024, ..apple7() };
    let err = bare("big", Family::Gemv { wf: WeightFormat::Bf16 }, 4096, 4096, Epilogue::Store, false).attach(&t, "prologue_attach", Slot::Prologue, heavy::norm_prologue()).unwrap_err();
    assert!(err.to_string().contains("shared memory"), "{err}");
}
