use kir::gemv::{Gemv, GemvKernel};
use kir::Target;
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

#[test]
fn bf16_gemv_goldens() {
    golden("msl_gemv/linear_bf16.metal", &kernel("linear_bf16", linear("DecBf16", false, false)).emit().unwrap());
    golden("msl_gemv/linear_bf16_bias_residual.metal", &kernel("linear_bf16_bias_residual", linear("DecBf16", true, true)).emit().unwrap());
}

#[test]
fn the_source_does_not_depend_on_the_shape() {
    let a = kernel("g", Gemv::Linear { decoder: "DecBf16".into(), n: 4096, k: 4096, bias: false, residual: false }).emit().unwrap();
    let b = kernel("g", Gemv::Linear { decoder: "DecBf16".into(), n: 1000, k: 3584, bias: false, residual: false }).emit().unwrap();
    assert_eq!(a, b);
    assert!(a.contains("[[function_constant(0)]]") && a.contains("[[function_constant(1)]]"));
}

#[test]
fn geometry_is_a_formula_over_the_target() {
    let k = kernel("g", linear("DecBf16", false, false)).msl().unwrap();
    assert_eq!(k.threads, 4 * 32);
    assert_eq!(k.rows_per_threadgroup, 4);
    assert_eq!(k.buffers.iter().map(|b| b.name).collect::<Vec<_>>(), ["w", "x", "out"]);
}

#[test]
fn unsupported_decoders_are_refused_by_name() {
    let err = GemvKernel::new(&apple7(), "q", linear("DecFp8", false, false)).unwrap_err();
    assert_eq!(err, "q: gemv has no Msl lowering");
}
