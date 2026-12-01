use kirlang::cli::{check, emit_file, shape, target};

fn src(name: &str) -> String {
    std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/kernels").join(name)).unwrap()
}

#[test]
fn check_names_the_kernels_of_a_good_file() {
    assert_eq!(check("swiglu.kir", &src("swiglu.kir")).unwrap(), "swiglu.kir: 1 kernel(s) ok: swiglu\n");
}

#[test]
fn check_prefixes_errors_with_the_file() {
    let e = check("bad.kir", "kernel k over n per group threads 32 {\n  let v = $;\n}").unwrap_err();
    assert_eq!(e, "bad.kir:2:11: unexpected character '$'");
}

#[test]
fn emit_prints_cuda_wgsl_and_hip() {
    let sets = ["inter=3072".to_string(), "mlp_act=silu".to_string()];
    let cuda = emit_file("swiglu.kir", &src("swiglu.kir"), "sm_120", &sets).unwrap();
    assert!(cuda.contains("extern \"C\"") && cuda.contains("swiglu("), "{cuda}");
    let wgsl = emit_file("swiglu.kir", &src("swiglu.kir"), "wgsl", &sets).unwrap();
    assert!(wgsl.contains("@compute"), "{wgsl}");
    let hip = emit_file("swiglu.kir", &src("swiglu.kir"), "gfx1152", &sets).unwrap();
    assert!(hip.contains("swiglu("), "{hip}");
}

#[test]
fn emit_names_a_missing_symbol_or_a_bad_target() {
    let e = emit_file("swiglu.kir", &src("swiglu.kir"), "sm_120", &[]).unwrap_err();
    assert!(e.starts_with("swiglu.kir:1:1:") && e.contains("inter"), "{e}");
    assert!(target("sm_9000").unwrap_err().contains("unknown target"));
    assert_eq!(target("apple7").unwrap().language, kir::Language::Msl);
    let e = emit_file("swiglu.kir", &src("swiglu.kir"), "apple10", &["inter=3072".to_string(), "mlp_act=silu".to_string()]).unwrap_err();
    assert!(e.contains("no MSL lowering") || e.contains("no Metal emitter"), "{e}");
    assert!(shape(&["novalue".to_string()]).is_err());
}
