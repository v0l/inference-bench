use specrt::codegen::Module;
use specrt::kir_ab::{self, Arg, Report, Timing, Type};
use specrt::kir_build::{self, Emit};
use specrt::{jit, spec::Spec};

fn kernel_file(name: &str) -> String {
    format!("{}/../kir/kernels/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn function<'a>(source: &'a str, name: &str) -> &'a str {
    let at = source.find(&format!(" {name}(")).unwrap_or_else(|| panic!("no {name}"));
    let start = source[..at].rfind("extern \"C\"").unwrap();
    let end = start + source[start..].find("\n}\n").unwrap();
    &source[start..end]
}

#[test]
fn kir_compile_gives_the_source_and_options_the_engine_compiles() {
    let spec = Spec::parse(include_str!("../../specs/qwen3-0.6b.kir")).unwrap();
    let engine = Module::generate(&spec, 256).unwrap();
    let sets = [format!("hidden={}", spec.dims.hidden), format!("norm_eps={}", spec.norm.eps)];
    let built = kir_build::source(&kernel_file("rmsnorm.kir"), "sm_120", &sets).unwrap();
    assert_eq!(function(&built.text, "rmsnorm"), function(&engine.source, "rmsnorm"));
    assert_eq!(built.cuda.as_ref().unwrap().as_str(), built.text);
    assert_eq!(built.options, jit::engine_options());
    assert_eq!(built.sm.as_deref(), Some("sm_120"));
    assert_eq!(built.output(Emit::Text, 1).unwrap(), built.text.as_bytes());
}

#[test]
fn kir_compile_writes_text_or_refuses_for_other_targets() {
    let sets = ["inter=3072".to_string(), "mlp_act=silu".to_string()];
    for (target, mark) in [("wgsl", "@compute"), ("apple10", "kernel void"), ("gfx1152", "swiglu(")] {
        let built = kir_build::source(&kernel_file("swiglu.kir"), target, &sets).unwrap();
        assert!(built.text.contains(mark), "{target}: {}", built.text);
        let refused = built.output(Emit::Cubin, 1).unwrap_err().to_string();
        assert!(refused.contains("swiglu.kir:1:1: there is no cubin"), "{refused}");
    }
}

#[test]
fn kir_compile_errors_name_the_file_line_and_column() {
    let dir = std::env::temp_dir().join(format!("kir-build-errors-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let error = |name: &str, text: &str| {
        let path = dir.join(name).display().to_string();
        std::fs::write(&path, text).unwrap();
        let e = kir_build::source(&path, "sm_120", &[]).unwrap_err().to_string();
        let rest = e.strip_prefix(&format!("{path}:")).unwrap_or_else(|| panic!("{e}"));
        let mut parts = rest.split(':');
        (parts.next().unwrap().parse::<u32>().unwrap(), parts.next().unwrap().parse::<u32>().unwrap())
    };
    assert_eq!(error("native.kir", "kernel k(\n    ?\n").0, 2);
    assert_eq!(error("header.kir", "kir-kernel k {\n    family = ?;\n}\n").0, 2);
    assert_eq!(error("family.kir", "kir-kernel k {\n    family = \"none\";\n    threads = 32;\n}\n"), (1, 1));
    assert!(kir_build::source(&dir.join("absent.kir").display().to_string(), "sm_120", &[]).unwrap_err().to_string().contains("absent.kir:1:1:"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn kir_compile_reads_a_file_that_opens_with_a_function() {
    let path = std::env::temp_dir().join(format!("kir-build-fn-{}.kir", std::process::id()));
    std::fs::write(&path, "fn twice(x) {\n    x * 2.0\n}\n\nkernel doubled(x: f32[n] in, y: f32[n] out)\n    needs cpu\n{\n    y[i] = twice(x[i])\n}\n").unwrap();
    let error = kir_build::source(&path.display().to_string(), "sm_120", &[]).map(|b| b.text).unwrap_or_else(|e| e.to_string());
    assert!(!error.contains("kernel description"), "{error}");
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn kir_ab_arguments_and_random_inputs() {
    assert_eq!(kir_ab::parse_arg("in:bf16:8").unwrap(), Arg::Buffer { ty: Type::Bf16, len: 8, random: Some(256), compare: false });
    assert_eq!(kir_ab::parse_arg("inout:i32:4:16").unwrap(), Arg::Buffer { ty: Type::I32, len: 4, random: Some(16), compare: true });
    assert_eq!(kir_ab::parse_arg("out:f32:2").unwrap(), Arg::Buffer { ty: Type::F32, len: 2, random: None, compare: true });
    assert_eq!(kir_ab::parse_arg("val:u32:7").unwrap(), Arg::U32(7));
    assert_eq!(kir_ab::parse_arg("val:u64:9").unwrap(), Arg::U64(9));
    let file = std::env::temp_dir().join(format!("kir-ab-arg-{}", std::process::id()));
    std::fs::write(&file, [1u8, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    let of = |ty: &str| kir_ab::parse_arg(&format!("file:{ty}:{}", file.display()));
    assert_eq!(of("i32").unwrap(), Arg::File { bytes: vec![1, 2, 3, 4, 5, 6, 7, 8] });
    std::fs::write(&file, [1u8, 2, 3]).unwrap();
    assert!(of("i32").unwrap_err().to_string().contains("not whole i32 values"));
    std::fs::remove_file(&file).unwrap();
    for bad in ["out:f32:2:3", "in:f32:0", "in:f8:1", "val:bf16:1", "in:f32", "in:u8:4:0", "x:f32:1"] {
        assert!(kir_ab::parse_arg(bad).is_err(), "{bad}");
    }
    let a = kir_ab::random_bytes(Type::F32, 64, 256, 7);
    assert_eq!(a, kir_ab::random_bytes(Type::F32, 64, 256, 7));
    assert_ne!(a, kir_ab::random_bytes(Type::F32, 64, 256, 8));
    assert!(a.chunks(4).all(|c| f32::from_le_bytes(c.try_into().unwrap()).abs() <= 1.0));
    assert!(kir_ab::random_bytes(Type::U8, 512, 4, 1).iter().all(|b| *b < 4));
}

#[test]
fn kir_ab_verdict_comes_from_the_old_against_old_spread() {
    let old = [10.0, 10.0, 10.0, 10.0, 10.0];
    let control = [9.8, 9.9, 10.0, 10.1, 10.2];
    let same = Timing::of(&old, &[10.05; 5], &control);
    let slow = Timing::of(&old, &[10.5; 5], &control);
    assert!(!same.slower(), "{same:?}");
    assert!(slow.slower(), "{slow:?}");
    let report = |timing: &Timing, differing: Vec<(usize, usize)>| Report { kernel: "k".into(), compared: 1, differing, unstable: vec![], timing: timing.clone() };
    assert_eq!(report(&same, vec![]).exit_code(), kir_ab::SAME);
    assert_eq!(report(&slow, vec![]).exit_code(), kir_ab::SLOWER);
    assert_eq!(report(&slow, vec![(1, 4)]).exit_code(), kir_ab::OUTPUTS_DIFFER);
    let text = report(&slow, vec![(1, 4)]).to_string();
    assert!(text.contains("differ in argument 1: 4 bytes") && text.contains("old/old"), "{text}");
}
