use kirlang::link::{Linked, beside, link};

const LINEAR: &str =
    "import \"act.kir\";\n\nkernel linear over t < dim(x, 0) per nest threads 256 {\n    param x: f32 activation read;\n    param y: f32 activation write;\n    y[t] = swoosh(x[t]);\n}\n";
const ACT: &str = "fn swoosh(v) = max(v, 0);\n";
const MODEL: &str = "import \"../kernels/linear.kir\";\nimport \"../kernels/act.kir\";\n\nkernel mine over t < dim(x, 0) per nest threads 256 {\n    param x: f32 activation read;\n    param y: f32 activation write;\n    y[t] = swoosh(x[t]) + 1;\n}\n";

fn with(files: &[(&str, &str)]) -> Result<Linked, String> {
    link(files[0].0, &|p| files.iter().find(|f| f.0 == p).map(|f| f.1.to_string()))
}

#[test]
fn an_import_is_relative_to_its_file_and_a_shared_file_loads_once() {
    let l = with(&[("models/m.kir", MODEL), ("kernels/linear.kir", LINEAR), ("kernels/act.kir", ACT)]).unwrap();
    assert_eq!(l.module.kernels.iter().map(|k| k.name.text.as_str()).collect::<Vec<_>>(), ["linear", "mine"]);
    assert_eq!(l.sources.iter().map(|s| s.0.as_str()).collect::<Vec<_>>(), ["kernels/act.kir", "kernels/linear.kir", "models/m.kir"]);
    assert_eq!(beside("a/b/c.kir", "../d.kir"), "a/d.kir");
}

#[test]
fn a_bad_import_names_the_file_line_and_column() {
    let e = with(&[("models/m.kir", MODEL), ("kernels/act.kir", ACT)]).unwrap_err();
    assert!(e.starts_with("models/m.kir:1:8: there is no file kernels/linear.kir"), "{e}");
    let e = with(&[("a.kir", "import \"b.kir\";\n"), ("b.kir", "\nimport \"a.kir\";\n")]).unwrap_err();
    assert!(e.starts_with("b.kir:2:8: import cycle: a.kir -> b.kir -> a.kir"), "{e}");
    let twice = MODEL.replace("kernel mine", "kernel linear");
    let e = with(&[("models/m.kir", &twice), ("kernels/linear.kir", LINEAR), ("kernels/act.kir", ACT)]).unwrap_err();
    assert!(e.starts_with("models/m.kir:4:8: linear is already defined in kernels/linear.kir"), "{e}");
    let e = with(&[("m.kir", "fn f(v) = v;\nfn f(v) = v;\n")]).unwrap_err();
    assert!(e.starts_with("m.kir:2:4: f is already defined in m.kir"), "{e}");
    let e = with(&[("models/m.kir", MODEL), ("kernels/linear.kir", &LINEAR.replace("x[t]", "z[t]")), ("kernels/act.kir", ACT)]).unwrap_err();
    assert!(e.starts_with("kernels/linear.kir:6:19: z is not a read param"), "{e}");
}

#[test]
fn an_error_inside_an_imported_function_points_at_the_call() {
    let e = with(&[("models/m.kir", MODEL), ("kernels/linear.kir", "fn other(v) = v;\n"), ("kernels/act.kir", "fn swoosh(v) = v * lost;\n")]).unwrap_err();
    assert!(e.starts_with("models/m.kir:7:12: lost is not an axis"), "{e}");
}

#[test]
fn the_hash_changes_with_an_imported_file() {
    let hash = |act: &str| with(&[("models/m.kir", MODEL), ("kernels/linear.kir", LINEAR), ("kernels/act.kir", act)]).unwrap().hash();
    assert_eq!(hash(ACT), hash(ACT));
    assert_ne!(hash(ACT), hash("fn swoosh(v) = max(v, 1);\n"));
}

#[test]
fn an_import_may_not_leave_the_spec_root() {
    for path in ["../../x.kir", "../..", "/etc/x.kir"] {
        let text = format!("import \"{path}\";\n");
        let e = with(&[("specs/m.kir", &text), ("../x.kir", ACT), ("/etc/x.kir", ACT)]).unwrap_err();
        assert!(e.starts_with(&format!("specs/m.kir:1:8: {path} leaves the spec root")), "{e}");
    }
}

#[test]
fn kernels_of_every_shape_call_imported_functions() {
    let own = "kernel gather over width per group threads 32 {\n    param x: f32 activation read;\n    param y: f32 activation write;\n    let v = x[row * width + i];\n    y[row * width + i] = swoosh(v);\n}\n";
    let imported = format!("import \"../kernels/act.kir\";\n{own}");
    let written = own.replace("swoosh(v)", "max(v, 0)");
    let files = |p: &str| (p == "kernels/act.kir").then(|| ACT.to_string());
    let toml = kirlang::convert::to_toml_at("specs/g.kir", &imported, &files).unwrap();
    assert_eq!(toml, kirlang::convert::to_toml(&written).unwrap());
    let other = |p: &str| (p == "kernels/act.kir").then(|| "fn swoosh(v) = max(v, 1);\n".to_string());
    assert_ne!(toml, kirlang::convert::to_toml_at("specs/g.kir", &imported, &other).unwrap());
}

#[test]
fn check_and_emit_read_imports_from_disk() {
    let dir = std::env::temp_dir().join(format!("kirlang-import-{}", std::process::id()));
    for (file, text) in [("kernels/act.kir", ACT), ("kernels/linear.kir", LINEAR), ("specs/m.kir", MODEL)] {
        std::fs::create_dir_all(dir.join(file).parent().unwrap()).unwrap();
        std::fs::write(dir.join(file), text).unwrap();
    }
    let path = dir.join("specs/m.kir").display().to_string();
    assert_eq!(kirlang::cli::check(&path).unwrap(), format!("{path}: 1 kernel(s) ok: mine\n"));
    assert!(kirlang::cli::emit_file(&path, "sm_120", &[]).unwrap().contains("mine("));
    std::fs::remove_file(dir.join("kernels/act.kir")).unwrap();
    let e = kirlang::cli::check(&path).unwrap_err();
    assert!(e.contains("there is no file kernels/act.kir"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_text_without_a_file_cannot_import() {
    let e = kirlang::parse("import \"a.kir\";\n").unwrap_err().to_string();
    assert!(e.contains("1:8: this text has no file, so it cannot import a.kir"), "{e}");
}
