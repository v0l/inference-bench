use kirlang::convert::{convert, to_toml};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn modules() -> Vec<(PathBuf, String)> {
    let mut out = Vec::new();
    for dir in ["specrt/specs", "specrt/graphs", "kir/kernels"] {
        for e in std::fs::read_dir(root().join(dir)).unwrap().flatten() {
            let p = e.path();
            if p.extension().is_some_and(|x| x == "kir") {
                let text = std::fs::read_to_string(&p).unwrap();
                if !kir::module::is_native_kernel(&text) {
                    out.push((p, text));
                }
            }
        }
    }
    out.sort();
    out
}

#[test]
fn every_module_file_loads_and_prints_back_to_itself() {
    let files = modules();
    assert!(files.len() > 100, "{}", files.len());
    for (path, text) in files {
        let toml = to_toml(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let table: toml::Table = toml::from_str(&toml).unwrap();
        assert!(table.contains_key("name"), "{}", path.display());
        let back = convert(&toml).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let text = kirlang::convert::split(&text).map_or(text.as_str(), |s| s.1);
        assert_eq!(back, text, "{}", path.display());
    }
}

#[test]
fn strings_with_quotes_and_escapes_survive() {
    let toml = "name = \"x\"\nnote = \"a \\\"b\\\" \\\\ c\\nd\"\n[t]\n\"w.k\" = [1, 2.5, true]\n";
    let kir = convert(toml).unwrap();
    let back: toml::Table = toml::from_str(&to_toml(&kir).unwrap()).unwrap();
    assert_eq!(back, toml::from_str::<toml::Table>(toml).unwrap());
}

#[test]
fn a_toml_file_converts_to_a_module_and_a_kernel_file_is_left_alone() {
    let kir = convert("name = \"m\"\nkind = \"family\"\n[match]\nmodel_types = [\"a\"]\n").unwrap();
    assert!(kir.starts_with("family m {"), "{kir}");
    let text = std::fs::read_to_string(root().join("kirlang/tests/kernels/swiglu.kir")).unwrap();
    assert!(kirlang::convert::normalize(&text).unwrap().contains("family = \"compose\""));
}

#[test]
fn errors_carry_a_position() {
    let e = to_toml("family x {\n    a = ;\n}\n").unwrap_err();
    assert!(e.starts_with("2:9: expected a value"), "{e}");
    let e = to_toml("family x {\n    a = 1;\n    a = 2;\n}\n").unwrap_err();
    assert!(e.contains("\"a\" is defined twice"), "{e}");
}
