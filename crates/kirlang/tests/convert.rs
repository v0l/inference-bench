use kirlang::convert::{convert, to_toml};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn tomls() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for dir in ["specrt/specs", "specrt/graphs", "kir/kernels"] {
        for e in std::fs::read_dir(root().join(dir)).unwrap().flatten() {
            if e.path().extension().is_some_and(|x| x == "toml") {
                out.push(e.path());
            }
        }
    }
    out.sort();
    out
}

#[test]
fn every_toml_converts_and_loads_back_equal() {
    let files = tomls();
    assert!(files.len() > 250, "{}", files.len());
    for path in files {
        let text = std::fs::read_to_string(&path).unwrap();
        let kir = convert(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let back: toml::Table = toml::from_str(&to_toml(&kir).unwrap()).unwrap();
        let want: toml::Table = toml::from_str(&text).unwrap();
        assert_eq!(back.get("name"), want.get("name"), "{}", path.display());
        let want_kind = want.get("kind");
        assert_eq!(back.get("kind").or(want_kind.filter(|k| k.as_str() == Some("spec"))), want_kind, "{}", path.display());
        let mut a = back.clone();
        let mut b = want.clone();
        a.remove("kind");
        b.remove("kind");
        assert_eq!(a, b, "{}", path.display());
    }
}

#[test]
fn conversion_is_stable() {
    for path in tomls() {
        let text = std::fs::read_to_string(&path).unwrap();
        let once = convert(&text).unwrap();
        let again = convert(&to_toml(&once).unwrap()).unwrap();
        assert_eq!(once, again, "{}", path.display());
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
fn errors_carry_a_position() {
    let e = to_toml("family x {\n    a = ;\n}\n").unwrap_err();
    assert!(e.starts_with("2:9: expected a value"), "{e}");
    let e = to_toml("family x {\n    a = 1;\n    a = 2;\n}\n").unwrap_err();
    assert!(e.contains("\"a\" is defined twice"), "{e}");
}
