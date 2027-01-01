use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const ROOTS: [&str; 2] = ["suite.rs", "gpu.rs"];

fn crates() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.join("tests").is_dir()).collect()
}

fn rust_files(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.ends_with(".rs")).collect()
}

fn unlisted(files: &[String], roots: &str) -> Vec<String> {
    let listed: BTreeSet<&str> = roots.lines().filter_map(|l| l.trim().strip_prefix("mod ")?.strip_suffix(';')).collect();
    files.iter().filter(|f| !ROOTS.contains(&f.as_str()) && *f != "mod.rs" && !listed.contains(f.trim_end_matches(".rs"))).cloned().collect()
}

#[test]
fn every_test_file_belongs_to_a_suite_binary() {
    let mut bad = Vec::new();
    for c in crates() {
        let tests = c.join("tests");
        let files = rust_files(&tests);
        let name = c.file_name().unwrap().to_string_lossy().into_owned();
        if !std::fs::read_to_string(c.join("Cargo.toml")).unwrap().contains("autotests = false") {
            if files.len() > 2 {
                bad.push(format!("{name}: {} test binaries, give it one tests/suite.rs", files.len()));
            }
            continue;
        }
        let roots: String = ROOTS.iter().filter_map(|r| std::fs::read_to_string(tests.join(r)).ok()).collect();
        bad.extend(unlisted(&files, &roots).into_iter().map(|f| format!("{name}/tests/{f} is in no suite, so it never runs")));
        if let Ok(cpu) = std::fs::read_to_string(tests.join("cpu/mod.rs")) {
            bad.extend(unlisted(&rust_files(&tests.join("cpu")), &cpu).into_iter().map(|f| format!("{name}/tests/cpu/{f} is in no suite, so it never runs")));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn every_path_a_build_script_watches_exists() {
    let mut missing = Vec::new();
    for c in crates() {
        let Ok(text) = std::fs::read_to_string(c.join("build.rs")) else { continue };
        let watched = text.split("rerun-if-changed=").skip(1).filter_map(|t| t.split('"').next()).filter(|p| !p.contains('{'));
        missing.extend(watched.map(|p| c.join(p)).filter(|p| !p.exists()));
    }
    assert!(missing.is_empty(), "cargo reruns a build script on every call while a watched path is missing: {missing:?}");
}

#[test]
fn a_file_missing_from_the_root_is_reported() {
    let files = ["suite.rs", "a.rs", "b.rs"].map(String::from);
    assert_eq!(unlisted(&files, "mod a;\n"), ["b.rs"]);
}
