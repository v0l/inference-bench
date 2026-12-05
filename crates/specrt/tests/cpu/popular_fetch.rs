use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn wipe(dir: &Path) {
    let out = Command::new("python3")
        .arg("-c")
        .arg("import sys; sys.path.insert(0, 'crates/specrt/scripts'); import popular_fetch; popular_fetch.wipe_fixtures(sys.argv[1])")
        .arg(dir)
        .current_dir(root())
        .output()
        .expect("python3 runs");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn wiping_the_fixture_dir_removes_nested_directories_and_keeps_top_level_files() {
    let tmp = std::env::temp_dir().join(format!("popular-wipe-{}", std::process::id()));
    std::fs::remove_dir_all(&tmp).ok();
    let flux = tmp.join("black-forest-labs__FLUX.2-klein-4B");
    std::fs::create_dir_all(flux.join("text_encoder")).unwrap();
    std::fs::write(flux.join("text_encoder/config.json"), "{}").unwrap();
    std::fs::write(flux.join("model_index.json"), "{}").unwrap();
    let plain = tmp.join("Qwen__Qwen4-35B-A3B");
    std::fs::create_dir_all(&plain).unwrap();
    std::fs::write(plain.join("config.json"), "{}").unwrap();
    std::fs::write(tmp.join("manifest.json"), "{}").unwrap();
    std::fs::write(tmp.join("labs.toml"), "").unwrap();
    wipe(&tmp);
    assert!(!flux.exists(), "the pipeline dir with nested dirs is wiped");
    assert!(!plain.exists(), "the plain dir is wiped");
    assert!(tmp.join("manifest.json").exists(), "top level files stay");
    assert!(tmp.join("labs.toml").exists(), "top level files stay");
    std::fs::remove_dir_all(&tmp).unwrap();
}
