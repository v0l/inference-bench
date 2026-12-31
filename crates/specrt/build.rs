use std::path::PathBuf;

fn main() {
    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("specs");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut names: Vec<String> =
        std::fs::read_dir(&dir).map(|entries| entries.flatten().filter_map(|e| e.file_name().into_string().ok()).filter(|n| n.ends_with(".kir")).collect()).unwrap_or_default();
    names.sort();
    let mut table = String::from("&[\n");
    for name in &names {
        let path = dir.join(name);
        println!("cargo:rerun-if-changed={}", path.display());
        let src = std::fs::read_to_string(&path).unwrap();
        kirlang::convert::to_toml(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        table.push_str(&format!("    ({name:?}, include_str!({:?})),\n", path.display().to_string()));
    }
    table.push_str("]\n");
    std::fs::write(out.join("embedded_specs.rs"), table).unwrap();
    let dir = dir.with_file_name("hotlists");
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut lists: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "hotlist")).collect();
    lists.sort();
    let rows: String = lists.iter().map(|p| format!("    ({:?}, include_str!({:?})),\n", p.file_stem().unwrap().to_str().unwrap(), p.display().to_string())).collect();
    std::fs::write(out.join("embedded_hotlists.rs"), format!("&[\n{rows}]\n")).unwrap();
    let commit = std::process::Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    println!("cargo:rustc-env=SPECRT_ENGINE_COMMIT={commit}");
    println!("cargo:rerun-if-changed=../../.git/HEAD");
}
