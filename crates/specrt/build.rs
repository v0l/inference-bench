use std::path::PathBuf;

fn main() {
    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("specs");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .map(|entries| {
            entries
                .flatten()
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|n| n.ends_with(".toml") || n.ends_with(".kir"))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    let compiled = out.join("kir_specs");
    std::fs::create_dir_all(&compiled).unwrap();
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for name in &names {
        let path = dir.join(name);
        println!("cargo:rerun-if-changed={}", path.display());
        match name.strip_suffix(".kir") {
            None => entries.push((name.clone(), path)),
            Some(stem) => {
                let src = std::fs::read_to_string(&path).unwrap();
                let module = kirlang::parse(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
                let texts = kirlang::toml(&module).unwrap_or_else(|e| panic!("{name}: {e}"));
                let [text] = texts.as_slice() else { panic!("{name}: a spec file holds one kernel") };
                let to = compiled.join(format!("{stem}.toml"));
                std::fs::write(&to, text).unwrap();
                entries.push((format!("{stem}.toml"), to));
            }
        }
    }
    entries.sort();
    entries.dedup_by(|a, b| a.0 == b.0 && panic!("{} is both a .toml and a .kir spec", a.0));
    let mut table = String::from("&[\n");
    for (name, path) in &entries {
        table.push_str(&format!("    ({name:?}, include_str!({:?})),\n", path.display().to_string()));
    }
    table.push_str("]\n");
    std::fs::write(out.join("embedded_specs.rs"), table).unwrap();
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
