use crate::support::root;
use specrt::spec::Spec;
use std::path::PathBuf;

pub fn every_spec() -> Vec<(String, Spec)> {
    let mut out = Vec::new();
    let fixtures = root().join("tests/fixtures");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&fixtures).unwrap().flatten().map(|e| e.path()).collect();
    paths.extend(std::fs::read_dir(root().join("specs")).unwrap().flatten().map(|e| e.path()));
    paths.sort();
    for p in paths {
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let spec = if name.ends_with(".config.json") {
            let json = std::fs::read_to_string(&p).unwrap();
            Spec::from_hf_config_serving(&json).or_else(|_| Spec::describe_hf_config(&json)).ok()
        } else if p.is_dir() && p.join("config.json").exists() {
            Spec::from_hf_config_serving(&std::fs::read_to_string(p.join("config.json")).unwrap()).ok()
        } else if (name.ends_with(".toml") || name.ends_with(".kir"))
            && !name.starts_with("family-")
            && std::fs::read_to_string(&p).is_ok_and(|t| !t.contains("kind = \"kir-kernel\"") && !t.starts_with("kir-kernel ") && !t.starts_with("kernel "))
        {
            Spec::load(&p).ok()
        } else {
            None
        };
        if let Some(s) = spec {
            out.push((name, s));
        }
    }
    out
}
