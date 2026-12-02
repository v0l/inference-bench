use crate::{Shape, emit, lower, parse};

pub fn target(name: &str) -> Result<kir::Target, String> {
    match name {
        "wgsl" => Ok(kir::Target::wgpu_baseline().with_subgroups(32)),
        "wgsl-nosubgroups" => Ok(kir::Target::wgpu_baseline()),
        other => kir::Target::named(other).ok_or_else(|| format!("unknown target {other:?}: sm_120, sm_80, wgsl, wgsl-nosubgroups, gfx1152, gfx1100, apple7 or apple10")),
    }
}

pub fn shape(sets: &[String]) -> Result<Shape, String> {
    let mut s = Shape::new();
    for set in sets {
        let (k, v) = set.split_once('=').ok_or_else(|| format!("--set {set:?} is not NAME=VALUE"))?;
        s = match v.parse::<f64>() {
            Ok(n) => s.num(k, n),
            Err(_) => s.word(k, v),
        };
    }
    Ok(s)
}

pub fn check(path: &str, src: &str) -> Result<String, String> {
    let m = parse(src).map_err(|e| prefixed(path, &e.to_string()))?;
    let names: Vec<&str> = m.kernels.iter().map(|k| k.name.text.as_str()).collect();
    Ok(format!("{path}: {} kernel(s) ok: {}\n", names.len(), names.join(", ")))
}

pub fn emit_file(path: &str, src: &str, target_name: &str, sets: &[String]) -> Result<String, String> {
    let t = target(target_name)?;
    let s = shape(sets)?;
    let m = parse(src).map_err(|e| prefixed(path, &e.to_string()))?;
    let kernels = lower(&m, &t, &s).map_err(|e| prefixed(path, &e.to_string()))?;
    emit(&kernels).map_err(|e| format!("{path}: {e}"))
}

fn prefixed(path: &str, text: &str) -> String {
    text.lines().map(|l| format!("{path}:{l}")).collect::<Vec<_>>().join("\n")
}
