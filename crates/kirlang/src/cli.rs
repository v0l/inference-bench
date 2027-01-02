use crate::{Shape, emit, link, lower};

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

pub fn check(path: &str) -> Result<String, String> {
    let linked = link::file(path.as_ref())?;
    let names: Vec<&str> = linked.own.iter().map(String::as_str).collect();
    Ok(format!("{path}: {} kernel(s) ok: {}\n", names.len(), names.join(", ")))
}

pub fn emit_file(path: &str, target_name: &str, sets: &[String]) -> Result<String, String> {
    let t = target(target_name)?;
    let s = shape(sets)?;
    let linked = link::file(path.as_ref())?;
    let mut m = linked.module;
    m.kernels.retain(|k| linked.own.contains(&k.name.text));
    let kernels = lower(&m, &t, &s).map_err(|e| prefixed(path, &e.to_string()))?;
    emit(&kernels).map_err(|e| format!("{path}: {e}"))
}

fn prefixed(path: &str, text: &str) -> String {
    text.lines().map(|l| format!("{path}:{l}")).collect::<Vec<_>>().join("\n")
}
