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

#[derive(Debug)]
pub struct Lowered {
    pub kernels: Vec<kir::Kernel>,
    pub at: Vec<crate::Span>,
}

impl Lowered {
    pub fn locate(&self, path: &str, error: &str) -> String {
        let failing = self.kernels.iter().position(|k| error.starts_with(&format!("{}:", k.name))).unwrap_or(0);
        let at = self.at.get(failing).copied().unwrap_or(crate::Span { line: 1, col: 1 });
        format!("{path}:{}:{}: {error}", at.line, at.col)
    }
}

pub fn kernels(path: &str, target_name: &str, sets: &[String]) -> Result<Lowered, String> {
    let t = target(target_name)?;
    let s = shape(sets)?;
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}:1:1: {e}"))?;
    let header = text.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with("//"));
    if header.is_some_and(|l| l.split_whitespace().next() == Some(kir::desc::KIND)) {
        return described(path, &text, &t, &s);
    }
    let linked = link::file(path.as_ref())?;
    let mut m = linked.module;
    m.kernels.retain(|k| linked.own.contains(&k.name.text));
    let kernels = lower(&m, &t, &s).map_err(|e| prefixed(path, &e.to_string()))?;
    if kernels.is_empty() {
        return Err(format!("{path}:1:1: this file defines no kernel of its own"));
    }
    Ok(Lowered { at: m.kernels.iter().map(|k| k.span).collect(), kernels })
}

fn described(path: &str, text: &str, t: &kir::Target, s: &Shape) -> Result<Lowered, String> {
    kir::module::to_table(text).map_err(|e| prefixed(path, &e))?;
    let kernel = kir::desc::Description::parse(text).and_then(|d| d.build(t, s)).map_err(|e| format!("{path}:1:1: {e}"))?;
    Ok(Lowered { kernels: vec![kernel], at: vec![crate::Span { line: 1, col: 1 }] })
}

pub fn emit_file(path: &str, target_name: &str, sets: &[String]) -> Result<String, String> {
    let lowered = kernels(path, target_name, sets)?;
    emit(&lowered.kernels).map_err(|e| lowered.locate(path, &e))
}

fn prefixed(path: &str, text: &str) -> String {
    text.lines().map(|l| format!("{path}:{l}")).collect::<Vec<_>>().join("\n")
}
