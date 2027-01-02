use crate::ast::{Function, Module};
use crate::flow::Routine;
use crate::{Diagnostic, Span, check, lex, parse};
use std::collections::BTreeMap;

pub type Lookup<'a> = &'a dyn Fn(&str) -> Option<String>;

#[derive(Clone, Debug, Default)]
pub struct Linked {
    pub module: Module,
    pub sources: Vec<(String, String)>,
    pub own: Vec<String>,
}

impl Linked {
    pub fn kernels(&self) -> Result<Vec<crate::Description>, String> {
        let mut out = Vec::new();
        for (name, act) in crate::block::variants(self) {
            let mut k = self.module.kernels.iter().find(|k| k.name.text == name).cloned().ok_or_else(|| format!("there is no kernel {name}"))?;
            if let Some(act) = &act
                && let Some(own) = k.act.take()
            {
                let f = self.module.functions.iter().find(|f| f.name.text == *act).ok_or_else(|| format!("there is no function {act}"))?;
                k.functions.push(Function { name: own, ..f.clone() });
            }
            k.name.text = crate::block::variant(&name, act.as_deref());
            let module = Module { kernels: vec![k], ..Module::default() };
            out.extend(crate::describe(&module).map_err(|e| format!("{name}: {e}"))?);
        }
        Ok(out)
    }

    pub fn hash(&self) -> String {
        let text: String = self.sources.iter().map(|(path, text)| format!("{path}\u{0}{text}\u{0}")).collect();
        kir::fnv_hash(&text)
    }
}

pub fn beside(from: &str, path: &str) -> String {
    let mut parts: Vec<&str> = from.split('/').collect();
    parts.pop();
    for p in path.split('/') {
        match p {
            "." | "" => {}
            ".." if parts.last().is_some_and(|l| *l != "..") => _ = parts.pop(),
            p => parts.push(p),
        }
    }
    parts.join("/")
}

struct Linker<'a> {
    lookup: Lookup<'a>,
    open: Vec<String>,
    visible: BTreeMap<String, (Vec<Function>, Vec<Routine>)>,
    owner: BTreeMap<String, String>,
    out: Linked,
}

fn at(path: &str, span: Span, text: impl std::fmt::Display) -> String {
    format!("{path}:{}", Diagnostic::new(span, text.to_string()))
}

impl Linker<'_> {
    fn claim(&mut self, path: &str, name: &crate::ast::Name) -> Result<(), String> {
        match self.owner.insert(name.text.clone(), path.to_string()) {
            Some(first) => Err(at(path, name.span, format!("{} is already defined in {first}", name.text))),
            None => Ok(()),
        }
    }

    fn file(&mut self, path: &str, text: &str) -> Result<(), String> {
        self.open.push(path.to_string());
        let text = crate::convert::split(text).map_or(text, |s| s.0);
        let lines = text.split('\n').count() as u32;
        let end = Span { line: lines, col: text.rsplit('\n').next().map_or(0, |l| l.chars().count()) as u32 + 1 };
        let mut m = lex::tokens(text).and_then(|t| parse::Parser::new(t, end).module()).map_err(|d| format!("{path}:{d}"))?;
        let (mut visible, mut routines): (Vec<Function>, Vec<Routine>) = Default::default();
        for (name, span) in std::mem::take(&mut m.imports) {
            let next = beside(path, &name);
            if name.starts_with('/') || next == ".." || next.starts_with("../") {
                return Err(at(path, span, format!("{name} leaves the spec root")));
            }
            if self.open.contains(&next) {
                return Err(at(path, span, format!("import cycle: {} -> {next}", self.open.join(" -> "))));
            }
            if !self.visible.contains_key(&next) {
                let text = (self.lookup)(&next).ok_or_else(|| at(path, span, format!("there is no file {next} to import")))?;
                self.file(&next, &text)?;
            }
            for f in &self.visible[&next].0 {
                if !visible.iter().any(|v| v.name.text == f.name.text) {
                    visible.push(f.clone());
                }
            }
            for r in &self.visible[&next].1 {
                if !routines.iter().any(|v| v.name.text == r.name.text) {
                    routines.push(r.clone());
                }
            }
        }
        for f in &m.functions {
            self.claim(path, &f.name)?;
        }
        for r in &m.routines {
            self.claim(path, &r.name)?;
        }
        routines.extend(m.routines.iter().cloned());
        visible.extend(m.functions.iter().cloned());
        for k in &mut m.kernels {
            self.claim(path, &k.name)?;
            k.routines = routines.clone();
            k.functions = visible.clone();
        }
        let mut errors = check::check(&m);
        if errors.is_empty() {
            errors.extend(m.kernels.iter().filter_map(|k| crate::checked(k).err()).flat_map(|d| d.0));
        }
        errors.sort_by_key(|d| d.span);
        if !errors.is_empty() {
            return Err(errors.iter().map(|d| format!("{path}:{d}")).collect::<Vec<_>>().join("\n"));
        }
        self.out.own = m.kernels.iter().map(|k| k.name.text.clone()).collect();
        self.out.module.functions.append(&mut m.functions);
        self.out.module.routines.append(&mut m.routines);
        self.out.module.kernels.append(&mut m.kernels);
        for b in &m.blocks {
            self.claim(path, &b.name)?;
        }
        let blocks: Vec<_> = self.out.module.blocks.iter().chain(&m.blocks).cloned().collect();
        let errors: Vec<String> = m.blocks.iter().flat_map(|b| crate::block::check(b, &self.out.module.kernels, &blocks, &visible)).map(|d| format!("{path}:{d}")).collect();
        if !errors.is_empty() {
            return Err(errors.join("\n"));
        }
        self.out.module.blocks = blocks;
        self.out.sources.push((path.to_string(), text.to_string()));
        self.visible.insert(path.to_string(), (visible, routines));
        self.open.pop();
        Ok(())
    }
}

pub fn file(path: &std::path::Path) -> Result<Linked, String> {
    let full = std::path::absolute(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let root = full.parent().and_then(|dir| dir.parent()).unwrap_or(std::path::Path::new("/"));
    let name = full.strip_prefix(root).ok().and_then(|p| p.to_str()).ok_or_else(|| format!("{}: not a readable file name", path.display()))?;
    link(name, &|p| std::fs::read_to_string(root.join(p)).ok()).map_err(|e| e.replace(name, &path.display().to_string()))
}

pub fn link(path: &str, lookup: Lookup) -> Result<Linked, String> {
    let text = lookup(path).ok_or_else(|| format!("there is no file {path}"))?;
    let mut l = Linker { lookup, open: Vec::new(), visible: BTreeMap::new(), owner: BTreeMap::new(), out: Linked::default() };
    l.file(path, &text)?;
    Ok(l.out)
}
