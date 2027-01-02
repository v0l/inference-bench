pub mod ast;
pub mod block;
mod check;
pub mod cli;
pub mod convert;
pub mod flow;
mod gather;
mod index;
mod lex;
pub mod link;
mod lower;
mod nest;
mod parse;

pub use ast::{Module, Span};
pub use kir::desc::{Description, Shape};

use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub struct Diagnostic {
    pub span: Span,
    pub message: String,
}

impl Diagnostic {
    pub fn new(span: Span, message: impl Into<String>) -> Diagnostic {
        Diagnostic { span, message: message.into() }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.span.line, self.span.col, self.message)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Diagnostics(pub Vec<Diagnostic>);

impl fmt::Display for Diagnostics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (n, d) in self.0.iter().enumerate() {
            if n > 0 {
                writeln!(f)?;
            }
            write!(f, "{d}")?;
        }
        Ok(())
    }
}

impl std::error::Error for Diagnostics {}

impl From<Diagnostic> for Diagnostics {
    fn from(d: Diagnostic) -> Diagnostics {
        Diagnostics(vec![d])
    }
}

fn text(k: &ast::Kernel) -> Result<String, Diagnostics> {
    match k.shape {
        ast::Shape::Nest => nest::toml(k).map_err(Diagnostics),
        ast::Shape::Flow => Err(Diagnostic::new(k.span, format!("kernel {:?} is made of statements, it has no table form", k.name.text)).into()),
        _ => lower::toml(k).map_err(Diagnostics::from),
    }
}

fn checked(k: &ast::Kernel) -> Result<(), Diagnostics> {
    match k.shape {
        ast::Shape::Flow => flow::program(k).map(|_| ()).map_err(Diagnostics::from),
        _ => text(k).map(|_| ()),
    }
}

pub fn parse(src: &str) -> Result<Module, Diagnostics> {
    let toks = lex::tokens(src)?;
    let lines = src.split('\n').count() as u32;
    let last = src.rsplit('\n').next().map_or(0, |l| l.chars().count()) as u32;
    let module = parse::Parser::new(toks, Span { line: lines, col: last + 1 }).module()?;
    let mut errors = check::check(&module);
    errors.extend(module.imports.iter().map(|(path, span)| Diagnostic::new(*span, format!("this text has no file, so it cannot import {path}"))));
    if errors.is_empty() {
        for k in &module.kernels {
            if let Err(e) = checked(k) {
                errors.extend(e.0);
            }
        }
    }
    errors.sort_by_key(|d| d.span);
    if errors.is_empty() { Ok(module) } else { Err(Diagnostics(errors)) }
}

pub fn toml(module: &Module) -> Result<Vec<String>, Diagnostics> {
    module.kernels.iter().map(text).collect()
}

fn described(k: &ast::Kernel) -> Result<Description, Diagnostics> {
    Description::parse(&text(k)?).map_err(|e| Diagnostics::from(Diagnostic::new(k.span, format!("kernel {:?}: {e}", k.name.text))))
}

pub fn describe(module: &Module) -> Result<Vec<Description>, Diagnostics> {
    module.kernels.iter().map(described).collect()
}

pub fn lower(module: &Module, target: &kir::Target, shape: &Shape) -> Result<Vec<kir::Kernel>, Diagnostics> {
    let mut out = Vec::new();
    let mut errors = Vec::new();
    for k in &module.kernels {
        let built = match k.shape {
            ast::Shape::Flow => flow::program(k)?.build(target, shape),
            _ => described(k)?.build(target, shape),
        };
        match built {
            Ok(built) => out.push(built),
            Err(e) => errors.push(Diagnostic::new(k.span, format!("kernel {:?}: {e}", k.name.text))),
        }
    }
    if errors.is_empty() { Ok(out) } else { Err(Diagnostics(errors)) }
}

pub fn emit(kernels: &[kir::Kernel]) -> Result<String, String> {
    let Some(first) = kernels.first() else { return Ok(String::new()) };
    match first.target.language {
        kir::Language::Cuda => kir::cuda::emit_module(kernels).map(|s| s.into_string()),
        kir::Language::Hip => kir::hip::emit_module(kernels).map(|s| s.into_string()),
        kir::Language::Wgsl => kernels.iter().map(kir::wgsl::emit_kernel).collect::<Result<Vec<_>, _>>().map(|v| v.join("\n")),
        kir::Language::Msl => kir::msl::emit_module(kernels).map(|s| s.into_string()),
    }
}
