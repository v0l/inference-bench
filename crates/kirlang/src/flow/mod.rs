mod lower;
mod parse;

pub use lower::program;

use crate::ast::{Access, BinOp, Expr, Mode, Name, Role, Span, SymTy, Type};
use std::fmt::{self, Write as _};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Block,
    Warp,
    Lane,
    Thread,
}

impl Place {
    pub const ALL: [(&'static str, Place); 4] = [("block", Place::Block), ("warp", Place::Warp), ("lane", Place::Lane), ("thread", Place::Thread)];

    pub fn word(self) -> &'static str {
        Place::ALL.iter().find(|p| p.1 == self).map_or("", |p| p.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    Sum,
    Max,
    Min,
    ArgMax,
    ArgMin,
}

impl Word {
    pub const ALL: [(&'static str, Word); 5] = [("sum", Word::Sum), ("max", Word::Max), ("min", Word::Min), ("argmax", Word::ArgMax), ("argmin", Word::ArgMin)];

    pub fn of(text: &str) -> Option<Word> {
        Word::ALL.iter().find(|w| w.0 == text).map(|w| w.1)
    }

    pub fn text(self) -> &'static str {
        Word::ALL.iter().find(|w| w.1 == self).map_or("", |w| w.0)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Axis {
    pub var: Name,
    pub start: Option<Expr>,
    pub end: Expr,
    pub step: Option<Expr>,
    pub unroll: u32,
    pub per: Vec<Place>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Fold {
    pub word: Word,
    pub axis: Axis,
    pub body: Vec<Stmt>,
    pub when: Option<Expr>,
    pub value: Expr,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Let { names: Vec<Name>, value: Expr, mutable: bool },
    Set { name: Name, value: Expr },
    Load { name: Name, src: Access, width: u32, stream: bool },
    Store { dst: Access, width: u32, values: Vec<Expr> },
    View { name: Name, value: Expr },
    Shared { name: Name, ty: Type, sizes: Vec<Expr> },
    Barrier { span: Span },
    If { cond: Expr, then: Vec<Stmt>, other: Vec<Stmt> },
    While { cond: Expr, body: Vec<Stmt> },
    For { axis: Axis, body: Vec<Stmt> },
    Atomic { old: Option<Name>, word: Word, dst: Access, value: Expr },
    Reduce { name: Name, word: Word, value: Expr },
    Scan { word: Word, axis: Axis, value: Expr, dst: Access },
    Return { values: Vec<Expr>, span: Span },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub name: Name,
    pub ty: Type,
    pub sizes: Option<Vec<Expr>>,
    pub role: Role,
    pub mode: Mode,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Symbol {
    pub name: Name,
    pub ty: SymTy,
    pub default: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Threads {
    Count(Expr),
    Launch,
    Axis(Name),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Flow {
    pub axes: Vec<(Name, Option<Expr>)>,
    pub threads: Threads,
    pub params: Vec<Param>,
    pub symbols: Vec<Symbol>,
    pub body: Vec<Stmt>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Routine {
    pub name: Name,
    pub args: Vec<Param>,
    pub returns: Vec<Type>,
    pub whole_block: bool,
    pub symbols: Vec<Symbol>,
    pub body: Vec<Stmt>,
}

impl Axis {
    fn exprs(&mut self) -> Vec<&mut Expr> {
        self.start.iter_mut().chain([&mut self.end]).chain(self.step.iter_mut()).collect()
    }

    fn text(&self) -> String {
        let per = if self.per.is_empty() { String::new() } else { format!(" per {}", self.per.iter().map(|p| p.word()).collect::<Vec<_>>().join(", ")) };
        let step = self.step.as_ref().map(|s| format!(" step {s}")).unwrap_or_default();
        let unroll = if self.unroll > 1 { format!(" unroll {}", self.unroll) } else { String::new() };
        match &self.start {
            None => format!("{} < {}{unroll}{per}", self.var.text, self.end),
            Some(start) => format!("{} in {start} to {}{step}{unroll}{per}", self.var.text, self.end),
        }
    }
}

fn indices(a: &mut Access) -> Vec<&mut Expr> {
    std::iter::once(&mut a.index).chain(a.more.iter_mut()).collect()
}

pub fn each(stmts: &mut [Stmt], names: &mut dyn FnMut(&mut Name), spans: &mut dyn FnMut(&mut Span), f: &mut dyn FnMut(&mut Expr)) {
    for s in stmts {
        match s {
            Stmt::Let { names: n, value, .. } => {
                n.iter_mut().for_each(&mut *names);
                f(value);
            }
            Stmt::Set { name, value } | Stmt::View { name, value } | Stmt::Reduce { name, value, .. } => {
                names(name);
                f(value);
            }
            Stmt::Load { name, src, .. } => {
                names(name);
                names(&mut src.buf);
                indices(src).into_iter().for_each(&mut *f);
            }
            Stmt::Store { dst, values, .. } => {
                names(&mut dst.buf);
                indices(dst).into_iter().chain(values).for_each(&mut *f);
            }
            Stmt::Shared { name, sizes, .. } => {
                names(name);
                sizes.iter_mut().for_each(&mut *f);
            }
            Stmt::Barrier { span } => spans(span),
            Stmt::If { cond, then, other } => {
                f(cond);
                each(then, names, spans, f);
                each(other, names, spans, f);
            }
            Stmt::While { cond, body } => {
                f(cond);
                each(body, names, spans, f);
            }
            Stmt::For { axis, body } => {
                names(&mut axis.var);
                axis.exprs().into_iter().for_each(&mut *f);
                each(body, names, spans, f);
            }
            Stmt::Atomic { old, dst, value, .. } => {
                old.iter_mut().for_each(&mut *names);
                names(&mut dst.buf);
                indices(dst).into_iter().chain([value]).for_each(&mut *f);
            }
            Stmt::Scan { axis, value, dst, .. } => {
                names(&mut axis.var);
                names(&mut dst.buf);
                axis.exprs().into_iter().chain([value]).chain(indices(dst)).for_each(&mut *f);
            }
            Stmt::Return { values, span } => {
                spans(span);
                values.iter_mut().for_each(&mut *f);
            }
        }
    }
}

fn clear(stmts: &mut [Stmt]) {
    each(stmts, &mut |n| n.span = Span::default(), &mut |s| *s = Span::default(), &mut Expr::erase);
}

impl Fold {
    pub fn erase(&mut self) {
        self.span = Span::default();
        self.axis.var.span = Span::default();
        self.axis.exprs().into_iter().for_each(Expr::erase);
        clear(&mut self.body);
        self.when.iter_mut().for_each(Expr::erase);
        self.value.erase();
    }

    pub fn walk(&self, f: &mut dyn FnMut(&Expr)) {
        self.axis.start.iter().chain([&self.axis.end]).chain(&self.axis.step).for_each(|e| e.walk(f));
        each(&mut self.body.clone(), &mut |_| {}, &mut |_| {}, &mut |e| e.walk(f));
        self.when.iter().for_each(|e| e.walk(f));
        self.value.walk(f);
    }

    pub fn map(&self, f: &mut dyn FnMut(&mut Expr)) -> Fold {
        let mut out = self.clone();
        out.axis.exprs().into_iter().for_each(&mut *f);
        each(&mut out.body, &mut |_| {}, &mut |_| {}, f);
        out.when.iter_mut().for_each(&mut *f);
        f(&mut out.value);
        out
    }
}

fn list(items: &[Expr]) -> String {
    items.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(", ")
}

fn sized(sizes: &Option<Vec<Expr>>) -> String {
    sizes.as_ref().map(|s| format!("[{}]", list(s))).unwrap_or_default()
}

fn place(a: &Access, width: u32) -> String {
    let wide = if width > 1 { format!(" .. +{width}") } else { String::new() };
    format!("{}[{}{wide}]", a.buf.text, std::iter::once(&a.index).chain(&a.more).map(|e| e.to_string()).collect::<Vec<_>>().join(", "))
}

fn joined(names: &[Name]) -> String {
    let all = names.iter().map(|n| n.text.as_str()).collect::<Vec<_>>().join(", ");
    if names.len() == 1 { all } else { format!("({all})") }
}

fn symbols(list: &[Symbol], out: &mut String) {
    for s in list {
        let default = s.default.as_ref().map(|d| format!(" default {d}")).unwrap_or_default();
        let _ = writeln!(out, "    symbol {}: {}{default};", s.name.text, s.ty.word());
    }
}

fn lines(stmts: &[Stmt], depth: usize, out: &mut String) {
    let pad = "    ".repeat(depth);
    for s in stmts {
        let text = match s {
            Stmt::Let { names, value, mutable } => format!("{} {} = {value};", if *mutable { "var" } else { "let" }, joined(names)),
            Stmt::Set { name, value } => format!("{} = {value};", name.text),
            Stmt::Load { name, src, width, stream } => format!("let {} = {}{};", name.text, if *stream { "stream " } else { "" }, place(src, *width)),
            Stmt::Store { dst, width, values } => format!("{} = {};", place(dst, *width), list(values)),
            Stmt::View { name, value } => format!("view {} = {value};", name.text),
            Stmt::Shared { name, ty, sizes } => format!("shared {}: {ty}[{}];", name.text, list(sizes)),
            Stmt::Barrier { .. } => "barrier;".into(),
            Stmt::Atomic { old, word, dst, value } => {
                let old = old.as_ref().map(|o| format!("let {} = ", o.text)).unwrap_or_default();
                format!("{old}atomic {} {}, {value};", if *word == Word::Sum { "add" } else { word.text() }, place(dst, 1))
            }
            Stmt::Reduce { name, word, value } => format!("let {} = reduce {}({value});", name.text, word.text()),
            Stmt::Scan { word, axis, value, dst } => format!("scan {}({}: {value}) -> {};", word.text(), axis.text(), place(dst, 1)),
            Stmt::Return { values, .. } => format!("return {};", list(values)),
            Stmt::If { cond, then, other } => {
                let _ = writeln!(out, "{pad}if {cond} {{");
                lines(then, depth + 1, out);
                if !other.is_empty() {
                    let _ = writeln!(out, "{pad}}} else {{");
                    lines(other, depth + 1, out);
                }
                "}".into()
            }
            Stmt::While { cond, body } => {
                let _ = writeln!(out, "{pad}while {cond} {{");
                lines(body, depth + 1, out);
                "}".into()
            }
            Stmt::For { axis, body } => {
                let _ = writeln!(out, "{pad}for {} {{", axis.text());
                lines(body, depth + 1, out);
                "}".into()
            }
        };
        let _ = writeln!(out, "{pad}{text}");
    }
}

impl fmt::Display for Fold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.body.is_empty() && self.when.is_none() {
            return write!(f, "{}({}: {})", self.word.text(), self.axis.text(), self.value);
        }
        let mut body = String::new();
        lines(&self.body, 2, &mut body);
        let when = self.when.as_ref().map(|w| format!(" when {w}")).unwrap_or_default();
        write!(f, "{}({}: {{\n{body}        give {}{when};\n    }})", self.word.text(), self.axis.text(), self.value)
    }
}

impl Routine {
    pub fn erase(&mut self) {
        self.name.span = Span::default();
        erase_params(&mut self.args);
        self.symbols.iter_mut().for_each(|s| s.name.span = Span::default());
        clear(&mut self.body);
    }
}

fn erase_params(params: &mut [Param]) {
    for p in params {
        p.name.span = Span::default();
        p.sizes.iter_mut().flatten().for_each(Expr::erase);
    }
}

impl Flow {
    pub fn erase(&mut self) {
        for (n, per) in &mut self.axes {
            n.span = Span::default();
            per.iter_mut().for_each(Expr::erase);
        }
        match &mut self.threads {
            Threads::Count(e) => e.erase(),
            Threads::Axis(n) => n.span = Span::default(),
            Threads::Launch => {}
        }
        erase_params(&mut self.params);
        self.symbols.iter_mut().for_each(|s| s.name.span = Span::default());
        clear(&mut self.body);
    }

    pub fn text(&self, name: &str) -> String {
        let axes: Vec<String> = self.axes.iter().map(|(n, per)| per.as_ref().map_or(n.text.clone(), |p| format!("{}: {p}", n.text))).collect();
        let axes = if axes.is_empty() { String::new() } else { format!(" ({})", axes.join(", ")) };
        let threads = match &self.threads {
            Threads::Count(e) => e.to_string(),
            Threads::Launch => "launch".into(),
            Threads::Axis(n) => format!("({})", n.text),
        };
        let mut out = format!("kernel {name} per block{axes} threads {threads} {{\n");
        for p in &self.params {
            let _ = writeln!(out, "    param {}: {}{} {} {};", p.name.text, p.ty, sized(&p.sizes), p.role.word(), p.mode.word());
        }
        symbols(&self.symbols, &mut out);
        lines(&self.body, 1, &mut out);
        out + "}\n"
    }
}

impl fmt::Display for Routine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let args: Vec<String> = self.args.iter().map(|p| format!("{}: {}{}{}", p.name.text, p.ty, sized(&p.sizes), if p.mode == Mode::Write { " write" } else { "" })).collect();
        let returns: Vec<String> = self.returns.iter().map(|t| t.to_string()).collect();
        let returns = if let [one] = returns.as_slice() { one.clone() } else { format!("({})", returns.join(", ")) };
        let mut body = String::new();
        symbols(&self.symbols, &mut body);
        lines(&self.body, 1, &mut body);
        writeln!(f, "fn {}({}) -> {returns}{} {{\n{body}}}", self.name.text, args.join(", "), if self.whole_block { " per block" } else { "" })
    }
}

pub fn sum_of(l: Expr, r: Expr, span: Span) -> Expr {
    Expr::Bin(BinOp::Add, Box::new(l), Box::new(r), span)
}
