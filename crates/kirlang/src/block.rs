use crate::ast::{Expr, Function, Kernel, Name, Shape, Span};
use crate::lex::Tok;
use crate::parse::Parser;
use crate::{Diagnostic, link::Linked};
use std::collections::{BTreeMap, BTreeSet};

type R<T> = Result<T, Diagnostic>;

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Buffer(Vec<Name>),
    Weights,
    Table,
    Int,
    Float,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    pub root: Name,
    pub parts: Vec<Part>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Field(String),
    At(Expr),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Arg {
    Path(Path),
    Value(Expr),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Cond {
    Has(Path),
    Value(Expr),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Buffer { name: Name, dims: Vec<Expr> },
    Call { name: Name, args: Vec<Arg>, out: Option<Name>, act: Option<Name> },
    For { var: Name, count: Expr, body: Vec<Stmt> },
    If { cond: Cond, body: Vec<Stmt>, other: Vec<Stmt> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub name: Name,
    pub params: Vec<(Name, Kind)>,
    pub body: Vec<Stmt>,
}

impl Parser {
    pub(crate) fn block(&mut self) -> R<Block> {
        self.need_keyword("block")?;
        let name = self.ident()?;
        self.need("(")?;
        let mut params = Vec::new();
        while !self.sym(")") {
            if !params.is_empty() {
                self.need(",")?;
            }
            let name = self.ident()?;
            self.need(":")?;
            let kind = match self.ident()?.text.as_str() {
                "weights" => Kind::Weights,
                "table" => Kind::Table,
                "i32" => Kind::Int,
                "f32" if self.sym("[") => {
                    let mut dims = vec![self.ident()?];
                    while self.sym(",") {
                        dims.push(self.ident()?);
                    }
                    self.need("]")?;
                    Kind::Buffer(dims)
                }
                "f32" => Kind::Float,
                _ => return self.expected("weights, table, i32, f32 or f32[axes] before this"),
            };
            params.push((name, kind));
        }
        Ok(Block { name, params, body: self.body()? })
    }

    fn body(&mut self) -> R<Vec<Stmt>> {
        self.need("{")?;
        let mut out = Vec::new();
        while !self.sym("}") {
            out.push(self.stmt()?);
        }
        Ok(out)
    }

    fn stmt(&mut self) -> R<Stmt> {
        if self.keyword("for") {
            let var = self.ident()?;
            self.need("<")?;
            return Ok(Stmt::For { var, count: self.sum()?, body: self.body()? });
        }
        if self.keyword("if") {
            let cond = if self.keyword("has") {
                self.need("(")?;
                let p = self.path()?;
                self.need(")")?;
                Cond::Has(p)
            } else {
                Cond::Value(self.expr()?)
            };
            let body = self.body()?;
            let other = if self.keyword("else") { self.body()? } else { Vec::new() };
            return Ok(Stmt::If { cond, body, other });
        }
        if self.keyword("buffer") {
            let name = self.ident()?;
            self.need(":")?;
            self.need_keyword("f32")?;
            self.need("[")?;
            let mut dims = vec![self.sum()?];
            while self.sym(",") {
                dims.push(self.sum()?);
            }
            self.need("]")?;
            self.need(";")?;
            return Ok(Stmt::Buffer { name, dims });
        }
        let name = self.ident()?;
        self.need("(")?;
        let mut args = Vec::new();
        while !self.sym(")") {
            if !args.is_empty() {
                self.need(",")?;
            }
            args.push(self.arg()?);
        }
        let out = if self.sym("->") { Some(self.ident()?) } else { None };
        let act = if self.keyword("act") { Some(self.ident()?) } else { None };
        self.need(";")?;
        Ok(Stmt::Call { name, args, out, act })
    }

    fn arg(&mut self) -> R<Arg> {
        let from = self.mark();
        if matches!(self.token(), Some(Tok::Ident(_)))
            && let Ok(p) = self.path()
            && matches!(self.token(), Some(Tok::Sym("," | ")")))
        {
            return Ok(Arg::Path(p));
        }
        self.back(from);
        Ok(Arg::Value(self.sum()?))
    }

    fn path(&mut self) -> R<Path> {
        let root = self.ident()?;
        let mut parts = Vec::new();
        loop {
            if self.sym(".") {
                parts.push(Part::Field(self.ident()?.text));
            } else if self.sym("[") {
                parts.push(Part::At(self.sum()?));
                self.need("]")?;
            } else {
                return Ok(Path { root, parts });
            }
        }
    }
}

pub type Ints = BTreeMap<String, f64>;

pub trait Machine {
    type Buffer: Clone;
    fn weight(&self, name: &str) -> Option<Self::Buffer>;
    fn dims(&self, b: &Self::Buffer) -> Vec<usize>;
    fn launch(&mut self, kernel: &str, reads: &[(String, Self::Buffer)], symbols: &Ints) -> Result<Self::Buffer, String>;
}

#[derive(Clone)]
enum Value<B> {
    Buffer(Option<B>, Option<Vec<usize>>),
    Weights(String),
    Table(Vec<f64>),
    Number(f64),
}

pub fn variant(kernel: &str, act: Option<&str>) -> String {
    act.map_or_else(|| kernel.to_string(), |a| format!("{kernel}_{a}"))
}

fn number(e: &Expr, env: &dyn Fn(&str) -> Option<f64>, dim: &dyn Fn(&str, usize) -> Option<f64>) -> R<f64> {
    use crate::ast::BinOp::*;
    let of = |e: &Expr| number(e, env, dim);
    let bad = |t: String| Err(Diagnostic::new(e.span(), t));
    Ok(match e {
        Expr::Num(t, _) => t.parse().map_err(|_| Diagnostic::new(e.span(), format!("{t} is not a number")))?,
        Expr::Name(n) => match env(&n.text) {
            Some(v) => v,
            None => return bad(format!("{} is not a number here", n.text)),
        },
        Expr::Neg(a, _) => -of(a)?,
        Expr::Bin(op, a, b, _) => {
            let (a, b) = (of(a)?, of(b)?);
            let whole = a.fract() == 0.0 && b.fract() == 0.0;
            let truth = |t: bool| f64::from(u8::from(t));
            match op {
                Add => a + b,
                Sub => a - b,
                Mul => a * b,
                Div if b == 0.0 => return bad("division by zero".into()),
                Div if whole => (a / b).floor(),
                Div => a / b,
                Lt => truth(a < b),
                Gt => truth(a > b),
                Le => truth(a <= b),
                Ge => truth(a >= b),
                Eq => truth(a == b),
                Ne => truth(a != b),
                And => truth(a != 0.0 && b != 0.0),
                Or => truth(a != 0.0 || b != 0.0),
                Rem | BitAnd | BitOr | BitXor | Shl | Shr => return bad(format!("{} is not used here", op.text())),
            }
        }
        Expr::Call(n, args) if n.text == "dim" => match args.as_slice() {
            [Expr::Name(b), Expr::Num(d, _)] => match d.parse().ok().and_then(|d| dim(&b.text, d)) {
                Some(v) => v,
                None => return bad(format!("{} has no axis {d}", b.text)),
            },
            _ => return bad("dim takes a buffer and an axis number".into()),
        },
        _ => return bad("a block computes only sizes: numbers, names, dim and arithmetic".into()),
    })
}

pub struct Runner<'a, M: Machine> {
    pub linked: &'a Linked,
    pub machine: &'a mut M,
}

type Frame<B> = BTreeMap<String, Value<B>>;

impl<M: Machine> Runner<'_, M> {
    fn number(&self, e: &Expr, f: &Frame<M::Buffer>) -> R<f64> {
        let env = |n: &str| if let Some(Value::Number(v)) = f.get(n) { Some(*v) } else { None };
        let weight = |n: &str| {
            let (root, rest) = n.split_once('.')?;
            let Some(Value::Weights(prefix)) = f.get(root) else { return None };
            self.machine.weight(&if prefix.is_empty() { rest.to_string() } else { format!("{prefix}.{rest}") })
        };
        let dim = |n: &str, d: usize| match f.get(n) {
            None => weight(n).and_then(|b| self.machine.dims(&b).get(d).map(|v| *v as f64)),
            Some(Value::Buffer(Some(b), _)) => self.machine.dims(b).get(d).map(|v| *v as f64),
            Some(Value::Buffer(None, Some(dims))) => dims.get(d).map(|v| *v as f64),
            _ => None,
        };
        number(e, &env, &dim)
    }

    fn path(&self, p: &Path, f: &Frame<M::Buffer>) -> R<Value<M::Buffer>> {
        let root = f.get(&p.root.text).ok_or_else(|| Diagnostic::new(p.root.span, format!("{} is not defined", p.root.text)))?;
        if p.parts.is_empty() {
            return Ok(root.clone());
        }
        if let (Value::Table(t), [Part::At(e)]) = (root, p.parts.as_slice()) {
            let i = self.number(e, f)?;
            return t.get(i as usize).map(|v| Value::Number(*v)).ok_or_else(|| Diagnostic::new(p.root.span, format!("{} has {} entries, not {i}", p.root.text, t.len())));
        }
        let Value::Weights(prefix) = root else { return Err(Diagnostic::new(p.root.span, format!("{} is not weights, it has no fields", p.root.text))) };
        let mut name = prefix.clone();
        for part in &p.parts {
            let part = match part {
                Part::Field(t) => t.clone(),
                Part::At(e) => self.number(e, f)?.to_string(),
            };
            name = if name.is_empty() { part } else { format!("{name}.{part}") };
        }
        Ok(Value::Weights(name))
    }

    fn buffer(&self, v: Value<M::Buffer>, span: Span) -> R<M::Buffer> {
        match v {
            Value::Buffer(Some(b), _) => Ok(b),
            Value::Buffer(None, _) => Err(Diagnostic::new(span, "this buffer is read before it is written")),
            Value::Weights(n) => self.machine.weight(&n).ok_or_else(|| Diagnostic::new(span, format!("the checkpoint has no {n}"))),
            Value::Number(_) | Value::Table(_) => Err(Diagnostic::new(span, "this is a number, not a buffer")),
        }
    }

    pub fn run(&mut self, block: &str, given: &BTreeMap<String, M::Buffer>, numbers: &Ints, tables: &BTreeMap<String, Vec<f64>>) -> Result<BTreeMap<String, M::Buffer>, String> {
        let b = self.linked.module.blocks.iter().find(|b| b.name.text == block).ok_or_else(|| format!("there is no block {block}"))?;
        let mut f = Frame::new();
        for (name, kind) in &b.params {
            let n = &name.text;
            let v = match kind {
                Kind::Weights => Some(Value::Weights(String::new())),
                Kind::Table => tables.get(n).map(|t| Value::Table(t.clone())),
                Kind::Buffer(_) => given.get(n).map(|b| Value::Buffer(Some(b.clone()), None)),
                Kind::Int | Kind::Float => numbers.get(n).map(|v| Value::Number(*v)),
            };
            f.insert(n.clone(), v.ok_or_else(|| format!("block {block} needs {n}"))?);
        }
        self.enter(b, &mut f).map_err(|d| format!("block {block}: {d}"))?;
        Ok(f.into_iter().filter_map(|(k, v)| if let Value::Buffer(Some(b), _) = v { Some((k, b)) } else { None }).collect())
    }

    fn enter(&mut self, b: &Block, f: &mut Frame<M::Buffer>) -> R<()> {
        for (name, kind) in &b.params {
            let (Kind::Buffer(axes), Some(Value::Buffer(v, declared))) = (kind, f.get(&name.text)) else { continue };
            let Some(dims) = v.as_ref().map(|v| self.machine.dims(v)).or_else(|| declared.clone()) else { continue };
            if dims.len() != axes.len() {
                return Err(Diagnostic::new(name.span, format!("{} is {dims:?}, it is declared with {} axes", name.text, axes.len())));
            }
            for (a, d) in axes.iter().zip(dims) {
                match f.insert(a.text.clone(), Value::Number(d as f64)) {
                    Some(Value::Number(old)) if old != d as f64 => return Err(Diagnostic::new(a.span, format!("axis {} is {old} and {d}", a.text))),
                    _ => {}
                }
            }
        }
        self.stmts(&b.body, f)
    }

    fn stmts(&mut self, body: &[Stmt], f: &mut Frame<M::Buffer>) -> R<()> {
        for s in body {
            match s {
                Stmt::Buffer { name, dims } => {
                    let dims = dims.iter().map(|d| self.number(d, f).map(|v| v as usize)).collect::<R<Vec<_>>>()?;
                    f.insert(name.text.clone(), Value::Buffer(None, Some(dims)));
                }
                Stmt::For { var, count, body } => {
                    for i in 0..self.number(count, f)? as usize {
                        f.insert(var.text.clone(), Value::Number(i as f64));
                        self.stmts(body, f)?;
                    }
                    f.remove(&var.text);
                }
                Stmt::If { cond, body, other } => {
                    let yes = match cond {
                        Cond::Value(e) => self.number(e, f)? != 0.0,
                        Cond::Has(p) => matches!(self.path(p, f)?, Value::Weights(n) if self.machine.weight(&n).is_some()),
                    };
                    self.stmts(if yes { body } else { other }, f)?;
                }
                Stmt::Call { name, args, out, act } => self.call(name, args, out.as_ref(), act.as_ref(), f)?,
            }
        }
        Ok(())
    }

    fn call(&mut self, name: &Name, args: &[Arg], out: Option<&Name>, act: Option<&Name>, f: &mut Frame<M::Buffer>) -> R<()> {
        let values = args
            .iter()
            .map(|a| match a {
                Arg::Path(p) => self.path(p, f),
                Arg::Value(e) => self.number(e, f).map(Value::Number),
            })
            .collect::<R<Vec<_>>>()?;
        let linked = self.linked;
        if let Some(b) = linked.module.blocks.iter().find(|b| b.name.text == name.text) {
            let mut inner: Frame<M::Buffer> = b.params.iter().map(|p| p.0.text.clone()).zip(values).collect();
            self.enter(b, &mut inner)?;
            for ((p, kind), a) in b.params.iter().zip(args) {
                if let (Kind::Buffer(_), Arg::Path(a)) = (kind, a)
                    && a.parts.is_empty()
                    && let Some(v) = inner.remove(&p.text)
                {
                    f.insert(a.root.text.clone(), v);
                }
            }
            return Ok(());
        }
        let k = linked.module.kernels.iter().find(|k| k.name.text == name.text).ok_or_else(|| Diagnostic::new(name.span, format!("there is no kernel or block {}", name.text)))?;
        let (mut reads, mut symbols) = (Vec::new(), Ints::new());
        for ((param, number), v) in inputs(k).into_iter().zip(values) {
            match v {
                Value::Number(v) if number => _ = symbols.insert(param, v),
                v => reads.push((param, self.buffer(v, name.span)?)),
            }
        }
        let made = self.machine.launch(&variant(&k.name.text, act.map(|a| a.text.as_str())), &reads, &symbols).map_err(|e| Diagnostic::new(name.span, e))?;
        let out = out.ok_or_else(|| Diagnostic::new(name.span, format!("kernel {} writes a buffer, name it after ->", name.text)))?;
        let dims = self.machine.dims(&made);
        if let Some(Value::Buffer(_, Some(want))) = f.get(&out.text)
            && *want != dims
        {
            return Err(Diagnostic::new(out.span, format!("{} is declared {want:?}, kernel {} writes {dims:?}", out.text, name.text)));
        }
        let declared = if let Some(Value::Buffer(_, d)) = f.get(&out.text) { d.clone() } else { None };
        f.insert(out.text.clone(), Value::Buffer(Some(made), declared));
        Ok(())
    }
}

pub fn inputs(k: &Kernel) -> Vec<(String, bool)> {
    use crate::ast::{Item, Mode};
    k.items
        .iter()
        .filter_map(|i| match i {
            Item::Param { name, mode: Mode::Read, .. } => Some((name.text.clone(), false)),
            Item::Symbol { name, .. } => Some((name.text.clone(), true)),
            _ => None,
        })
        .collect()
}

pub fn check(b: &Block, kernels: &[Kernel], blocks: &[Block], functions: &[Function]) -> Vec<Diagnostic> {
    let mut c = Checker { kernels, blocks, functions, errors: Vec::new() };
    let mut names: BTreeMap<String, bool> = BTreeMap::new();
    for (n, kind) in &b.params {
        if names.insert(n.text.clone(), matches!(kind, Kind::Buffer(_))).is_some() {
            c.bad(n.span, format!("{} is defined twice", n.text));
        }
        if let Kind::Buffer(axes) = kind {
            axes.iter().for_each(|a| _ = names.entry(a.text.clone()).or_insert(false));
        }
    }
    c.stmts(&b.body, &mut names);
    c.errors
}

struct Checker<'a> {
    kernels: &'a [Kernel],
    blocks: &'a [Block],
    functions: &'a [Function],
    errors: Vec<Diagnostic>,
}

impl Checker<'_> {
    fn bad(&mut self, span: Span, text: String) {
        self.errors.push(Diagnostic::new(span, text));
    }

    fn known(&mut self, n: &Name, names: &BTreeMap<String, bool>) {
        if !names.contains_key(&n.text) {
            self.bad(n.span, format!("{} is not defined", n.text));
        }
    }

    fn size(&mut self, e: &Expr, names: &BTreeMap<String, bool>) {
        let mut missing = Vec::new();
        e.walk(&mut |e| {
            if let Expr::Name(n) = e
                && !names.contains_key(n.text.split('.').next().unwrap_or_default())
            {
                missing.push(n.clone());
            }
        });
        missing.iter().for_each(|n| self.bad(n.span, format!("{} is not defined", n.text)));
    }

    fn path(&mut self, p: &Path, names: &BTreeMap<String, bool>) {
        self.known(&p.root, names);
        p.parts.iter().for_each(|p| {
            if let Part::At(e) = p {
                self.size(e, names)
            }
        });
    }

    fn stmts(&mut self, body: &[Stmt], names: &mut BTreeMap<String, bool>) {
        for s in body {
            match s {
                Stmt::Buffer { name, dims } => {
                    dims.iter().for_each(|d| self.size(d, names));
                    if names.insert(name.text.clone(), true).is_some() {
                        self.bad(name.span, format!("{} is defined twice", name.text));
                    }
                }
                Stmt::For { var, count, body } => {
                    self.size(count, names);
                    let mut inner = names.clone();
                    if inner.insert(var.text.clone(), false).is_some() {
                        self.bad(var.span, format!("{} is defined twice", var.text));
                    }
                    self.stmts(body, &mut inner);
                }
                Stmt::If { cond, body, other } => {
                    match cond {
                        Cond::Has(p) => self.path(p, names),
                        Cond::Value(e) => self.size(e, names),
                    }
                    self.stmts(body, &mut names.clone());
                    self.stmts(other, &mut names.clone());
                }
                Stmt::Call { name, args, out, act } => {
                    for a in args {
                        match a {
                            Arg::Path(p) => self.path(p, names),
                            Arg::Value(e) => self.size(e, names),
                        }
                    }
                    let kernel = self.kernels.iter().find(|k| k.name.text == name.text && k.shape == Shape::Nest);
                    let takes = kernel.map(|k| inputs(k).len()).or_else(|| self.blocks.iter().find(|b| b.name.text == name.text).map(|b| b.params.len()));
                    match takes {
                        None => self.bad(name.span, format!("there is no kernel or block {}", name.text)),
                        Some(n) if n != args.len() => self.bad(name.span, format!("{} takes {n} arguments, not {}", name.text, args.len())),
                        _ => {}
                    }
                    match (kernel, out) {
                        (Some(_), None) => self.bad(name.span, format!("kernel {} writes a buffer, name it after ->", name.text)),
                        (None, Some(o)) if takes.is_some() => self.bad(o.span, format!("block {} writes its own params, it has no ->", name.text)),
                        (_, Some(o)) if names.get(&o.text) != Some(&true) => self.bad(o.span, format!("{} is not a buffer of this block", o.text)),
                        _ => {}
                    }
                    if let Some(a) = act {
                        if kernel.is_some_and(|k| k.act.is_none()) {
                            self.bad(a.span, format!("kernel {} takes no activation", name.text));
                        }
                        if !self.functions.iter().any(|f| f.name.text == a.text && f.args.len() == 1) {
                            self.bad(a.span, format!("there is no function {} of one value", a.text));
                        }
                    }
                }
            }
        }
    }
}

pub fn variants(linked: &Linked) -> BTreeSet<(String, Option<String>)> {
    fn walk(body: &[Stmt], out: &mut BTreeSet<(String, Option<String>)>) {
        for s in body {
            match s {
                Stmt::Call { name, act, .. } => _ = out.insert((name.text.clone(), act.as_ref().map(|a| a.text.clone()))),
                Stmt::For { body, .. } => walk(body, out),
                Stmt::If { body, other, .. } => {
                    walk(body, out);
                    walk(other, out);
                }
                Stmt::Buffer { .. } => {}
            }
        }
    }
    let mut out = BTreeSet::new();
    linked.module.blocks.iter().for_each(|b| walk(&b.body, &mut out));
    out.retain(|(n, _)| linked.module.kernels.iter().any(|k| k.name.text == *n));
    out
}
