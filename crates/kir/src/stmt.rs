use crate::{Param, Role, Scalar};
use std::collections::BTreeMap;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    I32,
    Size,
    F32,
    Bool,
    U32,
    I64,
    U64,
    F64,
}

impl Ty {
    pub(crate) fn c(self) -> &'static str {
        match self {
            Ty::I32 => "int",
            Ty::Size => "size_t",
            Ty::F32 => "float",
            Ty::Bool => "bool",
            Ty::U32 => "unsigned",
            Ty::I64 => "long long",
            Ty::U64 => "unsigned long long",
            Ty::F64 => "double",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bop {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Lt,
    Gt,
    Le,
    Ge,
    Eq,
    Ne,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

impl Bop {
    pub(crate) fn prec(self) -> u8 {
        match self {
            Bop::BitAnd | Bop::BitOr | Bop::BitXor | Bop::Shl | Bop::Shr => 0,
            Bop::Or => 1,
            Bop::And => 2,
            Bop::Lt | Bop::Gt | Bop::Le | Bop::Ge | Bop::Eq | Bop::Ne => 3,
            Bop::Add | Bop::Sub => 4,
            Bop::Mul | Bop::Div | Bop::Rem => 5,
        }
    }

    pub(crate) fn text(self) -> &'static str {
        match self {
            Bop::Add => "+",
            Bop::Sub => "-",
            Bop::Mul => "*",
            Bop::Div => "/",
            Bop::Rem => "%",
            Bop::Lt => "<",
            Bop::Gt => ">",
            Bop::Le => "<=",
            Bop::Ge => ">=",
            Bop::Eq => "==",
            Bop::Ne => "!=",
            Bop::And => "&&",
            Bop::Or => "||",
            Bop::BitAnd => "&",
            Bop::BitOr => "|",
            Bop::BitXor => "^",
            Bop::Shl => "<<",
            Bop::Shr => ">>",
        }
    }

    pub fn shifts(self) -> bool {
        matches!(self, Bop::Shl | Bop::Shr)
    }

    pub(crate) fn compares(self) -> bool {
        matches!(self, Bop::Lt | Bop::Gt | Bop::Le | Bop::Ge | Bop::Eq | Bop::Ne | Bop::And | Bop::Or)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ex {
    Int(i64),
    Float(String),
    Name(String),
    Neg(Box<Ex>),
    Bin(Bop, Box<Ex>, Box<Ex>),
    Call(String, Vec<Ex>),
    Index(String, Box<Ex>),
}

impl Ex {
    pub(crate) fn prec(&self) -> u8 {
        match self {
            Ex::Bin(op, ..) => op.prec(),
            Ex::Neg(_) => 6,
            _ => 9,
        }
    }

    pub fn parse(text: &str) -> Result<Ex, String> {
        let mut p = P { t: lex(text)?, at: 0 };
        let e = p.or()?;
        if p.at != p.t.len() {
            return Err(format!("unexpected {:?} in {text:?}", p.t[p.at]));
        }
        Ok(e)
    }
}

impl fmt::Display for Ex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let child = |e: &Ex, paren: bool| if paren { format!("({e})") } else { e.to_string() };
        match self {
            Ex::Int(n) => write!(f, "{n}"),
            Ex::Float(t) | Ex::Name(t) => write!(f, "{t}"),
            Ex::Neg(e) => write!(f, "-{}", child(e, e.prec() < 6)),
            Ex::Bin(op, a, b) => write!(f, "{} {} {}", child(a, a.prec() < op.prec()), op.text(), child(b, b.prec() <= op.prec())),
            Ex::Call(n, args) => write!(f, "{n}({})", args.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ")),
            Ex::Index(b, i) => write!(f, "{b}[{i}]"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum T {
    Num(String),
    Id(String),
    Sym(&'static str),
}

fn lex(text: &str) -> Result<Vec<T>, String> {
    const TWO: [&str; 6] = ["<=", ">=", "==", "!=", "&&", "||"];
    const ONE: [&str; 13] = ["(", ")", "[", "]", ",", "+", "-", "*", "/", "%", "<", ">", "="];
    let c: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch.is_ascii_alphabetic() || ch == '_' {
            let s = i;
            while i < c.len() && (c[i].is_ascii_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            out.push(T::Id(c[s..i].iter().collect()));
        } else if ch.is_ascii_digit() {
            let s = i;
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.') {
                i += 1;
            }
            if i < c.len() && (c[i] == 'e' || c[i] == 'E') {
                let mut j = i + 1;
                if j < c.len() && (c[j] == '+' || c[j] == '-') {
                    j += 1;
                }
                if j < c.len() && c[j].is_ascii_digit() {
                    while j < c.len() && c[j].is_ascii_digit() {
                        j += 1;
                    }
                    i = j;
                }
            }
            out.push(T::Num(c[s..i].iter().collect()));
        } else if let Some(s) = TWO.iter().find(|s| text[c[..i].iter().map(|x| x.len_utf8()).sum::<usize>()..].starts_with(**s)) {
            out.push(T::Sym(s));
            i += 2;
        } else if let Some(s) = ONE.iter().find(|s| s.starts_with(ch)) {
            out.push(T::Sym(s));
            i += 1;
        } else {
            return Err(format!("unexpected character {ch:?} in {text:?}"));
        }
    }
    Ok(out)
}

struct P {
    t: Vec<T>,
    at: usize,
}

impl P {
    fn eat(&mut self, s: &str) -> bool {
        if matches!(self.t.get(self.at), Some(T::Sym(x)) if *x == s) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn or(&mut self) -> Result<Ex, String> {
        let mut l = self.and()?;
        while self.eat("||") {
            l = Ex::Bin(Bop::Or, Box::new(l), Box::new(self.and()?));
        }
        Ok(l)
    }

    fn and(&mut self) -> Result<Ex, String> {
        let mut l = self.cmp()?;
        while self.eat("&&") {
            l = Ex::Bin(Bop::And, Box::new(l), Box::new(self.cmp()?));
        }
        Ok(l)
    }

    fn cmp(&mut self) -> Result<Ex, String> {
        let l = self.sum()?;
        for (s, op) in [("<=", Bop::Le), (">=", Bop::Ge), ("==", Bop::Eq), ("!=", Bop::Ne), ("<", Bop::Lt), (">", Bop::Gt)] {
            if self.eat(s) {
                return Ok(Ex::Bin(op, Box::new(l), Box::new(self.sum()?)));
            }
        }
        Ok(l)
    }

    fn sum(&mut self) -> Result<Ex, String> {
        let mut l = self.prod()?;
        loop {
            let op = if self.eat("+") {
                Bop::Add
            } else if self.eat("-") {
                Bop::Sub
            } else {
                return Ok(l);
            };
            l = Ex::Bin(op, Box::new(l), Box::new(self.prod()?));
        }
    }

    fn prod(&mut self) -> Result<Ex, String> {
        let mut l = self.unary()?;
        loop {
            let op = if self.eat("*") {
                Bop::Mul
            } else if self.eat("/") {
                Bop::Div
            } else if self.eat("%") {
                Bop::Rem
            } else {
                return Ok(l);
            };
            l = Ex::Bin(op, Box::new(l), Box::new(self.unary()?));
        }
    }

    fn unary(&mut self) -> Result<Ex, String> {
        if self.eat("-") {
            return Ok(Ex::Neg(Box::new(self.unary()?)));
        }
        self.atom()
    }

    fn atom(&mut self) -> Result<Ex, String> {
        match self.t.get(self.at).cloned() {
            Some(T::Num(n)) => {
                self.at += 1;
                if n.contains(['.', 'e', 'E']) { Ok(Ex::Float(n)) } else { n.parse().map(Ex::Int).map_err(|_| format!("{n} is not a whole number")) }
            }
            Some(T::Sym("(")) => {
                self.at += 1;
                let e = self.or()?;
                if !self.eat(")") {
                    return Err("expected ')'".into());
                }
                Ok(e)
            }
            Some(T::Id(id)) => {
                self.at += 1;
                if self.eat("(") {
                    let mut args = Vec::new();
                    if !self.eat(")") {
                        loop {
                            args.push(self.or()?);
                            if self.eat(")") {
                                break;
                            }
                            if !self.eat(",") {
                                return Err("expected ',' or ')'".into());
                            }
                        }
                    }
                    return Ok(Ex::Call(id, args));
                }
                if self.eat("[") {
                    let i = self.or()?;
                    if !self.eat("]") {
                        return Err("expected ']'".into());
                    }
                    return Ok(Ex::Index(id, Box::new(i)));
                }
                Ok(Ex::Name(id))
            }
            other => Err(format!("expected an expression, found {other:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymTy {
    I32,
    F32,
    Bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Symbol {
    pub name: String,
    pub ty: SymTy,
    pub values: Vec<f64>,
    pub table: bool,
    pub pad: usize,
}

impl Symbol {
    fn filler(&self) -> f64 {
        if self.ty == SymTy::F32 { 1.0 } else { 0.0 }
    }

    fn at(&self, k: usize) -> Option<f64> {
        let n = self.values.len().max(self.pad).max(1);
        (k < n).then(|| self.values.get(k).copied().unwrap_or_else(|| self.filler()))
    }

    pub(crate) fn emitted(&self) -> Vec<f64> {
        (0..self.values.len().max(self.pad).max(1)).map(|k| self.at(k).unwrap_or_else(|| self.filler())).collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Let { name: String, value: Ex, when: Option<Ex> },
    Reduce { name: String, max: bool, value: Ex, when: Option<Ex> },
    Exchange { name: String, src: String, from: Ex },
    Store { dst: String, index: Ex, value: Ex, when: Option<Ex> },
    KvStore(Box<KvStore>),
    Require { cond: Ex },
}

#[derive(Clone, Debug, PartialEq)]
pub struct KvStore {
    pub dst: String,
    pub table: String,
    pub base: Ex,
    pub layer: Ex,
    pub head: Ex,
    pub pos: Ex,
    pub value: Ex,
    pub scale: Ex,
    pub quant: Ex,
    pub planes: Ex,
    pub when: Option<Ex>,
}

impl Stmt {
    pub fn let_(name: &str, value: &str, when: Option<&str>) -> Result<Stmt, String> {
        let value = Ex::parse(value)?;
        let when = when.map(Ex::parse).transpose()?;
        if let Ex::Call(f, args) = &value
            && f == "at"
        {
            let [Ex::Name(src), from] = args.as_slice() else { return Err("at(src, index) takes a name and an index".into()) };
            return Ok(Stmt::Exchange { name: name.into(), src: src.clone(), from: from.clone() });
        }
        Ok(Stmt::Let { name: name.into(), value, when })
    }

    pub fn require(cond: &str) -> Result<Stmt, String> {
        Ok(Stmt::Require { cond: Ex::parse(cond)? })
    }

    pub fn reduce(name: &str, max: bool, value: &str, when: Option<&str>) -> Result<Stmt, String> {
        Ok(Stmt::Reduce { name: name.into(), max, value: Ex::parse(value)?, when: when.map(Ex::parse).transpose()? })
    }

    pub fn store(dst: &str, index: &str, value: &str, when: Option<&str>) -> Result<Stmt, String> {
        let (index, value, when) = (Ex::parse(index)?, Ex::parse(value)?, when.map(Ex::parse).transpose()?);
        if let (Ex::Call(p, a), Ex::Call(k, v)) = (&index, &value)
            && p == "paged"
            && k == "kv"
        {
            let [Ex::Name(table), base, layer, head, pos] = a.as_slice() else { return Err("paged(table, base, layer, head, pos) takes a table name and four sizes".into()) };
            let [value, scale, quant, planes] = v.as_slice() else { return Err("kv(value, scale, quant, planes) takes four arguments".into()) };
            return Ok(Stmt::KvStore(Box::new(KvStore {
                dst: dst.into(),
                table: table.clone(),
                base: base.clone(),
                layer: layer.clone(),
                head: head.clone(),
                pos: pos.clone(),
                value: value.clone(),
                scale: scale.clone(),
                quant: quant.clone(),
                planes: planes.clone(),
                when,
            })));
        }
        Ok(Stmt::Store { dst: dst.into(), index, value, when })
    }

    fn describe(&self) -> String {
        let w = |when: &Option<Ex>| when.as_ref().map(|c| format!("when {c}: ")).unwrap_or_default();
        match self {
            Stmt::Let { name, value, when } => format!("{}let {name} = {value}", w(when)),
            Stmt::Reduce { name, max, value, when } => format!("{}let {name} = reduce {}({value})", w(when), if *max { "max" } else { "sum" }),
            Stmt::Require { cond } => format!("require {cond}"),
            Stmt::Exchange { name, src, from } => format!("let {name} = at({src}, {from})"),
            Stmt::Store { dst, index, value, when } => format!("{}{dst}[{index}] = {value}", w(when)),
            Stmt::KvStore(k) => {
                let KvStore { dst, table, base, layer, head, pos, value, scale, quant, planes, when } = &**k;
                format!("{}{dst}[paged({table}, {base}, {layer}, {head}, {pos})] = kv({value}, {scale}, {quant}, {planes})", w(when))
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Head {
    pub width: u32,
    pub min_threads: u32,
    pub symbols: Vec<Symbol>,
    pub stmts: Vec<Stmt>,
}

impl Head {
    pub fn block(&self) -> u32 {
        self.width.max(self.min_threads)
    }
}

pub(crate) struct Env<'a> {
    pub(crate) kname: &'a str,
    pub(crate) vars: BTreeMap<String, Ty>,
    pub(crate) symbols: BTreeMap<&'a str, &'a Symbol>,
    pub(crate) params: BTreeMap<&'a str, &'a Param>,
}

fn sym_ty(t: SymTy) -> Ty {
    match t {
        SymTy::I32 => Ty::I32,
        SymTy::F32 => Ty::F32,
        SymTy::Bool => Ty::Bool,
    }
}

fn join(a: Ty, b: Ty) -> Ty {
    match (a, b) {
        (Ty::F32, _) | (_, Ty::F32) => Ty::F32,
        (Ty::Size, _) | (_, Ty::Size) => Ty::Size,
        _ => Ty::I32,
    }
}

impl Env<'_> {
    pub(crate) fn ty(&self, e: &Ex) -> Result<Ty, String> {
        Ok(match e {
            Ex::Int(_) => Ty::I32,
            Ex::Float(_) => Ty::F32,
            Ex::Name(n) => match n.as_str() {
                "i" | "row" | "grp" => Ty::I32,
                "true" | "false" => Ty::Bool,
                _ => {
                    if let Some(t) = self.vars.get(n) {
                        *t
                    } else if let Some(s) = self.symbols.get(n.as_str()) {
                        if s.table {
                            return Err(format!("{n} is a table, index it"));
                        }
                        sym_ty(s.ty)
                    } else if let Some(p) = self.params.get(n.as_str()) {
                        if p.role != Role::Value {
                            return Err(format!("{n} is a buffer, index it"));
                        }
                        match p.ty {
                            Scalar::F32 => Ty::F32,
                            Scalar::I32 | Scalar::U32 => Ty::I32,
                            t => return Err(format!("value param {n} of type {t:?} is not usable")),
                        }
                    } else {
                        return Err(format!("{n} is not defined"));
                    }
                }
            },
            Ex::Neg(a) => self.ty(a)?,
            Ex::Bin(op, a, b) => {
                let (x, y) = (self.ty(a)?, self.ty(b)?);
                if matches!(op, Bop::And | Bop::Or) && (x != Ty::Bool || y != Ty::Bool) {
                    return Err(format!("{} needs conditions on both sides", op.text()));
                }
                if !matches!(op, Bop::And | Bop::Or | Bop::Eq | Bop::Ne) && (x == Ty::Bool || y == Ty::Bool) {
                    return Err(format!("{} needs numbers", op.text()));
                }
                if op.compares() { Ty::Bool } else { join(x, y) }
            }
            Ex::Index(b, i) => {
                self.ty(i)?;
                if let Some(s) = self.symbols.get(b.as_str()) {
                    if !s.table {
                        return Err(format!("{b} is not a table"));
                    }
                    sym_ty(s.ty)
                } else if let Some(p) = self.params.get(b.as_str()) {
                    match p.ty {
                        Scalar::F32 => Ty::F32,
                        Scalar::I32 | Scalar::U32 => Ty::I32,
                        t => return Err(format!("buffer {b} of type {t:?} cannot be loaded")),
                    }
                } else {
                    return Err(format!("{b} is not a buffer or table"));
                }
            }
            Ex::Call(f, args) => {
                let want = |n: usize| if args.len() == n { Ok(()) } else { Err(format!("{f} takes {n} arguments")) };
                match f.as_str() {
                    "sin" | "cos" | "rsqrt" | "abs" | "tanh" => {
                        want(1)?;
                        self.ty(&args[0])?;
                        Ty::F32
                    }
                    "pow" | "min" | "max" => {
                        want(2)?;
                        join(self.ty(&args[0])?, self.ty(&args[1])?)
                    }
                    "mod" => {
                        want(2)?;
                        let (a, b) = (self.ty(&args[0])?, self.ty(&args[1])?);
                        if a == Ty::F32 || b == Ty::F32 {
                            return Err("mod needs integers".into());
                        }
                        join(a, b)
                    }
                    "f32" => {
                        want(1)?;
                        self.ty(&args[0])?;
                        Ty::F32
                    }
                    "size" => {
                        want(1)?;
                        self.ty(&args[0])?;
                        Ty::Size
                    }
                    "not" => {
                        want(1)?;
                        self.ty(&args[0])?;
                        Ty::Bool
                    }
                    "len" => {
                        want(1)?;
                        match &args[0] {
                            Ex::Name(t) if self.symbols.get(t.as_str()).is_some_and(|s| s.table) => Ty::I32,
                            _ => return Err("len takes a model table".into()),
                        }
                    }
                    "select" => {
                        want(3)?;
                        if self.ty(&args[0])? != Ty::Bool {
                            return Err("select needs a condition".into());
                        }
                        let (a, b) = (self.ty(&args[1])?, self.ty(&args[2])?);
                        if (a == Ty::Bool) != (b == Ty::Bool) {
                            return Err("select branches must both be conditions or both numbers".into());
                        }
                        if a == Ty::Bool { Ty::Bool } else { join(a, b) }
                    }
                    _ => return Err(format!("unknown function {f}")),
                }
            }
        })
    }
}

impl Head {
    pub(crate) fn env<'a>(&'a self, kname: &'a str, params: &'a [Param]) -> Env<'a> {
        Env { kname, vars: BTreeMap::new(), symbols: self.symbols.iter().map(|s| (s.name.as_str(), s)).collect(), params: params.iter().map(|p| (p.name, p)).collect() }
    }

    pub fn check(&self, params: &[Param]) -> Result<(), String> {
        self.render("check", params, "")?;
        let mut mem = Memory::default();
        let run = Run { head: self, params, mem: &mut mem, vars: vec![BTreeMap::new()], grp: 0, row: 0 };
        for s in &self.stmts {
            if let Stmt::Require { cond } = s {
                match run.eval(0, cond)? {
                    V::B(true) => {}
                    _ => return Err(format!("requirement not met: {cond}")),
                }
            }
        }
        Ok(())
    }

    pub fn has_sum(&self) -> bool {
        self.stmts.iter().any(|s| matches!(s, Stmt::Reduce { .. }))
    }

    pub fn describe(&self) -> String {
        use std::fmt::Write as _;
        let mut o = format!("head width={} min_threads={}", self.width, self.min_threads);
        for s in &self.symbols {
            let _ = write!(o, "\n    symbol {} {:?}{} = {:?}", s.name, s.ty, if s.table { format!("[{}]", s.pad) } else { String::new() }, s.values);
        }
        for s in &self.stmts {
            let _ = write!(o, "\n    {}", s.describe());
        }
        o
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum V {
    I(i64),
    F(f32),
    B(bool),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct KvRow {
    pub planes: Vec<Vec<f32>>,
    pub quantised: bool,
    pub scale: Option<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct Memory {
    pub floats: BTreeMap<String, Vec<f32>>,
    pub ints: BTreeMap<String, Vec<i32>>,
    pub values: BTreeMap<String, f64>,
    pub kv: BTreeMap<(String, i64, i64, i64), KvRow>,
}

pub fn f16_round(v: f32) -> f32 {
    if !v.is_finite() {
        return v;
    }
    let a = v.abs() as f64;
    let q = if a >= 2f64.powi(-14) { 2f64.powi(a.log2().floor() as i32 - 10) } else { 2f64.powi(-24) };
    let n = a / q;
    let r = n.floor();
    let r = if n - r > 0.5 || (n - r == 0.5 && r % 2.0 != 0.0) { r + 1.0 } else { r };
    ((r * q).min(65504.0) as f32).copysign(v)
}

struct Run<'a> {
    head: &'a Head,
    params: &'a [Param],
    mem: &'a mut Memory,
    vars: Vec<BTreeMap<String, V>>,
    grp: i64,
    row: i64,
}

impl Run<'_> {
    fn sym(&self, s: &Symbol, k: usize) -> V {
        match s.ty {
            SymTy::I32 => V::I(s.values[k] as i64),
            SymTy::F32 => V::F(s.values[k] as f32),
            SymTy::Bool => V::B(s.values[k] != 0.0),
        }
    }

    fn eval(&self, t: usize, e: &Ex) -> Result<V, String> {
        let f = |v: V| -> Result<f32, String> {
            Ok(match v {
                V::F(x) => x,
                V::I(x) => x as f32,
                V::B(_) => return Err("a condition used as a number".into()),
            })
        };
        let n = |v: V| -> Result<i64, String> {
            Ok(match v {
                V::I(x) => x,
                V::F(x) => x as i64,
                V::B(b) => b as i64,
            })
        };
        let b = |v: V| -> Result<bool, String> {
            match v {
                V::B(x) => Ok(x),
                _ => Err("a number used as a condition".into()),
            }
        };
        Ok(match e {
            Ex::Int(x) => V::I(*x),
            Ex::Float(x) => V::F(x.parse::<f64>().map_err(|e| e.to_string())? as f32),
            Ex::Name(x) => match x.as_str() {
                "i" => V::I(t as i64),
                "true" => V::B(true),
                "false" => V::B(false),
                "row" => V::I(self.row),
                "grp" => V::I(self.grp),
                _ => {
                    if let Some(v) = self.vars[t].get(x) {
                        *v
                    } else if let Some(s) = self.head.symbols.iter().find(|s| s.name == *x) {
                        self.sym(s, 0)
                    } else if let Some(p) = self.params.iter().find(|p| p.name == x) {
                        let v = *self.mem.values.get(x).ok_or_else(|| format!("no value for param {x}"))?;
                        if p.ty == Scalar::F32 { V::F(v as f32) } else { V::I(v as i64) }
                    } else {
                        return Err(format!("{x} is not defined"));
                    }
                }
            },
            Ex::Neg(a) => match self.eval(t, a)? {
                V::I(x) => V::I(-x),
                V::F(x) => V::F(-x),
                V::B(_) => return Err("negated a condition".into()),
            },
            Ex::Index(buf, i) => {
                let at = n(self.eval(t, i)?)?;
                if let Some(s) = self.head.symbols.iter().find(|s| s.name == *buf) {
                    let k = usize::try_from(at).ok().ok_or_else(|| format!("{buf}[{at}] is outside the table"))?;
                    let v = s.at(k).ok_or_else(|| format!("{buf}[{at}] is outside the table"))?;
                    match s.ty {
                        SymTy::I32 => V::I(v as i64),
                        SymTy::F32 => V::F(v as f32),
                        SymTy::Bool => V::B(v != 0.0),
                    }
                } else if let Some(v) = self.mem.floats.get(buf) {
                    V::F(*usize::try_from(at).ok().and_then(|k| v.get(k)).ok_or_else(|| format!("{buf}[{at}] is outside the buffer"))?)
                } else if let Some(v) = self.mem.ints.get(buf) {
                    V::I(*usize::try_from(at).ok().and_then(|k| v.get(k)).ok_or_else(|| format!("{buf}[{at}] is outside the buffer"))? as i64)
                } else {
                    return Err(format!("no buffer {buf}"));
                }
            }
            Ex::Bin(op, x, y) => {
                if matches!(op, Bop::And | Bop::Or) {
                    let l = b(self.eval(t, x)?)?;
                    return Ok(V::B(if *op == Bop::And { l && b(self.eval(t, y)?)? } else { l || b(self.eval(t, y)?)? }));
                }
                let (l, r) = (self.eval(t, x)?, self.eval(t, y)?);
                let float = matches!(l, V::F(_)) || matches!(r, V::F(_));
                if float {
                    let (l, r) = (f(l)?, f(r)?);
                    match op {
                        Bop::Add => V::F(l + r),
                        Bop::Sub => V::F(l - r),
                        Bop::Mul => V::F(l * r),
                        Bop::Div => V::F(l / r),
                        Bop::Rem | Bop::BitAnd | Bop::BitOr | Bop::BitXor | Bop::Shl | Bop::Shr => return Err(format!("{} needs integers", op.text())),
                        Bop::Lt => V::B(l < r),
                        Bop::Gt => V::B(l > r),
                        Bop::Le => V::B(l <= r),
                        Bop::Ge => V::B(l >= r),
                        Bop::Eq => V::B(l == r),
                        Bop::Ne => V::B(l != r),
                        Bop::And | Bop::Or => unreachable!("handled above"),
                    }
                } else {
                    let (l, r) = (n(l)?, n(r)?);
                    match op {
                        Bop::Add => V::I(l + r),
                        Bop::Sub => V::I(l - r),
                        Bop::Mul => V::I(l * r),
                        Bop::Div => V::I(l.checked_div(r).ok_or("division by zero")?),
                        Bop::Rem => V::I(l.checked_rem(r).ok_or("division by zero")?),
                        Bop::BitAnd => V::I(l & r),
                        Bop::BitOr => V::I(l | r),
                        Bop::BitXor => V::I(l ^ r),
                        Bop::Shl => V::I(l << r),
                        Bop::Shr => V::I(l >> r),
                        Bop::Lt => V::B(l < r),
                        Bop::Gt => V::B(l > r),
                        Bop::Le => V::B(l <= r),
                        Bop::Ge => V::B(l >= r),
                        Bop::Eq => V::B(l == r),
                        Bop::Ne => V::B(l != r),
                        Bop::And | Bop::Or => unreachable!("handled above"),
                    }
                }
            }
            Ex::Call(name, args) => match name.as_str() {
                "select" => {
                    if b(self.eval(t, &args[0])?)? {
                        self.eval(t, &args[1])?
                    } else {
                        self.eval(t, &args[2])?
                    }
                }
                "sin" => V::F(f(self.eval(t, &args[0])?)?.sin()),
                "cos" => V::F(f(self.eval(t, &args[0])?)?.cos()),
                "rsqrt" => V::F(1.0 / f(self.eval(t, &args[0])?)?.sqrt()),
                "tanh" => V::F(f(self.eval(t, &args[0])?)?.tanh()),
                "abs" => V::F(f(self.eval(t, &args[0])?)?.abs()),
                "pow" => V::F(f(self.eval(t, &args[0])?)?.powf(f(self.eval(t, &args[1])?)?)),
                "mod" => V::I(n(self.eval(t, &args[0])?)?.checked_rem(n(self.eval(t, &args[1])?)?).ok_or("division by zero")?),
                "f32" => V::F(f(self.eval(t, &args[0])?)?),
                "size" => V::I(n(self.eval(t, &args[0])?)?),
                "not" => V::B(!b(self.eval(t, &args[0])?)?),
                "len" => match &args[0] {
                    Ex::Name(s) => V::I(self.head.symbols.iter().find(|x| x.name == *s).map_or(0, |x| x.values.len() as i64)),
                    _ => return Err("len takes a model table".into()),
                },
                "min" | "max" => {
                    let (l, r) = (self.eval(t, &args[0])?, self.eval(t, &args[1])?);
                    let min = name == "min";
                    if matches!(l, V::F(_)) || matches!(r, V::F(_)) {
                        let (l, r) = (f(l)?, f(r)?);
                        V::F(if min { l.min(r) } else { l.max(r) })
                    } else {
                        let (l, r) = (n(l)?, n(r)?);
                        V::I(if min { l.min(r) } else { l.max(r) })
                    }
                }
                other => return Err(format!("unknown function {other}")),
            },
        })
    }

    fn each(&self, e: &Ex, threads: usize) -> Result<Vec<V>, String> {
        (0..threads).map(|t| self.eval(t, e)).collect()
    }

    fn zero(&self, e: &Ex) -> Result<V, String> {
        let mut env = self.head.env("run", self.params);
        for (name, v) in &self.vars[0] {
            env.vars.insert(
                name.clone(),
                match v {
                    V::F(_) => Ty::F32,
                    V::I(_) => Ty::I32,
                    V::B(_) => Ty::Bool,
                },
            );
        }
        Ok(match env.ty(e)? {
            Ty::F32 => V::F(0.0),
            Ty::Bool => V::B(false),
            Ty::I32 | Ty::Size | Ty::U32 | Ty::I64 | Ty::U64 => V::I(0),
            Ty::F64 => return Err("a head kernel holds no f64".into()),
        })
    }

    fn flag(&self, e: &Ex) -> Result<bool, String> {
        match self.eval(0, e)? {
            V::B(b) => Ok(b),
            _ => Err("a number used as a condition".into()),
        }
    }

    fn float(&self, v: V) -> Result<f32, String> {
        match v {
            V::F(x) => Ok(x),
            V::I(x) => Ok(x as f32),
            V::B(_) => Err("a condition used as a number".into()),
        }
    }

    fn whole(&self, v: V) -> i64 {
        match v {
            V::I(x) => x,
            V::F(x) => x as i64,
            V::B(b) => b as i64,
        }
    }

    fn step(&mut self, s: &Stmt, threads: usize) -> Result<(), String> {
        match s {
            Stmt::Require { .. } => {}
            Stmt::Let { name, value, when } => {
                for t in 0..threads {
                    if let Some(w) = when
                        && !matches!(self.eval(t, w)?, V::B(true))
                    {
                        let z = self.zero(value)?;
                        self.vars[t].insert(name.clone(), z);
                        continue;
                    }
                    let v = self.eval(t, value)?;
                    self.vars[t].insert(name.clone(), v);
                }
            }
            Stmt::Reduce { name, max, value, when } => {
                let on = match when {
                    Some(w) => self.flag(w)?,
                    None => true,
                };
                let r = if on {
                    let xs: Vec<f32> = self.each(value, threads)?.into_iter().map(|v| self.float(v)).collect::<Result<_, _>>()?;
                    if *max { xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) } else { xs.iter().copied().sum() }
                } else {
                    0.0
                };
                for slot in self.vars.iter_mut().take(threads) {
                    slot.insert(name.clone(), V::F(r));
                }
            }
            Stmt::Exchange { name, src, from } => {
                let shared: Vec<V> = (0..threads).map(|t| self.vars[t].get(src).copied().ok_or_else(|| format!("{src} is not defined"))).collect::<Result<_, _>>()?;
                for t in 0..threads {
                    let at = self.whole(self.eval(t, from)?);
                    let v = *usize::try_from(at).ok().and_then(|k| shared.get(k)).ok_or_else(|| format!("at({src}, {at}) is outside the block"))?;
                    self.vars[t].insert(name.clone(), v);
                }
            }
            Stmt::Store { dst, index, value, when } => {
                for t in 0..threads {
                    if let Some(w) = when
                        && !matches!(self.eval(t, w)?, V::B(true))
                    {
                        continue;
                    }
                    let at = self.whole(self.eval(t, index)?);
                    let v = self.float(self.eval(t, value)?)?;
                    let buf = self.mem.floats.get_mut(dst).ok_or_else(|| format!("no buffer {dst}"))?;
                    let slot = usize::try_from(at).ok().filter(|k| *k < buf.len()).ok_or_else(|| format!("{dst}[{at}] is outside the buffer"))?;
                    buf[slot] = v;
                }
            }
            Stmt::KvStore(k) => {
                let KvStore { dst, layer, head, pos, value, scale, quant, planes, when, .. } = &**k;
                for t in 0..threads {
                    if let Some(w) = when
                        && !matches!(self.eval(t, w)?, V::B(true))
                    {
                        continue;
                    }
                    let key = (dst.clone(), self.whole(self.eval(t, layer)?), self.whole(self.eval(t, head)?), self.whole(self.eval(t, pos)?));
                    let v = self.float(self.eval(t, value)?)?;
                    let sc = self.float(self.eval(t, scale)?)?;
                    let q = matches!(self.eval(t, quant)?, V::B(true));
                    let np = self.whole(self.eval(t, planes)?) as usize;
                    let width = self.head.width as usize;
                    let row = self.mem.kv.entry(key).or_default();
                    if q {
                        row.quantised = true;
                        row.planes.resize(1, vec![0.0; width]);
                        row.planes[0][t] = crate::expr::e4m3_round((v / sc) as f64) as f32;
                        if t == 0 {
                            row.scale = Some(sc);
                        }
                    } else {
                        let hi = f16_round(v);
                        let lo = f16_round(v - hi);
                        row.planes.resize(np, vec![0.0; width]);
                        row.planes[0][t] = hi;
                        if np == 2 {
                            row.planes[1][t] = lo;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl Head {
    pub fn run(&self, params: &[Param], grp: i64, row: i64, mem: &mut Memory) -> Result<(), String> {
        self.check(params)?;
        let threads = self.block() as usize;
        let mut r = Run { head: self, params, mem, vars: vec![BTreeMap::new(); threads], grp, row };
        for s in &self.stmts {
            r.step(s, threads)?;
        }
        Ok(())
    }
}
