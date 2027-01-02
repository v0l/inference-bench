mod cpu;

use crate::expr::Expr;
use crate::stmt::{Bop, Ex};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub v: Vec<f32>,
}

impl Tensor {
    pub fn new(dims: &[usize], v: Vec<f32>) -> Result<Tensor, String> {
        let dims = if dims.is_empty() { vec![1] } else { dims.to_vec() };
        if dims.iter().product::<usize>() != v.len() {
            return Err(format!("{} values for a tensor of {dims:?}", v.len()));
        }
        Ok(Tensor { dims, v })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Axis {
    pub name: String,
    pub extent: Ex,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Read {
    pub buf: String,
    pub at: Vec<Ex>,
    pub under: Vec<Axis>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fold {
    Sum,
    Max,
}

impl Fold {
    pub fn start(self) -> f32 {
        match self {
            Fold::Sum => 0.0,
            Fold::Max => f32::MIN,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Reduce {
    pub fold: Fold,
    pub axes: Vec<Axis>,
    pub value: Expr,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Nest {
    pub text: String,
    pub axes: Vec<Axis>,
    pub out: Read,
    pub reads: Vec<Read>,
    pub reduces: Vec<Reduce>,
    pub dims: Vec<(String, usize)>,
    pub value: Expr,
}

pub trait Scope: Sync {
    fn tensor(&self, name: &str) -> Option<&Tensor>;
    fn symbol(&self, name: &str) -> Option<f64>;
}

pub fn read_name(i: usize) -> String {
    format!("rd{i}")
}

pub fn reduce_name(i: usize) -> String {
    format!("sm{i}")
}

pub fn dim_name(i: usize) -> String {
    format!("dim{i}")
}

fn closing(text: &str, open: usize) -> Result<usize, String> {
    let mut depth = 0i32;
    for (i, c) in text[open..].char_indices() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return Ok(open + i);
        }
    }
    Err(format!("an unclosed bracket in {text:?}"))
}

fn split(text: &str, by: char) -> Vec<&str> {
    let (mut depth, mut from, mut out) = (0i32, 0, Vec::new());
    for (i, c) in text.char_indices() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            c if c == by && depth == 0 => {
                out.push(text[from..i].trim());
                from = i + 1;
            }
            _ => {}
        }
    }
    out.push(text[from..].trim());
    out
}

#[derive(Default)]
struct Parser {
    reads: Vec<Read>,
    reduces: Vec<Reduce>,
    dims: Vec<(String, usize)>,
    folding: bool,
    under: Vec<Axis>,
}

fn named<T: PartialEq>(list: &mut Vec<T>, item: T) -> usize {
    list.iter().position(|x| *x == item).unwrap_or_else(|| {
        list.push(item);
        list.len() - 1
    })
}

impl Parser {
    fn axes(&mut self, text: &str) -> Result<Vec<Axis>, String> {
        split(text, ',')
            .into_iter()
            .map(|a| {
                let (name, extent) = a.split_once('<').ok_or_else(|| format!("axis {a:?} is not name < extent"))?;
                Ok(Axis { name: name.trim().to_string(), extent: self.index(extent)? })
            })
            .collect()
    }

    fn index(&mut self, text: &str) -> Result<Ex, String> {
        let text = self.scan(text, false)?;
        Ex::parse(&text)
    }

    fn read(&mut self, buf: &str, inside: &str) -> Result<Read, String> {
        Ok(Read { buf: buf.to_string(), at: split(inside, ',').into_iter().map(|i| self.index(i)).collect::<Result<_, _>>()?, under: self.under.clone() })
    }

    fn scan(&mut self, text: &str, value: bool) -> Result<String, String> {
        let b = text.as_bytes();
        let (mut i, mut out) = (0, String::new());
        while i < b.len() {
            let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_' || c == b'.';
            if !word(b[i]) {
                out.push(text[i..].chars().next().unwrap_or(' '));
                i += text[i..].chars().next().map_or(1, char::len_utf8);
                continue;
            }
            let end = (i..b.len()).find(|j| !word(b[*j])).unwrap_or(b.len());
            let name = &text[i..end];
            let next = b.get(end).copied();
            if b[i].is_ascii_digit() || !matches!(next, Some(b'[' | b'(')) {
                out.push_str(name);
                i = end;
                continue;
            }
            let close = closing(text, end)?;
            let inside = &text[end + 1..close];
            i = close + 1;
            match (next, name) {
                (Some(b'['), _) if value => {
                    let read = self.read(name, inside)?;
                    out.push_str(&read_name(named(&mut self.reads, read)));
                }
                (Some(b'['), _) => out.push_str(&format!("{name}[{}]", self.scan(inside, false)?)),
                (_, "dim") => {
                    let (buf, d) = inside.split_once(',').ok_or_else(|| format!("dim({inside}) is not dim(buffer, axis)"))?;
                    let d = d.trim().parse().map_err(|_| format!("dim({inside}) names no axis number"))?;
                    out.push_str(&dim_name(named(&mut self.dims, (buf.trim().to_string(), d))));
                }
                (_, "sum" | "max") if value && split(inside, ':').len() == 2 => {
                    let parts = split(inside, ':');
                    let axes = self.axes(parts[0])?;
                    if std::mem::replace(&mut self.folding, true) {
                        return Err(format!("a reduction inside a reduction in {text:?}"));
                    }
                    self.under = axes.clone();
                    let inner = self.scan(parts[1], true)?;
                    self.under.clear();
                    self.folding = false;
                    let made = Reduce { fold: if name == "sum" { Fold::Sum } else { Fold::Max }, axes, value: Expr::parse(&inner)? };
                    out.push_str(&reduce_name(named(&mut self.reduces, made)));
                }
                _ => out.push_str(&format!("{name}({})", self.scan(inside, value)?)),
            }
        }
        Ok(out)
    }
}

pub fn expand(text: &str, functions: &BTreeMap<String, String>) -> Result<String, String> {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.';
    let mut text = text.to_string();
    for _ in 0..64 {
        let hit = functions.iter().find_map(|(name, body)| {
            let open = format!("{name}(");
            text.match_indices(&open).find(|(i, _)| !text[..*i].ends_with(word)).map(|(i, _)| (i, i + name.len(), body))
        });
        let Some((from, open, body)) = hit else { return Ok(text) };
        let close = closing(&text, open)?;
        let arg = format!("({})", &text[open + 1..close]);
        let mut made = String::from("(");
        let mut last = ' ';
        for (i, c) in body.char_indices() {
            if c == 'x' && !word(last) && !body[i + 1..].starts_with(word) {
                made.push_str(&arg);
            } else {
                made.push(c);
            }
            last = c;
        }
        made.push(')');
        text.replace_range(from..=close, &made);
    }
    Err(format!("the functions in {text:?} never end"))
}

impl Nest {
    pub fn parse(text: &str) -> Result<Nest, String> {
        let bad = |e: String| format!("{text:?}: {e}");
        let body = text.trim().strip_prefix("for ").ok_or_else(|| bad("a nest starts with for".into()))?;
        let (axes, rest) = body.split_once(':').ok_or_else(|| bad("no : after the axes".into()))?;
        let (out, value) = rest.split_once(" = ").ok_or_else(|| bad("no = after the output".into()))?;
        let mut p = Parser::default();
        let axes = p.axes(axes).map_err(bad)?;
        let out = out.trim();
        let (buf, inside) = out.strip_suffix(']').and_then(|o| o.split_once('[')).ok_or_else(|| bad("the output is not name[index]".into()))?;
        let out = p.read(buf, inside).map_err(bad)?;
        let value = p.scan(value, true).and_then(|v| Expr::parse(&v)).map_err(bad)?;
        let nest = Nest { text: text.to_string(), axes, out, reads: p.reads, reduces: p.reduces, dims: p.dims, value };
        nest.check_names().map_err(bad)?;
        Ok(nest)
    }

    fn check_names(&self) -> Result<(), String> {
        let twice = |axes: &[Axis]| axes.iter().enumerate().find(|(i, a)| axes[..*i].iter().any(|b| b.name == a.name)).map(|(_, a)| a.name.clone());
        let whole = |r: &Reduce| [self.axes.as_slice(), r.axes.as_slice()].concat();
        match twice(&self.axes).or_else(|| self.reduces.iter().find_map(|r| twice(&whole(r)))) {
            Some(name) => Err(format!("axis {name} is used twice")),
            None => Ok(()),
        }
    }

    pub fn buffers(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut add = |n: &str| {
            if !out.iter().any(|o| o == n) {
                out.push(n.to_string());
            }
        };
        self.reads.iter().for_each(|r| add(&r.buf));
        for e in self.indices() {
            gathers(e, &mut add);
        }
        self.dims.iter().for_each(|d| add(&d.0));
        out
    }

    fn indices(&self) -> impl Iterator<Item = &Ex> {
        let extents = self.axes.iter().chain(self.reduces.iter().flat_map(|r| &r.axes)).map(|a| &a.extent);
        extents.chain(self.out.at.iter()).chain(self.reads.iter().flat_map(|r| &r.at))
    }

    pub fn symbols(&self) -> Vec<String> {
        let mut names = Vec::new();
        self.value.names(&mut names);
        self.reduces.iter().for_each(|r| r.value.names(&mut names));
        self.indices().for_each(|e| ex_names(e, &mut names));
        let own = |n: &str| {
            self.axes.iter().chain(self.reduces.iter().flat_map(|r| &r.axes)).any(|a| a.name == n)
                || (0..self.reads.len()).any(|i| read_name(i) == n)
                || (0..self.reduces.len()).any(|i| reduce_name(i) == n)
        };
        names.retain(|n| !own(n));
        names.sort();
        names.dedup();
        names
    }

    pub fn integer_symbols(&self) -> Vec<String> {
        let mut names: Vec<String> = (0..self.dims.len()).map(dim_name).collect();
        self.indices().for_each(|e| ex_names(e, &mut names));
        names
    }

    pub fn bind<'a>(&'a self, scope: &'a dyn Scope) -> Result<Bound<'a>, String> {
        Bound::new(self, scope).map_err(|e| format!("{:?}: {e}", self.text))
    }

    pub fn eval(&self, scope: &dyn Scope) -> Result<Tensor, String> {
        self.bind(scope)?.reference().map_err(|e| format!("{:?}: {e}", self.text))
    }

    pub fn run(&self, scope: &dyn Scope) -> Result<Tensor, String> {
        self.bind(scope)?.run().map_err(|e| format!("{:?}: {e}", self.text))
    }
}

fn gathers(e: &Ex, add: &mut dyn FnMut(&str)) {
    match e {
        Ex::Index(buf, i) => {
            add(buf);
            gathers(i, add);
        }
        Ex::Neg(a) => gathers(a, add),
        Ex::Bin(_, a, b) => {
            gathers(a, add);
            gathers(b, add);
        }
        Ex::Call(_, args) => args.iter().for_each(|a| gathers(a, add)),
        _ => {}
    }
}

fn ex_names(e: &Ex, out: &mut Vec<String>) {
    match e {
        Ex::Name(n) => out.push(n.clone()),
        Ex::Neg(a) | Ex::Index(_, a) => ex_names(a, out),
        Ex::Bin(_, a, b) => {
            ex_names(a, out);
            ex_names(b, out);
        }
        Ex::Call(_, args) => args.iter().for_each(|a| ex_names(a, out)),
        Ex::Int(_) | Ex::Float(_) => {}
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Ix<'a> {
    Lit(i64),
    Axis(usize),
    Bin(Bop, Box<Ix<'a>>, Box<Ix<'a>>),
    Min(Box<Ix<'a>>, Box<Ix<'a>>),
    Max(Box<Ix<'a>>, Box<Ix<'a>>),
    Select(Box<[Ix<'a>; 3]>),
    Gather(&'a Tensor, Box<Ix<'a>>),
}

fn apply(op: Bop, a: i64, b: i64) -> i64 {
    match op {
        Bop::Add => a + b,
        Bop::Sub => a - b,
        Bop::Mul => a * b,
        Bop::Div => a.checked_div(b).unwrap_or(-1),
        Bop::Rem => a.checked_rem(b).unwrap_or(-1),
        Bop::Lt => i64::from(a < b),
        Bop::Gt => i64::from(a > b),
        Bop::Le => i64::from(a <= b),
        Bop::Ge => i64::from(a >= b),
        Bop::Eq => i64::from(a == b),
        Bop::Ne => i64::from(a != b),
        Bop::And => i64::from(a != 0 && b != 0),
        Bop::Or => i64::from(a != 0 || b != 0),
    }
}

impl Ix<'_> {
    pub(crate) fn at(&self, vars: &[i64]) -> i64 {
        match self {
            Ix::Lit(v) => *v,
            Ix::Axis(i) => vars[*i],
            Ix::Bin(op, a, b) => apply(*op, a.at(vars), b.at(vars)),
            Ix::Min(a, b) => a.at(vars).min(b.at(vars)),
            Ix::Max(a, b) => a.at(vars).max(b.at(vars)),
            Ix::Select(s) => {
                if s[0].at(vars) != 0 {
                    s[1].at(vars)
                } else {
                    s[2].at(vars)
                }
            }
            Ix::Gather(t, i) => usize::try_from(i.at(vars)).ok().and_then(|i| t.v.get(i)).map_or(-1, |v| *v as i64),
        }
    }

    fn uses(&self, axis: usize) -> bool {
        match self {
            Ix::Lit(_) => false,
            Ix::Axis(a) => *a == axis,
            Ix::Bin(_, a, b) | Ix::Min(a, b) | Ix::Max(a, b) => a.uses(axis) || b.uses(axis),
            Ix::Select(s) => s.iter().any(|a| a.uses(axis)),
            Ix::Gather(_, a) => a.uses(axis),
        }
    }

    pub(crate) fn slope(&self, axis: usize) -> Option<i64> {
        if !self.uses(axis) {
            return Some(0);
        }
        match self {
            Ix::Axis(_) => Some(1),
            Ix::Bin(Bop::Add, a, b) => Some(a.slope(axis)? + b.slope(axis)?),
            Ix::Bin(Bop::Sub, a, b) => Some(a.slope(axis)? - b.slope(axis)?),
            Ix::Bin(Bop::Mul, a, b) => match (a.as_ref(), b.as_ref()) {
                (Ix::Lit(k), x) | (x, Ix::Lit(k)) => Some(k * x.slope(axis)?),
                _ => None,
            },
            _ => None,
        }
    }
}

pub(crate) struct Place<'a> {
    pub data: &'a [f32],
    pub sizes: Vec<i64>,
    pub strides: Vec<i64>,
    pub at: Vec<Ix<'a>>,
}

impl Place<'_> {
    fn get(&self, vars: &[i64]) -> f32 {
        let mut off = 0;
        for ((ix, n), s) in self.at.iter().zip(&self.sizes).zip(&self.strides) {
            let i = ix.at(vars);
            if i < 0 || i >= *n {
                return 0.0;
            }
            off += i * s;
        }
        self.data[off as usize]
    }
}

pub(crate) fn strides(sizes: &[i64]) -> Vec<i64> {
    (0..sizes.len()).map(|d| sizes[d + 1..].iter().product()).collect()
}

pub(crate) struct Fused<'a> {
    pub fold: Fold,
    pub axes: std::ops::Range<usize>,
    pub value: &'a Expr,
}

pub struct Bound<'a> {
    pub(crate) nest: &'a Nest,
    pub(crate) scope: &'a dyn Scope,
    pub(crate) names: Vec<&'a str>,
    pub(crate) extents: Vec<i64>,
    pub(crate) outer: usize,
    pub(crate) reads: Vec<Place<'a>>,
    pub(crate) folds: Vec<Fused<'a>>,
    pub(crate) out_at: Vec<Ix<'a>>,
    pub out_dims: Vec<usize>,
}

impl<'a> Bound<'a> {
    fn new(nest: &'a Nest, scope: &'a dyn Scope) -> Result<Bound<'a>, String> {
        let mut b = Bound { nest, scope, names: Vec::new(), extents: Vec::new(), outer: nest.axes.len(), reads: Vec::new(), folds: Vec::new(), out_at: Vec::new(), out_dims: Vec::new() };
        for a in &nest.axes {
            b.axis(a)?;
        }
        let mut ranges: Vec<(&[Axis], std::ops::Range<usize>)> = vec![(&[], b.outer..b.outer)];
        for r in &nest.reduces {
            let axes = match ranges.iter().find(|(a, _)| *a == r.axes.as_slice()) {
                Some((_, range)) => range.clone(),
                None => {
                    let from = b.names.len();
                    for a in &r.axes {
                        b.axis(a)?;
                    }
                    ranges.push((&r.axes, from..b.names.len()));
                    from..b.names.len()
                }
            };
            b.folds.push(Fused { fold: r.fold, axes, value: &r.value });
        }
        for r in &nest.reads {
            let t = scope.tensor(&r.buf).ok_or_else(|| format!("nothing wrote {}", r.buf))?;
            if t.dims.len() != r.at.len() {
                return Err(format!("{} is {:?}, it is read with {} indices", r.buf, t.dims, r.at.len()));
            }
            let sizes: Vec<i64> = t.dims.iter().map(|d| *d as i64).collect();
            let inner = ranges.iter().find(|(a, _)| *a == r.under.as_slice()).map_or(0..0, |(_, range)| range.clone());
            let at = r.at.iter().map(|e| b.index(e, &inner)).collect::<Result<_, _>>()?;
            b.reads.push(Place { data: &t.v, strides: strides(&sizes), sizes, at });
        }
        b.out_at = nest.out.at.iter().map(|e| b.index(e, &(0..0))).collect::<Result<_, _>>()?;
        let last: Vec<i64> = b.extents.iter().map(|e| (e - 1).max(0)).collect();
        b.out_dims = b.out_at.iter().map(|ix| usize::try_from(ix.at(&last) + 1).map_err(|_| format!("{} is written before its start", nest.out.buf))).collect::<Result<_, _>>()?;
        Ok(b)
    }

    fn axis(&mut self, a: &'a Axis) -> Result<(), String> {
        let n = self.index(&a.extent, &(0..0))?.at(&vec![0; self.names.len()]);
        if n < 0 {
            return Err(format!("axis {} has extent {n}", a.name));
        }
        self.names.push(&a.name);
        self.extents.push(n);
        Ok(())
    }

    pub fn points(&self) -> usize {
        self.extents[..self.outer].iter().product::<i64>() as usize
    }

    pub fn dims_of(&self, buf: &str) -> Result<&[usize], String> {
        self.scope.tensor(buf).map(|t| t.dims.as_slice()).ok_or_else(|| format!("nothing wrote {buf}"))
    }

    pub(crate) fn symbol(&self, name: &str) -> Result<f64, String> {
        if let Some((buf, d)) = name.strip_prefix("dim").and_then(|i| i.parse::<usize>().ok()).and_then(|i| self.nest.dims.get(i)) {
            let t = self.scope.tensor(buf).ok_or_else(|| format!("nothing wrote {buf}"))?;
            return t.dims.get(*d).map(|n| *n as f64).ok_or_else(|| format!("{buf} is {:?}, it has no axis {d}", t.dims));
        }
        self.scope.symbol(name).ok_or_else(|| format!("{name} is not defined"))
    }

    fn index(&self, e: &Ex, inner: &std::ops::Range<usize>) -> Result<Ix<'a>, String> {
        let of = |e: &Ex| self.index(e, inner).map(Box::new);
        let made = match e {
            Ex::Int(v) => Ix::Lit(*v),
            Ex::Name(n) => {
                let find = |r: std::ops::Range<usize>| r.into_iter().find(|i| self.names.get(*i) == Some(&n.as_str()));
                match find(inner.clone()).or_else(|| find(0..self.outer.min(self.names.len()))) {
                    Some(i) => Ix::Axis(i),
                    None => {
                        let v = self.symbol(n)?;
                        if v.fract() != 0.0 {
                            return Err(format!("{n} is {v}, not a whole number"));
                        }
                        Ix::Lit(v as i64)
                    }
                }
            }
            Ex::Neg(a) => Ix::Bin(Bop::Sub, Box::new(Ix::Lit(0)), of(a)?),
            Ex::Bin(op, a, b) => Ix::Bin(*op, of(a)?, of(b)?),
            Ex::Call(f, args) => match (f.as_str(), args.as_slice()) {
                ("min", [a, b]) => Ix::Min(of(a)?, of(b)?),
                ("max", [a, b]) => Ix::Max(of(a)?, of(b)?),
                ("select", [c, a, b]) => Ix::Select(Box::new([*of(c)?, *of(a)?, *of(b)?])),
                _ => return Err(format!("index function {f} is not known")),
            },
            Ex::Index(buf, i) => Ix::Gather(self.scope.tensor(buf).ok_or_else(|| format!("nothing wrote {buf}"))?, of(i)?),
            Ex::Float(t) => return Err(format!("{t} is not a whole index")),
        };
        Ok(match &made {
            Ix::Bin(_, a, b) if matches!((a.as_ref(), b.as_ref()), (Ix::Lit(_), Ix::Lit(_))) => Ix::Lit(made.at(&[])),
            _ => made,
        })
    }

    fn reference(&self) -> Result<Tensor, String> {
        let mut out = vec![0f32; self.out_dims.iter().product()];
        let step = strides(&self.out_dims.iter().map(|d| *d as i64).collect::<Vec<_>>());
        let mut vars = vec![0i64; self.names.len()];
        let mut failed = None;
        each(&self.extents, 0..self.outer, &mut vars, &mut |vars| {
            let mut sums = Vec::new();
            for f in &self.folds {
                let mut acc = if f.fold == Fold::Sum { 0.0 } else { f64::MIN };
                each(&self.extents, f.axes.clone(), vars, &mut |vars| match self.scalar(f.value, vars, &[], &f.axes) {
                    Ok(v) if f.fold == Fold::Sum => acc += v,
                    Ok(v) => acc = acc.max(v),
                    Err(e) => failed = Some(e),
                });
                sums.push(acc);
            }
            match self.scalar(&self.nest.value, vars, &sums, &(0..0)) {
                Ok(v) => out[self.out_at.iter().zip(&step).map(|(i, s)| i.at(vars) * s).sum::<i64>() as usize] = v as f32,
                Err(e) => failed = Some(e),
            }
        });
        failed.map_or_else(|| Tensor::new(&self.out_dims, out), Err)
    }

    fn scalar(&self, e: &Expr, vars: &[i64], sums: &[f64], inner: &std::ops::Range<usize>) -> Result<f64, String> {
        let numbered = |n: &str, p: &str| n.strip_prefix(p).and_then(|i| i.parse::<usize>().ok());
        e.eval(&|n| {
            if let Some(r) = numbered(n, "rd").and_then(|i| self.reads.get(i)) {
                return Some(f64::from(r.get(vars)));
            }
            if let Some(s) = numbered(n, "sm").and_then(|i| sums.get(i)) {
                return Some(*s);
            }
            let axis = inner.clone().chain(0..self.outer).find(|i| self.names[*i] == n);
            axis.map(|i| vars[i] as f64).or_else(|| self.symbol(n).ok())
        })
        .ok_or_else(|| format!("{e} does not evaluate"))
    }
}

pub(crate) fn each(extents: &[i64], axes: std::ops::Range<usize>, vars: &mut [i64], f: &mut dyn FnMut(&mut [i64])) {
    if axes.is_empty() {
        return f(vars);
    }
    for i in 0..extents[axes.start] {
        vars[axes.start] = i;
        each(extents, axes.start + 1..axes.end, vars, f);
    }
}
