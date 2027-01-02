use crate::expr::Expr;
use crate::layout::{Layout, Nest};
use crate::stmt::{Ex, Ty};
use std::fmt;

pub mod flow;
pub mod fuse;
pub mod gemm;
pub mod gemv;
pub mod interp;
pub mod lift;
pub mod pass;
pub mod typed;
pub mod value;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ix {
    Var(String),
    Lit(i64),
    Add(Box<Ix>, Box<Ix>),
    Mul(Box<Ix>, i64),
    Div(Box<Ix>, i64),
    Mod(Box<Ix>, i64),
    Quot(Box<Ix>, Box<Ix>),
    Min(Box<Ix>, Box<Ix>),
    Value(Box<Ex>),
}

impl Ix {
    pub fn var(name: &str) -> Ix {
        Ix::Var(name.to_string())
    }

    pub fn lit(v: i64) -> Ix {
        Ix::Lit(v)
    }

    pub fn value(e: Ex) -> Ix {
        Ix::Value(Box::new(e))
    }

    pub fn plus(self, other: Ix) -> Ix {
        match (self, other) {
            (Ix::Lit(0), b) => b,
            (a, Ix::Lit(0)) => a,
            (Ix::Lit(a), Ix::Lit(b)) => Ix::Lit(a + b),
            (Ix::Add(a, b), Ix::Lit(c)) if matches!(*b, Ix::Lit(_)) => a.plus(Ix::Lit(b.lit_value().unwrap_or(0) + c)),
            (a, b) => Ix::Add(Box::new(a), Box::new(b)),
        }
    }

    pub fn times(self, c: i64) -> Ix {
        match self {
            _ if c == 0 => Ix::Lit(0),
            a if c == 1 => a,
            Ix::Lit(a) => Ix::Lit(a * c),
            a => Ix::Mul(Box::new(a), c),
        }
    }

    pub fn over(self, c: i64) -> Ix {
        match self {
            a if c == 1 => a,
            Ix::Lit(a) => Ix::Lit(a / c),
            a => Ix::Div(Box::new(a), c),
        }
    }

    pub fn modulo(self, c: i64) -> Ix {
        match self {
            _ if c == 1 => Ix::Lit(0),
            Ix::Lit(a) => Ix::Lit(a % c),
            a => Ix::Mod(Box::new(a), c),
        }
    }

    pub fn quot(self, d: Ix) -> Ix {
        match (self, d) {
            (a, Ix::Lit(1)) => a,
            (a, Ix::Lit(c)) if c > 0 => a.over(c),
            (a, d) => Ix::Quot(Box::new(a), Box::new(d)),
        }
    }

    pub fn min(self, b: Ix) -> Ix {
        match (self, b) {
            (Ix::Lit(a), Ix::Lit(b)) => Ix::Lit(a.min(b)),
            (a, b) => Ix::Min(Box::new(a), Box::new(b)),
        }
    }

    pub fn minus(self, b: Ix) -> Ix {
        self.plus(b.times(-1))
    }

    pub fn uses(&self, name: &str) -> bool {
        match self {
            Ix::Var(n) => n == name,
            Ix::Lit(_) => false,
            Ix::Value(e) => {
                let mut names = Vec::new();
                value::names(e, &mut names);
                names.iter().any(|n| n == name)
            }
            Ix::Add(a, b) | Ix::Quot(a, b) | Ix::Min(a, b) => a.uses(name) || b.uses(name),
            Ix::Mul(a, _) | Ix::Div(a, _) | Ix::Mod(a, _) => a.uses(name),
        }
    }

    pub fn subst(&self, name: &str, with: &Ix) -> Ix {
        match self {
            Ix::Var(n) if n == name => with.clone(),
            Ix::Var(_) | Ix::Lit(_) => self.clone(),
            Ix::Value(e) => match with {
                Ix::Var(v) => Ix::value(value::subst(e, name, &Ex::Name(v.clone()))),
                Ix::Lit(v) => Ix::value(value::subst(e, name, &Ex::Int(*v))),
                Ix::Value(w) => Ix::value(value::subst(e, name, w)),
                _ => self.clone(),
            },
            Ix::Add(a, b) => a.subst(name, with).plus(b.subst(name, with)),
            Ix::Quot(a, b) => a.subst(name, with).quot(b.subst(name, with)),
            Ix::Min(a, b) => a.subst(name, with).min(b.subst(name, with)),
            Ix::Mul(a, c) => a.subst(name, with).times(*c),
            Ix::Div(a, c) => a.subst(name, with).over(*c),
            Ix::Mod(a, c) => a.subst(name, with).modulo(*c),
        }
    }

    pub fn replace(&self, from: &Ix, to: &Ix) -> Ix {
        if self == from {
            return to.clone();
        }
        match self {
            Ix::Var(_) | Ix::Lit(_) | Ix::Value(_) => self.clone(),
            Ix::Add(a, b) => a.replace(from, to).plus(b.replace(from, to)),
            Ix::Quot(a, b) => a.replace(from, to).quot(b.replace(from, to)),
            Ix::Min(a, b) => a.replace(from, to).min(b.replace(from, to)),
            Ix::Mul(a, c) => a.replace(from, to).times(*c),
            Ix::Div(a, c) => a.replace(from, to).over(*c),
            Ix::Mod(a, c) => a.replace(from, to).modulo(*c),
        }
    }

    pub fn unify(&self, a: &Ix, hole: &str) -> Option<Option<Ix>> {
        let both = |x: Option<Option<Ix>>, y: Option<Option<Ix>>| match (x?, y?) {
            (Some(u), Some(v)) => (u == v).then_some(Some(u)),
            (u, v) => Some(u.or(v)),
        };
        match (self, a) {
            (Ix::Var(n), _) if n == hole => Some(Some(a.clone())),
            (Ix::Add(p1, p2), Ix::Add(a1, a2)) | (Ix::Min(p1, p2), Ix::Min(a1, a2)) | (Ix::Quot(p1, p2), Ix::Quot(a1, a2)) => both(p1.unify(a1, hole), p2.unify(a2, hole)),
            (Ix::Mul(p1, c), Ix::Mul(a1, d)) | (Ix::Div(p1, c), Ix::Div(a1, d)) | (Ix::Mod(p1, c), Ix::Mod(a1, d)) if c == d => p1.unify(a1, hole),
            _ => (self == a).then_some(None),
        }
    }

    pub fn lit_value(&self) -> Option<i64> {
        match self {
            Ix::Lit(v) => Some(*v),
            _ => None,
        }
    }

    pub fn from_layout(l: &Layout, var: &str) -> Ix {
        let leaves = l.leaves();
        let count = leaves.len();
        let mut out = Ix::lit(0);
        let mut div = 1i64;
        for (j, (s, d)) in leaves.into_iter().enumerate() {
            if s > 1 && d != 0 {
                let mut v = Ix::var(var).over(div);
                if j + 1 < count {
                    v = v.modulo(s as i64);
                }
                out = out.plus(v.times(d as i64));
            }
            div *= s as i64;
        }
        out
    }

    pub fn eval(&self, env: &dyn Fn(&str) -> Option<i64>) -> Result<i64, String> {
        Ok(match self {
            Ix::Var(n) => env(n).ok_or_else(|| format!("index name {n:?} is not bound"))?,
            Ix::Lit(v) => *v,
            Ix::Add(a, b) => a.eval(env)? + b.eval(env)?,
            Ix::Mul(a, c) => a.eval(env)? * c,
            Ix::Div(a, c) => a.eval(env)?.div_euclid(*c),
            Ix::Mod(a, c) => a.eval(env)?.rem_euclid(*c),
            Ix::Quot(a, d) => {
                let d = d.eval(env)?;
                if d <= 0 {
                    return Err(format!("index {self} divides by {d}"));
                }
                a.eval(env)?.div_euclid(d)
            }
            Ix::Min(a, b) => a.eval(env)?.min(b.eval(env)?),
            Ix::Value(e) => return Err(format!("index {e} is a typed value, it needs the registers")),
        })
    }

    fn prec(&self) -> u8 {
        match self {
            Ix::Add(..) => 1,
            Ix::Mul(..) | Ix::Div(..) | Ix::Mod(..) | Ix::Quot(..) => 2,
            Ix::Var(_) | Ix::Lit(_) | Ix::Min(..) => 3,
            Ix::Value(_) => 0,
        }
    }
}

impl fmt::Display for Ix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let wrap = |a: &Ix| if a.prec() < 2 { format!("({a})") } else { a.to_string() };
        match self {
            Ix::Var(n) => f.write_str(n),
            Ix::Lit(v) => write!(f, "{v}"),
            Ix::Add(a, b) => match &**b {
                Ix::Mul(x, -1) => write!(f, "{a} - {}", wrap(x)),
                Ix::Mul(x, c) if *c < 0 => write!(f, "{a} - {} * {}", wrap(x), -c),
                Ix::Lit(c) if *c < 0 => write!(f, "{a} - {}", -c),
                _ => write!(f, "{a} + {b}"),
            },
            Ix::Mul(a, c) => write!(f, "{} * {c}", wrap(a)),
            Ix::Div(a, c) => write!(f, "{} / {c}", wrap(a)),
            Ix::Mod(a, c) => write!(f, "{} % {c}", wrap(a)),
            Ix::Quot(a, d) => write!(f, "{} / {}", wrap(a), if d.prec() < 3 { format!("({d})") } else { d.to_string() }),
            Ix::Min(a, b) => write!(f, "min({a}, {b})"),
            Ix::Value(e) => write!(f, "{e}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Axis {
    pub name: String,
    pub extent: Expr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Global,
    Staged,
    Fragment,
    Scalar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    F32,
    Bf16,
    Q8 { group: u64 },
    Fp8 { block: u64 },
    Mxfp8 { group: u64 },
    E8m0,
    Fp4 { group: u64 },
    Ggml,
    Affine(crate::dequant::Affine),
    Planes { split: bool },
    F16,
    Mbarrier,
    I8,
    U8,
    I32,
    U32,
    U64,
    F64,
}

impl Form {
    pub fn bits(self) -> u64 {
        match self {
            Form::F32 | Form::I32 | Form::U32 => 32,
            Form::Bf16 | Form::Planes { .. } | Form::F16 => 16,
            Form::Fp4 { .. } => 4,
            Form::Mbarrier | Form::U64 | Form::F64 => 64,
            Form::Affine(a) => a.bits as u64,
            Form::Q8 { .. } | Form::Fp8 { .. } | Form::Mxfp8 { .. } | Form::E8m0 | Form::Ggml | Form::I8 | Form::U8 => 8,
        }
    }
}

impl fmt::Display for Form {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Form::F32 => f.write_str("f32"),
            Form::Bf16 => f.write_str("bf16"),
            Form::Q8 { group } => write!(f, "q8/{group}"),
            Form::Fp8 { block } => write!(f, "fp8/{block}"),
            Form::Mxfp8 { group } => write!(f, "mxfp8/{group}"),
            Form::E8m0 => f.write_str("e8m0"),
            Form::Fp4 { group } => write!(f, "fp4/{group}"),
            Form::Ggml => f.write_str("ggml"),
            Form::Affine(a) => write!(f, "affine/b{}g{}", a.bits, a.group),
            Form::Planes { split: true } => f.write_str("planes hi lo"),
            Form::Planes { split: false } => f.write_str("planes hi"),
            Form::F16 => f.write_str("f16"),
            Form::Mbarrier => f.write_str("mbarrier"),
            Form::I8 => f.write_str("i8"),
            Form::U8 => f.write_str("u8"),
            Form::I32 => f.write_str("i32"),
            Form::U32 => f.write_str("u32"),
            Form::U64 => f.write_str("u64"),
            Form::F64 => f.write_str("f64"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Swizzle {
    pub bits: u32,
    pub base: u32,
    pub shift: u32,
}

impl Swizzle {
    pub fn apply(&self, off: u64) -> u64 {
        let mask = ((1u64 << self.bits) - 1) << (self.base + self.shift);
        off ^ ((off & mask) >> self.shift)
    }
}

impl fmt::Display for Swizzle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "swizzle({},{},{})", self.bits, self.base, self.shift)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Buffer {
    pub name: String,
    pub space: Space,
    pub dims: Vec<u64>,
    pub layout: Layout,
    pub form: Form,
    pub swizzle: Option<Swizzle>,
    pub inside: Option<String>,
    pub ring: u64,
}

impl Buffer {
    pub fn new(name: &str, space: Space, dims: &[u64], layout: Layout, form: Form) -> Result<Buffer, String> {
        if layout.rank() != dims.len() {
            return Err(format!("buffer {name}: layout {layout} has rank {}, the buffer {}", layout.rank(), dims.len()));
        }
        Ok(Buffer { name: name.to_string(), space, dims: dims.to_vec(), layout, form, swizzle: None, inside: None, ring: 1 })
    }

    pub fn at(&self, coords: &[u64]) -> Result<u64, String> {
        let (slot, inner) = if self.ring > 1 { (coords[0], &coords[1..]) } else { (0, coords) };
        let off = self.layout.at(inner)?;
        let off = match self.swizzle {
            Some(s) => {
                let bits = off * self.form.bits();
                (s.apply(bits / 8) * 8 + bits % 8) / self.form.bits()
            }
            None => off,
        };
        Ok(slot * self.span() + off)
    }

    pub fn flat(name: &str, space: Space, dims: &[u64], form: Form) -> Result<Buffer, String> {
        let layout = if dims.len() == 1 { Layout::new(Nest::Leaf(dims[0]), Nest::Leaf(1))? } else { Layout::row_major(dims)? };
        Buffer::new(name, space, dims, layout, form)
    }

    pub fn span(&self) -> u64 {
        let leaves = self.layout.leaves();
        leaves.iter().map(|(s, d)| s * d).max().unwrap_or(1).max(self.layout.cosize())
    }

    pub fn bytes(&self) -> u64 {
        (self.ring * self.span() * self.form.bits()).div_ceil(8)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Via {
    Plain,
    Stream,
    Cached,
    CpAsync { bytes: u32 },
    Tma,
    Ldmatrix,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    Serial,
    Unroll(u32),
    Thread,
    Pipelined { depth: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    Block,
    Warp,
    Lane,
    Thread,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Warp,
    Block,
    Grid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Atom {
    Fma,
    Mma16816,
    MmaE4m3,
    BlockScaledFp4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    All,
    Lane0,
    Warp0,
    Thread0,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Access {
    pub buf: String,
    pub map: Vec<Ix>,
    pub width: u32,
}

impl Access {
    pub fn new(buf: &str, map: Vec<Ix>) -> Access {
        Access { buf: buf.to_string(), map, width: 1 }
    }

    pub fn wide(buf: &str, map: Vec<Ix>, width: u32) -> Access {
        Access { buf: buf.to_string(), map, width }
    }

    pub fn at(buf: &str, index: Ex) -> Access {
        Access::new(buf, vec![Ix::value(index)])
    }

    pub fn index(&self) -> Option<&Ex> {
        match self.map.as_slice() {
            [Ix::Value(e)] => Some(e),
            _ => None,
        }
    }

    pub fn map_ix(self, f: &dyn Fn(&Ix) -> Ix) -> Access {
        Access { map: self.map.iter().map(f).collect(), ..self }
    }
}

impl fmt::Display for Access {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut coords: Vec<String> = self.map.iter().map(|i| i.to_string()).collect();
        if coords.is_empty() {
            return f.write_str(&self.buf);
        }
        if self.width > 1
            && let Some(last) = coords.last_mut()
        {
            *last = format!("{last} .. +{}", self.width);
        }
        write!(f, "{}[{}]", self.buf, coords.join(", "))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stage {
    Loop { var: String, axis: String, start: Ix, end: Ix, step: Ix, schedule: Schedule, owner: Owner, body: Vec<Stage> },
    Load { dst: String, src: Access, via: Via },
    Decode { dst: String, src: Access, scales: Vec<Access>, format: Form, via: Via },
    Dot { acc: Access, a: String, b: Access, atom: Atom },
    Reduce { dst: Access, value: Access, scope: Scope, op: ReduceOp },
    Map { dst: String, expr: Expr },
    Store { dst: Access, value: String, form: Form, by: By },
    Gather { dst: String, src: String, index: String },
    Scatter { dst: String, value: String, index: String },
    Lookup { dst: String, src: String, index: String },
    Barrier { scope: Scope },
    When { lhs: Ix, rhs: Ix, body: Vec<Stage> },
    Let { var: String, value: Ix },
    Bind { var: String, ty: Ty, value: Ex },
    Set { var: String, value: Ex },
    View { name: String, at: Ex },
    If { cond: Ex, then: Vec<Stage>, other: Vec<Stage> },
    While { cond: Ex, body: Vec<Stage> },
    Atomic { old: Option<String>, dst: Access, value: Ex, op: ReduceOp, by: By },
    Arg { value: String, index: String, scope: Scope, op: ReduceOp },
    Scan { var: String, total: String, scope: Scope, op: ReduceOp },
    Pack { dst: String, parts: Vec<Ex> },
    Call { dst: Vec<(String, Ty)>, f: String, args: Vec<Ex> },
    Return { values: Vec<Ex> },
}

pub fn reg(name: &str) -> Access {
    Access::new(name, Vec::new())
}

fn via_note(via: &Via) -> String {
    match via {
        Via::Plain => String::new(),
        Via::Stream => "  via stream".into(),
        Via::Cached => "  via cached".into(),
        Via::CpAsync { bytes } => format!("  via cp.async {bytes}"),
        Via::Tma => "  via tma".into(),
        Via::Ldmatrix => "  via ldmatrix".into(),
    }
}

fn listed(list: &[Ex]) -> String {
    list.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(", ")
}

fn by_note(by: &By) -> &'static str {
    match by {
        By::All => "",
        By::Lane0 => ", lane 0",
        By::Warp0 => ", warp 0",
        By::Thread0 => ", thread 0",
    }
}

impl Stage {
    fn map_bodies(self, f: &mut dyn FnMut(Vec<Stage>) -> Vec<Stage>) -> Stage {
        match self {
            Stage::Loop { var, axis, start, end, step, schedule, owner, body } => Stage::Loop { var, axis, start, end, step, schedule, owner, body: f(body) },
            Stage::When { lhs, rhs, body } => Stage::When { lhs, rhs, body: f(body) },
            Stage::While { cond, body } => Stage::While { cond, body: f(body) },
            Stage::If { cond, then, other } => Stage::If { cond, then: f(then), other: f(other) },
            s => s,
        }
    }

    pub fn rename_buf(stages: Vec<Stage>, from: &str, to: &str) -> Vec<Stage> {
        let a = |x: Access| if x.buf == from { Access { buf: to.to_string(), ..x } } else { x };
        stages
            .into_iter()
            .map(|s| match s {
                Stage::Load { dst, src, via } => Stage::Load { dst, src: a(src), via },
                Stage::Decode { dst, src, scales, format, via } => Stage::Decode { dst, src: a(src), scales: scales.into_iter().map(a).collect(), format, via },
                Stage::Dot { acc, a: v, b, atom } => Stage::Dot { acc: a(acc), a: v, b: a(b), atom },
                Stage::Reduce { dst, value, scope, op } => Stage::Reduce { dst: a(dst), value: a(value), scope, op },
                Stage::Store { dst, value, form, by } => Stage::Store { dst: a(dst), value, form, by },
                Stage::Atomic { old, dst, value, op, by } => Stage::Atomic { old, dst: a(dst), value, op, by },
                s => s.map_bodies(&mut |b| Stage::rename_buf(b, from, to)),
            })
            .collect()
    }

    pub fn map_access(stages: Vec<Stage>, f: &dyn Fn(Access) -> Access) -> Vec<Stage> {
        stages
            .into_iter()
            .map(|s| match s {
                Stage::Load { dst, src, via } => Stage::Load { dst, src: f(src), via },
                Stage::Decode { dst, src, scales, format, via } => Stage::Decode { dst, src: f(src), scales: scales.into_iter().map(f).collect(), format, via },
                Stage::Dot { acc, a, b, atom } => Stage::Dot { acc: f(acc), a, b: f(b), atom },
                Stage::Reduce { dst, value, scope, op } => Stage::Reduce { dst: f(dst), value: f(value), scope, op },
                Stage::Store { dst, value, form, by } => Stage::Store { dst: f(dst), value, form, by },
                Stage::Atomic { old, dst, value, op, by } => Stage::Atomic { old, dst: f(dst), value, op, by },
                s => s.map_bodies(&mut |b| Stage::map_access(b, f)),
            })
            .collect()
    }

    pub fn map_ix(stages: Vec<Stage>, f: &dyn Fn(&Ix) -> Ix) -> Vec<Stage> {
        Stage::map_ix_bounds(Stage::map_access(stages, &|a| a.map_ix(f)), f)
    }

    fn map_ix_bounds(stages: Vec<Stage>, f: &dyn Fn(&Ix) -> Ix) -> Vec<Stage> {
        stages
            .into_iter()
            .map(|s| match s {
                Stage::Loop { var, axis, start, end, step, schedule, owner, body } => {
                    Stage::Loop { var, axis, start: f(&start), end: f(&end), step: f(&step), schedule, owner, body: Stage::map_ix_bounds(body, f) }
                }
                Stage::When { lhs, rhs, body } => Stage::When { lhs: f(&lhs), rhs: f(&rhs), body: Stage::map_ix_bounds(body, f) },
                Stage::Let { var, value } => Stage::Let { var, value: f(&value) },
                s => s.map_bodies(&mut |b| Stage::map_ix_bounds(b, f)),
            })
            .collect()
    }

    pub fn walk<'a>(stages: &'a [Stage], f: &mut dyn FnMut(&'a Stage)) {
        for s in stages {
            f(s);
            s.bodies().into_iter().for_each(|b| Stage::walk(b, f));
        }
    }

    pub fn exprs(&self) -> Vec<&Ex> {
        fn of(a: &Access) -> Vec<&Ex> {
            a.index().into_iter().collect()
        }
        fn ix(i: &Ix) -> Option<&Ex> {
            if let Ix::Value(e) = i { Some(e) } else { None }
        }
        match self {
            Stage::Bind { value, .. } | Stage::Set { value, .. } | Stage::View { at: value, .. } => vec![value],
            Stage::If { cond, .. } | Stage::While { cond, .. } => vec![cond],
            Stage::Pack { parts, .. } => parts.iter().collect(),
            Stage::Call { args, .. } => args.iter().collect(),
            Stage::Return { values } => values.iter().collect(),
            Stage::Atomic { dst, value, .. } => of(dst).into_iter().chain([value]).collect(),
            Stage::Store { dst, .. } | Stage::Reduce { dst, .. } => of(dst),
            Stage::Load { src, .. } => of(src),
            Stage::Loop { start, end, step, .. } => [start, end, step].into_iter().filter_map(ix).collect(),
            _ => Vec::new(),
        }
    }

    pub fn defines(&self) -> Option<&String> {
        match self {
            Stage::Bind { var, .. } | Stage::Set { var, .. } | Stage::Let { var, .. } => Some(var),
            Stage::View { name, .. } => Some(name),
            Stage::Load { dst, .. } | Stage::Pack { dst, .. } | Stage::Map { dst, .. } => Some(dst),
            Stage::Reduce { dst, .. } if dst.map.is_empty() => Some(&dst.buf),
            _ => None,
        }
    }

    pub fn map_ex(stages: Vec<Stage>, f: &dyn Fn(&Ex) -> Ex) -> Vec<Stage> {
        let ix = |i: &Ix| if let Ix::Value(e) = i { Ix::value(f(e)) } else { i.clone() };
        Stage::map_values(Stage::map_ix(stages, &ix), f)
    }

    fn map_values(stages: Vec<Stage>, f: &dyn Fn(&Ex) -> Ex) -> Vec<Stage> {
        stages
            .into_iter()
            .map(|s| match s {
                Stage::Bind { var, ty, value } => Stage::Bind { var, ty, value: f(&value) },
                Stage::Set { var, value } => Stage::Set { var, value: f(&value) },
                Stage::View { name, at } => Stage::View { name, at: f(&at) },
                Stage::Pack { dst, parts } => Stage::Pack { dst, parts: parts.iter().map(f).collect() },
                Stage::Call { dst, f: name, args } => Stage::Call { dst, f: name, args: args.iter().map(f).collect() },
                Stage::Return { values } => Stage::Return { values: values.iter().map(f).collect() },
                Stage::Atomic { old, dst, value, op, by } => Stage::Atomic { old, dst, value: f(&value), op, by },
                Stage::If { cond, then, other } => Stage::If { cond: f(&cond), then: Stage::map_values(then, f), other: Stage::map_values(other, f) },
                Stage::While { cond, body } => Stage::While { cond: f(&cond), body: Stage::map_values(body, f) },
                s => s.map_bodies(&mut |b| Stage::map_values(b, f)),
            })
            .collect()
    }

    pub fn bodies(&self) -> Vec<&Vec<Stage>> {
        match self {
            Stage::Loop { body, .. } | Stage::When { body, .. } | Stage::While { body, .. } => vec![body],
            Stage::If { then, other, .. } => vec![then, other],
            _ => Vec::new(),
        }
    }

    pub fn map(stages: Vec<Stage>, f: &mut dyn FnMut(Stage) -> Vec<Stage>) -> Vec<Stage> {
        let mut out = Vec::new();
        for s in stages {
            let s = s.map_bodies(&mut |b| Stage::map(b, f));
            out.extend(f(s));
        }
        out
    }

    pub fn any(stages: &[Stage], pred: &dyn Fn(&Stage) -> bool) -> bool {
        let mut hit = false;
        Stage::walk(stages, &mut |s| hit |= pred(s));
        hit
    }

    fn line(&self) -> String {
        let lower = |s: &dyn fmt::Debug| format!("{s:?}").to_lowercase();
        match self {
            Stage::Loop { var, start, end, step, schedule, owner, .. } => {
                let sched = match schedule {
                    Schedule::Unroll(n) => format!("unroll {n}"),
                    Schedule::Pipelined { depth } => format!("pipelined {depth}"),
                    s => lower(s),
                };
                format!("loop {var} = {start} .. {end} step {step}  {sched}, owner {}", lower(owner))
            }
            Stage::Load { dst, src, via } => format!("load {dst} = {src}{}", via_note(via)),
            Stage::Decode { dst, src, scales, format, via } => {
                let args: Vec<String> = std::iter::once(src.to_string()).chain(scales.iter().map(|s| s.to_string())).collect();
                format!("decode {dst} = {format}({}){}", args.join(", "), via_note(via))
            }
            Stage::Dot { acc, a, b, atom } => format!("dot {acc} += {a} . {b}  atom {}", lower(atom)),
            Stage::Reduce { dst, value, scope, op } => format!("reduce {dst} = {}({value})  scope {}", lower(op), lower(scope)),
            Stage::Map { dst, expr } => format!("map {dst} = {expr}"),
            Stage::Store { dst, value, form, by } => {
                format!("store {dst} = {value}  {form}{}", by_note(by))
            }
            Stage::Bind { var, ty, value } => format!("bind {var}: {} = {value}", ty.word()),
            Stage::Set { var, value } => format!("set {var} = {value}"),
            Stage::View { name, at } => format!("view {name} = {at}"),
            Stage::If { cond, .. } => format!("if {cond}"),
            Stage::While { cond, .. } => format!("while {cond}"),
            Stage::Atomic { old, dst, value, op, by } => {
                let old = old.as_ref().map(|o| format!("{o} = ")).unwrap_or_default();
                format!("atomic {old}{} {dst}, {value}{}", lower(op), by_note(by))
            }
            Stage::Arg { value, index, scope, op } => format!("arg {value}, {index} = {}  scope {}", lower(op), lower(scope)),
            Stage::Scan { var, total, scope, op } => format!("scan {var}, {total} = {}  scope {}", lower(op), lower(scope)),
            Stage::Pack { dst, parts } => format!("pack {dst} = {}", listed(parts)),
            Stage::Call { dst, f, args } => format!("call {} = {f}({})", dst.iter().map(|(n, t)| format!("{n}: {}", t.word())).collect::<Vec<_>>().join(", "), listed(args)),
            Stage::Return { values } => format!("return {}", listed(values)),
            Stage::Gather { dst, src, index } => format!("gather {dst} = {src}[{index}]"),
            Stage::Lookup { dst, src, index } => format!("lookup {dst} = {src}[{index}]"),
            Stage::Scatter { dst, value, index } => format!("scatter {dst}[{index}] = {value}"),
            Stage::Barrier { scope } => format!("barrier {}", lower(scope)),
            Stage::When { lhs, rhs, .. } => format!("when {lhs} < {rhs}"),
            Stage::Let { var, value } => format!("let {var} = {value}"),
        }
    }

    fn describe(stages: &[Stage], depth: usize, out: &mut String) {
        for s in stages {
            out.push_str(&format!("{}{}\n", "  ".repeat(depth), s.line()));
            for (i, body) in s.bodies().into_iter().enumerate() {
                if i > 0 && !body.is_empty() {
                    out.push_str(&format!("{}else\n", "  ".repeat(depth)));
                }
                Stage::describe(body, depth + 1, out);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Dim {
    pub var: String,
    pub axis: String,
    pub per_block: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    pub axis: String,
    pub per_block: u64,
    pub warps: u32,
    pub lanes: u32,
    pub rest: Vec<Dim>,
    pub tiling: (u32, u32),
}

impl Grid {
    pub fn new(axis: &str, per_block: u64, warps: u32, lanes: u32) -> Grid {
        Grid { axis: axis.to_string(), per_block, warps, lanes, rest: Vec::new(), tiling: (warps, 1) }
    }

    pub fn threads(&self) -> u32 {
        self.warps * self.lanes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Operand,
    Scales,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub bufs: Vec<String>,
    pub planes: u64,
    pub origin: Ix,
    pub at: Ix,
    pub rows: u64,
    pub width: u64,
    pub per_k: u64,
    pub role: Role,
    pub layout: Option<Layout>,
}

impl Region {
    pub fn staged(buf: &str) -> String {
        format!("{buf}_s")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hints {
    pub want: u32,
    pub floor: u32,
    pub tma: bool,
    pub decode_in_load: bool,
    pub staged_form: Option<Form>,
    pub streamed: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    pub name: String,
    pub params: Vec<(Buffer, bool)>,
    pub returns: Vec<Ty>,
    pub shared: Vec<Buffer>,
    pub whole_block: bool,
    pub body: Vec<Stage>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Kernel {
    pub name: String,
    pub axes: Vec<Axis>,
    pub consts: Vec<(String, f64)>,
    pub buffers: Vec<Buffer>,
    pub grid: Grid,
    pub body: Vec<Stage>,
    pub align: u64,
    pub regions: Vec<Region>,
    pub hints: Option<Hints>,
    pub functions: Vec<Function>,
}

impl Kernel {
    pub fn buffer(&self, name: &str) -> Option<&Buffer> {
        self.buffers.iter().find(|b| b.name == name)
    }

    pub fn constant(&self, name: &str) -> Option<f64> {
        self.consts.iter().find(|(n, _)| n == name).map(|(_, v)| *v)
    }

    pub fn with_const(mut self, name: &str, v: f64) -> Kernel {
        match self.consts.iter_mut().find(|(n, _)| n == name) {
            Some(c) => c.1 = v,
            None => self.consts.push((name.to_string(), v)),
        }
        self
    }

    pub fn extent(&self, axis: &str) -> Result<u64, String> {
        let a = self.axes.iter().find(|a| a.name == axis).ok_or_else(|| format!("kernel {}: no axis {axis}", self.name))?;
        let v = a.extent.eval(&|n| self.constant(n)).ok_or_else(|| format!("kernel {}: axis {axis} extent {} is not bound", self.name, a.extent))?;
        Ok(v as u64)
    }

    pub fn blocks(&self) -> Result<u64, String> {
        Ok(self.dims()?.iter().product())
    }

    pub fn dims(&self) -> Result<Vec<u64>, String> {
        let mut out = vec![self.extent(&self.grid.axis)?.div_ceil(self.grid.per_block.max(1))];
        for d in &self.grid.rest {
            out.push(self.extent(&d.axis)?.div_ceil(d.per_block.max(1)));
        }
        Ok(out)
    }

    pub fn staged_bytes(&self) -> u64 {
        self.buffers.iter().filter(|b| b.space == Space::Staged && b.inside.is_none()).map(Buffer::bytes).sum::<u64>() + self.align
    }

    pub fn buffer_mut(&mut self, name: &str) -> Option<&mut Buffer> {
        self.buffers.iter_mut().find(|b| b.name == name)
    }

    pub fn is_light(&self) -> bool {
        !Stage::any(&self.body, &|s| matches!(s, Stage::Dot { .. }))
    }

    pub fn writes(&self, buf: &str) -> bool {
        Stage::any(&self.body, &|s| matches!(s, Stage::Store { dst, .. } | Stage::Atomic { dst, .. } if dst.buf == buf) || matches!(s, Stage::Scatter { dst, .. } if dst == buf))
    }

    pub fn reads(&self, buf: &str) -> bool {
        Stage::any(&self.body, &|s| match s {
            Stage::Load { src, .. } => src.buf == buf,
            Stage::Decode { src, scales, .. } => src.buf == buf || scales.iter().any(|a| a.buf == buf),
            Stage::Dot { b, .. } => b.buf == buf,
            Stage::Gather { src, .. } | Stage::Lookup { src, .. } => src == buf,
            _ => false,
        })
    }

    pub fn describe(&self) -> String {
        let axes: Vec<String> = self
            .axes
            .iter()
            .map(|a| match self.extent(&a.name) {
                Ok(v) => format!("{}={v}", a.name),
                Err(_) => format!("{}={}", a.name, a.extent),
            })
            .collect();
        let g = &self.grid;
        let rest: String = g.rest.iter().map(|d| format!(", {}: ceil({} / {})", d.var, d.axis, d.per_block)).collect();
        let mut out = format!("kernel {}  axes {}  grid(blk: ceil({} / {}){rest})  block(warp: {}, lane: {})\n", self.name, axes.join(" "), g.axis, g.per_block, g.warps, g.lanes);
        for b in &self.buffers {
            let dims: Vec<String> = b.dims.iter().map(|d| d.to_string()).collect();
            let swz = b.swizzle.map(|s| format!(" {s}")).unwrap_or_default();
            let inside = b.inside.as_ref().map(|h| format!(" in {h}")).unwrap_or_default();
            let ring = if b.ring > 1 { format!(" ring {}", b.ring) } else { String::new() };
            out.push_str(&format!("  buffer {} {} {} [{}] {}{swz}{inside}{ring}\n", b.name, format!("{:?}", b.space).to_lowercase(), b.form, dims.join(", "), b.layout));
        }
        if self.align > 0 {
            out.push_str(&format!("  align {}\n", self.align));
        }
        Stage::describe(&self.body, 1, &mut out);
        for f in &self.functions {
            let line = |b: &Buffer| format!("{} {} {} {:?}", b.name, format!("{:?}", b.space).to_lowercase(), b.form, b.dims);
            let params: Vec<String> = f.params.iter().map(|(b, write)| format!("{}{}", line(b), if *write { " write" } else { "" })).collect();
            out.push_str(&format!(
                "function {}({}) -> {}  {}\n",
                f.name,
                params.join(", "),
                f.returns.iter().map(|t| t.word()).collect::<Vec<_>>().join(", "),
                if f.whole_block { "block" } else { "thread" }
            ));
            f.shared.iter().for_each(|b| out.push_str(&format!("  buffer {}\n", line(b))));
            Stage::describe(&f.body, 1, &mut out);
        }
        out
    }
}
