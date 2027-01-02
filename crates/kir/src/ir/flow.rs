use super::value::{self, V, cast, infinity, ty};
use super::{Access, Buffer, By, Form, Function, Grid, Ix, Kernel, Owner, ReduceOp, Schedule, Scope, Space, Stage, Via, reg};
use crate::desc::Shape;
use crate::stmt::{Bop, Ex, SymTy, Ty};
use crate::{Body, Param, Role, Scalar, Target};
use std::collections::BTreeMap;

pub const WARP: u8 = 1;
pub const LANE: u8 = 2;
const BLOCK: u8 = WARP | LANE;
const ANY: &str = "_";

pub const BLOCKS: [&str; 3] = ["blk", "blk1", "blk2"];
pub const GRIDS: [&str; 3] = ["grid", "grid1", "grid2"];
pub const PLACES: [&str; 6] = ["thread", "threads", "warp", "warps", "lane", "lanes"];

pub fn builtin(n: &str) -> bool {
    BLOCKS.contains(&n) || GRIDS.contains(&n) || PLACES.contains(&n)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Per {
    Block(usize),
    Warp,
    Lane,
    Thread,
}

impl Per {
    fn bits(self) -> u8 {
        match self {
            Per::Block(_) => 0,
            Per::Warp => WARP,
            Per::Lane => LANE,
            Per::Thread => BLOCK,
        }
    }

    fn place(self) -> (&'static str, &'static str) {
        match self {
            Per::Block(d) => (BLOCKS[d], GRIDS[d]),
            Per::Warp => ("warp", "warps"),
            Per::Lane => ("lane", "lanes"),
            Per::Thread => ("thread", "threads"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Kind {
    Let,
    Var,
    Wide(u32),
    Symbol,
    Buffer { form: Form, dims: Vec<Ex>, write: bool, shared: bool },
}

#[derive(Clone, Debug, PartialEq)]
struct Def {
    ty: Ty,
    bits: u8,
    kind: Kind,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Threads {
    Fixed(Ex),
    Launch,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Symbol {
    pub name: String,
    pub ty: SymTy,
    pub default: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
struct Frame {
    stages: Vec<Stage>,
    names: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Spread {
    var: String,
    start: Ix,
    end: Ix,
    step: Ix,
    ty: Ty,
    per: Vec<Per>,
    unroll: u32,
    outer: u8,
    first: Ex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fold {
    All(ReduceOp),
    Arg(ReduceOp),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Arg {
    pub name: String,
    pub form: Form,
    pub sizes: Option<Vec<Ex>>,
    pub write: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Routine {
    pub name: String,
    pub args: Vec<Arg>,
    pub returns: Vec<Ty>,
    pub whole_block: bool,
    writes: bool,
    symbols: Vec<Symbol>,
    shared: Vec<Shared>,
    body: Vec<Stage>,
}

type Shared = (String, Form, Vec<Ex>);

#[derive(Clone, Debug)]
pub struct Flow {
    defs: BTreeMap<String, Def>,
    frames: Vec<Frame>,
    shared: Vec<Shared>,
    ctx: u8,
    fresh: usize,
    wrote: bool,
}

impl value::Types for Flow {
    fn name(&self, n: &str) -> Option<Ty> {
        if builtin(n) {
            return Some(Ty::I32);
        }
        self.defs.get(n).filter(|d| !matches!(d.kind, Kind::Buffer { .. })).map(|d| d.ty)
    }

    fn buf(&self, n: &str) -> Option<Form> {
        match self.defs.get(n)?.kind {
            Kind::Buffer { form, .. } => Some(form),
            _ => None,
        }
    }
}

fn bin(op: Bop, a: Ex, b: Ex) -> Ex {
    Ex::Bin(op, Box::new(a), Box::new(b))
}

fn name(n: &str) -> Ex {
    Ex::Name(n.to_string())
}

fn simple(e: &Ex) -> bool {
    match e {
        Ex::Int(_) | Ex::Float(_) | Ex::Name(_) => true,
        Ex::Neg(a) => simple(a),
        Ex::Call(f, args) => matches!(value::sig(f), Some(value::Sig::Cast(_))) && args.iter().all(simple),
        _ => false,
    }
}

impl Default for Flow {
    fn default() -> Flow {
        Flow { defs: BTreeMap::new(), frames: vec![Frame { stages: Vec::new(), names: Vec::new() }], shared: Vec::new(), ctx: 0, fresh: 0, wrote: false }
    }
}

impl Flow {
    fn define(&mut self, n: &str, def: Def) -> Result<(), String> {
        if self.defs.contains_key(n) || builtin(n) {
            return Err(format!("{n} is defined twice"));
        }
        self.defs.insert(n.to_string(), def);
        self.frames.last_mut().expect("a frame is open").names.push(n.to_string());
        Ok(())
    }

    fn push(&mut self, s: Stage) {
        self.frames.last_mut().expect("a frame is open").stages.push(s);
    }

    pub fn temp(&mut self, tag: &str) -> String {
        self.fresh += 1;
        format!("{}{tag}", self.fresh)
    }

    pub fn param(&mut self, p: &Param) -> Result<(), String> {
        let form = loadable(p.name, form_of(p.ty))?;
        if p.role == Role::Value {
            let ty = value::elem(form)?;
            return self.define(p.name, Def { ty, bits: 0, kind: Kind::Let });
        }
        let kind = Kind::Buffer { form, dims: vec![name(ANY)], write: p.access == crate::Access::Write, shared: false };
        self.define(p.name, Def { ty: value::elem(form)?, bits: 0, kind })
    }

    pub fn arg(&mut self, a: &Arg, whole_block: bool) -> Result<(), String> {
        loadable(&a.name, a.form)?;
        let ty = value::elem(a.form)?;
        let bits = if whole_block { 0 } else { BLOCK };
        let Some(sizes) = &a.sizes else { return self.define(&a.name, Def { ty, bits, kind: Kind::Let }) };
        self.define(&a.name, Def { ty, bits, kind: Kind::Buffer { form: a.form, dims: vec![name(ANY)], write: a.write, shared: false } })?;
        self.dims(&a.name, sizes.clone())
    }

    pub fn run(&mut self, names: &[String], f: &Routine, args: Vec<Given>) -> Result<(), String> {
        if args.len() != f.args.len() {
            return Err(format!("{} takes {} arguments, not {}", f.name, f.args.len(), args.len()));
        }
        if names.len() != f.returns.len() {
            return Err(format!("{} returns {} values, not {}", f.name, f.returns.len(), names.len()));
        }
        let (mut given, mut bits) = (Vec::new(), 0);
        for (a, g) in f.args.iter().zip(args) {
            let e = match (g, &a.sizes) {
                (Given::Value(e), None) => self.to(value::elem(a.form)?, e)?,
                (Given::Place(buf, at), Some(_)) => {
                    let at = if at.is_empty() { vec![Ex::Int(0)] } else { at };
                    let (e, d) = self.base(&(buf.clone(), at))?;
                    let Kind::Buffer { form, write, .. } = d.kind else { return Err(format!("{buf} is not a buffer")) };
                    if form != a.form || (a.write && !write) {
                        return Err(format!("{} of {} is a {} {} buffer, {buf} is not", a.name, f.name, if a.write { "write" } else { "read" }, a.form));
                    }
                    e
                }
                (Given::Value(e), Some(_)) => return Err(format!("{} of {} is a buffer, {e} is a value", a.name, f.name)),
                (Given::Place(b, _), None) => return Err(format!("{} of {} is a value, {b} is a buffer", a.name, f.name)),
            };
            bits |= self.bits(&e);
            given.push(e);
        }
        if f.whole_block {
            self.meets(Scope::Block, &f.name)?;
            if bits != 0 {
                return Err(format!("{} works as one block, so its arguments are the same on every thread", f.name));
            }
        }
        if f.writes && !f.whole_block {
            if self.ctx != BLOCK {
                return Err(format!("{} writes a buffer once per thread that calls it: call it in a loop spread per thread, or make it per block", f.name));
            }
            bits = BLOCK;
        }
        self.wrote |= f.writes;
        for (n, t) in names.iter().zip(&f.returns) {
            self.define(n, Def { ty: *t, bits, kind: Kind::Let })?;
        }
        self.push(Stage::Call { dst: names.iter().cloned().zip(f.returns.iter().copied()).collect(), f: f.name.clone(), args: given });
        Ok(())
    }

    pub fn give(&mut self, values: Vec<Ex>, returns: &[Ty], whole_block: bool) -> Result<(), String> {
        if values.len() != returns.len() {
            return Err(format!("this returns {} values, not {}", returns.len(), values.len()));
        }
        let values: Vec<Ex> = values.into_iter().zip(returns).map(|(v, t)| self.to(*t, v)).collect::<Result<_, _>>()?;
        if let Some(v) = values.iter().find(|v| whole_block && self.bits(v) != 0) {
            return Err(format!("{v} differs by thread and this function works as one block: reduce it"));
        }
        self.push(Stage::Return { values });
        Ok(())
    }

    pub fn routine(mut self, name: &str, args: Vec<Arg>, returns: Vec<Ty>, whole_block: bool, symbols: Vec<Symbol>) -> Routine {
        let body = unroll(fuse_folds(self.close()));
        let writes = self.wrote || Stage::any(&body, &|s| matches!(s, Stage::Store { .. } | Stage::Atomic { .. }));
        Routine { writes, name: name.to_string(), args, returns, whole_block, symbols, shared: self.shared, body }
    }

    pub fn rank(&self, n: &str) -> Option<usize> {
        match &self.defs.get(n)?.kind {
            Kind::Buffer { dims, .. } => Some(dims.len()),
            _ => None,
        }
    }

    pub fn dims(&mut self, buf: &str, sizes: Vec<Ex>) -> Result<(), String> {
        for s in sizes.iter().filter(|s| **s != name(ANY)) {
            if ty(s, self)? != Ty::I32 {
                return Err(format!("the size {s} is not an i32"));
            }
        }
        if sizes.iter().skip(1).any(|s| *s == name(ANY)) {
            return Err(format!("{buf}: only the first size may be left open"));
        }
        if let Some(Def { kind: Kind::Buffer { dims, .. }, .. }) = self.defs.get_mut(buf) {
            *dims = sizes;
        }
        Ok(())
    }

    pub fn symbol(&mut self, n: &str, t: SymTy) -> Result<(), String> {
        let ty = match t {
            SymTy::I32 => Ty::I32,
            SymTy::F32 => Ty::F32,
            SymTy::Bool => Ty::Bool,
        };
        self.define(n, Def { ty, bits: 0, kind: Kind::Symbol })
    }

    pub fn each_thread(&mut self) {
        self.ctx = BLOCK;
    }

    pub fn thread_axis(&mut self, n: &str) -> Result<(), String> {
        self.each_thread();
        self.bind(n, name("thread"), false)
    }

    pub fn block_axis(&mut self, d: usize, n: &str, per: Option<Ex>) -> Result<(), String> {
        let at = match per {
            Some(p) => self.bin(Bop::Mul, name(BLOCKS[d]), p)?,
            None => name(BLOCKS[d]),
        };
        self.bind(n, at, false)
    }

    pub fn shared(&mut self, n: &str, form: Form, sizes: Vec<Ex>) -> Result<(), String> {
        let mut used = Vec::new();
        sizes.iter().for_each(|s| value::names(s, &mut used));
        if let Some(u) = used.iter().find(|u| !matches!(self.defs.get(*u), Some(Def { kind: Kind::Symbol, .. }))) {
            return Err(format!("shared {n} needs sizes known when the kernel is built, {u} is not a symbol"));
        }
        let dims = if sizes.is_empty() { vec![name(ANY)] } else { sizes.clone() };
        loadable(n, form)?;
        self.define(n, Def { ty: value::elem(form)?, bits: 0, kind: Kind::Buffer { form, dims: vec![name(ANY)], write: true, shared: true } })?;
        self.dims(n, dims)?;
        self.shared.push((n.to_string(), form, sizes));
        Ok(())
    }

    pub fn holds(&self, n: &str) -> Option<u32> {
        match self.defs.get(n)?.kind {
            Kind::Wide(k) => Some(k),
            _ => None,
        }
    }

    pub fn is_buffer(&self, n: &str) -> bool {
        self.rank(n).is_some()
    }

    pub fn is_defined(&self, n: &str) -> bool {
        self.defs.contains_key(n)
    }

    pub fn stages_open(&self) -> usize {
        self.frames.last().map_or(0, |f| f.stages.len())
    }

    pub fn bits(&self, e: &Ex) -> u8 {
        let mut names = Vec::new();
        value::names(e, &mut names);
        let mut bufs = Vec::new();
        buffers(e, &mut bufs);
        names.iter().chain(&bufs).fold(0, |b, n| {
            b | match n.as_str() {
                "thread" => BLOCK,
                "warp" => WARP,
                "lane" => LANE,
                n => self.defs.get(n).map_or(0, |d| d.bits),
            }
        })
    }

    fn constant(&self, e: &Ex) -> bool {
        match e {
            Ex::Int(_) => true,
            Ex::Name(n) => matches!(self.defs.get(n), Some(Def { kind: Kind::Symbol, ty: Ty::I32, .. })),
            Ex::Neg(a) => self.constant(a),
            Ex::Bin(_, a, b) => self.constant(a) && self.constant(b),
            _ => false,
        }
    }

    pub fn to(&self, t: Ty, e: Ex) -> Result<Ex, String> {
        let from = ty(&e, self)?;
        if from == t {
            return Ok(e);
        }
        let literal = matches!(&e, Ex::Float(_)) || matches!(&e, Ex::Neg(a) if matches!(**a, Ex::Float(_)));
        let fits = from.whole() && self.constant(&e) && constant_fits(&e, from, t);
        if fits || (from == Ty::I32 && t == Ty::I64) || (t == Ty::F64 && literal) {
            return Ok(cast(t, e));
        }
        Err(format!("{e} is {}, this needs {}; write {}(...)", from.word(), t.word(), t.word()))
    }

    fn same(&self, a: Ex, b: Ex) -> Result<(Ex, Ex), String> {
        let (x, y) = (ty(&a, self)?, ty(&b, self)?);
        if x == y {
            return Ok((a, b));
        }
        if let Ok(b) = self.to(x, b.clone()) {
            return Ok((a, b));
        }
        match self.to(y, a.clone()) {
            Ok(a) => Ok((a, b)),
            Err(_) => Err(format!("{a} is {} and {b} is {}", x.word(), y.word())),
        }
    }

    pub fn bin(&self, op: Bop, a: Ex, b: Ex) -> Result<Ex, String> {
        let (a, b) = if op.shifts() { (a, b) } else { self.same(a, b)? };
        let e = bin(op, a, b);
        ty(&e, self)?;
        Ok(e)
    }

    pub fn neg(&self, a: Ex) -> Result<Ex, String> {
        let e = Ex::Neg(Box::new(a));
        ty(&e, self)?;
        Ok(e)
    }

    pub fn call(&self, f: &str, mut args: Vec<Ex>) -> Result<Ex, String> {
        let s = value::sig(f).filter(|s| *s != value::Sig::Part).ok_or_else(|| format!("unknown function {f}"))?;
        if args.len() != s.arity() {
            return Err(format!("{f} takes {} arguments, not {}", s.arity(), args.len()));
        }
        let from = usize::from(s == value::Sig::Select);
        if matches!(s, value::Sig::Number(_) | value::Sig::Select) {
            let b = args.pop().expect("arity checked");
            let a = args.pop().expect("arity checked");
            let (a, b) = self.same(a, b)?;
            args.extend([a, b]);
        } else if matches!(s, value::Sig::Float(_) | value::Sig::Single(_) | value::Sig::Bf16) {
            let t = args[from..].iter().filter_map(|a| ty(a, self).ok()).find(|t| t.real()).unwrap_or(Ty::F32);
            args = args.into_iter().map(|a| self.to(t, a)).collect::<Result<_, _>>()?;
        }
        let e = Ex::Call(f.to_string(), args);
        ty(&e, self)?;
        Ok(e)
    }

    fn offset(&self, buf: &str, at: &[Ex], partial: bool) -> Result<(Ex, Vec<Ex>), String> {
        let Some(Def { kind: Kind::Buffer { dims, .. }, .. }) = self.defs.get(buf) else { return Err(format!("{buf} is not a buffer")) };
        if at.len() > dims.len() || (!partial && at.len() < dims.len()) {
            return Err(format!("{buf} has {} axes, it is read with {}", dims.len(), at.len()));
        }
        for a in at {
            let t = ty(a, self)?;
            if !t.whole() {
                return Err(format!("an index is a whole number, {a} is {}", t.word()));
            }
        }
        let rest = if at.len() == dims.len() { vec![name(ANY)] } else { dims[at.len()..].to_vec() };
        if dims.len() == 1 {
            return Ok((at[0].clone(), rest));
        }
        let wide = |e: &Ex| cast(Ty::I64, e.clone());
        let mut off: Option<Ex> = None;
        for (d, size) in dims.iter().enumerate() {
            if let Some(o) = off {
                off = Some(bin(Bop::Mul, o, wide(size)));
            }
            if let Some(a) = at.get(d) {
                let a = if ty(a, self)? == Ty::I64 { a.clone() } else { wide(a) };
                off = Some(match off {
                    Some(o) => bin(Bop::Add, o, a),
                    None => a,
                });
            }
        }
        Ok((off.expect("at least one index"), rest))
    }

    pub fn element(&self, buf: &str, at: &[Ex]) -> Result<Ex, String> {
        if let Some(Def { kind: Kind::Wide(n), .. }) = self.defs.get(buf) {
            return match at {
                [Ex::Int(k)] if *k >= 0 && *k < i64::from(*n) => Ok(Ex::Call("part".into(), vec![name(buf), Ex::Int(*k)])),
                _ => Err(format!("{buf} holds {n} values, pick one with a number below {n}")),
            };
        }
        Ok(Ex::Index(buf.to_string(), Box::new(self.offset(buf, at, false)?.0)))
    }

    pub fn bind(&mut self, n: &str, value: Ex, mutable: bool) -> Result<(), String> {
        let t = ty(&value, self)?;
        let bits = self.bits(&value) | if mutable { self.ctx } else { 0 };
        self.define(n, Def { ty: t, bits, kind: if mutable { Kind::Var } else { Kind::Let } })?;
        self.push(Stage::Bind { var: n.to_string(), ty: t, value });
        Ok(())
    }

    pub fn held(&mut self, tag: &str, e: Ex) -> Result<Ex, String> {
        let mut read = Vec::new();
        value::names(&e, &mut read);
        if simple(&e) && !read.iter().any(|n| self.defs.get(n).is_some_and(|d| d.kind == Kind::Var)) {
            return Ok(e);
        }
        let n = self.temp(tag);
        self.bind(&n, e, false)?;
        Ok(name(&n))
    }

    pub fn assign(&mut self, n: &str, value: Ex) -> Result<(), String> {
        let d = self.defs.get(n).ok_or_else(|| format!("{n} is not defined"))?;
        if d.kind != Kind::Var {
            return Err(format!("{n} is not a var, it cannot change"));
        }
        let value = self.to(d.ty, value)?;
        let bits = self.bits(&value) | self.ctx;
        self.defs.get_mut(n).expect("found above").bits |= bits;
        self.push(Stage::Set { var: n.to_string(), value });
        Ok(())
    }

    fn base(&self, at: &(String, Vec<Ex>)) -> Result<(Ex, Def), String> {
        let (off, rest) = self.offset(&at.0, &at.1, true)?;
        let mut d = self.defs[&at.0].clone();
        if let Kind::Buffer { dims, .. } = &mut d.kind {
            *dims = rest;
        }
        d.bits |= self.bits(&off);
        Ok((Ex::Index(at.0.clone(), Box::new(off)), d))
    }

    pub fn view(&mut self, n: &str, at: &(String, Vec<Ex>), other: Option<(Ex, &(String, Vec<Ex>))>) -> Result<(), String> {
        let (mut e, mut d) = self.base(at)?;
        if let Some((cond, other)) = other {
            let (o, od) = self.base(other)?;
            match (&mut d.kind, &od.kind) {
                (Kind::Buffer { form, dims, write, shared }, Kind::Buffer { form: f, dims: g, write: w, shared: s }) if form == f && dims == g && shared == s => *write &= w,
                _ => return Err(format!("{} and {} have different types or sizes", at.0, other.0)),
            }
            d.bits |= od.bits | self.bits(&cond);
            e = Ex::Call("select".into(), vec![cond, e, o]);
            ty(&e, self)?;
        }
        self.define(n, d)?;
        self.push(Stage::View { name: n.to_string(), at: e });
        Ok(())
    }

    pub fn load_wide(&mut self, n: &str, buf: &str, at: &[Ex], width: u32, via: Via) -> Result<(), String> {
        let (off, _) = self.offset(buf, at, false)?;
        let bits = self.bits(&Ex::Index(buf.to_string(), Box::new(off.clone())));
        let d = &self.defs[buf];
        let Kind::Buffer { form, .. } = d.kind else { return Err(format!("{buf} is not a buffer")) };
        wide_fits(form, width)?;
        let ty = d.ty;
        self.define(n, Def { ty, bits, kind: Kind::Wide(width) })?;
        self.push(Stage::Load { dst: n.to_string(), src: Access { width, ..Access::at(buf, off) }, via });
        Ok(())
    }

    fn by(&self) -> By {
        match self.ctx {
            0 => By::Thread0,
            WARP => By::Lane0,
            LANE => By::Warp0,
            _ => By::All,
        }
    }

    fn target(&self, buf: &str, at: &[Ex]) -> Result<(Ex, Form, Ty), String> {
        let d = self.defs.get(buf).ok_or_else(|| format!("{buf} is not defined"))?;
        let Kind::Buffer { form, write, .. } = d.kind else { return Err(format!("{buf} is not a buffer")) };
        if !write {
            return Err(format!("{buf} is a read param"));
        }
        Ok((self.offset(buf, at, false)?.0, form, d.ty))
    }

    fn settled(&self, what: &str, e: &Ex) -> Result<(), String> {
        let loose = self.bits(e) & !self.ctx;
        if loose != 0 {
            return Err(format!("{what} {e} differs by thread and this runs once: reduce it, or write it in a loop spread per thread"));
        }
        Ok(())
    }

    pub fn store(&mut self, buf: &str, at: &[Ex], values: Vec<Ex>) -> Result<(), String> {
        let (off, form, t) = self.target(buf, at)?;
        let values: Vec<Ex> = values.into_iter().map(|v| self.to(t, v)).map(|v| v.map(|v| rounds(form, v))).collect::<Result<_, _>>()?;
        self.settled("the index", &off)?;
        values.iter().try_for_each(|v| self.settled("the value", v))?;
        let by = self.by();
        let width = values.len() as u32;
        let held = match values.as_slice() {
            [Ex::Name(n)] if self.defs.get(n).is_some_and(|d| matches!(d.kind, Kind::Let | Kind::Var)) => n.clone(),
            [one] => {
                let n = self.temp("s");
                self.bind(&n, one.clone(), false)?;
                n
            }
            _ => {
                wide_fits(form, width)?;
                let n = self.temp("s");
                let bits = values.iter().fold(0, |b, v| b | self.bits(v));
                self.define(&n, Def { ty: t, bits, kind: Kind::Wide(width) })?;
                self.push(Stage::Pack { dst: n.clone(), parts: values });
                n
            }
        };
        self.push(Stage::Store { dst: Access { width, ..Access::at(buf, off) }, value: held, form, by });
        Ok(())
    }

    pub fn store_wide(&mut self, buf: &str, at: &[Ex], n: &str, width: u32) -> Result<(), String> {
        let (off, form, t) = self.target(buf, at)?;
        let d = self.defs.get(n).ok_or_else(|| format!("{n} is not defined"))?;
        if d.kind != Kind::Wide(width) || d.ty != t {
            return Err(format!("{n} does not hold {width} values of {buf}"));
        }
        self.settled("the value", &name(n))?;
        let by = self.by();
        self.push(Stage::Store { dst: Access { width, ..Access::at(buf, off) }, value: n.to_string(), form, by });
        Ok(())
    }

    pub fn store_fold(&mut self, buf: &str, at: &[Ex], fold: &Ex) -> Result<bool, String> {
        let (off, _, t) = self.target(buf, at)?;
        let Some(Stage::Reduce { dst, value, scope: Scope::Block, op }) = self.frames.last().and_then(|f| f.stages.last()).cloned() else { return Ok(false) };
        if self.ctx != 0 || *fold != name(&dst.buf) || ty(fold, self)? != t || self.bits(&off) != 0 || matches!(self.defs[buf].kind, Kind::Buffer { form: Form::Bf16 | Form::F16, .. }) {
            return Ok(false);
        }
        self.frames.last_mut().expect("a frame is open").stages.pop();
        self.push(Stage::Reduce { dst: Access::at(buf, off), value, scope: Scope::Block, op });
        Ok(true)
    }

    pub fn atomic(&mut self, old: Option<&str>, buf: &str, at: &[Ex], value: Ex, op: ReduceOp) -> Result<(), String> {
        let (off, form, t) = self.target(buf, at)?;
        if !matches!(form, Form::I32 | Form::U32 | Form::U64) && !(form == Form::F32 && op == ReduceOp::Sum) {
            return Err(format!("there is no atomic {} on {form}", format!("{op:?}").to_lowercase()));
        }
        let value = self.to(t, value)?;
        self.settled("the index", &off)?;
        self.settled("the value", &value)?;
        if let Some(n) = old {
            if self.ctx != BLOCK {
                return Err(format!("{n} is known to one thread only here; take it in a loop spread per thread"));
            }
            self.define(n, Def { ty: t, bits: BLOCK, kind: Kind::Let })?;
        }
        let by = self.by();
        self.push(Stage::Atomic { old: old.map(str::to_string), dst: Access::at(buf, off), value, op, by });
        Ok(())
    }

    pub fn barrier(&mut self) -> Result<(), String> {
        self.meets(Scope::Block, "a barrier")?;
        self.push(Stage::Barrier { scope: Scope::Block });
        Ok(())
    }

    fn meets(&self, scope: Scope, what: &str) -> Result<(), String> {
        let needs = if scope == Scope::Warp { LANE } else { BLOCK };
        if self.ctx & needs != 0 {
            return Err(format!("{what} needs every thread, and this runs on some: move it out of the loop or condition that differs by thread"));
        }
        Ok(())
    }

    pub fn open(&mut self) {
        self.frames.push(Frame { stages: Vec::new(), names: Vec::new() });
    }

    pub fn close(&mut self) -> Vec<Stage> {
        let f = self.frames.pop().expect("a frame is open");
        for n in &f.names {
            self.defs.remove(n);
        }
        f.stages
    }

    fn export(&mut self, n: &str) {
        let last = self.frames.len() - 1;
        if let Some(i) = self.frames[last].names.iter().position(|x| x == n) {
            let n = self.frames[last].names.remove(i);
            self.frames[last - 1].names.push(n);
        }
    }

    pub fn enter(&mut self, cond: &Ex) -> Result<u8, String> {
        if ty(cond, self)? != Ty::Bool {
            return Err(format!("{cond} is not a condition"));
        }
        let before = self.ctx;
        self.ctx |= self.bits(cond);
        Ok(before)
    }

    pub fn leave(&mut self, before: u8) {
        self.ctx = before;
    }

    pub fn branch(&mut self, cond: Ex, then: Vec<Stage>, other: Vec<Stage>) {
        self.push(Stage::If { cond, then, other });
    }

    pub fn repeat(&mut self, cond: Ex, body: Vec<Stage>) {
        self.push(Stage::While { cond, body });
    }

    pub fn grown(&self, before: &Flow) -> bool {
        before.defs.iter().any(|(n, d)| self.defs.get(n).is_some_and(|x| x.bits != d.bits))
    }

    pub fn rewind(&mut self, before: &Flow) {
        let mut b = before.clone();
        for (n, d) in &mut b.defs {
            d.bits |= self.defs.get(n).map_or(0, |x| x.bits);
        }
        *self = b;
    }

    pub fn spread(&mut self, var: &str, start: Ex, end: Ex, step: Ex, per: &[Per]) -> Result<Spread, String> {
        for (i, p) in per.iter().enumerate() {
            if per[..i].iter().any(|q| q == p || (q.bits() & p.bits()) != 0) {
                return Err("an axis is spread once over each place".into());
            }
        }
        let bits = per.iter().fold(0, |b, p| b | p.bits());
        if self.ctx & bits != 0 {
            return Err(format!("{var} is spread over threads that already hold one part each"));
        }
        let (start, end) = self.same(start, end)?;
        let (end, step) = self.same(end, step)?;
        let (start, _) = self.same(start, end.clone())?;
        let t = ty(&end, self)?;
        if !t.whole() {
            return Err(format!("{var} runs over whole numbers, not {}", t.word()));
        }
        let end = self.held("e", end)?;
        let start = self.held("o", start)?;
        let step = self.held("d", step)?;
        let first = start.clone();
        let (mut at, mut count) = (None, None);
        for p in per {
            let (i, n) = p.place();
            let (i, n) = if t == Ty::I32 { (name(i), name(n)) } else { (cast(t, name(i)), cast(t, name(n))) };
            at = Some(at.map_or(i.clone(), |a| bin(Bop::Add, bin(Bop::Mul, a, n.clone()), i)));
            count = Some(count.map_or(n.clone(), |c| bin(Bop::Mul, c, n)));
        }
        let one = |e: &Ex| matches!(e, Ex::Int(1)) || *e == cast(t, Ex::Int(1));
        let zero = |e: &Ex| matches!(e, Ex::Int(0)) || *e == cast(t, Ex::Int(0));
        let (from, by) = match (at, count) {
            (Some(at), Some(count)) => {
                let at = if one(&step) { at } else { bin(Bop::Mul, step.clone(), at) };
                (if zero(&start) { at } else { bin(Bop::Add, start, at) }, if one(&step) { count } else { bin(Bop::Mul, step, count) })
            }
            _ => (start, step),
        };
        let loose = self.bits(&from) | self.bits(&end) | self.bits(&by);
        let outer = self.ctx;
        self.open();
        self.define(var, Def { ty: t, bits: loose | bits, kind: Kind::Let })?;
        self.ctx |= bits | loose;
        Ok(Spread { var: var.to_string(), start: Ix::value(from), end: Ix::value(end), step: Ix::value(by), ty: t, per: per.to_vec(), unroll: 1, outer, first })
    }

    pub fn unroll(&self, s: &mut Spread, n: u32) -> Result<(), String> {
        if n < 2 || !matches!(s.ty, Ty::I32 | Ty::I64) {
            return Err(format!("unroll takes 2 or more steps of a signed axis, not {n} of {}", s.ty.word()));
        }
        s.unroll = n;
        Ok(())
    }

    fn looped(&self, s: &Spread, body: Vec<Stage>) -> Stage {
        let bits = s.per.iter().fold(0, |b, p| b | p.bits());
        let owner = match bits {
            0 => Owner::Block,
            WARP => Owner::Warp,
            LANE => Owner::Lane,
            _ => Owner::Thread,
        };
        let schedule = match s.unroll {
            1 if s.per.is_empty() => Schedule::Serial,
            1 => Schedule::Thread,
            n => Schedule::Unroll(n),
        };
        let start = match (&s.start, s.unroll > 1 && s.ty == Ty::I64) {
            (Ix::Value(e), true) => Ix::value(cast(Ty::I64, (**e).clone())),
            (start, _) => start.clone(),
        };
        Stage::Loop { var: s.var.clone(), axis: s.var.clone(), start, end: s.end.clone(), step: s.step.clone(), schedule, owner, body }
    }

    pub fn end_loop(&mut self, s: Spread) -> Result<(), String> {
        let body = self.close();
        self.ctx = s.outer;
        plain_unroll(&s, &body)?;
        let l = self.looped(&s, body);
        self.push(l);
        Ok(())
    }

    pub fn given_when(&mut self, cond: Ex) -> Result<When, String> {
        let before = self.enter(&cond)?;
        self.open();
        Ok(When { cond, before })
    }

    pub fn end_fold(&mut self, s: Spread, fold: Fold, when: Option<When>, value: Ex, grid: bool) -> Result<Vec<Ex>, String> {
        let t = ty(&value, self)?;
        if t == Ty::Bool {
            return Err("a fold needs numbers, not conditions".into());
        }
        if !grid && s.per.iter().any(|p| matches!(p, Per::Block(_))) {
            return Err("a fold over the grid ends in memory: write atomic add BUFFER[..], sum(...)".into());
        }
        let acc = self.temp("acc");
        let at = self.temp("at");
        let (op, arg) = match fold {
            Fold::All(op) => (op, false),
            Fold::Arg(op) => (op, true),
        };
        if arg {
            if s.ty != Ty::I32 {
                return Err("an arg max runs over an i32 axis".into());
            }
            let v = self.temp("v");
            self.bind(&v, value, false)?;
            let better = bin(if op == ReduceOp::Min { Bop::Lt } else { Bop::Gt }, name(&v), name(&acc));
            let take = vec![Stage::Set { var: acc.clone(), value: name(&v) }, Stage::Set { var: at.clone(), value: name(&s.var) }];
            self.push(Stage::If { cond: better, then: take, other: Vec::new() });
        } else {
            self.push(Stage::Set { var: acc.clone(), value: op.joined(name(&acc), value) });
        }
        let inner = self.ctx;
        if let Some(w) = when {
            let then = self.close();
            self.leave(w.before);
            self.branch(w.cond, then, Vec::new());
        }
        let body = self.close();
        plain_unroll(&s, &body)?;
        self.ctx = s.outer;
        self.bind(&acc, op.start(t), true)?;
        if arg {
            self.bind(&at, s.first.clone(), true)?;
        }
        let l = self.looped(&s, body);
        self.push(l);
        let bits = s.per.iter().fold(0, |b, p| b | p.bits());
        for n in [&acc, &at] {
            if let Some(d) = self.defs.get_mut(n) {
                d.bits = inner;
            }
        }
        if arg {
            if bits != 0 {
                let scope = self.only_lane0(&acc, bits, op.start(t))?;
                self.meets(scope, "an arg max")?;
                self.push(Stage::Arg { value: acc.clone(), index: at.clone(), scope, op });
                let left = self.ctx | (inner & !bits);
                for n in [&acc, &at] {
                    self.defs.get_mut(n).expect("bound above").bits = left;
                }
            }
            return Ok(vec![name(&acc), name(&at)]);
        }
        if bits == 0 {
            return Ok(vec![name(&acc)]);
        }
        Ok(vec![self.join(&acc, bits, op)?])
    }

    fn only_lane0(&mut self, acc: &str, bits: u8, start: Ex) -> Result<Scope, String> {
        if bits == WARP {
            let first = bin(Bop::Eq, name("lane"), Ex::Int(0));
            self.push(Stage::Set { var: acc.to_string(), value: Ex::Call("select".into(), vec![first, name(acc), start]) });
        }
        Ok(if bits == LANE { Scope::Warp } else { Scope::Block })
    }

    fn join(&mut self, acc: &str, bits: u8, op: ReduceOp) -> Result<Ex, String> {
        let d = self.defs[acc].clone();
        let scope = self.only_lane0(acc, bits, op.start(d.ty))?;
        self.meets(scope, "a reduction")?;
        let out = self.temp("r");
        let left = d.bits & !bits;
        self.define(&out, Def { ty: d.ty, bits: left, kind: Kind::Let })?;
        self.push(Stage::Reduce { dst: reg(&out), value: reg(acc), scope, op });
        Ok(name(&out))
    }

    pub fn reduce(&mut self, value: Ex, op: ReduceOp) -> Result<Ex, String> {
        let bits = self.bits(&value);
        if bits == 0 {
            return Err(format!("{value} is the same on every thread, there is nothing to reduce"));
        }
        let n = self.temp("acc");
        self.bind(&n, value, true)?;
        self.join(&n, bits, op)
    }

    pub fn open_scan(&mut self, var: &str, end: Ex, per: &[Per]) -> Result<Scanning, String> {
        let (place, count, scope) = match per {
            [Per::Thread] | [Per::Warp, Per::Lane] => ("thread", "threads", Scope::Block),
            [Per::Lane] => ("lane", "lanes", Scope::Warp),
            _ => return Err("a prefix scan runs per thread or per lane".into()),
        };
        self.meets(scope, "a prefix scan")?;
        if ty(&end, self)? != Ty::I32 {
            return Err("a prefix scan runs over an i32 axis".into());
        }
        let end = self.held("e", end)?;
        let outer = self.ctx;
        self.open();
        let base = self.temp("b");
        self.define(&base, Def { ty: Ty::I32, bits: self.bits(&end), kind: Kind::Let })?;
        self.bind(var, bin(Bop::Add, name(&base), name(place)), false)?;
        self.open();
        self.ctx |= if scope == Scope::Warp { LANE } else { BLOCK };
        Ok(Scanning { base, var: var.to_string(), end, count, scope, outer })
    }

    pub fn end_scan(&mut self, s: Scanning, op: ReduceOp, value: Ex, buf: &str, at: &dyn Fn(&mut Flow) -> Result<Vec<Ex>, String>) -> Result<(), String> {
        let t = ty(&value, self)?;
        let (carry, here, total) = (self.temp("c"), self.temp("h"), self.temp("t"));
        let live = bin(Bop::Lt, name(&s.var), s.end.clone());
        self.push(Stage::Set { var: here.clone(), value });
        let body = self.close();
        let spread = self.ctx;
        self.ctx = s.outer;
        self.bind(&here, op.start(t), true)?;
        self.push(Stage::If { cond: live.clone(), then: body, other: Vec::new() });
        self.push(Stage::Scan { var: here.clone(), total: total.clone(), scope: s.scope, op });
        self.define(&carry, Def { ty: t, bits: s.outer, kind: Kind::Var })?;
        self.defs.get_mut(&here).expect("bound above").bits = BLOCK;
        self.open();
        self.ctx = spread;
        let at = at(self)?;
        self.store(buf, &at, vec![op.joined(name(&carry), name(&here))])?;
        let stores = self.close();
        self.ctx = s.outer;
        self.push(Stage::If { cond: live, then: stores, other: Vec::new() });
        self.push(Stage::Set { var: carry.clone(), value: op.joined(name(&carry), name(&total)) });
        self.export(&carry);
        let body = self.close();
        self.push(Stage::Bind { var: carry, ty: t, value: op.start(t) });
        let lit = |v| Ix::value(Ex::Int(v));
        self.push(Stage::Loop { var: s.base.clone(), axis: s.base, start: lit(0), end: Ix::value(s.end), step: Ix::value(name(s.count)), schedule: Schedule::Serial, owner: Owner::Block, body });
        Ok(())
    }

    pub fn program(mut self, name: &str, params: Vec<Param>, symbols: Vec<Symbol>, threads: Threads, routines: Vec<Routine>) -> Program {
        let body = unroll(fuse_folds(self.close()));
        Program { name: name.to_string(), params, symbols, threads, shared: self.shared, body, routines }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Given {
    Value(Ex),
    Place(String, Vec<Ex>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct When {
    cond: Ex,
    before: u8,
}

fn plain_unroll(s: &Spread, body: &[Stage]) -> Result<(), String> {
    if s.unroll > 1 && !pure_body(body) {
        return Err(format!("{} is unrolled, so its body only loads and computes: no store, call, barrier or loop", s.var));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub struct Scanning {
    base: String,
    var: String,
    end: Ex,
    count: &'static str,
    scope: Scope,
    outer: u8,
}

fn rounds(form: Form, e: Ex) -> Ex {
    match e {
        Ex::Call(f, mut args) if f == "bf16" && form == Form::Bf16 => args.remove(0),
        e => e,
    }
}

fn constant_fits(e: &Ex, from: Ty, t: Ty) -> bool {
    let Ok(v) = value::eval(e, &Known).and_then(V::whole) else { return from == Ty::I32 && t != Ty::Bool };
    match t {
        Ty::Bool => false,
        Ty::I32 => i32::try_from(v).is_ok(),
        Ty::U32 => u32::try_from(v).is_ok(),
        Ty::U64 | Ty::Size => v >= 0,
        Ty::I64 | Ty::F32 | Ty::F64 => true,
    }
}

fn loadable(n: &str, form: Form) -> Result<Form, String> {
    if form == Form::F16 {
        return Err(format!("{n}: a kernel of statements has no f16 buffers yet; use bf16 or f32"));
    }
    Ok(form)
}

fn wide_fits(form: Form, width: u32) -> Result<(), String> {
    let bits = form.bits() * u64::from(width);
    if width > 1 && matches!(bits, 32 | 64 | 128) && matches!(form.bits(), 8 | 16 | 32) {
        return Ok(());
    }
    Err(format!("{width} values of {form} make {bits} bits, one access moves 32, 64 or 128"))
}

fn buffers(e: &Ex, out: &mut Vec<String>) {
    match e {
        Ex::Index(b, i) => {
            out.push(b.clone());
            buffers(i, out);
        }
        Ex::Neg(a) => buffers(a, out),
        Ex::Bin(_, a, b) => {
            buffers(a, out);
            buffers(b, out);
        }
        Ex::Call(_, args) => args.iter().for_each(|a| buffers(a, out)),
        Ex::Int(_) | Ex::Float(_) | Ex::Name(_) => {}
    }
}

fn pure_body(body: &[Stage]) -> bool {
    !Stage::any(body, &|s| !matches!(s, Stage::Bind { .. } | Stage::Set { .. } | Stage::If { .. }))
}

pub fn unroll(stages: Vec<Stage>) -> Vec<Stage> {
    let mut out = Vec::new();
    for s in stages {
        match s.map_bodies(&mut unroll) {
            Stage::Loop { var, axis, start: Ix::Value(start), end: Ix::Value(end), step: Ix::Value(step), schedule: Schedule::Unroll(n), owner, body } if pure_body(&body) => {
                let ty = if matches!(&*start, Ex::Call(f, _) if f == "i64") { Ty::I64 } else { Ty::I32 };
                let count = |k: u32| if ty == Ty::I64 { cast(ty, Ex::Int(i64::from(k))) } else { Ex::Int(i64::from(k)) };
                let times = |k: u32| if k == 1 { (*step).clone() } else { bin(Bop::Mul, (*step).clone(), count(k)) };
                let (bound, mut outer) = (defined_in(&body, false), defined_in(&body, true));
                outer.retain(|n| !bound.contains(n));
                let ahead = body
                    .iter()
                    .take_while(|s| {
                        let mut reads = Vec::new();
                        s.exprs().into_iter().for_each(|e| value::names(e, &mut reads));
                        matches!(s, Stage::Bind { .. }) && !reads.iter().any(|r| outer.contains(r))
                    })
                    .count();
                let (mut first, mut then) = (Vec::new(), Vec::new());
                for k in 0..n {
                    let at = if k == 0 { name(&var) } else { bin(Bop::Add, name(&var), times(k)) };
                    let mut copy = copied(body.clone(), &bound, k, &var, &at);
                    then.extend(copy.split_off(ahead));
                    first.extend(copy);
                }
                let rest = format!("0r{}_{var}", out.len());
                first.extend(then);
                first.push(Stage::Set { var: rest.clone(), value: bin(Bop::Add, name(&var), times(n)) });
                let wide = bin(Bop::Sub, (*end).clone(), times(n - 1));
                out.push(Stage::Bind { var: rest.clone(), ty, value: (*start).clone() });
                out.push(Stage::Loop {
                    var: var.clone(),
                    axis: axis.clone(),
                    start: Ix::Value(start),
                    end: Ix::value(wide),
                    step: Ix::value(times(n)),
                    schedule: Schedule::Thread,
                    owner,
                    body: first,
                });
                out.push(Stage::Loop { var, axis, start: Ix::value(name(&rest)), end: Ix::Value(end), step: Ix::Value(step), schedule: Schedule::Thread, owner, body });
            }
            s => out.push(s),
        }
    }
    out
}

fn copied(body: Vec<Stage>, bound: &[String], k: u32, var: &str, at: &Ex) -> Vec<Stage> {
    let own = |n: &str| if bound.iter().any(|b| b == n) { format!("{k}_{n}") } else { n.to_string() };
    let text = |e: &Ex| bound.iter().fold(value::subst(e, var, at), |e, b| value::subst(&e, b, &name(&own(b))));
    Stage::map(Stage::map_ex(body, &text), &mut |s| {
        vec![match s {
            Stage::Bind { var, ty, value } => Stage::Bind { var: own(&var), ty, value },
            Stage::Set { var, value } => Stage::Set { var: own(&var), value },
            s => s,
        }]
    })
}

pub fn fuse_folds(stages: Vec<Stage>) -> Vec<Stage> {
    let stages: Vec<Stage> = stages.into_iter().map(|s| s.map_bodies(&mut fuse_folds)).collect();
    let mut out: Vec<Stage> = Vec::new();
    for s in stages {
        let merged = match &s {
            Stage::Loop { var, start, end, step, owner, schedule, body, .. } if *owner != Owner::Block && pure_body(body) => partner(&out, start, end, step, *owner, *schedule).and_then(|p| {
                let between = &out[p + 1..];
                let reads = reads_of(body);
                let (bound, mut set) = (defined_in(body, false), defined_in(body, true));
                set.retain(|n| !bound.contains(n));
                let (own, kept): (Vec<Stage>, Vec<Stage>) = between.iter().cloned().partition(|s| matches!(s, Stage::Bind { var, value, .. } if set.contains(var) && simple_start(value)));
                let Stage::Loop { body: first, .. } = &out[p] else { return None };
                let (taken, later) = (defined_in(first, false), reads_of(&kept));
                let changed = defined_in(first, true);
                let free = own.len() == set.len()
                    && !reads.iter().any(|r| changed.contains(r))
                    && !kept.iter().any(|s| s.defines().is_some_and(|n| reads.contains(n)))
                    && !set.iter().any(|n| later.contains(n))
                    && !bound.iter().any(|n| taken.contains(n));
                free.then(|| (p, own, kept, var.clone(), body.clone()))
            }),
            _ => None,
        };
        let Some((p, own, kept, var, body)) = merged else {
            out.push(s);
            continue;
        };
        out.truncate(p + 1);
        let Some(Stage::Loop { var: first, body: into, .. }) = out.last_mut() else { unreachable!("the partner is a loop") };
        let first = first.clone();
        into.extend(Stage::map_ex(body, &|e| value::subst(e, &var, &Ex::Name(first.clone()))));
        let l = out.pop().expect("found above");
        out.extend(own);
        out.push(l);
        out.extend(kept);
    }
    out
}

fn reads_of(stages: &[Stage]) -> Vec<String> {
    let mut out = Vec::new();
    Stage::walk(stages, &mut |s| {
        s.exprs().into_iter().for_each(|e| value::names(e, &mut out));
        if let Stage::Reduce { value, .. } = s {
            out.push(value.buf.clone());
        }
    });
    out
}

fn defined_in(stages: &[Stage], changed: bool) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    Stage::walk(stages, &mut |s| {
        if let Some(n) = s.defines().filter(|_| matches!(s, Stage::Set { .. }) == changed)
            && !out.contains(n)
        {
            out.push(n.clone());
        }
    });
    out
}

fn simple_start(e: &Ex) -> bool {
    let mut names = Vec::new();
    value::names(e, &mut names);
    names.is_empty()
}

fn partner(out: &[Stage], start: &Ix, end: &Ix, step: &Ix, owner: Owner, schedule: Schedule) -> Option<usize> {
    for (i, s) in out.iter().enumerate().rev() {
        match s {
            Stage::Bind { .. } => {}
            Stage::Reduce { dst, .. } if dst.map.is_empty() => {}
            Stage::Loop { start: a, end: b, step: c, owner: o, schedule: d, body, .. } if a == start && b == end && c == step && *o == owner && *d == schedule && pure_body(body) => return Some(i),
            _ => return None,
        }
    }
    None
}

pub fn form_of(t: Scalar) -> Form {
    match t {
        Scalar::F32 => Form::F32,
        Scalar::U32 => Form::U32,
        Scalar::Bf16 => Form::Bf16,
        Scalar::I32 => Form::I32,
        Scalar::U8 => Form::U8,
        Scalar::F16 => Form::F16,
        Scalar::I8 => Form::I8,
        Scalar::U64 => Form::U64,
        Scalar::F64 => Form::F64,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub name: String,
    pub params: Vec<Param>,
    pub symbols: Vec<Symbol>,
    pub threads: Threads,
    shared: Vec<Shared>,
    body: Vec<Stage>,
    routines: Vec<Routine>,
}

struct Known;

impl value::Values for Known {
    fn value(&self, _: &str) -> Option<V> {
        None
    }

    fn part(&self, _: &str, _: usize) -> Option<V> {
        None
    }

    fn load(&self, buf: &str, _: i64) -> Result<V, String> {
        Err(format!("{buf} is not known when the kernel is built"))
    }
}

struct Binding<'a> {
    name: &'a str,
    symbols: Vec<(String, Ex)>,
}

impl Binding<'_> {
    fn new<'a>(name: &'a str, symbols: &[Symbol], shape: &Shape) -> Result<Binding<'a>, String> {
        let bound = symbols
            .iter()
            .map(|s| {
                let given = match shape.get(&s.name) {
                    Some(toml::Value::Float(v)) => Some(*v),
                    Some(toml::Value::Integer(v)) => Some(*v as f64),
                    Some(toml::Value::Boolean(b)) => Some(f64::from(u8::from(*b))),
                    Some(v) => return Err(format!("{name}: symbol {} is {v}, not a number", s.name)),
                    None => None,
                };
                let v = given.or(s.default).ok_or_else(|| format!("{name}: the model gives no {}", s.name))?;
                let e = match s.ty {
                    SymTy::I32 if v.fract() != 0.0 || v.abs() > f64::from(i32::MAX) => return Err(format!("{name}: symbol {} is {v}, not an i32", s.name)),
                    SymTy::I32 => Ex::Int(v as i64),
                    SymTy::F32 if v.is_infinite() && v > 0.0 => infinity(Ty::F32),
                    SymTy::F32 if v < 0.0 || v.is_nan() => return Err(format!("{name}: symbol {} is {v}, a real symbol is zero or more", s.name)),
                    SymTy::F32 => Ex::Float(format!("{v:e}")),
                    SymTy::Bool => Ex::Name((v != 0.0).to_string()),
                };
                Ok((s.name.clone(), e))
            })
            .collect::<Result<_, _>>()?;
        Ok(Binding { name, symbols: bound })
    }

    fn ex(&self, e: &Ex) -> Ex {
        self.symbols.iter().fold(e.clone(), |e, (n, v)| value::subst(&e, n, v))
    }

    fn size(&self, e: &Ex) -> Result<u64, String> {
        let v = value::eval(&self.ex(e), &Known)?.whole()?;
        u64::try_from(v).ok().filter(|v| *v > 0).ok_or_else(|| format!("{}: size {e} is {v}", self.name))
    }

    fn shared(&self, list: &[Shared], t: &Target) -> Result<Vec<Buffer>, String> {
        list.iter()
            .map(|(n, form, sizes)| {
                if sizes.is_empty() {
                    let mut b = Buffer::flat(n, Space::Staged, &[u64::from(t.smem_limit) * 8 / form.bits()], *form)?;
                    b.inside = Some("launch".into());
                    return Ok(b);
                }
                let count = sizes.iter().try_fold(1u64, |all, s| {
                    all.checked_mul(self.size(s)?)
                        .filter(|n| *n <= u64::from(t.smem_limit))
                        .ok_or_else(|| format!("{}: shared {n} is larger than the {} bytes the target holds", self.name, t.smem_limit))
                });
                Buffer::flat(n, Space::Staged, &[count?], *form)
            })
            .collect()
    }
}

fn lanewise(body: &[Stage]) -> bool {
    let mut found = false;
    Stage::walk(body, &mut |s| {
        found |= matches!(s, Stage::Store { by: By::Lane0 | By::Warp0, .. } | Stage::Atomic { by: By::Lane0 | By::Warp0, .. });
        let mut read = Vec::new();
        s.exprs().into_iter().for_each(|e| value::names(e, &mut read));
        found |= read.iter().any(|n| ["warp", "warps", "lane", "lanes"].contains(&n.as_str()));
    });
    found
}

fn joins(body: &[Stage]) -> bool {
    Stage::any(body, &|s| matches!(s, Stage::Reduce { .. } | Stage::Arg { .. } | Stage::Scan { .. }))
}

impl Program {
    pub fn build(&self, t: &Target, shape: &Shape) -> Result<crate::Kernel, String> {
        let ir = self.kernel(t, shape)?;
        let k = crate::Kernel { name: crate::desc::intern_public(&self.name), target: *t, params: self.params.clone(), threads: ir.grid.threads(), smem_bytes: 0, body: Body::Ir(ir) };
        k.validate()?;
        Ok(k)
    }

    pub fn kernel(&self, t: &Target, shape: &Shape) -> Result<Kernel, String> {
        let at = Binding::new(&self.name, &self.symbols, shape)?;
        let joins = joins(&self.body) || self.routines.iter().any(|r| joins(&r.body));
        let threads = match &self.threads {
            Threads::Fixed(e) => at.size(e)? as u32,
            Threads::Launch if joins => return Err(format!("{}: a reduction needs a fixed thread count", self.name)),
            Threads::Launch => t.max_threads,
        };
        let lanes = t.warp_size.max(1);
        let lanewise = lanewise(&self.body) || self.routines.iter().any(|r| lanewise(&r.body));
        if lanewise && matches!(self.threads, Threads::Launch) {
            return Err(format!("{}: warps and lanes need a fixed thread count", self.name));
        }
        if (joins || lanewise) && !threads.is_multiple_of(lanes) {
            return Err(format!("{}: {threads} threads do not fill warps of {lanes}, a reduction, warp or lane needs whole warps", self.name));
        }
        let mut buffers: Vec<Buffer> =
            self.params.iter().map(|p| Buffer::flat(p.name, if p.role == Role::Value { Space::Scalar } else { Space::Global }, &[1], form_of(p.ty))).collect::<Result<_, _>>()?;
        buffers.extend(at.shared(&self.shared, t)?);
        let grid = if threads.is_multiple_of(lanes) { Grid::new("", 1, threads / lanes, lanes) } else { Grid::new("", 1, 1, threads) };
        let mut functions = Vec::new();
        for r in &self.routines {
            let at = Binding::new(&r.name, &r.symbols, shape)?;
            functions.push(Function {
                name: r.name.clone(),
                params: r.args.iter().map(|a| Ok((Buffer::flat(&a.name, if a.sizes.is_some() { Space::Global } else { Space::Scalar }, &[1], a.form)?, a.write))).collect::<Result<_, String>>()?,
                returns: r.returns.clone(),
                shared: at.shared(&r.shared, t)?,
                whole_block: r.whole_block,
                body: Stage::map_ex(r.body.clone(), &|e| at.ex(e)),
            });
        }
        let fixed: u64 = buffers.iter().chain(functions.iter().flat_map(|f| &f.shared)).filter(|b| b.space == Space::Staged && b.inside.is_none()).map(Buffer::bytes).sum();
        if fixed > u64::from(t.smem_limit) {
            return Err(format!("{}: {fixed} bytes of shared arrays, the target holds {}", self.name, t.smem_limit));
        }
        Ok(Kernel {
            name: self.name.clone(),
            axes: Vec::new(),
            consts: Vec::new(),
            buffers,
            grid,
            body: Stage::map_ex(self.body.clone(), &|e| at.ex(e)),
            align: 0,
            regions: Vec::new(),
            hints: None,
            functions,
        })
    }
}
