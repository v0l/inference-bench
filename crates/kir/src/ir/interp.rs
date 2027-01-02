use super::value::{self, V, Values};
use super::{Access, Buffer, By, Form, Ix, Kernel, ReduceOp, Scope, Space, Stage};
use crate::expr::Expr;
use crate::stmt::{Ex, Ty};
use std::collections::HashMap;

pub struct Funcs {
    pub gated: Expr,
    pub mapped: Expr,
    pub consts: Vec<(String, f64)>,
}

impl Default for Funcs {
    fn default() -> Funcs {
        Funcs { gated: Expr::parse("silu(g) * u").expect("gated parses"), mapped: Expr::parse("silu(x)").expect("mapped parses"), consts: vec![("eps".into(), 1e-6)] }
    }
}

pub type Memory = HashMap<String, Vec<f64>>;

#[derive(Clone, Copy, Debug)]
pub struct Launch {
    pub grid: [i64; 3],
    pub threads: Option<u32>,
}

pub fn e4m3(code: u8) -> f64 {
    let s = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((code >> 3) & 0xf) as i32;
    let m = (code & 7) as f64;
    s * if e == 0 { m / 8.0 * 2f64.powi(-6) } else { (1.0 + m / 8.0) * 2f64.powi(e - 7) }
}

pub fn e2m1(code: u8) -> f64 {
    const V: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = V[(code & 7) as usize];
    if code & 8 != 0 { -v } else { v }
}

pub fn code(form: Form, raw: f64) -> f64 {
    match form {
        Form::Fp8 { .. } | Form::Mxfp8 { .. } => e4m3(raw as u8),
        Form::E8m0 => 2f64.powi(raw as i32 - 127),
        Form::Fp4 { .. } => e2m1(raw as u8),
        _ => raw,
    }
}

fn expand(e: &Expr, f: &Funcs) -> Result<Expr, String> {
    Ok(match e {
        Expr::Call("gated", args) => {
            let (g, u) = (expand(&args[0], f)?, expand(&args[1], f)?);
            f.gated.subst(&|n| match n {
                "g" => Some(g.clone()),
                "u" => Some(u.clone()),
                _ => None,
            })?
        }
        Expr::Call("mapped", args) => {
            let x = expand(&args[0], f)?;
            f.mapped.subst(&|n| (n == "x").then(|| x.clone()))?
        }
        Expr::Call(name, args) => Expr::Call(name, args.iter().map(|a| expand(a, f)).collect::<Result<_, _>>()?),
        Expr::Neg(a) => Expr::Neg(Box::new(expand(a, f)?)),
        Expr::Bin(op, a, b) => Expr::Bin(*op, Box::new(expand(a, f)?), Box::new(expand(b, f)?)),
        e => e.clone(),
    })
}

#[derive(Clone, Debug)]
struct Place {
    key: String,
    shared: bool,
    form: Form,
    at: i64,
}

#[derive(Clone, Debug, Default)]
struct Thread {
    vars: HashMap<String, i64>,
    values: HashMap<String, Vec<V>>,
    places: HashMap<String, Place>,
    given: Vec<V>,
}

#[derive(Clone, Copy)]
struct Indexed<'a> {
    f: &'a Funcs,
    extents: &'a HashMap<String, i64>,
    single_grid: bool,
}

struct Block<'a> {
    k: &'a Kernel,
    indexed: Option<Indexed<'a>>,
    global: &'a mut Memory,
    local: Memory,
    threads: Vec<Thread>,
    lanes: usize,
}

struct At<'a, 'b> {
    b: &'a Block<'b>,
    t: usize,
}

impl Values for At<'_, '_> {
    fn value(&self, n: &str) -> Option<V> {
        self.part(n, 0)
    }

    fn part(&self, n: &str, k: usize) -> Option<V> {
        self.b.threads[self.t].values.get(n)?.get(k).copied()
    }

    fn load(&self, buf: &str, at: i64) -> Result<V, String> {
        self.b.cell(self.b.place(self.t, buf)?, at)
    }
}

fn reals(v: Vec<V>) -> Result<Vec<f64>, String> {
    v.into_iter().map(|v| v.to_cell(Form::F64)).collect()
}

impl Block<'_> {
    fn buffer(&self, name: &str) -> Result<&Buffer, String> {
        self.k.buffer(name).ok_or_else(|| format!("kernel {}: no buffer {name}", self.k.name))
    }

    fn mem(&mut self, name: &str) -> Result<&mut Vec<f64>, String> {
        let b = self.k.buffer(name).ok_or_else(|| format!("kernel {}: no buffer {name}", self.k.name))?;
        let mem = if b.space == Space::Global { &mut *self.global } else { &mut self.local };
        if !mem.contains_key(name) {
            mem.insert(name.to_string(), vec![0.0; (b.ring * b.span()) as usize]);
        }
        Ok(mem.get_mut(name).expect("inserted above"))
    }

    fn place(&self, t: usize, buf: &str) -> Result<&Place, String> {
        self.threads[t].places.get(buf).ok_or_else(|| format!("{}: no buffer {buf}", self.k.name))
    }

    fn cell(&self, p: &Place, at: i64) -> Result<V, String> {
        let from = if p.shared { &self.local } else { &*self.global };
        let cells = from.get(&p.key).ok_or_else(|| format!("{}: nothing bound to {}", self.k.name, p.key));
        let i = p.at + at;
        let cell = usize::try_from(i).ok().and_then(|i| cells.ok()?.get(i));
        V::from_cell(p.form, *cell.ok_or_else(|| format!("{}: {}[{i}] is outside the buffer", self.k.name, p.key))?)
    }

    fn set_cell(&mut self, p: &Place, at: i64, v: V) -> Result<(), String> {
        let (i, cell) = (p.at + at, v.to_cell(p.form)?);
        let to = if p.shared { self.local.get_mut(&p.key) } else { self.global.get_mut(&p.key) };
        let slot = usize::try_from(i).ok().and_then(|i| to?.get_mut(i));
        *slot.ok_or_else(|| format!("{}: {}[{i}] is outside the buffer", self.k.name, p.key))? = cell;
        Ok(())
    }

    fn eval(&self, t: usize, e: &Ex) -> Result<V, String> {
        value::eval(e, &At { b: self, t }).map_err(|e| format!("{}: {e}", self.k.name))
    }

    fn ix(&self, t: usize, i: &Ix) -> Result<V, String> {
        match (self.indexed, i) {
            (Some(x), i) => {
                let th = &self.threads[t];
                i.eval(&|n| th.vars.get(n).or_else(|| x.extents.get(n)).copied()).map(V::I64)
            }
            (None, Ix::Value(e)) => self.eval(t, e),
            (None, i) => Err(format!("{}: index {i} has no typed form", self.k.name)),
        }
    }

    fn whole(&self, t: usize, i: &Ix) -> Result<i64, String> {
        self.ix(t, i)?.whole()
    }

    fn bind(&mut self, t: usize, var: &str, ty: Ty, v: i64) {
        match self.indexed {
            Some(_) => {
                self.threads[t].vars.insert(var.to_string(), v);
            }
            None => self.put(t, var, vec![V::of(ty, v)]),
        }
    }

    fn index(&self, t: usize, a: &Access) -> Result<(Place, i64), String> {
        let e = a.index().ok_or_else(|| format!("access {a} has no typed index"))?;
        Ok((self.place(t, &a.buf)?.clone(), self.eval(t, e)?.whole()?))
    }

    fn offsets(&self, t: usize, a: &Access) -> Result<Vec<usize>, String> {
        let b = self.buffer(&a.buf)?;
        let mut coords: Vec<i64> = a.map.iter().map(|i| self.whole(t, i)).collect::<Result<_, _>>()?;
        let ring = (b.ring > 1) as usize;
        if coords.len() != b.dims.len() + ring {
            return Err(format!("access {a} has {} coordinates, buffer {} has {}", coords.len(), b.name, b.dims.len() + ring));
        }
        if ring == 1 && (coords[0] < 0 || coords[0] as u64 >= b.ring) {
            return Err(format!("access {a} reaches slot {} of a ring of {}", coords[0], b.ring));
        }
        let mut out = Vec::new();
        for j in 0..a.width.max(1) as i64 {
            if j > 0 {
                *coords.last_mut().expect("rank checked") += 1;
            }
            for (c, d) in coords[ring..].iter().zip(&b.dims) {
                if *c < 0 || *c as u64 >= *d {
                    return Err(format!("access {a} reaches {coords:?} outside {} {:?}", b.name, b.dims));
                }
            }
            let u: Vec<u64> = coords.iter().map(|c| *c as u64).collect();
            out.push(b.at(&u)? as usize);
        }
        Ok(out)
    }

    fn read(&mut self, t: usize, a: &Access) -> Result<Vec<V>, String> {
        if self.indexed.is_none() {
            let (p, i) = self.index(t, a)?;
            return (0..i64::from(a.width)).map(|k| self.cell(&p, i + k)).collect();
        }
        if a.map.is_empty() && self.k.buffer(&a.buf).is_none() {
            return self.reg(t, &a.buf);
        }
        let offs = self.offsets(t, a)?;
        let mem = self.mem(&a.buf)?;
        Ok(offs.iter().map(|o| V::F64(mem[*o])).collect())
    }

    fn write(&mut self, t: usize, a: &Access, v: Vec<V>) -> Result<(), String> {
        if self.indexed.is_none() {
            let (p, i) = self.index(t, a)?;
            return v.into_iter().enumerate().try_for_each(|(k, v)| self.set_cell(&p, i + k as i64, v));
        }
        let offs = self.offsets(t, a)?;
        if offs.len() != v.len() {
            return Err(format!("store {a} of {} values from {}", offs.len(), v.len()));
        }
        let v = reals(v)?;
        let mem = self.mem(&a.buf)?;
        for (o, x) in offs.iter().zip(v) {
            mem[*o] = x;
        }
        Ok(())
    }

    fn read_reals(&mut self, t: usize, a: &Access) -> Result<Vec<f64>, String> {
        reals(self.read(t, a)?)
    }

    fn reg_reals(&self, t: usize, name: &str) -> Result<Vec<f64>, String> {
        reals(self.reg(t, name)?)
    }

    fn put(&mut self, t: usize, n: &str, v: Vec<V>) {
        self.threads[t].values.insert(n.to_string(), v);
    }

    fn put_reals(&mut self, t: usize, n: &str, v: Vec<f64>) {
        self.put(t, n, v.into_iter().map(V::F64).collect());
    }

    fn reg(&self, t: usize, n: &str) -> Result<Vec<V>, String> {
        self.threads[t].values.get(n).cloned().ok_or_else(|| format!("kernel {}: register {n} is not set", self.k.name))
    }

    fn mapped(&self, t: usize, e: &Expr, x: Indexed) -> Result<Vec<f64>, String> {
        let e = expand(e, x.f)?;
        let mut names = Vec::new();
        e.names(&mut names);
        let th = &self.threads[t];
        let width = names.iter().filter_map(|n| th.values.get(n)).map(Vec::len).max().unwrap_or(1);
        (0..width)
            .map(|j| {
                e.eval(&|n| {
                    if let Some(r) = th.values.get(n) {
                        return r.get(j).or(r.first()).and_then(|v| v.to_cell(Form::F64).ok());
                    }
                    x.f.consts.iter().chain(&self.k.consts).find(|(c, _)| c == n).map(|(_, v)| *v).or_else(|| x.extents.get(n).map(|v| *v as f64))
                })
                .ok_or_else(|| format!("kernel {}: cannot evaluate {e}", self.k.name))
            })
            .collect()
    }

    fn pointer(&self, t: usize, e: &Ex) -> Result<Place, String> {
        match e {
            Ex::Index(b, i) => {
                let p = self.place(t, b)?.clone();
                Ok(Place { at: p.at + self.eval(t, i)?.whole()?, ..p })
            }
            Ex::Call(f, args) if f == "select" && args.len() == 3 => self.pointer(t, &args[if self.eval(t, &args[0])?.truth()? { 1 } else { 2 }]),
            e => Err(format!("{e} is not a place in a buffer")),
        }
    }

    fn holds(&self, by: By, t: usize) -> bool {
        match by {
            By::All => true,
            By::Lane0 => t.is_multiple_of(self.lanes),
            By::Warp0 => t < self.lanes,
            By::Thread0 => t == 0,
        }
    }

    fn holders(&self, by: By, active: &[usize]) -> Vec<usize> {
        active.iter().copied().filter(|t| self.holds(by, *t)).collect()
    }

    fn groups<'m>(&self, active: &'m [usize], scope: Scope) -> impl Iterator<Item = &'m [usize]> + use<'m> {
        let size = if scope == Scope::Warp { self.lanes } else { self.threads.len() };
        active.chunk_by(move |a, b| a / size == b / size)
    }

    fn tree(&self, op: ReduceOp, mut v: Vec<V>) -> Result<V, String> {
        while v.len() > 1 {
            let half = v.len() / 2;
            v = (0..half).map(|i| op.join(v[i], v[i + half])).collect::<Result<_, _>>()?;
        }
        Ok(v[0])
    }

    fn fold(&self, op: ReduceOp, like: V, v: Vec<V>) -> Result<V, String> {
        let start = self.eval(0, &op.start(like.ty()))?;
        v.into_iter().try_fold(start, |a, b| op.join(a, b))
    }

    fn deliver(&mut self, group: &[usize], dst: &Access, v: V) -> Result<(), String> {
        if dst.map.is_empty() {
            group.iter().for_each(|t| self.put(*t, &dst.buf, vec![v]));
            return Ok(());
        }
        self.write(group[0], dst, vec![v])
    }

    fn reduce(&mut self, active: &[usize], dst: &Access, value: &Access, scope: Scope, op: ReduceOp) -> Result<(), String> {
        let Some(x) = self.indexed else { return self.reduce_warps(active, dst, &value.buf, scope, op) };
        if scope == Scope::Grid {
            return if x.single_grid { Ok(()) } else { Err(format!("kernel {}: a grid reduce runs as a second launch", self.k.name)) };
        }
        for g in self.groups(active, scope) {
            let v = g.iter().map(|t| Ok(self.read(*t, value)?[0])).collect::<Result<_, String>>()?;
            let acc = self.fold(op, V::F64(0.0), v)?;
            self.deliver(g, dst, acc)?;
        }
        Ok(())
    }

    fn reduce_warps(&mut self, active: &[usize], dst: &Access, value: &str, scope: Scope, op: ReduceOp) -> Result<(), String> {
        let mut warps = Vec::new();
        for g in self.groups(active, Scope::Warp) {
            if g.len() != self.lanes {
                return Err(format!("{}: {} of {} lanes reach a reduction", self.k.name, g.len(), self.lanes));
            }
            let v = g.iter().map(|t| Ok(self.reg(*t, value)?[0])).collect::<Result<Vec<_>, String>>()?;
            warps.push((g, self.tree(op, v)?));
        }
        if scope == Scope::Warp {
            return warps.into_iter().try_for_each(|(g, v)| self.deliver(g, dst, v));
        }
        if active.len() != self.threads.len() {
            return Err(format!("{}: {} of {} threads reach a block reduction", self.k.name, active.len(), self.threads.len()));
        }
        let mut parts: Vec<V> = warps.iter().map(|w| w.1).collect();
        let v = if parts.len() == 1 {
            parts[0]
        } else if dst.index().is_some() {
            let start = self.eval(0, &op.start(parts[0].ty()))?;
            parts.resize(self.lanes, start);
            self.tree(op, parts)?
        } else {
            self.fold(op, parts[0], parts)?
        };
        self.deliver(active, dst, v)
    }

    fn arg(&mut self, active: &[usize], v: &str, i: &str, scope: Scope, op: ReduceOp) -> Result<(), String> {
        for g in self.groups(active, scope) {
            let mut best: Option<(V, V)> = None;
            for t in g {
                let (a, n) = (self.reg(*t, v)?[0], self.reg(*t, i)?[0]);
                let wins = match best {
                    None => true,
                    Some((b, m)) if a == b => n.whole()? < m.whole()?,
                    Some((b, _)) => a == op.join(a, b)?,
                };
                if wins {
                    best = Some((a, n));
                }
            }
            let (a, n) = best.ok_or("an arg max over no threads")?;
            for t in g {
                self.put(*t, v, vec![a]);
                self.put(*t, i, vec![n]);
            }
        }
        Ok(())
    }

    fn scan(&mut self, active: &[usize], var: &str, total: &str, scope: Scope, op: ReduceOp) -> Result<(), String> {
        for g in self.groups(active, scope) {
            let mut before: Option<V> = None;
            for warp in g.chunks(self.lanes) {
                let mut v: Vec<V> = warp.iter().map(|t| Ok(self.reg(*t, var)?[0])).collect::<Result<_, String>>()?;
                let mut o = 1;
                while o < v.len() {
                    v = (0..v.len()).map(|i| if i >= o { op.join(v[i - o], v[i]) } else { Ok(v[i]) }).collect::<Result<_, _>>()?;
                    o *= 2;
                }
                let sum = *v.last().ok_or("a scan over no threads")?;
                for (t, x) in warp.iter().zip(v) {
                    let x = before.map_or(Ok(x), |b| op.join(b, x))?;
                    self.put(*t, var, vec![x]);
                }
                before = Some(before.map_or(Ok(sum), |b| op.join(b, sum))?);
            }
            let acc = before.ok_or("a scan over no threads")?;
            g.iter().for_each(|t| self.put(*t, total, vec![acc]));
        }
        Ok(())
    }

    fn call(&mut self, active: &[usize], dst: &[(String, Ty)], f: &str, args: &[Ex]) -> Result<(), String> {
        let k = self.k;
        let f = k.functions.iter().find(|g| g.name == f).ok_or_else(|| format!("there is no function {f}"))?;
        if f.whole_block && active.len() != self.threads.len() {
            return Err(format!("{}: {} of {} threads call {}", k.name, active.len(), self.threads.len(), f.name));
        }
        let mut inner = vec![Thread::default(); self.threads.len()];
        for &t in active {
            inner[t] = frame(&self.threads[t]);
            for (e, (b, _)) in args.iter().zip(&f.params) {
                if b.space == Space::Scalar {
                    inner[t].values.insert(b.name.clone(), vec![self.eval(t, e)?]);
                } else {
                    inner[t].places.insert(b.name.clone(), self.pointer(t, e)?);
                }
            }
            for b in &f.shared {
                inner[t].places.insert(b.name.clone(), Place { key: format!("{}.{}", f.name, b.name), shared: true, form: b.form, at: 0 });
            }
        }
        for b in &f.shared {
            self.local.insert(format!("{}.{}", f.name, b.name), vec![0.0; b.dims[0] as usize]);
        }
        let outer = std::mem::replace(&mut self.threads, inner);
        let ran = self.exec(&f.body, active);
        let inner = std::mem::replace(&mut self.threads, outer);
        ran?;
        for &t in active {
            for ((n, _), v) in dst.iter().zip(&inner[t].given) {
                self.put(t, n, vec![*v]);
            }
        }
        Ok(())
    }

    fn exec(&mut self, stages: &[Stage], active: &[usize]) -> Result<(), String> {
        for s in stages {
            self.step(s, active)?;
        }
        Ok(())
    }

    fn step(&mut self, s: &Stage, active: &[usize]) -> Result<(), String> {
        match s {
            Stage::Bind { .. }
            | Stage::Set { .. }
            | Stage::View { .. }
            | Stage::Pack { .. }
            | Stage::While { .. }
            | Stage::If { .. }
            | Stage::Atomic { .. }
            | Stage::Arg { .. }
            | Stage::Scan { .. }
            | Stage::Call { .. }
            | Stage::Return { .. }
                if self.indexed.is_some() =>
            {
                return Err(format!("kernel {}: {s:?} is a typed stage, ir::interp::run_typed takes it", self.k.name));
            }
            Stage::When { .. } | Stage::Decode { .. } | Stage::Dot { .. } | Stage::Gather { .. } | Stage::Lookup { .. } | Stage::Scatter { .. } | Stage::Let { .. } if self.indexed.is_none() => {
                return Err(format!("{}: {s:?} is an untyped stage", self.k.name));
            }
            Stage::Bind { var, value, .. } | Stage::Set { var, value } => {
                for &t in active {
                    let v = self.eval(t, value)?;
                    self.put(t, var, vec![v]);
                }
            }
            Stage::Let { var, value } => {
                for &t in active {
                    let v = self.whole(t, value)?;
                    self.threads[t].vars.insert(var.clone(), v);
                }
            }
            Stage::View { name, at } => {
                for &t in active {
                    let p = self.pointer(t, at)?;
                    self.threads[t].places.insert(name.clone(), p);
                }
            }
            Stage::Pack { dst, parts } => {
                for &t in active {
                    let v = parts.iter().map(|p| self.eval(t, p)).collect::<Result<_, _>>()?;
                    self.put(t, dst, v);
                }
            }
            Stage::Loop { var, start, end, step, body, .. } => {
                let mut left: Vec<(usize, i64, i64, i64)> = Vec::new();
                let mut ty = Ty::I32;
                for &t in active {
                    let (a, b, c) = (self.ix(t, start)?, self.whole(t, end)?, self.whole(t, step)?);
                    ty = a.ty();
                    left.push((t, a.whole()?, b, c));
                }
                if let Some(l) = left.iter().find(|l| l.3 <= 0) {
                    return Err(format!("{}: loop {var} has step {}", self.k.name, l.3));
                }
                loop {
                    left.retain(|l| l.1 < l.2);
                    if left.is_empty() {
                        break;
                    }
                    left.iter().for_each(|l| self.bind(l.0, var, ty, l.1));
                    self.exec(body, &left.iter().map(|l| l.0).collect::<Vec<_>>())?;
                    left.iter_mut().for_each(|l| l.1 += l.3);
                }
            }
            Stage::While { cond, body } => {
                let mut live = active.to_vec();
                loop {
                    live = passing(&live, |t| self.eval(t, cond)?.truth())?;
                    if live.is_empty() {
                        break;
                    }
                    self.exec(body, &live)?;
                }
            }
            Stage::If { cond, then, other } => {
                let yes = passing(active, |t| self.eval(t, cond)?.truth())?;
                let no: Vec<usize> = active.iter().copied().filter(|t| !yes.contains(t)).collect();
                for (list, body) in [(yes, then), (no, other)] {
                    if !list.is_empty() {
                        self.exec(body, &list)?;
                    }
                }
            }
            Stage::When { lhs, rhs, body } => {
                let yes = passing(active, |t| Ok(self.whole(t, lhs)? < self.whole(t, rhs)?))?;
                if !yes.is_empty() {
                    self.exec(body, &yes)?;
                }
            }
            Stage::Load { dst, src, .. } => {
                for &t in active {
                    let v = self.read(t, src)?;
                    self.put(t, dst, v);
                }
            }
            Stage::Store { dst, value, by, .. } => {
                for t in self.holders(*by, active) {
                    let v = self.reg(t, value)?;
                    self.write(t, dst, v)?;
                }
            }
            Stage::Decode { dst, src, scales, format, .. } => {
                for &t in active {
                    let raw = self.read_reals(t, src)?;
                    let mut scale = 1.0;
                    for sa in scales {
                        let form = self.buffer(&sa.buf)?.form;
                        scale *= code(form, self.read_reals(t, sa)?[0]);
                    }
                    let v = match (format, scales.len()) {
                        (Form::Affine(a), 2) if a.bias.is_some() => {
                            let (s, b) = (self.read_reals(t, &scales[0])?[0], self.read_reals(t, &scales[1])?[0]);
                            raw.iter().map(|r| s * r + b).collect()
                        }
                        _ => raw.iter().map(|r| code(*format, *r) * scale).collect(),
                    };
                    self.put_reals(t, dst, v);
                }
            }
            Stage::Dot { acc, a, b, .. } => {
                for &t in active {
                    let (x, y) = (self.reg_reals(t, a)?, self.read_reals(t, b)?);
                    if x.len() != y.len() {
                        return Err(format!("dot {a} . {b}: {} by {} values", x.len(), y.len()));
                    }
                    let mut v = self.read_reals(t, acc)?;
                    v[0] += x.iter().zip(&y).map(|(p, q)| p * q).sum::<f64>();
                    if acc.map.is_empty() {
                        self.put_reals(t, &acc.buf, v);
                    } else {
                        self.write(t, acc, v.into_iter().map(V::F64).collect())?;
                    }
                }
            }
            Stage::Map { dst, expr } => {
                let x = self.indexed.ok_or_else(|| format!("{}: {s:?} is an untyped stage", self.k.name))?;
                for &t in active {
                    let v = self.mapped(t, expr, x)?;
                    self.put_reals(t, dst, v);
                }
            }
            Stage::Gather { dst, src, index } | Stage::Lookup { dst, src, index } => {
                for &t in active {
                    let i = self.reg_reals(t, index)?[0] as usize;
                    let v = self.mem(src)?.get(i).copied().ok_or_else(|| format!("gather {src}[{i}] is out of range"))?;
                    self.put_reals(t, dst, vec![v]);
                }
            }
            Stage::Scatter { dst, value, index } => {
                for &t in active {
                    let i = self.reg_reals(t, index)?[0] as usize;
                    let v = self.reg_reals(t, value)?[0];
                    let mem = self.mem(dst)?;
                    *mem.get_mut(i).ok_or_else(|| format!("scatter {dst}[{i}] is out of range"))? = v;
                }
            }
            Stage::Atomic { old, dst, value, op, by } => {
                for t in self.holders(*by, active) {
                    let (p, i) = self.index(t, dst)?;
                    let was = self.cell(&p, i)?;
                    let v = self.eval(t, value)?;
                    self.set_cell(&p, i, op.join(was, v)?)?;
                    if let Some(n) = old {
                        self.put(t, n, vec![was]);
                    }
                }
            }
            Stage::Barrier { .. } => {
                if self.indexed.is_none() && active.len() != self.threads.len() {
                    return Err(format!("{}: {} of {} threads reach a barrier", self.k.name, active.len(), self.threads.len()));
                }
            }
            Stage::Reduce { dst, value, scope, op } => self.reduce(active, dst, value, *scope, *op)?,
            Stage::Arg { value, index, scope, op } => self.arg(active, value, index, *scope, *op)?,
            Stage::Scan { var, total, scope, op } => self.scan(active, var, total, *scope, *op)?,
            Stage::Call { dst, f, args } => self.call(active, dst, f, args)?,
            Stage::Return { values } => {
                for &t in active {
                    self.threads[t].given = values.iter().map(|v| self.eval(t, v)).collect::<Result<_, _>>()?;
                }
            }
        }
        Ok(())
    }
}

fn passing(active: &[usize], pass: impl Fn(usize) -> Result<bool, String>) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for &t in active {
        if pass(t)? {
            out.push(t);
        }
    }
    Ok(out)
}

fn frame(t: &Thread) -> Thread {
    let values = t.values.iter().filter(|(n, _)| super::flow::builtin(n)).map(|(n, v)| (n.clone(), v.clone())).collect();
    Thread { values, ..Thread::default() }
}

fn coords(dims: &[u64], mut i: u64) -> Vec<u64> {
    let mut out = vec![0; dims.len()];
    for (d, c) in dims.iter().zip(out.iter_mut()).rev() {
        *c = i % d;
        i /= d;
    }
    out
}

pub fn put(k: &Kernel, mem: &mut Memory, name: &str, logical: &[f64]) -> Result<(), String> {
    let b = k.buffer(name).ok_or_else(|| format!("kernel {}: no buffer {name}", k.name))?;
    let size: u64 = b.dims.iter().product();
    if logical.len() as u64 != size {
        return Err(format!("buffer {name} holds {size} values, not {}", logical.len()));
    }
    let mut v = vec![0.0; b.layout.cosize() as usize];
    for (i, x) in logical.iter().enumerate() {
        v[b.at(&coords(&b.dims, i as u64))? as usize] = *x;
    }
    mem.insert(name.to_string(), v);
    Ok(())
}

pub fn get(k: &Kernel, mem: &Memory, name: &str) -> Result<Vec<f64>, String> {
    let b = k.buffer(name).ok_or_else(|| format!("kernel {}: no buffer {name}", k.name))?;
    let v = mem.get(name).ok_or_else(|| format!("memory holds no {name}"))?;
    let size: u64 = b.dims.iter().product();
    (0..size).map(|i| Ok(v[b.at(&coords(&b.dims, i))? as usize])).collect()
}

pub fn run(k: &Kernel, mem: &mut Memory, f: &Funcs) -> Result<(), String> {
    let dims = k.dims()?;
    let blocks = dims.iter().product::<u64>() as i64;
    let threads = k.grid.threads() as usize;
    let lanes = k.grid.lanes as usize;
    let extents: HashMap<String, i64> = k.axes.iter().filter_map(|a| k.extent(&a.name).ok().map(|v| (a.name.clone(), v as i64))).collect();
    let indexed = Indexed { f, extents: &extents, single_grid: dims[1..].iter().all(|d| *d == 1) };
    for id in 0..blocks {
        let mut ids = Vec::new();
        let mut rest = id;
        for d in &dims {
            ids.push(rest % *d as i64);
            rest /= *d as i64;
        }
        let all = (0..threads)
            .map(|t| {
                let mut vars: HashMap<String, i64> =
                    [("blk", ids[0]), ("grid", dims[0] as i64), ("thread", t as i64), ("threads", threads as i64), ("warp", (t / lanes) as i64), ("lane", (t % lanes) as i64)]
                        .iter()
                        .map(|(n, v)| (n.to_string(), *v))
                        .collect();
                for (d, i) in k.grid.rest.iter().zip(&ids[1..]) {
                    vars.insert(d.var.clone(), *i);
                }
                Thread { vars, ..Thread::default() }
            })
            .collect();
        let mut b = Block { k, indexed: Some(indexed), global: mem, local: Memory::new(), threads: all, lanes };
        b.exec(&k.body, &(0..threads).collect::<Vec<_>>())?;
    }
    Ok(())
}

fn bound(b: &Buffer, mem: &Memory) -> Result<(), String> {
    if mem.contains_key(&b.name) { Ok(()) } else { Err(format!("nothing bound to {}", b.name)) }
}

pub fn run_typed(k: &Kernel, mem: &mut Memory, launch: Launch) -> Result<(), String> {
    let threads = launch.threads.unwrap_or(k.grid.threads()) as usize;
    let lanes = (k.grid.lanes as usize).min(threads);
    k.buffers.iter().filter(|b| b.space != Space::Staged).try_for_each(|b| bound(b, mem))?;
    let [gx, gy, gz] = launch.grid;
    for id in 0..gx * gy * gz {
        let places = [
            ("grid", gx),
            ("grid1", gy),
            ("grid2", gz),
            ("blk", id % gx),
            ("blk1", id / gx % gy),
            ("blk2", id / gx / gy),
            ("threads", threads as i64),
            ("lanes", lanes as i64),
            ("warps", threads.div_ceil(lanes) as i64),
        ];
        let mut first = Thread::default();
        for (n, v) in places {
            first.values.insert(n.to_string(), vec![V::I32(v as i32)]);
        }
        let mut local = Memory::new();
        for b in &k.buffers {
            if b.space == Space::Scalar {
                let v = V::from_cell(b.form, mem[&b.name][0])?;
                first.values.insert(b.name.clone(), vec![v]);
                continue;
            }
            let staged = b.space == Space::Staged;
            if staged {
                local.insert(b.name.clone(), vec![0.0; b.dims[0] as usize]);
            }
            first.places.insert(b.name.clone(), Place { key: b.name.clone(), shared: staged, form: b.form, at: 0 });
        }
        let all: Vec<Thread> = (0..threads)
            .map(|t| {
                let mut th = first.clone();
                for (n, v) in [("thread", t), ("warp", t / lanes), ("lane", t % lanes)] {
                    th.values.insert(n.to_string(), vec![V::I32(v as i32)]);
                }
                th
            })
            .collect();
        let mut b = Block { k, indexed: None, global: mem, local, threads: all, lanes };
        b.exec(&k.body, &(0..threads).collect::<Vec<_>>())?;
    }
    Ok(())
}
