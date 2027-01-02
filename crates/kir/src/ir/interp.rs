use super::{Access, Buffer, By, Form, Kernel, ReduceOp, Scope, Space, Stage};
use crate::expr::Expr;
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

struct Thread {
    vars: HashMap<String, i64>,
    regs: HashMap<String, Vec<f64>>,
}

struct Block<'a> {
    k: &'a Kernel,
    f: &'a Funcs,
    global: &'a mut Memory,
    local: Memory,
    threads: Vec<Thread>,
    lanes: usize,
    single_grid: bool,
    extents: &'a HashMap<String, i64>,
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

    fn ix(&self, t: usize, a: &super::Ix) -> Result<i64, String> {
        let th = &self.threads[t];
        a.eval(&|n| th.vars.get(n).or_else(|| self.extents.get(n)).copied())
    }

    fn offsets(&self, t: usize, a: &Access) -> Result<Vec<usize>, String> {
        let b = self.buffer(&a.buf)?;
        let mut coords: Vec<i64> = a.map.iter().map(|i| self.ix(t, i)).collect::<Result<_, _>>()?;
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

    fn read(&mut self, t: usize, a: &Access) -> Result<Vec<f64>, String> {
        if a.map.is_empty() && self.k.buffer(&a.buf).is_none() {
            return self.reg(t, &a.buf);
        }
        let offs = self.offsets(t, a)?;
        let mem = self.mem(&a.buf)?;
        Ok(offs.iter().map(|o| mem[*o]).collect())
    }

    fn write(&mut self, t: usize, a: &Access, v: &[f64]) -> Result<(), String> {
        let offs = self.offsets(t, a)?;
        if offs.len() != v.len() {
            return Err(format!("store {a} of {} values from {}", offs.len(), v.len()));
        }
        let mem = self.mem(&a.buf)?;
        for (o, x) in offs.iter().zip(v) {
            mem[*o] = *x;
        }
        Ok(())
    }

    fn reg(&self, t: usize, name: &str) -> Result<Vec<f64>, String> {
        self.threads[t].regs.get(name).cloned().ok_or_else(|| format!("kernel {}: register {name} is not set", self.k.name))
    }

    fn eval(&self, t: usize, e: &Expr) -> Result<Vec<f64>, String> {
        let e = expand(e, self.f)?;
        let mut names = Vec::new();
        e.names(&mut names);
        let th = &self.threads[t];
        let width = names.iter().filter_map(|n| th.regs.get(n)).map(Vec::len).max().unwrap_or(1);
        (0..width)
            .map(|j| {
                e.eval(&|n| {
                    if let Some(r) = th.regs.get(n) {
                        return r.get(j).or(r.first()).copied();
                    }
                    self.f.consts.iter().chain(&self.k.consts).find(|(c, _)| c == n).map(|(_, v)| *v).or_else(|| self.extents.get(n).map(|v| *v as f64))
                })
                .ok_or_else(|| format!("kernel {}: cannot evaluate {e}", self.k.name))
            })
            .collect()
    }

    fn exec(&mut self, stages: &[Stage], mask: &[bool]) -> Result<(), String> {
        let active: Vec<usize> = (0..mask.len()).filter(|t| mask[*t]).collect();
        for s in stages {
            match s {
                Stage::Loop { var, start, end, step, body, .. } => {
                    let mut bounds = vec![(0, 0, 1); mask.len()];
                    for &t in &active {
                        bounds[t] = (self.ix(t, start)?, self.ix(t, end)?, self.ix(t, step)?);
                        if bounds[t].2 <= 0 {
                            return Err(format!("loop {var} has step {}", bounds[t].2));
                        }
                    }
                    for i in 0.. {
                        let mut m = vec![false; mask.len()];
                        for &t in &active {
                            let (a, b, c) = bounds[t];
                            let cur = a + i * c;
                            if cur < b {
                                m[t] = true;
                                self.threads[t].vars.insert(var.clone(), cur);
                            }
                        }
                        if !m.iter().any(|x| *x) {
                            break;
                        }
                        self.exec(body, &m)?;
                    }
                }
                Stage::Load { dst, src, .. } => {
                    for &t in &active {
                        let v = self.read(t, src)?;
                        self.threads[t].regs.insert(dst.clone(), v);
                    }
                }
                Stage::When { lhs, rhs, body } => {
                    let mut m = vec![false; mask.len()];
                    for &t in &active {
                        m[t] = self.ix(t, lhs)? < self.ix(t, rhs)?;
                    }
                    if m.iter().any(|x| *x) {
                        self.exec(body, &m)?;
                    }
                }
                Stage::Decode { dst, src, scales, format, .. } => {
                    for &t in &active {
                        let raw = self.read(t, src)?;
                        let mut scale = 1.0;
                        for sa in scales {
                            let form = self.buffer(&sa.buf)?.form;
                            scale *= code(form, self.read(t, sa)?[0]);
                        }
                        let v = match (format, scales.len()) {
                            (Form::Affine(a), 2) if a.bias.is_some() => {
                                let (s, b) = (self.read(t, &scales[0])?[0], self.read(t, &scales[1])?[0]);
                                raw.iter().map(|r| s * r + b).collect()
                            }
                            _ => raw.iter().map(|r| code(*format, *r) * scale).collect(),
                        };
                        self.threads[t].regs.insert(dst.clone(), v);
                    }
                }
                Stage::Dot { acc, a, b, .. } => {
                    for &t in &active {
                        let (x, y) = (self.reg(t, a)?, self.read(t, b)?);
                        if x.len() != y.len() {
                            return Err(format!("dot {a} . {b}: {} by {} values", x.len(), y.len()));
                        }
                        let mut v = self.read(t, acc)?;
                        v[0] += x.iter().zip(&y).map(|(p, q)| p * q).sum::<f64>();
                        if acc.map.is_empty() {
                            self.threads[t].regs.insert(acc.buf.clone(), v);
                        } else {
                            self.write(t, acc, &v)?;
                        }
                    }
                }
                Stage::Reduce { dst, value, scope, op } => {
                    let group = match scope {
                        Scope::Warp => self.lanes,
                        Scope::Block => mask.len(),
                        Scope::Grid if self.single_grid => {
                            continue;
                        }
                        Scope::Grid => return Err(format!("kernel {}: a grid reduce runs as a second launch", self.k.name)),
                    };
                    for g in active.chunk_by(|a, b| a / group == b / group) {
                        let mut acc = match op {
                            ReduceOp::Sum => 0.0,
                            ReduceOp::Max => f64::NEG_INFINITY,
                            ReduceOp::Min => f64::INFINITY,
                        };
                        for &t in g {
                            let v = self.read(t, value)?[0];
                            acc = match op {
                                ReduceOp::Sum => acc + v,
                                ReduceOp::Max => acc.max(v),
                                ReduceOp::Min => acc.min(v),
                            };
                        }
                        if dst.map.is_empty() {
                            for &t in g {
                                self.threads[t].regs.insert(dst.buf.clone(), vec![acc]);
                            }
                        } else {
                            self.write(g[0], dst, &[acc])?;
                        }
                    }
                }
                Stage::Map { dst, expr } => {
                    for &t in &active {
                        let v = self.eval(t, expr)?;
                        self.threads[t].regs.insert(dst.clone(), v);
                    }
                }
                Stage::Store { dst, value, by, .. } => {
                    for &t in &active {
                        if *by == By::Lane0 && t % self.lanes != 0 {
                            continue;
                        }
                        let v = self.reg(t, value)?;
                        self.write(t, dst, &v)?;
                    }
                }
                Stage::Gather { dst, src, index } | Stage::Lookup { dst, src, index } => {
                    for &t in &active {
                        let i = self.reg(t, index)?[0] as usize;
                        let v = self.mem(src)?.get(i).copied().ok_or_else(|| format!("gather {src}[{i}] is out of range"))?;
                        self.threads[t].regs.insert(dst.clone(), vec![v]);
                    }
                }
                Stage::Scatter { dst, value, index } => {
                    for &t in &active {
                        let i = self.reg(t, index)?[0] as usize;
                        let v = self.reg(t, value)?[0];
                        let mem = self.mem(dst)?;
                        *mem.get_mut(i).ok_or_else(|| format!("scatter {dst}[{i}] is out of range"))? = v;
                    }
                }
                Stage::Barrier { .. } => {}
                Stage::Let { var, value } => {
                    for &t in &active {
                        let v = self.ix(t, value)?;
                        self.threads[t].vars.insert(var.clone(), v);
                    }
                }
                s => return Err(format!("kernel {}: {s:?} is a typed stage, ir::typed::run takes it", self.k.name)),
            }
        }
        Ok(())
    }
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
    for id in 0..blocks {
        let mut ids = Vec::new();
        let mut rest = id;
        for d in &dims {
            ids.push(rest % *d as i64);
            rest /= *d as i64;
        }
        let threads = (0..threads)
            .map(|t| {
                let mut vars: HashMap<String, i64> =
                    [("blk", ids[0]), ("grid", dims[0] as i64), ("thread", t as i64), ("threads", threads as i64), ("warp", (t / lanes) as i64), ("lane", (t % lanes) as i64)]
                        .iter()
                        .map(|(n, v)| (n.to_string(), *v))
                        .collect();
                for (d, i) in k.grid.rest.iter().zip(&ids[1..]) {
                    vars.insert(d.var.clone(), *i);
                }
                Thread { vars, regs: HashMap::new() }
            })
            .collect();
        let mut b = Block { k, f, global: mem, local: Memory::new(), threads, lanes, single_grid: dims[1..].iter().all(|d| *d == 1), extents: &extents };
        let mask = vec![true; b.threads.len()];
        b.exec(&k.body, &mask)?;
    }
    Ok(())
}
