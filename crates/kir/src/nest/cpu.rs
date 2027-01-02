use super::{Bound, Fold, Fused, Place, Tensor, read_name, reduce_name, strides};
use crate::expr::{Expr, Op};
use rayon::prelude::*;
use std::ops::Range;

const SERIAL_WORK: i64 = 1 << 16;

enum Vex {
    Lit(f32),
    Axis(usize),
    Read(usize),
    Fold(usize),
    Neg(Box<Vex>),
    Bin(Op, Box<Vex>, Box<Vex>),
    Call(&'static str, Vec<Vex>),
}

fn unary(name: &str) -> Option<fn(f32) -> f32> {
    Some(match name {
        "exp" => f32::exp,
        "log" => f32::ln,
        "log1p" => f32::ln_1p,
        "sqrt" => f32::sqrt,
        "rsqrt" => |v| 1.0 / v.sqrt(),
        "abs" => f32::abs,
        "tanh" => f32::tanh,
        "atan" => f32::atan,
        "sin" => f32::sin,
        "cos" => f32::cos,
        "floor" => f32::floor,
        "ceil" => f32::ceil,
        "erf" => |v| crate::expr::erf(f64::from(v)) as f32,
        _ => return None,
    })
}

fn binary(op: Op) -> fn(f32, f32) -> f32 {
    match op {
        Op::Add => |a, b| a + b,
        Op::Sub => |a, b| a - b,
        Op::Mul => |a, b| a * b,
        Op::Div => |a, b| a / b,
        Op::Lt => |a, b| f32::from(u8::from(a < b)),
        Op::Gt => |a, b| f32::from(u8::from(a > b)),
        Op::Le => |a, b| f32::from(u8::from(a <= b)),
        Op::Ge => |a, b| f32::from(u8::from(a >= b)),
        Op::Eq => |a, b| f32::from(u8::from(a == b)),
        Op::Ne => |a, b| f32::from(u8::from(a != b)),
        Op::And => |a, b| f32::from(u8::from(a != 0.0 && b != 0.0)),
        Op::Or => |a, b| f32::from(u8::from(a != 0.0 || b != 0.0)),
    }
}

#[derive(Default)]
struct Pool(Vec<Vec<f32>>);

impl Pool {
    fn take(&mut self, n: usize) -> Vec<f32> {
        let mut v = self.0.pop().unwrap_or_default();
        v.clear();
        v.resize(n, 0.0);
        v
    }
}

type LineFn<'a> = &'a mut dyn FnMut(&mut [i64], i64, usize, usize);

struct Line<'a> {
    axis: Option<usize>,
    n: usize,
    from: i64,
    vars: &'a [i64],
    folds: &'a [&'a [f32]],
}

fn load(p: &Place, l: &Line, out: &mut [f32]) {
    let (mut lo, mut hi, mut base, mut stride) = (0i64, l.n as i64, 0i64, 0i64);
    for ((ix, size), s) in p.at.iter().zip(&p.sizes).zip(&p.strides) {
        let (at, k) = (ix.at(l.vars), l.axis.and_then(|a| ix.slope(a)).unwrap_or(0));
        let (a, b) = inside(at, k, *size);
        (lo, hi) = (lo.max(a), hi.min(b));
        base += at * s;
        stride += k * s;
    }
    if lo >= hi {
        return out.fill(0.0);
    }
    out[..lo as usize].fill(0.0);
    out[hi as usize..].fill(0.0);
    let mid = &mut out[lo as usize..hi as usize];
    let start = (base + lo * stride) as usize;
    match stride {
        1 => mid.copy_from_slice(&p.data[start..start + mid.len()]),
        0 => mid.fill(p.data[start]),
        _ => mid.iter_mut().enumerate().for_each(|(i, v)| *v = p.data[(start as i64 + i as i64 * stride) as usize]),
    }
}

fn inside(at: i64, slope: i64, size: i64) -> (i64, i64) {
    let down = |a: i64, b: i64| a.div_euclid(b);
    match slope {
        0 if at >= 0 && at < size => (0, i64::MAX),
        0 => (0, 0),
        k if k > 0 => (-down(at, k), -down(at - size, k)),
        k => (-down(size - 1 - at, -k), down(at, -k) + 1),
    }
}

impl Vex {
    fn eval(&self, reads: &[Place], l: &Line, pool: &mut Pool, out: &mut [f32]) {
        match self {
            Vex::Lit(v) => out.fill(*v),
            Vex::Axis(a) if l.axis == Some(*a) => out.iter_mut().enumerate().for_each(|(i, v)| *v = (l.from + i as i64) as f32),
            Vex::Axis(a) => out.fill(l.vars[*a] as f32),
            Vex::Read(r) => load(&reads[*r], l, out),
            Vex::Fold(f) => out.copy_from_slice(l.folds[*f]),
            Vex::Neg(a) => {
                a.eval(reads, l, pool, out);
                out.iter_mut().for_each(|v| *v = -*v);
            }
            Vex::Bin(op, a, b) => {
                a.eval(reads, l, pool, out);
                if let Vex::Lit(b) = b.as_ref() {
                    return zip_with(*op, out, |_| *b);
                }
                let mut rhs = pool.take(out.len());
                b.eval(reads, l, pool, &mut rhs);
                zip_with(*op, out, |i| rhs[i]);
                pool.0.push(rhs);
            }
            Vex::Call(f, args) => {
                args[0].eval(reads, l, pool, out);
                if let Some(f) = unary(f) {
                    return out.iter_mut().for_each(|v| *v = f(*v));
                }
                let mut rest: Vec<Vec<f32>> = args[1..].iter().map(|_| pool.take(out.len())).collect();
                args[1..].iter().zip(&mut rest).for_each(|(a, r)| a.eval(reads, l, pool, r));
                match *f {
                    "min" => out.iter_mut().zip(&rest[0]).for_each(|(a, b)| *a = a.min(*b)),
                    "max" => out.iter_mut().zip(&rest[0]).for_each(|(a, b)| *a = a.max(*b)),
                    _ => out.iter_mut().zip(rest[0].iter().zip(&rest[1])).for_each(|(c, (a, b))| *c = if *c != 0.0 { *a } else { *b }),
                }
                pool.0.extend(rest);
            }
        }
    }
}

fn zip_with(op: Op, out: &mut [f32], rhs: impl Fn(usize) -> f32) {
    match op {
        Op::Add => out.iter_mut().enumerate().for_each(|(i, v)| *v += rhs(i)),
        Op::Sub => out.iter_mut().enumerate().for_each(|(i, v)| *v -= rhs(i)),
        Op::Mul => out.iter_mut().enumerate().for_each(|(i, v)| *v *= rhs(i)),
        op => {
            let f = binary(op);
            out.iter_mut().enumerate().for_each(|(i, v)| *v = f(*v, rhs(i)));
        }
    }
}

struct Product {
    a: usize,
    b: usize,
    m: Option<usize>,
    k: usize,
    n: usize,
}

enum How {
    Product(Product),
    Across { axis: Option<usize> },
    Along { axis: Option<usize> },
}

impl Bound<'_> {
    fn compile(&self, e: &Expr, inner: &Range<usize>) -> Result<Vex, String> {
        let of = |e: &Expr| self.compile(e, inner).map(Box::new);
        Ok(match e {
            Expr::Lit(t) => Vex::Lit(t.trim_end_matches('f').parse().map_err(|_| format!("{t} is not a number"))?),
            Expr::Const(_, v) => Vex::Lit(*v),
            Expr::Name(n) => {
                if let Some(i) = (0..self.reads.len()).find(|i| read_name(*i) == *n) {
                    Vex::Read(i)
                } else if let Some(i) = (0..self.folds.len()).find(|i| reduce_name(*i) == *n) {
                    Vex::Fold(i)
                } else if let Some(i) = inner.clone().chain(0..self.outer).find(|i| self.names[*i] == n) {
                    Vex::Axis(i)
                } else {
                    Vex::Lit(self.symbol(n)? as f32)
                }
            }
            Expr::Neg(a) => Vex::Neg(of(a)?),
            Expr::Bin(op, a, b) => Vex::Bin(*op, of(a)?, of(b)?),
            Expr::Call(f, args) if unary(f).is_some() || matches!(*f, "min" | "max" | "select") => Vex::Call(f, args.iter().map(|a| self.compile(a, inner)).collect::<Result<_, _>>()?),
            e => return Err(format!("{e} has no CPU form")),
        })
    }

    fn straight(&self, e: &Vex, axis: usize) -> Option<i64> {
        match e {
            Vex::Lit(_) | Vex::Axis(_) | Vex::Fold(_) => Some(0),
            Vex::Read(r) => {
                let p = &self.reads[*r];
                let stride = p.at.iter().zip(&p.strides).map(|(ix, s)| ix.slope(axis).map(|k| k * s)).sum::<Option<i64>>()?;
                Some(i64::from(!(0..=1).contains(&stride)))
            }
            Vex::Neg(a) => self.straight(a, axis),
            Vex::Bin(_, a, b) => Some(self.straight(a, axis)? + self.straight(b, axis)?),
            Vex::Call(_, args) => args.iter().map(|a| self.straight(a, axis)).sum(),
        }
    }

    fn product(&self, f: &Fused, e: &Vex) -> Option<Product> {
        let Vex::Bin(Op::Mul, a, b) = e else { return None };
        let (Vex::Read(a), Vex::Read(b)) = (a.as_ref(), b.as_ref()) else { return None };
        if f.fold != Fold::Sum || self.outer == 0 || f.axes.is_empty() {
            return None;
        }
        let (k, n) = (f.axes.end - 1, self.outer - 1);
        let uses = |r: usize, x: usize| self.reads[r].at.iter().any(|ix| ix.slope(x) != Some(0));
        let plain = |r: usize, axes: &[usize]| {
            self.reads[r].at.iter().all(|ix| {
                let s: Vec<Option<i64>> = axes.iter().map(|x| ix.slope(*x)).collect();
                s.iter().all(Option::is_some) && s.iter().filter(|s| **s != Some(0)).count() <= 1
            })
        };
        let (a, b) = if uses(*b, n) { (*a, *b) } else { (*b, *a) };
        if !uses(b, n) || uses(a, n) || !uses(a, k) || !uses(b, k) || !plain(a, &[k]) || !plain(b, &[k, n]) {
            return None;
        }
        let m = (0..n).filter(|m| uses(a, *m) && !uses(b, *m) && plain(a, &[*m, k])).max_by_key(|m| self.extents[*m]);
        Some(Product { a, b, m, k, n })
    }

    fn how(&self, f: &Fused, e: &Vex) -> How {
        if let Some(p) = self.product(f, e) {
            return How::Product(p);
        }
        let out = self.outer.checked_sub(1).and_then(|x| Some((self.straight(e, x)?, x)));
        let own = f.axes.clone().last().and_then(|x| Some((self.straight(e, x)?, x)));
        match (out, own) {
            (Some(a), Some(b)) if (a.0, -self.extents[a.1]) <= (b.0, -self.extents[b.1]) => How::Across { axis: Some(a.1) },
            (_, Some(b)) => How::Along { axis: Some(b.1) },
            (Some(a), None) => How::Across { axis: Some(a.1) },
            (None, None) => How::Along { axis: None },
        }
    }

    pub(super) fn run(&self) -> Result<Tensor, String> {
        let folds: Vec<Vex> = self.folds.iter().map(|f| self.compile(f.value, &f.axes)).collect::<Result<_, _>>()?;
        let hows: Vec<How> = self.folds.iter().zip(&folds).map(|(f, e)| self.how(f, e)).collect();
        let value = self.compile(&self.nest.value, &(0..0))?;
        let sizes = &self.extents[..self.outer];
        let total: i64 = sizes.iter().product();
        let mut plain = vec![0f32; total as usize];
        let work = total * self.folds.iter().map(|f| self.extents[f.axes.clone()].iter().product::<i64>()).sum::<i64>().max(1);
        if total > 0 {
            let first = sizes.first().copied().unwrap_or(1);
            let row = (total / first) as usize;
            let tasks = if work < SERIAL_WORK { 1 } else { (rayon::current_num_threads() as i64 * 2).min(first) };
            let block = first.div_euclid(tasks) + i64::from(first % tasks != 0);
            let one = |i: usize, out: &mut [f32]| {
                let from = i as i64 * block;
                self.chunk(from..from + (out.len() / row) as i64, &folds, &hows, &value, out);
            };
            if tasks == 1 {
                one(0, &mut plain);
            } else {
                plain.par_chunks_mut(block as usize * row).enumerate().for_each(|(i, out)| one(i, out));
            }
        }
        self.place(plain)
    }

    fn place(&self, plain: Vec<f32>) -> Result<Tensor, String> {
        if self.out_at.len() == self.outer && self.out_at.iter().enumerate().all(|(i, ix)| matches!(ix, super::Ix::Axis(a) if *a == i)) {
            return Tensor::new(&self.out_dims, plain);
        }
        let mut out = vec![0f32; self.out_dims.iter().product()];
        let step = strides(&self.out_dims.iter().map(|d| *d as i64).collect::<Vec<_>>());
        let last = self.outer - 1;
        let slope: i64 = self.out_at.iter().zip(&step).map(|(ix, s)| ix.slope(last).map(|k| k * s)).sum::<Option<i64>>().ok_or("the output index is not a plain sum of its axes")?;
        let n = self.extents[last] as usize;
        let (mut vars, mut at) = (vec![0i64; self.names.len()], 0);
        super::each(&self.extents, 0..last, &mut vars, &mut |vars| {
            let base: i64 = self.out_at.iter().zip(&step).map(|(ix, s)| ix.at(vars) * s).sum();
            plain[at..at + n].iter().enumerate().for_each(|(i, v)| out[(base + i as i64 * slope) as usize] = *v);
            at += n;
        });
        Tensor::new(&self.out_dims, out)
    }

    fn chunk(&self, rows: Range<i64>, folds: &[Vex], hows: &[How], value: &Vex, out: &mut [f32]) {
        let mut pool = Pool::default();
        let mut made: Vec<Vec<f32>> = Vec::new();
        for ((f, e), how) in self.folds.iter().zip(folds).zip(hows) {
            let mut acc = vec![f.fold.start(); out.len()];
            match how {
                How::Product(p) => self.multiply(f, p, &rows, &mut acc),
                How::Across { axis } => self.reduce(f, e, *axis, None, &rows, &mut pool, &mut acc),
                How::Along { axis } => self.reduce(f, e, None, *axis, &rows, &mut pool, &mut acc),
            }
            made.push(acc);
        }
        if let (Vex::Fold(0), 1) = (value, made.len()) {
            return out.copy_from_slice(&made[0]);
        }
        let axis = self.outer.checked_sub(1).filter(|a| self.straight(value, *a).is_some());
        self.lines(axis, &rows, &mut |vars, from, at, n| {
            let parts: Vec<&[f32]> = made.iter().map(|m| &m[at..at + n]).collect();
            value.eval(&self.reads, &Line { axis, n, from, vars, folds: &parts }, &mut pool, &mut out[at..at + n]);
        });
    }

    fn lines(&self, axis: Option<usize>, rows: &Range<i64>, f: LineFn) {
        let mut vars = vec![0i64; self.names.len()];
        if self.outer == 0 {
            return f(&mut vars, 0, 0, 1);
        }
        let end = self.outer - usize::from(axis.is_some());
        let mut at = 0;
        if end == 0 {
            vars[0] = rows.start;
            return f(&mut vars, rows.start, 0, (rows.end - rows.start) as usize);
        }
        let n = axis.map_or(1, |a| self.extents[a] as usize);
        for r in rows.clone() {
            vars[0] = r;
            super::each(&self.extents, 1..end, &mut vars, &mut |vars| {
                if let Some(a) = axis {
                    vars[a] = 0;
                }
                f(vars, 0, at, n);
                at += n;
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reduce(&self, f: &Fused, e: &Vex, across: Option<usize>, along: Option<usize>, rows: &Range<i64>, pool: &mut Pool, acc: &mut [f32]) {
        let own = f.axes.start..f.axes.end - usize::from(along.is_some());
        self.lines(across, rows, &mut |vars, from, at, n| {
            let acc = &mut acc[at..at + n];
            let m = along.map_or(n, |a| self.extents[a] as usize);
            if let Some(a) = along {
                vars[a] = 0;
            }
            let mut line = pool.take(m);
            super::each(&self.extents, own.clone(), vars, &mut |vars| {
                let l = Line { axis: across.or(along), n: m, from: if across.is_some() { from } else { 0 }, vars, folds: &[] };
                e.eval(&self.reads, &l, pool, &mut line);
                match (along.is_some(), f.fold) {
                    (false, Fold::Sum) => acc.iter_mut().zip(&line).for_each(|(a, v)| *a += v),
                    (false, Fold::Max) => acc.iter_mut().zip(&line).for_each(|(a, v)| *a = a.max(*v)),
                    (true, Fold::Sum) => acc[0] += line.iter().sum::<f32>(),
                    (true, Fold::Max) => acc[0] = line.iter().copied().fold(acc[0], f32::max),
                }
            });
            pool.0.push(line);
        });
    }

    fn multiply(&self, f: &Fused, p: &Product, rows: &Range<i64>, acc: &mut [f32]) {
        let mut sizes = self.extents[..self.outer].to_vec();
        sizes[0] = rows.end - rows.start;
        let step = strides(&sizes);
        let free: Vec<usize> = (0..self.outer).filter(|x| *x != p.n && Some(*x) != p.m).chain(f.axes.start..p.k).collect();
        let range = |x: usize| if x == 0 { rows.clone() } else { 0..self.extents[x] };
        let mut vars = vec![0i64; self.names.len()];
        vars[0] = rows.start;
        let mut todo: Vec<i64> = free.iter().map(|x| range(*x).start).collect();
        if free.iter().any(|x| range(*x).is_empty()) {
            return;
        }
        loop {
            free.iter().zip(&todo).for_each(|(x, v)| vars[*x] = *v);
            self.tile(p, &range, &step, rows.start, &mut vars, acc);
            let Some(i) = (0..free.len()).rev().find(|i| todo[*i] + 1 < range(free[*i]).end) else { return };
            todo[i] += 1;
            (i + 1..free.len()).for_each(|j| todo[j] = range(free[j]).start);
        }
    }

    fn tile(&self, p: &Product, range: &dyn Fn(usize) -> Range<i64>, step: &[i64], first: i64, vars: &mut [i64], acc: &mut [f32]) {
        let axes = [p.m, Some(p.k), Some(p.n)];
        axes.iter().flatten().for_each(|x| vars[*x] = 0);
        let mut live = [p.m.map_or(0..1, range), range(p.k), range(p.n)];
        for r in [p.a, p.b] {
            for (ix, size) in self.reads[r].at.iter().zip(&self.reads[r].sizes) {
                let at = ix.at(vars);
                let moving = (0..3).find(|i| axes[*i].is_some_and(|x| ix.slope(x).is_some_and(|k| k != 0)));
                let (lo, hi) = inside(at, moving.and_then(|i| axes[i]).and_then(|x| ix.slope(x)).unwrap_or(0), *size);
                match moving {
                    Some(i) => live[i] = live[i].start.max(lo)..live[i].end.min(hi),
                    None if lo >= hi => return,
                    None => {}
                }
            }
        }
        if live.iter().any(Range::is_empty) {
            return;
        }
        let [m, k, n] = live;
        axes.iter().zip([m.start, k.start, n.start]).for_each(|(x, v)| {
            if let Some(x) = x {
                vars[*x] = v;
            }
        });
        let start = |r: usize| self.reads[r].at.iter().zip(&self.reads[r].strides).map(|(ix, s)| ix.at(vars) * s).sum::<i64>();
        let slope = |r: usize, x: Option<usize>| x.map_or(0, |x| self.reads[r].at.iter().zip(&self.reads[r].strides).map(|(ix, s)| ix.slope(x).unwrap_or(0) * s).sum::<i64>());
        let out: i64 = (0..self.outer).map(|x| (vars[x] - if x == 0 { first } else { 0 }) * step[x]).sum();
        let count = |r: &Range<i64>| (r.end - r.start) as usize;
        let (m, k, n) = (count(&m), count(&k), count(&n));
        let (a, b) = (&self.reads[p.a], &self.reads[p.b]);
        let (am, ak, bk, bn) = (slope(p.a, p.m), slope(p.a, Some(p.k)), slope(p.b, Some(p.k)), slope(p.b, Some(p.n)));
        let (cm, cn) = (p.m.map_or(0, |x| step[x]), step[p.n]);
        let far = |from: i64, rows: i64, cols: i64, r: usize, c: usize| {
            let (x, y) = (rows * (r as i64 - 1), cols * (c as i64 - 1));
            from + x.min(0) + y.min(0) >= 0 && from + x.max(0) + y.max(0) < i64::MAX
        };
        let fits = |from: i64, rows: i64, cols: i64, r: usize, c: usize, len: usize| far(from, rows, cols, r, c) && from + (rows * (r as i64 - 1)).max(0) + (cols * (c as i64 - 1)).max(0) < len as i64;
        assert!(fits(start(p.a), am, ak, m, k, a.data.len()) && fits(start(p.b), bk, bn, k, n, b.data.len()) && fits(out, cm, cn, m, n, acc.len()));
        unsafe {
            matrixmultiply::sgemm(
                m,
                k,
                n,
                1.0,
                a.data.as_ptr().offset(start(p.a) as isize),
                am as isize,
                ak as isize,
                b.data.as_ptr().offset(start(p.b) as isize),
                bk as isize,
                bn as isize,
                1.0,
                acc.as_mut_ptr().offset(out as isize),
                cm as isize,
                cn as isize,
            );
        }
    }
}
