use super::value::{self, V, Values};
use super::{Access, Buffer, By, Form, Ix, Kernel, ReduceOp, Scope, Space, Stage};
use crate::stmt::Ex;
use std::collections::BTreeMap;

pub type Cells = BTreeMap<String, Vec<f64>>;

#[derive(Clone, Copy, Debug)]
pub struct Launch {
    pub grid: [i64; 3],
    pub threads: Option<u32>,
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
    values: BTreeMap<String, Vec<V>>,
    places: BTreeMap<String, Place>,
    given: Vec<V>,
}

struct Block<'a> {
    k: &'a Kernel,
    global: &'a mut Cells,
    shared: Cells,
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
        self.b.read(self.b.place(self.t, buf)?, at)
    }
}

impl Block<'_> {
    fn place(&self, t: usize, buf: &str) -> Result<&Place, String> {
        self.threads[t].places.get(buf).ok_or_else(|| format!("{}: no buffer {buf}", self.k.name))
    }

    fn cells(&self, p: &Place) -> Result<&Vec<f64>, String> {
        let from = if p.shared { &self.shared } else { &*self.global };
        from.get(&p.key).ok_or_else(|| format!("{}: nothing bound to {}", self.k.name, p.key))
    }

    fn read(&self, p: &Place, at: i64) -> Result<V, String> {
        let i = p.at + at;
        let cell = usize::try_from(i).ok().and_then(|i| self.cells(p).ok()?.get(i));
        V::from_cell(p.form, *cell.ok_or_else(|| format!("{}: {}[{i}] is outside the buffer", self.k.name, p.key))?)
    }

    fn write(&mut self, p: &Place, at: i64, v: V) -> Result<(), String> {
        let (i, cell) = (p.at + at, v.to_cell(p.form)?);
        let to = if p.shared { self.shared.get_mut(&p.key) } else { self.global.get_mut(&p.key) };
        let slot = usize::try_from(i).ok().and_then(|i| to?.get_mut(i));
        *slot.ok_or_else(|| format!("{}: {}[{i}] is outside the buffer", self.k.name, p.key))? = cell;
        Ok(())
    }

    fn eval(&self, t: usize, e: &Ex) -> Result<V, String> {
        value::eval(e, &At { b: self, t }).map_err(|e| format!("{}: {e}", self.k.name))
    }

    fn ix(&self, t: usize, i: &Ix) -> Result<V, String> {
        match i {
            Ix::Value(e) => self.eval(t, e),
            i => Err(format!("{}: index {i} has no typed form", self.k.name)),
        }
    }

    fn index(&self, t: usize, a: &Access) -> Result<(Place, i64), String> {
        let e = a.index().ok_or_else(|| format!("access {a} has no typed index"))?;
        Ok((self.place(t, &a.buf)?.clone(), self.eval(t, e)?.whole()?))
    }

    fn put(&mut self, t: usize, n: &str, v: Vec<V>) {
        self.threads[t].values.insert(n.to_string(), v);
    }

    fn get(&self, t: usize, n: &str) -> Result<Vec<V>, String> {
        self.threads[t].values.get(n).cloned().ok_or_else(|| format!("{}: {n} is not set", self.k.name))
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

    fn tree(&self, op: ReduceOp, mut v: Vec<V>) -> Result<V, String> {
        while v.len() > 1 {
            let half = v.len() / 2;
            v = (0..half).map(|i| op.join(v[i], v[i + half])).collect::<Result<_, _>>()?;
        }
        Ok(v[0])
    }

    fn start(&self, op: ReduceOp, like: V) -> Result<V, String> {
        self.eval(0, &op.start(like.ty()))
    }

    fn reduce(&mut self, active: &[usize], dst: &Access, value: &str, scope: Scope, op: ReduceOp) -> Result<(), String> {
        let mut warps = Vec::new();
        for g in active.chunk_by(|a, b| a / self.lanes == b / self.lanes) {
            if g.len() != self.lanes {
                return Err(format!("{}: {} of {} lanes reach a reduction", self.k.name, g.len(), self.lanes));
            }
            let v = g.iter().map(|t| Ok(self.get(*t, value)?[0])).collect::<Result<Vec<_>, String>>()?;
            warps.push((g, self.tree(op, v)?));
        }
        if scope == Scope::Warp {
            for (g, v) in &warps {
                g.iter().for_each(|t| self.put(*t, &dst.buf, vec![*v]));
            }
            return Ok(());
        }
        if active.len() != self.threads.len() {
            return Err(format!("{}: {} of {} threads reach a block reduction", self.k.name, active.len(), self.threads.len()));
        }
        let mut parts: Vec<V> = warps.iter().map(|w| w.1).collect();
        let start = self.start(op, parts[0])?;
        if dst.index().is_some() {
            let v = if parts.len() == 1 {
                parts[0]
            } else {
                parts.resize(self.lanes, start);
                self.tree(op, parts)?
            };
            let (p, i) = self.index(0, dst)?;
            return self.write(&p, i, v);
        }
        let v = if parts.len() == 1 { parts[0] } else { parts.into_iter().try_fold(start, |a, b| op.join(a, b))? };
        active.iter().for_each(|t| self.put(*t, &dst.buf, vec![v]));
        Ok(())
    }

    fn arg(&mut self, active: &[usize], v: &str, i: &str, scope: Scope, op: ReduceOp) -> Result<(), String> {
        let group = if scope == Scope::Warp { self.lanes } else { self.threads.len() };
        for g in active.chunk_by(|a, b| a / group == b / group) {
            let mut best: Option<(V, V)> = None;
            for t in g {
                let (a, n) = (self.get(*t, v)?[0], self.get(*t, i)?[0]);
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
        let group = if scope == Scope::Warp { self.lanes } else { self.threads.len() };
        for g in active.chunk_by(|a, b| a / group == b / group) {
            let mut before: Option<V> = None;
            for warp in g.chunks(self.lanes) {
                let mut v: Vec<V> = warp.iter().map(|t| Ok(self.get(*t, var)?[0])).collect::<Result<_, String>>()?;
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

    fn call(&mut self, active: &[usize], dst: &[(String, crate::stmt::Ty)], f: &str, args: &[Ex]) -> Result<(), String> {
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
            self.shared.insert(format!("{}.{}", f.name, b.name), vec![0.0; b.dims[0] as usize]);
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
            Stage::Bind { var, value, .. } | Stage::Set { var, value } => {
                for &t in active {
                    let v = self.eval(t, value)?;
                    self.put(t, var, vec![v]);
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
                let mut ty = crate::stmt::Ty::I32;
                for &t in active {
                    let (a, b, c) = (self.ix(t, start)?, self.ix(t, end)?, self.ix(t, step)?);
                    ty = a.ty();
                    left.push((t, a.whole()?, b.whole()?, c.whole()?));
                }
                if let Some(l) = left.iter().find(|l| l.3 <= 0) {
                    return Err(format!("{}: loop {var} has step {}", self.k.name, l.3));
                }
                loop {
                    left.retain(|l| l.1 < l.2);
                    if left.is_empty() {
                        return Ok(());
                    }
                    left.iter().for_each(|l| self.put(l.0, var, vec![V::of(ty, l.1)]));
                    self.exec(body, &left.iter().map(|l| l.0).collect::<Vec<_>>())?;
                    left.iter_mut().for_each(|l| l.1 += l.3);
                }
            }
            Stage::While { cond, body } => {
                let mut live = active.to_vec();
                loop {
                    live = self.passing(&live, cond)?;
                    if live.is_empty() {
                        return Ok(());
                    }
                    self.exec(body, &live)?;
                }
            }
            Stage::If { cond, then, other } => {
                let yes = self.passing(active, cond)?;
                let no: Vec<usize> = active.iter().copied().filter(|t| !yes.contains(t)).collect();
                for (list, body) in [(yes, then), (no, other)] {
                    if !list.is_empty() {
                        self.exec(body, &list)?;
                    }
                }
            }
            Stage::Load { dst, src, .. } => {
                for &t in active {
                    let (p, i) = self.index(t, src)?;
                    let v = (0..i64::from(src.width)).map(|k| self.read(&p, i + k)).collect::<Result<_, _>>()?;
                    self.put(t, dst, v);
                }
            }
            Stage::Store { dst, value, by, .. } => {
                for &t in active.iter().filter(|t| self.holds(*by, **t)).collect::<Vec<_>>() {
                    let (p, i) = self.index(t, dst)?;
                    for (k, v) in self.get(t, value)?.into_iter().enumerate() {
                        self.write(&p, i + k as i64, v)?;
                    }
                }
            }
            Stage::Atomic { old, dst, value, op, by } => {
                for &t in active.iter().filter(|t| self.holds(*by, **t)).collect::<Vec<_>>() {
                    let (p, i) = self.index(t, dst)?;
                    let was = self.read(&p, i)?;
                    let v = self.eval(t, value)?;
                    self.write(&p, i, op.join(was, v)?)?;
                    if let Some(n) = old {
                        self.put(t, n, vec![was]);
                    }
                }
            }
            Stage::Barrier { .. } => {
                if active.len() != self.threads.len() {
                    return Err(format!("{}: {} of {} threads reach a barrier", self.k.name, active.len(), self.threads.len()));
                }
            }
            Stage::Reduce { dst, value, scope, op } => self.reduce(active, dst, &value.buf, *scope, *op)?,
            Stage::Arg { value, index, scope, op } => self.arg(active, value, index, *scope, *op)?,
            Stage::Scan { var, total, scope, op } => self.scan(active, var, total, *scope, *op)?,
            Stage::Call { dst, f, args } => self.call(active, dst, f, args)?,
            Stage::Return { values } => {
                for &t in active {
                    self.threads[t].given = values.iter().map(|v| self.eval(t, v)).collect::<Result<_, _>>()?;
                }
            }
            s => return Err(format!("{}: {s:?} is an untyped stage", self.k.name)),
        }
        Ok(())
    }

    fn passing(&self, active: &[usize], cond: &Ex) -> Result<Vec<usize>, String> {
        let mut out = Vec::new();
        for &t in active {
            if self.eval(t, cond)?.truth()? {
                out.push(t);
            }
        }
        Ok(out)
    }
}

fn frame(t: &Thread) -> Thread {
    let values = t.values.iter().filter(|(n, _)| super::flow::builtin(n)).map(|(n, v)| (n.clone(), v.clone())).collect();
    Thread { values, ..Thread::default() }
}

fn bound(b: &Buffer, mem: &Cells) -> Result<(), String> {
    if mem.contains_key(&b.name) { Ok(()) } else { Err(format!("nothing bound to {}", b.name)) }
}

pub fn run(k: &Kernel, mem: &mut Cells, launch: Launch) -> Result<(), String> {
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
        let mut shared = Cells::new();
        for b in &k.buffers {
            if b.space == Space::Scalar {
                let v = V::from_cell(b.form, mem[&b.name][0])?;
                first.values.insert(b.name.clone(), vec![v]);
                continue;
            }
            let staged = b.space == Space::Staged;
            if staged {
                shared.insert(b.name.clone(), vec![0.0; b.dims[0] as usize]);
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
        let mut b = Block { k, global: mem, shared, threads: all, lanes };
        b.exec(&k.body, &(0..threads).collect::<Vec<_>>())?;
    }
    Ok(())
}
