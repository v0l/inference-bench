use crate::expr::Expr;
use crate::layout::{Layout, Nest};
use std::fmt;

pub mod fuse;
pub mod gemv;
pub mod interp;
pub mod lift;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ix {
    Var(String),
    Lit(i64),
    Add(Box<Ix>, Box<Ix>),
    Mul(Box<Ix>, i64),
    Div(Box<Ix>, i64),
    Mod(Box<Ix>, i64),
}

impl Ix {
    pub fn var(name: &str) -> Ix {
        Ix::Var(name.to_string())
    }

    pub fn lit(v: i64) -> Ix {
        Ix::Lit(v)
    }

    pub fn plus(self, other: Ix) -> Ix {
        match (self, other) {
            (Ix::Lit(0), b) => b,
            (a, Ix::Lit(0)) => a,
            (Ix::Lit(a), Ix::Lit(b)) => Ix::Lit(a + b),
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
            Ix::Lit(a) => Ix::Lit(a % c),
            a => Ix::Mod(Box::new(a), c),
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
        })
    }

    fn prec(&self) -> u8 {
        match self {
            Ix::Add(..) => 1,
            Ix::Mul(..) | Ix::Div(..) | Ix::Mod(..) => 2,
            Ix::Var(_) | Ix::Lit(_) => 3,
        }
    }
}

impl fmt::Display for Ix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let wrap = |a: &Ix| if a.prec() < 2 { format!("({a})") } else { a.to_string() };
        match self {
            Ix::Var(n) => f.write_str(n),
            Ix::Lit(v) => write!(f, "{v}"),
            Ix::Add(a, b) => write!(f, "{a} + {b}"),
            Ix::Mul(a, c) => write!(f, "{} * {c}", wrap(a)),
            Ix::Div(a, c) => write!(f, "{} / {c}", wrap(a)),
            Ix::Mod(a, c) => write!(f, "{} % {c}", wrap(a)),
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
    Fp4 { group: u64 },
    Ggml,
    Planes { split: bool },
}

impl fmt::Display for Form {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Form::F32 => f.write_str("f32"),
            Form::Bf16 => f.write_str("bf16"),
            Form::Q8 { group } => write!(f, "q8/{group}"),
            Form::Fp8 { block } => write!(f, "fp8/{block}"),
            Form::Fp4 { group } => write!(f, "fp4/{group}"),
            Form::Ggml => f.write_str("ggml"),
            Form::Planes { split: true } => f.write_str("planes hi lo"),
            Form::Planes { split: false } => f.write_str("planes hi"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Buffer {
    pub name: String,
    pub space: Space,
    pub dims: Vec<u64>,
    pub layout: Layout,
    pub form: Form,
}

impl Buffer {
    pub fn new(name: &str, space: Space, dims: &[u64], layout: Layout, form: Form) -> Result<Buffer, String> {
        if layout.rank() != dims.len() {
            return Err(format!("buffer {name}: layout {layout} has rank {}, the buffer {}", layout.rank(), dims.len()));
        }
        Ok(Buffer { name: name.to_string(), space, dims: dims.to_vec(), layout, form })
    }

    pub fn flat(name: &str, space: Space, dims: &[u64], form: Form) -> Result<Buffer, String> {
        let layout = if dims.len() == 1 { Layout::new(Nest::Leaf(dims[0]), Nest::Leaf(1))? } else { Layout::row_major(dims)? };
        Buffer::new(name, space, dims, layout, form)
    }

    pub fn bytes(&self) -> u64 {
        let elem = match self.form {
            Form::F32 => 4,
            Form::Bf16 | Form::Planes { .. } => 2,
            _ => 1,
        };
        self.layout.cosize() * elem
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Via {
    Plain,
    Stream,
    CpAsync { bytes: u32 },
    Tma,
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
    Decode { dst: String, src: Access, scales: Vec<Access>, format: Form },
    Dot { acc: Access, a: String, b: Access, atom: Atom },
    Reduce { dst: Access, value: Access, scope: Scope, op: ReduceOp },
    Map { dst: String, expr: Expr },
    Store { dst: Access, value: String, form: Form, by: By },
    Gather { dst: String, src: String, index: String },
    Scatter { dst: String, value: String, index: String },
    Lookup { dst: String, src: String, index: String },
    Barrier { scope: Scope },
}

pub fn reg(name: &str) -> Access {
    Access::new(name, Vec::new())
}

impl Stage {
    pub fn rename_buf(stages: Vec<Stage>, from: &str, to: &str) -> Vec<Stage> {
        let a = |x: Access| if x.buf == from { Access { buf: to.to_string(), ..x } } else { x };
        stages
            .into_iter()
            .map(|s| match s {
                Stage::Loop { var, axis, start, end, step, schedule, owner, body } => Stage::Loop { var, axis, start, end, step, schedule, owner, body: Stage::rename_buf(body, from, to) },
                Stage::Load { dst, src, via } => Stage::Load { dst, src: a(src), via },
                Stage::Decode { dst, src, scales, format } => Stage::Decode { dst, src: a(src), scales: scales.into_iter().map(a).collect(), format },
                Stage::Dot { acc, a: v, b, atom } => Stage::Dot { acc: a(acc), a: v, b: a(b), atom },
                Stage::Reduce { dst, value, scope, op } => Stage::Reduce { dst: a(dst), value: a(value), scope, op },
                Stage::Store { dst, value, form, by } => Stage::Store { dst: a(dst), value, form, by },
                s => s,
            })
            .collect()
    }

    pub fn walk<'a>(stages: &'a [Stage], f: &mut dyn FnMut(&'a Stage)) {
        for s in stages {
            f(s);
            if let Stage::Loop { body, .. } = s {
                Stage::walk(body, f);
            }
        }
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
            Stage::Load { dst, src, via } => match via {
                Via::Plain => format!("load {dst} = {src}"),
                Via::Stream => format!("load {dst} = {src}  via stream"),
                Via::CpAsync { bytes } => format!("load {dst} = {src}  via cp.async {bytes}"),
                Via::Tma => format!("load {dst} = {src}  via tma"),
            },
            Stage::Decode { dst, src, scales, format } => {
                let args: Vec<String> = std::iter::once(src.to_string()).chain(scales.iter().map(|s| s.to_string())).collect();
                format!("decode {dst} = {format}({})", args.join(", "))
            }
            Stage::Dot { acc, a, b, atom } => format!("dot {acc} += {a} . {b}  atom {}", lower(atom)),
            Stage::Reduce { dst, value, scope, op } => format!("reduce {dst} = {}({value})  scope {}", lower(op), lower(scope)),
            Stage::Map { dst, expr } => format!("map {dst} = {expr}"),
            Stage::Store { dst, value, form, by } => {
                let by = match by {
                    By::All => String::new(),
                    By::Lane0 => ", lane 0".to_string(),
                };
                format!("store {dst} = {value}  {form}{by}")
            }
            Stage::Gather { dst, src, index } => format!("gather {dst} = {src}[{index}]"),
            Stage::Lookup { dst, src, index } => format!("lookup {dst} = {src}[{index}]"),
            Stage::Scatter { dst, value, index } => format!("scatter {dst}[{index}] = {value}"),
            Stage::Barrier { scope } => format!("barrier {}", lower(scope)),
        }
    }

    fn describe(stages: &[Stage], depth: usize, out: &mut String) {
        for s in stages {
            out.push_str(&format!("{}{}\n", "  ".repeat(depth), s.line()));
            if let Stage::Loop { body, .. } = s {
                Stage::describe(body, depth + 1, out);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    pub axis: String,
    pub per_block: u64,
    pub warps: u32,
    pub lanes: u32,
}

impl Grid {
    pub fn threads(&self) -> u32 {
        self.warps * self.lanes
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Kernel {
    pub name: String,
    pub axes: Vec<Axis>,
    pub consts: Vec<(String, f64)>,
    pub buffers: Vec<Buffer>,
    pub grid: Grid,
    pub body: Vec<Stage>,
}

impl Kernel {
    pub fn buffer(&self, name: &str) -> Option<&Buffer> {
        self.buffers.iter().find(|b| b.name == name)
    }

    pub fn constant(&self, name: &str) -> Option<f64> {
        self.consts.iter().find(|(n, _)| n == name).map(|(_, v)| *v)
    }

    pub fn extent(&self, axis: &str) -> Result<u64, String> {
        let a = self.axes.iter().find(|a| a.name == axis).ok_or_else(|| format!("kernel {}: no axis {axis}", self.name))?;
        let v = a.extent.eval(&|n| self.constant(n)).ok_or_else(|| format!("kernel {}: axis {axis} extent {} is not bound", self.name, a.extent))?;
        Ok(v as u64)
    }

    pub fn blocks(&self) -> Result<u64, String> {
        Ok(self.extent(&self.grid.axis)?.div_ceil(self.grid.per_block.max(1)))
    }

    pub fn staged_bytes(&self) -> u64 {
        self.buffers.iter().filter(|b| b.space == Space::Staged).map(Buffer::bytes).sum()
    }

    pub fn is_light(&self) -> bool {
        !Stage::any(&self.body, &|s| matches!(s, Stage::Dot { .. }))
    }

    pub fn writes(&self, buf: &str) -> bool {
        Stage::any(&self.body, &|s| matches!(s, Stage::Store { dst, .. } if dst.buf == buf) || matches!(s, Stage::Scatter { dst, .. } if dst == buf))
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
        let axes: Vec<String> = self.axes.iter().map(|a| match self.extent(&a.name) {
            Ok(v) => format!("{}={v}", a.name),
            Err(_) => format!("{}={}", a.name, a.extent),
        }).collect();
        let g = &self.grid;
        let mut out = format!("kernel {}  axes {}  grid(blk: ceil({} / {}))  block(warp: {}, lane: {})\n", self.name, axes.join(" "), g.axis, g.per_block, g.warps, g.lanes);
        for b in &self.buffers {
            let dims: Vec<String> = b.dims.iter().map(|d| d.to_string()).collect();
            out.push_str(&format!("  buffer {} {} {} [{}] {}\n", b.name, format!("{:?}", b.space).to_lowercase(), b.form, dims.join(", "), b.layout));
        }
        Stage::describe(&self.body, 1, &mut out);
        out
    }
}
