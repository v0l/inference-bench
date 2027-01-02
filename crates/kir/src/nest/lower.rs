use super::{Axis, Fold, Nest, Read, dim_name, read_name, reduce_name};
use crate::expr::Expr;
use crate::ir::flow::{Flow, Threads};
use crate::ir::value::{cast, from_expr};
use crate::ir::{self};
use crate::stmt::{Bop, Ex, Ty};
use crate::{Access, Kernel, Param, Role, Scalar};

const WHOLE: &str = "q";
const REAL: &str = "g";
const OUT: &str = "out";

fn own(n: &str) -> String {
    format!("n_{n}")
}

fn name(n: &str) -> Ex {
    Ex::Name(n.to_string())
}

fn bin(op: Bop, a: Ex, b: Ex) -> Ex {
    Ex::Bin(op, Box::new(a), Box::new(b))
}

fn inside(at: &Ex, size: &str) -> Ex {
    bin(Bop::And, bin(Bop::Ge, at.clone(), Ex::Int(0)), bin(Bop::Lt, at.clone(), name(size)))
}

fn at(buf: &str, i: Ex) -> Ex {
    Ex::Index(buf.to_string(), Box::new(i))
}

fn size(b: usize, d: usize) -> String {
    format!("d{b}_{d}")
}

fn offset(at: &[Ex], sizes: &dyn Fn(usize) -> String) -> Ex {
    let wide = |e: &Ex| cast(Ty::I64, e.clone());
    at.iter().enumerate().fold(wide(&Ex::Int(0)), |off, (d, i)| bin(Bop::Add, bin(Bop::Mul, off, wide(&name(&sizes(d)))), wide(i)))
}

pub fn inputs(params: &[Param]) -> Vec<String> {
    params.iter().filter(|p| p.access == Access::Read).map(|p| p.name.to_string()).collect()
}

struct Lower<'a> {
    nest: &'a Nest,
    buffers: Vec<String>,
    flow: Flow,
}

impl Lower<'_> {
    fn slot(&self, buf: &str) -> Result<usize, String> {
        self.buffers.iter().position(|b| b == buf).ok_or_else(|| format!("{buf} is not an argument"))
    }

    fn index(&self, e: &Ex) -> Result<Ex, String> {
        let of = |e: &Ex| self.index(e);
        Ok(match e {
            Ex::Int(_) => e.clone(),
            Ex::Name(n) => name(&own(n)),
            Ex::Neg(a) => Ex::Neg(Box::new(of(a)?)),
            Ex::Bin(op, a, b) => bin(*op, of(a)?, of(b)?),
            Ex::Call(f, args) if matches!(f.as_str(), "min" | "max" | "select") => Ex::Call(f.clone(), args.iter().map(of).collect::<Result<_, _>>()?),
            Ex::Call(f, _) => return Err(format!("index function {f} is not known")),
            Ex::Index(buf, i) => {
                let b = self.slot(buf)?;
                let i = of(i)?;
                let read = cast(Ty::I32, at(&format!("b{b}"), i.clone()));
                Ex::Call("select".into(), vec![inside(&i, &size(b, 0)), read, Ex::Int(-1)])
            }
            Ex::Float(t) => return Err(format!("{t} is not a whole index")),
        })
    }

    fn load(&mut self, i: usize, r: &Read) -> Result<(), String> {
        let b = self.slot(&r.buf)?;
        let mut held = Vec::new();
        let mut ok: Option<Ex> = None;
        for (d, e) in r.at.iter().enumerate() {
            let n = format!("i{i}_{d}");
            let e = self.index(e)?;
            self.flow.bind(&n, e, false)?;
            let here = inside(&name(&n), &size(b, d));
            ok = Some(ok.map_or(here.clone(), |o| bin(Bop::And, o, here)));
            held.push(name(&n));
        }
        let read = at(&format!("b{b}"), offset(&held, &|d| size(b, d)));
        let read = Ex::Call("select".into(), vec![ok.unwrap_or(name("true")), read, Ex::Float("0.0".into())]);
        self.flow.bind(&read_name(i), read, false)
    }

    fn loads(&mut self, e: &Expr) -> Result<(), String> {
        let mut names = Vec::new();
        e.names(&mut names);
        let nest = self.nest;
        for (i, r) in nest.reads.iter().enumerate().filter(|(i, _)| names.contains(&read_name(*i))) {
            self.load(i, r)?;
        }
        Ok(())
    }

    fn value(&self, e: &Expr) -> Result<Ex, String> {
        let numbered = |n: &str, p: &str, most: usize| n.strip_prefix(p).and_then(|i| i.parse::<usize>().ok()).is_some_and(|i| i < most);
        from_expr(e, &|n| {
            if numbered(n, "rd", self.nest.reads.len()) || numbered(n, "sm", self.nest.reduces.len()) {
                return Some(name(n));
            }
            let real = self.nest.floats.iter().any(|f| f == n);
            Some(if real { name(&own(n)) } else { cast(Ty::F32, name(&own(n))) })
        })
    }

    fn fold(&mut self, i: usize, axes: &[Axis], op: ir::ReduceOp, value: &Expr) -> Result<(), String> {
        let Some((first, rest)) = axes.split_first() else {
            self.loads(value)?;
            let v = self.value(value)?;
            return self.flow.assign(&reduce_name(i), op.joined(name(&reduce_name(i)), v));
        };
        let end = self.index(&first.extent)?;
        let spread = self.flow.spread(&own(&first.name), Ex::Int(0), end, Ex::Int(1), &[])?;
        self.fold(i, rest, op, value)?;
        self.flow.end_loop(spread)
    }

    fn body(&mut self) -> Result<(), String> {
        let nest = self.nest;
        let whole: Vec<String> = nest.ints.iter().cloned().chain((0..nest.dims.len()).map(dim_name)).collect();
        for (i, s) in whole.iter().enumerate() {
            self.flow.bind(&own(s), at(WHOLE, Ex::Int(i as i64)), false)?;
        }
        for (i, s) in nest.floats.iter().enumerate() {
            self.flow.bind(&own(s), at(REAL, Ex::Int(i as i64)), false)?;
        }
        let mut next = whole.len() as i64;
        let mut sizes = Vec::new();
        for (b, n) in self.buffers.iter().enumerate() {
            sizes.extend((0..nest.rank(n)).map(|d| size(b, d)));
        }
        sizes.extend((0..nest.out.at.len()).map(|d| format!("o_{d}")));
        for s in &sizes {
            self.flow.bind(s, at(WHOLE, Ex::Int(next)), false)?;
            next += 1;
        }
        let wide = |n: &str| cast(Ty::I64, name(n));
        self.flow.bind("id", bin(Bop::Add, bin(Bop::Mul, wide("blk"), wide("threads")), wide("thread")), true)?;
        let mut live = bin(Bop::Eq, name("id"), cast(Ty::I64, Ex::Int(0)));
        for a in nest.axes.iter().rev() {
            let n = self.index(&a.extent)?;
            let held = format!("e_{}", a.name);
            self.flow.bind(&held, n, false)?;
            let most = cast(Ty::I64, Ex::Call("max".into(), vec![name(&held), Ex::Int(1)]));
            self.flow.bind(&own(&a.name), cast(Ty::I32, bin(Bop::Rem, name("id"), most.clone())), false)?;
            self.flow.assign("id", bin(Bop::Div, name("id"), most))?;
            live = bin(Bop::And, bin(Bop::Gt, name(&held), Ex::Int(0)), live);
        }
        let before = self.flow.enter(&live)?;
        self.flow.open();
        for (i, r) in nest.reduces.iter().enumerate() {
            let (op, start) = match r.fold {
                Fold::Sum => (ir::ReduceOp::Sum, Ex::Float("0.0".into())),
                Fold::Max => (ir::ReduceOp::Max, Ex::Neg(Box::new(Ex::Float(format!("{:e}", -r.fold.start()))))),
            };
            self.flow.bind(&reduce_name(i), start, true)?;
            self.fold(i, &r.axes, op, &r.value)?;
        }
        self.loads(&nest.value)?;
        let to: Vec<Ex> = nest.out.at.iter().map(|e| self.index(e)).collect::<Result<_, _>>()?;
        let v = self.value(&nest.value)?;
        self.flow.store(OUT, &[offset(&to, &|d| format!("o_{d}"))], vec![v])?;
        let then = self.flow.close();
        self.flow.leave(before);
        self.flow.branch(live, then, Vec::new());
        Ok(())
    }
}

impl Nest {
    fn rank(&self, buf: &str) -> usize {
        self.reads.iter().filter(|r| r.buf == buf).map(|r| r.at.len()).max().unwrap_or(1)
    }

    pub fn lower(&self, k: &Kernel) -> Result<ir::Kernel, String> {
        let buffers = inputs(&k.params);
        let param = |name: &str, ty: Scalar, access: Access| Param { name: crate::desc::intern_public(name), ty, role: Role::Activation, access };
        let mut params: Vec<Param> = (0..buffers.len()).map(|b| param(&format!("b{b}"), Scalar::F32, Access::Read)).collect();
        params.extend([param(OUT, Scalar::F32, Access::Write), param(WHOLE, Scalar::I32, Access::Read), param(REAL, Scalar::F32, Access::Read)]);
        let mut l = Lower { nest: self, buffers, flow: Flow::default() };
        params.iter().try_for_each(|p| l.flow.param(p))?;
        l.body().map_err(|e| format!("{}: {e}", self.name))?;
        l.flow.program(k.name, params, Vec::new(), Threads::Fixed(Ex::Int(i64::from(k.threads))), Vec::new()).kernel(&k.target, &crate::desc::Shape::new())
    }

    pub fn launch_values(&self, params: &[Param], bound: &super::Bound) -> Result<(Vec<i32>, Vec<f32>), String> {
        let whole = self.ints.iter().cloned().chain((0..self.dims.len()).map(dim_name));
        let mut ints: Vec<i32> = whole.map(|s| bound.symbol(&s).map(|v| v as i32)).collect::<Result<_, _>>()?;
        for b in inputs(params) {
            ints.extend(bound.dims_of(&b)?.iter().take(self.rank(&b)).map(|d| *d as i32));
        }
        ints.extend(bound.out_dims.iter().map(|d| *d as i32));
        let floats = self.floats.iter().map(|s| bound.symbol(s).map(|v| v as f32)).collect::<Result<_, _>>()?;
        Ok((ints, floats))
    }
}
