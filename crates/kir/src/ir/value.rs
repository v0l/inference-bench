use super::{Form, ReduceOp};
use crate::expr::{Expr, Op};
use crate::stmt::{Bop, Ex, Ty};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum V {
    Bool(bool),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
}

pub trait Types {
    fn name(&self, n: &str) -> Option<Ty>;
    fn buf(&self, n: &str) -> Option<Form>;
}

pub trait Values {
    fn value(&self, n: &str) -> Option<V>;
    fn part(&self, n: &str, k: usize) -> Option<V>;
    fn load(&self, buf: &str, at: i64) -> Result<V, String>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sig {
    Float(usize),
    Single(usize),
    Number(usize),
    Select,
    Cast(Ty),
    Bits,
    FromBits,
    Test,
    Not,
    Bf16,
    Fresh,
    Part,
}

const CASTS: [(&str, Ty); 6] = [("i32", Ty::I32), ("u32", Ty::U32), ("i64", Ty::I64), ("u64", Ty::U64), ("f32", Ty::F32), ("f64", Ty::F64)];

pub fn cast_name(t: Ty) -> Option<&'static str> {
    CASTS.iter().find(|c| c.1 == t).map(|c| c.0)
}

const NAMED: [(&str, Sig); 16] = [
    ("pow", Sig::Float(2)),
    ("nextafter", Sig::Float(2)),
    ("fma", Sig::Float(3)),
    ("mapped", Sig::Single(1)),
    ("e4m3", Sig::Single(1)),
    ("gated", Sig::Single(2)),
    ("min", Sig::Number(2)),
    ("max", Sig::Number(2)),
    ("select", Sig::Select),
    ("bits", Sig::Bits),
    ("from_bits", Sig::FromBits),
    ("isnan", Sig::Test),
    ("isinf", Sig::Test),
    ("not", Sig::Not),
    ("bf16", Sig::Bf16),
    ("fresh", Sig::Fresh),
];

pub fn functions() -> impl Iterator<Item = &'static str> {
    NAMED.iter().map(|n| n.0).chain(CASTS.iter().map(|c| c.0)).chain(crate::expr::unary_names())
}

pub fn sig(f: &str) -> Option<Sig> {
    if f == "part" {
        return Some(Sig::Part);
    }
    if let Some(n) = NAMED.iter().find(|n| n.0 == f) {
        return Some(n.1);
    }
    Some(match CASTS.iter().find(|c| c.0 == f) {
        Some(c) => Sig::Cast(c.1),
        None => crate::expr::cuda_unary(f).map(|_| Sig::Float(1))?,
    })
}

impl Sig {
    pub fn arity(self) -> usize {
        match self {
            Sig::Float(n) | Sig::Single(n) | Sig::Number(n) => n,
            Sig::Select => 3,
            Sig::Part => 2,
            _ => 1,
        }
    }
}

impl Ty {
    pub fn whole(self) -> bool {
        matches!(self, Ty::I32 | Ty::U32 | Ty::I64 | Ty::U64 | Ty::Size)
    }

    pub fn real(self) -> bool {
        matches!(self, Ty::F32 | Ty::F64)
    }

    pub fn word(self) -> &'static str {
        match self {
            Ty::Bool => "bool",
            Ty::Size => "size",
            t => cast_name(t).unwrap_or("value"),
        }
    }

    pub fn zero(self) -> Ex {
        match self {
            Ty::Bool => Ex::Name("false".into()),
            Ty::I32 => Ex::Int(0),
            Ty::F32 => Ex::Float("0.0".into()),
            t => cast(t, if t.real() { Ex::Float("0.0".into()) } else { Ex::Int(0) }),
        }
    }
}

pub fn cast(t: Ty, e: Ex) -> Ex {
    Ex::Call(cast_name(t).unwrap_or("i32").into(), vec![e])
}

pub fn infinity(t: Ty) -> Ex {
    let inf = Ex::Call("from_bits".into(), vec![cast(Ty::U32, Ex::Int(f32::INFINITY.to_bits() as i64))]);
    if t == Ty::F32 { inf } else { cast(t, inf) }
}

pub fn elem(form: Form) -> Result<Ty, String> {
    Ok(match form {
        Form::F32 | Form::Bf16 | Form::F16 => Ty::F32,
        Form::I32 | Form::U8 | Form::I8 => Ty::I32,
        Form::U32 => Ty::U32,
        Form::U64 => Ty::U64,
        Form::F64 => Ty::F64,
        f => return Err(format!("a {f} element is decoded, not loaded")),
    })
}

pub fn ty(e: &Ex, env: &dyn Types) -> Result<Ty, String> {
    Ok(match e {
        Ex::Int(v) => i32::try_from(*v).map_or(Ty::I64, |_| Ty::I32),
        Ex::Float(_) => Ty::F32,
        Ex::Name(n) if n == "true" || n == "false" => Ty::Bool,
        Ex::Name(n) => env.name(n).ok_or_else(|| format!("{n} is not defined"))?,
        Ex::Neg(a) => match ty(a, env)? {
            Ty::Bool => return Err("a condition has no negative".into()),
            t => t,
        },
        Ex::Bin(op, a, b) => {
            let (x, y) = (ty(a, env)?, ty(b, env)?);
            if op.shifts() {
                return if x.whole() && y.whole() { Ok(x) } else { Err(format!("{} shifts whole numbers, not {} by {}", op.text(), x.word(), y.word())) };
            }
            if x != y {
                return Err(format!("{} between {} and {}", op.text(), x.word(), y.word()));
            }
            match op {
                Bop::And | Bop::Or if x != Ty::Bool => return Err(format!("{} needs conditions, not {}", op.text(), x.word())),
                Bop::And | Bop::Or | Bop::Eq | Bop::Ne => Ty::Bool,
                _ if x == Ty::Bool => return Err(format!("{} needs numbers, not conditions", op.text())),
                _ if op.compares() => Ty::Bool,
                Bop::BitAnd | Bop::BitOr | Bop::BitXor | Bop::Rem if !x.whole() => return Err(format!("{} needs whole numbers, not {}", op.text(), x.word())),
                _ => x,
            }
        }
        Ex::Index(b, i) => {
            let form = env.buf(b).ok_or_else(|| format!("{b} is not a buffer"))?;
            let t = ty(i, env)?;
            if !t.whole() {
                return Err(format!("{b} is indexed by {}", t.word()));
            }
            elem(form)?
        }
        Ex::Call(f, args) => {
            let s = sig(f).ok_or_else(|| format!("unknown function {f}"))?;
            if args.len() != s.arity() {
                return Err(format!("{f} takes {} arguments, not {}", s.arity(), args.len()));
            }
            if s == Sig::Part {
                let (Ex::Name(r), Ex::Int(_)) = (&args[0], &args[1]) else { return Err("part takes a wide value and a number".into()) };
                return env.name(r).ok_or_else(|| format!("{r} is not defined"));
            }
            let t: Vec<Ty> = args.iter().map(|a| ty(a, env)).collect::<Result<_, _>>()?;
            let bad = || format!("{f} does not take {}", t.iter().map(|t| t.word()).collect::<Vec<_>>().join(", "));
            let same = t.iter().all(|x| *x == t[0]);
            match s {
                Sig::Float(_) if same && t[0].real() => t[0],
                Sig::Single(_) | Sig::Bf16 if same && t[0] == Ty::F32 => Ty::F32,
                Sig::Number(_) if same && t[0] != Ty::Bool => t[0],
                Sig::Select if t[0] == Ty::Bool && t[1] == t[2] => t[1],
                Sig::Cast(c) if t[0] != Ty::Bool => c,
                Sig::Bits if t[0] == Ty::F32 => Ty::U32,
                Sig::FromBits if t[0] == Ty::U32 => Ty::F32,
                Sig::Test if t[0].real() => Ty::Bool,
                Sig::Not if t[0] == Ty::Bool => Ty::Bool,
                Sig::Fresh if matches!(args[0], Ex::Index(..)) => t[0],
                _ => return Err(bad()),
            }
        }
    })
}

pub fn bf16_round(v: f32) -> f32 {
    let u = v.to_bits();
    f32::from_bits((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) << 16)
}

impl V {
    pub fn whole(self) -> Result<i64, String> {
        Ok(match self {
            V::I32(x) => x as i64,
            V::U32(x) => x as i64,
            V::I64(x) => x,
            V::U64(x) => x as i64,
            v => return Err(format!("{v:?} is not a whole number")),
        })
    }

    pub fn truth(self) -> Result<bool, String> {
        match self {
            V::Bool(b) => Ok(b),
            v => Err(format!("{v:?} is not a condition")),
        }
    }

    pub fn of(t: Ty, v: i64) -> V {
        match t {
            Ty::Bool => V::Bool(v != 0),
            Ty::I32 => V::I32(v as i32),
            Ty::U32 => V::U32(v as u32),
            Ty::I64 => V::I64(v),
            Ty::U64 | Ty::Size => V::U64(v as u64),
            Ty::F32 => V::F32(v as f32),
            Ty::F64 => V::F64(v as f64),
        }
    }

    pub fn ty(self) -> Ty {
        match self {
            V::Bool(_) => Ty::Bool,
            V::I32(_) => Ty::I32,
            V::U32(_) => Ty::U32,
            V::I64(_) => Ty::I64,
            V::U64(_) => Ty::U64,
            V::F32(_) => Ty::F32,
            V::F64(_) => Ty::F64,
        }
    }

    pub fn cast(self, t: Ty) -> Result<V, String> {
        macro_rules! to {
            ($x:expr) => {
                match t {
                    Ty::I32 => V::I32($x as i32),
                    Ty::U32 => V::U32($x as u32),
                    Ty::I64 => V::I64($x as i64),
                    Ty::U64 | Ty::Size => V::U64($x as u64),
                    Ty::F32 => V::F32($x as f32),
                    Ty::F64 => V::F64($x as f64),
                    Ty::Bool => return Err("a number is not a condition".into()),
                }
            };
        }
        Ok(match self {
            V::Bool(_) => return Err("a condition is not a number".into()),
            V::I32(x) => to!(x),
            V::U32(x) => to!(x),
            V::I64(x) => to!(x),
            V::U64(x) => to!(x),
            V::F32(x) => to!(x),
            V::F64(x) => to!(x),
        })
    }

    pub fn from_cell(form: Form, cell: f64) -> Result<V, String> {
        Ok(match form {
            Form::U64 => V::U64(cell.to_bits()),
            Form::U32 => V::U32(cell as u32),
            Form::F64 => V::F64(cell),
            f if elem(f)? == Ty::I32 => V::I32(cell as i32),
            _ => V::F32(cell as f32),
        })
    }

    pub fn to_cell(self, form: Form) -> Result<f64, String> {
        Ok(match (form, self) {
            (Form::U64, V::U64(x)) => f64::from_bits(x),
            (Form::Bf16, V::F32(x)) => bf16_round(x) as f64,
            (Form::F16, V::F32(x)) => crate::stmt::f16_round(x) as f64,
            (Form::U8, V::I32(x)) => x as u8 as f64,
            (Form::I8, V::I32(x)) => x as i8 as f64,
            (Form::F32, V::F32(x)) => x as f64,
            (Form::F64, V::F64(x)) => x,
            (Form::I32, V::I32(x)) => x as f64,
            (Form::U32, V::U32(x)) => x as f64,
            (f, v) => return Err(format!("{v:?} stored in a {f} buffer")),
        })
    }
}

fn bin(op: Bop, a: V, b: V) -> Result<V, String> {
    macro_rules! int {
        ($w:path, $a:expr, $b:expr) => {{
            let (a, b) = ($a, $b);
            match op {
                Bop::Add => $w(a.wrapping_add(b)),
                Bop::Sub => $w(a.wrapping_sub(b)),
                Bop::Mul => $w(a.wrapping_mul(b)),
                Bop::Div => $w(a.checked_div(b).ok_or("division by zero")?),
                Bop::Rem => $w(a.checked_rem(b).ok_or("division by zero")?),
                Bop::BitAnd => $w(a & b),
                Bop::BitOr => $w(a | b),
                Bop::BitXor => $w(a ^ b),
                _ => V::Bool(order(op, a, b)),
            }
        }};
    }
    macro_rules! float {
        ($w:path, $a:expr, $b:expr) => {{
            let (a, b) = ($a, $b);
            match op {
                Bop::Add => $w(a + b),
                Bop::Sub => $w(a - b),
                Bop::Mul => $w(a * b),
                Bop::Div => $w(a / b),
                Bop::Rem | Bop::BitAnd | Bop::BitOr | Bop::BitXor => return Err(format!("{} on real numbers", op.text())),
                _ => V::Bool(order(op, a, b)),
            }
        }};
    }
    if op.shifts() {
        let by = b.whole()? as u32;
        let left = op == Bop::Shl;
        return Ok(match a {
            V::I32(x) => V::I32(if left { x.checked_shl(by).unwrap_or(0) } else { x >> by.min(31) }),
            V::U32(x) => V::U32(if left { x.checked_shl(by) } else { x.checked_shr(by) }.unwrap_or(0)),
            V::I64(x) => V::I64(if left { x.checked_shl(by).unwrap_or(0) } else { x >> by.min(63) }),
            V::U64(x) => V::U64(if left { x.checked_shl(by) } else { x.checked_shr(by) }.unwrap_or(0)),
            v => return Err(format!("{v:?} is not shifted")),
        });
    }
    Ok(match (a, b) {
        (V::I32(a), V::I32(b)) => int!(V::I32, a, b),
        (V::U32(a), V::U32(b)) => int!(V::U32, a, b),
        (V::I64(a), V::I64(b)) => int!(V::I64, a, b),
        (V::U64(a), V::U64(b)) => int!(V::U64, a, b),
        (V::F32(a), V::F32(b)) => float!(V::F32, a, b),
        (V::F64(a), V::F64(b)) => float!(V::F64, a, b),
        (V::Bool(a), V::Bool(b)) => V::Bool(order(op, a, b)),
        (a, b) => return Err(format!("{} between {a:?} and {b:?}", op.text())),
    })
}

fn order<T: PartialOrd>(op: Bop, a: T, b: T) -> bool {
    match op {
        Bop::Lt => a < b,
        Bop::Gt => a > b,
        Bop::Le => a <= b,
        Bop::Ge => a >= b,
        Bop::Ne => a != b,
        _ => a == b,
    }
}

impl ReduceOp {
    pub fn start(self, t: Ty) -> Ex {
        let limit = |low: i64, high: i64| cast(t, Ex::Int(if self == ReduceOp::Max { low } else { high }));
        match (self, t) {
            (ReduceOp::Sum, t) => t.zero(),
            (ReduceOp::Max, t) if t.real() => Ex::Neg(Box::new(infinity(t))),
            (ReduceOp::Min, t) if t.real() => infinity(t),
            (_, Ty::I32) => limit(i32::MIN as i64, i32::MAX as i64),
            (_, Ty::U32) => limit(0, u32::MAX as i64),
            (ReduceOp::Max, Ty::I64) => Ex::Bin(Bop::Sub, Box::new(cast(t, Ex::Int(-i64::MAX))), Box::new(cast(t, Ex::Int(1)))),
            (_, Ty::I64) => cast(t, Ex::Int(i64::MAX)),
            _ => limit(0, -1),
        }
    }

    pub fn join(self, a: V, b: V) -> Result<V, String> {
        match self {
            ReduceOp::Sum => bin(Bop::Add, a, b),
            ReduceOp::Max => number(true, a, b),
            ReduceOp::Min => number(false, a, b),
        }
    }

    pub fn joined(self, a: Ex, b: Ex) -> Ex {
        match self {
            ReduceOp::Sum => Ex::Bin(Bop::Add, Box::new(a), Box::new(b)),
            ReduceOp::Max => Ex::Call("max".into(), vec![a, b]),
            ReduceOp::Min => Ex::Call("min".into(), vec![a, b]),
        }
    }
}

fn number(max: bool, a: V, b: V) -> Result<V, String> {
    macro_rules! pick {
        ($w:path, $a:expr, $b:expr) => {
            $w(if max { $a.max($b) } else { $a.min($b) })
        };
    }
    Ok(match (a, b) {
        (V::I32(a), V::I32(b)) => pick!(V::I32, a, b),
        (V::U32(a), V::U32(b)) => pick!(V::U32, a, b),
        (V::I64(a), V::I64(b)) => pick!(V::I64, a, b),
        (V::U64(a), V::U64(b)) => pick!(V::U64, a, b),
        (V::F32(a), V::F32(b)) => pick!(V::F32, a, b),
        (V::F64(a), V::F64(b)) => pick!(V::F64, a, b),
        (a, b) => return Err(format!("min or max of {a:?} and {b:?}")),
    })
}

fn next_after(x: f64, to: f64, single: bool) -> f64 {
    if x == to || x.is_nan() || to.is_nan() {
        return to;
    }
    match (single, to > x) {
        (true, true) => (x as f32).next_up() as f64,
        (true, false) => (x as f32).next_down() as f64,
        (false, true) => x.next_up(),
        (false, false) => x.next_down(),
    }
}

fn real(f: &str, v: &[V]) -> Result<V, String> {
    let single = v[0].ty() == Ty::F32;
    let x: Vec<f64> = v
        .iter()
        .map(|v| match v {
            V::F32(x) => Ok(*x as f64),
            V::F64(x) => Ok(*x),
            v => Err(format!("{f} of {v:?}")),
        })
        .collect::<Result<_, _>>()?;
    if let ("fma", [V::F32(a), V::F32(b), V::F32(c)]) = (f, v) {
        return Ok(V::F32(a.mul_add(*b, *c)));
    }
    let r = match (f, x.as_slice()) {
        ("pow", [a, b]) => a.powf(*b),
        ("fma", [a, b, c]) => a.mul_add(*b, *c),
        ("nextafter", [a, b]) => next_after(*a, *b, single),
        (_, [a]) => {
            let name = Expr::parse(&format!("{f}(v)"))?;
            name.eval(&|_| Some(*a)).ok_or_else(|| format!("{f} has no value"))?
        }
        _ => return Err(format!("{f} has no value")),
    };
    Ok(if single { V::F32(r as f32) } else { V::F64(r) })
}

pub fn eval(e: &Ex, env: &dyn Values) -> Result<V, String> {
    Ok(match e {
        Ex::Int(v) => i32::try_from(*v).map_or(V::I64(*v), V::I32),
        Ex::Float(t) => V::F32(t.parse().map_err(|_| format!("bad number {t}"))?),
        Ex::Name(n) if n == "true" || n == "false" => V::Bool(n == "true"),
        Ex::Name(n) => env.value(n).ok_or_else(|| format!("{n} is not set"))?,
        Ex::Neg(a) => match eval(a, env)? {
            V::I32(x) => V::I32(x.wrapping_neg()),
            V::U32(x) => V::U32(x.wrapping_neg()),
            V::I64(x) => V::I64(x.wrapping_neg()),
            V::U64(x) => V::U64(x.wrapping_neg()),
            V::F32(x) => V::F32(-x),
            V::F64(x) => V::F64(-x),
            V::Bool(_) => return Err("a condition has no negative".into()),
        },
        Ex::Bin(Bop::And, a, b) => V::Bool(eval(a, env)?.truth()? && eval(b, env)?.truth()?),
        Ex::Bin(Bop::Or, a, b) => V::Bool(eval(a, env)?.truth()? || eval(b, env)?.truth()?),
        Ex::Bin(op, a, b) => bin(*op, eval(a, env)?, eval(b, env)?)?,
        Ex::Index(b, i) => env.load(b, eval(i, env)?.whole()?)?,
        Ex::Call(f, args) => match (sig(f).ok_or_else(|| format!("unknown function {f}"))?, args.as_slice()) {
            (Sig::Select, [c, a, b]) => eval(if eval(c, env)?.truth()? { a } else { b }, env)?,
            (Sig::Part, [Ex::Name(r), Ex::Int(k)]) => env.part(r, *k as usize).ok_or_else(|| format!("{r} has no part {k}"))?,
            (Sig::Cast(Ty::F64), [Ex::Float(t)]) => V::F64(t.parse().map_err(|_| format!("bad number {t}"))?),
            (s, _) => {
                let v: Vec<V> = args.iter().map(|a| eval(a, env)).collect::<Result<_, _>>()?;
                match (s, v.as_slice()) {
                    (Sig::Cast(t), [a]) => a.cast(t)?,
                    (Sig::Number(_), [a, b]) => number(f == "max", *a, *b)?,
                    (Sig::Bits, [V::F32(x)]) => V::U32(x.to_bits()),
                    (Sig::FromBits, [V::U32(x)]) => V::F32(f32::from_bits(*x)),
                    (Sig::Test, [V::F32(x)]) => V::Bool(if f == "isnan" { x.is_nan() } else { x.is_infinite() }),
                    (Sig::Test, [V::F64(x)]) => V::Bool(if f == "isnan" { x.is_nan() } else { x.is_infinite() }),
                    (Sig::Not, [V::Bool(b)]) => V::Bool(!b),
                    (Sig::Bf16, [V::F32(x)]) => V::F32(bf16_round(*x)),
                    (Sig::Fresh, [x]) => *x,
                    (Sig::Single(_), [V::F32(x)]) if f == "e4m3" => V::F32(crate::expr::e4m3_round(*x as f64) as f32),
                    (Sig::Float(_), v) if !v.is_empty() => real(f, v)?,
                    (Sig::Single(_), _) => return Err(format!("{f} is a function of the engine's module, it has no CPU value")),
                    _ => return Err(format!("{f} does not take {v:?}")),
                }
            }
        },
    })
}

pub fn names(e: &Ex, out: &mut Vec<String>) {
    match e {
        Ex::Name(n) => out.push(n.clone()),
        Ex::Neg(a) | Ex::Index(_, a) => names(a, out),
        Ex::Bin(_, a, b) => {
            names(a, out);
            names(b, out);
        }
        Ex::Call(_, args) => args.iter().for_each(|a| names(a, out)),
        Ex::Int(_) | Ex::Float(_) => {}
    }
}

pub fn subst(e: &Ex, name: &str, with: &Ex) -> Ex {
    let of = |e: &Ex| Box::new(subst(e, name, with));
    match e {
        Ex::Name(n) if n == name => with.clone(),
        Ex::Neg(a) => Ex::Neg(of(a)),
        Ex::Index(b, a) => Ex::Index(b.clone(), of(a)),
        Ex::Bin(op, a, b) => Ex::Bin(*op, of(a), of(b)),
        Ex::Call(f, args) => Ex::Call(f.clone(), args.iter().map(|a| subst(a, name, with)).collect()),
        e => e.clone(),
    }
}

fn asks(e: &Expr) -> bool {
    matches!(e, Expr::Bin(Op::Lt | Op::Gt | Op::Le | Op::Ge | Op::Eq | Op::Ne | Op::And | Op::Or, ..))
}

pub fn from_expr(e: &Expr, name: &dyn Fn(&str) -> Option<Ex>) -> Result<Ex, String> {
    let real = |v: &str| Ex::Float(v.to_string());
    let of = |e: &Expr| -> Result<Ex, String> {
        let x = from_expr(e, name)?;
        Ok(if asks(e) { Ex::Call("select".into(), vec![x, real("1.0"), real("0.0")]) } else { x })
    };
    let truth = |e: &Expr| -> Result<Ex, String> {
        let x = from_expr(e, name)?;
        Ok(if asks(e) { x } else { Ex::Bin(Bop::Ne, Box::new(x), Box::new(real("0.0"))) })
    };
    Ok(match e {
        Expr::Bin(Op::And, a, b) => Ex::Bin(Bop::And, Box::new(truth(a)?), Box::new(truth(b)?)),
        Expr::Bin(Op::Or, a, b) => Ex::Bin(Bop::Or, Box::new(truth(a)?), Box::new(truth(b)?)),
        Expr::Call("select", args) if args.len() == 3 => Ex::Call("select".into(), vec![truth(&args[0])?, of(&args[1])?, of(&args[2])?]),
        Expr::Lit(t) => Ex::Float(t.clone()),
        Expr::Const(_, v) => Ex::Float(crate::lit(*v)),
        Expr::Name(n) => name(n).ok_or_else(|| format!("{n} is not defined"))?,
        Expr::Neg(a) => Ex::Neg(Box::new(of(a)?)),
        Expr::Bin(op, a, b) => {
            let op = match op {
                Op::Add => Bop::Add,
                Op::Sub => Bop::Sub,
                Op::Mul => Bop::Mul,
                Op::Div => Bop::Div,
                Op::Lt => Bop::Lt,
                Op::Gt => Bop::Gt,
                Op::Le => Bop::Le,
                Op::Ge => Bop::Ge,
                Op::Eq => Bop::Eq,
                _ => Bop::Ne,
            };
            Ex::Bin(op, Box::new(of(a)?), Box::new(of(b)?))
        }
        Expr::Call(f, args) => Ex::Call(f.to_string(), args.iter().map(of).collect::<Result<_, _>>()?),
        Expr::Raw(_) | Expr::Width => return Err(format!("{e} has no typed form")),
    })
}
