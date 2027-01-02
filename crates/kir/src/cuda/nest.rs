use crate::expr::Expr;
use crate::layout::Dialect;
use crate::nest::{Axis, Fold, Nest, Read, read_name, reduce_name};
use crate::stmt::Ex;

pub const THREADS: u32 = 256;

pub struct NestSource {
    pub name: String,
    pub text: crate::KirSource,
    pub buffers: Vec<String>,
    ranks: Vec<usize>,
    pub ints: Vec<String>,
    pub floats: Vec<String>,
}

fn ident(n: &str) -> String {
    format!("v_{n}")
}

fn index(e: &Ex, buffers: &[String]) -> Result<String, String> {
    let of = |e: &Ex| index(e, buffers);
    Ok(match e {
        Ex::Int(v) => v.to_string(),
        Ex::Name(n) => ident(n),
        Ex::Neg(a) => format!("(-{})", of(a)?),
        Ex::Bin(op, a, b) => format!("({} {} {})", of(a)?, op.text(), of(b)?),
        Ex::Call(f, args) => match (f.as_str(), args.as_slice()) {
            ("min", [a, b]) => format!("min({}, {})", of(a)?, of(b)?),
            ("max", [a, b]) => format!("max({}, {})", of(a)?, of(b)?),
            ("select", [c, a, b]) => format!("({} ? {} : {})", of(c)?, of(a)?, of(b)?),
            _ => return Err(format!("index function {f} has no CUDA form")),
        },
        Ex::Index(buf, i) => {
            let b = buffers.iter().position(|b| b == buf).ok_or_else(|| format!("{buf} is not an argument"))?;
            let i = of(i)?;
            format!("(({i}) >= 0 && ({i}) < d{b}_0 ? (int)b{b}[{i}] : -1)")
        }
        Ex::Float(t) => return Err(format!("{t} is not a whole index")),
    })
}

fn load(i: usize, r: &Read, buffers: &[String]) -> Result<String, String> {
    let b = buffers.iter().position(|b| *b == r.buf).ok_or_else(|| format!("{} is not an argument", r.buf))?;
    let at: Vec<String> = r.at.iter().map(|e| index(e, buffers)).collect::<Result<_, _>>()?;
    let (mut lines, mut ok, mut off) = (String::new(), Vec::new(), "0LL".to_string());
    for (d, e) in at.iter().enumerate() {
        lines += &format!("const int i{i}_{d} = {e}; ");
        ok.push(format!("i{i}_{d} >= 0 && i{i}_{d} < d{b}_{d}"));
        off = format!("({off} * d{b}_{d} + i{i}_{d})");
    }
    Ok(format!("{lines}const float {} = ({}) ? b{b}[{off}] : 0.0f;\n", ident(&read_name(i)), ok.join(" && ")))
}

fn value(e: &Expr) -> Result<String, String> {
    e.subst(&|n| Some(Expr::Raw(format!("(float){}", ident(n)))))?.lower(Dialect::Cuda, &[])
}

fn used(e: &Expr, n: usize) -> Vec<usize> {
    let mut names = Vec::new();
    e.names(&mut names);
    (0..n).filter(|i| names.contains(&read_name(*i))).collect()
}

fn loops(axes: &[Axis], buffers: &[String], inner: &str) -> Result<String, String> {
    axes.iter().rev().try_fold(inner.to_string(), |body, a| {
        let (v, n) = (ident(&a.name), index(&a.extent, buffers)?);
        Ok(format!("for (int {v} = 0; {v} < {n}; ++{v}) {{\n{body}}}\n"))
    })
}

pub fn emit_nest(nest: &Nest) -> Result<NestSource, String> {
    let buffers = nest.buffers();
    let symbols: Vec<String> = nest.symbols();
    let mut whole = Vec::new();
    let integer = nest.integer_symbols();
    let mut floats = Vec::new();
    for s in symbols {
        if integer.contains(&s) { whole.push(s) } else { floats.push(s) }
    }
    let mut body = String::new();
    for (i, s) in whole.iter().enumerate() {
        body += &format!("const int {} = q[{i}];\n", ident(s));
    }
    for (i, s) in floats.iter().enumerate() {
        body += &format!("const float {} = g[{i}];\n", ident(s));
    }
    let mut at = whole.len();
    let rank = |b: &str| nest.reads.iter().filter(|r| r.buf == b).map(|r| r.at.len()).max().unwrap_or(1);
    for (b, name) in buffers.iter().enumerate() {
        for d in 0..rank(name) {
            body += &format!("const int d{b}_{d} = q[{at}];\n");
            at += 1;
        }
    }
    for d in 0..nest.out.at.len() {
        body += &format!("const int o_{d} = q[{at}];\n");
        at += 1;
    }
    body += "long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n";
    let extents: Vec<String> = nest.axes.iter().map(|a| index(&a.extent, &buffers)).collect::<Result<_, _>>()?;
    for (a, n) in nest.axes.iter().zip(&extents).rev() {
        body += &format!("const int {} = (int)(id % max({n}, 1)); id /= max({n}, 1);\n", ident(&a.name));
    }
    let empty: Vec<String> = extents.iter().map(|n| format!("{n} <= 0")).chain(["id > 0".to_string()]).collect();
    body += &format!("if ({}) return;\n", empty.join(" || "));
    for (i, r) in nest.reduces.iter().enumerate() {
        let acc = ident(&reduce_name(i));
        let loads: String = used(&r.value, nest.reads.len()).into_iter().map(|i| load(i, &nest.reads[i], &buffers)).collect::<Result<_, _>>()?;
        let v = value(&r.value)?;
        let (start, step) = match r.fold {
            Fold::Sum => ("0.0f", format!("{acc} += {v};\n")),
            Fold::Max => ("-3.4028234e38f", format!("{acc} = fmaxf({acc}, {v});\n")),
        };
        body += &format!("float {acc} = {start};\n{}", loops(&r.axes, &buffers, &format!("{loads}{step}"))?);
    }
    for i in used(&nest.value, nest.reads.len()) {
        body += &load(i, &nest.reads[i], &buffers)?;
    }
    let off = nest.out.at.iter().enumerate().try_fold("0LL".to_string(), |off, (d, e)| Ok::<_, String>(format!("({off} * o_{d} + {})", index(e, &buffers)?)))?;
    body += &format!("out[{off}] = {};\n", value(&nest.value)?);
    let name = format!("nest_{}", &crate::fnv(body.bytes())[..12]);
    let args: String = (0..buffers.len()).map(|b| format!("const float* b{b}, ")).collect();
    let text = format!("extern \"C\" __global__ void {name}({args}float* out, const int* q, const float* g) {{\n{body}}}\n");
    Ok(NestSource { name, text: crate::KirSource::emitted(text), ranks: buffers.iter().map(|b| rank(b)).collect(), buffers, ints: whole, floats })
}

impl NestSource {
    pub fn arguments(&self, bound: &crate::nest::Bound) -> Result<(Vec<i32>, Vec<f32>), String> {
        let mut ints: Vec<i32> = self.ints.iter().map(|s| bound.symbol(s).map(|v| v as i32)).collect::<Result<_, _>>()?;
        for (b, rank) in self.buffers.iter().zip(&self.ranks) {
            ints.extend(bound.dims_of(b)?.iter().take(*rank).map(|d| *d as i32));
        }
        ints.extend(bound.out_dims.iter().map(|d| *d as i32));
        let floats = self.floats.iter().map(|s| bound.symbol(s).map(|v| v as f32)).collect::<Result<_, _>>()?;
        Ok((ints, floats))
    }
}
