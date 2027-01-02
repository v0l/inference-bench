use crate::ir::value::{self, Sig, Types};
use crate::ir::{Access, Buffer, By, Form, Function, Ix, Kernel, ReduceOp, Schedule, Scope, Space, Stage, Via};
use crate::stmt::{Ex, Ty};
use std::collections::BTreeMap;

const TO_BF16: &str = "__device__ __forceinline__ unsigned kir_to_bf16(float v) {
    unsigned u = __float_as_uint(v);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
";

const FROM_F16: &str = "__device__ __forceinline__ float kir_from_f16(unsigned short b) {
    float f;
    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(b));
    return f;
}
";

const TO_F16: &str = "__device__ __forceinline__ unsigned kir_to_f16(float v) {
    unsigned short h;
    asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(v));
    return h;
}
";

const STREAM: &str = "__device__ __forceinline__ uint4 kir_stream(const void* p) {
    uint4 r;
    asm volatile(\"ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\" : \"=r\"(r.x), \"=r\"(r.y), \"=r\"(r.z), \"=r\"(r.w) : \"l\"(p));
    return r;
}
";

const HELPERS: [(&str, &str); 4] = [("kir_to_bf16", TO_BF16), ("kir_from_f16", FROM_F16), ("kir_to_f16", TO_F16), ("kir_stream", STREAM)];

fn stored(form: Form) -> Result<&'static str, String> {
    Ok(match form {
        Form::F32 => "float",
        Form::Bf16 | Form::F16 => "unsigned short",
        Form::I32 => "int",
        Form::U32 => "unsigned",
        Form::U8 => "unsigned char",
        Form::I8 => "signed char",
        Form::U64 => "unsigned long long",
        Form::F64 => "double",
        f => return Err(format!("a {f} buffer has no general CUDA spelling")),
    })
}

fn local(n: &str) -> String {
    format!("{}_{n}", if n.starts_with(|c: char| c.is_ascii_digit()) { "t" } else { "v" })
}

fn plain(text: &str) -> bool {
    text.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') || (text.starts_with('(') && closes_last(text))
}

fn closes_last(text: &str) -> bool {
    let mut depth = 0;
    for (i, c) in text.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return i + 1 == text.len();
        }
    }
    false
}

fn wrap(text: String) -> String {
    if plain(&text) { text } else { format!("({text})") }
}

#[derive(Clone)]
struct Pointer {
    text: String,
    form: Form,
    write: bool,
    cells: bool,
}

struct Printer<'a> {
    k: &'a Kernel,
    regs: BTreeMap<String, (Ty, String)>,
    bufs: BTreeMap<String, Pointer>,
    scratch: BTreeMap<String, String>,
    used: bool,
    loops: usize,
    out: String,
    depth: usize,
    fresh: usize,
}

impl Types for Printer<'_> {
    fn name(&self, n: &str) -> Option<Ty> {
        if crate::ir::flow::builtin(n) { Some(Ty::I32) } else { self.regs.get(n).map(|r| r.0) }
    }

    fn buf(&self, n: &str) -> Option<Form> {
        self.bufs.get(n).map(|b| b.form)
    }
}

impl<'a> Printer<'a> {
    fn new(k: &'a Kernel) -> Printer<'a> {
        Printer { k, regs: BTreeMap::new(), bufs: BTreeMap::new(), scratch: BTreeMap::new(), used: false, loops: 0, out: String::new(), depth: 1, fresh: 0 }
    }

    fn line(&mut self, text: impl AsRef<str>) {
        self.out += &format!("{}{}\n", "    ".repeat(self.depth), text.as_ref());
    }

    fn begin(&mut self, head: String) {
        self.line(format!("{head} {{"));
        self.depth += 1;
    }

    fn end(&mut self) {
        self.depth -= 1;
        self.line("}");
    }

    fn builtin(&self, n: &str) -> Option<String> {
        let (lanes, shift) = (self.k.grid.lanes, self.k.grid.lanes.trailing_zeros());
        Some(match n {
            "thread" => "(int)threadIdx.x".into(),
            "threads" => "(int)blockDim.x".into(),
            "warp" => format!("(int)(threadIdx.x >> {shift})"),
            "warps" => format!("(int)((blockDim.x + {}) >> {shift})", lanes - 1),
            "lane" => format!("(int)(threadIdx.x & {})", lanes - 1),
            "lanes" => lanes.to_string(),
            "blk" => "(int)blockIdx.x".into(),
            "blk1" => "(int)blockIdx.y".into(),
            "blk2" => "(int)blockIdx.z".into(),
            "grid" => "(int)gridDim.x".into(),
            "grid1" => "(int)gridDim.y".into(),
            "grid2" => "(int)gridDim.z".into(),
            _ => return None,
        })
    }

    fn pointer(&self, e: &Ex) -> Result<Pointer, String> {
        match e {
            Ex::Index(b, i) => {
                let p = self.bufs.get(b).ok_or_else(|| format!("{b} is not a buffer"))?;
                let text = if **i == Ex::Int(0) { p.text.clone() } else { format!("{} + {}", p.text, wrap(self.ex(i)?)) };
                Ok(Pointer { text, ..*p })
            }
            Ex::Call(f, args) if f == "select" && args.len() == 3 => {
                let (a, b) = (self.pointer(&args[1])?, self.pointer(&args[2])?);
                Ok(Pointer { text: format!("({} ? {} : {})", self.ex(&args[0])?, a.text, b.text), form: a.form, write: a.write && b.write, cells: false })
            }
            e => Err(format!("{e} is not a place in a buffer")),
        }
    }

    fn spot(p: &Pointer, i: &str) -> String {
        if p.cells { Self::cell(&p.text, i) } else { format!("{}[{i}]", p.text) }
    }

    fn cell(array: &str, i: &str) -> String {
        format!("kir_{i}_{array}")
    }

    fn element(&self, form: Form, raw: String) -> String {
        match form {
            Form::Bf16 => format!("__uint_as_float((unsigned){raw} << 16)"),
            Form::F16 => format!("kir_from_f16({raw})"),
            Form::U8 | Form::I8 => format!("(int){raw}"),
            _ => raw,
        }
    }

    fn encoded(&self, form: Form, v: String) -> Result<String, String> {
        Ok(match form {
            Form::Bf16 => format!("(unsigned short)kir_to_bf16({v})"),
            Form::F16 => format!("(unsigned short)kir_to_f16({v})"),
            Form::U8 | Form::I8 => format!("({}){}", stored(form)?, wrap(v)),
            _ => v,
        })
    }

    fn ex(&self, e: &Ex) -> Result<String, String> {
        let of = |e: &Ex| self.ex(e);
        Ok(match e {
            Ex::Int(v) if *v < 0 => format!("({v})"),
            Ex::Int(v) => v.to_string(),
            Ex::Float(t) => format!("{}f", if t.contains(['.', 'e', 'E']) { t.clone() } else { format!("{t}.0") }),
            Ex::Name(n) if n == "true" || n == "false" => n.clone(),
            Ex::Name(n) => match self.builtin(n) {
                Some(b) => b,
                None => self.regs.get(n).map(|r| r.1.clone()).ok_or_else(|| format!("{n} is not set"))?,
            },
            Ex::Neg(a) => format!("-{}", wrap(of(a)?)),
            Ex::Bin(op, a, b) => format!("{} {} {}", wrap(of(a)?), op.text(), wrap(of(b)?)),
            Ex::Index(b, i) => {
                let p = self.bufs.get(b).ok_or_else(|| format!("{b} is not a buffer"))?;
                self.element(p.form, Self::spot(p, &of(i)?))
            }
            Ex::Call(f, args) => {
                let s = value::sig(f).ok_or_else(|| format!("unknown function {f}"))?;
                let a: Vec<String> = match s {
                    Sig::Part | Sig::Fresh => Vec::new(),
                    _ => args.iter().map(of).collect::<Result<_, _>>()?,
                };
                let wide = args.first().and_then(|a| value::ty(a, self).ok()) == Some(Ty::F64);
                match s {
                    Sig::Select => format!("({} ? {} : {})", a[0], a[1], a[2]),
                    Sig::Cast(Ty::F64) if matches!(args[0], Ex::Float(_)) => a[0].trim_end_matches('f').to_string(),
                    Sig::Cast(t) => format!("({}){}", t.c(), wrap(a[0].clone())),
                    Sig::Bits => format!("__float_as_uint({})", a[0]),
                    Sig::FromBits => format!("__uint_as_float({})", a[0]),
                    Sig::Test => format!("{f}({})", a[0]),
                    Sig::Not => format!("!{}", wrap(a[0].clone())),
                    Sig::Bf16 => format!("__uint_as_float(kir_to_bf16({}) << 16)", a[0]),
                    Sig::Number(_) => {
                        let real = value::ty(&args[0], self)?;
                        let (head, tail) = if real.real() { ("f", if wide { "" } else { "f" }) } else { ("", "") };
                        format!("{head}{f}{tail}({}, {})", a[0], a[1])
                    }
                    Sig::Part => {
                        let (Ex::Name(r), Ex::Int(k)) = (&args[0], &args[1]) else { return Err("part takes a wide value and a number".into()) };
                        format!("{}_{k}", local(r))
                    }
                    Sig::Fresh => {
                        let Ex::Index(b, i) = &args[0] else { return Err("fresh takes a buffer element".into()) };
                        let p = self.bufs.get(b).ok_or_else(|| format!("{b} is not a buffer"))?;
                        self.element(p.form, format!("((const volatile {}*){})[{}]", stored(p.form)?, wrap(p.text.clone()), of(i)?))
                    }
                    Sig::Float(_) | Sig::Single(_) => {
                        let spelt = match crate::expr::cuda_unary(f).or_else(|| crate::expr::cuda_module(f)) {
                            Some(c) => c.to_string(),
                            None => format!("{f}f"),
                        };
                        let single = crate::expr::cuda_module(f).is_none() && wide;
                        format!("{}({})", if single { spelt.strip_suffix('f').unwrap_or(&spelt) } else { &spelt }, a.join(", "))
                    }
                }
            }
        })
    }

    fn ix(&self, i: &Ix) -> Result<String, String> {
        match i {
            Ix::Value(e) => self.ex(e),
            Ix::Lit(v) => Ok(v.to_string()),
            i => Err(format!("index {i} has no typed form")),
        }
    }

    fn declare(&mut self, n: &str, ty: Ty) -> String {
        let text = local(n);
        self.regs.insert(n.to_string(), (ty, text.clone()));
        text
    }

    fn reg(&self, n: &str) -> Result<(Ty, String), String> {
        self.regs.get(n).cloned().ok_or_else(|| format!("{n} is not set"))
    }

    fn place(&self, a: &Access) -> Result<(Pointer, String), String> {
        let p = self.bufs.get(&a.buf).cloned().ok_or_else(|| format!("{} is not a buffer", a.buf))?;
        let i = a.index().ok_or_else(|| format!("access {a} has no typed index"))?;
        Ok((p, self.ex(i)?))
    }

    fn only(&self, by: By) -> String {
        let lanes = self.k.grid.lanes;
        match by {
            By::All => String::new(),
            By::Thread0 => "if (threadIdx.x == 0) ".into(),
            By::Lane0 => format!("if ((threadIdx.x & {}) == 0) ", lanes - 1),
            By::Warp0 => format!("if (threadIdx.x < {lanes}) "),
        }
    }

    fn join(op: ReduceOp, ty: Ty, a: &str, b: &str) -> String {
        let f = |f: &str| match ty {
            Ty::F32 => format!("f{f}f({a}, {b})"),
            Ty::F64 => format!("f{f}({a}, {b})"),
            _ => format!("{f}({a}, {b})"),
        };
        match op {
            ReduceOp::Sum => format!("{a} + {b}"),
            ReduceOp::Max => f("max"),
            ReduceOp::Min => f("min"),
        }
    }

    fn scratch(&mut self, tag: &str, ty: Ty) -> String {
        let n = format!("kir_{tag}_{}", ty.word());
        self.scratch.insert(n.clone(), format!("__shared__ {} {n}[{}];", ty.c(), self.k.grid.warps));
        n
    }

    fn settle(&mut self) {
        if self.used || self.loops > 0 {
            self.line("__syncthreads();");
        }
        self.used = true;
    }

    fn warp_join(&mut self, op: ReduceOp, ty: Ty, v: &str) {
        let half = self.k.grid.lanes / 2;
        let j = Self::join(op, ty, v, &format!("__shfl_xor_sync(0xffffffff, {v}, o)"));
        self.line(format!("for (int o = {half}; o > 0; o >>= 1) {v} = {j};"));
    }

    fn first_lane(&self) -> String {
        self.only(By::Lane0).trim_end().to_string()
    }

    fn reduce(&mut self, dst: &Access, value: &str, scope: Scope, op: ReduceOp) -> Result<(), String> {
        let (ty, v) = self.reg(value)?;
        let start = self.ex(&op.start(ty))?;
        let (warp, warps) = (self.builtin("warp").expect("known"), self.k.grid.warps);
        self.warp_join(op, ty, &v);
        if scope == Scope::Grid {
            return Err("a grid reduction ends in an atomic".into());
        }
        let many = scope == Scope::Block && self.k.grid.warps > 1;
        if let Some(at) = dst.index() {
            if many {
                let s = self.scratch("part", ty);
                self.settle();
                self.line(format!("{} {s}[{warp}] = {v};", self.first_lane()));
                self.line("__syncthreads();");
                self.begin(format!("if (threadIdx.x < {})", self.k.grid.lanes));
                self.line(format!("{v} = (int)threadIdx.x < {warps} ? {s}[threadIdx.x] : {start};"));
                self.warp_join(op, ty, &v);
                self.end();
            }
            let (p, i) = (self.bufs.get(&dst.buf).cloned().ok_or_else(|| format!("{} is not a buffer", dst.buf))?, self.ex(at)?);
            let text = self.encoded(p.form, v)?;
            self.line(format!("if (threadIdx.x == 0) {} = {text};", Self::spot(&p, &i)));
            return Ok(());
        }
        let r = self.declare(&dst.buf, ty);
        if !many {
            self.line(format!("{} {r} = {v};", ty.c()));
            return Ok(());
        }
        let s = self.scratch("part", ty);
        self.settle();
        self.line(format!("{} {s}[{warp}] = {v};", self.first_lane()));
        self.line("__syncthreads();");
        self.line(format!("{} {r} = {start};", ty.c()));
        self.line(format!("for (int w = 0; w < {warps}; w++) {r} = {};", Self::join(op, ty, &r, &format!("{s}[w]"))));
        Ok(())
    }

    fn arg(&mut self, value: &str, index: &str, scope: Scope, op: ReduceOp) -> Result<(), String> {
        let ((ty, v), (ity, i)) = (self.reg(value)?, self.reg(index)?);
        let (warp, warps) = (self.builtin("warp").expect("known"), self.k.grid.warps);
        let better = if op == ReduceOp::Min { "<" } else { ">" };
        let take = format!("if (ov {better} {v} || (ov == {v} && oi < {i})) {{ {v} = ov; {i} = oi; }}");
        self.begin(format!("for (int o = {}; o > 0; o >>= 1)", self.k.grid.lanes / 2));
        self.line(format!("{} ov = __shfl_xor_sync(0xffffffff, {v}, o);", ty.c()));
        self.line(format!("{} oi = __shfl_xor_sync(0xffffffff, {i}, o);", ity.c()));
        self.line(&take);
        self.end();
        if scope == Scope::Block && self.k.grid.warps > 1 {
            let (sv, si) = (self.scratch("part", ty), self.scratch("index", ity));
            self.settle();
            self.line(format!("{} {{ {sv}[{warp}] = {v}; {si}[{warp}] = {i}; }}", self.first_lane()));
            self.line("__syncthreads();");
            self.begin(format!("for (int w = 0; w < {warps}; w++)"));
            self.line(format!("{} ov = {sv}[w];", ty.c()));
            self.line(format!("{} oi = {si}[w];", ity.c()));
            self.line(&take);
            self.end();
        }
        Ok(())
    }

    fn scan(&mut self, var: &str, total: &str, scope: Scope, op: ReduceOp) -> Result<(), String> {
        let (ty, v) = self.reg(var)?;
        let (lanes, start) = (self.k.grid.lanes, self.ex(&op.start(ty))?);
        let (warp, warps) = (self.builtin("warp").expect("known"), self.k.grid.warps);
        self.begin(format!("for (int o = 1; o < {lanes}; o <<= 1)"));
        self.line(format!("{} below = __shfl_up_sync(0xffffffff, {v}, o);", ty.c()));
        self.line(format!("if ((int)(threadIdx.x & {}) >= o) {v} = {};", lanes - 1, Self::join(op, ty, "below", &v)));
        self.end();
        let t = self.declare(total, ty);
        self.line(format!("{} {t} = __shfl_sync(0xffffffff, {v}, {});", ty.c(), lanes - 1));
        if scope == Scope::Block && self.k.grid.warps > 1 {
            let s = self.scratch("part", ty);
            self.settle();
            self.line(format!("{} {s}[{warp}] = {t};", self.first_lane()));
            self.line("__syncthreads();");
            self.line(format!("{t} = {start};"));
            self.begin(format!("for (int w = 0; w < {warps}; w++)"));
            self.line(format!("if (w == {warp}) {v} = {};", Self::join(op, ty, &t, &v)));
            self.line(format!("{t} = {};", Self::join(op, ty, &t, &format!("{s}[w]"))));
            self.end();
        }
        Ok(())
    }

    fn words(bits: u64) -> Result<(&'static str, &'static [&'static str]), String> {
        Ok(match bits {
            32 => ("unsigned", &[""]),
            64 => ("uint2", &[".x", ".y"]),
            128 => ("uint4", &[".x", ".y", ".z", ".w"]),
            b => return Err(format!("no single access moves {b} bits")),
        })
    }

    fn load_wide(&mut self, dst: &str, src: &Access, via: Via) -> Result<(), String> {
        let (p, i) = self.place(src)?;
        let bits = p.form.bits();
        let (ty, parts) = Self::words(bits * u64::from(src.width))?;
        self.fresh += 1;
        let w = format!("w{}", self.fresh);
        let at = format!("({} + {})", p.text, wrap(i));
        let read = match via {
            Via::Stream => format!("kir_stream{at}"),
            _ => format!("*(const {ty}*){at}"),
        };
        self.line(format!("{ty} {w} = {read};"));
        let elem = value::elem(p.form)?;
        for k in 0..src.width {
            let (word, shift) = (u64::from(k) * bits / 32, u64::from(k) * bits % 32);
            let word = format!("{w}{}", parts[word as usize]);
            let raw = if shift == 0 { word } else { format!("({word} >> {shift})") };
            let text = match p.form {
                Form::F32 => format!("__uint_as_float({raw})"),
                Form::Bf16 if shift == 16 => format!("__uint_as_float({} & 0xffff0000u)", raw.trim_start_matches('(').split(' ').next().unwrap_or_default()),
                _ if bits == 32 => format!("({}){raw}", stored(p.form)?),
                f => self.element(f, format!("({}){raw}", stored(f)?)),
            };
            self.line(format!("{} {}_{k} = {text};", elem.c(), local(dst)));
        }
        self.regs.insert(dst.to_string(), (elem, String::new()));
        Ok(())
    }

    fn store_wide(&mut self, dst: &Access, value: &str, by: By) -> Result<(), String> {
        let (p, i) = self.place(dst)?;
        let bits = p.form.bits();
        let (ty, parts) = Self::words(bits * u64::from(dst.width))?;
        let per = (32 / bits) as usize;
        let mut words = Vec::new();
        for w in 0..parts.len() {
            let mut terms = Vec::new();
            for j in 0..per {
                let v = format!("{}_{}", local(value), w * per + j);
                let raw = match p.form {
                    Form::F32 => format!("__float_as_uint({v})"),
                    Form::Bf16 => format!("kir_to_bf16({v})"),
                    Form::F16 => format!("kir_to_f16({v})"),
                    _ if bits == 32 => format!("(unsigned){v}"),
                    _ => format!("((unsigned){v} & 0xffu)"),
                };
                terms.push(if j == 0 { raw } else { format!("({raw} << {})", j as u64 * bits) });
            }
            words.push(terms.join(" | "));
        }
        let text = if parts.len() == 1 { words.remove(0) } else { format!("make_{ty}({})", words.join(", ")) };
        self.line(format!("{}*({ty}*)({} + {}) = {text};", self.only(by), p.text, wrap(i)));
        Ok(())
    }

    fn block(&mut self, stages: &[Stage]) -> Result<(), String> {
        let (regs, bufs) = (self.regs.clone(), self.bufs.clone());
        stages.iter().try_for_each(|s| self.stage(s))?;
        (self.regs, self.bufs) = (regs, bufs);
        Ok(())
    }

    fn stage(&mut self, s: &Stage) -> Result<(), String> {
        match s {
            Stage::Bind { var, ty, value } => {
                let v = self.ex(value)?;
                let n = self.declare(var, *ty);
                self.line(format!("{} {n} = {v};", ty.c()));
            }
            Stage::Set { var, value } => {
                let (n, v) = (self.reg(var)?.1, self.ex(value)?);
                self.line(format!("{n} = {v};"));
            }
            Stage::View { name, at } => {
                let p = self.pointer(at)?;
                let n = local(name);
                self.line(format!("{}{}* {n} = {};", if p.write { "" } else { "const " }, stored(p.form)?, p.text));
                self.bufs.insert(name.clone(), Pointer { text: n, ..p });
            }
            Stage::Loop { var, start, end, step, body, schedule, .. } => {
                let Ix::Value(from) = start else { return Err(format!("loop {var} has no typed start")) };
                let ty = value::ty(from, self)?;
                let (a, b, c) = (self.ix(start)?, self.ix(end)?, self.ix(step)?);
                let c = if ty == Ty::I32 && *schedule != Schedule::Serial { format!("(unsigned){}", wrap(c)) } else { c };
                let held = self.regs.clone();
                let n = self.declare(var, ty);
                self.begin(format!("for ({} {n} = {a}; {n} < {b}; {n} += {c})", ty.c()));
                self.loops += 1;
                self.block(body)?;
                self.loops -= 1;
                self.end();
                self.regs = held;
            }
            Stage::While { cond, body } => {
                self.begin(format!("while ({})", self.ex(cond)?));
                self.loops += 1;
                self.block(body)?;
                self.loops -= 1;
                self.end();
            }
            Stage::If { cond, then, other } => {
                self.begin(format!("if ({})", self.ex(cond)?));
                self.block(then)?;
                if !other.is_empty() {
                    self.depth -= 1;
                    self.begin("} else".into());
                    self.block(other)?;
                }
                self.end();
            }
            Stage::Load { dst, src, via } => self.load_wide(dst, src, *via)?,
            Stage::Pack { dst, parts } => {
                let mut ty = Ty::F32;
                for (k, p) in parts.iter().enumerate() {
                    ty = value::ty(p, self)?;
                    self.line(format!("{} {}_{k} = {};", ty.c(), local(dst), self.ex(p)?));
                }
                self.regs.insert(dst.clone(), (ty, String::new()));
            }
            Stage::Store { dst, value, by, .. } if dst.width > 1 => self.store_wide(dst, value, *by)?,
            Stage::Store { dst, value, by, .. } => {
                let (p, i) = self.place(dst)?;
                let v = self.encoded(p.form, self.reg(value)?.1)?;
                self.line(format!("{}{} = {v};", self.only(*by), Self::spot(&p, &i)));
            }
            Stage::Atomic { old, dst, value, op, by } => {
                let (p, i) = self.place(dst)?;
                let f = match op {
                    ReduceOp::Sum => "atomicAdd",
                    ReduceOp::Max => "atomicMax",
                    ReduceOp::Min => "atomicMin",
                };
                let call = format!("{f}(&{}, {});", Self::spot(&p, &i), self.ex(value)?);
                match old {
                    Some(o) => {
                        let ty = value::elem(p.form)?;
                        let n = self.declare(o, ty);
                        self.line(format!("{} {n} = {call}", ty.c()));
                    }
                    None => self.line(format!("{}{call}", self.only(*by))),
                }
            }
            Stage::Barrier { .. } => self.line("__syncthreads();"),
            Stage::Reduce { dst, value, scope, op } => self.reduce(dst, &value.buf, *scope, *op)?,
            Stage::Arg { value, index, scope, op } => self.arg(value, index, *scope, *op)?,
            Stage::Scan { var, total, scope, op } => self.scan(var, total, *scope, *op)?,
            Stage::Call { dst, f, args } => {
                let g = self.k.functions.iter().find(|g| g.name == *f).ok_or_else(|| format!("there is no function {f}"))?;
                let mut given = Vec::new();
                for (a, (b, _)) in args.iter().zip(&g.params) {
                    given.push(if b.space == Space::Scalar { self.ex(a)? } else { self.pointer(a)?.text });
                }
                if let [(n, ty)] = dst.as_slice() {
                    let n = self.declare(n, *ty);
                    self.line(format!("{} {n} = f_{f}({});", ty.c(), given.join(", ")));
                    return Ok(());
                }
                for (n, ty) in dst {
                    let n = self.declare(n, *ty);
                    self.line(format!("{} {n};", ty.c()));
                    given.push(n);
                }
                self.line(format!("f_{f}({});", given.join(", ")));
            }
            Stage::Return { values } if values.len() == 1 => {
                let v = self.ex(&values[0])?;
                self.line(format!("return {v};"));
            }
            Stage::Return { values } => {
                for (k, v) in values.iter().enumerate() {
                    let v = self.ex(v)?;
                    self.line(format!("r{k} = {v};"));
                }
            }
            s => return Err(format!("{s:?} has no general CUDA form")),
        }
        Ok(())
    }

    fn param(&mut self, b: &Buffer, write: bool) -> Result<String, String> {
        let (n, ty) = (format!("p_{}", b.name), stored(b.form)?);
        if b.space == Space::Scalar {
            self.regs.insert(b.name.clone(), (value::elem(b.form)?, self.element(b.form, n.clone())));
            return Ok(format!("{ty} {n}"));
        }
        self.bufs.insert(b.name.clone(), Pointer { text: n.clone(), form: b.form, write, cells: false });
        Ok(format!("{}{ty}* {n}", if write { "" } else { "const " }))
    }

    fn arrays(&mut self, list: &[&Buffer], body: &[Stage]) -> Result<String, String> {
        let mut out = String::new();
        for b in list {
            let (n, ty) = (local(&b.name), stored(b.form)?);
            let cells = b.inside.is_none() && constant_places(body, &b.name);
            if b.inside.is_some() {
                out += &format!("    extern __shared__ {ty} {n}[];\n");
            } else if cells {
                (0..b.dims[0]).for_each(|k| out += &format!("    __shared__ {ty} {};\n", Self::cell(&n, &k.to_string())));
            } else {
                out += &format!("    __shared__ {ty} {n}[{}];\n", b.dims[0]);
            }
            self.bufs.insert(b.name.clone(), Pointer { text: n, form: b.form, write: true, cells });
        }
        Ok(out)
    }

    fn finish(self, head: String, arrays: String) -> String {
        let scratch: String = self.scratch.values().map(|l| format!("    {l}\n")).collect();
        format!("{head} {{\n{arrays}{scratch}{}}}\n", self.out)
    }
}

fn constant_places(body: &[Stage], buf: &str) -> bool {
    fn clean(e: &Ex, buf: &str) -> bool {
        match e {
            Ex::Index(b, i) => clean(i, buf) && (b != buf || matches!(**i, Ex::Int(_))),
            Ex::Neg(a) => clean(a, buf),
            Ex::Bin(_, a, b) => clean(a, buf) && clean(b, buf),
            Ex::Call(f, args) => args.iter().all(|a| clean(a, buf) && !(f == "fresh" && matches!(a, Ex::Index(b, _) if b == buf))),
            _ => true,
        }
    }
    fn points(e: &Ex, buf: &str) -> bool {
        match e {
            Ex::Index(b, _) => b == buf,
            Ex::Call(_, args) => args.iter().any(|a| points(a, buf)),
            _ => false,
        }
    }
    !Stage::any(body, &|s| {
        let bad = match s {
            Stage::View { at, .. } => points(at, buf),
            Stage::Call { args, .. } => args.iter().any(|a| points(a, buf)),
            Stage::Store { dst, .. } | Stage::Atomic { dst, .. } | Stage::Reduce { dst, .. } => dst.buf == buf && (dst.width > 1 || !matches!(dst.index(), Some(Ex::Int(_)))),
            Stage::Load { src, .. } => src.buf == buf,
            _ => false,
        };
        bad || !s.exprs().into_iter().all(|e| clean(e, buf))
    })
}

fn once(name: &str, text: &str) -> String {
    format!("#ifndef KIR_HAS_{name}\n#define KIR_HAS_{name}\n{text}#endif\n")
}

fn function(k: &Kernel, f: &Function) -> Result<String, String> {
    let mut p = Printer::new(k);
    p.used = true;
    let mut sig: Vec<String> = f.params.iter().map(|(b, w)| p.param(b, *w)).collect::<Result<_, _>>()?;
    let gives = match f.returns.as_slice() {
        [one] => one.c(),
        many => {
            sig.extend(many.iter().enumerate().map(|(i, t)| format!("{}& r{i}", t.c())));
            "void"
        }
    };
    let arrays = p.arrays(&f.shared.iter().collect::<Vec<_>>(), &f.body)?;
    p.block(&f.body)?;
    let inline = if f.whole_block { "" } else { "__forceinline__ " };
    Ok(p.finish(format!("__device__ {inline}{gives} f_{}({})", f.name, sig.join(", ")), arrays))
}

pub fn emit(k: &Kernel, writes: &dyn Fn(&str) -> bool) -> Result<String, String> {
    let (mut p, mut sig, mut shared) = (Printer::new(k), Vec::new(), Vec::new());
    for b in &k.buffers {
        match b.space {
            Space::Global | Space::Scalar => sig.push(p.param(b, writes(&b.name))?),
            _ => shared.push(b),
        }
    }
    let arrays = p.arrays(&shared, &k.body)?;
    p.block(&k.body)?;
    Ok(p.finish(format!("extern \"C\" __global__ void __launch_bounds__({}) {}({})", k.grid.threads(), k.name, sig.join(", ")), arrays))
}

pub fn emit_functions(kernels: &[&Kernel]) -> Result<String, String> {
    let mut seen: Vec<(&str, String)> = Vec::new();
    for k in kernels {
        for f in &k.functions {
            let text = function(k, f)?;
            match seen.iter().find(|s| s.0 == f.name) {
                Some(s) if s.1 != text => return Err(format!("{}: this module already holds another {}", k.name, f.name)),
                Some(_) => {}
                None => seen.push((&f.name, text)),
            }
        }
    }
    Ok(seen.iter().map(|(n, t)| once(n, t)).collect())
}

pub fn helpers(text: &str) -> String {
    HELPERS.iter().filter(|(n, _)| text.contains(&format!("{n}("))).map(|(n, t)| once(n, t)).collect()
}
