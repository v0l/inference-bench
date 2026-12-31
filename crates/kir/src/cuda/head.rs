use crate::stmt::{Env, Ex, Head, KvStore, Stmt, SymTy, Ty};
use crate::{Access, Param, Role, Scalar};
use std::fmt::Write as _;

fn float_text(t: &str) -> String {
    let t = if t.contains(['.', 'e', 'E']) { t.to_string() } else { format!("{t}.0") };
    format!("{t}f")
}

fn float_value(v: f64) -> String {
    format!("{v:e}f")
}

impl Env<'_> {
    pub(crate) fn c(&self, e: &Ex) -> Result<String, String> {
        let child = |x: &Ex, paren: bool| -> Result<String, String> {
            let s = self.c(x)?;
            Ok(if paren { format!("({s})") } else { s })
        };
        Ok(match e {
            Ex::Int(n) => n.to_string(),
            Ex::Float(t) => float_text(t),
            Ex::Name(n) => match self.symbols.get(n.as_str()) {
                Some(s) if !self.vars.contains_key(n) => match s.ty {
                    SymTy::I32 => format!("{}", s.values[0] as i64),
                    SymTy::F32 => float_value(s.values[0]),
                    SymTy::Bool => (s.values[0] != 0.0).to_string(),
                },
                _ => n.clone(),
            },
            Ex::Neg(a) => format!("-{}", child(a, a.prec() < 6)?),
            Ex::Bin(op, a, b) => format!("{} {} {}", child(a, a.prec() < op.prec())?, op.text(), child(b, b.prec() <= op.prec())?),
            Ex::Index(b, i) => format!("{}[{}]", self.table_name(b), self.c(i)?),
            Ex::Call(f, args) => {
                let a = |k: usize| self.c(&args[k]);
                let float = args.iter().any(|x| self.ty(x) == Ok(Ty::F32));
                match f.as_str() {
                    "sin" => format!("sinf({})", a(0)?),
                    "cos" => format!("cosf({})", a(0)?),
                    "rsqrt" => format!("rsqrtf({})", a(0)?),
                    "tanh" => format!("tanhf({})", a(0)?),
                    "abs" => format!("fabsf({})", a(0)?),
                    "pow" => format!("powf({}, {})", a(0)?, a(1)?),
                    "mod" => format!("({} % {})", child(&args[0], args[0].prec() < 5)?, child(&args[1], args[1].prec() <= 5)?),
                    "min" => format!("{}({}, {})", if float { "fminf" } else { "min" }, a(0)?, a(1)?),
                    "max" => format!("{}({}, {})", if float { "fmaxf" } else { "max" }, a(0)?, a(1)?),
                    "f32" => format!("(float)({})", a(0)?),
                    "size" => format!("(size_t)({})", a(0)?),
                    "not" => format!("!({})", a(0)?),
                    "len" => match &args[0] {
                        Ex::Name(t) => self.symbols[t.as_str()].values.len().to_string(),
                        _ => return Err("len takes a model table".into()),
                    },
                    "select" => format!("({} ? {} : {})", a(0)?, a(1)?, a(2)?),
                    other => return Err(format!("unknown function {other}")),
                }
            }
        })
    }

    fn table_name(&self, b: &str) -> String {
        match self.symbols.get(b) {
            Some(s) if s.table => format!("{}_tbl_{}", self.kname, s.name),
            _ => b.to_string(),
        }
    }
}

impl Head {
    pub fn emit_cuda(&self, name: &str, params: &[Param]) -> Result<String, String> {
        let mut tables = String::new();
        for s in self.symbols.iter().filter(|s| s.table) {
            let ty = match s.ty {
                SymTy::I32 => "int",
                SymTy::F32 => "float",
                SymTy::Bool => "bool",
            };
            let items: Vec<String> = s
                .emitted()
                .iter()
                .map(|v| match s.ty {
                    SymTy::I32 => (*v as i64).to_string(),
                    SymTy::F32 => float_value(*v),
                    SymTy::Bool => (*v != 0.0).to_string(),
                })
                .collect();
            let _ = writeln!(tables, "constexpr {ty} {name}_tbl_{}[] = {{ {} }};", s.name, items.join(", "));
        }
        self.render(name, params, &tables)
    }

    pub(crate) fn render(&self, name: &str, params: &[Param], tables: &str) -> Result<String, String> {
        let mut env = self.env(name, params);
        let mut o = String::new();
        let mut shared = String::new();
        let mut code = String::new();
        let at = |what: &str, r: Result<String, String>| r.map_err(|e| format!("{name}: {what}: {e}"));
        let need_bool = |env: &Env, e: &Ex, what: &str| -> Result<(), String> {
            if env.ty(e).map_err(|x| format!("{name}: {what}: {x}"))? == Ty::Bool { Ok(()) } else { Err(format!("{name}: {what} must be a condition")) }
        };
        for s in &self.stmts {
            match s {
                Stmt::Require { .. } => {}
                Stmt::Let { name: n, value, when } => {
                    let t = env.ty(value).map_err(|e| format!("{name}: let {n}: {e}"))?;
                    if env.vars.contains_key(n) || env.params.contains_key(n.as_str()) || env.symbols.contains_key(n.as_str()) || matches!(n.as_str(), "i" | "row" | "grp" | "true" | "false") {
                        return Err(format!("{name}: {n} is defined twice"));
                    }
                    match when {
                        None => {
                            let _ = writeln!(code, "    {} {n} = {};", t.c(), at(n, env.c(value))?);
                        }
                        Some(w) => {
                            need_bool(&env, w, "when")?;
                            let zero = match t {
                                Ty::F32 => "0.0f",
                                Ty::Bool => "false",
                                _ => "0",
                            };
                            let _ = writeln!(code, "    {} {n} = {zero};\n    if ({}) {n} = {};", t.c(), at(n, env.c(w))?, at(n, env.c(value))?);
                        }
                    }
                    env.vars.insert(n.clone(), t);
                }
                Stmt::Reduce { name: n, max, value, when } => {
                    if env.ty(value).map_err(|e| format!("{name}: let {n}: {e}"))? != Ty::F32 {
                        return Err(format!("{name}: reduce {n} needs a float"));
                    }
                    let call = format!("block_reduce<{max}>({}, scratch)", at(n, env.c(value))?);
                    match when {
                        None => {
                            let _ = writeln!(code, "    float {n} = {call};");
                        }
                        Some(w) => {
                            need_bool(&env, w, "when")?;
                            let _ = writeln!(code, "    float {n} = 0.0f;\n    if ({}) {n} = {call};", at(n, env.c(w))?);
                        }
                    }
                    env.vars.insert(n.clone(), Ty::F32);
                }
                Stmt::Exchange { name: n, src, from } => {
                    let t = *env.vars.get(src).ok_or_else(|| format!("{name}: at() source {src} is not a let"))?;
                    if t != Ty::F32 {
                        return Err(format!("{name}: at() exchanges floats"));
                    }
                    env.ty(from).map_err(|e| format!("{name}: let {n}: {e}"))?;
                    let _ = writeln!(shared, "    __shared__ float xch_{n}[{}];", self.block());
                    let _ = writeln!(code, "    xch_{n}[i] = {src};\n    __syncthreads();\n    float {n} = xch_{n}[{}];", at(n, env.c(from))?);
                    env.vars.insert(n.clone(), Ty::F32);
                }
                Stmt::Store { dst, index, value, when } => {
                    let p = *env.params.get(dst.as_str()).ok_or_else(|| format!("{name}: store to {dst}, which is not a param"))?;
                    if p.access != Access::Write || p.role == Role::Value {
                        return Err(format!("{name}: store to {dst}, which is not a write buffer"));
                    }
                    if p.ty != Scalar::F32 {
                        return Err(format!("{name}: store to {dst} needs a f32 buffer"));
                    }
                    env.ty(index).map_err(|e| format!("{name}: store {dst}: {e}"))?;
                    env.ty(value).map_err(|e| format!("{name}: store {dst}: {e}"))?;
                    let line = format!("{dst}[{}] = {};", at(dst, env.c(index))?, at(dst, env.c(value))?);
                    guard(&mut code, &env, when.as_ref(), &line, name)?;
                }
                Stmt::KvStore(k) => {
                    let KvStore { dst, table, base, layer, head, pos, value, scale, quant, planes, when } = &**k;
                    let p = *env.params.get(dst.as_str()).ok_or_else(|| format!("{name}: kv store to {dst}, which is not a param"))?;
                    if p.ty != Scalar::Bf16 || p.access != Access::Write {
                        return Err(format!("{name}: kv store to {dst} needs a bf16 write buffer"));
                    }
                    if env.params.get(table.as_str()).is_none_or(|t| t.ty != Scalar::I32 || t.role == Role::Value) {
                        return Err(format!("{name}: paged table {table} is not an i32 buffer"));
                    }
                    for (what, e) in [("base", base), ("layer", layer), ("head", head), ("pos", pos), ("value", value), ("scale", scale), ("planes", planes)] {
                        env.ty(e).map_err(|x| format!("{name}: kv store {what}: {x}"))?;
                    }
                    need_bool(&env, quant, "kv quant")?;
                    let c = |e: &Ex| at(dst, env.c(e));
                    let at_row = format!("{table} + {}, {}, {}, {}", c(base)?, c(layer)?, c(head)?, c(pos)?);
                    let (v, sc, q, pl) = (c(value)?, c(scale)?, c(quant)?, c(planes)?);
                    let w = self.width;
                    let line = format!(
                        "bf16_t* kv_dst = kv_row({dst}, {at_row});
        if ({q}) {{
            ((unsigned char*)kv_dst)[i] = (unsigned char)(f32x2_to_e4m3x2({v} / {sc}, 0.0f) & 0xffu);
            if (i == 0) *kv_scale_ptr({dst}, {at_row}) = {sc};
        }} else {{
            unsigned kv_hi, kv_lo;
            attn_split({v}, kv_hi, kv_lo);
            kv_dst[i] = (bf16_t)kv_hi;
            if ({pl} == 2) kv_dst[{w} + i] = (bf16_t)kv_lo;
        }}"
                    );
                    guard(&mut code, &env, when.as_ref(), &line, name)?;
                }
            }
        }
        let mut sig = crate::recur::signature(params);
        if sig.is_empty() {
            sig = "void".into();
        }
        o.push_str(tables);
        o.push_str(&format!("extern \"C\" __global__ void {name}({sig}) {{\n"));
        if self.has_sum() {
            o.push_str("    __shared__ float scratch[32];\n");
        }
        o.push_str(&shared);
        o.push_str("    int i = threadIdx.x;\n    int row = blockIdx.y;\n    int grp = blockIdx.x;\n");
        o.push_str(&code);
        o.push_str("}\n\n");
        Ok(o)
    }
}

fn guard(code: &mut String, env: &Env, when: Option<&Ex>, line: &str, name: &str) -> Result<(), String> {
    match when {
        None => {
            let _ = writeln!(code, "    {{\n        {line}\n    }}");
        }
        Some(w) => {
            if env.ty(w).map_err(|e| format!("{name}: when: {e}"))? != Ty::Bool {
                return Err(format!("{name}: when must be a condition"));
            }
            let _ = writeln!(code, "    if ({}) {{\n        {line}\n    }}", env.c(w).map_err(|e| format!("{name}: when: {e}"))?);
        }
    }
    Ok(())
}
