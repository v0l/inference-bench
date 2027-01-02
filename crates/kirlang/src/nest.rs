use crate::Diagnostic;
use crate::ast::{Access, Expr, Item, Kernel, Mode, Name, Reduce, Rhs, Span, SymTy, Type};

type Axes = Vec<(Name, Expr)>;
type AxisText = Vec<(String, String)>;
type ReadText = (String, Vec<String>, AxisText);
type FoldText = (Reduce, AxisText, String);

#[derive(Default)]
struct Nester {
    errors: Vec<Diagnostic>,
    reads: Vec<ReadText>,
    folds: Vec<FoldText>,
    dims: Vec<(String, usize)>,
    inputs: Vec<(String, Option<usize>)>,
    output: String,
    symbols: Vec<String>,
    outer: Vec<String>,
}

fn slot<T: PartialEq>(list: &mut Vec<T>, item: T) -> usize {
    list.iter().position(|x| *x == item).unwrap_or_else(|| {
        list.push(item);
        list.len() - 1
    })
}

fn named(text: String, span: Span) -> Expr {
    Expr::Name(Name { text, span })
}

pub(crate) fn inline_calls(e: &Expr, k: &Kernel) -> Result<Expr, Diagnostic> {
    inline(e, &[], k, 0, None)
}

fn inline(e: &Expr, lets: &[(String, Expr)], k: &Kernel, depth: usize, call: Option<Span>) -> Result<Expr, Diagnostic> {
    if depth > 32 {
        return Err(Diagnostic::new(e.span(), "this function calls itself"));
    }
    let of = |e: &Expr| inline(e, lets, k, depth, call);
    let on = |s: &Span| call.unwrap_or(*s);
    let moved = |n: &Name| Name { text: n.text.clone(), span: on(&n.span) };
    Ok(match e {
        Expr::Num(t, s) => Expr::Num(t.clone(), on(s)),
        Expr::Name(n) => lets.iter().rev().find(|l| l.0 == n.text).map_or_else(|| Expr::Name(moved(n)), |l| l.1.clone()),
        Expr::Neg(a, s) => Expr::Neg(Box::new(of(a)?), on(s)),
        Expr::Bin(op, a, b, s) => Expr::Bin(*op, Box::new(of(a)?), Box::new(of(b)?), on(s)),
        Expr::Index(a) => Expr::Index(Box::new(Access { buf: moved(&a.buf), index: of(&a.index)?, more: a.more.iter().map(of).collect::<Result<_, _>>()? })),
        Expr::Fold(op, axes, body, s) => {
            let axes = axes.iter().map(|(n, e)| Ok((moved(n), of(e)?))).collect::<Result<Axes, Diagnostic>>()?;
            Expr::Fold(*op, axes, Box::new(of(body)?), on(s))
        }
        Expr::Spread(f) => {
            let mut failed = None;
            let out = f.map(&mut |e| match of(e) {
                Ok(x) => *e = x,
                Err(d) => failed = failed.take().or(Some(d)),
            });
            failed.map_or(Ok(Expr::Spread(Box::new(out))), Err)?
        }
        Expr::Call(name, args) => {
            let name = &moved(name);
            let args: Vec<Expr> = args.iter().map(of).collect::<Result<_, _>>()?;
            if k.act.as_ref().is_some_and(|a| a.text == name.text)
                && let [one] = args.as_slice()
            {
                return Ok(one.clone());
            }
            let Some(f) = k.functions.iter().find(|f| f.name.text == name.text) else { return Ok(Expr::Call(name.clone(), args)) };
            if f.args.len() != args.len() {
                return Err(Diagnostic::new(name.span, format!("{} takes {} arguments, not {}", name.text, f.args.len(), args.len())));
            }
            let bound: Vec<(String, Expr)> = f.args.iter().map(|a| a.text.clone()).zip(args).collect();
            let body = inline(&f.body, &[], k, depth + 1, Some(name.span))?;
            inline(&body, &bound, k, depth + 1, None)?
        }
    })
}

pub fn expand(k: &Kernel) -> Result<Kernel, Diagnostic> {
    let mut calls = k.clone();
    calls.functions.retain(|f| k.act.as_ref().is_none_or(|a| a.text != f.name.text));
    calls.act = None;
    let mut out = k.clone();
    for item in &mut out.items {
        expand_item(item, &calls)?;
    }
    Ok(out)
}

fn expand_item(item: &mut Item, k: &Kernel) -> Result<(), Diagnostic> {
    let of = |e: &mut Expr| -> Result<(), Diagnostic> {
        *e = inline(e, &[], k, 0, None)?;
        Ok(())
    };
    match item {
        Item::Let { rhs: Rhs::Expr(e) | Rhs::Series(_, e, _) | Rhs::Reduce(_, e, _), .. } => of(e),
        Item::Store { dst, value } => {
            of(&mut dst.index)?;
            dst.more.iter_mut().try_for_each(of)?;
            of(value)
        }
        Item::Scan { first, args, .. } => {
            first.iter_mut().try_for_each(of)?;
            args.iter_mut().try_for_each(|a| of(&mut a.1))
        }
        Item::Guard { when, item } => {
            of(when)?;
            expand_item(item, k)
        }
        Item::Require { cond } => of(cond),
        _ => Ok(()),
    }
}

impl Nester {
    fn bad(&mut self, span: Span, text: String) -> Expr {
        let d = Diagnostic::new(span, text);
        if !self.errors.contains(&d) {
            self.errors.push(d);
        }
        Expr::Num("0".into(), span)
    }

    fn name(&mut self, n: &Name, inner: &[String]) -> Expr {
        if self.outer.contains(&n.text) || inner.contains(&n.text) || self.symbols.contains(&n.text) {
            return Expr::Name(n.clone());
        }
        self.bad(n.span, format!("{} is not an axis, a let or a symbol; a model value needs `symbol {}: i32;`", n.text, n.text))
    }

    fn dim(&mut self, name: &Name, args: &[Expr]) -> Expr {
        if let [Expr::Name(buf), Expr::Num(d, _)] = args
            && let Ok(d) = d.parse::<usize>()
        {
            if !self.inputs.iter().any(|i| i.0 == buf.text) {
                return self.bad(buf.span, format!("{} is not a read param", buf.text));
            }
            return named(format!("dim{}", slot(&mut self.dims, (buf.text.clone(), d))), name.span);
        }
        self.bad(name.span, "dim takes a read param and an axis number".into())
    }

    fn rank(&mut self, a: &Access) {
        let n = a.more.len() + 1;
        let known = self.inputs.iter_mut().find(|i| i.0 == a.buf.text).map(|i| *i.1.get_or_insert(n));
        match known {
            None if a.buf.text == self.output => _ = self.bad(a.buf.span, format!("{} is the write param, a nest cannot read it", a.buf.text)),
            None => _ = self.bad(a.buf.span, format!("{} is not a read param", a.buf.text)),
            Some(k) if k != n => _ = self.bad(a.buf.span, format!("{} is read with {n} indices here and {k} before", a.buf.text)),
            _ => {}
        }
    }

    fn index(&mut self, e: &Expr, inner: &[String]) -> Expr {
        match e {
            Expr::Num(t, s) if t.parse::<i64>().is_err() => self.bad(*s, format!("an index is a whole number, not {t}")),
            Expr::Num(..) => e.clone(),
            Expr::Name(n) => self.name(n, inner),
            Expr::Neg(a, s) => Expr::Neg(Box::new(self.index(a, inner)), *s),
            Expr::Bin(op, a, b, s) => Expr::Bin(*op, Box::new(self.index(a, inner)), Box::new(self.index(b, inner)), *s),
            Expr::Index(a) => {
                self.rank(a);
                if !a.more.is_empty() {
                    return self.bad(a.buf.span, format!("{} gives an index, so it has one axis", a.buf.text));
                }
                Expr::Index(Box::new(Access { buf: a.buf.clone(), index: self.index(&a.index, inner), more: Vec::new() }))
            }
            Expr::Call(n, args) if n.text == "dim" => self.dim(n, args),
            Expr::Call(n, args) if matches!((n.text.as_str(), args.len()), ("min" | "max", 2) | ("select", 3)) => Expr::Call(n.clone(), args.iter().map(|a| self.index(a, inner)).collect()),
            Expr::Call(n, _) => self.bad(n.span, format!("{} does not give an index; min, max and select do", n.text)),
            Expr::Fold(_, _, _, s) => self.bad(*s, "an index holds no sum or max over axes".into()),
            Expr::Spread(f) => self.bad(f.span, "an index holds no fold".into()),
        }
    }

    fn axes(&mut self, axes: &Axes, outer: bool) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        for (n, extent) in axes {
            if out.iter().any(|o| o.0 == n.text) || (!outer && self.outer.contains(&n.text)) || n.text == "width" || self.symbols.contains(&n.text) {
                self.bad(n.span, format!("axis {} is defined twice", n.text));
            }
            let hidden = std::mem::take(&mut self.outer);
            let extent = self.index(extent, &[]).to_string();
            self.outer = hidden;
            out.push((n.text.clone(), extent));
        }
        out
    }

    fn value(&mut self, e: &Expr, under: Option<&Vec<(String, String)>>) -> Expr {
        let inner: Vec<String> = under.into_iter().flatten().map(|a| a.0.clone()).collect();
        match e {
            Expr::Num(..) => e.clone(),
            Expr::Name(n) => self.name(n, &inner),
            Expr::Neg(a, s) => Expr::Neg(Box::new(self.value(a, under)), *s),
            Expr::Bin(op, a, b, s) => Expr::Bin(*op, Box::new(self.value(a, under)), Box::new(self.value(b, under)), *s),
            Expr::Index(a) => {
                self.rank(a);
                let at = std::iter::once(&a.index).chain(&a.more).map(|i| self.index(i, &inner).to_string()).collect();
                named(format!("rd{}", slot(&mut self.reads, (a.buf.text.clone(), at, under.cloned().unwrap_or_default()))), a.buf.span)
            }
            Expr::Call(n, args) if n.text == "dim" => self.dim(n, args),
            Expr::Call(n, args) => {
                let probe = format!("{}({})", n.text, vec!["a"; args.len()].join(", "));
                if let Err(e) = kir::expr::Expr::parse(&probe) {
                    return self.bad(n.span, e);
                }
                Expr::Call(n.clone(), args.iter().map(|a| self.value(a, under)).collect())
            }
            Expr::Fold(_, _, _, s) if under.is_some() => self.bad(*s, "a sum or max over axes inside another one".into()),
            Expr::Spread(f) => self.bad(f.span, "a nest spreads its own axes".into()),
            Expr::Fold(op, axes, body, s) => {
                let axes = self.axes(axes, false);
                let body = self.value(body, Some(&axes)).to_string();
                named(format!("sm{}", slot(&mut self.folds, (*op, axes, body))), *s)
            }
        }
    }
}

fn pairs(list: &[(String, String)]) -> String {
    format!("[{}]", list.iter().map(|(a, b)| format!("[{a:?}, {b:?}]")).collect::<Vec<_>>().join(", "))
}

pub fn toml(k: &Kernel) -> Result<String, Vec<Diagnostic>> {
    let mut n = Nester::default();
    let (mut ints, mut floats, mut params) = (Vec::new(), Vec::new(), String::new());
    for item in &k.items {
        match item {
            Item::Param { name, ty, role, mode } => {
                if *ty != Type::F32 {
                    n.bad(name.span, format!("{} is {ty}; a nest reads and writes f32", name.text));
                }
                if n.output == name.text || n.inputs.iter().any(|i| i.0 == name.text) {
                    n.bad(name.span, format!("param {} is defined twice", name.text));
                }
                match mode {
                    Mode::Read => n.inputs.push((name.text.clone(), None)),
                    Mode::Write if n.output.is_empty() => n.output = name.text.clone(),
                    Mode::Write => _ = n.bad(name.span, "a nest writes one param".into()),
                }
                params += &format!("\n[[param]]\nname = {:?}\nrole = {:?}\naccess = {:?}\n", name.text, role.word(), mode.word());
            }
            Item::Symbol { name, ty, table: false, .. } => {
                match ty {
                    SymTy::F32 => floats.push(name.text.clone()),
                    _ => ints.push(name.text.clone()),
                }
                n.symbols.push(name.text.clone());
            }
            _ => {}
        }
    }
    let axes = n.axes(&k.axes, true);
    n.outer = axes.iter().map(|a| a.0.clone()).collect();
    let mut lets: Vec<(String, Expr)> = Vec::new();
    let mut made = None;
    for item in &k.items {
        let whole = |n: &mut Nester, e: &Expr, lets: &[(String, Expr)]| {
            inline(e, lets, k, 0, None).unwrap_or_else(|d| {
                n.errors.push(d);
                Expr::Num("0".into(), e.span())
            })
        };
        match item {
            Item::Param { .. } | Item::Symbol { table: false, .. } => {}
            Item::Let { name, rhs: Rhs::Expr(e), .. } => {
                if n.outer.contains(&name.text) || n.symbols.contains(&name.text) || lets.iter().any(|l| l.0 == name.text) {
                    n.bad(name.span, format!("{} is defined twice", name.text));
                }
                let e = whole(&mut n, e, &lets);
                let kept = (n.reads.len(), n.folds.len());
                n.value(&e, None);
                n.reads.truncate(kept.0);
                n.folds.truncate(kept.1);
                lets.push((name.text.clone(), e));
            }
            Item::Store { dst, value } if made.is_none() => {
                if dst.buf.text != n.output {
                    n.bad(dst.buf.span, format!("{} is not the write param", dst.buf.text));
                }
                let at: Vec<String> = std::iter::once(&dst.index).chain(&dst.more).map(|i| n.index(i, &[]).to_string()).collect();
                let value = whole(&mut n, value, &lets);
                made = Some((at, n.value(&value, None).to_string()));
            }
            Item::Store { dst, .. } => _ = n.bad(dst.buf.span, "a nest stores once".into()),
            _ => _ = n.bad(k.span, "a nest kernel holds param, symbol, let and one store".into()),
        }
    }
    let Some((at, value)) = made else {
        n.bad(k.span, format!("kernel {:?} stores nothing", k.name.text));
        return Err(n.errors);
    };
    if !n.errors.is_empty() {
        return Err(n.errors);
    }
    let mut out = format!("kind = \"kir-kernel\"\nfamily = \"nest\"\nname = {:?}\nthreads = {}\n{params}\n[nest]\n", k.name.text, k.threads.text());
    out += &format!("axes = {}\nout = {{ buf = {:?}, at = {at:?} }}\nvalue = {value:?}\nints = {ints:?}\nfloats = {floats:?}\n", pairs(&axes), n.output);
    out += &format!("dims = [{}]\n", n.dims.iter().map(|(b, d)| format!("[{b:?}, {d}]")).collect::<Vec<_>>().join(", "));
    for (buf, at, under) in &n.reads {
        out += &format!("\n[[nest.read]]\nbuf = {buf:?}\nat = {at:?}\nunder = {}\n", pairs(under));
    }
    for (op, axes, value) in &n.folds {
        let op = if *op == Reduce::Sum { "sum" } else { "max" };
        out += &format!("\n[[nest.fold]]\nop = {op:?}\naxes = {}\nvalue = {value:?}\n", pairs(axes));
    }
    Ok(out)
}
