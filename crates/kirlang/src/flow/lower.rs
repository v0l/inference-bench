use super::{Axis, Flow, Fold, Param, Place, Routine, Stmt, Symbol, Threads, Word};
use crate::ast::{Access, BinOp, Expr, Kernel, Mode, Name, Role, SymTy, Type};
use crate::{Diagnostic, Span};
use kir::ir::flow::{self as build, Given, Per};
use kir::ir::{ReduceOp, Via};
use kir::stmt::{Bop, Ex, Ty};

type R<T> = Result<T, Diagnostic>;

const RESERVED: [&str; 6] = ["threadIdx", "blockIdx", "blockDim", "gridDim", "warpSize", "__syncthreads"];

fn at<T>(span: Span, r: Result<T, String>) -> R<T> {
    r.map_err(|e| Diagnostic::new(span, e))
}

fn bop(op: BinOp) -> Bop {
    match op {
        BinOp::Add => Bop::Add,
        BinOp::Sub => Bop::Sub,
        BinOp::Mul => Bop::Mul,
        BinOp::Div => Bop::Div,
        BinOp::Lt => Bop::Lt,
        BinOp::Gt => Bop::Gt,
        BinOp::Le => Bop::Le,
        BinOp::Ge => Bop::Ge,
        BinOp::Eq => Bop::Eq,
        BinOp::Ne => Bop::Ne,
        BinOp::And => Bop::And,
        BinOp::Or => Bop::Or,
        BinOp::Rem => Bop::Rem,
        BinOp::BitAnd => Bop::BitAnd,
        BinOp::BitOr => Bop::BitOr,
        BinOp::BitXor => Bop::BitXor,
        BinOp::Shl => Bop::Shl,
        BinOp::Shr => Bop::Shr,
    }
}

fn scalar(ty: &Type) -> Option<kir::Scalar> {
    Some(match ty {
        Type::F32 => kir::Scalar::F32,
        Type::Bf16 => kir::Scalar::Bf16,
        Type::F16 => kir::Scalar::F16,
        Type::I32 => kir::Scalar::I32,
        Type::U32 => kir::Scalar::U32,
        Type::U8 => kir::Scalar::U8,
        Type::I8 => kir::Scalar::I8,
        Type::U64 => kir::Scalar::U64,
        Type::F64 => kir::Scalar::F64,
        Type::Stored(_) | Type::Scale(_) => return None,
    })
}

fn known(name: &Name, ty: &Type) -> R<kir::Scalar> {
    scalar(ty).ok_or_else(|| Diagnostic::new(name.span, format!("{} is {ty}; a kernel of statements names its storage type", name.text)))
}

fn op(w: Word) -> ReduceOp {
    match w {
        Word::Sum => ReduceOp::Sum,
        Word::Max | Word::ArgMax => ReduceOp::Max,
        Word::Min | Word::ArgMin => ReduceOp::Min,
    }
}

struct Lower<'a> {
    flow: build::Flow,
    kernel: &'a Kernel,
    routines: &'a [build::Routine],
    used: Vec<String>,
    returns: Option<(Vec<Ty>, bool)>,
    grid_free: Vec<usize>,
}

impl Lower<'_> {
    fn fresh(&self, n: &Name) -> R<()> {
        if RESERVED.contains(&n.text.as_str()) || build::builtin(&n.text) {
            return Err(Diagnostic::new(n.span, format!("{} names the GPU; spread an axis with per block, warp, lane or thread", n.text)));
        }
        Ok(())
    }

    fn named(&self, n: &Name) -> R<Ex> {
        self.fresh(n)?;
        if n.text == "inf" {
            return Ok(kir::ir::value::infinity(Ty::F32));
        }
        if n.text != "true" && n.text != "false" {
            if !self.flow.is_defined(&n.text) {
                return Err(Diagnostic::new(n.span, format!("{} is not defined; a model value needs `symbol {}: i32;`", n.text, n.text)));
            }
            if let Some(k) = self.flow.holds(&n.text) {
                return Err(Diagnostic::new(n.span, format!("{0} holds {k} values, pick one with {0}[0]", n.text)));
            }
            if self.flow.is_buffer(&n.text) {
                return Err(Diagnostic::new(n.span, format!("{} is a buffer, index it", n.text)));
            }
        }
        Ok(Ex::Name(n.text.clone()))
    }

    fn indices(&mut self, a: &Access) -> R<Vec<Ex>> {
        self.fresh(&a.buf)?;
        if !self.flow.is_defined(&a.buf.text) {
            return Err(Diagnostic::new(a.buf.span, format!("{} is not defined", a.buf.text)));
        }
        std::iter::once(&a.index).chain(&a.more).map(|e| self.ex(e)).collect()
    }

    fn lazy(&mut self, e: &Expr) -> R<Ex> {
        let before = self.flow.stages_open();
        let x = self.ex(e)?;
        if self.flow.stages_open() != before {
            return Err(Diagnostic::new(e.span(), "a fold or a call here would run whatever the condition says; use if, or bind it with let first"));
        }
        Ok(x)
    }

    fn ex(&mut self, e: &Expr) -> R<Ex> {
        let span = e.span();
        Ok(match e {
            Expr::Num(t, _) if t.contains(['.', 'e', 'E']) => Ex::Float(t.clone()),
            Expr::Num(t, _) => Ex::Int(t.parse().map_err(|_| Diagnostic::new(span, format!("{t} does not fit 64 bits")))?),
            Expr::Name(n) => self.named(n)?,
            Expr::Neg(a, _) => {
                let a = self.ex(a)?;
                at(span, self.flow.neg(a))?
            }
            Expr::Bin(op, a, b, s) => {
                let a = self.ex(a)?;
                let b = if matches!(op, BinOp::And | BinOp::Or) { self.lazy(b)? } else { self.ex(b)? };
                at(*s, self.flow.bin(bop(*op), a, b))?
            }
            Expr::Index(a) => {
                let i = self.indices(a)?;
                at(span, self.flow.element(&a.buf.text, &i))?
            }
            Expr::Spread(f) => match self.fold(f, false)?.as_slice() {
                [one] => one.clone(),
                _ => return Err(Diagnostic::new(span, format!("{0} gives a value and an index: let (best, at) = {0}(...)", f.word.text()))),
            },
            Expr::Fold(_, _, _, s) => return Err(Diagnostic::new(*s, "a fold here takes one axis; put a fold in a fold for more")),
            Expr::Call(n, args) => {
                if self.routines.iter().any(|r| r.name == n.text) {
                    let t = self.flow.temp("f");
                    self.call(std::slice::from_ref(&t), n, args)?;
                    return Ok(Ex::Name(t));
                }
                let mut out = Vec::new();
                for (i, a) in args.iter().enumerate() {
                    out.push(if n.text == "select" && i > 0 { self.lazy(a)? } else { self.ex(a)? });
                }
                at(span, self.flow.call(&n.text, out))?
            }
        })
    }

    fn call(&mut self, names: &[String], n: &Name, args: &[Expr]) -> R<()> {
        let r = self.routines.iter().find(|r| r.name == n.text).ok_or_else(|| Diagnostic::new(n.span, format!("there is no function {}", n.text)))?;
        let mut given = Vec::new();
        for (i, a) in args.iter().enumerate() {
            let buffer = r.args.get(i).is_some_and(|p| p.sizes.is_some());
            given.push(match a {
                Expr::Name(b) if self.flow.is_buffer(&b.text) => Given::Place(b.text.clone(), Vec::new()),
                Expr::Index(x) if buffer => Given::Place(x.buf.text.clone(), self.indices(x)?),
                a => Given::Value(self.ex(a)?),
            });
        }
        if !self.used.contains(&r.name) {
            self.used.push(r.name.clone());
        }
        at(n.span, self.flow.run(names, r, given))
    }

    fn per(&mut self, axis: &Axis) -> R<Vec<Per>> {
        let mut out = Vec::new();
        for p in &axis.per {
            out.push(match p {
                Place::Block if self.grid_free.is_empty() => return Err(Diagnostic::new(axis.var.span, "every grid axis is taken")),
                Place::Block => Per::Block(self.grid_free.remove(0)),
                Place::Warp => Per::Warp,
                Place::Lane => Per::Lane,
                Place::Thread => Per::Thread,
            });
        }
        Ok(out)
    }

    fn open(&mut self, axis: &Axis) -> R<build::Spread> {
        self.fresh(&axis.var)?;
        let start = axis.start.as_ref().map_or(Ok(Ex::Int(0)), |e| self.ex(e))?;
        let end = self.ex(&axis.end)?;
        let step = axis.step.as_ref().map_or(Ok(Ex::Int(1)), |e| self.ex(e))?;
        let per = self.per(axis)?;
        let mut s = at(axis.var.span, self.flow.spread(&axis.var.text, start, end, step, &per))?;
        if axis.unroll > 1 {
            at(axis.var.span, self.flow.unroll(&mut s, axis.unroll))?;
        }
        Ok(s)
    }

    fn settle(&mut self, run: &mut dyn FnMut(&mut Self) -> R<()>) -> R<()> {
        let free = self.grid_free.clone();
        loop {
            let before = self.flow.clone();
            self.grid_free.clone_from(&free);
            run(self)?;
            if !self.flow.grown(&before) {
                self.grid_free = free;
                return Ok(());
            }
            self.flow.rewind(&before);
        }
    }

    fn fold(&mut self, f: &Fold, grid: bool) -> R<Vec<Ex>> {
        let mut out = Vec::new();
        self.settle(&mut |l| {
            let s = l.open(&f.axis)?;
            l.stmts(&f.body)?;
            let when = match &f.when {
                Some(w) => {
                    let c = l.ex(w)?;
                    Some(at(w.span(), l.flow.given_when(c))?)
                }
                None => None,
            };
            let v = l.ex(&f.value)?;
            let fold = if matches!(f.word, Word::ArgMax | Word::ArgMin) { build::Fold::Arg(op(f.word)) } else { build::Fold::All(op(f.word)) };
            out = at(f.span, l.flow.end_fold(s, fold, when, v, grid))?;
            Ok(())
        })?;
        Ok(out)
    }

    fn stmts(&mut self, body: &[Stmt]) -> R<()> {
        body.iter().try_for_each(|s| self.stmt(s))
    }

    fn view(&mut self, name: &Name, value: &Expr) -> R<()> {
        let bad = || Diagnostic::new(value.span(), "a view is BUFFER[AT] or select(CONDITION, BUFFER[AT], BUFFER[AT])");
        let place = |l: &mut Self, e: &Expr| -> R<(String, Vec<Ex>)> {
            let Expr::Index(a) = e else { return Err(bad()) };
            Ok((a.buf.text.clone(), l.indices(a)?))
        };
        let (a, b) = match value {
            Expr::Call(f, args) if f.text == "select" && args.len() == 3 => {
                let c = self.ex(&args[0])?;
                let (a, b) = (place(self, &args[1])?, place(self, &args[2])?);
                (a, Some((c, b)))
            }
            e => (place(self, e)?, None),
        };
        at(name.span, self.flow.view(&name.text, &a, b.as_ref().map(|(c, b)| (c.clone(), b))))
    }

    fn branch(&mut self, cond: Ex, span: Span, run: &mut dyn FnMut(&mut Self) -> R<()>) -> R<Vec<kir::ir::Stage>> {
        let before = at(span, self.flow.enter(&cond))?;
        self.flow.open();
        run(self)?;
        let body = self.flow.close();
        self.flow.leave(before);
        Ok(body)
    }

    fn stmt(&mut self, s: &Stmt) -> R<()> {
        match s {
            Stmt::Let { names, value, mutable } => {
                names.iter().try_for_each(|n| self.fresh(n))?;
                if let [n] = names.as_slice() {
                    let v = self.ex(value)?;
                    return at(n.span, self.flow.bind(&n.text, v, *mutable));
                }
                match value {
                    Expr::Call(f, args) => self.call(&names.iter().map(|n| n.text.clone()).collect::<Vec<_>>(), f, args),
                    Expr::Spread(f) => {
                        let parts = self.fold(f, false)?;
                        if parts.len() != names.len() {
                            return Err(Diagnostic::new(f.span, format!("{} gives {} values, not {}", f.word.text(), parts.len(), names.len())));
                        }
                        names.iter().zip(parts).try_for_each(|(n, v)| at(n.span, self.flow.bind(&n.text, v, *mutable)))
                    }
                    e => Err(Diagnostic::new(e.span(), "only a function or an arg max gives more than one value")),
                }
            }
            Stmt::Set { name, value } => {
                self.fresh(name)?;
                let v = self.ex(value)?;
                at(name.span, self.flow.assign(&name.text, v))
            }
            Stmt::Load { name, src, width, stream } => {
                self.fresh(name)?;
                let i = self.indices(src)?;
                at(src.buf.span, self.flow.load_wide(&name.text, &src.buf.text, &i, *width, if *stream { Via::Stream } else { Via::Plain }))
            }
            Stmt::Store { dst, width, values } => {
                let i = self.indices(dst)?;
                let span = dst.buf.span;
                if let ([Expr::Name(n)], true) = (values.as_slice(), *width > 1) {
                    return at(span, self.flow.store_wide(&dst.buf.text, &i, &n.text, *width));
                }
                if values.len() != *width as usize {
                    return Err(Diagnostic::new(span, format!("{width} places take {width} values, not {}", values.len())));
                }
                let fold = matches!(values.as_slice(), [Expr::Spread(f)] if !f.axis.per.is_empty());
                let v: Vec<Ex> = values.iter().map(|v| self.ex(v)).collect::<R<_>>()?;
                if fold && at(span, self.flow.store_fold(&dst.buf.text, &i, &v[0]))? {
                    return Ok(());
                }
                at(span, self.flow.store(&dst.buf.text, &i, v))
            }
            Stmt::View { name, value } => {
                self.fresh(name)?;
                self.view(name, value)
            }
            Stmt::Shared { name, .. } => Err(Diagnostic::new(name.span, "a shared array is declared at the top of the body, outside loops and conditions")),
            Stmt::Barrier { span } => at(*span, self.flow.barrier()),
            Stmt::If { cond, then, other } => {
                let c = self.ex(cond)?;
                let a = self.branch(c.clone(), cond.span(), &mut |l| l.stmts(then))?;
                let b = self.branch(c.clone(), cond.span(), &mut |l| l.stmts(other))?;
                self.flow.branch(c, a, b);
                Ok(())
            }
            Stmt::While { cond, body } => self.settle(&mut |l| {
                let c = l.lazy(cond)?;
                let b = l.branch(c.clone(), cond.span(), &mut |l| l.stmts(body))?;
                l.flow.repeat(c, b);
                Ok(())
            }),
            Stmt::For { axis, body } => self.settle(&mut |l| {
                let s = l.open(axis)?;
                l.stmts(body)?;
                at(axis.var.span, l.flow.end_loop(s))
            }),
            Stmt::Atomic { old, word, dst, value } => {
                old.iter().try_for_each(|n| self.fresh(n))?;
                let v = match value {
                    Expr::Spread(f) => self.fold(f, true)?.remove(0),
                    e => self.ex(e)?,
                };
                let i = self.indices(dst)?;
                at(dst.buf.span, self.flow.atomic(old.as_ref().map(|n| n.text.as_str()), &dst.buf.text, &i, v, op(*word)))
            }
            Stmt::Reduce { name, word, value } => {
                self.fresh(name)?;
                let v = self.ex(value)?;
                let r = at(value.span(), self.flow.reduce(v, op(*word)))?;
                at(name.span, self.flow.bind(&name.text, r, false))
            }
            Stmt::Scan { word, axis, value, dst } => {
                self.fresh(&axis.var)?;
                if axis.start.as_ref().is_some_and(|s| !matches!(s, Expr::Num(n, _) if n == "0")) || axis.step.is_some() {
                    return Err(Diagnostic::new(axis.var.span, "a prefix scan runs from 0 in steps of 1"));
                }
                self.settle(&mut |l| {
                    let end = l.ex(&axis.end)?;
                    let per = l.per(axis)?;
                    let s = at(axis.var.span, l.flow.open_scan(&axis.var.text, end, &per))?;
                    let v = l.ex(value)?;
                    let i = l.lazy(&dst.index)?;
                    let i: Vec<Ex> = std::iter::once(Ok(i)).chain(dst.more.iter().map(|e| l.lazy(e))).collect::<R<_>>()?;
                    at(dst.buf.span, l.flow.end_scan(s, op(*word), v, &dst.buf.text, &|_| Ok(i.clone())))
                })
            }
            Stmt::Return { values, span } => {
                let Some((returns, whole)) = self.returns.clone() else { return Err(Diagnostic::new(*span, "a kernel returns nothing, it stores")) };
                let v: Vec<Ex> = values.iter().map(|v| self.ex(v)).collect::<R<_>>()?;
                at(*span, self.flow.give(v, &returns, whole))
            }
        }
    }

    fn symbols(&mut self, list: &[Symbol]) -> R<Vec<build::Symbol>> {
        let mut out = Vec::new();
        for s in list {
            self.fresh(&s.name)?;
            let ty = match s.ty {
                SymTy::I32 => kir::stmt::SymTy::I32,
                SymTy::F32 => kir::stmt::SymTy::F32,
                SymTy::Bool => kir::stmt::SymTy::Bool,
            };
            at(s.name.span, self.flow.symbol(&s.name.text, ty))?;
            let default = match s.default.as_deref() {
                Some("true") => Some(1.0),
                Some("false") => Some(0.0),
                Some(n) => Some(n.parse().map_err(|_| Diagnostic::new(s.name.span, format!("{n} is not a number")))?),
                None => None,
            };
            out.push(build::Symbol { name: s.name.text.clone(), ty, default });
        }
        Ok(out)
    }

    fn size(&mut self, e: &Expr) -> R<Ex> {
        match e {
            Expr::Name(n) if n.text == "_" => Ok(Ex::Name("_".into())),
            e => self.ex(e),
        }
    }

    fn sizes(&mut self, p: &Param) -> R<Option<Vec<Ex>>> {
        let Some(s) = &p.sizes else { return Ok(None) };
        if s.is_empty() {
            return Ok(Some(vec![Ex::Name("_".into())]));
        }
        s.iter().map(|e| self.size(e)).collect::<R<Vec<_>>>().map(Some)
    }

    fn body(&mut self, body: &[Stmt]) -> R<()> {
        let count = body.iter().filter(|s| matches!(s, Stmt::Shared { .. })).count();
        let (shared, rest): (Vec<&Stmt>, Vec<&Stmt>) = body.iter().partition(|s| matches!(s, Stmt::Shared { .. }));
        for s in shared.into_iter().take(count) {
            let Stmt::Shared { name, ty, sizes } = s else { unreachable!("partitioned above") };
            self.fresh(name)?;
            let form = build::form_of(known(name, ty)?);
            let sizes = sizes.iter().map(|e| self.ex(e)).collect::<R<_>>()?;
            at(name.span, self.flow.shared(&name.text, form, sizes))?;
        }
        if let Some(i) = rest.iter().position(|s| matches!(s, Stmt::Return { .. }))
            && i + 1 != rest.len()
        {
            let Stmt::Return { span, .. } = rest[i] else { unreachable!("found above") };
            return Err(Diagnostic::new(*span, "return is the last statement"));
        }
        rest.into_iter().try_for_each(|s| self.stmt(s))
    }
}

fn inlined(k: &Kernel, body: &[Stmt]) -> R<Vec<Stmt>> {
    let mut body = body.to_vec();
    let mut failed = None;
    super::each(&mut body, &mut |_| {}, &mut |_| {}, &mut |e| match crate::nest::inline_calls(e, k) {
        Ok(x) => *e = x,
        Err(d) => failed = failed.take().or(Some(d)),
    });
    failed.map_or(Ok(body), Err)
}

fn nested_return(body: &[Stmt]) -> Option<Span> {
    fn find(body: &[Stmt], top: bool) -> Option<Span> {
        body.iter().find_map(|s| match s {
            Stmt::Return { span, .. } if !top => Some(*span),
            Stmt::If { then, other, .. } => find(then, false).or_else(|| find(other, false)),
            Stmt::While { body, .. } | Stmt::For { body, .. } => find(body, false),
            _ => None,
        })
    }
    find(body, true)
}

fn routine(k: &Kernel, r: &Routine, before: &[build::Routine]) -> R<(build::Routine, Vec<String>)> {
    if let Some(span) = nested_return(&r.body) {
        return Err(Diagnostic::new(span, "return is the last statement of a function, not inside a loop or condition"));
    }
    if !matches!(r.body.last(), Some(Stmt::Return { .. })) {
        return Err(Diagnostic::new(r.name.span, format!("{} returns nothing", r.name.text)));
    }
    let mut returns = Vec::new();
    for t in &r.returns {
        returns.push(at(r.name.span, kir::ir::value::elem(build::form_of(known(&r.name, t)?)))?);
    }
    let mut l = Lower { flow: build::Flow::default(), kernel: k, routines: before, used: Vec::new(), returns: Some((returns.clone(), r.whole_block)), grid_free: Vec::new() };
    let symbols = l.symbols(&r.symbols)?;
    let mut args = Vec::new();
    for p in r.args.iter().filter(|p| p.sizes.is_none()).chain(r.args.iter().filter(|p| p.sizes.is_some())) {
        l.fresh(&p.name)?;
        let form = build::form_of(known(&p.name, &p.ty)?);
        let a = build::Arg { name: p.name.text.clone(), form, sizes: l.sizes(p)?, write: p.mode == Mode::Write };
        at(p.name.span, l.flow.arg(&a, r.whole_block))?;
        args.push(a);
    }
    args.sort_by_key(|a| r.args.iter().position(|p| p.name.text == a.name));
    if !r.whole_block {
        l.flow.each_thread();
    }
    l.body(&inlined(l.kernel, &r.body)?)?;
    Ok((l.flow.routine(&r.name.text, args, returns, r.whole_block, symbols), l.used))
}

pub fn program(k: &Kernel) -> R<build::Program> {
    let f: &Flow = k.flow.as_ref().ok_or_else(|| Diagnostic::new(k.span, "this kernel has no statements"))?;
    if kir::cuda::reserved(&k.name.text) {
        return Err(Diagnostic::new(k.name.span, format!("{} names what the compiler makes: kir_ and its shared helpers are taken", k.name.text)));
    }
    let mut routines: Vec<build::Routine> = Vec::new();
    let mut calls: Vec<(String, Vec<String>)> = Vec::new();
    for r in &k.routines {
        let (made, used) = routine(k, r, &routines)?;
        calls.push((made.name.clone(), used));
        routines.push(made);
    }
    let grid_free = (0..3).filter(|d| f.axes.get(*d).is_none_or(|a| a.0.text == "_")).collect();
    let mut l = Lower { flow: build::Flow::default(), kernel: k, routines: &routines, used: Vec::new(), returns: None, grid_free };
    let symbols = l.symbols(&f.symbols)?;
    let mut params = Vec::new();
    for p in &f.params {
        l.fresh(&p.name)?;
        let role = match p.role {
            Role::Activation => kir::Role::Activation,
            Role::Weight => kir::Role::Weight,
            Role::Value => kir::Role::Value,
        };
        if p.role == Role::Value && (p.mode == Mode::Write || p.sizes.is_some()) {
            return Err(Diagnostic::new(p.name.span, format!("{} is a value, it has no sizes and is only read", p.name.text)));
        }
        let access = if p.mode == Mode::Write { kir::Access::Write } else { kir::Access::Read };
        let made = kir::Param { name: kir::desc::intern_public(&p.name.text), ty: known(&p.name, &p.ty)?, role, access };
        at(p.name.span, l.flow.param(&made))?;
        params.push(made);
    }
    for p in &f.params {
        if let Some(s) = l.sizes(p)? {
            at(p.name.span, l.flow.dims(&p.name.text, s))?;
        }
    }
    for (d, (n, per)) in f.axes.iter().enumerate().filter(|(_, a)| a.0.text != "_") {
        l.fresh(n)?;
        let per = per.as_ref().map(|e| l.ex(e)).transpose()?;
        at(n.span, l.flow.block_axis(d, &n.text, per))?;
    }
    let threads = match &f.threads {
        Threads::Count(e) => build::Threads::Fixed(l.ex(e)?),
        Threads::Launch => build::Threads::Launch,
        Threads::Axis(n) => {
            l.fresh(n)?;
            at(n.span, l.flow.thread_axis(&n.text))?;
            build::Threads::Launch
        }
    };
    l.body(&inlined(k, &f.body)?)?;
    let mut used = l.used;
    let mut i = 0;
    while i < used.len() {
        let inner = calls.iter().find(|c| c.0 == used[i]).map(|c| c.1.clone()).unwrap_or_default();
        for n in inner {
            if !used.contains(&n) {
                used.push(n);
            }
        }
        i += 1;
    }
    let flow = l.flow;
    routines.retain(|r| used.contains(&r.name));
    Ok(flow.program(&k.name.text, params, symbols, threads, routines))
}
