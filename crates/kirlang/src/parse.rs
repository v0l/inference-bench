use crate::ast::*;
use crate::lex::Tok;
use crate::{Diagnostic, Span};

pub struct Parser {
    toks: Vec<(Tok, Span)>,
    at: usize,
    end: Span,
    nest: bool,
    flow: bool,
}

pub(crate) type R<T> = Result<T, Diagnostic>;

impl Parser {
    pub fn new(toks: Vec<(Tok, Span)>, end: Span) -> Parser {
        Parser { toks, at: 0, end, nest: false, flow: false }
    }

    pub(crate) fn span(&self) -> Span {
        self.toks.get(self.at).map_or(self.end, |(_, s)| *s)
    }

    fn found(&self) -> String {
        self.toks.get(self.at).map_or("the end of the file".to_string(), |(t, _)| t.to_string())
    }

    pub(crate) fn expected<T>(&self, what: &str) -> R<T> {
        Err(Diagnostic::new(self.span(), format!("expected {what}, found {}", self.found())))
    }

    pub(crate) fn sym(&mut self, s: &str) -> bool {
        if matches!(self.toks.get(self.at), Some((Tok::Sym(x), _)) if *x == s) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    pub(crate) fn need(&mut self, s: &str) -> R<()> {
        if self.sym(s) { Ok(()) } else { self.expected(&format!("'{s}'")) }
    }

    pub(crate) fn keyword(&mut self, k: &str) -> bool {
        if matches!(self.toks.get(self.at), Some((Tok::Ident(x), _)) if x == k) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    pub(crate) fn need_keyword(&mut self, k: &str) -> R<()> {
        if self.keyword(k) { Ok(()) } else { self.expected(&format!("{k:?}")) }
    }

    pub(crate) fn ident(&mut self) -> R<Name> {
        match self.toks.get(self.at).cloned() {
            Some((Tok::Ident(text), span)) => {
                self.at += 1;
                Ok(Name { text, span })
            }
            _ => self.expected("a name"),
        }
    }

    fn peek_ident(&self) -> Option<&str> {
        match self.toks.get(self.at) {
            Some((Tok::Ident(x), _)) => Some(x),
            _ => None,
        }
    }

    fn size(&mut self) -> R<Size> {
        let mut l = self.size_prod()?;
        while self.sym("+") {
            let r = self.size_prod()?;
            l = Size::Add(Box::new(l), Box::new(r));
        }
        Ok(l)
    }

    fn size_prod(&mut self) -> R<Size> {
        let mut l = self.size_atom()?;
        loop {
            let mul = self.sym("*");
            if !mul && !self.sym("/") {
                break;
            }
            let r = self.size_atom()?;
            l = if mul { Size::Mul(Box::new(l), Box::new(r)) } else { Size::Div(Box::new(l), Box::new(r)) };
        }
        Ok(l)
    }

    fn size_atom(&mut self) -> R<Size> {
        if self.sym("(") {
            let s = self.size()?;
            self.need(")")?;
            return Ok(s);
        }
        match self.toks.get(self.at).cloned() {
            Some((Tok::Number(n), span)) => {
                self.at += 1;
                n.parse::<u64>().map(Size::Int).map_err(|_| Diagnostic::new(span, format!("{n} is not a whole number")))
            }
            Some((Tok::Ident(s), _)) => {
                self.at += 1;
                Ok(Size::Sym(s))
            }
            _ => self.expected("a size"),
        }
    }

    pub fn module(&mut self) -> R<Module> {
        let mut m = Module::default();
        while self.at < self.toks.len() {
            if self.peek_ident() == Some("import") {
                self.at += 1;
                let Some((Tok::Text(path), span)) = self.toks.get(self.at).cloned() else { return self.expected("a file path in quotes") };
                self.at += 1;
                self.need(";")?;
                m.imports.push((path, span));
            } else if self.peek_ident() == Some("block") {
                m.blocks.push(self.block()?);
            } else if self.peek_ident() == Some("fn") {
                let name = self.named_function()?;
                if matches!((self.toks.get(self.at), self.toks.get(self.at + 1)), (Some((Tok::Sym(")"), _)), _) | (_, Some((Tok::Sym(":"), _)))) {
                    (self.nest, self.flow) = (true, true);
                    m.routines.push(self.routine(name)?);
                    self.flow = false;
                } else {
                    m.functions.push(self.function(name)?);
                }
            } else {
                m.kernels.push(self.kernel()?);
            }
        }
        for k in &mut m.kernels {
            k.functions = m.functions.clone();
            k.routines = m.routines.clone();
        }
        Ok(m)
    }

    fn kernel(&mut self) -> R<Kernel> {
        let span = self.span();
        self.need_keyword("kernel")?;
        let name = self.ident()?;
        if self.peek_ident() == Some("per") {
            self.at += 1;
            (self.nest, self.flow) = (true, true);
            let flow = Some(self.flow_kernel()?);
            self.flow = false;
            return Ok(Kernel {
                name,
                extent: Size::Int(0),
                shape: Shape::Flow,
                threads: Size::Int(0),
                axes: Vec::new(),
                functions: Vec::new(),
                act: None,
                items: Vec::new(),
                flow,
                routines: Vec::new(),
                span,
            });
        }
        self.need_keyword("over")?;
        self.nest = matches!(self.toks.get(self.at + 1), Some((Tok::Sym("<"), _)));
        let (extent, axes) = if self.nest { (Size::Int(0), self.axes()?) } else { (self.size()?, Vec::new()) };
        self.need_keyword("per")?;
        let shape = if self.keyword("row") {
            Shape::Row
        } else if self.keyword("element") {
            Shape::Element
        } else if self.keyword("group") {
            Shape::Group
        } else if self.keyword("scan") {
            Shape::Scan
        } else if self.keyword("head") {
            Shape::Head
        } else if self.nest && self.keyword("nest") {
            Shape::Nest
        } else {
            return self.expected("row, element, group, scan or head, or nest after named axes");
        };
        if self.nest && shape != Shape::Nest {
            return Err(crate::Diagnostic::new(span, format!("named axes need per nest, not per {}", shape.word())));
        }
        self.need_keyword("threads")?;
        let threads = self.size()?;
        self.need("{")?;
        let mut items = Vec::new();
        let mut act = None;
        while !self.sym("}") {
            if self.at >= self.toks.len() {
                return self.expected("'}'");
            }
            if self.nest && self.peek_ident() == Some("act") && matches!(self.toks.get(self.at + 1), Some((Tok::Ident(_), _))) {
                self.at += 1;
                act = Some(self.ident()?);
                self.need(";")?;
                continue;
            }
            items.push(self.item()?);
        }
        Ok(Kernel { name, extent, shape, threads, axes, functions: Vec::new(), act, items, flow: None, routines: Vec::new(), span })
    }

    pub(crate) fn mark(&self) -> usize {
        self.at
    }

    pub(crate) fn back(&mut self, to: usize) {
        self.at = to;
    }

    pub(crate) fn token(&self) -> Option<&Tok> {
        self.toks.get(self.at).map(|t| &t.0)
    }

    fn axes(&mut self) -> R<Vec<(Name, Expr)>> {
        let mut out = Vec::new();
        loop {
            let name = self.ident()?;
            self.need("<")?;
            out.push((name, self.sum()?));
            if !self.sym(",") {
                return Ok(out);
            }
        }
    }

    fn named_function(&mut self) -> R<Name> {
        self.need_keyword("fn")?;
        let name = self.ident()?;
        self.need("(")?;
        Ok(name)
    }

    fn function(&mut self, name: Name) -> R<Function> {
        let mut args = vec![self.ident()?];
        while self.sym(",") {
            args.push(self.ident()?);
        }
        self.need(")")?;
        self.need("=")?;
        self.nest = true;
        let body = self.expr()?;
        self.need(";")?;
        Ok(Function { name, args, body })
    }

    fn fold(&mut self) -> R<Option<Expr>> {
        if self.flow {
            return self.flow_fold();
        }
        let op = match self.peek_ident() {
            Some("sum") if self.nest => Reduce::Sum,
            Some("max") if self.nest => Reduce::Max,
            _ => return Ok(None),
        };
        let (from, span) = (self.at, self.span());
        self.at += 1;
        if self.sym("(") && matches!(self.toks.get(self.at + 1), Some((Tok::Sym("<"), _))) {
            let axes = self.axes();
            if let Ok(axes) = axes
                && self.sym(":")
            {
                let body = self.expr()?;
                self.need(")")?;
                return Ok(Some(Expr::Fold(op, axes, Box::new(body), span)));
            }
        }
        self.at = from;
        Ok(None)
    }

    pub(crate) fn access(&mut self, buf: Name) -> R<Access> {
        let index = self.expr()?;
        let mut more = Vec::new();
        while self.nest && self.sym(",") {
            more.push(self.expr()?);
        }
        self.need("]")?;
        Ok(Access { buf, index, more })
    }

    fn item(&mut self) -> R<Item> {
        if self.peek_ident() == Some("when") {
            self.at += 1;
            let when = self.expr()?;
            self.need(":")?;
            let item = self.item()?;
            if !matches!(item, Item::Let { .. } | Item::Store { .. }) {
                return self.expected("a let or a store after when");
            }
            return Ok(Item::Guard { when, item: Box::new(item) });
        }
        if self.peek_ident() == Some("require") {
            self.at += 1;
            let cond = self.expr()?;
            self.need(";")?;
            return Ok(Item::Require { cond });
        }
        if self.peek_ident() == Some("symbol") {
            self.at += 1;
            let name = self.ident()?;
            self.need(":")?;
            let ty = match self.ident()?.text.as_str() {
                "i32" => SymTy::I32,
                "f32" => SymTy::F32,
                "bool" => SymTy::Bool,
                _ => {
                    self.at -= 1;
                    return self.expected("i32, f32 or bool");
                }
            };
            let table = self.keyword("table");
            let mut pad = 0;
            if table && self.keyword("pad") {
                pad = match self.toks.get(self.at).cloned() {
                    Some((Tok::Number(n), span)) => {
                        self.at += 1;
                        n.parse::<u64>().map_err(|_| Diagnostic::new(span, format!("{n} is not a whole number")))?
                    }
                    _ => return self.expected("a whole number"),
                };
            }
            let mut default = None;
            if !table && self.keyword("default") {
                default = match self.toks.get(self.at).cloned() {
                    Some((Tok::Number(n), _)) => {
                        self.at += 1;
                        Some(n)
                    }
                    Some((Tok::Ident(w), _)) if w == "true" || w == "false" => {
                        self.at += 1;
                        Some(w)
                    }
                    _ => return self.expected("a number, true or false"),
                };
            }
            self.need(";")?;
            return Ok(Item::Symbol { name, ty, table, pad, default });
        }
        let item = match self.peek_ident() {
            Some(k @ ("query" | "keys" | "values" | "mask" | "select" | "softmax" | "output" | "blocks" | "peers" | "near")) if matches!(self.toks.get(self.at + 1), Some((Tok::Ident(_), _))) => {
                let kind = Name { text: k.to_string(), span: self.span() };
                self.at += 1;
                let first = Some(self.expr()?);
                let mut args = Vec::new();
                while !matches!(self.toks.get(self.at), Some((Tok::Sym(";"), _))) {
                    let key = self.ident()?;
                    args.push((key, self.expr()?));
                }
                Item::Scan { kind, first, args }
            }
            Some("param") => {
                self.at += 1;
                let name = self.ident()?;
                self.need(":")?;
                let ty = self.ty()?;
                let role = match self.ident()?.text.as_str() {
                    "activation" => Role::Activation,
                    "weight" => Role::Weight,
                    "value" => Role::Value,
                    _ => {
                        self.at -= 1;
                        return self.expected("activation, weight or value");
                    }
                };
                let mode = if self.keyword("read") {
                    Mode::Read
                } else if self.keyword("write") {
                    Mode::Write
                } else {
                    return self.expected("read or write");
                };
                Item::Param { name, ty, role, mode }
            }
            Some("const") => {
                self.at += 1;
                let name = self.ident()?;
                self.need("=")?;
                let neg = self.sym("-");
                let value = match self.toks.get(self.at).cloned() {
                    Some((Tok::Number(n), _)) => {
                        self.at += 1;
                        ConstValue::Num(if neg { format!("-{n}") } else { n })
                    }
                    Some((Tok::Ident(s), _)) if !neg => {
                        self.at += 1;
                        ConstValue::Sym(s)
                    }
                    _ => return self.expected("a number or a model symbol"),
                };
                let fold = self.keyword("fold");
                let wgsl = self.keyword("wgsl");
                Item::Const { name, value, fold, wgsl }
            }
            Some("address") => {
                let span = self.span();
                self.at += 1;
                if !self.keyword("base") {
                    return self.expected("base");
                }
                Item::Address { span }
            }
            Some("word") => {
                self.at += 1;
                let name = self.ident()?;
                self.need("=")?;
                Item::Word { name, value: self.ident()? }
            }
            Some(k @ ("let" | "keep")) => {
                let mut keep = if k == "keep" { Keep::Both } else { Keep::No };
                self.at += 1;
                if keep == Keep::Both && matches!(self.toks.get(self.at + 1), Some((Tok::Ident(_), _))) {
                    if self.keyword("cuda") {
                        keep = Keep::Cuda;
                    } else if self.keyword("wgsl") {
                        keep = Keep::Wgsl;
                    }
                }
                let name = self.ident()?;
                self.need("=")?;
                let series = !self.nest
                    && self.peek_ident() == Some("sum")
                    && matches!(self.toks.get(self.at + 1), Some((Tok::Sym("("), _)))
                    && matches!(self.toks.get(self.at + 2), Some((Tok::Ident(k), _)) if k == "k");
                let rhs = if series {
                    let span = self.span();
                    self.at += 3;
                    self.need("<")?;
                    let bound = self.size()?;
                    self.need(")")?;
                    Rhs::Series(bound, self.expr()?, span)
                } else if self.peek_ident() == Some("reduce") {
                    let span = self.span();
                    self.at += 1;
                    let op = if self.keyword("sum") {
                        Reduce::Sum
                    } else if self.keyword("max") {
                        Reduce::Max
                    } else {
                        return self.expected("sum or max");
                    };
                    self.need("(")?;
                    let e = self.expr()?;
                    self.need(")")?;
                    Rhs::Reduce(op, e, span)
                } else {
                    Rhs::Expr(self.expr()?)
                };
                Item::Let { keep, name, rhs }
            }
            Some(_) => {
                let buf = self.ident()?;
                if !self.sym("[") {
                    return self.expected("'[' after a buffer name, or param, const, word, let or keep");
                }
                let dst = self.access(buf)?;
                self.need("=")?;
                Item::Store { dst, value: self.expr()? }
            }
            None => return self.expected("a declaration or a statement"),
        };
        self.need(";")?;
        Ok(item)
    }

    pub(crate) fn ty(&mut self) -> R<Type> {
        let t = self.ident().or_else(|_| self.expected("a type"))?;
        Ok(match t.text.as_str() {
            "f32" => Type::F32,
            "bf16" => Type::Bf16,
            "i32" => Type::I32,
            "u32" => Type::U32,
            "u8" => Type::U8,
            "f16" => Type::F16,
            "i8" if self.flow => Type::I8,
            "u64" if self.flow => Type::U64,
            "f64" if self.flow => Type::F64,
            w @ ("stored" | "scale") => {
                self.need("(")?;
                let p = self.ident()?.text;
                self.need(")")?;
                if w == "stored" { Type::Stored(p) } else { Type::Scale(p) }
            }
            _ => {
                self.at -= 1;
                return self.expected(if self.flow { "f32, bf16, f16, f64, i32, u32, u64, i8 or u8" } else { "f32, bf16, f16, i32, u32, u8, stored(...) or scale(...)" });
            }
        })
    }

    pub fn expr(&mut self) -> R<Expr> {
        let mut l = self.and()?;
        while matches!(self.toks.get(self.at), Some((Tok::Sym("||"), _))) {
            let span = self.span();
            self.at += 1;
            let r = self.and()?;
            l = Expr::Bin(BinOp::Or, Box::new(l), Box::new(r), span);
        }
        Ok(l)
    }

    fn and(&mut self) -> R<Expr> {
        let mut l = self.cmp()?;
        while matches!(self.toks.get(self.at), Some((Tok::Sym("&&"), _))) {
            let span = self.span();
            self.at += 1;
            let r = self.cmp()?;
            l = Expr::Bin(BinOp::And, Box::new(l), Box::new(r), span);
        }
        Ok(l)
    }

    fn cmp(&mut self) -> R<Expr> {
        let l = self.bits()?;
        let span = self.span();
        for (s, op) in [("<=", BinOp::Le), (">=", BinOp::Ge), ("==", BinOp::Eq), ("!=", BinOp::Ne), ("<", BinOp::Lt), (">", BinOp::Gt)] {
            if self.sym(s) {
                let r = self.bits()?;
                return Ok(Expr::Bin(op, Box::new(l), Box::new(r), span));
            }
        }
        Ok(l)
    }

    pub(crate) fn bits(&mut self) -> R<Expr> {
        if self.flow { self.bit_level(0) } else { self.sum() }
    }

    fn bit_level(&mut self, level: usize) -> R<Expr> {
        const LEVELS: [&[(&str, BinOp)]; 4] = [&[("|", BinOp::BitOr)], &[("^", BinOp::BitXor)], &[("&", BinOp::BitAnd)], &[("<<", BinOp::Shl), (">>", BinOp::Shr)]];
        let Some(ops) = LEVELS.get(level) else { return self.sum() };
        let mut l = self.bit_level(level + 1)?;
        loop {
            let span = self.span();
            let Some((_, op)) = ops.iter().find(|o| self.sym(o.0)) else { return Ok(l) };
            let r = self.bit_level(level + 1)?;
            l = Expr::Bin(*op, Box::new(l), Box::new(r), span);
        }
    }

    pub(crate) fn sum(&mut self) -> R<Expr> {
        let mut l = self.prod()?;
        loop {
            let span = self.span();
            let op = if self.sym("+") {
                BinOp::Add
            } else if self.sym("-") {
                BinOp::Sub
            } else {
                return Ok(l);
            };
            let r = self.prod()?;
            l = Expr::Bin(op, Box::new(l), Box::new(r), span);
        }
    }

    fn prod(&mut self) -> R<Expr> {
        let mut l = self.unary()?;
        loop {
            let span = self.span();
            let op = if self.sym("*") {
                BinOp::Mul
            } else if self.sym("/") {
                BinOp::Div
            } else if self.flow && self.sym("%") {
                BinOp::Rem
            } else {
                return Ok(l);
            };
            let r = self.unary()?;
            l = Expr::Bin(op, Box::new(l), Box::new(r), span);
        }
    }

    fn unary(&mut self) -> R<Expr> {
        let span = self.span();
        if self.sym("-") {
            return Ok(Expr::Neg(Box::new(self.unary()?), span));
        }
        self.atom()
    }

    fn atom(&mut self) -> R<Expr> {
        if let Some(fold) = self.fold()? {
            return Ok(fold);
        }
        match self.toks.get(self.at).cloned() {
            Some((Tok::Number(n), span)) => {
                self.at += 1;
                Ok(Expr::Num(n, span))
            }
            Some((Tok::Sym("("), _)) => {
                self.at += 1;
                let e = self.expr()?;
                self.need(")")?;
                Ok(e)
            }
            Some((Tok::Ident(_), _)) => {
                let mut name = self.ident()?;
                loop {
                    let next = |n: usize| self.toks.get(self.at + n).map(|t| &t.0);
                    if let (Some(Tok::Sym("[")), Some(Tok::Number(i)), Some(Tok::Sym("]")), Some(Tok::Sym("."))) = (next(0), next(1), next(2), next(3)) {
                        name.text = format!("{}.{i}", name.text);
                        self.at += 3;
                    }
                    if !self.sym(".") {
                        break;
                    }
                    name.text = format!("{}.{}", name.text, self.ident()?.text);
                }
                if self.sym("(") {
                    let mut args = Vec::new();
                    if !self.sym(")") {
                        loop {
                            args.push(self.expr()?);
                            if self.sym(")") {
                                break;
                            }
                            self.need(",")?;
                        }
                    }
                    return Ok(Expr::Call(name, args));
                }
                if self.sym("[") {
                    return Ok(Expr::Index(Box::new(self.access(name)?)));
                }
                Ok(Expr::Name(name))
            }
            _ => self.expected("an expression"),
        }
    }
}
