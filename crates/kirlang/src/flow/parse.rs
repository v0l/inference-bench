use super::{Axis, Flow, Fold, Param, Place, Routine, Stmt, Symbol, Threads, Word, sum_of};
use crate::ast::{Expr, Mode, Name, Role, SymTy, Type};
use crate::lex::Tok;
use crate::parse::{Parser, R};

impl Parser {
    fn whole(&mut self) -> R<u32> {
        match self.token().cloned() {
            Some(Tok::Number(n)) if n.parse::<u32>().is_ok_and(|n| n > 0) => {
                self.back(self.mark() + 1);
                Ok(n.parse().expect("checked"))
            }
            _ => self.expected("a whole number"),
        }
    }

    pub(crate) fn flow_kernel(&mut self) -> R<Flow> {
        self.need_keyword("block")?;
        let mut axes = Vec::new();
        if self.sym("(") {
            loop {
                let n = self.ident()?;
                let per = if self.sym(":") { Some(self.bits()?) } else { None };
                axes.push((n, per));
                if !self.sym(",") {
                    break;
                }
            }
            self.need(")")?;
            if axes.len() > 3 {
                return self.expected("at most three block axes");
            }
        }
        self.need_keyword("threads")?;
        let threads = if self.keyword("launch") {
            Threads::Launch
        } else if self.sym("(") {
            let n = self.ident()?;
            self.need(")")?;
            Threads::Axis(n)
        } else {
            Threads::Count(self.bits()?)
        };
        self.need("{")?;
        let mut flow = Flow { axes, threads, params: Vec::new(), symbols: Vec::new(), body: Vec::new() };
        while !self.sym("}") {
            if self.keyword("param") {
                flow.params.push(self.flow_param()?);
            } else if self.keyword("symbol") {
                flow.symbols.push(self.flow_symbol()?);
            } else {
                flow.body.push(self.statement()?);
            }
        }
        Ok(flow)
    }

    fn sizes(&mut self) -> R<Option<Vec<Expr>>> {
        if !self.sym("[") {
            return Ok(None);
        }
        let mut out = Vec::new();
        while !self.sym("]") {
            if !out.is_empty() {
                self.need(",")?;
            }
            out.push(self.bits()?);
        }
        Ok(Some(out))
    }

    fn flow_param(&mut self) -> R<Param> {
        let name = self.ident()?;
        self.need(":")?;
        let ty = self.ty()?;
        let sizes = self.sizes()?;
        let role = if self.keyword("activation") {
            Role::Activation
        } else if self.keyword("weight") {
            Role::Weight
        } else if self.keyword("value") {
            Role::Value
        } else {
            return self.expected("activation, weight or value");
        };
        let mode = if self.keyword("read") {
            Mode::Read
        } else if self.keyword("write") {
            Mode::Write
        } else {
            return self.expected("read or write");
        };
        self.need(";")?;
        Ok(Param { name, ty, sizes, role, mode })
    }

    fn flow_symbol(&mut self) -> R<Symbol> {
        let name = self.ident()?;
        self.need(":")?;
        let ty = if self.keyword("i32") {
            SymTy::I32
        } else if self.keyword("f32") {
            SymTy::F32
        } else if self.keyword("bool") {
            SymTy::Bool
        } else {
            return self.expected("i32, f32 or bool");
        };
        let mut default = None;
        if self.keyword("default") {
            default = match self.token().cloned() {
                Some(Tok::Number(n)) => Some(n),
                Some(Tok::Ident(w)) if w == "true" || w == "false" => Some(w),
                _ => return self.expected("a number, true or false"),
            };
            self.back(self.mark() + 1);
        }
        self.need(";")?;
        Ok(Symbol { name, ty, default })
    }

    pub(crate) fn routine(&mut self, name: Name) -> R<Routine> {
        let mut args = Vec::new();
        while !self.sym(")") {
            if !args.is_empty() {
                self.need(",")?;
            }
            let name = self.ident()?;
            self.need(":")?;
            let ty = self.ty()?;
            let sizes = self.sizes()?;
            let role = if sizes.is_some() { Role::Activation } else { Role::Value };
            let mode = if sizes.is_some() && self.keyword("write") { Mode::Write } else { Mode::Read };
            args.push(Param { name, ty, sizes, role, mode });
        }
        let mut returns: Vec<Type> = Vec::new();
        self.need("->")?;
        if self.sym("(") {
            while !self.sym(")") {
                if !returns.is_empty() {
                    self.need(",")?;
                }
                returns.push(self.ty()?);
            }
        } else {
            returns.push(self.ty()?);
        }
        let whole_block = self.keyword("per");
        if whole_block {
            self.need_keyword("block")?;
        }
        self.need("{")?;
        let (mut symbols, mut body) = (Vec::new(), Vec::new());
        while !self.sym("}") {
            if self.keyword("symbol") {
                symbols.push(self.flow_symbol()?);
            } else {
                body.push(self.statement()?);
            }
        }
        Ok(Routine { name, args, returns, whole_block, symbols, body })
    }

    fn block_of(&mut self) -> R<Vec<Stmt>> {
        self.need("{")?;
        let mut out = Vec::new();
        while !self.sym("}") {
            out.push(self.statement()?);
        }
        Ok(out)
    }

    fn places(&mut self) -> R<Vec<Place>> {
        let mut out = Vec::new();
        if !self.keyword("per") {
            return Ok(out);
        }
        loop {
            let Some(p) = Place::ALL.iter().find(|p| self.keyword(p.0)) else { return self.expected("block, warp, lane or thread") };
            out.push(p.1);
            if !self.sym(",") {
                return Ok(out);
            }
        }
    }

    fn axis(&mut self) -> R<Axis> {
        let var = self.ident()?;
        if self.sym("<") {
            let end = self.bits()?;
            let unroll = self.unroll()?;
            return Ok(Axis { var, start: None, end, step: None, unroll, per: self.places()? });
        }
        self.need_keyword("in")?;
        let start = Some(self.bits()?);
        self.need_keyword("to")?;
        let end = self.bits()?;
        let step = if self.keyword("step") { Some(self.bits()?) } else { None };
        let unroll = self.unroll()?;
        Ok(Axis { var, start, end, step, unroll, per: self.places()? })
    }

    fn unroll(&mut self) -> R<u32> {
        if self.keyword("unroll") { self.whole() } else { Ok(1) }
    }

    pub(crate) fn flow_fold(&mut self) -> R<Option<Expr>> {
        let (from, span) = (self.mark(), self.span());
        let Some(Tok::Ident(w)) = self.token() else { return Ok(None) };
        let Some(word) = Word::of(w) else { return Ok(None) };
        self.back(from + 1);
        if self.sym("(")
            && let Ok(axis) = self.axis()
            && self.sym(":")
        {
            let (mut body, mut when) = (Vec::new(), None);
            let value = if self.sym("{") {
                while !self.keyword("give") {
                    body.push(self.statement()?);
                }
                let v = self.expr()?;
                if self.keyword("when") {
                    when = Some(self.expr()?);
                }
                self.need(";")?;
                self.need("}")?;
                v
            } else {
                self.expr()?
            };
            self.need(")")?;
            return Ok(Some(Expr::Spread(Box::new(Fold { word, axis, body, when, value, span }))));
        }
        self.back(from);
        Ok(None)
    }

    fn atomic(&mut self, old: Option<Name>) -> R<Stmt> {
        let word = if self.keyword("add") {
            Word::Sum
        } else if self.keyword("max") {
            Word::Max
        } else if self.keyword("min") {
            Word::Min
        } else {
            return self.expected("add, max or min");
        };
        let buf = self.ident()?;
        self.need("[")?;
        let dst = self.access(buf)?;
        self.need(",")?;
        let value = self.expr()?;
        self.need(";")?;
        Ok(Stmt::Atomic { old, word, dst, value })
    }

    fn word(&mut self) -> R<Word> {
        match self.token() {
            Some(Tok::Ident(w)) if Word::of(w).is_some_and(|w| !matches!(w, Word::ArgMax | Word::ArgMin)) => {
                let w = Word::of(w).expect("checked");
                self.back(self.mark() + 1);
                Ok(w)
            }
            _ => self.expected("sum, max or min"),
        }
    }

    fn let_(&mut self, mutable: bool) -> R<Stmt> {
        let mut names = Vec::new();
        if self.sym("(") {
            loop {
                names.push(self.ident()?);
                if !self.sym(",") {
                    break;
                }
            }
            self.need(")")?;
        } else {
            names.push(self.ident()?);
        }
        self.need("=")?;
        if names.len() == 1 && !mutable {
            let name = names[0].clone();
            if self.keyword("atomic") {
                return self.atomic(Some(name));
            }
            if self.keyword("reduce") {
                let word = self.word()?;
                self.need("(")?;
                let value = self.expr()?;
                self.need(")")?;
                self.need(";")?;
                return Ok(Stmt::Reduce { name, word, value });
            }
            let stream = self.keyword("stream");
            let from = self.mark();
            if let Ok(buf) = self.ident()
                && self.sym("[")
                && let Ok((src, width)) = self.wide_access(buf)
                && (width > 1 || stream)
                && self.sym(";")
            {
                return Ok(Stmt::Load { name, src, width, stream });
            }
            self.back(from);
            if stream {
                return self.expected("a wide read, BUFFER[AT .. +COUNT]");
            }
        }
        let value = self.expr()?;
        self.need(";")?;
        Ok(Stmt::Let { names, value, mutable })
    }

    fn wide_access(&mut self, buf: Name) -> R<(crate::ast::Access, u32)> {
        let index = self.expr()?;
        let mut more = Vec::new();
        while self.sym(",") {
            more.push(self.expr()?);
        }
        let width = if self.sym("..") {
            self.need("+")?;
            self.whole()?
        } else {
            1
        };
        self.need("]")?;
        Ok((crate::ast::Access { buf, index, more }, width))
    }

    fn statement(&mut self) -> R<Stmt> {
        let span = self.span();
        if self.keyword("let") {
            return self.let_(false);
        }
        if self.keyword("var") {
            return self.let_(true);
        }
        if self.keyword("view") {
            let name = self.ident()?;
            self.need("=")?;
            let value = self.expr()?;
            self.need(";")?;
            return Ok(Stmt::View { name, value });
        }
        if self.keyword("shared") {
            let name = self.ident()?;
            self.need(":")?;
            let ty = self.ty()?;
            let Some(sizes) = self.sizes()? else { return self.expected("the sizes of the shared array, [N]") };
            self.need(";")?;
            return Ok(Stmt::Shared { name, ty, sizes });
        }
        if self.keyword("barrier") {
            self.need(";")?;
            return Ok(Stmt::Barrier { span });
        }
        if self.keyword("atomic") {
            return self.atomic(None);
        }
        if self.keyword("scan") {
            let word = self.word()?;
            self.need("(")?;
            let axis = self.axis()?;
            self.need(":")?;
            let value = self.expr()?;
            self.need(")")?;
            self.need("->")?;
            let buf = self.ident()?;
            self.need("[")?;
            let dst = self.access(buf)?;
            self.need(";")?;
            return Ok(Stmt::Scan { word, axis, value, dst });
        }
        if self.keyword("return") {
            let mut values = vec![self.expr()?];
            while self.sym(",") {
                values.push(self.expr()?);
            }
            self.need(";")?;
            return Ok(Stmt::Return { values, span });
        }
        if self.keyword("for") {
            let axis = self.axis()?;
            return Ok(Stmt::For { axis, body: self.block_of()? });
        }
        if self.keyword("while") {
            let cond = self.expr()?;
            return Ok(Stmt::While { cond, body: self.block_of()? });
        }
        if self.keyword("if") {
            let cond = self.expr()?;
            let then = self.block_of()?;
            let mut other = Vec::new();
            if self.keyword("else") {
                other = if matches!(self.token(), Some(Tok::Ident(w)) if w == "if") { vec![self.statement()?] } else { self.block_of()? };
            }
            return Ok(Stmt::If { cond, then, other });
        }
        let Ok(name) = self.ident() else { return self.expected("a statement") };
        if self.sym("[") {
            let (dst, width) = self.wide_access(name)?;
            let add = self.sym("+=");
            if !add {
                self.need("=")?;
            }
            let mut values = vec![self.expr()?];
            while self.sym(",") {
                values.push(self.expr()?);
            }
            self.need(";")?;
            if add {
                let v = values.remove(0);
                values.insert(0, sum_of(Expr::Index(Box::new(dst.clone())), v, span));
            }
            return Ok(Stmt::Store { dst, width, values });
        }
        let add = self.sym("+=");
        if !add && !self.sym("=") {
            return self.expected("'=', '+=' or '['");
        }
        let mut value = self.expr()?;
        self.need(";")?;
        if add {
            value = sum_of(Expr::Name(name.clone()), value, span);
        }
        Ok(Stmt::Set { name, value })
    }
}
