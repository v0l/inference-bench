use crate::ast::*;
use crate::check::{PLANE_INPUTS, PLANE_PARAMS, PLANES, RowForm, accumulate_form, e4m3_pair, norm_form, paged_store, row_form};
use crate::gather::{Gather, split};
use crate::index::{Affine, Axis, Coeff, affine};
use crate::{Diagnostic, Span};
use std::collections::BTreeMap;

type R<T> = Result<T, Diagnostic>;

fn size(s: &Size) -> String {
    match s {
        Size::Int(n) => n.to_string(),
        other => format!("{:?}", other.text()),
    }
}

fn number(text: &str, span: Span) -> R<String> {
    let v: f64 = text.parse().map_err(|_| Diagnostic::new(span, format!("{text} is not a number")))?;
    Ok(format!("{v:?}"))
}

fn take_shift(a: &mut Affine, value_params: &[&str]) -> Option<String> {
    let at =
        a.terms.iter().position(|(ax, m)| ax.is_none() && m.coeff == 1 && m.syms.len() == 2 && m.syms.iter().any(|s| s == "width") && m.syms.iter().any(|s| value_params.contains(&s.as_str())))?;
    let (_, m) = a.terms.remove(at);
    m.syms.into_iter().find(|s| s != "width")
}

fn size_of(s: &Size) -> String {
    size(s)
}

fn n_span(e: &Expr) -> Span {
    e.span()
}

fn rename(e: &Expr, map: &[(&str, &str)]) -> Expr {
    match e {
        Expr::Name(n) => match map.iter().find(|(from, _)| *from == n.text) {
            Some((_, to)) => Expr::Name(Name { text: (*to).to_string(), span: n.span }),
            None => e.clone(),
        },
        Expr::Neg(x, s) => Expr::Neg(Box::new(rename(x, map)), *s),
        Expr::Bin(op, a, b, s) => Expr::Bin(*op, Box::new(rename(a, map)), Box::new(rename(b, map)), *s),
        Expr::Call(n, args) => Expr::Call(n.clone(), args.iter().map(|a| rename(a, map)).collect()),
        other => other.clone(),
    }
}

type ScanItem<'a> = (&'a Name, &'a Expr, &'a Vec<(Name, Expr)>);

fn scan_arg<'a>(args: &'a [(Name, Expr)], key: &str) -> Option<&'a Expr> {
    args.iter().find(|(k, _)| k.text == key).map(|(_, v)| v)
}

fn scan_need<'a>(args: &'a [(Name, Expr)], kind: &Name, key: &str) -> R<&'a Expr> {
    scan_arg(args, key).ok_or_else(|| Diagnostic::new(kind.span, format!("{} needs {key}", kind.text)))
}

struct Out {
    text: String,
}

impl Out {
    fn line(&mut self, s: impl AsRef<str>) {
        self.text.push_str(s.as_ref());
        self.text.push('\n');
    }

    fn stage_step(&mut self, op: &str, fields: &[(&str, String)]) {
        self.line("\n[[step]]");
        self.line(format!("op = {op:?}"));
        for (k, v) in fields {
            self.line(format!("{k} = {v}"));
        }
    }

    fn stage(&mut self, op: &str, fields: &[(&str, String)]) {
        self.line("\n[[stage]]");
        self.line(format!("op = {op:?}"));
        for (k, v) in fields {
            self.line(format!("{k} = {v}"));
        }
    }
}

struct Lower<'a> {
    k: &'a Kernel,
    width: String,
}

pub fn toml(k: &Kernel) -> R<String> {
    let k = &crate::nest::expand(k)?;
    let width = k.extent.text();
    Lower { k, width }.run()
}

impl Lower<'_> {
    fn extent(&self) -> Option<&str> {
        match &self.k.extent {
            Size::Sym(s) => Some(s),
            _ => None,
        }
    }

    fn words(&self) -> Vec<&str> {
        self.k.items.iter().filter_map(|i| if let Item::Word { name, .. } = i { Some(name.text.as_str()) } else { None }).collect()
    }

    fn render(&self, e: &Expr) -> String {
        let words = self.words();
        format!("{:?}", e.render(&|n| if words.contains(&n) { format!("${{{n}}}") } else { n.to_string() }))
    }

    fn index(&self, a: &Access) -> R<Affine> {
        affine(&a.index, self.extent())
    }

    fn coeff(&self, c: &Coeff, span: Span, what: &str) -> R<String> {
        if c.negative() {
            return Err(Diagnostic::new(span, format!("the {what} term of an index is negative: {}", c.text())));
        }
        Ok(c.render(&self.width))
    }

    fn head(&self, family: &str, out: &mut Out) {
        out.line("kind = \"kir-kernel\"");
        out.line(format!("family = {family:?}"));
        out.line(format!("name = {:?}", self.k.name.text));
        out.line(format!("threads = {}", size(&self.k.threads)));
    }

    fn args(&self, extra: &[(&str, String)], out: &mut Out) {
        out.line("\n[args]");
        out.line(format!("width = {}", size(&self.k.extent)));
        for i in &self.k.items {
            if let Item::Word { name, value } = i {
                out.line(format!("{} = {:?}", name.text, value.text));
            }
        }
        for (k, v) in extra {
            out.line(format!("{k} = {v}"));
        }
    }

    fn decls(&self, out: &mut Out) -> R<()> {
        for i in &self.k.items {
            match i {
                Item::Param { name, ty, role, mode } => {
                    out.line("\n[[param]]");
                    out.line(format!("name = {:?}", name.text));
                    match ty {
                        Type::F32 => out.line("type = \"f32\""),
                        Type::Bf16 => out.line("type = \"bf16\""),
                        Type::I32 => out.line("type = \"i32\""),
                        Type::U32 => out.line("type = \"u32\""),
                        Type::U8 => out.line("type = \"u8\""),
                        Type::F16 => out.line("type = \"f16\""),
                        Type::Stored(p) => out.line(format!("stored = {p:?}")),
                        Type::Scale(w) => out.line(format!("scale_of = {w:?}")),
                    }
                    out.line(format!("role = {:?}", role.word()));
                    out.line(format!("access = {:?}", mode.word()));
                }
                Item::Const { name, value, fold, wgsl } => {
                    out.line("\n[[const]]");
                    out.line(format!("name = {:?}", name.text));
                    if *fold {
                        out.line("fold = true");
                    }
                    if *wgsl {
                        out.line("wgsl_const = true");
                    }
                    match value {
                        ConstValue::Num(n) => out.line(format!("value = {}", number(n, name.span)?)),
                        ConstValue::Sym(s) => out.line(format!("value = {s:?}")),
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn conv(&self, out: &mut Out) -> R<()> {
        let mut call = None;
        let mut store = None;
        for item in &self.k.items {
            match item {
                Item::Let { name, rhs: Rhs::Expr(Expr::Call(n, args)), .. } if n.text == "conv" => call = Some((name, args)),
                Item::Store { dst, value } => store = Some((dst, value)),
                _ => {}
            }
        }
        let ((name, args), (dst, act)) = call.zip(store).ok_or_else(|| Diagnostic::new(self.k.span, "a conv kernel has a conv let and one store"))?;
        if name.text != "v" {
            return Err(Diagnostic::new(name.span, "the conv result is named v"));
        }
        let Expr::Index(x) = &args[0] else { return Err(Diagnostic::new(n_span(&args[0]), "conv reads a buffer: conv(x[INDEX], taps, dilation, layers)")) };
        let at = |a: &Access, what: &str| -> R<(String, String)> {
            let ix = self.index(a)?;
            let s = a.buf.span;
            if ix.coeff(Some(Axis::I)).int() != Some(1) || ix.has(Axis::Grp) {
                return Err(Diagnostic::new(s, format!("the {what} of a conv is read along i with unit step")));
            }
            Ok((self.coeff(&ix.coeff(Some(Axis::Row)), s, "row")?, self.coeff(&ix.coeff(None), s, "offset")?))
        };
        let (x_row, x_offset) = at(x, "input")?;
        let (y_row, y_offset) = at(dst, "output")?;
        let size = |e: &Expr| -> R<String> {
            let a = affine(e, self.extent())?;
            if a.terms.iter().any(|(ax, _)| ax.is_some()) {
                return Err(Diagnostic::new(e.span(), "a conv size has no axis"));
            }
            self.coeff(&a.coeff(None), e.span(), "size")
        };
        self.head("seq_conv", out);
        out.line("\n[args]");
        out.line(format!("x_row = {x_row}"));
        out.line(format!("x_offset = {x_offset}"));
        out.line(format!("channels = {}", size_of(&self.k.extent)));
        out.line(format!("taps = {}", size(&args[1])?));
        out.line(format!("dilation = {}", size(&args[2])?));
        out.line(format!("y_row = {y_row}"));
        out.line(format!("y_offset = {y_offset}"));
        out.line(format!("layers = {}", size(&args[3])?));
        out.line(format!("act = {}", self.render(act)));
        self.decls(out)
    }

    fn matvec(&self, out: &mut Out) -> R<()> {
        let (name, bound, series, span) = self
            .k
            .items
            .iter()
            .find_map(|i| if let Item::Let { name, rhs: Rhs::Series(b, e, s), .. } = i { Some((name, b, e, *s)) } else { None })
            .ok_or_else(|| Diagnostic::new(self.k.span, "a matvec kernel has a sum(k < n) let"))?;
        let Expr::Bin(BinOp::Mul, a, b, _) = series else { return Err(Diagnostic::new(span, "a sum multiplies two buffer reads")) };
        let (Expr::Index(x), Expr::Index(w)) = (&**a, &**b) else { return Err(Diagnostic::new(span, "a sum multiplies two buffer reads")) };
        if x.buf.text != "x" || w.buf.text != "w" {
            return Err(Diagnostic::new(x.buf.span, "a matvec sum reads x[...] * w[...]"));
        }
        let (dst, accumulate) = self
            .k
            .items
            .iter()
            .find_map(|i| match i {
                Item::Store { dst, value: Expr::Name(n) } if n.text == name.text => Some((dst, false)),
                Item::Store { dst, value } if accumulate_form(dst, value).is_some_and(|r| matches!(r, Expr::Name(n) if n.text == name.text)) => Some((dst, true)),
                _ => None,
            })
            .ok_or_else(|| Diagnostic::new(self.k.span, format!("a matvec kernel stores {:?}", name.text)))?;
        let (xi, wi, yi) = (self.index(x)?, self.index(w)?, self.index(dst)?);
        if xi.coeff(Some(Axis::K)).int() != Some(1) || xi.has(Axis::I) {
            return Err(Diagnostic::new(x.buf.span, "the matvec input steps by one along k"));
        }
        if yi.coeff(Some(Axis::I)).int() != Some(1) || yi.has(Axis::K) {
            return Err(Diagnostic::new(dst.buf.span, "the matvec output steps by one along i"));
        }
        let at = |a: &Access, ix: &Affine, axis: Option<Axis>, what: &str| self.coeff(&ix.coeff(axis), a.buf.span, what);
        let f = vec![
            ("inner", size(bound)),
            ("out", size(&self.k.extent)),
            ("x_row", at(x, &xi, Some(Axis::Row), "input row")?),
            ("x_head", at(x, &xi, Some(Axis::Grp), "input group")?),
            ("x_offset", at(x, &xi, None, "input offset")?),
            ("w_head", at(w, &wi, Some(Axis::Grp), "weight group")?),
            ("w_inner", at(w, &wi, Some(Axis::K), "weight inner")?),
            ("w_out", at(w, &wi, Some(Axis::I), "weight out")?),
            ("w_offset", at(w, &wi, None, "weight offset")?),
            ("y_row", at(dst, &yi, Some(Axis::Row), "output row")?),
            ("y_head", at(dst, &yi, Some(Axis::Grp), "output group")?),
            ("y_offset", at(dst, &yi, None, "output offset")?),
        ];
        self.head("head_matvec", out);
        out.line("\n[args]");
        for (k, v) in &f {
            out.line(format!("{k} = {v}"));
        }
        if accumulate {
            out.line("accumulate = true");
        }
        self.decls(out)
    }

    fn paged(&self, out: &mut Out) -> Option<R<()>> {
        let (dst, args, value) = self.k.items.iter().find_map(|i| match i {
            Item::Store { dst, value } => paged_store(dst).map(|a| (dst, a, value)),
            _ => None,
        })?;
        Some((|| {
            let Expr::Index(src) = value else { return Err(Diagnostic::new(dst.buf.span, "a paged store writes a buffer read")) };
            let ix = self.index(src)?;
            let s = src.buf.span;
            if ix.coeff(Some(Axis::I)).int() != Some(1) {
                return Err(Diagnostic::new(s, "a paged store reads along i with unit step"));
            }
            if !ix.has(Axis::Grp) {
            } else if ix.coeff(Some(Axis::Grp)).text() != "width" {
                return Err(Diagnostic::new(s, "a paged store reads one width per grp"));
            }
            let mut f = vec![
                ("src_row", self.coeff(&ix.coeff(Some(Axis::Row)), s, "row")?),
                ("src_offset", self.coeff(&ix.coeff(None), s, "offset")?),
                ("layers", self.size_expr(&args[0], "paged layers")?),
                ("rows", self.size_expr(&args[1], "paged rows")?),
                ("width", size(&self.k.extent)),
            ];
            if let Some(stride) = args.get(2) {
                f.push(("stride", self.size_expr(stride, "paged stride")?));
            }
            self.head("state_write", out);
            out.line("\n[args]");
            for (k, v) in &f {
                out.line(format!("{k} = {v}"));
            }
            self.decls(out)
        })())
    }

    fn group_norm(&self, out: &mut Out) -> Option<R<()>> {
        let params: Vec<&str> = self.k.items.iter().filter_map(|i| if let Item::Param { name, .. } = i { Some(name.text.as_str()) } else { None }).collect();
        let planes = match params.as_slice() {
            ["x", "g", "w", "out_hi", "out_lo"] => true,
            ["x", "g", "w", "y"] => false,
            _ => return None,
        };
        let lets: Vec<(&Name, &Rhs)> = self.k.items.iter().filter_map(|i| if let Item::Let { name, rhs, .. } = i { Some((name, rhs)) } else { None }).collect();
        let stores: Vec<(&Access, &Expr)> = self.k.items.iter().filter_map(|i| if let Item::Store { dst, value } = i { Some((dst, value)) } else { None }).collect();
        let consts: Vec<(&Name, &ConstValue)> = self.k.items.iter().filter_map(|i| if let Item::Const { name, value, .. } = i { Some((name, value)) } else { None }).collect();
        let [(eps_name, eps_value)] = consts.as_slice() else { return None };
        let [(dst, output)] = stores.as_slice() else { return None };
        let (xv, gv, input, tail) = match lets.as_slice() {
            [(xv, Rhs::Expr(Expr::Index(x))), (gv, Rhs::Expr(Expr::Index(g))), (a, Rhs::Expr(input)), rest @ ..] if !matches!(input, Expr::Index(_)) && rest.len() == 3 => {
                ((xv, x), (gv, g), Some((a, input)), rest)
            }
            [(xv, Rhs::Expr(Expr::Index(x))), (gv, Rhs::Expr(Expr::Index(g))), rest @ ..] if rest.len() == 3 => ((xv, x), (gv, g), None, rest),
            _ => return None,
        };
        let [(ss, Rhs::Reduce(Reduce::Sum, square, _)), (n, Rhs::Expr(norm)), (wv, Rhs::Expr(Expr::Index(w)))] = tail else { return None };
        let a = input.map_or(xv.0.text.clone(), |(a, _)| a.text.clone());
        let shaped = xv.1.buf.text == "x"
            && gv.1.buf.text == "g"
            && w.buf.text == "w"
            && square.to_string() == format!("{a} * {a}")
            && norm.to_string() == format!("{a} * rsqrt({} / width + {})", ss.text, eps_name.text)
            && dst.buf.text == if planes { "planes" } else { "y" };
        if !shaped {
            return None;
        }
        Some((|| {
            let map = [(xv.0.text.as_str(), "x"), (gv.0.text.as_str(), "g")];
            let pre = match input {
                Some((_, e)) => rename(e, &map),
                None => Expr::Name(Name { text: "x".into(), span: xv.0.span }),
            };
            let post = rename(output, &[(xv.0.text.as_str(), "x"), (gv.0.text.as_str(), "g"), (wv.text.as_str(), "w"), (n.text.as_str(), "n")]);
            let unit = |a: &Access, what: &str| -> R<Affine> {
                let ix = self.index(a)?;
                if ix.coeff(Some(Axis::I)).int() != Some(1) {
                    return Err(Diagnostic::new(a.buf.span, format!("the {what} runs along i with unit step")));
                }
                Ok(ix)
            };
            let per_group = |a: &Access, ix: &Affine| -> R<()> {
                let text = ix.coeff(Some(Axis::Grp)).text();
                if text != "width" && text != format!("({})", self.k.extent.text()) {
                    return Err(Diagnostic::new(a.buf.span, "a group norm reads one width per grp"));
                }
                Ok(())
            };
            let at = |a: &Access, ix: &Affine, axis: Option<Axis>, what: &str| self.coeff(&ix.coeff(axis), a.buf.span, what);
            let (xi, gi, yi, wi) = (unit(xv.1, "input")?, unit(gv.1, "gate")?, unit(dst, "output")?, unit(w, "weight")?);
            per_group(xv.1, &xi)?;
            per_group(gv.1, &gi)?;
            per_group(dst, &yi)?;
            let eps = match eps_value {
                ConstValue::Num(v) => number(v, eps_name.span)?,
                ConstValue::Sym(s) => format!("{s:?}"),
            };
            self.head("group_norm", out);
            out.line("\n[args]");
            for (k, v) in [
                ("width", size(&self.k.extent)),
                ("x_row", at(xv.1, &xi, Some(Axis::Row), "input row")?),
                ("x_offset", at(xv.1, &xi, None, "input offset")?),
                ("g_row", at(gv.1, &gi, Some(Axis::Row), "gate row")?),
                ("g_offset", at(gv.1, &gi, None, "gate offset")?),
                ("w_group", at(w, &wi, Some(Axis::Grp), "weight group")?),
                ("out_row", at(dst, &yi, Some(Axis::Row), "output row")?),
                ("eps", eps),
                ("input", format!("{:?}", pre.to_string())),
                ("output", format!("{:?}", post.to_string())),
            ] {
                out.line(format!("{k} = {v}"));
            }
            self.decls(out)
        })())
    }

    fn head_kernel(&self, out: &mut Out) -> R<()> {
        self.head("head", out);
        out.line("\n[args]");
        out.line(format!("width = {}", size(&self.k.extent)));
        self.decls(out)?;
        let checked = |e: &Expr| -> R<String> {
            let text = e.to_string();
            kir::stmt::Ex::parse(&text).map_err(|m| Diagnostic::new(e.span(), m))?;
            Ok(format!("{text:?}"))
        };
        for item in &self.k.items {
            if let Item::Symbol { name, ty, table, pad, default } = item {
                out.line("\n[[symbol]]");
                out.line(format!("name = {:?}", name.text));
                out.line(format!("ty = {:?}", ty.word()));
                if *table {
                    out.line("table = true");
                    if *pad > 0 {
                        out.line(format!("pad = {pad}"));
                    }
                }
                if let Some(d) = default {
                    out.line(format!("default = {}", if d == "true" || d == "false" || *ty != SymTy::F32 { d.clone() } else { number(d, name.span)? }));
                }
            }
        }
        for item in &self.k.items {
            let (when, item) = match item {
                Item::Guard { when, item } => (Some(when), &**item),
                other => (None, other),
            };
            let mut fields: Vec<(&str, String)> = Vec::new();
            let op = match item {
                Item::Require { cond } => {
                    fields.push(("expr", checked(cond)?));
                    "require"
                }
                Item::Let { name, rhs: Rhs::Expr(e), .. } => {
                    fields.push(("name", format!("{:?}", name.text)));
                    fields.push(("expr", checked(e)?));
                    "let"
                }
                Item::Let { name, rhs: Rhs::Reduce(r, e, _), .. } => {
                    fields.push(("name", format!("{:?}", name.text)));
                    fields.push(("expr", checked(e)?));
                    if *r == Reduce::Max { "reduce_max" } else { "reduce_sum" }
                }
                Item::Store { dst, value } => {
                    fields.push(("dst", format!("{:?}", dst.buf.text)));
                    fields.push(("index", checked(&dst.index)?));
                    fields.push(("expr", checked(value)?));
                    "store"
                }
                _ => continue,
            };
            if let Some(w) = when {
                fields.push(("when", checked(w)?));
            }
            out.stage_step(op, &fields);
        }
        Ok(())
    }

    fn scan(&self, out: &mut Out) -> R<()> {
        let text = |e: &Expr| e.to_string();
        let quoted = |e: &Expr| match e {
            Expr::Num(n, _) if n.parse::<i64>().is_ok() => n.clone(),
            other => format!("{:?}", other.to_string()),
        };
        let scans: Vec<ScanItem> = self.k.items.iter().filter_map(|i| if let Item::Scan { kind, first: Some(f), args } = i { Some((kind, f, args)) } else { None }).collect();
        let find = |kind: &str| scans.iter().find(|(k, _, _)| k.text == kind);
        let arg = scan_arg;
        let need = scan_need;
        self.head("scan_attention", out);
        if let (Some((kk, kw, ka)), Some((vk, vw, va)), Some((ok, orow, oa))) = (find("keys"), find("values"), find("output")) {
            out.line("\n[geometry]");
            out.line(format!("k_width = {}", quoted(kw)));
            out.line(format!("kv_rows = {}", quoted(need(ka, kk, "rows")?)));
            out.line(format!("layers = {}", quoted(need(ka, kk, "layers")?)));
            out.line(format!("v_stride = {}", quoted(need(va, vk, "stride")?)));
            out.line(format!("v_offset = {}", arg(va, "offset").map_or("0".to_string(), quoted)));
            out.line(format!("v_width = {}", quoted(vw)));
            out.line(format!("out_row = {}", quoted(orow)));
            out.line(format!("out_head = {}", quoted(need(oa, ok, "head")?)));
            out.line(format!("out_offset = {}", arg(oa, "offset").map_or("0".to_string(), quoted)));
        }
        for kind in ["blocks", "peers", "near"] {
            if let Some((_, first, args)) = find(kind) {
                out.line(format!("\n[{kind}]"));
                let lead = if kind == "blocks" { "cache" } else { "keys" };
                out.line(format!("{lead} = {}", quoted(first)));
                for (k, v) in args.iter() {
                    out.line(format!("{} = {}", k.text, quoted(v)));
                }
            }
        }
        for (kind, first, args) in &scans {
            if kind.text == "query" {
                out.line("\n[[query]]");
                out.line(format!("src = {}", quoted(first)));
                for (k, v) in args.iter() {
                    out.line(format!("{} = {}", k.text, quoted(v)));
                }
            }
        }
        self.decls(out)?;
        for item in &self.k.items {
            match item {
                Item::Let { name, rhs: Rhs::Expr(e), .. } => out.stage("epilogue", &[("name", format!("{:?}", name.text)), ("expr", self.render(e))]),
                Item::Scan { kind, first: Some(first), args } => match kind.text.as_str() {
                    "mask" => out.stage("mask", &[("expr", self.render(first))]),
                    "select" => {
                        let row = need(args, kind, "row")?;
                        out.stage("select_from", &[("index", format!("{:?}", text(first))), ("row", quoted(row))]);
                    }
                    "softmax" => {
                        let mut f = vec![("value", format!("{:?}", text(first)))];
                        if let Some(sink) = arg(args, "sink") {
                            f.push(("sink", format!("{:?}", text(sink))));
                        }
                        out.stage("online_softmax", &f);
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        Ok(())
    }

    fn run(&self) -> R<String> {
        let mut out = Out { text: String::new() };
        if self.k.shape == Shape::Head {
            self.head_kernel(&mut out)?;
            return Ok(out.text);
        }
        if self.k.shape == Shape::Scan {
            self.scan(&mut out)?;
            return Ok(out.text);
        }
        if let Some(done) = self.paged(&mut out) {
            done?;
            return Ok(out.text);
        }
        if self.k.items.iter().any(|i| matches!(i, Item::Let { rhs: Rhs::Series(..), .. })) {
            self.matvec(&mut out)?;
            return Ok(out.text);
        }
        if self.k.items.iter().any(|i| matches!(i, Item::Let { rhs: Rhs::Expr(Expr::Call(n, _)), .. } if n.text == "conv")) {
            self.conv(&mut out)?;
            return Ok(out.text);
        }
        if let Some((dst, form)) = self.k.items.iter().find_map(|i| if let Item::Store { dst, value } = i { row_form(value).map(|f| (dst, f)) } else { None }) {
            self.row_family(dst, form, &mut out)?;
            return Ok(out.text);
        }
        match self.k.shape {
            Shape::Group => match self.k.items.iter().find_map(|i| if let Item::Store { dst, value } = i { norm_form(value).map(|n| (dst, n)) } else { None }) {
                Some((dst, (_, eps, w))) => self.norm(dst, eps, w, &mut out)?,
                None => match self.group_norm(&mut out) {
                    Some(done) => done?,
                    None => self.group(&mut out)?,
                },
            },
            Shape::Nest => return Err(Diagnostic::new(self.k.span, "a nest kernel lowers through its named axes")),
            Shape::Row | Shape::Element | Shape::Scan | Shape::Head => {
                if let Some(done) = self.segment_norm(&mut out) {
                    done?;
                } else {
                    self.compose(&mut out)?;
                }
            }
        }
        Ok(out.text)
    }

    fn segment_norm(&self, out: &mut Out) -> Option<R<()>> {
        if self.k.shape != Shape::Row || self.k.items.iter().any(|i| matches!(i, Item::Address { .. })) {
            return None;
        }
        let params: Vec<&str> = self.k.items.iter().filter_map(|i| if let Item::Param { name, .. } = i { Some(name.text.as_str()) } else { None }).collect();
        if params != ["x", "weight", "out"] {
            return None;
        }
        let lets: Vec<(&Name, &Rhs)> = self.k.items.iter().filter_map(|i| if let Item::Let { name, rhs, .. } = i { Some((name, rhs)) } else { None }).collect();
        let stores: Vec<(&Access, &Expr)> = self.k.items.iter().filter_map(|i| if let Item::Store { dst, value } = i { Some((dst, value)) } else { None }).collect();
        let consts: Vec<(&Name, &ConstValue)> = self.k.items.iter().filter_map(|i| if let Item::Const { name, value, .. } = i { Some((name, value)) } else { None }).collect();
        let (
            [(v, Rhs::Expr(Expr::Index(first))), (total, Rhs::Reduce(Reduce::Sum, square, _)), (inv, Rhs::Expr(norm)), (xv, Rhs::Expr(Expr::Index(again))), (w, Rhs::Expr(Expr::Index(weight)))],
            [(dst, value)],
        ) = (lets.as_slice(), stores.as_slice())
        else {
            return None;
        };
        let at = first.index.to_string();
        let norm = norm.to_string();
        let eps = norm.strip_prefix(&format!("rsqrt({} / width + ", total.text)).and_then(|r| r.strip_suffix(')'))?;
        let same = first.buf.text == "x"
            && again.buf.text == "x"
            && again.index.to_string() == at
            && weight.buf.text == "weight"
            && weight.index.to_string() == "i"
            && dst.buf.text == "out"
            && dst.index.to_string() == at
            && square.to_string() == format!("{0} * {0}", v.text)
            && value.to_string() == format!("{} * ({} * {})", w.text, xv.text, inv.text);
        if !same || consts.len() > 1 {
            return None;
        }
        Some((|| {
            let ix = self.index(first)?;
            if ix.coeff(Some(Axis::I)).int() != Some(1) || ix.has(Axis::Grp) {
                return Err(Diagnostic::new(first.buf.span, "a segment norm runs over i with unit step"));
            }
            let eps = match consts.first() {
                Some((n, ConstValue::Num(v))) if n.text == eps => number(v, n.span)?,
                Some((n, ConstValue::Sym(s))) if n.text == eps => format!("{s:?}"),
                None => number(eps, first.buf.span)?,
                _ => return Err(Diagnostic::new(first.buf.span, "the segment norm eps is a number or a const")),
            };
            self.head("rmsnorm_segment", out);
            out.line("\n[args]");
            out.line(format!("width = {}", size(&self.k.extent)));
            out.line(format!("stride = {}", self.coeff(&ix.coeff(Some(Axis::Row)), first.buf.span, "row")?));
            out.line(format!("start = {}", self.coeff(&ix.coeff(None), first.buf.span, "offset")?));
            out.line(format!("eps = {eps}"));
            Ok(())
        })())
    }

    fn size_expr(&self, e: &Expr, what: &str) -> R<String> {
        let a = affine(e, self.extent())?;
        if a.terms.iter().any(|(ax, _)| ax.is_some()) {
            return Err(Diagnostic::new(e.span(), format!("the {what} is a size with no axis")));
        }
        self.coeff(&a.coeff(None), e.span(), what)
    }

    fn number_expr(&self, e: &Expr, what: &str) -> R<String> {
        match e {
            Expr::Num(n, s) => number(n, *s),
            Expr::Name(n) => Ok(format!("{:?}", n.text)),
            other => Err(Diagnostic::new(other.span(), format!("the {what} is a number or a model symbol"))),
        }
    }

    fn row_family(&self, dst: &Access, form: RowForm, out: &mut Out) -> R<()> {
        let s = dst.buf.span;
        let place = |a: &Access| -> R<Vec<(&str, String)>> {
            let ix = self.index(a)?;
            if ix.coeff(Some(Axis::I)).int() != Some(1) {
                return Err(Diagnostic::new(a.buf.span, "a row family runs over i with unit step"));
            }
            Ok(vec![("row", self.coeff(&ix.coeff(Some(Axis::Row)), s, "row")?), ("head", self.coeff(&ix.coeff(Some(Axis::Grp)), s, "group")?), ("offset", ix.coeff(None).render(&self.width))])
        };
        let (family, fields) = match form {
            RowForm::Rope { at, rot, style, invert, trig } => {
                let mut f = place(at)?;
                f.push(("rot", self.size_expr(rot, "rope span")?));
                f.push(("style", format!("{:?}", style.text)));
                if invert {
                    f.push(("invert", "true".into()));
                }
                if let Some((theta, angles)) = trig {
                    f.push(("theta", format!("{:?}", theta.text)));
                    f.push(("angles", format!("{:?}", angles.text)));
                }
                ("span_rope", f)
            }
            RowForm::LayerNorm { at, eps, .. } => {
                let mut f = vec![("width", size(&self.k.extent))];
                f.extend(place(at)?);
                f.push(("eps", self.number_expr(eps, "layer_norm eps")?));
                ("layernorm_segment", f)
            }
            RowForm::Pool { rot, layers, raw_width, gate_offset, eps } => {
                let f = vec![
                    ("dim", size(&self.k.extent)),
                    ("rot", self.size_expr(rot, "pool rotary span")?),
                    ("layers", self.size_expr(layers, "pool layers")?),
                    ("raw_width", self.size_expr(raw_width, "pool raw width")?),
                    ("gate_offset", self.size_expr(gate_offset, "pool gate offset")?),
                    ("eps", self.number_expr(eps, "pool eps")?),
                ];
                ("block_pool", f)
            }
        };
        self.head(family, out);
        out.line("\n[args]");
        for (k, v) in &fields {
            out.line(format!("{k} = {v}"));
        }
        self.decls(out)
    }

    fn norm(&self, dst: &Access, eps: &Expr, w: Option<&Access>, out: &mut Out) -> R<()> {
        let a = self.index(dst)?;
        if a.coeff(Some(Axis::I)).int() != Some(1) {
            return Err(Diagnostic::new(dst.buf.span, "rms_norm runs over i with unit step: the index has i once"));
        }
        if let Some(w) = w
            && self.index(w)? != affine(&Expr::Name(Name { text: "i".into(), span: w.buf.span }), None)?
        {
            return Err(Diagnostic::new(w.buf.span, "the rms_norm weight is read at [i]"));
        }
        let eps = match eps {
            Expr::Num(n, s) => number(n, *s)?,
            Expr::Name(n) => format!("{:?}", n.text),
            other => return Err(Diagnostic::new(other.span(), "the rms_norm eps is a number or a model symbol")),
        };
        let s = dst.buf.span;
        let fields = [
            ("row", self.coeff(&a.coeff(Some(Axis::Row)), s, "row")?),
            ("head", self.coeff(&a.coeff(Some(Axis::Grp)), s, "group")?),
            ("offset", self.coeff(&a.coeff(None), s, "offset")?),
            ("eps", eps),
        ];
        self.head("head_rms", out);
        self.args(&fields, out);
        self.decls(out)
    }

    fn group(&self, out: &mut Out) -> R<()> {
        self.head("group_map", out);
        self.args(&[], out);
        self.decls(out)?;
        let mut elements: Vec<&str> = Vec::new();
        let value_params: Vec<&str> = self.k.items.iter().filter_map(|i| if let Item::Param { name, role: Role::Value, .. } = i { Some(name.text.as_str()) } else { None }).collect();
        let at = |a: &Affine, s: Span, fields: &mut Vec<(&str, String)>, shift: bool| -> R<()> {
            let mut a = a.clone();
            if shift && let Some(p) = take_shift(&mut a, &value_params) {
                fields.push(("shift", format!("{p:?}")));
            }
            for (key, axis, what) in [("row", Some(Axis::Row), "row"), ("head", Some(Axis::Grp), "group"), ("offset", None, "offset")] {
                let c = a.coeff(axis);
                if !c.is_zero() {
                    fields.push((key, self.coeff(&c, s, what)?));
                }
            }
            let step = a.coeff(Some(Axis::I));
            if !step.is_zero() && step.int() != Some(1) {
                fields.push(("step", self.coeff(&step, s, "i")?));
            }
            Ok(())
        };
        for item in &self.k.items {
            match item {
                Item::Let { name, rhs: Rhs::Expr(Expr::Index(a)), .. } => {
                    let (rest, gather) = split(&a.index)?;
                    let planes = a.buf.text == PLANES;
                    let src = if planes { PLANE_INPUTS[0] } else { a.buf.text.as_str() };
                    let mut f = vec![("name", format!("{:?}", name.text)), ("src", format!("{src:?}"))];
                    if planes {
                        f.push(("lo", format!("{:?}", PLANE_INPUTS[1])));
                    }
                    if let Some(g) = gather {
                        let op = self.gather(&g, &affine(&rest, self.extent())?, a.buf.span, &mut f)?;
                        elements.push(&name.text);
                        out.stage(op, &f);
                        continue;
                    }
                    let ix = self.index(a)?;
                    at(&ix, a.buf.span, &mut f, true)?;
                    if ix.has(Axis::I) {
                        elements.push(&name.text);
                        out.stage(if planes { "planes_load" } else { "load" }, &f);
                    } else {
                        out.stage("pick", &f);
                    }
                }
                Item::Let { name, rhs: Rhs::Expr(e), .. } => {
                    let mut names = Vec::new();
                    e.walk(&mut |x| {
                        if let Expr::Name(n) = x {
                            names.push(n.text.clone());
                        }
                    });
                    let element = names.iter().any(|n| elements.contains(&n.as_str()));
                    if element {
                        elements.push(&name.text);
                    }
                    out.stage(if element { "value" } else { "scalar" }, &[("name", format!("{:?}", name.text)), ("expr", self.render(e))]);
                }
                Item::Let { name, rhs: Rhs::Reduce(op, e, _), .. } => {
                    out.stage(if *op == Reduce::Sum { "sum" } else { "max" }, &[("name", format!("{:?}", name.text)), ("expr", self.render(e))]);
                }
                Item::Store { dst, value } => {
                    let ix = self.index(dst)?;
                    if let Some((first, second)) = e4m3_pair(value) {
                        let mut f = vec![("dst", format!("{:?}", dst.buf.text)), ("value", self.render(first)), ("second", self.render(second))];
                        at(&ix, dst.buf.span, &mut f, false)?;
                        out.stage("e4m3", &f);
                        continue;
                    }
                    let planes = dst.buf.text == PLANES;
                    let mut f = if planes { vec![("value", self.render(value))] } else { vec![("dst", format!("{:?}", dst.buf.text)), ("value", self.render(value))] };
                    at(&ix, dst.buf.span, &mut f, false)?;
                    out.stage(
                        if planes {
                            "planes"
                        } else if ix.has(Axis::I) {
                            "store"
                        } else {
                            "put"
                        },
                        &f,
                    );
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn gather(&self, g: &Gather, rest: &Affine, s: Span, f: &mut Vec<(&'static str, String)>) -> R<&'static str> {
        let ix = self.index(&g.index)?;
        let scale = match &g.scale {
            Some(e) => affine(e, self.extent())?,
            None => affine(&Expr::Num("1".into(), s), None)?,
        };
        if scale.terms.iter().any(|(a, _)| a.is_some()) {
            return Err(Diagnostic::new(s, "the size an index is multiplied by has no axis"));
        }
        let scale = scale.coeff(None);
        let by_row = !ix.has(Axis::Grp);
        let zero = |a: &Affine, axes: &[Axis]| axes.iter().all(|x| !a.has(*x));
        if rest.coeff(Some(Axis::I)).int() != Some(1) || !zero(rest, &[Axis::Row]) {
            return Err(Diagnostic::new(s, "a gathered row is read along i with unit step, past the indexed term"));
        }
        if by_row {
            if ix.coeff(Some(Axis::Row)).int() != Some(1) || ix.terms.len() != 1 {
                return Err(Diagnostic::new(s, "an index buffer is read at [row] or [row * R + grp]"));
            }
            f.push(("row", self.coeff(&scale, s, "row")?));
            let head = rest.coeff(Some(Axis::Grp));
            if !head.is_zero() {
                f.push(("head", self.coeff(&head, s, "group")?));
            }
        } else {
            let grp = ix.coeff(Some(Axis::Grp));
            if grp.int() != Some(1) || !zero(&ix, &[Axis::I]) || !ix.coeff(None).is_zero() || !zero(rest, &[Axis::Grp]) {
                return Err(Diagnostic::new(s, "an index buffer is read at [row] or [row * R + grp]"));
            }
            let row = ix.coeff(Some(Axis::Row));
            if !row.is_zero() {
                f.push(("row", self.coeff(&row, s, "row")?));
            }
            f.push(("head", self.coeff(&scale, s, "group")?));
        }
        let offset = rest.coeff(None);
        if !offset.is_zero() {
            f.push(("offset", self.coeff(&offset, s, "offset")?));
        }
        f.push(("index", format!("{:?}", g.index.buf.text)));
        if let Some(l) = &g.limit {
            let l = affine(l, self.extent())?;
            if l.terms.iter().any(|(a, _)| a.is_some()) {
                return Err(Diagnostic::new(s, "a limit is a size"));
            }
            f.push(("limit", self.coeff(&l.coeff(None), s, "limit")?));
        }
        Ok(if by_row { "gather_row" } else { "gather" })
    }

    fn held(&self, dst: &Access, value: &Expr, values: &[&str], out: &mut Out) -> R<String> {
        Ok(match value {
            Expr::Name(n) if values.contains(&n.text.as_str()) => n.text.clone(),
            e => {
                let held = format!("{}_value", dst.buf.text);
                if values.contains(&held.as_str()) {
                    return Err(Diagnostic::new(dst.buf.span, format!("the store needs a value named {held:?}, which the kernel already defines")));
                }
                out.stage("epilogue", &[("name", format!("{held:?}")), ("expr", self.render(e))]);
                held
            }
        })
    }

    fn indexed(&self, a: &Access) -> R<Option<(bool, String)>> {
        let (rest, gather) = split(&a.index)?;
        let Some(g) = gather else { return Ok(None) };
        let s = a.buf.span;
        let by_row = matches!(&g.index.index, Expr::Name(n) if n.text == "row");
        if !by_row || g.limit.is_some() {
            return Err(Diagnostic::new(s, "a compose index buffer is read at [row] with no limit"));
        }
        let r = affine(&rest, self.extent())?;
        let wide = match &g.scale {
            Some(Expr::Name(n)) if n.text == "width" => true,
            None => false,
            Some(_) => return Err(Diagnostic::new(s, "a compose indexed row is scaled by width")),
        };
        let unit = r.coeff(Some(Axis::I)).int() == Some(1) && r.terms.len() == 1;
        if wide != unit || (!wide && !r.terms.is_empty()) {
            return Err(Diagnostic::new(s, "a compose indexed access is idx[row] * width + i or idx[row]"));
        }
        Ok(Some((wide, g.index.buf.text.clone())))
    }

    fn compose(&self, out: &mut Out) -> R<()> {
        let mut rows: BTreeMap<String, (String, Span)> = BTreeMap::new();
        let mut offsets: BTreeMap<String, (String, Span)> = BTreeMap::new();
        let mut per_row: Vec<(String, String)> = Vec::new();
        let mut strides: BTreeMap<String, String> = BTreeMap::new();
        let mut offset: BTreeMap<String, String> = BTreeMap::new();
        let mut tiles: Vec<Option<(String, String)>> = Vec::new();
        let accesses: Vec<&Access> = self
            .k
            .items
            .iter()
            .filter_map(|i| match i {
                Item::Let { rhs: Rhs::Expr(Expr::Index(a)), .. } => Some(&**a),
                Item::Store { dst, .. } => Some(dst),
                _ => None,
            })
            .collect();
        for a in accesses.iter().filter(|a| matches!(self.indexed(a), Ok(None))) {
            let s = a.buf.span;
            let ix = self.index(a)?;
            let planes = a.buf.text == PLANES;
            let bufs: Vec<String> = if planes { PLANE_PARAMS.iter().map(|p| p.to_string()).collect() } else { vec![a.buf.text.clone()] };
            let row = ix.coeff(Some(Axis::Row));
            let row_text = row.text();
            for buf in &bufs {
                match rows.get(buf) {
                    Some((t, _)) if *t != row_text => return Err(Diagnostic::new(s, format!("{buf:?} is read with row term {row_text} here and {t} before; one buffer advances by one row step"))),
                    Some(_) => {}
                    None => {
                        rows.insert(buf.clone(), (row_text.clone(), s));
                        if !row.is_zero() {
                            match row.without("width").and_then(|m| m.int()) {
                                Some(m) if m > 0 => per_row.push((buf.clone(), if m == 1 { buf.clone() } else { format!("{buf}*{m}") })),
                                _ => {
                                    strides.insert(buf.clone(), self.coeff(&row, s, "row")?);
                                }
                            }
                        }
                    }
                }
            }
            let step = ix.coeff(Some(Axis::I));
            let broadcast = step.is_zero() && ix.coeff(None).is_zero();
            let step = match step.int() {
                Some(0) if broadcast => 1,
                Some(n) if n > 0 => n,
                _ => return Err(Diagnostic::new(s, format!("the i term of an index is a positive whole number, not {}", step.text()))),
            };
            let c = ix.coeff(None);
            let (tile, rest) = match c.int() {
                _ if broadcast => (Some(("\"(width):(0)\"".to_string(), "[\"i\"]".to_string())), String::from("0")),
                Some(c) if step > 1 && (0..step).contains(&c) => (Some((format!("\"(width,{step}):({step},1)\""), format!("[\"i\", \"{c}\"]"))), String::from("0")),
                _ if step > 1 => return Err(Diagnostic::new(s, format!("a strided index {step} * i takes a whole offset below {step}"))),
                _ => (None, c.text()),
            };
            for buf in &bufs {
                match offsets.get(buf) {
                    Some((t, _)) if *t != rest => return Err(Diagnostic::new(s, format!("{buf:?} is read at offset {rest} here and {t} before; one buffer has one row offset"))),
                    Some(_) => {}
                    None => {
                        offsets.insert(buf.clone(), (rest.clone(), s));
                        if !c.is_zero() && tile.is_none() {
                            offset.insert(buf.clone(), self.coeff(&c, s, "offset")?);
                        }
                    }
                }
            }
            tiles.push(tile);
        }
        let order: Vec<&str> = self.k.items.iter().filter_map(|i| if let Item::Param { name, .. } = i { Some(name.text.as_str()) } else { None }).collect();
        per_row.sort_by_key(|(b, _)| order.iter().position(|o| o == b));
        self.head("compose", out);
        self.args(&[], out);
        out.line("\n[rows]");
        out.line(format!("iter = {:?}", if self.k.shape == Shape::Row { "block" } else { "grid" }));
        out.line(format!("address = {:?}", if self.k.items.iter().any(|i| matches!(i, Item::Address { .. })) { "base" } else { "advance" }));
        out.line(format!("per_row = [{}]", per_row.iter().map(|(_, p)| format!("{p:?}")).collect::<Vec<_>>().join(", ")));
        if !strides.is_empty() {
            out.line("\n[rows.stride]");
            for (b, v) in &strides {
                out.line(format!("{b} = {v}"));
            }
        }
        if !offset.is_empty() {
            out.line("\n[rows.offset]");
            for (b, v) in &offset {
                out.line(format!("{b} = {v}"));
            }
        }
        self.decls(out)?;
        let mut tiles = tiles.into_iter();
        let values: Vec<&str> = self.k.items.iter().filter_map(|i| if let Item::Let { name, .. } = i { Some(name.text.as_str()) } else { None }).collect();
        let mat = |keep: Keep, f: &mut Vec<(&str, String)>| match keep {
            Keep::No => {}
            Keep::Both => f.push(("materialize", "\"both\"".into())),
            Keep::Cuda => f.push(("materialize", "\"cuda\"".into())),
            Keep::Wgsl => f.push(("materialize", "\"wgsl\"".into())),
        };
        let tile = |t: Option<(String, String)>, f: &mut Vec<(&str, String)>| {
            if let Some((layout, at)) = t {
                f.push(("layout", layout));
                f.push(("at", at));
            }
        };
        for item in &self.k.items {
            match item {
                Item::Let { name, rhs: Rhs::Expr(Expr::Name(n)), .. } if n.text == "i" => out.stage("index", &[("name", format!("{:?}", name.text))]),
                Item::Let { name, rhs: Rhs::Expr(Expr::Index(a)), .. } if self.indexed(a)?.is_some() => {
                    let (wide, index) = self.indexed(a)?.expect("indexed");
                    out.stage(if wide { "gather" } else { "lookup" }, &[("name", format!("{:?}", name.text)), ("src", format!("{:?}", a.buf.text)), ("index", format!("{index:?}"))]);
                }
                Item::Store { dst, value } if self.indexed(dst)?.is_some() => {
                    let (_, index) = self.indexed(dst)?.expect("indexed");
                    let value = self.held(dst, value, &values, out)?;
                    out.stage("scatter", &[("dst", format!("{:?}", dst.buf.text)), ("value", format!("{value:?}")), ("index", format!("{index:?}"))]);
                }
                Item::Let { keep, name, rhs: Rhs::Expr(Expr::Index(a)) } => {
                    let mut f = vec![("name", format!("{:?}", name.text)), ("src", format!("{:?}", a.buf.text))];
                    tile(tiles.next().flatten(), &mut f);
                    mat(*keep, &mut f);
                    out.stage("tile_load", &f);
                }
                Item::Let { keep, name, rhs: Rhs::Expr(e) } => {
                    let mut f = vec![("name", format!("{:?}", name.text)), ("expr", self.render(e))];
                    mat(*keep, &mut f);
                    out.stage("epilogue", &f);
                }
                Item::Let { name, rhs: Rhs::Reduce(_, e, _), .. } => out.stage("block_sum", &[("name", format!("{:?}", name.text)), ("expr", self.render(e))]),
                Item::Store { dst, value } => {
                    let value = self.held(dst, value, &values, out)?;
                    let mut f = if dst.buf.text == PLANES {
                        vec![("dst", format!("{:?}", PLANE_PARAMS[0])), ("lo", format!("{:?}", PLANE_PARAMS[1])), ("value", format!("{value:?}"))]
                    } else {
                        vec![("dst", format!("{:?}", dst.buf.text)), ("value", format!("{value:?}"))]
                    };
                    tile(tiles.next().flatten(), &mut f);
                    out.stage(if dst.buf.text == PLANES { "split_store" } else { "tile_store" }, &f);
                }
                _ => {}
            }
        }
        Ok(())
    }
}
