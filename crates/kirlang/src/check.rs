use crate::ast::*;
use crate::index::Axis;
use crate::{Diagnostic, Span};

const GPU_NAMES: [&str; 9] = ["blockIdx", "threadIdx", "blockDim", "gridDim", "warp", "lane", "subgroup", "warpSize", "__syncthreads"];

const AXES: [&str; 4] = ["i", "row", "grp", "width"];

pub const PLANES: &str = "planes";

pub const PLANE_PARAMS: [&str; 2] = ["out_hi", "out_lo"];

pub const PLANE_INPUTS: [&str; 2] = ["in_hi", "in_lo"];

pub const PACK_E4M3: &str = "pack_e4m3";

pub fn e4m3_pair(value: &Expr) -> Option<(&Expr, &Expr)> {
    match value {
        Expr::Call(n, args) if n.text == PACK_E4M3 && args.len() == 2 => Some((&args[0], &args[1])),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Def {
    Param(Mode, Role),
    Const,
    Word,
    Value,
}

struct Scope<'a> {
    kernel: &'a Kernel,
    defs: Vec<(String, Def)>,
    errors: Vec<Diagnostic>,
    stored: Vec<String>,
    in_series: bool,
}

pub fn accumulate_form<'a>(dst: &Access, value: &'a Expr) -> Option<&'a Expr> {
    match value {
        Expr::Bin(BinOp::Add, l, r, _) => match &**l {
            Expr::Index(a) if a.buf.text == dst.buf.text && a.index.to_string() == dst.index.to_string() => Some(r),
            _ => None,
        },
        _ => None,
    }
}

pub fn check(m: &Module) -> Vec<Diagnostic> {
    let mut errors = Vec::new();
    for (n, k) in m.kernels.iter().enumerate() {
        if m.kernels[..n].iter().any(|o| o.name.text == k.name.text) {
            errors.push(Diagnostic::new(k.name.span, format!("kernel {:?} is defined twice", k.name.text)));
        }
        let expanded = match k.shape {
            Shape::Nest | Shape::Flow => None,
            _ => match crate::nest::expand(k) {
                Ok(k) => Some(k),
                Err(e) => {
                    errors.push(e);
                    continue;
                }
            },
        };
        let k = expanded.as_ref().unwrap_or(k);
        let mut s = Scope {
            kernel: k,
            defs: Vec::new(),
            errors: Vec::new(),
            stored: k.items.iter().filter_map(|i| if let Item::Store { dst, .. } = i { Some(dst.buf.text.clone()) } else { None }).collect(),
            in_series: false,
        };
        s.kernel();
        errors.extend(s.errors);
    }
    errors
}

pub const ROPE: &str = "rope";
pub const ROPE_INVERSE: &str = "rope_inverse";
pub const LAYER_NORM: &str = "layer_norm";
pub const BLOCK_POOL: &str = "block_pool";
pub const PAGED: &str = "paged";

pub fn paged_store(dst: &Access) -> Option<&[Expr]> {
    match &dst.index {
        Expr::Call(n, args) if n.text == PAGED => Some(args),
        _ => None,
    }
}

pub enum RowForm<'a> {
    Rope { at: &'a Access, rot: &'a Expr, style: &'a Name, invert: bool, trig: Option<(&'a Name, &'a Name)> },
    LayerNorm { at: &'a Access, eps: &'a Expr, w: &'a Access, b: &'a Access },
    Pool { rot: &'a Expr, layers: &'a Expr, raw_width: &'a Expr, gate_offset: &'a Expr, eps: &'a Expr },
}

pub fn row_form(value: &Expr) -> Option<RowForm<'_>> {
    match value {
        Expr::Call(n, args) if n.text == ROPE || n.text == ROPE_INVERSE => match args.as_slice() {
            [Expr::Index(at), rot, Expr::Name(style)] => Some(RowForm::Rope { at, rot, style, invert: n.text == ROPE_INVERSE, trig: None }),
            [Expr::Index(at), rot, Expr::Name(style), Expr::Name(theta), Expr::Name(angles)] => Some(RowForm::Rope { at, rot, style, invert: n.text == ROPE_INVERSE, trig: Some((theta, angles)) }),
            _ => None,
        },
        Expr::Call(n, args) if n.text == BLOCK_POOL => match args.as_slice() {
            [rot, layers, raw_width, gate_offset, eps] => Some(RowForm::Pool { rot, layers, raw_width, gate_offset, eps }),
            _ => None,
        },
        Expr::Bin(BinOp::Add, l, r, _) => match (&**l, &**r) {
            (Expr::Bin(BinOp::Mul, n, w, _), Expr::Index(b)) => match (&**n, &**w) {
                (Expr::Call(f, args), Expr::Index(w)) if f.text == LAYER_NORM => match args.as_slice() {
                    [Expr::Index(at), eps] => Some(RowForm::LayerNorm { at, eps, w, b }),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

pub fn norm_form(value: &Expr) -> Option<(&Access, &Expr, Option<&Access>)> {
    fn norm(e: &Expr) -> Option<(&Access, &Expr)> {
        match e {
            Expr::Call(n, args) if n.text == "rms_norm" && args.len() == 2 => match &args[0] {
                Expr::Index(a) => Some((&**a, &args[1])),
                _ => None,
            },
            _ => None,
        }
    }
    if let Some((a, eps)) = norm(value) {
        return Some((a, eps, None));
    }
    match value {
        Expr::Bin(BinOp::Mul, l, r, _) => match (norm(l), &**r) {
            (Some((a, eps)), Expr::Index(w)) => Some((a, eps, Some(&**w))),
            _ => None,
        },
        _ => None,
    }
}

impl Scope<'_> {
    fn err(&mut self, span: Span, msg: impl Into<String>) {
        self.errors.push(Diagnostic::new(span, msg));
    }

    fn def(&self, n: &str) -> Option<Def> {
        self.defs.iter().find(|(m, _)| m == n).map(|(_, d)| *d)
    }

    fn gpu(&mut self, n: &Name) -> bool {
        if GPU_NAMES.contains(&n.text.as_str()) {
            self.err(n.span, format!("{} names the GPU; the target decides the launch", n.text));
            return true;
        }
        false
    }

    fn define(&mut self, n: &Name, d: Def) {
        if self.gpu(n) {
            return;
        }
        if AXES.contains(&n.text.as_str()) || n.text == "rms_norm" || n.text == ROPE || n.text == ROPE_INVERSE || n.text == LAYER_NORM || n.text == BLOCK_POOL || n.text == PAGED || n.text == PLANES {
            self.err(n.span, format!("{:?} is an axis or a builtin and cannot be redefined", n.text));
        } else if self.def(&n.text).is_some() {
            self.err(n.span, format!("{:?} is defined twice", n.text));
        } else {
            self.defs.push((n.text.clone(), d));
        }
    }

    fn size(&mut self, s: &Size, span: Span) {
        for t in s.symbols() {
            self.gpu(&Name { text: t.to_string(), span });
        }
    }

    fn kernel(&mut self) {
        let k = self.kernel;
        self.gpu(&k.name);
        self.size(&k.extent, k.span);
        self.size(&k.threads, k.span);
        if k.shape == Shape::Scan {
            self.scan_kernel();
            return;
        }
        if matches!(k.shape, Shape::Nest | Shape::Flow) {
            return;
        }
        if k.shape == Shape::Head {
            self.head_kernel();
            return;
        }
        let norm = k.items.iter().any(|i| matches!(i, Item::Store { value, .. } if norm_form(value).is_some() || row_form(value).is_some()));
        let mut stores = 0;
        for item in &k.items {
            match item {
                Item::Param { name, ty, role, mode } => {
                    self.define(name, Def::Param(*mode, *role));
                    match ty {
                        Type::Stored(_) | Type::Scale(_) if k.shape != Shape::Group => self.err(name.span, "stored and scale params are read only by a per group kernel"),
                        Type::Stored(_) if *role != Role::Weight || *mode != Mode::Read => self.err(name.span, format!("stored param {:?} must be a read weight", name.text)),
                        Type::Scale(w) if !k.items.iter().any(|i| matches!(i, Item::Param { name: n, ty: Type::Stored(_), .. } if n.text == *w)) => {
                            self.err(name.span, format!("scale({w}) names no stored param"))
                        }
                        _ => {}
                    }
                }
                Item::Address { span } => {
                    if k.shape == Shape::Group || norm {
                        self.err(*span, "address base is for per row and per element kernels");
                    }
                }
                Item::Const { name, value, .. } => {
                    if let ConstValue::Sym(s) = value {
                        self.gpu(&Name { text: s.clone(), span: name.span });
                    }
                    self.define(name, Def::Const)
                }
                Item::Word { name, value } => {
                    self.gpu(value);
                    self.define(name, Def::Word)
                }
                Item::Let { keep, name, rhs } => {
                    if *keep != Keep::No && k.shape == Shape::Group {
                        self.err(name.span, "keep is for per row and per element kernels; a per group kernel picks registers itself");
                    }
                    match rhs {
                        Rhs::Expr(Expr::Name(n)) if n.text == "i" && name.text == "col" && k.shape != Shape::Group => {}
                        Rhs::Expr(Expr::Index(a)) => self.read(a),
                        Rhs::Expr(Expr::Call(n, args)) if n.text == "conv" => match args.as_slice() {
                            [Expr::Index(a), taps, dilation, layers] => {
                                self.read(a);
                                for e in [taps, dilation, layers] {
                                    self.plain(e);
                                }
                            }
                            _ => self.err(n.span, "conv takes conv(x[INDEX], taps, dilation, layers)"),
                        },
                        Rhs::Expr(e) => self.value(e),
                        Rhs::Series(bound, e, span) => {
                            if k.shape != Shape::Group {
                                self.err(*span, "sum(k < n) needs a per group kernel");
                            }
                            self.size(bound, *span);
                            self.series(e);
                        }
                        Rhs::Reduce(op, e, span) => {
                            match (k.shape, op) {
                                (Shape::Element, _) => self.err(*span, "a per element kernel has no reduce; use per row or per group"),
                                (Shape::Row, Reduce::Max) => self.err(*span, "reduce max needs a per group kernel"),
                                _ => {}
                            }
                            self.value(e)
                        }
                    }
                    self.define(name, Def::Value);
                }
                Item::Scan { .. } => {}
                Item::Symbol { .. } | Item::Guard { .. } | Item::Require { .. } => {}
                Item::Store { dst, value } => {
                    stores += 1;
                    if let Some(args) = paged_store(dst) {
                        self.paged(k, dst, args, value);
                        continue;
                    }
                    if let Some(rest) = accumulate_form(dst, value).filter(|_| k.items.iter().any(|i| matches!(i, Item::Let { rhs: Rhs::Series(..), .. }))) {
                        self.value(rest);
                        self.write(dst);
                        continue;
                    }
                    if let Some((src, eps, w)) = norm_form(value) {
                        if k.shape != Shape::Group {
                            self.err(dst.buf.span, "rms_norm in place needs a per group kernel");
                        }
                        if src.buf.text != dst.buf.text || src.index.to_string() != dst.index.to_string() {
                            self.err(src.buf.span, "rms_norm normalises in place: its access must equal the store's");
                        }
                        self.index(&src.index);
                        self.eps(eps);
                        if let Some(w) = w {
                            self.read(w);
                        }
                        self.write(dst);
                        continue;
                    }
                    if let Some(form) = row_form(value) {
                        self.row_form(k, dst, form);
                        continue;
                    }
                    if let Some((first, second)) = e4m3_pair(value) {
                        if k.shape != Shape::Group {
                            self.err(dst.buf.span, "pack_e4m3 needs a per group kernel");
                        }
                        self.value(first);
                        self.value(second);
                        self.write(dst);
                        continue;
                    }
                    self.value(value);
                    self.write(dst);
                }
            }
        }
        if norm && k.items.iter().any(|i| matches!(i, Item::Let { .. } | Item::Const { .. } | Item::Word { .. } | Item::Address { .. })) || norm && stores > 1 {
            self.err(k.span, format!("kernel {:?}: an rms_norm kernel holds only its params and the one norm store", k.name.text));
        }
        if stores == 0 {
            self.err(k.span, format!("kernel {:?} stores nothing", k.name.text));
        }
    }

    fn head_kernel(&mut self) {
        let k = self.kernel;
        for item in &k.items {
            self.head_item(item, false);
        }
    }

    fn head_item(&mut self, item: &Item, guarded: bool) {
        match item {
            Item::Param { name, role, mode, .. } => self.define(name, Def::Param(*mode, *role)),
            Item::Symbol { name, .. } => self.define(name, Def::Const),
            Item::Require { .. } => {}
            Item::Let { name, keep, rhs } => {
                if *keep != Keep::No {
                    self.err(name.span, "keep is not used in a head kernel");
                }
                if matches!(rhs, Rhs::Series(..)) {
                    self.err(name.span, "a head kernel has no series; use reduce sum");
                }
                self.define(name, Def::Value);
            }
            Item::Store { dst, .. } => {
                if !matches!(self.def(&dst.buf.text), Some(Def::Param(Mode::Write, _))) {
                    self.err(dst.buf.span, format!("{:?} is not a write param", dst.buf.text));
                }
            }
            Item::Guard { item, .. } if !guarded => self.head_item(item, true),
            other => {
                let span = match other {
                    Item::Const { name, .. } | Item::Word { name, .. } => name.span,
                    Item::Address { span } => *span,
                    Item::Scan { kind, .. } => kind.span,
                    _ => self.kernel.span,
                };
                self.err(span, "a head kernel holds params, symbols, require, lets, stores and when guards");
            }
        }
    }

    fn scan_kernel(&mut self) {
        let k = self.kernel;
        let mut softmax = 0;
        for item in &k.items {
            match item {
                Item::Param { name, role, mode, .. } => self.define(name, Def::Param(*mode, *role)),
                Item::Const { name, .. } => self.define(name, Def::Const),
                Item::Let { name, rhs: Rhs::Expr(_), .. } => self.define(name, Def::Value),
                Item::Scan { kind, first, args } => {
                    let allowed: &[&str] = match kind.text.as_str() {
                        "query" => &["row", "head", "offset", "width"],
                        "keys" => &["width", "rows", "layers"],
                        "values" => &["stride", "offset", "width"],
                        "output" => &["row", "head", "offset"],
                        "blocks" => &["layers", "ratio", "slot", "topk", "index"],
                        "peers" => &["fresh", "count", "rows", "paged"],
                        "near" => &["values", "slot", "layers", "sink", "window", "ring", "index", "topk", "far", "out_far"],
                        "select" => &["row"],
                        "softmax" => &["sink"],
                        _ => &[],
                    };
                    if kind.text == "softmax" {
                        softmax += 1;
                    }
                    if first.is_none() {
                        self.err(kind.span, format!("{} needs an argument", kind.text));
                    }
                    for (key, _) in args {
                        if !allowed.contains(&key.text.as_str()) {
                            self.err(key.span, format!("{} has no key {:?}; it takes {}", kind.text, key.text, allowed.join(", ")));
                        }
                    }
                }
                other => {
                    let span = match other {
                        Item::Store { dst, .. } => dst.buf.span,
                        Item::Address { span } => *span,
                        Item::Word { name, .. } | Item::Let { name, .. } => name.span,
                        Item::Symbol { name, .. } => name.span,
                        Item::Guard { .. } | Item::Require { .. } => k.span,
                        _ => k.span,
                    };
                    self.err(span, "a scan kernel holds params, consts, lets, query, keys, values, output, blocks, peers, near, select, mask and softmax");
                }
            }
        }
        if softmax != 1 {
            self.err(k.span, format!("kernel {:?} needs exactly one softmax", k.name.text));
        }
    }

    fn series(&mut self, e: &Expr) {
        match e {
            Expr::Bin(BinOp::Mul, a, b, _) => match (&**a, &**b) {
                (Expr::Index(x), Expr::Index(w)) => {
                    self.in_series = true;
                    self.read(x);
                    self.read(w);
                    self.in_series = false;
                }
                _ => self.err(e.span(), "a sum multiplies two buffer reads: sum(k < n) x[...] * w[...]"),
            },
            _ => self.err(e.span(), "a sum multiplies two buffer reads: sum(k < n) x[...] * w[...]"),
        }
    }

    fn paged(&mut self, k: &Kernel, dst: &Access, args: &[Expr], value: &Expr) {
        if k.shape != Shape::Group {
            self.err(dst.buf.span, "a paged store needs a per group kernel");
        }
        if !(2..=3).contains(&args.len()) {
            self.err(dst.buf.span, "paged takes paged(layers, rows) or paged(layers, rows, stride)");
        }
        for a in args {
            self.plain(a);
        }
        match value {
            Expr::Index(src) => self.read(src),
            other => self.err(other.span(), "a paged store writes a buffer read: dst[paged(layers, rows)] = src[...]"),
        }
        match self.param(dst) {
            Some((Mode::Read, _)) => self.err(dst.buf.span, format!("store to {:?}, which is a read param", dst.buf.text)),
            Some((_, Role::Value)) => self.err(dst.buf.span, format!("{:?} is a value param, not a buffer", dst.buf.text)),
            _ => {}
        }
    }

    fn row_form(&mut self, k: &Kernel, dst: &Access, form: RowForm) {
        if k.shape != Shape::Group {
            self.err(dst.buf.span, "rope, layer_norm and block_pool need a per group kernel");
        }
        match form {
            RowForm::Rope { at, rot, style, trig, .. } => {
                if !matches!(style.text.as_str(), "pairs" | "halves") {
                    self.err(style.span, "a rope style is pairs or halves");
                }
                if at.buf.text != dst.buf.text || at.index.to_string() != dst.index.to_string() {
                    self.err(at.buf.span, "rope rotates in place: its access must equal the store's");
                }
                self.index(&at.index);
                self.plain(rot);
                for n in trig.iter().flat_map(|(a, b)| [*a, *b]) {
                    self.eps(&Expr::Name(n.clone()));
                }
            }
            RowForm::LayerNorm { at, eps, w, b } => {
                if at.buf.text != dst.buf.text || at.index.to_string() != dst.index.to_string() {
                    self.err(at.buf.span, "layer_norm normalises in place: its access must equal the store's");
                }
                self.index(&at.index);
                self.eps(eps);
                self.read(w);
                self.read(b);
            }
            RowForm::Pool { rot, layers, raw_width, gate_offset, eps } => {
                for e in [rot, layers, raw_width, gate_offset] {
                    self.plain(e);
                }
                self.eps(eps);
                self.index(&dst.index);
            }
        }
        self.write(dst);
    }

    fn eps(&mut self, e: &Expr) {
        match e {
            Expr::Num(..) => {}
            Expr::Name(n) if !self.gpu(n) && self.def(&n.text).is_none() && Axis::of(&n.text).is_none() => {}
            other => self.err(other.span(), "the rms_norm eps is a number or a model symbol"),
        }
    }

    fn param(&mut self, a: &Access) -> Option<(Mode, Role)> {
        if self.gpu(&a.buf) {
            return None;
        }
        match self.def(&a.buf.text) {
            Some(Def::Param(m, r)) => Some((m, r)),
            Some(_) => {
                self.err(a.buf.span, format!("{:?} is not a buffer param", a.buf.text));
                None
            }
            None => {
                self.err(a.buf.span, format!("unknown buffer {:?}", a.buf.text));
                None
            }
        }
    }

    fn read(&mut self, a: &Access) {
        if a.buf.text == PLANES {
            for half in PLANE_INPUTS {
                if !matches!(self.def(half), Some(Def::Param(Mode::Read, Role::Activation))) {
                    self.err(a.buf.span, format!("planes reads the read params {} and {}", PLANE_INPUTS[0], PLANE_INPUTS[1]));
                    break;
                }
            }
            self.index(&a.index);
            return;
        }
        let norm = self.kernel.items.iter().any(|i| matches!(i, Item::Store { value, .. } if norm_form(value).is_some() || row_form(value).is_some()));
        match self.param(a) {
            Some((_, Role::Value)) => self.err(a.buf.span, format!("{:?} is a value param, not a buffer", a.buf.text)),
            Some((Mode::Write, _)) if !norm && !(self.kernel.shape != Shape::Group && self.stored.contains(&a.buf.text)) => {
                self.err(a.buf.span, format!("read of {:?}, which is a write param", a.buf.text))
            }
            _ => {}
        }
        self.index(&a.index);
    }

    fn write(&mut self, a: &Access) {
        if a.buf.text == PLANES {
            for half in PLANE_PARAMS {
                if !matches!(self.def(half), Some(Def::Param(Mode::Write, Role::Activation))) {
                    self.err(a.buf.span, format!("planes stores to the written params {} and {}", PLANE_PARAMS[0], PLANE_PARAMS[1]));
                    break;
                }
            }
            self.index(&a.index);
            return;
        }
        match self.param(a) {
            Some((Mode::Read, _)) => self.err(a.buf.span, format!("store to {:?}, which is a read param", a.buf.text)),
            Some((_, Role::Value)) => self.err(a.buf.span, format!("{:?} is a value param, not a buffer", a.buf.text)),
            _ => {}
        }
        self.stored.push(a.buf.text.clone());
        self.index(&a.index);
    }

    fn index(&mut self, e: &Expr) {
        match crate::gather::split(e) {
            Err(d) => self.errors.push(d),
            Ok((rest, Some(g))) => {
                match self.param(&g.index) {
                    Some((_, Role::Value)) => self.err(g.index.buf.span, format!("{:?} is a value param, not a buffer", g.index.buf.text)),
                    Some((Mode::Write, _)) => self.err(g.index.buf.span, format!("{:?} is written; an index buffer is read", g.index.buf.text)),
                    _ => {}
                }
                self.plain(&g.index.index);
                if let Some(l) = &g.limit {
                    self.plain(l);
                }
                if let Some(s) = &g.scale {
                    self.plain(s);
                }
                self.plain(&rest);
            }
            Ok((_, None)) => self.plain(e),
        }
    }

    fn plain(&mut self, e: &Expr) {
        let shape = self.kernel.shape;
        let mut errs = Vec::new();
        e.walk(&mut |x| match x {
            Expr::Name(n) if GPU_NAMES.contains(&n.text.as_str()) => errs.push(Diagnostic::new(n.span, format!("{} names the GPU; the target decides the launch", n.text))),
            Expr::Name(n) if n.text == "grp" && shape != Shape::Group => errs.push(Diagnostic::new(n.span, "grp is only an axis of a per group kernel")),
            Expr::Name(n) if n.text == "k" && !self.in_series && self.def("k").is_none() => errs.push(Diagnostic::new(n.span, "k is only an axis inside sum(k < n)")),
            Expr::Name(n) if matches!(self.def(&n.text), Some(Def::Param(_, Role::Value))) && shape == Shape::Group => {}
            Expr::Name(n) if self.def(&n.text).is_some() => errs.push(Diagnostic::new(n.span, format!("index names {:?}, which is not an axis, a model symbol or a value param", n.text))),
            Expr::Index(a) => errs.push(Diagnostic::new(a.buf.span, "an index reads one buffer at most, as idx[...] * size or limit(idx[...], n) * size added to the rest")),
            Expr::Call(n, _) if n.text == "size" => {}
            Expr::Call(n, _) => errs.push(Diagnostic::new(n.span, format!("index calls {:?}; an index is affine in i, row and grp", n.text))),
            _ => {}
        });
        self.errors.extend(errs);
    }

    fn value(&mut self, e: &Expr) {
        let mut errs = Vec::new();
        e.walk(&mut |x| match x {
            Expr::Name(n) if GPU_NAMES.contains(&n.text.as_str()) => errs.push(Diagnostic::new(n.span, format!("{} names the GPU; the target decides the launch", n.text))),
            Expr::Name(n) => match self.def(&n.text) {
                Some(Def::Value | Def::Const | Def::Param(_, Role::Value)) => {}
                None if n.text == "width" => {}
                Some(Def::Param(..)) => errs.push(Diagnostic::new(n.span, format!("{:?} is a buffer; read it with {}[...] in a let", n.text, n.text))),
                Some(Def::Word) => errs.push(Diagnostic::new(n.span, format!("{:?} is a function word; call it", n.text))),
                None if Axis::of(&n.text).is_some() => errs.push(Diagnostic::new(n.span, format!("the axis {} is only an index", n.text))),
                None => errs.push(Diagnostic::new(n.span, format!("unknown name {:?}", n.text))),
            },
            Expr::Index(a) => errs.push(Diagnostic::new(a.buf.span, "a buffer read is the whole right side of a let")),
            Expr::Call(n, args) => {
                if let Some(e) = self.call(n, args.len()) {
                    errs.push(e);
                }
            }
            _ => {}
        });
        self.errors.extend(errs);
    }

    fn call(&self, n: &Name, arity: usize) -> Option<Diagnostic> {
        if GPU_NAMES.contains(&n.text.as_str()) {
            return Some(Diagnostic::new(n.span, format!("{} names the GPU; the target decides the launch", n.text)));
        }
        if n.text == ROPE || n.text == ROPE_INVERSE || n.text == LAYER_NORM || n.text == BLOCK_POOL || n.text == PAGED {
            return Some(Diagnostic::new(n.span, format!("{} is only the whole value of an in place store", n.text)));
        }
        if n.text == "rms_norm" {
            return Some(Diagnostic::new(n.span, "rms_norm is only the whole value of an in place store, x[...] = rms_norm(x[...], eps) * w[i]"));
        }
        if self.def(&n.text) == Some(Def::Word) {
            return (arity != 1).then(|| Diagnostic::new(n.span, format!("{} takes 1 arguments", n.text)));
        }
        if self.def(&n.text).is_some() {
            return Some(Diagnostic::new(n.span, format!("{:?} is not a function", n.text)));
        }
        let probe = format!("{}({})", n.text, vec!["1.0"; arity].join(", "));
        match kir::expr::Expr::parse(&probe) {
            Ok(_) => None,
            Err(e) if e.contains("unknown function") => Some(Diagnostic::new(n.span, format!("unknown function {:?}", n.text))),
            Err(e) => Some(Diagnostic::new(n.span, e.split(": ").last().unwrap_or(&e).to_string())),
        }
    }
}
