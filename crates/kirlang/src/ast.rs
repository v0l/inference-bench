use std::fmt;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Span {
    pub line: u32,
    pub col: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Name {
    pub text: String,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Size {
    Int(u64),
    Sym(String),
    Add(Box<Size>, Box<Size>),
    Mul(Box<Size>, Box<Size>),
    Div(Box<Size>, Box<Size>),
}

impl Size {
    pub fn text(&self) -> String {
        match self {
            Size::Int(n) => n.to_string(),
            Size::Sym(s) => s.clone(),
            Size::Add(a, b) => format!("{} + {}", a.text(), b.text()),
            Size::Mul(a, b) => format!("{} * {}", a.factor(false), b.factor(true)),
            Size::Div(a, b) => format!("{} / {}", a.factor(false), b.factor(true)),
        }
    }

    fn factor(&self, right: bool) -> String {
        let wrap = match self {
            Size::Add(..) => true,
            Size::Mul(..) | Size::Div(..) => right,
            _ => false,
        };
        if wrap { format!("({})", self.text()) } else { self.text() }
    }

    pub fn symbols(&self) -> Vec<&str> {
        match self {
            Size::Int(_) => Vec::new(),
            Size::Sym(s) => vec![s.as_str()],
            Size::Add(a, b) | Size::Mul(a, b) | Size::Div(a, b) => a.symbols().into_iter().chain(b.symbols()).collect(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Row,
    Element,
    Group,
    Scan,
    Head,
    Nest,
    Flow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymTy {
    I32,
    F32,
    Bool,
}

impl SymTy {
    pub fn word(self) -> &'static str {
        match self {
            SymTy::I32 => "i32",
            SymTy::F32 => "f32",
            SymTy::Bool => "bool",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Type {
    F32,
    Bf16,
    I32,
    U32,
    U8,
    F16,
    I8,
    U64,
    F64,
    Stored(String),
    Scale(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Activation,
    Weight,
    Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Read,
    Write,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConstValue {
    Num(String),
    Sym(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    No,
    Both,
    Cuda,
    Wgsl,
}

impl Keep {
    pub fn word(self) -> &'static str {
        match self {
            Keep::No => "let",
            Keep::Both => "keep",
            Keep::Cuda => "keep cuda",
            Keep::Wgsl => "keep wgsl",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduce {
    Sum,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Lt,
    Gt,
    Le,
    Ge,
    Eq,
    Ne,
    And,
    Or,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

impl BinOp {
    pub fn text(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Lt => "<",
            BinOp::Gt => ">",
            BinOp::Le => "<=",
            BinOp::Ge => ">=",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::And => "&&",
            BinOp::Or => "||",
            BinOp::Rem => "%",
            BinOp::BitAnd => "&",
            BinOp::BitOr => "|",
            BinOp::BitXor => "^",
            BinOp::Shl => "<<",
            BinOp::Shr => ">>",
        }
    }

    pub fn prec(self) -> u8 {
        match self {
            BinOp::Or => 1,
            BinOp::And => 2,
            BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge | BinOp::Eq | BinOp::Ne => 3,
            BinOp::BitOr => 4,
            BinOp::BitXor => 5,
            BinOp::BitAnd => 6,
            BinOp::Shl | BinOp::Shr => 7,
            BinOp::Add | BinOp::Sub => 8,
            BinOp::Mul | BinOp::Div | BinOp::Rem => 9,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Access {
    pub buf: Name,
    pub index: Expr,
    pub more: Vec<Expr>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    pub name: Name,
    pub args: Vec<Name>,
    pub body: Expr,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Num(String, Span),
    Name(Name),
    Neg(Box<Expr>, Span),
    Bin(BinOp, Box<Expr>, Box<Expr>, Span),
    Call(Name, Vec<Expr>),
    Index(Box<Access>),
    Fold(Reduce, Vec<(Name, Expr)>, Box<Expr>, Span),
    Spread(Box<crate::flow::Fold>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Rhs {
    Expr(Expr),
    Series(Size, Expr, Span),
    Reduce(Reduce, Expr, Span),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Param { name: Name, ty: Type, role: Role, mode: Mode },
    Const { name: Name, value: ConstValue, fold: bool, wgsl: bool },
    Word { name: Name, value: Name },
    Address { span: Span },
    Let { keep: Keep, name: Name, rhs: Rhs },
    Store { dst: Access, value: Expr },
    Scan { kind: Name, first: Option<Expr>, args: Vec<(Name, Expr)> },
    Symbol { name: Name, ty: SymTy, table: bool, pad: u64, default: Option<String> },
    Guard { when: Expr, item: Box<Item> },
    Require { cond: Expr },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Kernel {
    pub name: Name,
    pub extent: Size,
    pub shape: Shape,
    pub threads: Size,
    pub axes: Vec<(Name, Expr)>,
    pub functions: Vec<Function>,
    pub act: Option<Name>,
    pub items: Vec<Item>,
    pub flow: Option<crate::flow::Flow>,
    pub routines: Vec<crate::flow::Routine>,
    pub span: Span,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Module {
    pub blocks: Vec<crate::block::Block>,
    pub imports: Vec<(String, Span)>,
    pub functions: Vec<Function>,
    pub routines: Vec<crate::flow::Routine>,
    pub kernels: Vec<Kernel>,
}

impl Expr {
    pub fn span(&self) -> Span {
        match self {
            Expr::Num(_, s) | Expr::Neg(_, s) | Expr::Bin(_, _, _, s) | Expr::Fold(_, _, _, s) => *s,
            Expr::Name(n) | Expr::Call(n, _) => n.span,
            Expr::Spread(f) => f.span,
            Expr::Index(a) => a.buf.span,
        }
    }

    fn prec(&self) -> u8 {
        match self {
            Expr::Bin(op, ..) => op.prec(),
            Expr::Neg(..) => 10,
            _ => 11,
        }
    }

    pub fn walk(&self, f: &mut dyn FnMut(&Expr)) {
        f(self);
        match self {
            Expr::Neg(e, _) => e.walk(f),
            Expr::Bin(_, a, b, _) => {
                a.walk(f);
                b.walk(f);
            }
            Expr::Call(_, args) => args.iter().for_each(|a| a.walk(f)),
            Expr::Index(a) => std::iter::once(&a.index).chain(&a.more).for_each(|i| i.walk(f)),
            Expr::Fold(_, axes, body, _) => {
                axes.iter().for_each(|a| a.1.walk(f));
                body.walk(f);
            }
            Expr::Num(..) | Expr::Name(_) => {}
            Expr::Spread(s) => s.walk(f),
        }
    }

    pub fn render(&self, call: &dyn Fn(&str) -> String) -> String {
        let child = |e: &Expr, paren: bool| {
            let s = e.render(call);
            if paren { format!("({s})") } else { s }
        };
        match self {
            Expr::Num(t, _) => t.clone(),
            Expr::Name(n) => n.text.clone(),
            Expr::Neg(e, _) => format!("-{}", child(e, e.prec() < 10)),
            Expr::Bin(op, a, b, _) => {
                let chain = op.prec() == 3;
                format!("{} {} {}", child(a, a.prec() < op.prec() || (chain && a.prec() == 3)), op.text(), child(b, b.prec() <= op.prec()))
            }
            Expr::Call(n, args) => format!("{}({})", call(&n.text), args.iter().map(|a| a.render(call)).collect::<Vec<_>>().join(", ")),
            Expr::Fold(op, axes, body, _) => format!("{}({}: {})", if *op == Reduce::Sum { "sum" } else { "max" }, axes_text(axes, call), body.render(call)),
            Expr::Index(a) => format!("{}[{}]", a.buf.text, a.at_text(call)),
            Expr::Spread(s) => s.to_string(),
        }
    }

    pub(crate) fn erase(&mut self) {
        match self {
            Expr::Spread(f) => f.erase(),
            Expr::Num(_, s) => *s = Span::default(),
            Expr::Name(n) => n.span = Span::default(),
            Expr::Neg(e, s) => {
                *s = Span::default();
                e.erase();
            }
            Expr::Bin(_, a, b, s) => {
                *s = Span::default();
                a.erase();
                b.erase();
            }
            Expr::Call(n, args) => {
                n.span = Span::default();
                args.iter_mut().for_each(Expr::erase);
            }
            Expr::Index(a) => a.erase(),
            Expr::Fold(_, axes, body, s) => {
                *s = Span::default();
                erase_axes(axes);
                body.erase();
            }
        }
    }
}

impl Access {
    fn erase(&mut self) {
        self.buf.span = Span::default();
        self.index.erase();
        self.more.iter_mut().for_each(Expr::erase);
    }
}

impl Module {
    pub fn erase_spans(&mut self) {
        self.functions.iter_mut().for_each(Function::erase);
        self.routines.iter_mut().for_each(crate::flow::Routine::erase);
        for k in &mut self.kernels {
            k.routines.iter_mut().for_each(crate::flow::Routine::erase);
            k.flow.iter_mut().for_each(crate::flow::Flow::erase);
            erase_axes(&mut k.axes);
            k.functions.iter_mut().for_each(Function::erase);
            k.span = Span::default();
            k.name.span = Span::default();
            for item in &mut k.items {
                match item {
                    Item::Param { name, .. } | Item::Const { name, .. } => name.span = Span::default(),
                    Item::Address { span } => *span = Span::default(),
                    Item::Word { name, value } => {
                        name.span = Span::default();
                        value.span = Span::default();
                    }
                    Item::Let { name, rhs, .. } => {
                        name.span = Span::default();
                        match rhs {
                            Rhs::Expr(e) => e.erase(),
                            Rhs::Series(_, e, s) => {
                                *s = Span::default();
                                e.erase();
                            }
                            Rhs::Reduce(_, e, s) => {
                                *s = Span::default();
                                e.erase();
                            }
                        }
                    }
                    Item::Scan { kind, first, args } => {
                        kind.span = Span::default();
                        if let Some(e) = first {
                            e.erase();
                        }
                        for (k, v) in args {
                            k.span = Span::default();
                            v.erase();
                        }
                    }
                    Item::Store { dst, value } => {
                        dst.erase();
                        value.erase();
                    }
                    Item::Symbol { name, .. } => name.span = Span::default(),
                    Item::Guard { when, item } => {
                        when.erase();
                        erase_item(item);
                    }
                    Item::Require { cond } => cond.erase(),
                }
            }
        }
    }
}

impl fmt::Display for Size {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.text())
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::F32 => write!(f, "f32"),
            Type::Bf16 => write!(f, "bf16"),
            Type::I32 => write!(f, "i32"),
            Type::U32 => write!(f, "u32"),
            Type::U8 => write!(f, "u8"),
            Type::F16 => write!(f, "f16"),
            Type::I8 => write!(f, "i8"),
            Type::U64 => write!(f, "u64"),
            Type::F64 => write!(f, "f64"),
            Type::Stored(p) => write!(f, "stored({p})"),
            Type::Scale(p) => write!(f, "scale({p})"),
        }
    }
}

impl Shape {
    pub fn word(self) -> &'static str {
        match self {
            Shape::Row => "row",
            Shape::Element => "element",
            Shape::Group => "group",
            Shape::Scan => "scan",
            Shape::Head => "head",
            Shape::Nest => "nest",
            Shape::Flow => "block",
        }
    }
}

impl Role {
    pub fn word(self) -> &'static str {
        match self {
            Role::Activation => "activation",
            Role::Weight => "weight",
            Role::Value => "value",
        }
    }
}

impl Mode {
    pub fn word(self) -> &'static str {
        match self {
            Mode::Read => "read",
            Mode::Write => "write",
        }
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.render(&|n| n.to_string()))
    }
}

fn guarded_text(item: &Item) -> String {
    match item {
        Item::Let { keep, name, rhs } => {
            let rhs = match rhs {
                Rhs::Expr(e) => e.to_string(),
                Rhs::Series(n, e, _) => format!("sum(k < {n}) {e}"),
                Rhs::Reduce(Reduce::Sum, e, _) => format!("reduce sum({e})"),
                Rhs::Reduce(Reduce::Max, e, _) => format!("reduce max({e})"),
            };
            format!("{} {} = {rhs};", keep.word(), name.text)
        }
        Item::Store { dst, value } => format!("{}[{}] = {value};", dst.buf.text, dst.index),
        _ => String::new(),
    }
}

fn erase_axes(axes: &mut [(Name, Expr)]) {
    for (n, e) in axes {
        n.span = Span::default();
        e.erase();
    }
}

impl Function {
    fn erase(&mut self) {
        self.name.span = Span::default();
        self.args.iter_mut().for_each(|a| a.span = Span::default());
        self.body.erase();
    }
}

fn erase_item(item: &mut Item) {
    match item {
        Item::Let { name, rhs, .. } => {
            name.span = Span::default();
            match rhs {
                Rhs::Expr(e) => e.erase(),
                Rhs::Series(_, e, s) | Rhs::Reduce(_, e, s) => {
                    *s = Span::default();
                    e.erase();
                }
            }
        }
        Item::Store { dst, value } => {
            dst.erase();
            value.erase();
        }
        _ => {}
    }
}

fn axes_text(axes: &[(Name, Expr)], call: &dyn Fn(&str) -> String) -> String {
    axes.iter().map(|(n, e)| format!("{} < {}", n.text, e.render(call))).collect::<Vec<_>>().join(", ")
}

impl Access {
    fn at_text(&self, call: &dyn Fn(&str) -> String) -> String {
        std::iter::once(&self.index).chain(&self.more).map(|i| i.render(call)).collect::<Vec<_>>().join(", ")
    }
}

impl fmt::Display for Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (path, _) in &self.imports {
            writeln!(f, "import {path:?};")?;
        }
        for d in &self.functions {
            writeln!(f, "fn {}({}) = {};", d.name.text, d.args.iter().map(|a| a.text.as_str()).collect::<Vec<_>>().join(", "), d.body)?;
        }
        for r in &self.routines {
            write!(f, "\n{r}")?;
        }
        for (n, k) in self.kernels.iter().enumerate() {
            if n > 0 || !self.functions.is_empty() || !self.routines.is_empty() {
                writeln!(f)?;
            }
            if let Some(flow) = &k.flow {
                write!(f, "{}", flow.text(&k.name.text))?;
                continue;
            }
            let extent = if k.shape == Shape::Nest { axes_text(&k.axes, &|n| n.to_string()) } else { k.extent.to_string() };
            writeln!(f, "kernel {} over {} per {} threads {} {{", k.name.text, extent, k.shape.word(), k.threads)?;
            if let Some(a) = &k.act {
                writeln!(f, "    act {};", a.text)?;
            }
            for item in &k.items {
                match item {
                    Item::Param { name, ty, role, mode } => writeln!(f, "    param {}: {ty} {} {};", name.text, role.word(), mode.word())?,
                    Item::Const { name, value: ConstValue::Num(v) | ConstValue::Sym(v), fold, wgsl } => {
                        writeln!(f, "    const {} = {v}{}{};", name.text, if *fold { " fold" } else { "" }, if *wgsl { " wgsl" } else { "" })?
                    }
                    Item::Address { .. } => writeln!(f, "    address base;")?,
                    Item::Word { name, value } => writeln!(f, "    word {} = {};", name.text, value.text)?,
                    Item::Let { keep, name, rhs } => {
                        let rhs = match rhs {
                            Rhs::Expr(e) => e.to_string(),
                            Rhs::Series(n, e, _) => format!("sum(k < {n}) {e}"),
                            Rhs::Reduce(Reduce::Sum, e, _) => format!("reduce sum({e})"),
                            Rhs::Reduce(Reduce::Max, e, _) => format!("reduce max({e})"),
                        };
                        writeln!(f, "    {} {} = {rhs};", keep.word(), name.text)?
                    }
                    Item::Scan { kind, first, args } => {
                        write!(f, "    {}", kind.text)?;
                        if let Some(e) = first {
                            write!(f, " {e}")?;
                        }
                        for (k, v) in args {
                            write!(f, " {} {v}", k.text)?;
                        }
                        writeln!(f, ";")?
                    }
                    Item::Store { dst, value } => writeln!(f, "    {}[{}] = {value};", dst.buf.text, dst.at_text(&|n| n.to_string()))?,
                    Item::Symbol { name, ty, table, pad, default } => {
                        let mut tail = if *table && *pad > 0 {
                            format!(" table pad {pad}")
                        } else if *table {
                            " table".to_string()
                        } else {
                            String::new()
                        };
                        if let Some(d) = default {
                            tail.push_str(&format!(" default {d}"));
                        }
                        writeln!(f, "    symbol {}: {}{tail};", name.text, ty.word())?
                    }
                    Item::Guard { when, item } => writeln!(f, "    when {when}: {}", guarded_text(item))?,
                    Item::Require { cond } => writeln!(f, "    require {cond};")?,
                }
            }
            writeln!(f, "}}")?;
        }
        Ok(())
    }
}
