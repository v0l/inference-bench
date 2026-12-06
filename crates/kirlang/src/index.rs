use crate::ast::{BinOp, Expr};
use crate::{Diagnostic, Span};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Axis {
    I,
    Row,
    Grp,
    K,
}

impl Axis {
    pub fn of(name: &str) -> Option<Axis> {
        match name {
            "i" => Some(Axis::I),
            "row" => Some(Axis::Row),
            "grp" => Some(Axis::Grp),
            "k" => Some(Axis::K),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mono {
    pub coeff: i64,
    pub syms: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Affine {
    pub terms: Vec<(Option<Axis>, Mono)>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Coeff(pub Vec<Mono>);

impl Coeff {
    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    pub fn int(&self) -> Option<i64> {
        match self.0.as_slice() {
            [] => Some(0),
            [m] if m.syms.is_empty() => Some(m.coeff),
            _ => None,
        }
    }

    pub fn negative(&self) -> bool {
        self.0.iter().any(|m| m.coeff < 0)
    }

    pub fn text(&self) -> String {
        if self.0.is_empty() {
            return "0".into();
        }
        let mut out = String::new();
        for (n, m) in self.0.iter().enumerate() {
            let mut parts: Vec<String> = Vec::new();
            if m.coeff.abs() != 1 || m.syms.is_empty() {
                parts.push(m.coeff.abs().to_string());
            }
            parts.extend(m.syms.iter().cloned());
            let body = parts.join(" * ");
            match (n, m.coeff < 0) {
                (0, false) => out.push_str(&body),
                (0, true) => out.push_str(&format!("-{body}")),
                (_, false) => out.push_str(&format!(" + {body}")),
                (_, true) => out.push_str(&format!(" - {body}")),
            }
        }
        out
    }

    pub fn render(&self, width: &str) -> String {
        match self.int() {
            Some(n) => n.to_string(),
            None => format!("{:?}", self.text().split(' ').map(|w| if w == "width" { width } else { w }).collect::<Vec<_>>().join(" ")),
        }
    }

    pub fn without(&self, sym: &str) -> Option<Coeff> {
        let mut out = Vec::new();
        for m in &self.0 {
            let at = m.syms.iter().position(|s| s == sym)?;
            let mut syms = m.syms.clone();
            syms.remove(at);
            out.push(Mono { coeff: m.coeff, syms });
        }
        Some(Coeff(out))
    }
}

impl Affine {
    fn add(mut self, other: Affine, sign: i64) -> Affine {
        for (a, m) in other.terms {
            self.terms.push((a, Mono { coeff: m.coeff * sign, syms: m.syms }));
        }
        self.normal()
    }

    fn normal(self) -> Affine {
        let mut out: Vec<(Option<Axis>, Mono)> = Vec::new();
        for (a, mut m) in self.terms {
            m.syms.sort();
            match out.iter_mut().find(|(b, n)| *b == a && n.syms == m.syms) {
                Some((_, n)) => n.coeff += m.coeff,
                None => out.push((a, m)),
            }
        }
        out.retain(|(_, m)| m.coeff != 0);
        out.sort_by(|(a, m), (b, n)| a.cmp(b).then(m.syms.cmp(&n.syms)));
        Affine { terms: out }
    }

    fn constant(&self) -> Option<Vec<Mono>> {
        self.terms.iter().all(|(a, _)| a.is_none()).then(|| self.terms.iter().map(|(_, m)| m.clone()).collect())
    }

    pub fn coeff(&self, axis: Option<Axis>) -> Coeff {
        Coeff(self.terms.iter().filter(|(a, _)| *a == axis).map(|(_, m)| m.clone()).collect())
    }

    pub fn has(&self, axis: Axis) -> bool {
        self.terms.iter().any(|(a, _)| *a == Some(axis))
    }
}

pub fn affine(e: &Expr, extent: Option<&str>) -> Result<Affine, Diagnostic> {
    let bad = |s: Span, what: &str| Err(Diagnostic::new(s, format!("index is not affine in i, row and grp: {what}")));
    Ok(match e {
        Expr::Num(n, s) => match n.parse::<i64>() {
            Ok(v) => Affine { terms: vec![(None, Mono { coeff: v, syms: vec![] })] }.normal(),
            Err(_) => return bad(*s, &format!("{n} is not a whole number")),
        },
        Expr::Name(n) => match Axis::of(&n.text) {
            Some(a) => Affine { terms: vec![(Some(a), Mono { coeff: 1, syms: vec![] })] },
            None => {
                let sym = if Some(n.text.as_str()) == extent { "width".to_string() } else { n.text.clone() };
                Affine { terms: vec![(None, Mono { coeff: 1, syms: vec![sym] })] }
            }
        },
        Expr::Neg(x, _) => Affine::default().add(affine(x, extent)?, -1),
        Expr::Call(f, args) if f.text == "size" && args.len() == 1 => match &args[0] {
            Expr::Name(n) if Axis::of(&n.text).is_none() => Affine { terms: vec![(None, Mono { coeff: 1, syms: vec![n.text.clone()] })] },
            other => return bad(other.span(), "size() takes a model symbol"),
        },
        Expr::Bin(BinOp::Add, a, b, _) => affine(a, extent)?.add(affine(b, extent)?, 1),
        Expr::Bin(BinOp::Sub, a, b, _) => affine(a, extent)?.add(affine(b, extent)?, -1),
        Expr::Bin(BinOp::Mul, a, b, s) => {
            let (x, y) = (affine(a, extent)?, affine(b, extent)?);
            let (var, k) = match (x.constant(), y.constant()) {
                (Some(k), _) => (y, k),
                (None, Some(k)) => (x, k),
                (None, None) => return bad(*s, &e.to_string()),
            };
            let mut terms = Vec::new();
            for (a, m) in &var.terms {
                for c in &k {
                    let mut syms = m.syms.clone();
                    syms.extend(c.syms.iter().cloned());
                    terms.push((*a, Mono { coeff: m.coeff * c.coeff, syms }));
                }
            }
            Affine { terms }.normal()
        }
        Expr::Bin(BinOp::Div, a, b, s) => {
            let (x, y) = (affine(a, extent)?, affine(b, extent)?);
            match (x.constant(), y.constant()) {
                (Some(n), Some(d)) if n.len() == 1 && d.len() == 1 && n[0].coeff == 1 && d[0].coeff == 1 && !d[0].syms.is_empty() => {
                    let num = Coeff(n).text();
                    let den = Coeff(d).text();
                    Affine { terms: vec![(None, Mono { coeff: 1, syms: vec![format!("({num} / {den})")] })] }
                }
                _ => return bad(*s, &e.to_string()),
            }
        }
        _ => return bad(e.span(), &e.to_string()),
    })
}
