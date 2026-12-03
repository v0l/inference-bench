use crate::Diagnostic;
use crate::ast::{Access, BinOp, Expr, Span};

#[derive(Clone, Debug, PartialEq)]
pub struct Gather {
    pub index: Access,
    pub limit: Option<Expr>,
    pub scale: Option<Expr>,
}

fn factor(e: &Expr) -> Option<(Access, Option<Expr>)> {
    match e {
        Expr::Index(a) => Some(((**a).clone(), None)),
        Expr::Call(n, args) if n.text == "limit" && args.len() == 2 => match &args[0] {
            Expr::Index(a) => Some(((**a).clone(), Some(args[1].clone()))),
            _ => None,
        },
        _ => None,
    }
}

fn strip(e: &Expr, found: &mut Vec<Gather>, positive: bool) -> Result<Expr, Diagnostic> {
    let mut take = |index: Access, limit: Option<Expr>, scale: Option<Expr>, s: Span| -> Result<Expr, Diagnostic> {
        if !positive {
            return Err(Diagnostic::new(s, "an indexed term is added, not subtracted"));
        }
        found.push(Gather { index, limit, scale });
        Ok(Expr::Num("0".into(), s))
    };
    Ok(match e {
        Expr::Bin(BinOp::Add, a, b, s) => Expr::Bin(BinOp::Add, Box::new(strip(a, found, positive)?), Box::new(strip(b, found, positive)?), *s),
        Expr::Bin(BinOp::Sub, a, b, s) => Expr::Bin(BinOp::Sub, Box::new(strip(a, found, positive)?), Box::new(strip(b, found, false)?), *s),
        Expr::Bin(BinOp::Mul, a, b, s) => match (factor(a), factor(b)) {
            (Some((x, l)), _) => take(x, l, Some((**b).clone()), *s)?,
            (None, Some((x, l))) => take(x, l, Some((**a).clone()), *s)?,
            _ => e.clone(),
        },
        other => match factor(other) {
            Some((x, l)) => take(x, l, None, other.span())?,
            None => other.clone(),
        },
    })
}

pub fn split(e: &Expr) -> Result<(Expr, Option<Gather>), Diagnostic> {
    let mut found = Vec::new();
    let rest = strip(e, &mut found, true)?;
    if found.len() > 1 {
        return Err(Diagnostic::new(found[1].index.buf.span, "an index reads one buffer at most"));
    }
    Ok((rest, found.pop()))
}
