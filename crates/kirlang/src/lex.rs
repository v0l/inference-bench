use crate::{Diagnostic, Span};

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Ident(String),
    Number(String),
    Text(String),
    Sym(&'static str),
}

impl std::fmt::Display for Tok {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Tok::Ident(s) | Tok::Number(s) | Tok::Text(s) => write!(f, "{s:?}"),
            Tok::Sym(s) => write!(f, "'{s}'"),
        }
    }
}

const TWO: [&str; 11] = ["->", "<=", ">=", "==", "!=", "&&", "||", "<<", ">>", "+=", ".."];
const ONE: [&str; 21] = [".", "{", "}", "(", ")", "[", "]", ";", ":", ",", "=", "+", "-", "*", "/", "<", ">", "&", "|", "^", "%"];

pub fn tokens(src: &str) -> Result<Vec<(Tok, Span)>, Diagnostic> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let (mut line, mut col) = (1u32, 1u32);
    let mut i = 0;
    let advance = |i: &mut usize, line: &mut u32, col: &mut u32, n: usize| {
        for _ in 0..n {
            if chars[*i] == '\n' {
                *line += 1;
                *col = 1;
            } else {
                *col += 1;
            }
            *i += 1;
        }
    };
    while i < chars.len() {
        let c = chars[i];
        let span = Span { line, col };
        if c.is_whitespace() {
            advance(&mut i, &mut line, &mut col, 1);
        } else if c == '/' && chars.get(i + 1) == Some(&'/') {
            let mut n = 0;
            while i + n < chars.len() && chars[i + n] != '\n' {
                n += 1;
            }
            advance(&mut i, &mut line, &mut col, n);
        } else if c.is_ascii_alphabetic() || c == '_' {
            let mut n = 0;
            while i + n < chars.len() && (chars[i + n].is_ascii_alphanumeric() || chars[i + n] == '_') {
                n += 1;
            }
            out.push((Tok::Ident(chars[i..i + n].iter().collect()), span));
            advance(&mut i, &mut line, &mut col, n);
        } else if c == '0' && chars.get(i + 1) == Some(&'x') {
            let n = chars[i + 2..].iter().take_while(|c| c.is_ascii_hexdigit()).count();
            let digits: String = chars[i + 2..i + 2 + n].iter().collect();
            let v = u64::from_str_radix(&digits, 16).map_err(|_| Diagnostic::new(span, format!("0x{digits} is not a number")))?;
            out.push((Tok::Number(v.to_string()), span));
            advance(&mut i, &mut line, &mut col, n + 2);
        } else if c.is_ascii_digit() {
            let mut n = 0;
            while i + n < chars.len() && chars[i + n].is_ascii_digit() {
                n += 1;
            }
            if chars.get(i + n) == Some(&'.') && chars.get(i + n + 1) != Some(&'.') {
                n += 1;
                while i + n < chars.len() && chars[i + n].is_ascii_digit() {
                    n += 1;
                }
            }
            if matches!(chars.get(i + n), Some('e' | 'E')) {
                let mut m = n + 1;
                if matches!(chars.get(i + m), Some('+' | '-')) {
                    m += 1;
                }
                if chars.get(i + m).is_some_and(|d| d.is_ascii_digit()) {
                    while i + m < chars.len() && chars[i + m].is_ascii_digit() {
                        m += 1;
                    }
                    n = m;
                }
            }
            out.push((Tok::Number(chars[i..i + n].iter().collect()), span));
            advance(&mut i, &mut line, &mut col, n);
        } else if c == '"' {
            let Some(n) = chars[i + 1..].iter().position(|c| matches!(c, '"' | '\n')).filter(|n| chars[i + 1 + n] == '"') else {
                return Err(Diagnostic::new(span, "this quote is not closed on its line"));
            };
            out.push((Tok::Text(chars[i + 1..i + 1 + n].iter().collect()), span));
            advance(&mut i, &mut line, &mut col, n + 2);
        } else if let Some(s) = TWO.iter().find(|s| chars[i..].starts_with(&s.chars().collect::<Vec<_>>())) {
            out.push((Tok::Sym(s), span));
            advance(&mut i, &mut line, &mut col, 2);
        } else if let Some(s) = ONE.iter().find(|s| s.starts_with(c)) {
            out.push((Tok::Sym(s), span));
            advance(&mut i, &mut line, &mut col, 1);
        } else {
            return Err(Diagnostic::new(span, format!("unexpected character {c:?}")));
        }
    }
    Ok(out)
}
