use std::fmt::Write as _;
use toml::{Table, Value};

pub const PLAIN_KIND: &str = "spec";

pub fn is_module(text: &str) -> bool {
    text.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with("//")).is_some_and(|l| l.ends_with('{') && !l.contains('=') && !l.starts_with("kernel "))
}

pub fn is_native_kernel(text: &str) -> bool {
    text.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with("//")).is_some_and(|l| l.starts_with("kernel ") && !l.contains('='))
}

pub fn normalize(text: &str) -> Result<std::borrow::Cow<'_, str>, String> {
    if is_module(text) { to_toml(text).map(Into::into) } else { Ok(text.into()) }
}

pub fn to_table(text: &str) -> Result<Table, String> {
    let toks = lex(text)?;
    let mut p = Parser { toks, at: 0 };
    let table = p.file()?;
    Ok(table)
}

pub fn to_toml(text: &str) -> Result<String, String> {
    let table = to_table(text)?;
    toml::to_string(&table).map_err(|e| e.to_string())
}

pub fn from_table(table: &Table) -> Result<String, String> {
    let kind = match table.get("kind") {
        None => PLAIN_KIND,
        Some(Value::String(k)) if k != PLAIN_KIND => k.as_str(),
        Some(other) => return Err(format!("kind {other} cannot be written as a header")),
    };
    let name = table.get("name").and_then(Value::as_str).ok_or("the table has no name")?;
    if key_text(kind) != kind {
        return Err(format!("kind {kind:?} is not a plain word"));
    }
    let mut out = format!("{kind} {} {{\n", key_text(name));
    let rest: Vec<(&String, &Value)> = table.iter().filter(|(k, _)| *k != "kind" && *k != "name").collect();
    body(&rest, 1, &mut out)?;
    out.push_str("}\n");
    Ok(out)
}

pub fn from_toml(text: &str) -> Result<String, String> {
    let table: Table = toml::from_str(text).map_err(|e| e.to_string())?;
    from_table(&table)
}

fn word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

fn key_text(k: &str) -> String {
    if k.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') && k.chars().all(word_char) { k.to_string() } else { string_text(k) }
}

fn string_text(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\u{{{:x}}}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn scalar_text(v: &Value) -> Result<String, String> {
    Ok(match v {
        Value::String(s) => string_text(s),
        Value::Integer(n) => n.to_string(),
        Value::Float(f) if f.is_finite() => format!("{f:?}"),
        Value::Float(f) => return Err(format!("the float {f} has no .kir form")),
        Value::Boolean(b) => b.to_string(),
        Value::Datetime(_) => return Err("datetimes have no .kir form".into()),
        _ => unreachable!(),
    })
}

fn inline(v: &Value) -> Result<String, String> {
    match v {
        Value::Array(a) => Ok(format!("[{}]", a.iter().map(inline).collect::<Result<Vec<_>, _>>()?.join(", "))),
        Value::Table(t) => {
            if t.is_empty() {
                return Ok("{}".into());
            }
            let parts = t.iter().map(|(k, v)| Ok(format!("{} = {}", key_text(k), inline(v)?))).collect::<Result<Vec<_>, String>>()?;
            Ok(format!("{{ {} }}", parts.join(", ")))
        }
        v => scalar_text(v),
    }
}

fn body(entries: &[(&String, &Value)], depth: usize, out: &mut String) -> Result<(), String> {
    let pad = "    ".repeat(depth);
    for (k, v) in entries {
        match v {
            Value::Table(t) => {
                let inner: Vec<(&String, &Value)> = t.iter().collect();
                let _ = writeln!(out, "{pad}{} {{", key_text(k));
                body(&inner, depth + 1, out)?;
                let _ = writeln!(out, "{pad}}}");
            }
            Value::Array(a) if a.iter().any(Value::is_table) => {
                let _ = writeln!(out, "{pad}{} = [", key_text(k));
                for item in a {
                    let _ = writeln!(out, "{pad}    {},", inline(item)?);
                }
                let _ = writeln!(out, "{pad}];");
            }
            v => {
                let _ = writeln!(out, "{pad}{} = {};", key_text(k), inline(v)?);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Word(String),
    Str(String),
    Int(i64),
    Float(f64),
    Sym(char),
}

fn lex(src: &str) -> Result<Vec<(Tok, u32, u32)>, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let (mut line, mut col, mut i) = (1u32, 1u32, 0usize);
    macro_rules! step {
        () => {{
            if chars[i] == '\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
            i += 1;
        }};
    }
    while i < chars.len() {
        let c = chars[i];
        let (l, cl) = (line, col);
        if c.is_whitespace() {
            step!();
        } else if c == '/' && chars.get(i + 1) == Some(&'/') {
            while i < chars.len() && chars[i] != '\n' {
                step!();
            }
        } else if c == '"' {
            step!();
            let mut s = String::new();
            loop {
                let Some(&d) = chars.get(i) else { return Err(format!("{l}:{cl}: unterminated string")) };
                step!();
                match d {
                    '"' => break,
                    '\\' => {
                        let Some(&e) = chars.get(i) else { return Err(format!("{l}:{cl}: unterminated string")) };
                        step!();
                        match e {
                            'n' => s.push('\n'),
                            't' => s.push('\t'),
                            'r' => s.push('\r'),
                            '"' => s.push('"'),
                            '\\' => s.push('\\'),
                            'u' => {
                                if chars.get(i) != Some(&'{') {
                                    return Err(format!("{line}:{col}: expected '{{' after \\u"));
                                }
                                step!();
                                let mut hex = String::new();
                                while chars.get(i).is_some_and(|h| *h != '}') {
                                    hex.push(chars[i]);
                                    step!();
                                }
                                step!();
                                let ch = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32).ok_or_else(|| format!("{l}:{cl}: bad \\u escape"))?;
                                s.push(ch);
                            }
                            other => return Err(format!("{l}:{cl}: unknown escape \\{other}")),
                        }
                    }
                    d => s.push(d),
                }
            }
            out.push((Tok::Str(s), l, cl));
        } else if c.is_ascii_digit() || (c == '-' && chars.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
            let mut text = String::new();
            let mut float = false;
            text.push(c);
            step!();
            while let Some(&d) = chars.get(i) {
                let exp_sign = matches!(d, '+' | '-') && matches!(text.chars().last(), Some('e' | 'E')) && float;
                if d.is_ascii_digit() {
                    text.push(d);
                } else if d == '.' || ((d == 'e' || d == 'E') && !text.contains(['e', 'E'])) {
                    float = true;
                    text.push(d);
                } else if exp_sign {
                    text.push(d);
                } else if d.is_ascii_alphabetic() || d == '_' {
                    break;
                } else {
                    break;
                }
                step!();
            }
            if text.starts_with('-') && chars.get(i).is_some_and(|d| word_char(*d)) {
                return Err(format!("{l}:{cl}: bad number"));
            }
            if float {
                out.push((Tok::Float(text.parse().map_err(|_| format!("{l}:{cl}: bad number {text:?}"))?), l, cl));
            } else {
                out.push((Tok::Int(text.parse().map_err(|_| format!("{l}:{cl}: bad number {text:?}"))?), l, cl));
            }
        } else if word_char(c) {
            let mut w = String::new();
            while chars.get(i).is_some_and(|d| word_char(*d)) {
                w.push(chars[i]);
                step!();
            }
            out.push((Tok::Word(w), l, cl));
        } else if "{}[]=;,".contains(c) {
            step!();
            out.push((Tok::Sym(c), l, cl));
        } else {
            return Err(format!("{l}:{cl}: unexpected character {c:?}"));
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<(Tok, u32, u32)>,
    at: usize,
}

impl Parser {
    fn pos(&self) -> (u32, u32) {
        self.toks.get(self.at).map(|t| (t.1, t.2)).or_else(|| self.toks.last().map(|t| (t.1, t.2 + 1))).unwrap_or((1, 1))
    }

    fn fail<T>(&self, what: &str) -> Result<T, String> {
        let (l, c) = self.pos();
        let found = match self.toks.get(self.at) {
            Some((Tok::Word(w), ..)) => format!("{w:?}"),
            Some((Tok::Str(s), ..)) => format!("{s:?}"),
            Some((Tok::Int(n), ..)) => n.to_string(),
            Some((Tok::Float(n), ..)) => n.to_string(),
            Some((Tok::Sym(s), ..)) => format!("'{s}'"),
            None => "the end of the file".to_string(),
        };
        Err(format!("{l}:{c}: expected {what}, found {found}"))
    }

    fn sym(&mut self, c: char) -> Result<(), String> {
        if matches!(self.toks.get(self.at), Some((Tok::Sym(s), ..)) if *s == c) {
            self.at += 1;
            Ok(())
        } else {
            self.fail(&format!("'{c}'"))
        }
    }

    fn is_sym(&self, c: char) -> bool {
        matches!(self.toks.get(self.at), Some((Tok::Sym(s), ..)) if *s == c)
    }

    fn key(&mut self) -> Result<String, String> {
        match self.toks.get(self.at) {
            Some((Tok::Word(w), ..)) => {
                let w = w.clone();
                self.at += 1;
                Ok(w)
            }
            Some((Tok::Str(s), ..)) => {
                let s = s.clone();
                self.at += 1;
                Ok(s)
            }
            Some((Tok::Int(n), ..)) => {
                let s = n.to_string();
                self.at += 1;
                Ok(s)
            }
            _ => self.fail("a key"),
        }
    }

    fn file(&mut self) -> Result<Table, String> {
        let kind = match self.toks.get(self.at) {
            Some((Tok::Word(w), ..)) => w.clone(),
            _ => return self.fail("the kind of the spec"),
        };
        self.at += 1;
        let name = self.key()?;
        self.sym('{')?;
        let mut table = self.entries()?;
        self.sym('}')?;
        if self.at < self.toks.len() {
            return self.fail("the end of the file");
        }
        if kind != PLAIN_KIND {
            table.insert("kind".into(), Value::String(kind));
        }
        table.insert("name".into(), Value::String(name));
        Ok(table)
    }

    fn entries(&mut self) -> Result<Table, String> {
        let mut table = Table::new();
        while !self.is_sym('}') && self.at < self.toks.len() {
            let (l, c) = self.pos();
            let key = self.key()?;
            let value = if self.is_sym('{') {
                self.sym('{')?;
                let t = self.entries()?;
                self.sym('}')?;
                Value::Table(t)
            } else {
                self.sym('=')?;
                let v = self.value()?;
                self.sym(';')?;
                v
            };
            if table.insert(key.clone(), value).is_some() {
                return Err(format!("{l}:{c}: {key:?} is defined twice"));
            }
        }
        Ok(table)
    }

    fn value(&mut self) -> Result<Value, String> {
        let Some((tok, ..)) = self.toks.get(self.at).cloned() else { return self.fail("a value") };
        match tok {
            Tok::Str(s) => {
                self.at += 1;
                Ok(Value::String(s))
            }
            Tok::Int(n) => {
                self.at += 1;
                Ok(Value::Integer(n))
            }
            Tok::Float(n) => {
                self.at += 1;
                Ok(Value::Float(n))
            }
            Tok::Word(w) if w == "true" || w == "false" => {
                self.at += 1;
                Ok(Value::Boolean(w == "true"))
            }
            Tok::Sym('[') => {
                self.at += 1;
                let mut items = Vec::new();
                while !self.is_sym(']') {
                    items.push(self.value()?);
                    if self.is_sym(',') {
                        self.at += 1;
                    } else if !self.is_sym(']') {
                        return self.fail("',' or ']'");
                    }
                }
                self.sym(']')?;
                Ok(Value::Array(items))
            }
            Tok::Sym('{') => {
                self.at += 1;
                let mut table = Table::new();
                while !self.is_sym('}') {
                    let (l, c) = self.pos();
                    let key = self.key()?;
                    self.sym('=')?;
                    let v = self.value()?;
                    if table.insert(key.clone(), v).is_some() {
                        return Err(format!("{l}:{c}: {key:?} is defined twice"));
                    }
                    if self.is_sym(',') {
                        self.at += 1;
                    } else if !self.is_sym('}') {
                        return self.fail("',' or '}'");
                    }
                }
                self.sym('}')?;
                Ok(Value::Table(table))
            }
            _ => self.fail("a value"),
        }
    }
}
