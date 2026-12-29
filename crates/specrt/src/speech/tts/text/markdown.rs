use std::borrow::Cow;

fn closing(text: &str, open: char, close: char) -> Option<usize> {
    let mut depth = 0usize;
    for (i, c) in text.char_indices() {
        if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

fn without_brackets(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(at) = rest.find('[') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let Some(end) = closing(rest, '[', ']') else { break };
        let (label, after) = (&rest[1..end], &rest[end + 1..]);
        if let Some(url_end) = after.starts_with('(').then(|| closing(after, '(', ')')).flatten() {
            out.push_str(label);
            rest = &after[url_end + 1..];
        } else if label.contains(|c: char| c.is_ascii_digit()) && label.chars().all(|c| c.is_ascii_digit() || " ,-–".contains(c)) {
            out.truncate(out.trim_end().len());
            rest = after;
        } else {
            out.push('[');
            rest = &rest[1..];
        }
    }
    out.push_str(rest);
    out
}

fn unmarked(line: &str) -> String {
    let body = line.trim_start();
    if let Some(quoted) = body.strip_prefix("> ").filter(|q| !q.starts_with(|c: char| c.is_ascii_digit())) {
        return unmarked(quoted);
    }
    let heading = body.trim_start_matches('#');
    if heading.len() < body.len() && heading.starts_with(' ') {
        let mut title = without_brackets(heading.trim());
        if title.ends_with(char::is_alphanumeric) {
            title.push('.');
        }
        return title;
    }
    without_brackets(line)
}

pub(super) fn strip(text: &str) -> Cow<'_, str> {
    if !text.contains(['[', '#', '>']) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(text.split('\n').map(unmarked).collect::<Vec<_>>().join("\n"))
}
