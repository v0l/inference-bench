use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const SCANNED: &[&str] = &["kir/src", "specrt/src", "core/src"];
const LIMIT_WORDS: &[&str] = &["MAX", "MIN", "LIMIT", "CAP", "SHARED", "SMEM", "REGS", "REGISTER", "BUDGET", "SPAN"];
const KINDS: &[&str] = &["a", "b", "c", "d", "e"];
const SHRINK_ONLY_CEILING: usize = 114;

#[derive(serde::Deserialize)]
struct Allowed {
    allow: Vec<Entry>,
}

#[derive(serde::Deserialize)]
struct Entry {
    file: String,
    value: String,
    count: usize,
    kind: String,
    source: String,
}

fn crates() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn is_test_file(path: &Path) -> bool {
    let name = path.file_name().unwrap().to_string_lossy();
    name == "tests.rs" || name.starts_with("tests_") || name.ends_with("_tests.rs") || path.components().any(|c| c.as_os_str() == "tests")
}

fn runtime_lines(text: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut skip_depth: Option<i64> = None;
    let mut armed = false;
    let mut depth = 0i64;
    for (n, line) in text.lines().enumerate() {
        let trimmed = line.trim_start();
        let opens = line.matches('{').count() as i64;
        let closes = line.matches('}').count() as i64;
        if skip_depth.is_none() && trimmed.starts_with("#[cfg(test)]") {
            armed = true;
            continue;
        }
        if armed && opens > 0 {
            armed = false;
            skip_depth = Some(depth);
        } else if armed && trimmed.ends_with(';') {
            armed = false;
            continue;
        }
        depth += opens - closes;
        if let Some(d) = skip_depth {
            if depth <= d {
                skip_depth = None;
            }
            continue;
        }
        if armed || trimmed.starts_with("//") {
            continue;
        }
        out.push((n + 1, line));
    }
    out
}

fn literals(line: &str) -> Vec<(usize, usize, String)> {
    let b = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let starts = b[i].is_ascii_digit() && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_' || b[i - 1] == b'.'));
        if !starts {
            i += 1;
            continue;
        }
        let s = i;
        while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_') {
            i += 1;
        }
        let digits: String = line[s..i].chars().filter(|c| *c != '_').collect();
        let hex = digits == "0" && i < b.len() && (b[i] == b'x' || b[i] == b'b');
        while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'.') {
            i += 1;
        }
        if !hex && digits.len() >= 3 {
            out.push((s, i, digits));
        }
    }
    out
}

fn compared(before: &str) -> bool {
    let t = before.trim_end();
    let t = t.trim_end_matches(['(', ' ']);
    (t.ends_with('<') && !t.ends_with("<<")) || (t.ends_with('>') && !t.ends_with(">>") && !t.ends_with("->") && !t.ends_with("=>")) || t.ends_with("<=") || t.ends_with(">=")
}

fn limit_const(line: &str) -> bool {
    let t = line.trim_start().trim_start_matches("pub ").trim_start_matches("pub(crate) ");
    let Some(rest) = t.strip_prefix("const ") else { return false };
    let name: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
    LIMIT_WORDS.iter().any(|w| name.contains(w))
}

fn bounded_call(before: &str) -> bool {
    let open = before.rfind('(');
    open.is_some_and(|o| {
        let head = &before[..o];
        (head.ends_with(".min") || head.ends_with(".max") || head.ends_with(".clamp")) && !before[o..].contains(')')
    })
}

fn sized_array(line: &str, s: usize, e: usize) -> bool {
    let before = line[..s].trim_end();
    let after = line[e..].trim_start();
    (before.ends_with(';') && after.starts_with(']'))
        || (before.ends_with('[') && after.starts_with(']') && line.contains("__shared__"))
        || (before.ends_with(',') && after.starts_with('>') && before.contains("array<"))
}

fn hits(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (n, line) in runtime_lines(text) {
        let is_const = limit_const(line);
        for (s, e, v) in literals(line) {
            let before = &line[..s];
            if is_const || compared(before) || bounded_call(before) || sized_array(line, s, e) {
                out.push((n, v));
            }
        }
    }
    out
}

fn scan() -> BTreeMap<(String, String), Vec<usize>> {
    let root = crates();
    let mut found: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    for dir in SCANNED {
        let mut files = Vec::new();
        sources(&root.join(dir), &mut files);
        for f in files.iter().filter(|f| !is_test_file(f)) {
            let rel = f.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
            for (n, v) in hits(&std::fs::read_to_string(f).unwrap()) {
                found.entry((rel.clone(), v)).or_default().push(n);
            }
        }
    }
    found
}

fn allowed() -> Allowed {
    toml::from_str(&std::fs::read_to_string(crates().join("kir/limits_allowed.toml")).unwrap()).unwrap()
}

#[test]
fn every_literal_limit_is_derived_or_listed_with_its_source() {
    let found = scan();
    let list = allowed();
    let mut failures = Vec::new();
    for ((file, value), lines) in &found {
        let room = list.allow.iter().find(|e| &e.file == file && &e.value == value).map_or(0, |e| e.count);
        if lines.len() > room {
            failures.push(format!(
                "{file}:{} literal limit {value} ({} found, {room} listed): derive it from the target or the spec, or list it in crates/kir/limits_allowed.toml with its kind and source",
                lines.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(","),
                lines.len()
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn the_limit_allowlist_only_shrinks() {
    let found = scan();
    let list = allowed();
    let mut failures = Vec::new();
    for e in &list.allow {
        let have = found.get(&(e.file.clone(), e.value.clone())).map_or(0, Vec::len);
        if have < e.count {
            failures.push(format!("{} {}: listed {} but {} found, lower the count or drop the entry", e.file, e.value, e.count, have));
        }
        if !KINDS.contains(&e.kind.as_str()) || e.source.trim().len() < 12 {
            failures.push(format!("{} {}: needs a kind (a to e) and a source a reviewer can check", e.file, e.value));
        }
        if e.kind != "d" && e.kind != "e" && !e.source.contains('#') {
            failures.push(format!("{} {}: a device, model or design bound left as a literal is debt and needs an issue number", e.file, e.value));
        }
    }
    let total: usize = list.allow.iter().map(|e| e.count).sum();
    assert!(total <= SHRINK_ONLY_CEILING, "the allowlist holds {total} literals, above the ceiling {SHRINK_ONLY_CEILING}: derive the new one instead");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn the_limit_guard_sees_planted_limits() {
    let planted =
        "fn f(n: u32) -> bool {\n    const MAX_KEYS: u32 = 12288;\n    let a = [0u8; 4096];\n    n.min(8192) > 12288\n}\n#[cfg(test)]\nmod tests {\n    fn g(n: u32) -> bool { n > 99999 }\n}\n";
    let got: Vec<String> = hits(planted).into_iter().map(|h| h.1).collect();
    assert_eq!(got, ["12288", "4096", "8192", "12288"]);
    assert!(hits("    if (threadIdx.x < 256) {}\n    __shared__ float s[1024];\n").len() == 2);
    assert!(hits("    let x = 0x1000 + 256;\n    let y = v >> 128;\n").is_empty());
}
