use std::path::{Path, PathBuf};

const NAMES: &[&str] = &["deepseek", "glm", "gpt_oss", "gptoss", "mamba", "llama", "mixtral", "gemma", "phi3", "falcon", "olmo", "minimax", "kimi", "nemotron", "granite", "qwen"];

#[derive(PartialEq)]
enum Kind {
    Permanent,
    Debt,
}

struct Entry {
    path: &'static str,
    lines: usize,
    kind: Kind,
    note: &'static str,
}

const ALLOWED: &[Entry] = &[
    Entry { path: "cli/src/main.rs", lines: 1, kind: Kind::Permanent, note: "help text names other engines" },
    Entry {
        path: "core/src/library.rs",
        lines: 45,
        kind: Kind::Permanent,
        note: "the llama.cpp and vLLM backend names and their published architecture registries, used to report whether those other backends could run a model; no branching on a model name for specrt",
    },
    Entry { path: "server/src/app.rs", lines: 2, kind: Kind::Permanent, note: "route docs name the llama.cpp dialect" },
    Entry { path: "server/src/config.rs", lines: 1, kind: Kind::Permanent, note: "the qwen3_xml tool parser id, a wire format name chosen in config" },
    Entry { path: "ui/src/load.rs", lines: 1, kind: Kind::Permanent, note: "example served name shown as a hint" },
    Entry { path: "ui/src/models.rs", lines: 1, kind: Kind::Permanent, note: "example search text shown as a hint" },
];

fn allowed(rel: &str) -> usize {
    ALLOWED.iter().find(|e| e.path == rel).map_or(0, |e| e.lines)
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
    name == "tests.rs" || name.ends_with("_tests.rs") || path.components().any(|c| c.as_os_str() == "tests")
}

fn is_cfg_test(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|a| a.path().is_ident("cfg") && a.parse_args::<syn::Ident>().is_ok_and(|i| i == "test"))
}

fn collect_test_ranges(items: &[syn::Item], out: &mut Vec<(usize, usize)>) {
    use syn::spanned::Spanned;
    for item in items {
        let attrs: &[syn::Attribute] = match item {
            syn::Item::Mod(m) => &m.attrs,
            syn::Item::Fn(f) => &f.attrs,
            syn::Item::Impl(i) => &i.attrs,
            syn::Item::Use(u) => &u.attrs,
            syn::Item::Const(c) => &c.attrs,
            syn::Item::Static(s) => &s.attrs,
            syn::Item::Struct(s) => &s.attrs,
            syn::Item::Enum(e) => &e.attrs,
            syn::Item::Type(t) => &t.attrs,
            syn::Item::Trait(t) => &t.attrs,
            _ => &[],
        };
        if is_cfg_test(attrs) {
            let span = item.span();
            out.push((span.start().line, span.end().line));
        } else if let syn::Item::Mod(m) = item
            && let Some((_, inner)) = &m.content
        {
            collect_test_ranges(inner, out);
        }
    }
}

fn non_test_hits(path: &Path) -> Vec<(usize, &'static str)> {
    let text = std::fs::read_to_string(path).unwrap();
    if is_test_file(path) {
        return Vec::new();
    }
    let file = syn::parse_file(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut skip = Vec::new();
    collect_test_ranges(&file.items, &mut skip);
    text.lines()
        .enumerate()
        .filter(|(n, _)| !skip.iter().any(|(a, b)| (*a..=*b).contains(&(n + 1))))
        .filter_map(|(n, line)| {
            let lower = line.to_lowercase();
            NAMES.iter().find(|name| lower.contains(*name)).map(|name| (n + 1, *name))
        })
        .collect()
}

#[test]
fn architecture_names_stay_inside_the_allowlist() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(crates).unwrap() {
        let src = entry.unwrap().path().join("src");
        if src.is_dir() {
            sources(&src, &mut files);
        }
    }
    let mut failures = Vec::new();
    for file in &files {
        let rel = file.strip_prefix(crates).unwrap().to_string_lossy().replace('\\', "/");
        let hits = non_test_hits(file);
        let found = hits.len();
        let limit = allowed(&rel);
        if found > limit {
            let lines: Vec<String> = hits.iter().map(|(n, name)| format!("{rel}:{n} {name}")).collect();
            failures.push(format!("{rel}: {found} lines name an architecture, {limit} allowed; lines: {}", lines.join(", ")));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

const PASS_FILES: &[&str] = &["specrt/src/compile.rs", "specrt/src/fusion.rs", "specrt/src/signature.rs", "kir/src/heavy.rs"];

const PASS_FORBIDDEN: &[&str] = &["Block::", "spec.attention.qk_norm_full", "spec.norm.sandwich", "spec.moe", "spec.linear_attention", "DeviceMatrix"];

#[test]
fn pass_and_cost_files_name_no_architecture() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut failures = Vec::new();
    for rel in PASS_FILES {
        let text = std::fs::read_to_string(crates.join(rel)).unwrap();
        for (n, line) in text.lines().enumerate() {
            let lower = line.to_lowercase();
            if let Some(name) = NAMES.iter().find(|name| lower.contains(*name)) {
                failures.push(format!("{rel}:{}: names {name}", n + 1));
            }
        }
        if *rel != "specrt/src/signature.rs" {
            for f in PASS_FORBIDDEN.iter().filter(|f| text.contains(*f)) {
                failures.push(format!("{rel}: reads {f}, a pass reads signatures and the target only"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn the_pass_guard_sees_a_planted_name() {
    let lower = "if spec.name.contains(\"qwen\") {".to_lowercase();
    assert!(NAMES.iter().any(|n| lower.contains(n)));
    assert!(PASS_FORBIDDEN.iter().any(|f| "match spec.block(i) { Block::Linear => }".contains(f)));
}

#[test]
fn allowlist_has_no_stale_entries() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut failures = Vec::new();
    for entry in ALLOWED {
        let hits = non_test_hits(&crates.join(entry.path));
        if hits.len() < entry.lines {
            let lines: Vec<String> = hits.iter().map(|(n, name)| format!("{n} {name}")).collect();
            failures.push(format!("{}: allowlist {} but only {} lines ({}), lower it", entry.path, entry.lines, hits.len(), lines.join(", ")));
        }
        assert!(!entry.note.is_empty(), "{} needs a reason", entry.path);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn runtime_lines(path: &Path) -> usize {
    non_test_hits(path).len()
}

fn has_issue_number(note: &str) -> bool {
    note.split('#').skip(1).any(|rest| rest.chars().next().is_some_and(|c| c.is_ascii_digit()))
}

#[test]
fn engine_crates_name_no_architecture_outside_tests_unless_debt_with_an_issue() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut failures = Vec::new();
    for entry in ALLOWED {
        let engine = entry.path.starts_with("specrt/src/") || entry.path.starts_with("kir/src/");
        if entry.kind == Kind::Debt && !has_issue_number(entry.note) {
            failures.push(format!("{}: debt entry without an issue number", entry.path));
        }
        if engine && entry.kind == Kind::Permanent && runtime_lines(&crates.join(entry.path)) > 0 {
            failures.push(format!("{}: names an architecture outside tests, so it is debt and needs an issue", entry.path));
        }
    }
    let mut files = Vec::new();
    for dir in ["specrt/src", "kir/src"] {
        sources(&crates.join(dir), &mut files);
    }
    for file in files {
        let rel = file.strip_prefix(crates).unwrap().to_string_lossy().replace('\\', "/");
        let listed = ALLOWED.iter().any(|e| e.path == rel);
        if runtime_lines(&file) > 0 && !listed {
            failures.push(format!("{rel}: architecture name outside tests and not listed as debt"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
