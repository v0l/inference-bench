use kirlang::{Module, parse};

fn kernels() -> Vec<(String, String)> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut out: Vec<(String, String)> = [root.join("tests/kernels"), root.join("../specrt/specs")]
        .iter()
        .flat_map(|d| std::fs::read_dir(d).unwrap())
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "kir"))
        .map(|p| (p.file_name().unwrap().to_string_lossy().to_string(), std::fs::read_to_string(&p).unwrap()))
        .filter(|(_, src)| kir::module::is_native_kernel(src))
        .collect();
    out.sort();
    out
}

fn bare(mut m: Module) -> Module {
    m.erase_spans();
    m
}

fn err(src: &str) -> (u32, u32, String) {
    let e = parse(src).expect_err(src);
    let d = &e.0[0];
    (d.span.line, d.span.col, d.message.clone())
}

fn assert_err(src: &str, line: u32, col: u32, has: &str) {
    let (l, c, m) = err(src);
    assert_eq!((l, c), (line, col), "{m}\n{src}");
    assert!(m.contains(has), "{m:?} does not contain {has:?}");
}

const OK: &str = "kernel k over n per group threads 32 {\n    param x: f32 activation read;\n    param y: f32 activation write;\n    let v = x[row * n + i];\n    y[row * n + i] = v;\n}\n";

#[test]
fn every_example_round_trips_through_the_printer() {
    assert_eq!(kernels().len(), 214);
    for (name, src) in kernels() {
        let m = parse(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        let printed = m.to_string();
        assert_eq!(printed, src, "{name}: the examples are written in printer form");
        let again = parse(&printed).unwrap();
        assert_eq!(bare(again.clone()), bare(m), "{name}");
        assert_eq!(again.to_string(), printed, "{name}");
    }
}

#[test]
fn printing_keeps_precedence_and_drops_comments_and_spacing() {
    let src = "// gates\nkernel k over n per group threads 32 {\n param x: f32 activation read; param y: f32 activation write;\n let v = x[row*n+i];\n let w = (v - 1.0) * -(v + 2.0) / (v * 3.0);\n let c = select(v < 1.0 && (v > 0.0 || v == 2.0), v - (v - 1.0), 1.0e-3);\n y[(row)*n + i] = w + c; }";
    let m = parse(src).unwrap();
    let printed = m.to_string();
    assert!(printed.contains("let w = (v - 1.0) * -(v + 2.0) / (v * 3.0);"), "{printed}");
    assert!(printed.contains("select(v < 1.0 && (v > 0.0 || v == 2.0), v - (v - 1.0), 1.0e-3)"), "{printed}");
    assert_eq!(bare(parse(&printed).unwrap()), bare(m));
}

#[test]
fn lowering_a_printed_module_gives_the_same_description() {
    for (name, src) in kernels() {
        let m = parse(&src).unwrap();
        let again = parse(&m.to_string()).unwrap();
        assert_eq!(kirlang::toml(&m).unwrap(), kirlang::toml(&again).unwrap(), "{name}");
    }
}

#[test]
fn storage_types_parse_and_print() {
    for ty in ["f16", "u8", "bf16"] {
        let src = OK.replace("param x: f32", &format!("param x: {ty}"));
        let m = parse(&src).unwrap_or_else(|e| panic!("{ty}: {e}"));
        assert_eq!(m.to_string(), src);
        assert!(kirlang::toml(&m).unwrap()[0].contains(&format!("type = \"{ty}\"")));
    }
}

#[test]
fn a_kernel_extent_is_a_product_of_sizes() {
    let m = parse(&std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../specrt/specs/ple_conv.kir")).unwrap()).unwrap();
    assert_eq!(m.kernels[0].extent.text(), "streams * hidden");
    assert_err(&OK.replace("over n ", "over n * 1.5 "), 1, 19, "not a whole number");
}

#[test]
fn a_lex_error_names_line_and_column() {
    assert_err("kernel k over n per group threads 32 {\n    let v = $;\n}", 2, 13, "unexpected character '$'");
}

#[test]
fn a_parse_error_names_what_it_expected() {
    assert_err("kernel k over n per group threads 32 {\n    param x: f32 activation read\n}", 3, 1, "expected ';', found '}'");
    assert_err("kernel k over n per lane threads 32 {}", 1, 21, "expected row, element, group, scan or head");
    assert_err("kernel k over n per group threads 32 {\n    param x: f64 activation read;\n}", 2, 14, "expected f32, bf16");
    assert_err("kernel k over n per group threads 32 {\n    param x: f32 scratch read;\n}", 2, 18, "activation, weight or value");
    assert_err("kernel k over n per group threads 32 {\n    let v = (1.0 + ;\n}", 2, 20, "expected an expression");
    assert_err("kernel k over n per group threads 32 {", 1, 39, "expected '}', found the end of the file");
    assert_err("kernel k over 1.5 per group threads 32 {}", 1, 15, "not a whole number");
}

#[test]
fn an_unknown_name_is_reported_where_it_is_used() {
    assert_err(&OK.replace("y[row * n + i] = v;", "y[row * n + i] = q;"), 5, 22, "unknown name \"q\"");
    assert_err(&OK.replace("let v = x[row * n + i];", "let v = z[row * n + i];"), 4, 13, "unknown buffer \"z\"");
}

#[test]
fn a_name_defined_twice_is_an_error() {
    assert_err(&OK.replace("    y[", "    let v = 1.0;\n    y["), 5, 9, "\"v\" is defined twice");
    assert_err(&OK.replace("let v = x", "let i = x").replace("= v;", "= 1.0;"), 4, 9, "axis or a builtin");
    assert_err(&format!("{OK}{OK}"), 7, 8, "kernel \"k\" is defined twice");
}

#[test]
fn an_unknown_function_or_wrong_arity_is_an_error() {
    assert_err(&OK.replace("= v;", "= expf(v);"), 5, 22, "unknown function \"expf\"");
    assert_err(&OK.replace("= v;", "= exp(v, v);"), 5, 22, "exp takes 1 arguments");
    assert_err(&OK.replace("= v;", "= rms_norm(v, 1.0);"), 5, 22, "rms_norm is only");
}

#[test]
fn a_read_or_store_against_the_access_mode_is_an_error() {
    assert_err(&OK.replace("y[row * n + i] = v;", "x[row * n + i] = v;"), 5, 5, "store to \"x\", which is a read param");
    assert_err(&OK.replace("let v = x[", "let v = y["), 4, 13, "read of \"y\", which is a write param");
    assert_err(&OK.replace("= v;", "= v + x[i];"), 5, 26, "a buffer read is the whole right side of a let");
    assert_err(&OK.replace("= v;", "= v * x;"), 5, 26, "\"x\" is a buffer");
}

#[test]
fn a_non_affine_index_is_an_error() {
    assert_err(&OK.replace("y[row * n + i]", "y[row * i]"), 5, 11, "not affine in i, row and grp: row * i");
    assert_err(&OK.replace("y[row * n + i]", "y[row * n + exp(i)]"), 5, 17, "index calls \"exp\"");
    assert_err(&OK.replace("y[row * n + i]", "y[row * n + i / 2]"), 5, 19, "not affine");
    assert_err(&OK.replace("y[row * n + i]", "y[row * n + v]"), 5, 17, "not an axis, a model symbol or a value param");
    assert_err(&OK.replace("y[row * n + i]", "y[row * n + x[i]]"), 5, 17, "not affine");
    assert_err(&OK.replace("y[row * n + i]", "y[row * n - i]"), 5, 5, "the i term of an index is negative");
}

#[test]
fn a_construct_the_shape_does_not_have_is_an_error() {
    let element = OK.replace("per group", "per element");
    assert_err(&element.replace("y[row * n + i]", "y[grp * n + i]"), 5, 7, "grp is only an axis of a per group kernel");
    assert_err(&element.replace("    y[", "    let s = reduce sum(v);\n    y["), 5, 13, "a per element kernel has no reduce");
    assert_err(&OK.replace("per group", "per row").replace("    y[", "    let s = reduce max(v);\n    y["), 5, 13, "reduce max needs a per group kernel");
    assert_err(&OK.replace("let v", "keep v"), 4, 10, "keep is for per row");
    assert_err(
        &OK.replace("per group", "per row").replace("    y[row * n + i] = v;", "    y[row * 3 + i] = v;\n    let u = x[row * n + 2 * i + 2];"),
        6,
        13,
        "a strided index 2 * i takes a whole offset below 2",
    );
}

#[test]
fn naming_the_gpu_is_refused() {
    assert_err(&OK.replace("y[row * n + i]", "y[blockIdx * n + i]"), 5, 7, "blockIdx names the GPU");
    assert_err(&OK.replace("threads 32", "threads warpSize"), 1, 1, "warpSize names the GPU");
    assert_err(&OK.replace("= v;", "= v * lane;"), 5, 26, "lane names the GPU");
    assert_err(&OK.replace("param y", "param threadIdx").replace("y[", "threadIdx["), 3, 11, "threadIdx names the GPU");
}

#[test]
fn emitter_hints_are_checked() {
    assert_err(&OK.replace("    param x", "    address base;\n    param x"), 2, 5, "address base is for per row");
    assert_err(&OK.replace("    param x", "    address top;\n    param x"), 2, 13, "expected base");
    assert_err(&OK.replace("let v", "keep cuda v"), 4, 15, "keep is for per row");
    let src = OK.replace("per group", "per row").replace("    param x", "    const c = 2 fold wgsl;\n    address base;\n    param x").replace("let v", "keep wgsl v");
    let m = parse(&src).unwrap();
    assert_eq!(m.to_string(), src);
    let toml = kirlang::toml(&m).unwrap().remove(0);
    assert!(toml.contains("fold = true") && toml.contains("wgsl_const = true") && toml.contains("address = \"base\"") && toml.contains("materialize = \"wgsl\""), "{toml}");
}

#[test]
fn a_kernel_without_a_store_is_an_error() {
    assert_err("kernel k over n per group threads 32 {\n    param x: f32 activation read;\n    let v = x[i];\n}", 1, 1, "kernel \"k\" stores nothing");
}

#[test]
fn compose_accesses_to_one_buffer_must_share_the_row_step() {
    let src = "kernel k over n per row threads 256 {\n    param x: f32 activation read;\n    param y: f32 activation write;\n    let a = x[row * width + i];\n    let b = x[row * 2 * width + i];\n    y[row * width + i] = a + b;\n}";
    assert_err(src, 5, 13, "one buffer advances by one row step");
}

#[test]
fn diagnostics_print_as_line_colon_column() {
    let e = parse("kernel k over n per group threads 32 {\n  let v = $;\n}").unwrap_err();
    assert_eq!(e.to_string(), "2:11: unexpected character '$'");
}

#[test]
fn the_checker_reports_every_error_in_order() {
    let src = OK.replace("let v = x[row * n + i];", "let v = z[row * n + i];").replace("= v;", "= q;");
    let e = parse(&src).unwrap_err();
    let at: Vec<(u32, u32)> = e.0.iter().map(|d| (d.span.line, d.span.col)).collect();
    assert_eq!(at, [(4, 13), (5, 22)], "{e}");
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn pick<'a>(&mut self, v: &[&'a str]) -> &'a str {
        v[(self.next() % v.len() as u64) as usize]
    }
}

const WORDS: [&str; 48] = [
    "kernel",
    "k",
    "over",
    "n",
    "per",
    "row",
    "element",
    "group",
    "threads",
    "32",
    "{",
    "}",
    "param",
    "x",
    "y",
    ":",
    "f32",
    "stored",
    "(",
    ")",
    "activation",
    "weight",
    "write",
    "read",
    ";",
    "let",
    "keep",
    "=",
    "reduce",
    "sum",
    "max",
    "[",
    "]",
    "i",
    "grp",
    "+",
    "-",
    "*",
    "/",
    "<=",
    "&&",
    "exp",
    "select",
    ",",
    "1.0",
    "rms_norm",
    "word",
    "const",
];

#[test]
fn random_token_streams_never_panic() {
    let mut rng = Rng(0x9e3779b97f4a7c15);
    for _ in 0..20000 {
        let n = (rng.next() % 40) as usize;
        let src: Vec<&str> = (0..n).map(|_| rng.pick(&WORDS)).collect();
        let _ = parse(&src.join(" "));
    }
}

#[test]
fn mutated_examples_never_panic() {
    let mut rng = Rng(42);
    let rounds = if std::env::var_os("TEST_SWEEP").is_some() { 3000 } else { 300 };
    for (_, src) in kernels() {
        let chars: Vec<char> = src.chars().collect();
        for _ in 0..rounds {
            let mut c = chars.clone();
            for _ in 0..(1 + rng.next() % 4) {
                let at = (rng.next() % c.len().max(1) as u64) as usize;
                if c.is_empty() {
                    break;
                }
                match rng.next() % 3 {
                    0 => {
                        c.remove(at);
                    }
                    1 => c.insert(at, "[](){};:=+-*/<>!&|.$0e_a".chars().nth((rng.next() % 24) as usize).unwrap()),
                    _ => {
                        let other = (rng.next() % c.len() as u64) as usize;
                        c.swap(at, other)
                    }
                }
            }
            let text: String = c.into_iter().collect();
            if let Ok(m) = parse(&text) {
                let _ = kirlang::lower(&m, &kir::Target::sm_120(), &kir::desc::Shape::new());
            }
        }
    }
}

#[test]
fn the_crate_names_no_gpu_or_model_architecture() {
    let names = [
        "deepseek",
        "glm",
        "gpt_oss",
        "mamba",
        "llama",
        "mixtral",
        "gemma",
        "phi3",
        "falcon",
        "olmo",
        "minimax",
        "kimi",
        "nemotron",
        "granite",
        "qwen",
        "sm_90",
        "hopper",
        "blackwell",
        "ampere",
        "rdna",
    ];
    let mut dirs = vec![std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src")];
    while let Some(dir) = dirs.pop() {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                dirs.push(p);
                continue;
            }
            let text = std::fs::read_to_string(&p).unwrap().to_lowercase();
            for n in names {
                assert!(!text.contains(n), "{} names {n}", p.display());
            }
        }
    }
}
