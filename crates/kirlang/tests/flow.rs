use kir::{Body, Target};
use kirlang::{Shape, parse};

fn err(body: &str) -> String {
    let src = format!(
        "kernel k per block (row) threads 64 {{\n    param x: f32[_, 8] activation read;\n    param n: i32[_] activation read;\n    param y: f32[_] activation write;\n    param h: u32[_] activation write;\n{body}\n}}\n"
    );
    parse(&src).expect_err(&src).to_string()
}

#[test]
fn mistakes_name_their_line_and_column() {
    for (body, want) in [
        ("    y[0] = f32(threadIdx);", "6:16: threadIdx names the GPU"),
        ("    let lane = 1;", "6:9: lane names the GPU"),
        ("    for i < 8 per thread { let v = x[0, i]; barrier; }", "6:45: a barrier needs every thread"),
        ("    for i < 8 per thread { let s = sum(j < 8 per lane: x[i, j]); }", "j is spread over threads that already hold one part each"),
        ("    let v = 1.0;\n    v = 2.0;", "7:5: v is not a var"),
        ("    let v = 1;\n    let v = 2;", "7:9: v is defined twice"),
        ("    x[0, 0] = 1.0;", "6:5: x is a read param"),
        ("    y[0] = x[0];", "6:12: x has 2 axes, it is read with 1"),
        ("    y[0] = 1.0 + n[0];", "6:16: 1.0 is f32 and n[0] is i32"),
        ("    y[x[0, 0]] = 1.0;", "an index is a whole number"),
        ("    let v = 1.5 & 2.5;", "& needs whole numbers"),
        ("    if n[0] { y[0] = 1.0; }", "n[0] is not a condition"),
        ("    for i < 8 per thread { shared s: f32[4]; }", "declared at the top of the body"),
        ("    shared s: f32[width];", "width is not defined; a model value needs `symbol width: i32;`"),
        ("    atomic add h[0], sum(i < 8 per thread: x[0, i]);", "this needs u32"),
        ("    let v = sum(i < 8 per block, thread: x[0, i]);", "a fold over the grid ends in memory"),
        ("    let v = argmax(i < 8 per thread: x[0, i]);", "gives a value and an index"),
        ("    let v = select(n[0] > 0, sum(i < 8 per thread: x[0, i]), 0.0);", "would run whatever the condition says"),
        ("    for i < 8 unroll 2 per thread { y[i] = 1.0; }", "i is unrolled, so its body only loads and computes"),
        ("    let v = x[0, 0 .. +3];", "one access moves 32, 64 or 128"),
        ("    return 1.0;", "a kernel returns nothing"),
        ("    var v = 0.0;\n    for i < 8 per thread { v = x[0, i]; }\n    y[0] = v;", "differs by thread and this runs once"),
    ] {
        let got = err(body);
        assert!(got.contains(want), "{body}\n{got}\nwants {want}");
    }
    let launch = "kernel k per block threads launch { param x: f32[_] activation read; param y: f32[_] activation write; y[0] = sum(i < 8 per thread: x[i]); }";
    let e = kirlang::lower(&parse(launch).unwrap(), &Target::sm_120(), &Shape::new()).unwrap_err().to_string();
    assert!(e.contains("a reduction needs a fixed thread count"), "{e}");
}

#[test]
fn a_constant_never_narrows_to_a_type_it_does_not_fit() {
    let text = |body: &str| {
        let src = format!("kernel k per block threads 64 {{ param n: i32[_] activation read; param y: u32[_] activation write; {body} }}");
        let k = kirlang::lower(&parse(&src).unwrap_or_else(|e| panic!("{e}")), &Target::sm_120(), &Shape::new()).unwrap().remove(0);
        kirlang::emit(&[k]).unwrap()
    };
    let wide = text("for i < 0x100000000 per block, thread { y[i] = u32(i); }");
    assert!(wide.contains("for (long long v_i") && !wide.contains("(int)4294967296"), "{wide}");
    let swapped = text("for i in 0x100000000 to 0x100000040 per thread { y[i] = u32(i); }");
    assert!(swapped.contains("for (long long v_i"), "{swapped}");
    assert!(text("y[0] = 4294967295;").contains("(unsigned)4294967295"));
    for (body, want) in [("    var v = 1;\n    v = 0x100000000;", "4294967296 is i64, this needs i32"), ("    h[0] = 0x100000000;", "4294967296 is i64, this needs u32")] {
        let got = err(body);
        assert!(got.contains(want), "{got}");
    }
}

#[test]
fn kernels_of_statements_round_trip_through_the_printer() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../specrt/kernels");
    let mut seen = 0;
    for f in std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()) {
        let src = std::fs::read_to_string(&f).unwrap();
        if !src.contains(" per block") || src.starts_with("import") {
            continue;
        }
        let strip = |mut m: kirlang::Module| {
            m.erase_spans();
            m
        };
        let first = parse(&src).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
        let printed = first.to_string();
        let again = parse(&printed).unwrap_or_else(|e| panic!("{}: {e}\n{printed}", f.display()));
        assert_eq!(strip(first), strip(again), "{}", f.display());
        seen += 1;
    }
    assert!(seen >= 5, "{seen}");
}

#[test]
fn a_lone_thread_writes_what_every_thread_knows() {
    let src = "kernel k per block threads 64 { param x: f32[_] activation read; param y: f32[_] activation write; y[0] = x[0]; for r < 2 per warp { y[1 + r] = x[r]; } for i < 64 per thread { y[3 + i] = x[i]; } }";
    let k = kirlang::lower(&parse(src).unwrap(), &Target::sm_120(), &Shape::new()).unwrap().remove(0);
    let Body::Ir(ir) = &k.body else { panic!("{k}") };
    let text = ir.describe();
    for by in ["thread 0", "lane 0"] {
        assert_eq!(text.matches(by).count(), 1, "{text}");
    }
    assert_eq!(text.matches("store ").count(), 3, "{text}");
}
