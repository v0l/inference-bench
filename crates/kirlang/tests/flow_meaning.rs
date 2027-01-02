use kir::ir::interp::{Launch, Memory, run_typed};
use kir::{Body, Kernel, Target};
use kirlang::{Shape, parse};

fn build(src: &str) -> Result<Kernel, String> {
    let module = parse(src).map_err(|e| e.to_string())?;
    Ok(kirlang::lower(&module, &Target::sm_120(), &Shape::new()).map_err(|e| e.to_string())?.remove(0))
}

fn kernel(threads: &str, pre: &str, body: &str) -> String {
    format!(
        "{pre}\nkernel k per block threads {threads} {{ param x: f32[_] activation read; param n: i32[_] activation read; param y: f32[_] activation write; param h: u32[_] activation write; {body} }}"
    )
}

fn made(threads: &str, pre: &str, body: &str) -> Kernel {
    let src = kernel(threads, pre, body);
    build(&src).unwrap_or_else(|e| panic!("{src}\n{e}"))
}

fn go(k: &Kernel, x: Vec<f64>, n: Vec<f64>, grid: i64) -> Memory {
    let Body::Ir(ir) = &k.body else { panic!("{k}") };
    let mut mem: Memory = [("x", x), ("n", n), ("y", vec![0.0; 256]), ("h", vec![0.0; 8])].into_iter().map(|(n, v)| (n.to_string(), v)).collect();
    run_typed(ir, &mut mem, Launch { grid: [grid, 1, 1], threads: None }).unwrap_or_else(|e| panic!("{e}"));
    mem
}

fn text(k: &Kernel) -> String {
    kirlang::emit(std::slice::from_ref(k)).unwrap()
}

fn refused(threads: &str, pre: &str, body: &str, want: &str) {
    let src = kernel(threads, pre, body);
    let got = build(&src).err().unwrap_or_else(|| panic!("{src}\nwas accepted"));
    assert!(got.contains(want), "{src}\n{got}\nwants {want}");
}

#[test]
fn a_loop_is_not_fused_into_the_loop_that_builds_what_it_reads() {
    let k = made("32", "", "var a = 0.0; for i < 64 per thread { a += x[i]; } var b = 0.0; for i < 64 per thread { b += a; } let t = reduce max(b); y[0] = t;");
    assert_eq!(go(&k, vec![1.0; 64], vec![], 1)["y"][0], 4.0);
}

#[test]
fn an_unrolled_loop_keeps_the_width_of_its_axis() {
    let k = made("32", "", "let s = i64(n[0]); let e = s + i64(100); let c = sum(i in s to e unroll 2 per thread: select(i - s < i64(100), u32(1), u32(0))); atomic add h[0], c;");
    assert!(!text(&k).contains("int t_0r") || text(&k).contains("long long t_0r"), "{}", text(&k));
    assert!(text(&k).contains("long long t_0r"), "{}", text(&k));
}

#[test]
fn a_shared_array_and_a_local_never_share_a_name() {
    let k = made("32", "", "shared s: f32[2]; s[0] = 1.0; barrier; let s_0 = 5.0; y[0] = s[0] + s_0;");
    let t = text(&k);
    assert_eq!(go(&k, vec![], vec![], 1)["y"][0], 6.0);
    assert!(t.contains("float v_s_0 = 5.0f") && !t.contains("__shared__ float v_s_0;"), "{t}");
}

#[test]
fn a_loop_bound_and_step_are_read_once() {
    let k = made("32", "", "var m = 8; var s = 1; var c = 0; for i in 0 to m step s { m = m - 1; s = s + 1; c += 1; } y[0] = f32(c);");
    assert_eq!(go(&k, vec![], vec![], 1)["y"][0], 8.0);
    let t = text(&k);
    let head = t.lines().find(|l| l.contains("for (int v_i")).unwrap();
    assert!(!head.contains("v_m;") && !head.contains("+= v_s)"), "{t}");
}

#[test]
fn nested_block_loops_take_their_own_grid_axes() {
    let k = made("32", "", "for i < 4 per block { for j < 4 per block { y[i * 4 + j] = 1.0; } }");
    let t = text(&k);
    assert!(t.contains("blockIdx.x") && t.contains("blockIdx.y"), "{t}");
    refused("32", "", "for i < 2 per block { for j < 2 per block { for m < 2 per block { for q < 2 per block { y[q] = 1.0; } } } }", "every grid axis is taken");
}

#[test]
fn a_function_that_writes_acts_once_per_call() {
    let bump = "fn bump(h: u32[_] write) -> u32 { let was = atomic add h[0], 1; return was; }";
    refused("64", bump, "let a = bump(h); y[0] = f32(a);", "once per thread");
    let tick = "fn tick(h: u32[_] write, v: f32) -> f32 { atomic add h[0], 1; return v; }";
    refused("64", tick, "let a = tick(h, 2.0); y[0] = a;", "once per thread");
    let each = made("64", tick, "for t < 64 per thread { y[t] = tick(h, f32(t)); }");
    assert_eq!(go(&each, vec![], vec![], 1)["h"][0], 64.0);
}

#[test]
fn arg_max_returns_a_place_inside_its_range() {
    let k = made("32", "", "let (a, at) = argmax(i in 5 to 10 per thread: u32(0)); let (b, to) = argmin(i in 7 to 40 per thread: inf); y[0] = f32(at); y[1] = f32(to);");
    let out = go(&k, vec![], vec![], 1);
    assert_eq!((out["y"][0], out["y"][1]), (5.0, 7.0), "{}", text(&k));
}

#[test]
fn a_warp_is_thirty_two_threads_or_the_kernel_is_refused() {
    refused("48", "", "for r < 2 per warp { y[r] = 1.0; }", "whole warps");
    refused("48", "", "for r < 2 per lane { y[r] = 1.0; }", "whole warps");
}

#[test]
fn a_wide_value_is_not_a_number() {
    let load = "let v = x[0 .. +4];";
    for use_ in ["y[0] = v * 2.0;", "y[0] = v;", "let w = v;  y[0] = 1.0;", "y[0] = sum(i < 4 per thread: v);"] {
        refused("32", "", &format!("{load} {use_}"), "holds 4 values");
    }
    refused("32", "", "let v = x[0]; y[0] = part(v, 7);", "part");
}

#[test]
fn an_f64_function_keeps_its_name() {
    let src = "kernel k per block threads 32 { param a: f64[_] activation read; param y: f64[_] activation write; y[0] = erf(a[0]) + floor(a[0]); }";
    let t = text(&build(src).unwrap());
    assert!(t.contains("erf(") && !t.contains("er("), "{t}");
}

#[test]
fn a_symbol_can_be_stored() {
    let k = made("32", "", "symbol m: i32 default 7; h[0] = u32(m); y[0] = f32(m);");
    assert_eq!(go(&k, vec![], vec![], 1)["y"][0], 7.0);
    let direct = made("32", "", "symbol g: f32 default 2.5; y[0] = g;");
    assert_eq!(go(&direct, vec![], vec![], 1)["y"][0], 2.5);
}

#[test]
fn a_nest_can_still_pack_e4m3() {
    let src = "kernel k over i < dim(x, 0) per nest threads 256 {\n param x: f32 activation read;\n param y: f32 activation write;\n y[i] = e4m3(x[i]);\n}";
    assert!(text(&build(src).unwrap()).contains("kir_e4m3_round("));
}

#[test]
fn f16_buffers_are_refused_by_name() {
    let src = "kernel k per block threads 32 { param x: f16[_] activation read; param y: f32[_] activation write; y[0] = x[0]; }";
    let got = build(src).unwrap_err();
    assert!(got.contains("no f16 buffers yet"), "{got}");
}

#[test]
fn an_oversized_shared_array_is_an_error() {
    refused("32", "", "shared s: f32[2000000000, 2000000000, 2000000000]; y[0] = 1.0;", "shared");
}
