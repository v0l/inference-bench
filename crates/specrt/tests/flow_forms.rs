use cudarc::driver::{CudaContext, CudaSlice, DevicePtr, LaunchConfig, PushKernelArg};
use kir::ir::Form;
use kir::ir::interp::{Launch, Memory, run_typed};
use kir::ir::value::V;
use kir::{Body, Kernel, Role, Target};
use specrt::flow_kernels::{DRAFT, kernels};

struct Case {
    name: &'static str,
    src: &'static str,
    args: Vec<(&'static str, Vec<f64>)>,
    grid: [i64; 3],
    want: Vec<(&'static str, Vec<f64>)>,
}

fn noise(n: usize, seed: usize) -> Vec<f64> {
    (0..n).map(|i| ((i * 37 + seed * 11) % 101) as f64 / 8.0 - 6.0).collect()
}

fn ints(n: usize, seed: usize, bound: usize) -> Vec<f64> {
    (0..n).map(|i| ((i * 53 + seed * 29 + i * i) % bound) as f64).collect()
}

fn u64s(v: &[u64]) -> Vec<f64> {
    v.iter().map(|x| f64::from_bits(*x)).collect()
}

const HEAD: &str = "param x: f32[_] activation read; param ids: i32[_] activation read;";

const EVERY_NAME: &str = "shared s: f32[2]; s[0] = 1.0; s[1] = 2.0; barrier; var q = 0.0; for i < 8 unroll 2 per thread { let e = x[i]; q += e; } let v = x[0 .. +4]; y[4 .. +4] = v; y[8 .. +4] = x[0], x[1], x[2], x[3]; let all = reduce sum(q); let (c, d) = two(all); let t = sum(i < 200 per thread: x[i]); let (m, at) = argmax(i < 200 per thread: x[i]); scan sum(i < 64 per thread: x[i]) -> y[i + 16]; y[0] = v[1] + v[2]; y[1] = s[0] + s[1]; y[2] = t + c + d; y[3] = m + f32(at);";

fn naming(held: &[String]) -> String {
    let lets: String = held.iter().enumerate().map(|(i, n)| format!("let {n} = {}.0; ", 1000 + i)).collect();
    let sum: String = held.iter().map(|n| format!(" + {n}")).collect();
    format!("fn two(a: f32) -> (f32, f32) {{ return a * 2.0, a; }}\nkernel k per block threads 128 {{ {HEAD} param y: f32[_] activation write; {lets}{EVERY_NAME} y[12] = 0.0{sum}; }}")
}

fn names_the_emitter_could_take() -> Vec<String> {
    let mut out: Vec<String> = vec!["v_0".into(), "v_1".into()];
    let text = emitted(&naming(&[]));
    for word in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').filter(|w| w.starts_with(|c: char| c.is_ascii_alphabetic())) {
        for name in [Some(word), word.split_once('_').map(|w| w.1)].into_iter().flatten() {
            let free = name.starts_with(|c: char| c.is_ascii_alphabetic()) && !out.iter().any(|o| o == name);
            if free && kirlang::parse(&naming(&[name.to_string()])).ok().is_some_and(|m| kirlang::lower(&m, &Target::sm_120(), &kirlang::Shape::new()).is_ok()) {
                out.push(name.to_string());
            }
        }
    }
    assert!(out.len() > 20, "the emitted text gave only {out:?}");
    out
}

fn cases() -> Vec<Case> {
    let (x, ids) = (noise(200, 1), ints(200, 2, 200));
    let given = |out: usize| vec![("x", x.clone()), ("ids", ids.clone()), ("y", vec![0.0; out])];
    let whole = |v: f64| v as f32 as f64;
    let prefix = |v: &[f64]| {
        v.iter()
            .scan(0.0, |a, v| {
                *a += v;
                Some(*a)
            })
            .collect::<Vec<f64>>()
    };
    let best = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let at = x.iter().position(|v| *v == best).unwrap() as f64;
    let mut out = vec![
        Case {
            name: "an index reads a loaded value",
            src: "for i < 200 per block, thread { y[i] = x[ids[i]]; }",
            args: given(200),
            grid: [2, 1, 1],
            want: vec![("y", ids.iter().map(|i| x[*i as usize]).collect())],
        },
        Case {
            name: "step, if, else, var and while",
            src: "for i in 1 to 200 step 3 per block, thread { var v = 0.0; var n = ids[i]; while n > 0 { n = n / 2; v += 1.0; } if x[i] < 0.0 { y[i] = v; } else if x[i] < 2.0 { y[i] = 50.0; } else { y[i] = -v; } }",
            args: given(200),
            grid: [2, 1, 1],
            want: vec![(
                "y",
                (0..200)
                    .map(|i| {
                        if i % 3 != 1 {
                            0.0
                        } else {
                            let bits = (64 - (ids[i] as u64).leading_zeros()) as f64;
                            if x[i] < 0.0 {
                                bits
                            } else if x[i] < 2.0 {
                                50.0
                            } else {
                                -bits
                            }
                        }
                    })
                    .collect(),
            )],
        },
        Case {
            name: "sum, max and min in the block",
            src: "y[0] = sum(i < 200 per thread: x[i]); let b = max(i < 200 per thread: x[i]); let c = min(i < 200 per thread: x[i]); y[1] = b; y[2] = c; y[3] = sum(i < 7: x[i]);",
            args: given(4),
            grid: [1, 1, 1],
            want: vec![("y", vec![x.iter().sum(), best, x.iter().cloned().fold(f64::INFINITY, f64::min), x[..7].iter().sum()])],
        },
        Case {
            name: "each warp sums its row over the lanes",
            src: "for r < 3 per warp { y[r] = sum(i < 50 per lane: x[r * 50 + i]); }",
            args: given(3),
            grid: [1, 1, 1],
            want: vec![("y", (0..3).map(|r| x[r * 50..r * 50 + 50].iter().sum()).collect())],
        },
        Case {
            name: "one lane of each warp joins the block",
            src: "y[0] = sum(r < 3 per warp: sum(i < 50 per lane: x[r * 50 + i]));",
            args: given(1),
            grid: [1, 1, 1],
            want: vec![("y", vec![x[..150].iter().sum()])],
        },
        Case {
            name: "arg max takes the first of equal values",
            src: "let (b, at) = argmax(i < 200 per thread: x[i]); let (c, to) = argmin(i < 200 per thread: -x[i]); y[0] = b; y[1] = f32(at); y[2] = c; y[3] = f32(to);",
            args: given(4),
            grid: [1, 1, 1],
            want: vec![("y", vec![best, at, -best, at])],
        },
        Case {
            name: "a fold counts only what it is given",
            src: "y[0] = sum(i < 200 unroll 4 per thread: { let v = x[i] * 2.0; give v when v > 1.0; }); y[1] = max(i < 197 unroll 3 per thread: x[i]);",
            args: given(2),
            grid: [1, 1, 1],
            want: vec![("y", vec![x.iter().map(|v| v * 2.0).filter(|v| *v > 1.0).sum(), x[..197].iter().cloned().fold(f64::NEG_INFINITY, f64::max)])],
        },
        Case { name: "a prefix sum over the block", src: "scan sum(i < 200 per thread: x[i]) -> y[i];", args: given(200), grid: [1, 1, 1], want: vec![("y", prefix(&x))] },
        Case {
            name: "a prefix sum in each warp",
            src: "for r < 4 per warp { scan sum(i < 50 per lane: x[r * 50 + i]) -> y[r * 50 + i]; }",
            args: given(200),
            grid: [1, 1, 1],
            want: vec![("y", x.chunks(50).flat_map(prefix).collect())],
        },
        Case { name: "a prefix sum of values that round", src: "scan sum(i < 200 per thread: x[i] / 3.0 + 1000000.0 * f32(i % 2)) -> y[i];", args: given(200), grid: [1, 1, 1], want: Vec::new() },
        Case {
            name: "shared arrays, a barrier and a neighbour read",
            src: "shared s: f32[2, 64]; for t < 128 per thread { s[t / 64, t % 64] = x[t]; } barrier; for t < 128 per thread { y[t] = s[1 - t / 64, 63 - t % 64]; }",
            args: given(128),
            grid: [1, 1, 1],
            want: vec![("y", (0..128).map(|t| x[(1 - t / 64) * 64 + 63 - t % 64]).collect())],
        },
        Case {
            name: "a histogram by atomic add, and the last place by atomic max",
            src: "shared h: u32[8]; for t < 8 per thread { h[t] = 0; } barrier; for i < 200 per thread { atomic add h[ids[i] & 7], 1; } barrier; for t < 8 per thread { y[t] = f32(h[t]); }",
            args: given(8),
            grid: [1, 1, 1],
            want: vec![("y", (0..8).map(|b| ids.iter().filter(|i| **i as usize % 8 == b).count() as f64).collect())],
        },
        Case { name: "a sum over the grid ends in an atomic", src: "atomic add y[0], sum(i < 200 per block, thread: x[i]);", args: given(1), grid: [2, 1, 1], want: vec![("y", vec![x.iter().sum()])] },
        Case {
            name: "views pick a row",
            src: "view row = select(ids[0] > 400, x[100], x[50]); for i < 50 per block, thread { y[i] = row[i]; }",
            args: given(50),
            grid: [2, 1, 1],
            want: vec![("y", x[50..100].to_vec())],
        },
    ];
    out.push(Case {
        name: "a wide part and a local spelt like it",
        src: "let v_0 = 500.0; if ids[0] >= 0 { let v = x[0 .. +4]; y[0] = v_0 + v[1]; }",
        args: given(1),
        grid: [1, 1, 1],
        want: vec![("y", vec![500.0 + x[1]])],
    });
    for c in &mut out {
        c.src = Box::leak(format!("kernel k per block threads 128 {{ {HEAD} param y: f32[_] activation write; {} }}", c.src).into_boxed_str());
    }
    out.push(Case { name: "locals spelt like every generated name", src: Box::leak(naming(&names_the_emitter_could_take()).into_boxed_str()), args: given(80), grid: [1, 1, 1], want: Vec::new() });
    let (a, b) = (ints(96, 3, 1 << 20), ints(96, 4, 31));
    let bits = |f: &dyn Fn(u32, u32) -> u32| a.iter().zip(&b).map(|(a, b)| f(*a as u32, *b as u32) as f64).collect::<Vec<f64>>();
    out.push(Case {
        name: "integer and bit operators on u32",
        src: "kernel k per block threads 32 { param a: u32[_] activation read; param b: u32[_] activation read; param o: u32[5, 96] activation write; for i < 96 per block, thread { let v = a[i]; let n = b[i]; o[0, i] = (v << n) ^ (v >> 3); o[1, i] = (v & 0xff) | (n << 8); o[2, i] = v * 2891336453 + 1; o[3, i] = v % (n + 1); o[4, i] = v / (n + 1); } }",
        args: vec![("a", a.clone()), ("b", b.clone()), ("o", vec![0.0; 480])],
        grid: [3, 1, 1],
        want: vec![("o", [
            bits(&|v, n| (v << n) ^ (v >> 3)),
            bits(&|v, n| (v & 0xff) | (n << 8)),
            bits(&|v, _| v.wrapping_mul(2891336453).wrapping_add(1)),
            bits(&|v, n| v % (n + 1)),
            bits(&|v, n| v / (n + 1)),
        ].concat())],
    });
    let (i8s, doubles): (Vec<f64>, Vec<f64>) = ((0..64).map(|i| (i * 4 - 128) as f64).collect(), (0..64).map(|i| i as f64 / 3.0).collect());
    let big: Vec<u64> = (0..64u64).map(|i| (1 << 40) + i * 7).collect();
    out.push(Case {
        name: "i8, u64 and f64",
        src: "kernel k per block threads 32 { param a: i8[_] activation read; param b: u64[_] activation read; param c: f64[_] activation read; param p: i8[_] activation write; param q: u64[_] activation write; param r: f64[_] activation write; param most: u64[1] activation write; for i < 64 per block, thread { p[i] = a[i] / 2; q[i] = b[i] * 3; r[i] = c[i] * c[i]; atomic max most[0], b[i]; } }",
        args: vec![("a", i8s.clone()), ("b", u64s(&big)), ("c", doubles.clone()), ("p", vec![0.0; 64]), ("q", vec![0.0; 64]), ("r", vec![0.0; 64]), ("most", vec![0.0])],
        grid: [2, 1, 1],
        want: vec![
            ("p", i8s.iter().map(|v| (v / 2.0).trunc()).collect()),
            ("q", u64s(&big.iter().map(|b| b * 3).collect::<Vec<_>>())),
            ("r", doubles.iter().map(|c| c * c).collect()),
            ("most", u64s(&[(1 << 40) + 63 * 7])),
        ],
    });
    out.push(Case {
        name: "functions give one and two values",
        src: "fn parts(v: f32, n: i32) -> (f32, i32) { var k = 0; var w = v; while w >= 1.0 && k < n { w = w * 0.5; k += 1; } return w, k; }\nfn total(row: f32[_], n: i32) -> f32 per block { let s = sum(i < n per thread: row[i]); return s; }\nkernel k per block (b: 50) threads 64 { param x: f32[_] activation read; param y: f32[_] activation write; param t: f32[_] activation write; param m: i32[_] activation write; t[b / 50] = total(x[b], 50); for i < 50 per thread { let (w, k) = parts(x[b + i], 9); y[b + i] = w; m[b + i] = k; } }",
        args: vec![("x", x.clone()), ("y", vec![0.0; 200]), ("t", vec![0.0; 4]), ("m", vec![0.0; 200])],
        grid: [4, 1, 1],
        want: {
            let split: Vec<(f64, f64)> = x.iter().map(|v| { let (mut w, mut k) = (*v, 0.0); while w >= 1.0 { w *= 0.5; k += 1.0; } (w, k) }).collect();
            vec![("y", split.iter().map(|s| s.0).collect()), ("m", split.iter().map(|s| s.1).collect()), ("t", x.chunks(50).map(|c| c.iter().sum()).collect())]
        },
    });
    out.push(Case {
        name: "wide loads and stores, bf16 rounding",
        src: "kernel k per block threads 16 { param x: f32[_] activation read; param hi: bf16[_] activation write; param lo: bf16[_] activation write; param y: f32[_, 4] activation write; for i < 16 per thread { let v = stream x[i * 4 .. +4]; y[i, 0 .. +4] = v[3], v[2], v[1], v[0]; hi[i * 2 .. +2] = bf16(v[0] / 3.0), bf16(v[1] / 3.0); lo[i * 2 .. +2] = v[0] / 3.0 - bf16(v[0] / 3.0), v[1] / 3.0 - bf16(v[1] / 3.0); } }",
        args: vec![("x", x[..64].to_vec()), ("hi", vec![0.0; 32]), ("lo", vec![0.0; 32]), ("y", vec![0.0; 64])],
        grid: [1, 1, 1],
        want: {
            let third = |k: usize| x[k / 2 * 4 + k % 2] as f32 / 3.0;
            let round = |v: f32| half::bf16::from_f32(v).to_f32();
            vec![
                ("y", x[..64].chunks(4).flat_map(|c| c.iter().rev().cloned()).collect()),
                ("hi", (0..32).map(|k| round(third(k)) as f64).collect()),
                ("lo", (0..32).map(|k| round(third(k) - round(third(k))) as f64).collect()),
            ]
        },
    });
    for c in &mut out {
        c.want.iter_mut().filter(|w| w.0 == "y").for_each(|w| w.1.iter_mut().for_each(|v| *v = whole(*v)));
    }
    out
}

fn build(src: &str) -> Kernel {
    let module = kirlang::parse(src).unwrap_or_else(|e| panic!("{src}\n{e}"));
    kirlang::lower(&module, &Target::sm_120(), &kirlang::Shape::new()).unwrap_or_else(|e| panic!("{src}\n{e}")).remove(0)
}

fn on_cpu(k: &Kernel, args: &[(&str, Vec<f64>)], grid: [i64; 3], threads: Option<u32>) -> Memory {
    let Body::Ir(ir) = &k.body else { panic!("{} is not made of statements", k.name) };
    let mut mem: Memory = args.iter().map(|(n, v)| (n.to_string(), v.clone())).collect();
    run_typed(ir, &mut mem, Launch { grid, threads }).unwrap_or_else(|e| panic!("{e}"));
    mem
}

fn same(name: &str, buf: &str, got: &[f64], want: &[f64], off: f64) {
    assert_eq!(got.len(), want.len(), "{name}: {buf}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.to_bits() == w.to_bits() || (g - w).abs() <= off * w.abs().max(1.0), "{name}: {buf}[{i}] is {g}, not {w}");
    }
}

fn compiles(name: &str, source: &str) {
    use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
    let opts = CompileOptions { arch: Some("compute_120a"), options: vec!["--std=c++17".to_string()], ..Default::default() };
    compile_ptx_with_opts(source, opts).unwrap_or_else(|e| panic!("{name}: {e:?}\n{source}"));
}

fn emitted(src: &str) -> String {
    kirlang::emit(&[build(src)]).unwrap_or_else(|e| panic!("{src}\n{e}"))
}

fn calling(f: &str) -> String {
    use kir::ir::value::{Sig, cast_name, sig};
    let value = match sig(f).unwrap() {
        Sig::Float(n) | Sig::Single(n) | Sig::Number(n) => format!("{f}({})", vec!["x[0]"; n].join(", ")),
        Sig::Select => "select(x[0] > 0.0, x[0], x[1])".into(),
        Sig::Cast(t) => format!("f32({}(x[0]))", cast_name(t).unwrap()),
        Sig::Bits => "f32(bits(x[0]))".into(),
        Sig::FromBits => "from_bits(u32(ids[0]))".into(),
        Sig::Test => format!("select({f}(x[0]), 1.0, 0.0)"),
        Sig::Not => "select(not(x[0] > 0.0), 1.0, 0.0)".into(),
        Sig::Bf16 | Sig::Fresh => format!("{f}(x[0])"),
        Sig::Part => unreachable!("a part is spelt v[k]"),
    };
    format!("kernel k per block threads 32 {{ {HEAD} param y: f32[_] activation write; y[0] = {value}; }}")
}

#[test]
fn every_function_a_statement_kernel_may_call_compiles() {
    if specrt::hardware::skip_without_nvrtc() {
        return;
    }
    let spec = specrt::spec::Spec::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.8-27b-nvfp4.toml")).unwrap();
    let ops = kir::cuda::emit_ops(&specrt::codegen::ops_shape(&spec)).unwrap();
    let broken: Vec<&str> = kir::ir::value::functions()
        .filter(|f| {
            let mut source = emitted(&calling(f));
            if ["gated", "mapped"].contains(f) {
                source = format!("{}\n{source}", ops.as_str());
            }
            std::panic::catch_unwind(|| compiles(f, &source)).is_err()
        })
        .collect();
    assert!(broken.is_empty(), "{broken:?}");
}

#[test]
fn a_nest_that_packs_e4m3_compiles() {
    if specrt::hardware::skip_without_nvrtc() {
        return;
    }
    compiles("nest", &emitted("kernel k over i < dim(x, 0) per nest threads 256 {\n param x: f32 activation read;\n param y: f32 activation write;\n y[i] = e4m3(x[i]);\n}"));
}

#[test]
fn every_form_compiles() {
    if specrt::hardware::skip_without_nvrtc() {
        return;
    }
    for c in cases() {
        compiles(c.name, &emitted(c.src));
    }
    compiles("a kernel named like its function", &emitted("fn two(a: f32) -> f32 { return a * 2.0; }\nkernel f_two per block threads 32 { param y: f32[_] activation write; y[0] = two(1.0); }"));
    for helper in ["load_stream", "bf16_bits_rn"] {
        let src = format!(
            "fn {helper}(a: f32) -> f32 {{ return a; }}\nkernel k per block threads 32 {{ param x: f32[_] activation read; param y: bf16[_] activation write; let v = stream x[0 .. +4]; y[0] = {helper}(v[0]); }}"
        );
        compiles(helper, &emitted(&src));
    }
}

#[test]
fn every_form_runs_on_the_cpu_as_written() {
    for c in cases() {
        let mem = on_cpu(&build(c.src), &c.args, c.grid, None);
        for (buf, want) in &c.want {
            same(c.name, buf, &mem[*buf], want, 1e-6);
        }
    }
}

fn form(k: &Kernel, n: &str) -> Form {
    kir::ir::flow::form_of(k.params.iter().find(|p| p.name == n).unwrap().ty)
}

fn bytes(form: Form, v: &[f64]) -> Vec<u8> {
    let one = |v: &f64| match (V::from_cell(form, *v).unwrap(), form) {
        (V::F32(x), Form::Bf16) => half::bf16::from_f32(x).to_le_bytes().to_vec(),
        (V::I32(x), Form::I8 | Form::U8) => vec![x as u8],
        (V::F32(x), _) => x.to_le_bytes().to_vec(),
        (V::I32(x), _) => x.to_le_bytes().to_vec(),
        (V::U32(x), _) => x.to_le_bytes().to_vec(),
        (V::U64(x), _) => x.to_le_bytes().to_vec(),
        (V::F64(x), _) => x.to_le_bytes().to_vec(),
        (v, f) => panic!("{v:?} in {f}"),
    };
    v.iter().flat_map(one).collect()
}

fn cells(form: Form, b: &[u8]) -> Vec<f64> {
    let each = form.bits() as usize / 8;
    b.chunks(each)
        .map(|c| match form {
            Form::Bf16 => half::bf16::from_le_bytes([c[0], c[1]]).to_f64(),
            Form::I8 => c[0] as i8 as f64,
            Form::F32 => f32::from_le_bytes(c.try_into().unwrap()) as f64,
            Form::I32 => i32::from_le_bytes(c.try_into().unwrap()) as f64,
            Form::U32 => u32::from_le_bytes(c.try_into().unwrap()) as f64,
            Form::U64 | Form::F64 => f64::from_le_bytes(c.try_into().unwrap()),
            f => panic!("{f}"),
        })
        .collect()
}

fn on_gpu(ctx: &std::sync::Arc<CudaContext>, k: &Kernel, args: &[(&str, Vec<f64>)], grid: [i64; 3], threads: Option<u32>) -> Memory {
    let source = specrt::flow_kernels::source(std::slice::from_ref(k)).unwrap();
    let f = specrt::jit::load_uncached(ctx, &source).unwrap_or_else(|e| panic!("{}: {e:#}", source.as_str())).load_function(k.name).unwrap();
    let s = ctx.default_stream();
    let value = |n: &str| k.params.iter().any(|p| p.name == n && p.role == Role::Value);
    let held: Vec<CudaSlice<u8>> = args.iter().map(|(n, v)| s.clone_htod(&bytes(form(k, n), v)).unwrap()).collect();
    let ptrs: Vec<u64> = held.iter().map(|h| h.device_ptr(&s).0).collect();
    let values: Vec<i32> = args.iter().map(|(_, v)| v[0] as i32).collect();
    let mut b = s.launch_builder(&f);
    for (i, (n, _)) in args.iter().enumerate() {
        if value(n) {
            b.arg(&values[i]);
        } else {
            b.arg(&ptrs[i]);
        }
    }
    let config = LaunchConfig { grid_dim: (grid[0] as u32, grid[1] as u32, grid[2] as u32), block_dim: (threads.unwrap_or(k.threads), 1, 1), shared_mem_bytes: 0 };
    unsafe { b.launch(config) }.unwrap();
    args.iter().zip(&held).filter(|((n, _), _)| !value(n)).map(|((n, _), h)| (n.to_string(), cells(form(k, n), &s.clone_dtoh(h).unwrap()))).collect()
}

type Real = (&'static str, Vec<(&'static str, Vec<f64>)>, [i64; 3], Option<u32>);

fn real() -> (Vec<Kernel>, Vec<Real>) {
    let (hidden, vocab, k, seqs) = (64usize, 300usize, 2usize, 6usize);
    let sizes = [("hidden", hidden), ("vocab", vocab), ("argmax_threads", 64), ("sample_params", 6), ("topk_bins", 2048), ("topk_chunk", 32), ("topp_candidates", 64), ("topp_steps", 48)];
    let shape = sizes.iter().fold(kir::desc::Shape::new().num("norm_eps", 1e-6), |s, (n, v)| s.num(n, *v as f64));
    let bf = |v: Vec<f64>| v.iter().map(|x| half::bf16::from_f64(*x).to_f64()).collect::<Vec<_>>();
    let float = |v: f32| v.to_bits() as i32 as f64;
    let params = (0..seqs).flat_map(|s| {
        let (t, tk, tp, mp) = [(0.0, 0, 1.0, 0.0), (1.25, 0, 1.0, 0.0), (1.25, 20, 1.0, 0.0), (1.25, 0, 0.8, 0.0), (1.25, 20, 0.8, 0.0), (1.25, 0, 0.9, 0.05)][s];
        [float(t), 40.0 + s as f64, s as f64, tk as f64, float(tp), float(mp)]
    });
    let vtok = ints(seqs * (k + 1), 5, vocab);
    let mut logits = noise(seqs * (k + 1) * vocab, 6);
    logits.iter_mut().enumerate().for_each(|(i, v)| *v += (i % 7) as f64 / 64.0);
    for s in 0..seqs / 2 {
        logits[s * 2 * (k + 1) * vocab + vtok[s * 2 * (k + 1) + 1] as usize] = 40.0;
    }
    let small = |v: f64| vec![v];
    let runs: Vec<Real> = vec![
        (
            "mtp_fc_in",
            vec![
                ("table", bf(noise(8 * hidden, 1))),
                ("tokens", ints(4, 1, 8)),
                ("xsrc", noise(4 * hidden, 2)),
                ("psrc", noise(4 * hidden, 3)),
                ("hidx", vec![0.0, -1.0, 3.0, -4.0]),
                ("pre", noise(hidden, 4)),
                ("ne", noise(hidden, 5)),
                ("nh", noise(hidden, 6)),
                ("hi", vec![0.0; 8 * hidden]),
                ("lo", vec![0.0; 8 * hidden]),
            ],
            [4, 1, 1],
            None,
        ),
        (
            "mtp_draft",
            vec![("logits", noise(4 * vocab, 7)), ("drafts", vec![0.0; 8]), ("col", small(1.0)), ("k", small(2.0)), ("ctok", vec![0.0; 4]), ("dslots", vec![2.0, 0.0, 3.0, 1.0])],
            [4, 1, 1],
            None,
        ),
        (
            "spec_accept",
            vec![
                ("logits", logits),
                ("vtok", vtok),
                ("params", params.collect()),
                ("max_accept", vec![2.0; seqs]),
                ("k", small(k as f64)),
                ("out", vec![0.0; seqs * (k + 1)]),
                ("accepted", vec![0.0; seqs]),
            ],
            [seqs as i64, 1, 1],
            None,
        ),
        (
            "mtp_round_in",
            vec![
                ("rin", ints(12, 8, 4)),
                ("drafts", ints(8, 9, 99)),
                ("n", small(4.0)),
                ("k", small(2.0)),
                ("stride", small(2.0)),
                ("vtok", vec![0.0; 12]),
                ("vpos", vec![0.0; 12]),
                ("vslots", vec![0.0; 12]),
            ],
            [4, 1, 1],
            Some(3),
        ),
    ];
    (kernels(DRAFT, &Target::sm_120(), &shape).unwrap(), runs)
}

#[test]
fn drafting_kernels_agree_with_their_meaning_on_the_cpu() {
    let (ks, runs) = real();
    let at = |n: &str| (ks.iter().find(|k| k.name == n).unwrap(), runs.iter().find(|r| r.0 == n).unwrap());
    let (k, (_, args, grid, threads)) = at("mtp_draft");
    let mem = on_cpu(k, args, *grid, *threads);
    let want: Vec<f64> = args[0].1.chunks(300).map(|r| r.iter().position(|v| *v == r.iter().cloned().fold(f64::MIN, f64::max)).unwrap() as f64).collect();
    assert_eq!(mem["ctok"], want);
    assert_eq!(mem["drafts"][5], want[0]);
    let (k, (_, args, grid, threads)) = at("spec_accept");
    let mem = on_cpu(k, args, *grid, *threads);
    assert!(mem["accepted"][0] >= 1.0 && mem["accepted"].iter().all(|a| (0.0..=2.0).contains(a)), "{:?}", mem["accepted"]);
    for s in 0..6 {
        let n = mem["accepted"][s] as usize;
        assert!((0..n).all(|j| mem["out"][s * 3 + j] == args[1].1[s * 3 + 1 + j]) && (n + 1..3).all(|j| mem["out"][s * 3 + j] == 0.0), "{s}");
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_cpu_interpreter_and_cuda_agree_on_every_form_and_on_the_drafting_kernels() {
    let ctx = CudaContext::new(0).unwrap();
    for c in cases() {
        let k = build(c.src);
        let (cpu, gpu) = (on_cpu(&k, &c.args, c.grid, None), on_gpu(&ctx, &k, &c.args, c.grid, None));
        for buf in c.want.iter().map(|w| w.0).chain(["y"].into_iter().filter(|_| c.want.is_empty())) {
            same(c.name, buf, &gpu[buf], &cpu[buf], 0.0);
        }
    }
    let (ks, runs) = real();
    for (name, args, grid, threads) in &runs {
        let k = ks.iter().find(|k| k.name == *name).unwrap();
        let (cpu, gpu) = (on_cpu(k, args, *grid, *threads), on_gpu(&ctx, k, args, *grid, *threads));
        gpu.iter().filter(|(n, _)| *n != "lo").for_each(|(n, v)| same(name, n, v, &cpu[n], 1e-2));
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn every_drafting_kernel_fits_its_thread_count_at_any_vocabulary() {
    use cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK as MOST;
    let ctx = CudaContext::new(0).unwrap();
    for vocab in [64usize, 512, 4096, 151936] {
        let sizes = [("hidden", 64), ("vocab", vocab), ("argmax_threads", 1024), ("sample_params", 6), ("topk_bins", 2048), ("topk_chunk", 32), ("topp_candidates", 1024), ("topp_steps", 48)];
        let shape = sizes.iter().fold(kir::desc::Shape::new().num("norm_eps", 1e-6), |s, (n, v)| s.num(n, *v as f64));
        let ks = kernels(DRAFT, &Target::sm_120(), &shape).unwrap();
        let module = specrt::jit::load_uncached(&ctx, &specrt::flow_kernels::source(&ks).unwrap()).unwrap();
        for k in &ks {
            let most = module.load_function(k.name).unwrap().get_attribute(MOST).unwrap();
            assert!(most >= k.threads as i32, "{} holds {most} threads of {} at vocab {vocab}", k.name, k.threads);
        }
    }
}

#[test]
fn moved_kernels_keep_their_names_in_the_engine_module() {
    let target = Target::sm_120();
    for name in [kir::bandwidth::READ, kir::bandwidth::COPY, specrt::flow_kernels::SPIN_FOREVER] {
        assert!(specrt::flow_kernels::source(&[specrt::flow_kernels::probe(name, &target).unwrap()]).unwrap().contains(&format!(") {name}(")));
    }
    let spin = specrt::flow_kernels::probe(specrt::flow_kernels::SPIN_FOREVER, &target).unwrap();
    assert_eq!(spin.threads, target.max_threads);
}
