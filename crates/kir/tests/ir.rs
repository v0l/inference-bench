use kir::compose::Stage as Light;
use kir::gemm::{Epilogue, WeightFormat};
use kir::heavy::{self, Family, Heavy, Problem};
use kir::ir::interp::{self, Funcs, Memory, e2m1, e4m3};
use kir::ir::{Form, Kernel, Stage, fuse, gemv, lift};
use std::path::PathBuf;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f64 {
        (self.next() % 2001) as f64 / 1000.0 - 1.0
    }

    fn vec(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.unit()).collect()
    }
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

struct Inputs {
    w: Vec<f64>,
    s: Vec<f64>,
    sg: f64,
    x: Vec<f64>,
    xl: Vec<f64>,
    nw: Vec<f64>,
    bias: Vec<f64>,
    out: Vec<f64>,
}

fn inputs(format: Form, n: usize, k: usize, seed: u64) -> Inputs {
    let mut r = Rng(seed);
    let (w, s) = match format {
        Form::Q8 { group } => ((0..n * k).map(|_| (r.next() % 255) as f64 - 127.0).collect(), (0..n * k.div_ceil(group as usize)).map(|_| r.unit() / 64.0).collect()),
        Form::Fp8 { block } => ((0..n * k).map(|_| ((r.next() % 0x7e) | (r.next() % 2) << 7) as f64).collect(), (0..n * k.div_ceil(block as usize)).map(|_| r.unit()).collect()),
        Form::Fp4 { group } => ((0..n * k).map(|_| (r.next() % 16) as f64).collect(), (0..n * k.div_ceil(group as usize)).map(|_| (0x30 + r.next() % 16) as f64).collect()),
        _ => (r.vec(n * k), Vec::new()),
    };
    Inputs { w, s, sg: 0.75, x: r.vec(k), xl: r.vec(k).iter().map(|v| v / 256.0).collect(), nw: r.vec(k), bias: r.vec(n), out: r.vec(n) }
}

fn weight(format: Form, i: &Inputs, k: usize, row: usize, c: usize) -> f64 {
    let raw = i.w[row * k + c];
    match format {
        Form::Q8 { group } => raw * i.s[row * k.div_ceil(group as usize) + c / group as usize],
        Form::Fp8 { block } => e4m3(raw as u8) * i.s[row * k.div_ceil(block as usize) + c / block as usize],
        Form::Fp4 { group } => e2m1(raw as u8) * e4m3(i.s[row * k.div_ceil(group as usize) + c / group as usize] as u8) * i.sg,
        _ => raw,
    }
}

fn rmsnorm(x: &[f64], nw: &[f64]) -> Vec<f64> {
    let ss: f64 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / x.len() as f64 + 1e-6).sqrt();
    x.iter().zip(nw).map(|(v, w)| w * (v * inv)).collect()
}

fn reference(format: Form, i: &Inputs, n: usize, k: usize, x: &[f64], epi: Epilogue, bias: bool) -> Vec<f64> {
    let y: Vec<f64> = (0..n).map(|r| (0..k).map(|c| weight(format, i, k, r, c) * x[c]).sum::<f64>()).collect();
    let b = |r: usize| if bias { i.bias[r] } else { 0.0 };
    match epi {
        Epilogue::Store => (0..n).map(|r| y[r] + b(r)).collect(),
        Epilogue::Residual => (0..n).map(|r| i.out[r] + y[r] + b(r)).collect(),
        Epilogue::Act => (0..n / 2).map(|r| silu(y[2 * r]) * y[2 * r + 1]).collect(),
        Epilogue::Map => y.iter().map(|v| silu(*v)).collect(),
    }
}

fn load(k: &Kernel, mem: &mut Memory, name: &str, v: &[f64]) {
    if k.buffer(name).is_some() {
        interp::put(k, mem, name, v).unwrap();
    }
}

fn run(k: &Kernel, i: &Inputs, x: &[f64]) -> Memory {
    let mut mem = Memory::new();
    let n = k.extent("n").unwrap() as usize;
    let out = k.extent("out").unwrap() as usize;
    load(k, &mut mem, gemv::W, &i.w);
    load(k, &mut mem, gemv::S, &i.s);
    load(k, &mut mem, gemv::SG, &[i.sg]);
    load(k, &mut mem, heavy::X, x);
    load(k, &mut mem, gemv::XH, x);
    load(k, &mut mem, gemv::XL, &i.xl);
    load(k, &mut mem, heavy::NORM, &i.nw);
    load(k, &mut mem, heavy::BIAS, &i.bias[..n]);
    load(k, &mut mem, heavy::OUT, &i.out[..out]);
    interp::run(k, &mut mem, &Funcs::default()).unwrap();
    mem
}

fn close(name: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}");
    for (j, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 1e-9 * (1.0 + w.abs()), "{name}[{j}]: {g} against {w}");
    }
}

fn heavy(name: &str, family: Family, n: usize, k: usize, normed: bool, epi: Epilogue, bias: bool) -> Heavy {
    let mut h = Heavy::new(name, family, Problem { n, k, act: kir::Activation::Silu }, None);
    h.epilogue = match epi {
        Epilogue::Act => heavy::epilogue_into(epi, false, n, heavy::OUT).unwrap(),
        _ => heavy::epilogue(epi, bias, n).unwrap(),
    };
    if normed {
        h.prologue = heavy::norm_prologue();
    }
    h
}

fn result(k: &Kernel, mem: &Memory, epi: Epilogue) -> Vec<f64> {
    let dst = match epi {
        Epilogue::Map => heavy::PLANES,
        _ if k.buffer(heavy::PLANES).is_some() => heavy::PLANES,
        _ => heavy::OUT,
    };
    interp::get(k, mem, dst).unwrap()
}

struct Case {
    family: Family,
    format: Form,
    n: usize,
    normed: bool,
    epi: Epilogue,
    bias: bool,
}

fn case(family: Family, format: Form, n: usize, normed: bool, epi: Epilogue, bias: bool) -> Case {
    Case { family, format, n, normed, epi, bias }
}

fn check(name: &str, c: Case) {
    let Case { family, format, n, normed, epi, bias } = c;
    let k = K;
    let h = heavy(name, family, n, k, normed, epi, bias);
    let fused = h.ir().unwrap();
    let i = inputs(format, n, k, 0x9e37_79b9 ^ (n * 31 + k) as u64);
    let planes = matches!(family, Family::GgmlGemv { split: true });
    let x: Vec<f64> = if planes { i.x.iter().zip(&i.xl).map(|(h, l)| h + l).collect() } else { i.x.clone() };
    let mem = run(&fused, &i, &i.x);
    let got = result(&fused, &mem, epi);
    let want = reference(format, &i, n, k, &if normed { rmsnorm(&x, &i.nw) } else { x }, epi, bias);
    close(name, &got, &want);
    if !normed {
        return;
    }
    let rule = gemv::Rule::for_family(name, family, n, k, true, &h.epilogue).unwrap();
    let bare = gemv::lower(&rule).unwrap();
    let pro = lift::light("norm", &heavy::norm_prologue(), k as u64, fused.grid.warps, &["eps"]).unwrap();
    let mut pm = Memory::new();
    interp::put(&pro, &mut pm, heavy::X, &i.x).unwrap();
    interp::put(&pro, &mut pm, heavy::NORM, &i.nw).unwrap();
    interp::run(&pro, &mut pm, &Funcs::default()).unwrap();
    let xs = interp::get(&pro, &pm, heavy::STAGED).unwrap();
    let before = result(&bare, &run(&bare, &i, &xs), epi);
    assert_eq!(before, got, "{name}: the fuse pass changed the result");
    assert_eq!(fuse::recompute(bare, &pro, heavy::STAGED, heavy::X).unwrap(), fused, "{name}");
}

const N: usize = 48;
const K: usize = 512;

#[test]
fn every_gemv_family_matches_a_cpu_gemv_with_and_without_the_norm_and_act() {
    for wf in [WeightFormat::Bf16, WeightFormat::Q8, WeightFormat::Fp8] {
        let f = Family::Gemv { wf };
        let form = gemv::format(wf);
        for (epi, bias) in [(Epilogue::Store, false), (Epilogue::Store, true), (Epilogue::Residual, false), (Epilogue::Residual, true)] {
            check(&format!("linear_{wf:?}_{epi:?}_{bias}"), case(f, form, N, false, epi, bias));
        }
        check(&format!("norm_{wf:?}"), case(f, form, N, true, Epilogue::Store, false));
        check(&format!("norm_bias_{wf:?}"), case(f, form, N, true, Epilogue::Store, true));
        check(&format!("gate_up_act_{wf:?}"), case(f, form, N, true, Epilogue::Act, false));
        check(&format!("act_{wf:?}"), case(f, form, N, false, Epilogue::Act, false));
    }
    for split in [false, true] {
        let f = Family::GgmlGemv { split };
        for (epi, bias) in [(Epilogue::Store, false), (Epilogue::Store, true), (Epilogue::Residual, false), (Epilogue::Act, false), (Epilogue::Map, false)] {
            check(&format!("ggv_{split}_{epi:?}_{bias}"), case(f, Form::Ggml, N, false, epi, bias));
        }
    }
    let fp4 = gemv::format(WeightFormat::Fp4);
    check("down_proj_f4", case(Family::Fp4Gemv, fp4, N, false, Epilogue::Residual, false));
    check("lm_head_norm_f4", case(Family::Fp4Gemv, fp4, N, true, Epilogue::Store, false));
    check("lm_head_norm_f4_partial_block", case(Family::Fp4Gemv, fp4, 41, true, Epilogue::Store, false));
    check("gate_up_act_f4", case(Family::Fp4Gemv, fp4, 64, true, Epilogue::Act, false));
}

#[test]
fn the_decode_atoms_read_the_formats_bit_exactly() {
    assert_eq!([e4m3(0x38), e4m3(0x40), e4m3(0x7e), e4m3(0x01), e4m3(0xb8)], [1.0, 2.0, 448.0, 2f64.powi(-9), -1.0]);
    assert_eq!((0..16).map(e2m1).collect::<Vec<_>>(), [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]);
}

#[test]
fn the_act_epilogue_reads_the_pair_map() {
    let k = heavy("gate_up_act", Family::Gemv { wf: WeightFormat::Bf16 }, N, K, true, Epilogue::Act, false).ir().unwrap();
    let text = k.describe();
    assert!(text.contains("load g = frag[i * 2]") && text.contains("load u = frag[i * 2 + 1]"), "{text}");
    assert!(text.contains("loop j = 0 .. 2 step 1"), "two rows per warp for the pair: {text}");
    assert_eq!(k.extent("out").unwrap(), N as u64 / 2);
    let f4 = heavy("gate_up_act_f4", Family::Fp4Gemv, 64, K, true, Epilogue::Act, false).ir().unwrap();
    let out = f4.buffer(heavy::OUT).unwrap();
    assert_eq!(out.layout.to_string(), "((16,2)):((2,1))", "the fp4 act output is stored transposed");
    assert_eq!(f4.buffer(heavy::STAGED).unwrap().layout, gemv::transposed(K as u64, 16).unwrap());
}

#[test]
fn the_fuse_pass_attaches_the_norm_as_recompute_and_refuses_what_it_cannot() {
    let bare = heavy("qkv_proj_norm", Family::Gemv { wf: WeightFormat::Fp8 }, 4096, 5120, false, Epilogue::Store, false).ir().unwrap();
    let pro = lift::light("norm", &heavy::norm_prologue(), 5120, bare.grid.warps, &["eps"]).unwrap();
    let d = fuse::decide(&pro, &bare, heavy::STAGED, heavy::X).unwrap();
    assert_eq!(d, fuse::Decision::Recompute { blocks: 512, reread_bytes: 511 * 2 * 5120 * 4 });
    let fused = fuse::recompute(bare.clone(), &pro, heavy::STAGED, heavy::X).unwrap();
    assert_eq!(fused.staged_bytes(), 5120 * 4);
    assert!(fused.body.iter().any(|s| matches!(s, Stage::Barrier { .. })));
    let err = fuse::recompute(bare.clone(), &bare, heavy::OUT, heavy::X).unwrap_err();
    assert!(err.contains("both heavy"), "{err}");
    let ggv = heavy("down_ggv", Family::GgmlGemv { split: false }, 64, 512, false, Epilogue::Store, false).ir().unwrap();
    let err = fuse::recompute(ggv, &pro, heavy::STAGED, heavy::X).unwrap_err();
    assert!(err.contains("reads no x"), "{err}");
    let mut odd = heavy::norm_prologue();
    odd.remove(1);
    let q = heavy("q", Family::Gemv { wf: WeightFormat::Bf16 }, 64, 512, false, Epilogue::Store, false);
    let p = lift::light("odd", &odd, 512, 8, &["eps"]).unwrap();
    assert!(fuse::recompute(q.ir().unwrap(), &p, heavy::STAGED, heavy::X).is_ok(), "any light row that writes the staged row is legal to recompute");
    let mut h = q;
    h.prologue = odd;
    let err = h.lower_gemv(&kir::Target::sm_120()).unwrap_err();
    assert!(err.contains("no gemv emitter"), "only the rmsnorm has a template to emit through: {err}");
}

#[test]
fn describe_prints_the_q_proj_norm_kernel() {
    let k = heavy("q_proj_norm", Family::Gemv { wf: WeightFormat::Fp8 }, 4096, 5120, true, Epilogue::Store, false).ir().unwrap();
    let text = k.describe();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/ir/q_proj_norm.txt");
    if std::env::var_os("KIR_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &text).unwrap();
    }
    assert_eq!(text, std::fs::read_to_string(&path).expect("missing golden ir/q_proj_norm.txt, run with KIR_BLESS=1"));
}

#[test]
fn unused_light_rows_are_refused() {
    let scatter = vec![Light::Scatter { dst: "o".into(), value: "v".into(), index: "i".into() }];
    assert!(lift::light("s", &scatter, 64, 8, &[]).unwrap_err().contains("no IR lowering"));
}
