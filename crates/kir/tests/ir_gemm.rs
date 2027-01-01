use crate::support::full_sweep;
use kir::gemm::{BatchShape, Epilogue, Fp4Pipe, Fp8Scale, SwapShape, Tile, WeightFormat};
use kir::heavy;
use kir::ir::gemm::{self as rule, Rule, SPLITS, TOKENS, XG, XQ, XS};
use kir::ir::gemv::{S, SG, W, XH, XL};
use kir::ir::interp::{self, Funcs, Memory, e2m1, e4m3};
use kir::ir::{Atom, Form, Kernel, Schedule, Space, Stage, Via, pass};
use kir::{Feature, Target};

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
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

struct Data {
    w: Vec<f64>,
    s: Vec<f64>,
    sg: f64,
    x: Vec<f64>,
    xl: Vec<f64>,
    xs: Vec<f64>,
    xg: f64,
    bias: Vec<f64>,
    out: Vec<f64>,
}

fn data(k: &Kernel, seed: u64) -> Data {
    let mut r = Rng(seed);
    let size = |b: &str| k.buffer(b).map_or(0, |b| b.dims.iter().product::<u64>() as usize);
    let form = |b: &str| k.buffer(b).map(|b| b.form);
    let codes = |r: &mut Rng, f: Option<Form>, n: usize| -> Vec<f64> {
        match f {
            Some(Form::Fp8 { .. } | Form::Mxfp8 { .. }) => (0..n).map(|_| ((r.next() % 0x7e) | (r.next() % 2) << 7) as f64).collect(),
            Some(Form::Fp4 { .. }) => (0..n).map(|_| (r.next() % 16) as f64).collect(),
            Some(Form::Q8 { .. }) => (0..n).map(|_| (r.next() % 255) as f64 - 127.0).collect(),
            _ => (0..n).map(|_| r.unit()).collect(),
        }
    };
    let scale = |r: &mut Rng, f: Option<Form>, n: usize| -> Vec<f64> {
        match f {
            Some(Form::Fp8 { .. }) => (0..n).map(|_| (0x30 + r.next() % 16) as f64).collect(),
            Some(Form::E8m0) => (0..n).map(|_| (120 + r.next() % 10) as f64).collect(),
            _ => (0..n).map(|_| r.unit() / 16.0 + 0.1).collect(),
        }
    };
    let xb = [XQ, XH, "x"].into_iter().find(|b| k.buffer(b).is_some()).unwrap();
    Data {
        w: codes(&mut r, form(W), size(W)),
        s: scale(&mut r, form(S), size(S)),
        sg: 0.75,
        x: codes(&mut r, form(xb), size(xb)),
        xl: (0..size(XL)).map(|_| r.unit() / 256.0).collect(),
        xs: scale(&mut r, form(XS), size(XS)),
        xg: 1.5,
        bias: (0..size(heavy::BIAS)).map(|_| r.unit()).collect(),
        out: (0..size(heavy::OUT)).map(|_| r.unit()).collect(),
    }
}

fn value(f: Option<Form>, v: f64) -> f64 {
    match f {
        Some(Form::Fp8 { .. } | Form::Mxfp8 { .. }) => e4m3(v as u8),
        Some(Form::Fp4 { .. }) => e2m1(v as u8),
        Some(Form::E8m0) => 2f64.powi(v as i32 - 127),
        _ => v,
    }
}

fn reference(k: &Kernel, d: &Data, epi: Epilogue, bias: bool, tokens: usize) -> Vec<f64> {
    let (n, kk) = (k.extent("n").unwrap() as usize, k.extent("k").unwrap() as usize);
    let form = |b: &str| k.buffer(b).map(|b| b.form);
    let dims = |b: &str| k.buffer(b).map(|b| b.dims.clone()).unwrap_or_default();
    let wv = |r: usize, c: usize| {
        let raw = value(form(W), d.w[r * kk + c]);
        let s = match dims(S).as_slice() {
            [_, g] => value(form(S), d.s[r * *g as usize + c / (kk / *g as usize)]),
            [_] => d.s[r],
            _ => 1.0,
        };
        raw * s * if k.buffer(SG).is_some() { d.sg } else { 1.0 }
    };
    let xv = |m: usize, c: usize| -> f64 {
        if k.buffer(XQ).is_some() {
            let s = match dims(XS).as_slice() {
                [_, g] => value(form(XS), d.xs[m * *g as usize + c / (kk / *g as usize)]),
                _ => d.xs[m],
            };
            let g = if k.buffer(XG).is_some() { 1.0 / d.xg } else { 1.0 };
            value(form(XQ), d.x[m * kk + c]) * s * g
        } else if k.buffer(XL).is_some() {
            d.x[m * kk + c] + d.xl[m * kk + c]
        } else {
            d.x[m * kk + c]
        }
    };
    let acc = |m: usize, r: usize| (0..kk).map(|c| wv(r, c) * xv(m, c)).sum::<f64>();
    let mut out = Vec::new();
    for m in 0..tokens {
        match epi {
            Epilogue::Store | Epilogue::Residual => {
                for r in 0..n {
                    let b = if bias { d.bias[r] } else { 0.0 };
                    let res = if epi == Epilogue::Residual { d.out[m * n + r] } else { 0.0 };
                    out.push(acc(m, r) + b + res);
                }
            }
            Epilogue::Act => (0..n / 2).for_each(|r| out.push(silu(acc(m, 2 * r)) * acc(m, 2 * r + 1))),
            Epilogue::Map => (0..n).for_each(|r| out.push(silu(acc(m, r)))),
        }
    }
    out
}

fn put(k: &Kernel, mem: &mut Memory, name: &str, v: &[f64]) {
    if let Some(b) = k.buffer(name) {
        let size = b.dims.iter().product::<u64>() as usize;
        interp::put(k, mem, name, &v[..size]).unwrap();
    }
}

fn load(k: &Kernel, d: &Data) -> Memory {
    let mut mem = Memory::new();
    put(k, &mut mem, W, &d.w);
    put(k, &mut mem, S, &d.s);
    put(k, &mut mem, SG, &[d.sg]);
    for x in [XQ, XH, "x"] {
        put(k, &mut mem, x, &d.x);
    }
    put(k, &mut mem, XL, &d.xl);
    put(k, &mut mem, XS, &d.xs);
    put(k, &mut mem, XG, &[d.xg]);
    put(k, &mut mem, heavy::BIAS, &d.bias);
    put(k, &mut mem, heavy::OUT, &d.out);
    mem
}

fn result(k: &Kernel, mem: &Memory, epi: Epilogue, tokens: usize) -> Vec<f64> {
    let dst = if matches!(epi, Epilogue::Act | Epilogue::Map) { heavy::PLANES } else { heavy::OUT };
    let all = interp::get(k, mem, dst).unwrap();
    let cols = k.buffer(dst).unwrap().dims[1] as usize;
    all[..tokens * cols].to_vec()
}

fn run(k: &Kernel, d: &Data, epi: Epilogue, tokens: usize, reduce: Option<&Kernel>) -> Vec<f64> {
    let mut mem = load(k, d);
    interp::run(k, &mut mem, &Funcs::default()).unwrap();
    if let Some(r) = reduce {
        interp::run(r, &mut mem, &Funcs::default()).unwrap();
    }
    result(k, &mem, epi, tokens)
}

fn close(name: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}");
    for (j, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 1e-9 * (1.0 + w.abs()), "{name}[{j}]: {g} against {w}");
    }
}

fn epi_stages(epi: Epilogue, bias: bool, n: usize) -> Vec<kir::compose::Stage> {
    heavy::epilogue(epi, bias, n).unwrap()
}

fn sized(k: Kernel, tokens: usize, splits: usize) -> Kernel {
    k.with_const(TOKENS, tokens as f64).with_const(SPLITS, splits as f64)
}

fn check(name: &str, t: &Target, r: &Rule, epi: Epilogue, bias: bool, tokens: usize, splits: usize) {
    let r = &Rule { tokens: tokens as u64, ..r.clone() };
    let bare = sized(rule::lower(r).unwrap(), tokens, splits);
    let d = data(&bare, 0x9e37_79b9 ^ (r.n * 31 + r.k) ^ tokens as u64);
    let want = reference(&bare, &d, epi, bias, tokens);
    if splits == 1 {
        close(&format!("{name} rule"), &run(&bare, &d, epi, tokens, None), &want);
    }
    let staged = pass::stage(bare.clone(), t).unwrap();
    if splits == 1 {
        close(&format!("{name} stage"), &run(&staged, &d, epi, tokens, None), &want);
    }
    let piped = pass::pipeline(staged, t).unwrap();
    if splits == 1 {
        close(&format!("{name} pipeline"), &run(&piped, &d, epi, tokens, None), &want);
    }
    let frag = pass::fragment(piped, t).unwrap();
    let lowered = pass::reduce(frag, t).unwrap();
    let second = lowered.reduce.as_ref().filter(|_| splits > 1).map(|k| sized(k.clone(), tokens, splits));
    close(&format!("{name} reduce"), &run(&lowered.main, &d, epi, tokens, second.as_ref()), &want);
}

const N: usize = 64;
const K: usize = 128;

fn tile_cases(t: &Target, tag: &str, formats: &[WeightFormat], first: usize, token_major: bool) {
    let small = Tile { bm: 32, bn: 32, wm: 2, wn: 2 };
    let epis = [(Epilogue::Store, true), (Epilogue::Residual, false), (Epilogue::Act, false), (Epilogue::Map, false)];
    for (i, wf) in formats.iter().copied().enumerate() {
        let i = i + first;
        for (j, split) in [false, true].into_iter().enumerate() {
            let (epi, bias) = epis[(i + 2 * j) % epis.len()];
            let r = rule::tile_rule("t", t, N as u64, K as u64, wf, small, split, false, &epi_stages(epi, bias, N)).unwrap();
            check(&format!("{tag} tile {wf:?} {epi:?} split={split}"), t, &r, epi, bias, 19, 1);
        }
    }
    if !token_major {
        return;
    }
    let r = rule::tile_rule("t", t, N as u64, K as u64, WeightFormat::Bf16, small, true, true, &epi_stages(Epilogue::Store, false, N)).unwrap();
    check(&format!("{tag} tile token major"), t, &r, Epilogue::Store, false, 19, 1);
}

#[test]
fn the_tile_rule_and_every_pass_match_a_cpu_gemm_on_sm_120_bf16_q8_fp8() {
    tile_cases(&Target::sm_120(), "sm120", &[WeightFormat::Bf16, WeightFormat::Q8, WeightFormat::Fp8], 0, false);
}

#[test]
fn the_tile_rule_and_every_pass_match_a_cpu_gemm_on_sm_120_mxfp8() {
    tile_cases(&Target::sm_120(), "sm120", &[WeightFormat::Mxfp8, WeightFormat::Mxfp8], 0, false);
}

#[test]
fn the_tile_rule_and_every_pass_match_a_cpu_gemm_on_sm_120_ggml_fp4() {
    tile_cases(&Target::sm_120(), "sm120", &[WeightFormat::Ggml, WeightFormat::Fp4], 3, true);
}

#[test]
fn the_tile_rule_and_every_pass_match_a_cpu_gemm_on_sm_80() {
    tile_cases(&Target::sm_80(), "sm80", &[WeightFormat::Fp8, WeightFormat::Fp4], 0, true);
}

#[test]
fn the_tile_rule_and_every_pass_match_a_cpu_gemm_on_wgpu() {
    let w = Target::wgpu_baseline().with_subgroups(32).with_feature(Feature::ShaderF16);
    for wf in [WeightFormat::Bf16, WeightFormat::Fp8, WeightFormat::Fp4] {
        let r = rule::tile_rule("w", &w, N as u64, K as u64, wf, Tile::SMALL, true, false, &epi_stages(Epilogue::Residual, true, N)).unwrap();
        check(&format!("wgsl {wf:?}"), &w, &r, Epilogue::Residual, true, 21, 1);
    }
}

#[test]
fn the_fp8_act_quant_tile_rules_and_every_pass_match_a_cpu_gemm() {
    let t = Target::sm_120();
    let tile = Tile { bm: 32, bn: 32, wm: 2, wn: 2 };
    for (i, scale) in [Fp8Scale::Block, Fp8Scale::Channel].into_iter().enumerate() {
        for (j, (epi, bias)) in [(Epilogue::Store, true), (Epilogue::Act, false)].into_iter().enumerate() {
            if i != j && !full_sweep() {
                continue;
            }
            let r = rule::fp8_act_rule("f8", N as u64, 256, tile, scale, &epi_stages(epi, bias, N));
            check(&format!("fp8 act {scale:?} {epi:?}"), &t, &r, epi, bias, 19, 1);
        }
    }
}

#[test]
fn the_fp4_act_quant_tile_rules_and_every_pass_match_a_cpu_gemm() {
    let t = Target::sm_120();
    let tile = Tile { bm: 32, bn: 32, wm: 2, wn: 2 };
    for (i, pipe) in [Fp4Pipe::CpAsync, Fp4Pipe::Tma].into_iter().enumerate() {
        for (j, epi) in [Epilogue::Residual, Epilogue::Act].into_iter().enumerate() {
            if i != j && !full_sweep() {
                continue;
            }
            let r = rule::fp4_act_rule("f4", N as u64, 512, tile, pipe, None, &epi_stages(epi, false, N));
            check(&format!("fp4 act {pipe:?} {epi:?}"), &t, &r, epi, false, 19, 1);
        }
    }
}

#[test]
fn the_batch_and_swap_rules_split_k_and_reduce_to_a_cpu_gemm() {
    let t = Target::sm_120();
    let (n, k) = (64, 512);
    for wf in [WeightFormat::Fp8, WeightFormat::Mxfp8, WeightFormat::Fp4] {
        for (i, (epi, bias)) in [(Epilogue::Store, wf != WeightFormat::Fp4), (Epilogue::Act, false)].into_iter().enumerate() {
            for (j, splits) in [1, 3].into_iter().enumerate() {
                if i != j && !full_sweep() {
                    continue;
                }
                let batch = BatchShape { tokens: 8, warps: 2, stages: 3, mj: 1 };
                let r = rule::batch_rule("b", n, k, wf, batch, true, &epi_stages(epi, bias, n as usize));
                check(&format!("batch {wf:?} {epi:?} splits={splits}"), &t, &r, epi, bias, 5, splits);
                if wf == WeightFormat::Mxfp8 {
                    continue;
                }
                let swap = SwapShape { tokens: 8, warps: 2, mj: 1, depth: 2 };
                let scale = (wf == WeightFormat::Fp8).then_some(Fp8Scale::Block);
                let r = rule::swap_rule("s", n, k, wf, scale, swap, &epi_stages(epi, bias, n as usize));
                check(&format!("swap {wf:?} {epi:?} splits={splits}"), &t, &r, epi, bias, 5, splits);
            }
        }
    }
    for split in [false, true] {
        let batch = BatchShape { tokens: 8, warps: 2, stages: 3, mj: 1 };
        let r = rule::batch_rule("g", n, k, WeightFormat::Ggml, batch, split, &epi_stages(Epilogue::Residual, true, n as usize));
        check(&format!("ggml batch split={split}"), &t, &r, Epilogue::Residual, true, 7, 2);
    }
}

fn norm_ref(k: &Kernel, d: &Data, tokens: usize, nw: &[f64]) -> Vec<f64> {
    let kk = k.extent("k").unwrap() as usize;
    let mut x = Vec::new();
    for m in 0..tokens {
        let row = &d.x[m * kk..(m + 1) * kk];
        let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f64>() / kk as f64 + 1e-6).sqrt();
        x.extend(row.iter().zip(nw).map(|(v, w)| w * (v * inv)));
    }
    x
}

#[test]
fn a_norm_prologue_on_a_tile_gemm_is_a_staged_recompute_per_row() {
    use kir::heavy::{Family, Heavy, Problem};
    let t = Target::sm_120();
    let tile = Tile { bm: 32, bn: 32, wm: 2, wn: 2 };
    let tokens = 19;
    for wf in [WeightFormat::Bf16, WeightFormat::Fp8, WeightFormat::Fp4] {
        let mut h = Heavy::new("qkv_norm", Family::Tile { wf, split: true, token_major: false }, Problem { n: N, k: K, act: kir::Activation::Silu }, Some(tile));
        h.epilogue = heavy::epilogue(Epilogue::Store, true, N).unwrap();
        h.prologue = heavy::norm_prologue();
        let k = sized(h.ir_for(&t).unwrap(), tokens, 1);
        assert!(k.buffer(heavy::STAGED).is_some_and(|b| b.space == Space::Staged && b.dims == [32, K as u64]), "{}", k.describe());
        let mut d = data(&k, 7 + [WeightFormat::Bf16, WeightFormat::Q8, WeightFormat::Fp8, WeightFormat::Ggml, WeightFormat::Fp4].iter().position(|w| *w == wf).unwrap() as u64);
        let nw: Vec<f64> = (0..K).map(|i| 0.5 + (i % 7) as f64 / 8.0).collect();
        let mut mem = load(&k, &d);
        put(&k, &mut mem, heavy::NORM, &nw);
        let normed = norm_ref(&k, &d, tokens, &nw);
        let raw = std::mem::replace(&mut d.x, normed);
        let want = reference(&k, &d, Epilogue::Store, true, tokens);
        d.x = raw;
        for (stage, kernel) in [("fused", k.clone()), ("passes", pass::run(k.clone(), &t).unwrap().main)] {
            let mut mem = mem.clone();
            interp::run(&kernel, &mut mem, &Funcs::default()).unwrap();
            close(&format!("norm {wf:?} {stage}"), &result(&kernel, &mem, Epilogue::Store, tokens), &want);
        }
        let b = h.budget(&t, "slot_fit").unwrap();
        let mut bare = h.clone();
        bare.prologue.clear();
        assert_eq!(b.smem, bare.budget(&t, "slot_fit").unwrap().smem + 32 * K as u32 * 4, "the staged rows are priced in the slot budget");
    }
    let mut q = Heavy::new("qkv_norm_f8a", Family::Fp8Act { scale: Fp8Scale::Block }, Problem { n: N, k: K, act: kir::Activation::Silu }, Some(tile));
    q.epilogue = heavy::epilogue(Epilogue::Store, false, N).unwrap();
    q.prologue = heavy::norm_prologue();
    assert!(q.ir_for(&t).unwrap_err().contains("quantises its activations"));
}

#[test]
fn mainloop_geometry_does_not_depend_on_the_columns_or_the_epilogue() {
    let t = Target::sm_120();
    let tile = Tile::FP4_BIG;
    let raw = |n: u64, epi: Epilogue| {
        let r = rule::tile_rule("g", &t, n, 5120, WeightFormat::Fp4, tile, true, false, &epi_stages(epi, false, n as usize)).unwrap();
        let k = pass::run(rule::lower(&r).unwrap(), &t).unwrap().main;
        (k.grid.threads(), k.staged_bytes(), pass::depth(&k), pass::k_tile(&k))
    };
    let base = raw(256, Epilogue::Store);
    for (n, epi) in [(34816, Epilogue::Act), (5120, Epilogue::Residual), (1024, Epilogue::Map)] {
        assert_eq!(raw(n, epi), base, "{n} {epi:?}");
    }
    let r = rule::tile_rule("g", &t, 34816, 5120, WeightFormat::Fp4, tile, true, false, &epi_stages(Epilogue::Act, false, 34816)).unwrap();
    let g = rule::geometry(&r, &t).unwrap();
    assert_eq!((g.threads, g.smem as u64, g.depth, Some(g.bk)), base);
}

fn find<'a>(k: &'a Kernel, pred: &dyn Fn(&Stage) -> bool) -> Vec<&'a Stage> {
    let mut out = Vec::new();
    Stage::walk(&k.body, &mut |s| {
        if pred(s) {
            out.push(s);
        }
    });
    out
}

#[test]
fn the_passes_produce_the_hand_mainloop_shapes() {
    let t = Target::sm_120();
    let big = Tile::FP4_BIG;
    let tile = rule::tile_rule("gate_up_mma", &t, 34816, 5120, WeightFormat::Bf16, Tile::SMALL, true, false, &rule::bare(34816)).unwrap();
    let k = pass::run(rule::lower(&tile).unwrap(), &t).unwrap().main;
    assert_eq!(pass::depth(&k), 2);
    assert!(k.buffer("xh_s").unwrap().swizzle.is_some() && k.buffer("w_s").unwrap().swizzle.is_some(), "bf16 operands are swizzled for ldmatrix");
    assert!(!find(&k, &|s| matches!(s, Stage::Load { via: Via::CpAsync { bytes: 16 }, .. })).is_empty());
    assert!(find(&k, &|s| matches!(s, Stage::Dot { .. })).iter().all(|s| matches!(s, Stage::Dot { atom: Atom::Mma16816, .. })));
    let fp8 = rule::tile_rule("gate_up_mma", &t, 34816, 5120, WeightFormat::Fp8, Tile::SMALL, true, false, &rule::bare(34816)).unwrap();
    let k = pass::run(rule::lower(&fp8).unwrap(), &t).unwrap().main;
    let w = k.buffer("w_s").unwrap();
    assert!(w.swizzle.is_none() && w.layout.to_string() == "(64,64):(80,1)", "fp8 weights keep the padded row: {}", w.layout);
    let fp4 = rule::tile_rule("gate_up_f4w", &t, 34816, 5120, WeightFormat::Fp4, big, true, false, &rule::bare(34816)).unwrap();
    let k = pass::run(rule::lower(&fp4).unwrap(), &t).unwrap().main;
    assert_eq!(k.buffer("s_s").unwrap().inside.as_deref(), Some("w_s"), "the nvfp4 scales sit in the weight row padding");
    let f4a = rule::fp4_act_rule("gate_up_f4a_tma", 34816, 5120, Tile::FP4_TMA_BIG, Fp4Pipe::Tma, None, &rule::bare(34816));
    let k = pass::run(rule::lower(&f4a).unwrap(), &t).unwrap().main;
    assert_eq!((pass::depth(&k), k.grid.threads(), k.align), (3, 384, 1024));
    assert!(k.buffer(pass::FULL).is_some() && !find(&k, &|s| matches!(s, Stage::Load { via: Via::Tma, .. })).is_empty());
    let sm80 = Target::sm_80();
    assert!(pass::stage(rule::lower(&f4a).unwrap(), &sm80).unwrap().buffer(pass::FULL).is_none(), "no tma without the feature");
    let swap = rule::swap_rule("down_f4s8", 5120, 17408, WeightFormat::Fp4, None, SwapShape::for_tokens(8), &rule::bare(5120));
    let k = pass::run(rule::lower(&swap).unwrap(), &t).unwrap();
    assert!(k.main.buffers.iter().all(|b| b.space != Space::Staged), "swapped rows load straight to fragments");
    assert!(k.reduce.is_some() && !find(&k.main, &|s| matches!(s, Stage::Decode { via: Via::Stream, .. })).is_empty());
    let batch = rule::batch_rule("qkv_f8b16", 14336, 5120, WeightFormat::Fp8, BatchShape::for_tokens(16), true, &rule::bare(14336));
    let k = pass::run(rule::lower(&batch).unwrap(), &t).unwrap();
    assert_eq!(pass::depth(&k.main), 3);
    assert_eq!(k.reduce.as_ref().unwrap().grid.threads(), kir::gemm::BATCH_REDUCE_BLOCK as u32);
    assert!(matches!(find(&k.main, &|s| matches!(s, Stage::Loop { schedule: Schedule::Pipelined { .. }, .. }))[..], [_]));
}
