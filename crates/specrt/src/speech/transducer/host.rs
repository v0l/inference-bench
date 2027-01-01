use super::graph::{Node, TransducerPlan};
use crate::vae::expr::{self, Env};
use crate::weights::Checkpoint;
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

const ROWS: usize = 64;

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn swoosh(x: f32, shift: f32, offset: f32) -> f32 {
    let v = x - shift;
    v.max(0.0) + (-v.abs()).exp().ln_1p() - 0.08 * x - offset
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Act {
    None,
    SwooshL,
    SwooshR,
    Tanh,
    Sigmoid,
}

impl Act {
    fn parse(name: Option<&str>) -> Result<Act> {
        Ok(match name {
            None => Act::None,
            Some("swoosh_l") => Act::SwooshL,
            Some("swoosh_r") => Act::SwooshR,
            Some("tanh") => Act::Tanh,
            Some("sigmoid") => Act::Sigmoid,
            Some(a) => bail!("transducer activation {a:?} is not known"),
        })
    }

    fn of(self, x: f32) -> f32 {
        match self {
            Act::None => x,
            Act::SwooshL => swoosh(x, 4.0, 0.035),
            Act::SwooshR => swoosh(x, 1.0, 0.313_261_7),
            Act::Tanh => x.tanh(),
            Act::Sigmoid => sigmoid(x),
        }
    }

    fn apply(self, v: &mut [f32]) {
        if self != Act::None {
            v.iter_mut().for_each(|x| *x = self.of(*x));
        }
    }
}

struct Strided<'a> {
    v: &'a [f32],
    row: usize,
    col: usize,
}

fn gemm((m, k, n): (usize, usize, usize), a: Strided, b: Strided, out: &mut [f32]) {
    if m * k * n == 0 {
        return;
    }
    assert!(a.v.len() > (m - 1) * a.row + (k - 1) * a.col && b.v.len() > (k - 1) * b.row + (n - 1) * b.col && out.len() == m * n);
    unsafe {
        matrixmultiply::sgemm(m, k, n, 1.0, a.v.as_ptr(), a.row as isize, a.col as isize, b.v.as_ptr(), b.row as isize, b.col as isize, 0.0, out.as_mut_ptr(), n as isize, 1);
    }
}

pub struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
    pub cin: usize,
    pub cout: usize,
}

impl Linear {
    pub fn new(w: Vec<f32>, b: Vec<f32>, cin: usize) -> Linear {
        let cout = w.len() / cin;
        assert!(w.len() == cin * cout && (b.is_empty() || b.len() == cout));
        Linear { w, b, cin, cout }
    }

    fn load(ck: &Checkpoint, name: &str, cin: usize, bias: bool) -> Result<Linear> {
        let weight = format!("{name}.weight");
        let shape = ck.shape_of(&weight)?;
        ensure!(shape.len() >= 2 && shape[1..].iter().product::<usize>() == cin, "{weight} is {shape:?}, it must read {cin} values");
        let b = if bias { ck.f32_values(&format!("{name}.bias"), &shape[..1])? } else { Vec::new() };
        Ok(Linear::new(ck.f32_values(&weight, &shape)?, b, cin))
    }

    fn some(ck: &Checkpoint, name: &str, cin: usize) -> Result<Option<Linear>> {
        ck.shape_of(&format!("{name}.weight")).is_ok().then(|| Linear::load(ck, name, cin, true)).transpose()
    }

    fn rows(&self, ids: &[u32]) -> Linear {
        let w = ids.iter().flat_map(|&i| self.w[i as usize * self.cin..(i as usize + 1) * self.cin].iter().copied()).collect();
        Linear::new(w, ids.iter().map(|&i| self.b[i as usize]).collect(), self.cin)
    }

    fn block(&self, x: &[f32], out: &mut [f32]) {
        gemm((x.len() / self.cin, self.cin, self.cout), Strided { v: x, row: self.cin, col: 1 }, Strided { v: &self.w, row: 1, col: self.cin }, out);
        if !self.b.is_empty() {
            out.chunks_exact_mut(self.cout).for_each(|r| r.iter_mut().zip(&self.b).for_each(|(v, b)| *v += b));
        }
    }

    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        self.apply_with(x, Act::None)
    }

    fn apply_with(&self, x: &[f32], act: Act) -> Vec<f32> {
        let mut y = vec![0f32; x.len() / self.cin * self.cout];
        let one = |x: &[f32], y: &mut [f32]| {
            self.block(x, y);
            act.apply(y);
        };
        if x.len() <= ROWS * self.cin {
            one(x, &mut y);
        } else {
            y.par_chunks_mut(ROWS * self.cout).zip(x.par_chunks(ROWS * self.cin)).for_each(|(y, x)| one(x, y));
        }
        y
    }
}

pub struct Lstm {
    pub input: Linear,
    pub hidden: Linear,
}

impl Lstm {
    pub fn step(&self, x: &[f32], h: &mut [f32], c: &mut [f32]) {
        let n = h.len();
        let (a, b) = (self.input.apply(x), self.hidden.apply(h));
        let g = |gate: usize, j: usize| a[gate * n + j] + b[gate * n + j];
        for j in 0..n {
            c[j] = sigmoid(g(1, j)) * c[j] + sigmoid(g(0, j)) * g(2, j).tanh();
            h[j] = sigmoid(g(3, j)) * c[j].tanh();
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Image {
    v: Vec<f32>,
    t: usize,
    f: usize,
    c: usize,
}

enum Op {
    Copy,
    Flatten,
    Linear { w: Linear, act: Act, add: bool },
    Conv2d { w: Linear, kernel: usize, stride: (usize, usize), pad: usize, act: Act },
    Depthwise2d { w: Vec<f32>, b: Vec<f32>, kernel: usize },
    BiasNorm { bias: Vec<f32>, scale: f32 },
    Bypass { scale: Vec<f32>, with: String },
    Attention { input: Linear, pos: Linear, heads: usize, query: usize, pos_head: usize },
    Attend { heads: usize, with: String },
    Gate { parts: usize, by: usize, of: usize, act: Act },
    Scale { parts: usize, of: usize, with: String },
    ChunkConv { causal: (Vec<f32>, Vec<f32>), chunk: (Vec<f32>, Vec<f32>), edge: Vec<f32>, kernel: usize, act: Act },
}

struct Step {
    input: String,
    out: String,
    op: Op,
}

type Shapes = BTreeMap<String, (usize, usize)>;
type Slots = BTreeMap<String, Image>;

fn taps_first(w: &[f32], channels: usize) -> Vec<f32> {
    let taps = w.len() / channels;
    (0..w.len()).map(|i| w[(i % channels) * taps + i / channels]).collect()
}

fn vector(ck: &Checkpoint, name: &str, n: usize) -> Result<Vec<f32>> {
    let shape = ck.shape_of(name)?;
    ensure!(shape.iter().product::<usize>() == n, "{name} is {shape:?}, it must hold {n} values");
    ck.f32_values(name, &shape)
}

fn load_step(n: &Node, env: &Env, ck: &Checkpoint, shapes: &mut Shapes) -> Result<Step> {
    let input = n.input.clone().unwrap_or_else(|| "x".into());
    let out = n.out.clone().unwrap_or_else(|| "x".into());
    let weight = n.weight.as_deref().map(|w| expr::interpolate(w, env)).transpose()?;
    let weight = || weight.clone().with_context(|| format!("a transducer {} node needs weight", n.op));
    let count = |v: &Option<String>, what: &str| expr::count(v.as_deref().with_context(|| format!("a transducer {} node needs {what}", n.op))?, env);
    let with = || n.with.clone().with_context(|| format!("a transducer {} node needs with", n.op));
    let shape_of = |s: &str| shapes.get(s).copied().with_context(|| format!("a transducer {} node reads slot {s}, which nothing wrote", n.op));
    let (f, c) = shape_of(&input)?;
    let act = Act::parse(n.act.as_deref())?;
    let parts = || n.parts.filter(|p| *p > 0 && c.is_multiple_of(*p) && n.by < *p && n.of < *p).with_context(|| format!("a transducer {} node cannot cut {c} channels into {:?} parts", n.op, n.parts));
    let mut made = (f, c);
    let op = match n.op.as_str() {
        "copy" => Op::Copy,
        "flatten" => {
            made = (1, f * c);
            Op::Flatten
        }
        "linear" => {
            let w = Linear::load(ck, &weight()?, c, true)?;
            made = (f, w.cout);
            ensure!(!n.add || shape_of(&out)? == made, "{} adds {made:?} into slot {out} of {:?}", weight()?, shape_of(&out)?);
            Op::Linear { w, act, add: n.add }
        }
        "conv2d" => {
            let name = weight()?;
            let shape = ck.shape_of(&format!("{name}.weight"))?;
            ensure!(shape.len() == 4 && shape[1] == c && shape[2] == shape[3], "{name} is {shape:?}, not a square convolution over {c} channels");
            let (kernel, stride) = (shape[2], (n.stride_time.unwrap_or(1), n.stride_freq.unwrap_or(1)));
            ensure!(f + 2 * n.pad_freq >= kernel && stride.0 > 0 && stride.1 > 0, "{name} does not fit {f} bands");
            made = ((f + 2 * n.pad_freq - kernel) / stride.1 + 1, shape[0]);
            Op::Conv2d { w: Linear::load(ck, &name, c * kernel * kernel, true)?, kernel, stride, pad: n.pad_freq, act }
        }
        "depthwise2d" => {
            let name = weight()?;
            let shape = ck.shape_of(&format!("{name}.weight"))?;
            ensure!(shape.len() == 4 && shape[..2] == [c, 1] && shape[2] == shape[3] && shape[2] % 2 == 1, "{name} is {shape:?}, not an odd depthwise convolution over {c} channels");
            Op::Depthwise2d { w: taps_first(&ck.f32_values(&format!("{name}.weight"), &shape)?, c), b: vector(ck, &format!("{name}.bias"), c)?, kernel: shape[2] }
        }
        "bias_norm" => Op::BiasNorm { bias: vector(ck, &format!("{}.bias", weight()?), c)?, scale: vector(ck, &format!("{}.log_scale", weight()?), 1)?[0].exp() },
        "bypass" => {
            ensure!(shape_of(&with()?)? == (f, c), "{} mixes slots of different widths", weight()?);
            Op::Bypass { scale: vector(ck, &weight()?, c)?, with: with()? }
        }
        "rel_attention" => {
            let (heads, query, pos_head) = (count(&n.heads, "heads")?, count(&n.query_head, "query_head")?, count(&n.pos_head, "pos_head")?);
            let (input, pos) = (Linear::load(ck, &format!("{}.in_proj", weight()?), c, true)?, Linear::load(ck, &format!("{}.linear_pos", weight()?), count(&n.pos_dim, "pos_dim")?, false)?);
            ensure!(heads > 0 && input.cout == heads * (2 * query + pos_head) && pos.cout == heads * pos_head, "{} does not hold {heads} heads of {query} and {pos_head}", weight()?);
            made = (heads, 0);
            Op::Attention { input, pos, heads, query, pos_head }
        }
        "attend" => {
            let heads = count(&n.heads, "heads")?;
            ensure!(heads > 0 && c.is_multiple_of(heads) && heads <= shape_of(&with()?)?.0, "{c} channels do not split over {heads} attention heads");
            Op::Attend { heads, with: with()? }
        }
        "gate" => {
            made = (f, c / parts()?);
            Op::Gate { parts: parts()?, by: n.by, of: n.of, act }
        }
        "scale" => {
            let parts = n.parts.unwrap_or(1);
            ensure!(n.of < parts && shape_of(&with()?)?.1 == c * parts, "scale reads part {} of {parts} of a slot that is not {parts} x {c} wide", n.of);
            Op::Scale { parts, of: n.of, with: with()? }
        }
        "chunk_conv" => {
            let (name, kernel) = (weight()?, count(&n.kernel, "kernel")?);
            ensure!(kernel % 2 == 1, "{name} has an even kernel {kernel}");
            let pair = |part: &str, taps: usize| -> Result<(Vec<f32>, Vec<f32>)> {
                Ok((taps_first(&vector(ck, &format!("{name}.{part}.weight"), c * taps)?, c), vector(ck, &format!("{name}.{part}.bias"), c)?))
            };
            let edge = vector(ck, &format!("{name}.chunkwise_conv_scale"), 2 * c * kernel)?;
            let (left, right) = edge.split_at(c * kernel);
            Op::ChunkConv { causal: pair("causal_conv", kernel / 2 + 1)?, chunk: pair("chunkwise_conv", kernel)?, edge: [taps_first(left, c), taps_first(right, c)].concat(), kernel, act }
        }
        other => bail!("transducer graph op {other:?} is not known"),
    };
    shapes.insert(out.clone(), made);
    Ok(Step { input, out, op })
}

fn load_steps(nodes: &[Node], env: &Env, ck: &Checkpoint, input: (usize, usize)) -> Result<(Vec<Step>, usize)> {
    let mut shapes = Shapes::from([("x".into(), input)]);
    let steps = nodes.iter().map(|n| load_step(n, env, ck, &mut shapes)).collect::<Result<_>>()?;
    let (f, c) = shapes["x"];
    ensure!(f == 1, "a transducer block ends with {f} bands, not one");
    Ok((steps, c))
}

fn relative_positions(t: usize, dim: usize) -> Vec<f32> {
    let root = (dim as f32).sqrt();
    let length = dim as f32 / (2.0 * std::f32::consts::PI);
    let mut out = vec![0f32; (2 * t - 1) * dim];
    for (i, row) in out.chunks_exact_mut(dim).enumerate() {
        let v = i as f32 - (t - 1) as f32;
        let squeezed = if v == 0.0 { 0.0 } else { root * v.signum() * ((v.abs() + root).ln() - root.ln()) };
        let angle = (squeezed / length).atan();
        for (k, pair) in row.chunks_exact_mut(2).enumerate() {
            (pair[1], pair[0]) = (angle * (k + 1) as f32).sin_cos();
        }
        row[dim - 1] = 1.0;
    }
    out
}

fn softmax(v: &mut [f32]) {
    let top = v.iter().copied().fold(f32::MIN, f32::max);
    v.iter_mut().for_each(|x| *x = (*x - top).exp());
    let sum: f32 = v.iter().sum();
    v.iter_mut().for_each(|x| *x /= sum);
}

fn attention(x: &Image, input: &Linear, pos: &Linear, heads: usize, query: usize, pos_head: usize) -> Image {
    let t = x.t;
    let (y, width, keys) = (input.apply(&x.v), input.cout, heads * query);
    let p = pos.apply(&relative_positions(t, pos.cin));
    let mut out = vec![0f32; heads * t * t];
    out.par_chunks_mut(t * t).enumerate().for_each(|(h, out)| {
        gemm((t, query, t), Strided { v: &y[h * query..], row: width, col: 1 }, Strided { v: &y[keys + h * query..], row: 1, col: width }, out);
        for (i, row) in out.chunks_exact_mut(t).enumerate() {
            let q = &y[i * width + 2 * keys + h * pos_head..][..pos_head];
            for (j, v) in row.iter_mut().enumerate() {
                let at = (t - 1 - i + j) * heads * pos_head + h * pos_head;
                *v += q.iter().zip(&p[at..at + pos_head]).map(|(a, b)| a * b).sum::<f32>();
            }
            softmax(row);
        }
    });
    Image { v: out, t, f: heads, c: t }
}

fn attend(x: &Image, weights: &Image, heads: usize) -> Image {
    let (t, d) = (x.t, x.c / heads);
    let parts: Vec<Vec<f32>> = (0..heads)
        .into_par_iter()
        .map(|h| {
            let mut out = vec![0f32; t * d];
            gemm((t, t, d), Strided { v: &weights.v[h * t * t..(h + 1) * t * t], row: t, col: 1 }, Strided { v: &x.v[h * d..], row: x.c, col: 1 }, &mut out);
            out
        })
        .collect();
    let v = (0..t).flat_map(|i| parts.iter().flat_map(move |p| p[i * d..(i + 1) * d].iter().copied())).collect();
    Image { v, t, f: 1, c: x.c }
}

fn conv2d(x: &Image, w: &Linear, kernel: usize, stride: (usize, usize), pad: usize, act: Act) -> Image {
    let t = (x.t - kernel) / stride.0 + 1;
    let f = (x.f + 2 * pad - kernel) / stride.1 + 1;
    let mut v = vec![0f32; t * f * w.cout];
    v.par_chunks_mut(f * w.cout).enumerate().for_each(|(i, out)| {
        let mut columns = vec![0f32; f * w.cin];
        for (j, row) in columns.chunks_exact_mut(w.cin).enumerate() {
            for a in 0..kernel {
                for b in 0..kernel {
                    let Some(band) = (j * stride.1 + b).checked_sub(pad).filter(|b| *b < x.f) else { continue };
                    let from = &x.v[((i * stride.0 + a) * x.f + band) * x.c..][..x.c];
                    from.iter().enumerate().for_each(|(c, v)| row[(c * kernel + a) * kernel + b] = *v);
                }
            }
        }
        w.block(&columns, out);
        act.apply(out);
    });
    Image { v, t, f, c: w.cout }
}

fn accumulate(out: &mut [f32], w: &[f32], x: &[f32]) {
    out.iter_mut().zip(w).zip(x).for_each(|((o, w), x)| *o += w * x);
}

fn depthwise2d(x: &Image, w: &[f32], b: &[f32], kernel: usize) -> Image {
    let (c, half) = (x.c, kernel / 2);
    let mut v = vec![0f32; x.v.len()];
    v.par_chunks_mut(c).enumerate().for_each(|(i, out)| {
        let (t, f) = (i / x.f, i % x.f);
        out.copy_from_slice(b);
        for a in 0..kernel {
            let Some(tt) = (t + a).checked_sub(half).filter(|v| *v < x.t) else { continue };
            for e in 0..kernel {
                let Some(ff) = (f + e).checked_sub(half).filter(|v| *v < x.f) else { continue };
                accumulate(out, &w[(a * kernel + e) * c..], &x.v[(tt * x.f + ff) * c..(tt * x.f + ff + 1) * c]);
            }
        }
    });
    Image { v, ..*x }
}

fn chunk_conv(x: &Image, causal: &(Vec<f32>, Vec<f32>), chunk: &(Vec<f32>, Vec<f32>), edge: &[f32], k: usize, act: Act) -> Image {
    let (t, c, half) = (x.t, x.c, k / 2);
    let mut v = vec![0f32; x.v.len()];
    v.par_chunks_mut(c).enumerate().for_each(|(i, out)| {
        let row = |r: usize| &x.v[r * c..(r + 1) * c];
        out.copy_from_slice(&causal.1);
        for u in 0..=half {
            if let Some(r) = (i + u).checked_sub(half) {
                accumulate(out, &causal.0[u * c..], row(r));
            }
        }
        let mut centred = chunk.1.clone();
        for u in 0..k {
            if let Some(r) = (i + u).checked_sub(half).filter(|r| *r < t) {
                accumulate(&mut centred, &chunk.0[u * c..], row(r));
            }
        }
        let left = (i < k).then_some(i);
        let right = (i + k >= t).then(|| i + k - t);
        let scale = |at: Option<usize>, side: usize, n: usize| at.map_or(0.0, |j| edge[(side * k + j) * c + n]);
        for (n, o) in out.iter_mut().enumerate() {
            *o += centred[n] * (1.0 + scale(left, 0, n) + scale(right, 1, n));
        }
        act.apply(out);
    });
    Image { v, ..*x }
}

fn bypass(orig: &[f32], x: &mut [f32], scale: &[f32]) {
    for (x, o) in x.chunks_exact_mut(scale.len()).zip(orig.chunks_exact(scale.len())) {
        x.iter_mut().zip(o).zip(scale).for_each(|((v, o), s)| *v = o + (*v - o) * s);
    }
}

fn run_steps(steps: &[Step], x: Image) -> Image {
    let mut slots = Slots::from([("x".into(), x)]);
    for s in steps {
        let made = match &s.op {
            Op::Linear { w, act, add } => {
                let x = &slots[&s.input];
                let mut made = Image { v: w.apply_with(&x.v, *act), t: x.t, f: x.f, c: w.cout };
                if *add {
                    made.v.iter_mut().zip(&slots[&s.out].v).for_each(|(a, b)| *a += b);
                }
                made
            }
            Op::Bypass { scale, with } => {
                let mut x = slots[&s.input].clone();
                bypass(&slots[with].v, &mut x.v, scale);
                x
            }
            Op::Attend { heads, with } => attend(&slots[&s.input], &slots[with], *heads),
            Op::Scale { parts, of, with } => {
                let (mut x, by) = (slots[&s.input].clone(), &slots[with]);
                for (x, by) in x.v.chunks_exact_mut(x.c).zip(by.v.chunks_exact(by.c)) {
                    let from = by.len() / parts * of;
                    x.iter_mut().zip(&by[from..]).for_each(|(v, b)| *v *= b);
                }
                x
            }
            op => own(op, &slots[&s.input]),
        };
        slots.insert(s.out.clone(), made);
    }
    slots.remove("x").unwrap_or_default()
}

fn own(op: &Op, x: &Image) -> Image {
    match op {
        Op::Flatten => {
            let v = (0..x.v.len()).map(|i| {
                let (row, at) = (i / (x.f * x.c), i % (x.f * x.c));
                x.v[(row * x.f + at % x.f) * x.c + at / x.f]
            });
            Image { v: v.collect(), t: x.t, f: 1, c: x.f * x.c }
        }
        Op::Conv2d { w, kernel, stride, pad, act } => conv2d(x, w, *kernel, *stride, *pad, *act),
        Op::Depthwise2d { w, b, kernel } => depthwise2d(x, w, b, *kernel),
        Op::BiasNorm { bias, scale } => {
            let mut x = x.clone();
            for row in x.v.chunks_exact_mut(bias.len()) {
                let square = row.iter().zip(bias).map(|(v, b)| (v - b) * (v - b)).sum::<f32>() / bias.len() as f32;
                let by = scale / square.sqrt();
                row.iter_mut().for_each(|v| *v *= by);
            }
            x
        }
        Op::Attention { input, pos, heads, query, pos_head } => attention(x, input, pos, *heads, *query, *pos_head),
        Op::Gate { parts, by, of, act } => {
            let c = x.c / parts;
            let v = x.v.chunks_exact(x.c).flat_map(|r| (0..c).map(move |i| r[of * c + i] * act.of(r[by * c + i]))).collect();
            Image { v, c, ..*x }
        }
        Op::ChunkConv { causal, chunk, edge, kernel, act } => chunk_conv(x, causal, chunk, edge, *kernel, *act),
        _ => x.clone(),
    }
}

fn downsample(x: &Image, weights: &[f32]) -> Image {
    let t = x.t.div_ceil(weights.len());
    let mut v = vec![0f32; t * x.c];
    for (i, out) in v.chunks_exact_mut(x.c).enumerate() {
        for (k, w) in weights.iter().enumerate() {
            let from = (i * weights.len() + k).min(x.t - 1) * x.c;
            out.iter_mut().zip(&x.v[from..from + x.c]).for_each(|(o, v)| *o += w * v);
        }
    }
    Image { v, t, f: 1, c: x.c }
}

fn resize(x: Image, c: usize) -> Image {
    if x.c == c {
        return x;
    }
    let keep = x.c.min(c);
    let mut v = vec![0f32; x.t * c];
    v.chunks_exact_mut(c).zip(x.v.chunks_exact(x.c)).for_each(|(o, i)| o[..keep].copy_from_slice(&i[..keep]));
    Image { v, t: x.t, f: 1, c }
}

struct Stack {
    layers: Vec<Vec<Step>>,
    width: usize,
    down: Option<(Vec<f32>, Vec<f32>)>,
}

impl Stack {
    fn run(&self, x: Image) -> Image {
        let inner = |x: Image| self.layers.iter().fold(x, |x, l| run_steps(l, x));
        let Some((weights, combine)) = &self.down else { return inner(x) };
        let y = inner(downsample(&x, weights));
        let mut v: Vec<f32> = (0..x.t).flat_map(|i| y.v[i / weights.len() * y.c..][..y.c].iter().copied()).collect();
        bypass(&x.v, &mut v, combine);
        Image { v, ..x }
    }
}

struct Memory {
    lstm: Lstm,
    project: Linear,
    gate: f32,
}

struct Decoder {
    embedding: Vec<f32>,
    width: usize,
    conv: Vec<f32>,
    group: usize,
    memory: Option<Memory>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Token {
    pub id: u32,
    pub frame: usize,
    pub logprob: f32,
}

struct Decoding {
    tokens: Vec<Option<u32>>,
    h: Vec<f32>,
    c: Vec<f32>,
    joined: Vec<f32>,
}

pub struct Transducer {
    pub plan: TransducerPlan,
    front: super::fbank::Fbank,
    embed: Vec<Step>,
    language: Vec<f32>,
    stacks: Vec<Stack>,
    output_down: Vec<f32>,
    decoder: Decoder,
    encoder_proj: Linear,
    decoder_proj: Linear,
    outputs: Vec<(Linear, Vec<u32>)>,
    duration: Option<Linear>,
    pub pieces: Vec<String>,
}

fn output_ids(plan: &TransducerPlan, pieces: &[String], language: usize) -> Vec<u32> {
    let (shared, block) = (plan.shared as u32, plan.block as u32);
    let mine: BTreeSet<char> = plan.languages[language].own.chars().collect();
    let theirs: BTreeSet<char> = plan.languages.iter().flat_map(|l| l.own.chars()).filter(|c| !mine.contains(c)).collect();
    let own = shared + language as u32 * block;
    let extra = if language == 0 { 0..0 } else { own..own + block };
    (0..shared + block).chain(extra).filter(|i| !pieces[*i as usize].chars().any(|c| theirs.contains(&c))).collect()
}

impl Transducer {
    pub fn open(dir: &std::path::Path) -> Result<Transducer> {
        let plan = super::plan(&crate::speech::graph::read_json(&dir.join("config.json"))?)?;
        let pieces = serde_json::from_value(crate::speech::graph::read_json(&dir.join(&plan.graph.text.vocab))?).context("the token list")?;
        Transducer::load(plan, pieces, &Checkpoint::open(dir)?)
    }

    pub fn load(plan: TransducerPlan, pieces: Vec<String>, ck: &Checkpoint) -> Result<Transducer> {
        let g = &plan.graph;
        ensure!(pieces.len() == plan.vocab, "{} token pieces for a vocab of {}", pieces.len(), plan.vocab);
        let first = plan.stacks[0].width;
        let (embed, width) = load_steps(&g.embed, &Env::new(), ck, (g.front.bins, 1))?;
        ensure!(width == first, "the front end gives {width} channels, the first stack reads {first}");
        let language_shape = ck.shape_of(&g.language)?;
        ensure!(language_shape.len() == 2 && language_shape[0] >= plan.languages.len() && language_shape[1] == first, "{} is {language_shape:?}", g.language);
        let weights = |name: &str| -> Result<Vec<f32>> {
            let mut v = ck.f32_values(name, &ck.shape_of(name)?)?;
            softmax(&mut v);
            Ok(v)
        };
        let mut stacks = Vec::new();
        for s in &plan.stacks {
            let layers = s.layers.iter().map(|env| load_steps(&g.layer, env, ck, (1, s.width)).map(|l| l.0)).collect::<Result<_>>()?;
            let down = if s.factor == 1 { None } else { Some((weights(&s.down)?, vector(ck, &s.combine, s.width)?)) };
            ensure!(down.as_ref().is_none_or(|d| d.0.len() == s.factor), "{} does not hold {} weights", s.down, s.factor);
            stacks.push(Stack { layers, width: s.width, down });
        }
        let widest = plan.stacks.iter().map(|s| s.width).max().unwrap_or(first);

        let d = &g.decoder;
        let table = ck.shape_of(&d.embedding)?;
        ensure!(table.len() == 2 && table[0] >= plan.vocab, "{} is {table:?} for a vocab of {}", d.embedding, plan.vocab);
        let width = table[1];
        let conv = ck.shape_of(&d.conv)?;
        ensure!(
            conv.len() == 3 && conv[0] == width && conv[2] == plan.context && conv[1] > 0 && width.is_multiple_of(conv[1]),
            "{} is {conv:?} for {width} channels and {} tokens",
            d.conv,
            plan.context
        );
        let memory = match ck.shape_of(&format!("{}.bias_hh_l0", d.lstm)) {
            Err(_) => None,
            Ok(bias) => {
                let hidden = bias[0] / 4;
                let part = |kind: &str, cin: usize| -> Result<Linear> {
                    Ok(Linear::new(vector(ck, &format!("{}.weight_{kind}_l0", d.lstm), 4 * hidden * cin)?, vector(ck, &format!("{}.bias_{kind}_l0", d.lstm), 4 * hidden)?, cin))
                };
                Some(Memory {
                    lstm: Lstm { input: part("ih", width)?, hidden: part("hh", hidden)? },
                    project: Linear::new(vector(ck, &d.project, width * hidden)?, Vec::new(), hidden),
                    gate: vector(ck, &d.gate, 1)?[0],
                })
            }
        };
        let decoder = Decoder { embedding: ck.f32_values(&d.embedding, &table)?, width, conv: ck.f32_values(&d.conv, &conv)?, group: conv[1], memory };

        let j = &g.joiner;
        let encoder_proj = Linear::load(ck, &j.encoder, widest, true)?;
        let decoder_proj = Linear::load(ck, &j.decoder, width, true)?;
        ensure!(encoder_proj.cout == decoder_proj.cout, "the joiner projections differ in width");
        let output = Linear::load(ck, &j.output, encoder_proj.cout, true)?;
        ensure!(output.cout == plan.vocab, "{} writes {} tokens, the vocab has {}", j.output, output.cout, plan.vocab);
        let outputs: Vec<(Linear, Vec<u32>)> = (0..plan.languages.len())
            .map(|l| {
                let ids = output_ids(&plan, &pieces, l);
                (output.rows(&ids), ids)
            })
            .collect();
        let duration = Linear::some(ck, &j.duration, encoder_proj.cout)?;
        ensure!(duration.as_ref().is_none_or(|d| d.cout > 1), "{} gives no durations", j.duration);
        Ok(Transducer {
            front: super::fbank::Fbank::new(&g.front),
            embed,
            language: ck.f32_values(&g.language, &language_shape)?,
            stacks,
            output_down: weights(&g.output_down)?,
            decoder,
            encoder_proj,
            decoder_proj,
            outputs,
            duration,
            pieces,
            plan,
        })
    }

    pub fn features(&self, pcm: &[f32]) -> Vec<f32> {
        self.front.run(pcm)
    }

    pub fn encode(&self, features: &[f32], language: usize) -> Vec<f32> {
        let bins = self.plan.graph.front.bins;
        let t = features.len() / bins;
        if t < self.plan.graph.segment.min_features {
            return Vec::new();
        }
        let mut x = run_steps(&self.embed, Image { v: features.to_vec(), t, f: bins, c: 1 });
        let add = &self.language[language * x.c..(language + 1) * x.c];
        x.v.chunks_exact_mut(add.len()).for_each(|r| r.iter_mut().zip(add).for_each(|(v, a)| *v += a));
        let mut outs: Vec<Image> = Vec::new();
        for s in &self.stacks {
            x = s.run(resize(x, s.width));
            outs.push(x.clone());
        }
        let mut pieces = Vec::new();
        let mut width = 0;
        for (i, s) in self.stacks.iter().enumerate().rev() {
            if s.width > width {
                pieces.push((i, width..s.width));
                width = s.width;
            }
        }
        let v = (0..x.t).flat_map(|i| pieces.iter().flat_map(move |(s, r)| r.clone().map(move |c| (*s, i, c)))).map(|(s, i, c)| outs[s].v[i * outs[s].c + c]).collect();
        downsample(&Image { v, t: x.t, f: 1, c: width }, &self.output_down).v
    }

    fn row(&self, id: u32) -> &[f32] {
        let d = self.decoder.width;
        &self.decoder.embedding[id as usize * d..(id as usize + 1) * d]
    }

    fn join(&self, s: &mut Decoding) {
        let Decoder { width, conv, group, memory, .. } = &self.decoder;
        let context = self.plan.context;
        let mut y = vec![0f32; *width];
        for (k, id) in s.tokens[s.tokens.len() - context..].iter().enumerate() {
            let Some(row) = id.map(|id| self.row(id)) else { continue };
            for (o, v) in y.iter_mut().enumerate() {
                let from = o / group * group;
                *v += (0..*group).map(|i| conv[(o * group + i) * context + k] * row[from + i]).sum::<f32>();
            }
        }
        y.iter_mut().for_each(|v| *v = v.max(0.0));
        if let Some(m) = memory {
            y.iter_mut().zip(m.project.apply(&s.h)).for_each(|(v, p)| *v += m.gate * p);
        }
        s.joined = self.decoder_proj.apply(&y);
    }

    fn emit(&self, s: &mut Decoding, id: u32) {
        s.tokens.push(Some(id));
        if let Some(m) = &self.decoder.memory {
            m.lstm.step(self.row(id), &mut s.h, &mut s.c);
        }
        self.join(s);
    }

    fn start(&self) -> Decoding {
        let hidden = self.decoder.memory.as_ref().map_or(0, |m| m.project.cin);
        let mut s = Decoding { tokens: vec![None; self.plan.context], h: vec![0.0; hidden], c: vec![0.0; hidden], joined: Vec::new() };
        self.emit(&mut s, self.plan.blank);
        s
    }

    pub fn greedy(&self, encoded: &[f32], language: usize) -> Vec<Token> {
        let (j, blank) = (&self.plan.graph.joiner, self.plan.blank);
        let projected = self.encoder_proj.apply(encoded);
        let frames: Vec<&[f32]> = projected.chunks_exact(self.encoder_proj.cout).collect();
        let (output, ids) = &self.outputs[language];
        let top = |v: &[f32], from: usize| (from..v.len()).fold(from, |a, i| if v[i] > v[a] { i } else { a });
        let (mut s, mut out) = (self.start(), Vec::new());
        let (mut at, mut stayed) = (0, 0);
        while at < frames.len() {
            let h: Vec<f32> = frames[at].iter().zip(&s.joined).map(|(e, d)| (e + d).tanh()).collect();
            let logits = output.apply(&h);
            let best = top(&logits, 0);
            let id = ids[best];
            if id != blank {
                let sum: f32 = logits.iter().map(|l| (l - logits[best]).exp()).sum();
                out.push(Token { id, frame: at, logprob: -sum.ln() });
                self.emit(&mut s, id);
            }
            let (mut step, limit) = match &self.duration {
                Some(d) => (top(&d.apply(&h), usize::from(id == blank)), j.max_zero_run),
                None => (usize::from(id == blank), j.max_symbols),
            };
            stayed = if step == 0 { stayed + 1 } else { 0 };
            if stayed >= limit {
                (step, stayed) = (1, 0);
            }
            at += step;
        }
        out
    }

    pub fn recognize(&self, pcm: &[f32], language: usize) -> Vec<Token> {
        self.greedy(&self.encode(&self.features(pcm), language), language)
    }
}
