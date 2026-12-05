use crate::vision_padded::aligner_input;

pub struct Linear<'a> {
    pub w: &'a [f32],
    pub b: Option<&'a [f32]>,
    pub rows: usize,
    pub cols: usize,
}

pub fn linear(l: &Linear, x: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n * l.rows];
    for t in 0..n {
        for r in 0..l.rows {
            let mut s = l.b.map_or(0.0, |b| b[r]);
            for c in 0..l.cols {
                s += x[t * l.cols + c] * l.w[r * l.cols + c];
            }
            out[t * l.rows + r] = s;
        }
    }
    out
}

pub fn rms_norm(x: &[f32], w: &[f32], rows: usize, width: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; rows * width];
    for r in 0..rows {
        let row = &x[r * width..(r + 1) * width];
        let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / width as f32 + eps).sqrt();
        for i in 0..width {
            out[r * width + i] = w[i] * (row[i] * inv);
        }
    }
    out
}

pub fn rope_split_half_2d(x: &[f32], n_h: usize, n_w: usize, heads: usize, head_dim: usize, theta: f32) -> Vec<f32> {
    let rope_dim = head_dim / 2;
    let half = head_dim / 2;
    let quarter = rope_dim / 2;
    let mut out = x.to_vec();
    for y in 0..n_h {
        for xw in 0..n_w {
            let tok = y * n_w + xw;
            for h in 0..heads {
                let base = (tok * heads + h) * head_dim;
                for i in 0..half {
                    let pos = if i < quarter { y } else { xw } as f32;
                    let fi = if i < quarter { i } else { i - quarter };
                    let inv = 1.0 / theta.powf(2.0 * fi as f32 / rope_dim as f32);
                    let (s, c) = (pos * inv).sin_cos();
                    let (a, b) = (x[base + i], x[base + half + i]);
                    out[base + i] = a * c - b * s;
                    out[base + half + i] = b * c + a * s;
                }
            }
        }
    }
    out
}

pub fn glu_mlp(w1: &Linear, w2: &Linear, x: &[f32], n: usize, inter: usize) -> Vec<f32> {
    let up = linear(w1, x, n);
    let mut mid = vec![0f32; n * inter];
    for t in 0..n {
        for i in 0..inter {
            let g = up[t * 2 * inter + i];
            mid[t * inter + i] = g / (1.0 + (-g).exp()) * up[t * 2 * inter + inter + i];
        }
    }
    linear(w2, &mid, n)
}

fn gelu(v: f32) -> f32 {
    0.5 * v * (1.0 + erf_approx(v as f64 * std::f64::consts::FRAC_1_SQRT_2) as f32)
}

fn erf_approx(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let y = 1.0 - poly * (-x * x).exp();
    if x >= 0.0 { y } else { -y }
}

pub struct Tower<'a> {
    pub dim: usize,
    pub heads: usize,
    pub inter: usize,
    pub layers: usize,
    pub theta: f32,
    pub get: &'a dyn Fn(&str) -> Vec<f32>,
}

pub fn tower(t: &Tower, patches: &[f32], patch_cols: usize, n_h: usize, n_w: usize) -> Vec<f32> {
    let n = n_h * n_w;
    let (dim, heads) = (t.dim, t.heads);
    let head_dim = dim / heads;
    let own = |name: &str, rows: usize, cols: usize, bias: bool| {
        let w = (t.get)(&format!("{name}.weight"));
        let b = bias.then(|| (t.get)(&format!("{name}.bias")));
        (w, b, rows, cols)
    };
    let run = |p: &(Vec<f32>, Option<Vec<f32>>, usize, usize), x: &[f32]| linear(&Linear { w: &p.0, b: p.1.as_deref(), rows: p.2, cols: p.3 }, x, x.len() / p.3);
    let mut x = run(&own("patch_embed.proj", dim, patch_cols, true), patches);
    for l in 0..t.layers {
        let b = format!("blocks.{l}");
        let xn = rms_norm(&x, &(t.get)(&format!("{b}.norm1.weight")), n, dim, 1e-6);
        let qkv = run(&own(&format!("{b}.attn.wqkv"), 3 * dim, dim, true), &xn);
        let part = |k: usize| -> Vec<f32> { (0..n).flat_map(|i| qkv[i * 3 * dim + k * dim..i * 3 * dim + (k + 1) * dim].to_vec()).collect() };
        let (q, k, v) = (rope_split_half_2d(&part(0), n_h, n_w, heads, head_dim, t.theta), rope_split_half_2d(&part(1), n_h, n_w, heads, head_dim, t.theta), part(2));
        let mut att = vec![0f32; n * dim];
        for h in 0..heads {
            for i in 0..n {
                let at = |m: &[f32], j: usize| m[j * dim + h * head_dim..j * dim + (h + 1) * head_dim].to_vec();
                let qi = at(&q, i);
                let scores: Vec<f32> = (0..n).map(|j| at(&k, j).iter().zip(&qi).map(|(a, b)| a * b).sum::<f32>() / (head_dim as f32).sqrt()).collect();
                let m = scores.iter().cloned().fold(f32::MIN, f32::max);
                let e: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for j in 0..n {
                    for (d, vv) in at(&v, j).iter().enumerate() {
                        att[i * dim + h * head_dim + d] += e[j] / z * vv;
                    }
                }
            }
        }
        let o = run(&own(&format!("{b}.attn.wo"), dim, dim, true), &att);
        x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        let xn = rms_norm(&x, &(t.get)(&format!("{b}.norm2.weight")), n, dim, 1e-6);
        let w1 = (t.get)(&format!("{b}.mlp.w1.weight"));
        let w2 = (t.get)(&format!("{b}.mlp.w2.weight"));
        let m = glu_mlp(&Linear { w: &w1, b: None, rows: 2 * t.inter, cols: dim }, &Linear { w: &w2, b: None, rows: dim, cols: t.inter }, &xn, n, t.inter);
        x.iter_mut().zip(&m).for_each(|(a, b)| *a += b);
    }
    rms_norm(&x, &(t.get)("norm.weight"), n, dim, 1e-6)
}

pub fn aligner(w1: &Linear, w2: &Linear, x: &[f32], channels: usize, n_h: usize, n_w: usize, ratio: usize) -> Vec<f32> {
    let cells = n_h.div_ceil(ratio) * n_w.div_ceil(ratio);
    let unfolded = aligner_input(x, channels, n_h, n_w, ratio);
    let mut mid = linear(w1, &unfolded, cells);
    for v in &mut mid {
        *v = gelu(*v);
    }
    linear(w2, &mid, cells)
}
