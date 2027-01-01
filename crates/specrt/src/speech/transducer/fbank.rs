use super::graph::Front;
use realfft::{RealFftPlanner, RealToComplex};
use std::f64::consts::PI;
use std::sync::Arc;

struct Band {
    first: usize,
    weights: Vec<f32>,
}

pub struct Fbank {
    front: Front,
    window: Vec<f32>,
    bands: Vec<Band>,
    fft: Arc<dyn RealToComplex<f32>>,
}

fn mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

impl Fbank {
    pub fn new(front: &Front) -> Fbank {
        let window = (0..front.length).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / (front.length - 1) as f64).cos()).powf(front.window_power) as f32).collect();
        let (lo, hi) = (mel(front.fmin), mel(front.fmax));
        let step = (hi - lo) / (front.bins + 1) as f64;
        let bands = (0..front.bins)
            .map(|b| {
                let (left, centre, right) = (lo + b as f64 * step, lo + (b + 1) as f64 * step, lo + (b + 2) as f64 * step);
                let inside: Vec<(usize, f32)> = (0..front.n_fft / 2)
                    .map(|k| (k, mel(k as f64 * front.rate as f64 / front.n_fft as f64)))
                    .filter(|(_, m)| *m > left && *m < right)
                    .map(|(k, m)| (k, if m <= centre { (m - left) / (centre - left) } else { (right - m) / (right - centre) } as f32))
                    .collect();
                Band { first: inside.first().map_or(0, |b| b.0), weights: inside.into_iter().map(|b| b.1).collect() }
            })
            .collect();
        Fbank { front: front.clone(), window, bands, fft: RealFftPlanner::new().plan_fft_forward(front.n_fft) }
    }

    pub fn frames(&self, pcm: &[f32]) -> usize {
        (pcm.len() + self.front.hop / 2) / self.front.hop
    }

    pub fn run(&self, pcm: &[f32]) -> Vec<f32> {
        let f = &self.front;
        let n = pcm.len() as isize;
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut out = Vec::with_capacity(self.frames(pcm) * f.bins);
        for i in 0..self.frames(pcm) {
            let start = (i * f.hop + f.hop / 2) as isize - (f.length / 2) as isize;
            input.fill(0.0);
            for (j, v) in input[..f.length].iter_mut().enumerate() {
                let mut at = start + j as isize;
                while at < 0 || at >= n {
                    at = if at < 0 { -at - 1 } else { 2 * n - 1 - at };
                }
                *v = pcm[at as usize];
            }
            let frame = &mut input[..f.length];
            let mean = frame.iter().sum::<f32>() / f.length as f32;
            frame.iter_mut().for_each(|v| *v -= mean);
            for j in (1..f.length).rev() {
                frame[j] -= f.preemphasis * frame[j - 1];
            }
            frame[0] -= f.preemphasis * frame[0];
            frame.iter_mut().zip(&self.window).for_each(|(v, w)| *v *= w);
            self.fft.process(&mut input, &mut spectrum).expect("the FFT buffers come from its own plan");
            out.extend(self.bands.iter().map(|b| {
                let e: f32 = b.weights.iter().zip(&spectrum[b.first..]).map(|(w, c)| w * c.norm_sqr()).sum();
                e.max(f32::EPSILON).ln()
            }));
        }
        out
    }
}
