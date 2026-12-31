#[path = "max_abs.rs"]
mod diff;

pub use diff::max_abs;
use specrt::runtime::{Layout, Runtime};
use specrt::spec::Spec;
use std::path::{Path, PathBuf};

const FLIPS: usize = 4;
const NOISE_FACTOR: f32 = 2.0;

pub fn drift(want: &[f32], got: &[f32], vocab: usize) -> Vec<f32> {
    want.chunks(vocab).zip(got.chunks(vocab)).map(|(w, g)| max_abs(w, g)).collect()
}

pub fn regret(logits: &[f32], vocab: usize, first: usize, tokens: &[u32]) -> Vec<f32> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let row = &logits[(first + i) * vocab..(first + i + 1) * vocab];
            row.iter().fold(f32::MIN, |m, &x| m.max(x)) - row[t as usize]
        })
        .collect()
}

pub fn beyond(values: &[f32], floor: f32, noise: &[f32]) -> Vec<(usize, f32)> {
    values.iter().enumerate().filter(|(i, v)| v.is_nan() || **v > floor.max(NOISE_FACTOR * noise.get(*i).copied().unwrap_or(0.0))).map(|(i, &v)| (i, v)).collect()
}

fn logits(s: &Spec, lay: Layout, seqs: &[Vec<u32>]) -> Vec<Vec<f32>> {
    let mut rt = Runtime::load_layout(s, lay).unwrap_or_else(|e| panic!("{}: {e:#}", s.name));
    seqs.iter()
        .map(|q| {
            rt.acquire_state(0).unwrap();
            let l = rt.prompt_logits(q).unwrap();
            rt.release_state(0);
            l
        })
        .collect()
}

fn flip_embeddings(bytes: &mut [u8], nth: usize) -> usize {
    use safetensors::tensor::{Dtype, SafeTensors};
    let base = bytes.as_ptr() as usize;
    let found: Vec<(usize, usize, usize, Dtype)> = SafeTensors::deserialize(bytes)
        .unwrap()
        .tensors()
        .iter()
        .filter(|(name, _)| name == "embed.weight" || name.ends_with("embed_tokens.weight"))
        .map(|(_, t)| (t.data().as_ptr() as usize - base, t.shape()[0], t.shape()[1], t.dtype()))
        .collect();
    for &(at, rows, cols, dtype) in &found {
        let (size, low) = match dtype {
            Dtype::F32 => (4, 2),
            Dtype::BF16 | Dtype::F16 => (2, 0),
            other => panic!("embeddings of dtype {other:?}"),
        };
        for row in 0..rows {
            let element = |c: usize| at + (row * cols + c) * size;
            let magnitude = |c: usize| {
                let b = &bytes[element(c)..element(c) + size];
                let top = u16::from_le_bytes([b[size - 2], b[size - 1]]);
                top & 0x7fff
            };
            let mut order: Vec<usize> = (0..cols).filter(|&c| magnitude(c) != 0).collect();
            order.sort_by_key(|&c| (magnitude(c), c));
            bytes[element(order[nth % order.len()]) + low] ^= 1;
        }
    }
    found.len()
}

fn flipped_copy(dir: &Path, nth: usize) -> PathBuf {
    let out = std::env::temp_dir().join(format!("specrt-flip{nth}-{}-{}-{:?}", dir.file_name().unwrap().to_string_lossy(), std::process::id(), std::thread::current().id()));
    std::fs::create_dir_all(&out).unwrap();
    let mut flipped = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let mut bytes = std::fs::read(&path).unwrap();
        if path.extension().is_some_and(|e| e == "safetensors") {
            flipped += flip_embeddings(&mut bytes, nth);
        }
        std::fs::write(out.join(path.file_name().unwrap()), bytes).unwrap();
    }
    assert!(flipped > 0, "{}: no embedding tensor to perturb", dir.display());
    out
}

pub fn argmax(row: &[f32]) -> u32 {
    (0..row.len()).fold(0, |b, i| if row[i] > row[b] { i } else { b }) as u32
}

fn scale(rows: &[f32]) -> f32 {
    rows.iter().fold(1.0f32, |m, x| m.max(x.abs()))
}

pub fn assert_streams(what: &str, spec: &Spec, lay: Layout, prompts: &[Vec<u32>], want: &[Vec<u32>], got: &[Vec<u32>], rel: f32) {
    let mut split = Vec::new();
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.len(), w.len(), "{what}: stream {i} has another length");
        if let Some(at) = g.iter().zip(w).position(|(a, b)| a != b) {
            eprintln!("  {what}: stream {i}: first difference at token {at} of {}", w.len());
            split.push((i, at));
        }
    }
    if split.is_empty() {
        return;
    }
    let seqs = split.iter().map(|&(i, _)| prompts[i].iter().chain(&got[i][..got[i].len() - 1]).copied().collect()).collect();
    let mut teacher = Teacher::new(spec, lay, seqs);
    let mut wrong = Vec::new();
    for (seq, &(i, at)) in split.iter().enumerate() {
        let first = prompts[i].len() - 1 + at;
        let floor = rel * scale(&teacher.logits[seq]);
        let regrets = regret(&teacher.logits[seq], spec.dims.vocab, first, &got[i][at..]);
        wrong.extend(teacher.judge(seq, &regrets, first, floor).into_iter().map(|(t, r, n)| (i, at + t, r, n)));
    }
    assert!(wrong.is_empty(), "{what}: {} tokens fall further below tp1's best than one bit of rounding explains (stream, token, regret, noise): {:?}", wrong.len(), &wrong[..wrong.len().min(8)]);
}

pub struct Teacher<'a> {
    spec: &'a Spec,
    lay: Layout,
    seqs: Vec<Vec<u32>>,
    pub logits: Vec<Vec<f32>>,
    noise: Option<Vec<Vec<f32>>>,
}

impl<'a> Teacher<'a> {
    pub fn new(spec: &'a Spec, lay: Layout, seqs: Vec<Vec<u32>>) -> Teacher<'a> {
        let logits = logits(spec, lay, &seqs);
        Teacher { spec, lay, seqs, logits, noise: None }
    }

    fn noise(&mut self) -> &[Vec<f32>] {
        let (spec, lay, seqs, base) = (self.spec, self.lay, &self.seqs, &self.logits);
        self.noise.get_or_insert_with(|| {
            let v = spec.dims.vocab;
            let mut noise: Vec<Vec<f32>> = base.iter().map(|l| vec![0.0; l.len() / v]).collect();
            for nth in 0..FLIPS {
                let dir = flipped_copy(Path::new(&spec.repo), nth);
                let mut s = spec.clone();
                s.repo = dir.display().to_string();
                for ((worst, want), got) in noise.iter_mut().zip(base).zip(logits(&s, lay, seqs)) {
                    for (w, d) in worst.iter_mut().zip(drift(want, &got, v)) {
                        *w = w.max(d);
                    }
                }
                std::fs::remove_dir_all(dir).unwrap();
            }
            noise
        })
    }

    pub fn assert_rows(&mut self, what: &str, got: &[f32], rel: f32) {
        let v = self.spec.dims.vocab;
        let floor = rel * scale(&self.logits[0]);
        let moved = drift(&self.logits[0], got, v);
        let picks: Vec<u32> = got.chunks(v).map(argmax).collect();
        let lost = regret(&self.logits[0], v, 0, &picks);
        for (kind, values) in [("logits drift", moved), ("top-1 regret", lost)] {
            let wrong = self.judge(0, &values, 0, floor);
            assert!(wrong.is_empty(), "{what}: {kind} beyond {floor:.3e} and beyond one bit of rounding in {} rows (row, value, noise): {:?}", wrong.len(), &wrong[..wrong.len().min(8)]);
        }
    }

    pub fn judge(&mut self, seq: usize, values: &[f32], first: usize, floor: f32) -> Vec<(usize, f32, f32)> {
        if beyond(values, floor, &[]).is_empty() {
            return Vec::new();
        }
        let noise = self.noise()[seq][first..].to_vec();
        beyond(values, floor, &noise).into_iter().map(|(i, v)| (i, v, noise[i])).collect()
    }
}
