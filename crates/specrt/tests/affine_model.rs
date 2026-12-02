use specrt::engine::Engine;
use specrt::runtime::Sampling;

const AFFINE: &str = "mlx-community/Qwen2.5-0.5B-Instruct-4bit";
const PROMPT: &str = "The capital of France is Paris. The capital of Germany is";
const NEW_TOKENS: usize = 24;
const MEAN_KL: f64 = 1e-3;
const MAX_KL: f64 = 1e-2;

fn reference_dir() -> String {
    std::env::var("MLX_FP16_REFERENCE").unwrap_or_else(|_| "/mnt/data/cargo-target/mlx1377-fp16".into())
}

fn softmax(row: &[f32]) -> Vec<f64> {
    let max = row.iter().copied().fold(f32::MIN, f32::max) as f64;
    let exp: Vec<f64> = row.iter().map(|&v| (v as f64 - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    exp.into_iter().map(|e| e / sum).collect()
}

fn kl(p: &[f32], q: &[f32]) -> f64 {
    softmax(p).iter().zip(softmax(q)).filter(|(a, _)| **a > 0.0).map(|(a, b)| a * (a / b.max(1e-30)).ln()).sum()
}

fn argmax(row: &[f32]) -> usize {
    row.iter().enumerate().fold(0, |best, (i, v)| if *v > row[best] { i } else { best })
}

struct Run {
    tokens: Vec<u32>,
    vocab: usize,
    logits: Vec<f32>,
    text: String,
}

fn run(model: &str) -> Run {
    let mut engine = Engine::load(model, Some(256)).unwrap_or_else(|e| panic!("{model}: {e:#}"));
    let logits = engine.logits(PROMPT).unwrap();
    let reply = engine.generate(PROMPT, NEW_TOKENS, Sampling::GREEDY).unwrap();
    Run { tokens: logits.tokens, vocab: logits.vocab, logits: logits.values, text: reply.text }
}

#[test]
#[ignore = "needs a CUDA GPU, run as ~/.agents/bin/gpu-run 1 --min-free 2000 -- <binary>, and the mlx-community/Qwen2.5-0.5B-Instruct-4bit snapshot plus scripts/mlx_dequant_fp16.py output"]
fn mlx_4bit_checkpoint_matches_its_fp16_dequantisation_in_greedy_text_and_kl() {
    let want = run(&reference_dir());
    let got = run(AFFINE);
    assert_eq!(got.tokens, want.tokens);
    let rows = got.tokens.len();
    let v = got.vocab;
    let kls: Vec<f64> = (0..rows).map(|r| kl(&want.logits[r * v..(r + 1) * v], &got.logits[r * v..(r + 1) * v])).collect();
    let (mean, max) = (kls.iter().sum::<f64>() / rows as f64, kls.iter().copied().fold(0.0, f64::max));
    let top1 = (0..rows).filter(|&r| argmax(&want.logits[r * v..(r + 1) * v]) == argmax(&got.logits[r * v..(r + 1) * v])).count();
    eprintln!("mlx 4 bit against fp16 dequantised: mean KL {mean:.3e} max KL {max:.3e} top1 {top1}/{rows}");
    eprintln!("reference text: {:?}", want.text);
    eprintln!("affine text:    {:?}", got.text);
    assert!(mean <= MEAN_KL && max <= MAX_KL, "mean KL {mean} max KL {max}");
    assert_eq!(top1, rows);
    assert_eq!(got.text, want.text);
}
