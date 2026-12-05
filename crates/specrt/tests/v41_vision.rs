use specrt::runtime::Runtime;
use specrt::sched::MediaInput;
use specrt::spec::Spec;
use specrt::vision::{Patches, Processed};
use std::path::{Path, PathBuf};

const NAME: &str = "tiny-deepseek-v41";

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(NAME)
}

fn ref_dir() -> PathBuf {
    PathBuf::from(std::env::var_os("SPECRT_REF_DIR").expect("SPECRT_REF_DIR holds the output of scripts/tiny_deepseek_v41.py"))
}

fn floats(name: &str) -> Vec<f32> {
    std::fs::read(ref_dir().join(name)).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn spec() -> Spec {
    let mut spec = Spec::from_hf_config_serving(&std::fs::read_to_string(fixture().join("config.json")).unwrap()).unwrap();
    spec.name = NAME.into();
    spec.repo = fixture().display().to_string();
    spec
}

fn log_softmax(row: &[f32]) -> Vec<f64> {
    let max = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let sum: f64 = row.iter().map(|&v| (v as f64 - max).exp()).sum();
    row.iter().map(|&v| v as f64 - max - sum.ln()).collect()
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_deepseek_v41.py output in SPECRT_REF_DIR"]
fn the_tiny_image_matches_torch_embeddings_and_logits_on_every_row() {
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(ref_dir().join(format!("{NAME}.image.json"))).unwrap()).unwrap();
    let ids: Vec<u32> = meta["tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let grid: Vec<usize> = meta["grid"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let vocab = meta["vocab"].as_u64().unwrap() as usize;
    assert!(meta["image_effect"].as_f64().unwrap() > 0.5, "the reference image must move the logits");

    let mut rt = Runtime::load_batched(&spec(), 256, 1).unwrap();
    assert!(rt.has_vision());
    let media = vec![MediaInput { processed: Processed::Image(Patches { grid: [grid[0], grid[1], grid[2]], data: floats(&format!("{NAME}.image.patches.bin")), layout: [0, 0] }), hash: [7; 32] }];
    let plan = rt.plan_media(&ids, &media).unwrap();
    let want = floats(&format!("{NAME}.image.embeds.bin"));
    assert_eq!(plan.embeds.len(), want.len());
    let num: f64 = plan.embeds.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let den: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
    let rel = (num / den).sqrt();
    eprintln!("image embeddings relative L2 {rel:e}");
    assert!(rel < 0.01, "embeddings differ by {rel}");

    rt.set_media(0, Some(&plan)).unwrap();
    let ours = rt.prompt_logits(&ids).unwrap();
    let theirs = floats(&format!("{NAME}.image.ref.bin"));
    let mut worst = 0f64;
    for r in 0..ids.len() {
        let (a, b) = (log_softmax(&ours[r * vocab..(r + 1) * vocab]), log_softmax(&theirs[r * vocab..(r + 1) * vocab]));
        let kl: f64 = b.iter().zip(&a).map(|(q, p)| q.exp() * (q - p)).sum();
        worst = worst.max(kl);
    }
    eprintln!("worst logits KL over every row, image tokens included {worst:e}");
    assert!(worst < 1e-3, "logits KL {worst}");
}
