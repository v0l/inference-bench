use specrt::vision_padded::{SpanSlot, image_span};
use specrt::vision_padded_host::{Linear, Tower, aligner, tower};
use specrt::weights::{Checkpoint, bf16_to_f32};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn floats(name: &str) -> Vec<f32> {
    std::fs::read(root().join("v41_vision/tiny").join(name)).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn the_fixture_image_goes_through_tower_aligner_and_span_like_torch() {
    let ck = Checkpoint::open(&root().join("tiny-deepseek-v41")).unwrap();
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root().join("v41_vision/tiny/tiny-deepseek-v41.image.json")).unwrap()).unwrap();
    let grid: Vec<usize> = meta["grid"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let (n_h, n_w) = (grid[1], grid[2]);
    let get = |name: &str| -> Vec<f32> {
        let key = format!("vision.{name}");
        let shape = ck.shape_of(&key).unwrap();
        ck.bf16(&key, &shape).unwrap().iter().map(|&v| bf16_to_f32(v)).collect()
    };
    let t = Tower { dim: 64, heads: 4, inter: 96, layers: 2, theta: 10000.0, get: &get };
    let patches = floats("tiny-deepseek-v41.image.patches.bin");
    let features = tower(&t, &patches, 3 * 14 * 14, n_h, n_w);
    let hidden = 256;
    let al = |name: &str| -> Vec<f32> {
        let shape = ck.shape_of(name).unwrap();
        ck.bf16(name, &shape).unwrap().iter().map(|&v| bf16_to_f32(v)).collect()
    };
    let (w1, b1, w2, b2) = (al("aligner.w1.weight"), al("aligner.w1.bias"), al("aligner.w2.weight"), al("aligner.w2.bias"));
    let rows = aligner(&Linear { w: &w1, b: Some(&b1), rows: hidden, cols: 64 * 9 }, &Linear { w: &w2, b: Some(&b2), rows: hidden, cols: hidden }, &features, 64, n_h, n_w, 3);
    let want_rows = floats("tiny-deepseek-v41.image.rows.bin");
    let err = worst(&rows, &want_rows);
    eprintln!("aligner rows against torch: max abs {err:e}");
    assert!(err < 2e-4, "{err}");

    let (start, end, newline) = (al("image_start"), al("image_end"), al("image_newline"));
    let (lh, lw) = (n_h.div_ceil(3), n_w.div_ceil(3));
    let span = image_span(lh, lw);
    let mut embeds = Vec::new();
    for slot in &span {
        match slot {
            SpanSlot::Start => embeds.extend_from_slice(&start),
            SpanSlot::Row(i) => embeds.extend_from_slice(&rows[i * hidden..(i + 1) * hidden]),
            SpanSlot::Newline => embeds.extend_from_slice(&newline),
            SpanSlot::End => embeds.extend_from_slice(&end),
        }
    }
    let want = floats("tiny-deepseek-v41.image.embeds.bin");
    assert_eq!(embeds.len(), want.len());
    assert!(worst(&embeds, &want) < 2e-4);
    assert_eq!(span.len(), want.len() / hidden);
}
