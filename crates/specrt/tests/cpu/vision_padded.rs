use specrt::vision_padded::*;
use std::path::{Path, PathBuf};

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v41_vision")
}

fn config() -> PaddedConfig {
    let flash: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/popular/deepseek-ai__DeepSeek-V4.1-Flash/config.json")).unwrap()).unwrap();
    PaddedConfig::from_vision_config(&flash["vision_config"]).unwrap()
}

fn meta() -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(dir().join("meta.json")).unwrap()).unwrap()
}

fn pair(v: &serde_json::Value) -> [usize; 2] {
    [v[0].as_u64().unwrap() as usize, v[1].as_u64().unwrap() as usize]
}

#[test]
fn the_grid_plan_matches_the_reference_processor_for_every_case() {
    let cfg = config();
    for (name, case) in meta().as_object().unwrap() {
        let [h, w] = pair(&case["size"]);
        let grid = plan_grid(&cfg, w, h).unwrap();
        assert_eq!(grid.vit, pair(&case["vit"]), "{name} vit grid");
        assert_eq!(grid.llm, pair(&case["llm"]), "{name} llm grid");
        assert!(image_tokens(grid.llm[0], grid.llm[1]) <= cfg.max_image_tokens, "{name}");
    }
}

#[test]
fn a_huge_extreme_aspect_image_still_fits_the_token_limit() {
    let cfg = config();
    for (w, h) in [(10000, 100), (100, 10000), (4000, 3000), (1, 1), (30000, 30000)] {
        let grid = plan_grid(&cfg, w, h).unwrap();
        assert!(image_tokens(grid.llm[0], grid.llm[1]) <= cfg.max_image_tokens, "{w}x{h} -> {grid:?}");
        assert_eq!(grid.llm, [grid.vit[0].div_ceil(3), grid.vit[1].div_ceil(3)]);
    }
}

#[test]
fn padded_patches_are_bit_identical_to_the_reference_processor() {
    let cfg = config();
    for (name, case) in meta().as_object().unwrap() {
        let png = dir().join(format!("{name}.png"));
        let Ok(bytes) = std::fs::read(&png) else { continue };
        let (patches, grid) = preprocess_padded(&cfg, &bytes).unwrap();
        assert_eq!(grid.vit, pair(&case["vit"]), "{name}");
        let want: Vec<u16> = std::fs::read(dir().join(format!("{name}.bf16"))).unwrap().as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect();
        assert_eq!(patches.data.len(), want.len(), "{name} length");
        let bad = patches.data.iter().zip(&want).filter(|(g, w)| (g.to_bits() >> 16) as u16 != **w).count();
        let first: Vec<String> = patches.data.iter().zip(&want).enumerate().filter(|(_, (g, w))| (g.to_bits() >> 16) as u16 != **w).map(|(i, (g, w))| format!("{}:{}:{} {} vs {}", i / 588, (i % 588) / 196, (i % 196) / 14, g, f32::from_bits((*w as u32) << 16))).take(8).collect();
        assert_eq!(bad, 0, "{name}: {bad} of {} patch values differ, first {first:?}", want.len());
    }
}

#[test]
fn the_span_interleaves_start_rows_newlines_and_end() {
    let span = image_span(2, 3);
    use SpanSlot::*;
    assert_eq!(span, vec![Start, Row(0), Row(1), Row(2), Newline, Row(3), Row(4), Row(5), Newline, End]);
    assert_eq!(span.len(), image_tokens(2, 3));
}

#[test]
fn the_aligner_input_unfolds_three_by_three_blocks_and_zero_pads_the_edge() {
    let (h, w, c) = (4usize, 5usize, 2usize);
    let x: Vec<f32> = (0..h * w * c).map(|i| i as f32 + 1.0).collect();
    let out = aligner_input(&x, c, h, w, 3);
    assert_eq!(out.len(), 2 * 2 * c * 9);
    let at = |y: usize, xx: usize, ch: usize| x[(y * w + xx) * c + ch];
    assert_eq!(out[0], at(0, 0, 0));
    assert_eq!(out[1], at(0, 1, 0));
    assert_eq!(out[3], at(1, 0, 0));
    assert_eq!(out[9], at(0, 0, 1));
    let last = &out[3 * 18..];
    assert_eq!(last[0], at(3, 3, 0));
    assert_eq!(last[1], at(3, 4, 0));
    assert_eq!(last[2], 0.0);
    assert_eq!(last[3], 0.0);
}
