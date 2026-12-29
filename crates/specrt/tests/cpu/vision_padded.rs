use specrt::vision_padded::*;
use std::path::{Path, PathBuf};

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v41_vision")
}

fn config() -> PaddedConfig {
    let flash: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/popular/deepseek-ai__DeepSeek-V4.1-Flash/config.json")).unwrap()).unwrap();
    PaddedConfig::from_vision(&serde_json::from_value(flash["vision_config"].clone()).unwrap()).unwrap()
}

fn meta() -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(dir().join("meta.json")).unwrap()).unwrap()
}

fn patches(h: usize, w: usize) -> specrt::vision::Patches {
    specrt::vision::Patches { grid: [1, h, w], data: Vec::new(), layout: [0, 0] }
}

#[test]
fn the_placeholder_expands_to_one_token_per_span_slot() {
    let p = patches(7, 10);
    let n = image_tokens(3, 4);
    let out = expand_padded("a<img>b<img>c", "<img>", "<t>", 3, &[&p, &p]).unwrap();
    assert_eq!(out.matches("<t>").count(), 2 * n);
    assert!(out.starts_with("a<t>") && out.ends_with("<t>c"));
    assert!(expand_padded("a", "<img>", "<t>", 3, &[&p]).is_err());
    assert!(expand_padded("<img><img>", "<img>", "<t>", 3, &[&p]).is_err());
}

#[test]
fn the_plan_gives_each_span_slot_an_embedding_row_in_order() {
    let (a, b) = (patches(6, 6), patches(3, 9));
    let (na, nb) = (image_tokens(2, 2), image_tokens(1, 3));
    let mut ids = vec![5u32, 6];
    ids.extend(std::iter::repeat_n(9u32, na));
    ids.push(7);
    ids.extend(std::iter::repeat_n(9u32, nb));
    let plan = plan_padded(&ids, 9, 3, &[&a, &b], &[[1; 32], [2; 32]]).unwrap();
    assert_eq!(plan.delta, 0);
    let rows: Vec<i32> = plan.positions.iter().map(|p| p[3]).filter(|r| *r >= 0).collect();
    assert_eq!(rows, (0..(na + nb) as i32).collect::<Vec<_>>());
    assert_eq!(plan.positions[0], [0, 0, 0, -1]);
    assert!(plan_padded(&ids[..ids.len() - 1], 9, 3, &[&a, &b], &[[1; 32], [2; 32]]).is_err());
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
        assert_eq!(bad, 0, "{name}: {bad} of {} patch values differ", want.len());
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
