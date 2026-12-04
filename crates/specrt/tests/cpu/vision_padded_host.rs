use serde_json::Value;
use specrt::vision_padded_host::*;
use std::path::{Path, PathBuf};

fn prims() -> Value {
    let path: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v41_vision/prims.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn f(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

fn u(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn rms_norm_matches_torch() {
    let c = &prims()["rms"];
    let out = rms_norm(&f(&c["x"]), &f(&c["w"]), u(&c["rows"]), u(&c["width"]), c["eps"].as_f64().unwrap() as f32);
    assert!(worst(&out, &f(&c["out"])) < 1e-6);
}

#[test]
fn split_half_2d_rope_matches_torch() {
    let c = &prims()["rope"];
    let out = rope_split_half_2d(&f(&c["x"]), u(&c["n_h"]), u(&c["n_w"]), u(&c["heads"]), u(&c["head_dim"]), c["theta"].as_f64().unwrap() as f32);
    assert!(worst(&out, &f(&c["out"])) < 2e-6);
}

#[test]
fn gated_silu_mlp_matches_torch() {
    let c = &prims()["mlp"];
    let (dim, inter) = (u(&c["dim"]), u(&c["inter"]));
    let (w1, w2) = (f(&c["w1"]), f(&c["w2"]));
    let out = glu_mlp(&Linear { w: &w1, b: None, rows: 2 * inter, cols: dim }, &Linear { w: &w2, b: None, rows: dim, cols: inter }, &f(&c["x"]), u(&c["rows"]), inter);
    assert!(worst(&out, &f(&c["out"])) < 2e-6);
}

#[test]
fn aligner_unfold_gelu_matches_torch() {
    let c = &prims()["aligner"];
    let (ch, d) = (u(&c["channels"]), u(&c["out_dim"]));
    let ratio = u(&c["ratio"]);
    let (w1, b1, w2, b2) = (f(&c["w1"]), f(&c["b1"]), f(&c["w2"]), f(&c["b2"]));
    let out = aligner(
        &Linear { w: &w1, b: Some(&b1), rows: d, cols: ch * ratio * ratio },
        &Linear { w: &w2, b: Some(&b2), rows: d, cols: d },
        &f(&c["x"]),
        ch,
        u(&c["n_h"]),
        u(&c["n_w"]),
        ratio,
    );
    assert!(worst(&out, &f(&c["out"])) < 2e-6);
}

#[test]
fn the_whole_tower_matches_torch_with_no_position_table() {
    let c = &prims()["tower"];
    let weights = c["weights"].as_object().unwrap();
    assert!(weights.keys().all(|k| !k.contains("pos")));
    let get = |name: &str| f(&weights[name]);
    let t = Tower { dim: u(&c["dim"]), heads: u(&c["heads"]), inter: u(&c["inter"]), layers: u(&c["layers"]), theta: 10000.0, get: &get };
    let patch_cols = 3 * u(&c["patch"]) * u(&c["patch"]);
    let out = tower(&t, &f(&c["patches"]), patch_cols, u(&c["n_h"]), u(&c["n_w"]));
    let err = worst(&out, &f(&c["out"]));
    eprintln!("tower max abs error against torch {err:e}");
    assert!(err < 5e-5);
}
