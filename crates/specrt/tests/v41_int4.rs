use specrt::family::Registry as Families;
use specrt::spec::Spec;
use specrt::weights::Checkpoint;
use std::path::{Path, PathBuf};

const REAL: &str = "tiny-deepseek-v41-ue8m0";
const INT4: &str = "tiny-deepseek-v41-int4s32";

fn generated() -> &'static Path {
    static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("specrt-v41-int4s32-{}", std::process::id()));
        let python = std::env::var("SPECRT_PYTHON").unwrap_or_else(|_| format!("{}/.venv-vllm/bin/python", std::env::var("HOME").unwrap()));
        let status = std::process::Command::new(python)
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/tiny_deepseek_v41.py"))
            .arg(dir.join("ref"))
            .arg("real")
            .env("V41_ENGRAM_FORMAT", "int4_fp16s32")
            .env("V41_QUANT_ONLY", "table,blocks")
            .env("V41_FIXTURES", dir.join("fixtures"))
            .status()
            .unwrap();
        assert!(status.success());
        dir
    })
}

fn fixture(name: &str) -> PathBuf {
    if name == INT4 {
        return generated().join("fixtures").join(name);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

fn spec_of(name: &str) -> Spec {
    let config = std::fs::read_to_string(fixture(name).join("config.json")).unwrap();
    let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &config).unwrap_or_else(|e| panic!("{e:#}"));
    spec.name = name.into();
    spec.repo = fixture(name).display().to_string();
    spec
}

fn checkpoint(spec: &Spec) -> Checkpoint {
    Checkpoint::open(&fixture(&spec.name)).unwrap().renamed(&spec.tensors)
}

fn reference(name: &str) -> (Vec<u32>, Vec<u32>, usize, Vec<f32>) {
    let dir = if name == INT4 { generated().join("ref") } else { std::env::var_os("SPECRT_REF_DIR").map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("out")) };
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{name}.ref.json"))).unwrap()).unwrap();
    let ids = |k: &str| -> Vec<u32> { meta[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect() };
    let bytes = std::fs::read(dir.join(format!("{name}.ref.bin"))).unwrap();
    let logits = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    (ids("tokens"), ids("greedy"), meta["vocab"].as_u64().unwrap() as usize, logits)
}

fn run(name: &str, spec: &Spec) -> (f32, Vec<u32>) {
    let (tokens, greedy, vocab, want) = reference(name);
    let mut rt = specrt::runtime::Runtime::load_batched(spec, 256, 1).unwrap();
    let ours = rt.prompt_logits(&tokens).unwrap();
    assert_eq!(ours.len(), want.len());
    let max_abs = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let top = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let misses: Vec<usize> = (0..tokens.len()).filter(|r| top(&ours[r * vocab..(r + 1) * vocab]) != top(&want[r * vocab..(r + 1) * vocab])).collect();
    eprintln!("{name} prefill max_abs {max_abs}, argmax misses {misses:?}");
    assert!(misses.is_empty(), "argmax rows {misses:?}");
    let mut seq = tokens.clone();
    for _ in 0..greedy.len() {
        let logits = rt.prompt_logits(&seq).unwrap();
        seq.push(top(&logits[logits.len() - vocab..]) as u32);
    }
    (max_abs, seq[tokens.len()..].to_vec())
}

#[test]
fn the_pack_format_marks_the_table_int4_with_f16_scales_and_the_group_is_read_from_the_scale_shape() {
    let mut s = spec_of(INT4);
    let ck = checkpoint(&s);
    ck.complete_prelude(&mut s, 0).unwrap();
    let p = s.prelude.as_ref().unwrap();
    assert_eq!(p.words["engram_table_dtype"], "int4s16");
    assert_eq!(p.words["engram_table_scale_dtype"], "f16");
    let head_dim = p.params["engram_head_dim"] as usize;
    let scale_cols = p.params["engram_table_scale_cols"] as usize;
    assert_eq!(p.params["engram_table_group"], (head_dim / scale_cols) as f64, "one f16 scale per group of int4 values");
    assert!(ck.host_prelude_tables(&s, 2, 2).is_ok(), "the hosted row sizes follow the stored bytes");
    assert_eq!(p.params["engram_packed"], 1.0, "the gather runs the int4 prim");
}

#[test]
fn a_hosted_int4_table_reads_one_packed_row_and_its_f16_scales() {
    let mut s = spec_of(INT4);
    let ck = checkpoint(&s);
    ck.complete_prelude(&mut s, 0).unwrap();
    for h in s.prelude.as_mut().unwrap().host.values_mut() {
        h.min_bytes = 0;
    }
    let tables = ck.host_prelude_tables(&s, 2, 2).unwrap_or_else(|e| panic!("{e:#}"));
    let head_dim = s.prelude.as_ref().unwrap().params["engram_head_dim"] as usize;
    let weight = tables.iter().find(|t| t.weight == "table.weight").unwrap();
    let scale = tables.iter().find(|t| t.weight == "table.scale").unwrap();
    let scale_cols = s.prelude.as_ref().unwrap().params["engram_table_scale_cols"] as usize;
    assert_eq!(scale.row_bytes, scale_cols * 2, "a packed row carries one f16 scale per group");
    assert_eq!(weight.row_bytes, head_dim / 2, "a row holds {head_dim} int4 values in {} bytes", head_dim / 2);
    let whole = ck.view(&weight.name).unwrap().data.to_vec();
    let scales_all = ck.view(&scale.name).unwrap().data.to_vec();
    let mut got = Vec::new();
    ck.host_rows(weight, &[5, 0], &mut got).unwrap();
    assert_eq!(&got[..weight.row_bytes], &whole[5 * weight.row_bytes..6 * weight.row_bytes]);
    let format = specrt::dequant::BlockFormat { elem: specrt::dequant::Elem::Int4, scale: specrt::dequant::ScaleKind::F16, group: head_dim / scale_cols };
    let mut out = Vec::new();
    format.decode(&whole[5 * weight.row_bytes..6 * weight.row_bytes], &scales_all[5 * scale.row_bytes..6 * scale.row_bytes], &mut out).unwrap();
    assert_eq!(out.len(), head_dim);
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn the_planner_keeps_the_int4_table_at_its_stored_bytes() {
    let mut s = spec_of(INT4);
    let ck = checkpoint(&s);
    ck.complete_prelude(&mut s, 0).unwrap();
    let names = specrt::runtime::planned_weight_names(&ck, &s);
    assert!(names.iter().any(|n| n.ends_with("engram.table.weight")), "{names:?}");
    for h in s.prelude.as_mut().unwrap().host.values_mut() {
        h.min_bytes = 0;
    }
    let hosted: u64 = ck.host_prelude_tables(&s, 2, 2).unwrap_or_else(|e| panic!("{e:#}")).into_iter().map(|t| t.rows as u64 * t.row_bytes as u64).sum();
    let rows: u64 = s.prelude.as_ref().unwrap().lists["engram_table_rows"][0][0] as u64;
    let head_dim = s.prelude.as_ref().unwrap().params["engram_head_dim"] as u64;
    let scale_cols = s.prelude.as_ref().unwrap().params["engram_table_scale_cols"] as u64;
    let group = s.prelude.as_ref().unwrap().params["engram_table_group"] as u64;
    assert_eq!(group, head_dim / scale_cols, "one f16 scale per group of int4 values");
    assert_eq!(hosted, rows * (head_dim / 2 + scale_cols * 2), "the pack holds codes at four bits and one f16 scale per group");
    assert_eq!(s.prelude.as_ref().unwrap().host["table.scale"].row, "engram_table_scale_cols", "the hosted scale row follows the scale tensor");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_deepseek_v41.py int4 output in SPECRT_REF_DIR"]
fn the_int4_table_gives_the_same_logits_as_the_format_it_stands_in_for() {
    let s = spec_of(INT4);
    let (max_abs, greedy) = run(INT4, &s);
    eprintln!("{INT4} prefill max_abs {max_abs}");
    assert!(max_abs < 5e-2, "max abs diff {max_abs}");
    let (_, fp8) = run(REAL, &spec_of(REAL));
    assert_eq!(greedy, fp8, "decode greedy");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_deepseek_v41.py int4 output in SPECRT_REF_DIR"]
fn a_hosted_int4_table_gives_the_same_logits() {
    let mut s = spec_of(INT4);
    for h in s.prelude.as_mut().unwrap().host.values_mut() {
        h.min_bytes = 0;
    }
    s.runtime.offload.vram_budget = u64::MAX / 4;
    let (max_abs, greedy) = run(INT4, &s);
    eprintln!("{INT4} hosted prefill max_abs {max_abs}");
    assert!(max_abs < 5e-2, "max abs diff {max_abs}");
    assert_eq!(greedy, reference(INT4).1, "decode greedy");
}
