use specrt::family::Registry as Families;
use specrt::runtime::Runtime;
use specrt::spec::Spec;
use specrt::weights::Checkpoint;
use std::path::{Path, PathBuf};

const REAL: &str = "tiny-deepseek-v41-ue8m0";

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(REAL)
}

fn spec() -> Spec {
    let config = std::fs::read_to_string(fixture().join("config.json")).unwrap();
    let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &config).unwrap_or_else(|e| panic!("{e:#}"));
    spec.name = REAL.into();
    spec.repo = fixture().display().to_string();
    spec
}

fn reference() -> (Vec<u32>, Vec<u32>, usize, Vec<f32>) {
    let dir = std::env::var_os("SPECRT_REF_DIR").map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("out"));
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{REAL}.ref.json"))).unwrap()).unwrap();
    let ids = |k: &str| -> Vec<u32> { meta[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect() };
    let bytes = std::fs::read(dir.join(format!("{REAL}.ref.bin"))).unwrap();
    let logits = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    (ids("tokens"), ids("greedy"), meta["vocab"].as_u64().unwrap() as usize, logits)
}

fn checkpoint(spec: &Spec) -> Checkpoint {
    Checkpoint::open(&fixture()).unwrap().renamed(&spec.tensors)
}

#[test]
fn the_real_format_fixture_reads_as_fp8_32x32_mxfp4_experts_and_a_grouped_fp8_table() {
    let mut s = spec();
    assert_eq!(s.moe.as_ref().unwrap().expert_block, Some(specrt::dequant::MXFP4));
    checkpoint(&s).complete_prelude(&mut s, 0).unwrap();
    let p = s.prelude.as_ref().unwrap();
    assert_eq!(p.words["engram_table_dtype"], "fp8g");
    assert_eq!(p.words["engram_table_scale_dtype"], "e8m0");
    assert_eq!(p.params["engram_table_group"], 8.0);
}

#[test]
fn a_hosted_engram_table_is_not_uploaded_and_only_gathered_rows_are_read() {
    let mut s = spec();
    let ck = checkpoint(&s);
    ck.complete_prelude(&mut s, 0).unwrap();
    assert!(ck.host_prelude_tables(&s, 2, 2).unwrap().is_empty(), "a table under min_bytes stays on the device");
    let on_device: Vec<String> = ck.stored_prelude(&s, 2, 2).unwrap().into_iter().map(|(w, _)| w).collect();
    assert!(on_device.contains(&"table.weight".to_string()) && on_device.contains(&"table.scale".to_string()));
    for h in s.prelude.as_mut().unwrap().host.values_mut() {
        h.min_bytes = 0;
    }
    assert!(ck.hosts_prelude(&s, 0));
    let tables = ck.host_prelude_tables(&s, 2, 2).unwrap();
    let kept: Vec<String> = ck.stored_prelude(&s, 2, 2).unwrap().into_iter().map(|(w, _)| w).collect();
    assert!(!kept.iter().any(|w| w.starts_with("table.")), "{kept:?}");
    let weight = tables.iter().find(|t| t.weight == "table.weight").unwrap();
    assert_eq!((weight.row_bytes, weight.rows), (16, 630));
    let scale = tables.iter().find(|t| t.weight == "table.scale").unwrap();
    assert_eq!((scale.row_bytes, scale.rows), (2, 630));
    let whole = ck.view(&weight.name).unwrap().data.to_vec();
    let mut got = Vec::new();
    ck.host_rows(weight, &[5, 629, 0, 5], &mut got).unwrap();
    assert_eq!(got.len(), 4 * 16, "only the gathered rows are copied");
    assert_eq!(&got[..16], &whole[5 * 16..6 * 16]);
    assert_eq!(&got[16..32], &whole[629 * 16..630 * 16]);
    assert_eq!(&got[48..], &whole[5 * 16..6 * 16]);
}

#[test]
fn a_hosted_engram_table_is_not_in_the_weight_plan() {
    let mut s = spec();
    let ck = checkpoint(&s);
    ck.complete_prelude(&mut s, 0).unwrap();
    let names = |s: &Spec| specrt::runtime::planned_weight_names(&ck, s);
    assert!(names(&s).iter().any(|n| n.ends_with("engram.table.weight")));
    for h in s.prelude.as_mut().unwrap().host.values_mut() {
        h.min_bytes = 0;
    }
    let hosted = names(&s);
    assert!(!hosted.iter().any(|n| n.ends_with("engram.table.weight") || n.ends_with("engram.table.scale")), "{hosted:?}");
    assert!(hosted.iter().any(|n| n.ends_with("engram.kv_proj.weight")));
}

#[test]
fn the_loader_quantiser_agrees_with_the_generator_on_raw_expert_weights() {
    let plain = Checkpoint::open(&fixture().with_file_name("tiny-deepseek-v41")).unwrap();
    let real = Checkpoint::open(&fixture()).unwrap();
    let name = "layers.0.ffn.experts.0.w1";
    let bf = plain.bf16(&format!("{name}.weight"), &[128, 256]).unwrap().to_vec();
    let (packed, scales) = specrt::weights::quantize_block_e2m1(&bf, 256, 32);
    let stored = real.view(&format!("{name}.weight")).unwrap();
    let stored_scale = real.view(&format!("{name}.scale")).unwrap();
    let diff_packed = packed.iter().zip(stored.data).filter(|(a, b)| a != b).count();
    let diff_scale = scales.iter().zip(stored_scale.data).filter(|(a, b)| a != b).count();
    assert_eq!((diff_packed, diff_scale), (0, 0), "of {} bytes and {} scales", packed.len(), scales.len());
}

fn run(spec: &Spec) -> (f32, Vec<u32>) {
    let (tokens, greedy, vocab, want) = reference();
    let mut rt = Runtime::load_batched(spec, 256, 1).unwrap();
    let ours = rt.prompt_logits(&tokens).unwrap();
    assert_eq!(ours.len(), want.len());
    let max_abs = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let top = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let misses: Vec<usize> = (0..tokens.len()).filter(|r| top(&ours[r * vocab..(r + 1) * vocab]) != top(&want[r * vocab..(r + 1) * vocab])).collect();
    eprintln!("prefill max_abs {max_abs}, argmax misses {misses:?}");
    assert!(misses.is_empty(), "argmax rows {misses:?}");
    let got = if spec.prelude.as_ref().is_some_and(|p| p.host.values().any(|h| h.min_bytes == 0)) {
        let mut seq = tokens.clone();
        for _ in 0..greedy.len() {
            let logits = rt.prompt_logits(&seq).unwrap();
            seq.push(top(&logits[logits.len() - vocab..]) as u32);
        }
        seq[tokens.len()..].to_vec()
    } else {
        rt.generate_batch(std::slice::from_ref(&tokens), greedy.len()).unwrap().tokens[0].clone()
    };
    assert_eq!(got.len(), greedy.len());
    (max_abs, got)
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_deepseek_v41.py real output in SPECRT_REF_DIR"]
fn the_real_format_model_matches_the_reference_from_the_dequantised_weights() {
    let (max_abs, greedy) = run(&spec());
    eprintln!("{REAL} prefill max_abs {max_abs} greedy {}", greedy.len());
    assert!(max_abs < 5e-2, "max abs diff {max_abs}");
    assert_eq!(greedy, reference().1, "decode greedy");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_deepseek_v41.py real output in SPECRT_REF_DIR"]
fn a_hosted_engram_table_gives_the_same_logits() {
    let mut s = spec();
    for h in s.prelude.as_mut().unwrap().host.values_mut() {
        h.min_bytes = 0;
    }
    s.runtime.offload.vram_budget = u64::MAX / 4;
    let mut ck_spec = s.clone();
    let ck = checkpoint(&s);
    ck.complete_prelude(&mut ck_spec, 0).unwrap();
    assert!(ck.hosts_prelude(&ck_spec, 0));
    let (max_abs, greedy) = run(&s);
    eprintln!("{REAL} hosted prefill max_abs {max_abs}");
    assert!(max_abs < 5e-2, "max abs diff {max_abs}");
    assert_eq!(greedy, reference().1, "decode greedy");
}

#[test]
#[ignore = "needs a CUDA GPU and scripts/tiny_deepseek_v41.py real output in SPECRT_REF_DIR"]
fn a_wrong_scale_grid_misses_the_reference() {
    let dir = std::env::temp_dir().join(format!("v41-wrong-grid-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["config.json", "tokenizer.json"] {
        std::fs::copy(fixture().join(f), dir.join(f)).unwrap();
    }
    let bytes = std::fs::read(fixture().join("model.safetensors")).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let mut data = bytes.clone();
    for (name, info) in header.as_object().unwrap() {
        if name.ends_with("wq_a.scale") || name.ends_with("w1.scale") || name.ends_with("embed.scale") {
            let (from, to) = (info["data_offsets"][0].as_u64().unwrap() as usize, info["data_offsets"][1].as_u64().unwrap() as usize);
            let at = 8 + n;
            data[at + from..at + to].iter_mut().for_each(|b| *b = b.saturating_add(2));
        }
    }
    std::fs::write(dir.join("model.safetensors"), data).unwrap();
    let mut s = spec();
    s.repo = dir.display().to_string();
    let (tokens, _, _, want) = reference();
    let mut rt = Runtime::load_batched(&s, 256, 1).unwrap();
    let ours = rt.prompt_logits(&tokens).unwrap();
    let max_abs = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("{REAL} wrong grid max_abs {max_abs}");
    std::fs::remove_dir_all(&dir).ok();
    assert!(max_abs > 0.5, "a scale grid shifted by 4x still reads {max_abs} from the reference");
}
