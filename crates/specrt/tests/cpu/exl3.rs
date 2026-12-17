use kir::trellis::{Codebook, Trellis, f16_to_f64};
use safetensors::{Dtype, SafeTensors};
use std::path::Path;

const CASES: [&str; 3] = ["real_mul1_k3", "real_mcg_k3", "synthetic_3inst_k4"];

fn fixture() -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exl3/linears.safetensors")).unwrap()
}

fn u16s(st: &SafeTensors, name: &str) -> (Vec<u16>, Vec<usize>, Dtype) {
    let t = st.tensor(name).unwrap();
    (t.data().chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect(), t.shape().to_vec(), t.dtype())
}

fn f32s(st: &SafeTensors, name: &str) -> Vec<f32> {
    let t = st.tensor(name).unwrap();
    assert_eq!(t.dtype(), Dtype::F32, "{name}");
    t.data().chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

fn halves(st: &SafeTensors, name: &str) -> Vec<f32> {
    u16s(st, name).0.into_iter().map(|h| f16_to_f64(h) as f32).collect()
}

fn fnv(values: &[u16]) -> i64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in values.iter().flat_map(|v| v.to_le_bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h as i64
}

struct Case {
    trellis: Trellis,
    shape: kir::trellis::TrellisShape,
    words: Vec<u16>,
    suh: Vec<f32>,
    svh: Vec<f32>,
}

fn case(st: &SafeTensors, name: &str) -> Case {
    let names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
    let codebook = kir::trellis::MARKERS.iter().find(|(m, _)| names.contains(&format!("{name}.{m}"))).map_or(Codebook::ThreeInst, |(_, c)| *c);
    let (words, shape, dtype) = u16s(st, &format!("{name}.trellis"));
    assert_eq!(dtype, Dtype::I16);
    let (trellis, shape) = Trellis::from_shape(&shape, codebook).unwrap();
    Case { trellis, shape, words, suh: halves(st, &format!("{name}.suh")), svh: halves(st, &format!("{name}.svh")) }
}

#[test]
fn exl3_inner_weights_decode_bit_for_bit_like_the_exllamav3_reconstruct_kernel() {
    let bytes = fixture();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    for name in CASES {
        let c = case(&st, name);
        let inner = c.trellis.inner(&c.words, c.shape);
        let want = st.tensor(&format!("{name}.ref_inner_fnv")).unwrap();
        let want = i64::from_le_bytes(want.data().try_into().unwrap());
        assert_eq!(fnv(&inner), want, "{name}: inner f16 bits differ from exllamav3");
    }
}

#[test]
fn exl3_linears_match_the_reference_product_within_f32_accumulation_of_f16_weights() {
    let bytes = fixture();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    for name in CASES {
        let c = case(&st, name);
        let inner = c.trellis.inner(&c.words, c.shape);
        let (k, n) = (c.shape.k(), c.shape.n());
        let x = halves(&st, &format!("{name}.ref_x"));
        let want = f32s(&st, &format!("{name}.ref_y"));
        let w = c.trellis.weight(&c.words, &c.suh, &c.svh, c.shape);
        let absmax = f32s(&st, &format!("{name}.ref_weight_absmax"))[0];
        let got_max = w.iter().fold(0f32, |m, v| m.max(v.abs()));
        let rel = (got_max - absmax).abs() / absmax;
        assert!(rel <= f32::EPSILON * k as f32, "{name}: weight absmax {got_max} vs {absmax}");
        for (row, want) in x.chunks(k).zip(want.chunks(n)) {
            let dense: Vec<f32> = (0..n).map(|j| (0..k).map(|i| row[i] * w[i * n + j]).sum()).collect();
            let applied = c.trellis.apply(&inner, &c.suh, &c.svh, row, c.shape);
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            let bound = scale * f32::EPSILON * (k as f32).log2().ceil() * 4.0 * k as f32;
            for j in 0..n {
                assert!((dense[j] - want[j]).abs() <= bound, "{name}[{j}] dense {} vs {}", dense[j], want[j]);
                assert!((applied[j] - want[j]).abs() <= bound, "{name}[{j}] transform form {} vs {}", applied[j], want[j]);
            }
        }
    }
}

#[test]
fn exl3_shapes_carry_their_bits_and_refuse_partial_hadamard_blocks() {
    let (t, s) = Trellis::from_shape(&[320, 144, 48], Codebook::Mul1).unwrap();
    assert_eq!((t.bits, s.k(), s.n()), (3, 5120, 2304));
    assert_eq!(t.linear_bytes(5120, 2304), 4_423_680 + 2 * (1 + 5120 + 2304));
    assert!(Trellis::from_shape(&[4, 8, 48], Codebook::Mul1).unwrap_err().contains("Hadamard"));
    assert!(Trellis::from_shape(&[8, 8, 47], Codebook::Mul1).is_err());
    assert!(Trellis::from_shape(&[8, 8], Codebook::Mul1).is_err());
    for c in kir::trellis::ALL {
        for bits in 1..=8u8 {
            let t = Trellis { bits, codebook: c };
            assert_eq!(Trellis::from_header(t.header()), Some(t));
        }
    }
}

fn real_config() -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exl3/deepseek-v41-flash-1214-exl3.config.json")).unwrap()
}

#[test]
fn the_deepseek_exl3_pack_reads_as_mul1_three_bit_experts_beside_the_fp8_rest() {
    let spec = specrt::spec::Spec::from_hf_config_serving(&real_config()).unwrap_or_else(|e| panic!("{e:#}"));
    let m = spec.moe.as_ref().unwrap();
    assert_eq!(m.expert_trellis, Some(Trellis { bits: 3, codebook: Codebook::Mul1 }));
    assert_eq!(m.expert_block, None, "the non routed fp4 expert dtype is not the routed experts' format");
    spec.runnable().unwrap_or_else(|e| panic!("{e:#}"));
    let entry = specrt::anatomy::expert_entry_bytes(&spec, m).unwrap();
    assert_eq!(entry, 3 * (4_423_680 + 2 * (1 + 5120 + 2304)), "w1, w3 and w2 at the stored sizes");
    let a = specrt::anatomy::ModelAnatomy::new(&spec, 0, Some(4096));
    let routed: u64 = a.layers.iter().map(|l| l.routed_bytes()).sum();
    let moe_layers = a.layers.iter().filter(|l| l.moe).count() as u64;
    assert_eq!(routed, entry * 384 * moe_layers);
    let x = specrt::storage::extras_from_spec(&spec, 2048);
    assert_eq!(x.expert_entry_bytes, Some(entry));
}

#[test]
fn exl3_bits_that_differ_per_layer_or_a_whole_trellis_model_name_what_is_missing() {
    let mut c: serde_json::Value = serde_json::from_str(&real_config()).unwrap();
    c["quantization_config"]["layer_bits"]["7"] = 4.into();
    let e = format!("{:#}", specrt::spec::Spec::from_hf_config_serving(&c.to_string()).unwrap_err());
    assert!(e.contains("layer 7") && e.contains("mixed trellis bit widths"), "{e}");
    let mut c: serde_json::Value = serde_json::from_str(&real_config()).unwrap();
    c["quantization_config"].as_object_mut().unwrap().remove("non_routed_quantization");
    let e = format!("{:#}", specrt::spec::Spec::from_hf_config_serving(&c.to_string()).unwrap_err());
    assert!(e.contains("trellis_linear") && e.contains("non_routed_quantization"), "{e}");
}

fn tier_bytes(config: &str) -> (u64, Vec<(String, u64)>) {
    use specrt::storage::{Card, MachineCaps, MachineTiers, PlanParams, Stage, demands, plan};
    const GB: u64 = 1_000_000_000;
    let spec = specrt::spec::Spec::from_hf_config_serving(config).unwrap();
    let a = specrt::anatomy::ModelAnatomy::new(&spec, 0, Some(65_536));
    let x = specrt::storage::extras_from_spec(&spec, 2048);
    let mut params = PlanParams::new(65_536, 1, 2048);
    params.stages = vec![Stage { card: 1, start: 0, end: spec.layers.count }];
    let d = demands(&a, &x, &params);
    let caps = MachineCaps {
        cards: vec![Card { free_bytes: 96 * GB, bandwidth_gbs: Some(1659.0), budget: Some(90 * GB), context_overhead: 0 }; 2],
        unified: false,
        ram_available: 40 * GB,
        vram_reserve: specrt::offload::EXPERT_CACHE_HEADROOM,
        ram_reserve: 0,
        nvme_free: 580 * GB,
        network_free: 0,
    };
    let p = plan(&d, &MachineTiers::build(&caps, None));
    let mut by: std::collections::BTreeMap<String, u64> = Default::default();
    for r in &p.rows {
        *by.entry(format!("{} on {}", r.dataset.label(), r.tier.label())).or_default() += r.bytes_resident;
    }
    (d.iter().map(|x| x.bytes_total).sum(), by.into_iter().collect())
}

#[test]
fn the_exl3_pack_plans_its_experts_at_the_stored_three_bit_bytes() {
    let exl3 = real_config();
    let mut mxfp4: serde_json::Value = serde_json::from_str(&exl3).unwrap();
    let non_routed = mxfp4["quantization_config"]["non_routed_quantization"].clone();
    mxfp4["quantization_config"] = non_routed;
    mxfp4["quantization_config"]["quant_method"] = "fp8".into();
    let (before, before_rows) = tier_bytes(&mxfp4.to_string());
    let (after, after_rows) = tier_bytes(&exl3);
    println!("before (same config, MXFP4 experts): {before} bytes planned");
    for (k, v) in &before_rows {
        println!("  {k}: {v}");
    }
    println!("after (EXL3 3 bit experts): {after} bytes planned");
    for (k, v) in &after_rows {
        println!("  {k}: {v}");
    }
    let experts = |rows: &[(String, u64)]| rows.iter().filter(|(k, _)| k.starts_with("experts")).map(|(_, v)| v).sum::<u64>();
    let spec = specrt::spec::Spec::from_hf_config_serving(&exl3).unwrap();
    let entry = specrt::anatomy::expert_entry_bytes(&spec, spec.moe.as_ref().unwrap()).unwrap();
    let moe_layers = (0..spec.layers.count).filter(|&l| spec.moe.as_ref().unwrap().is_sparse(l)).count() as u64;
    assert_eq!(experts(&after_rows), entry * 384 * moe_layers, "every expert byte is placed at the stored size");
    assert!(experts(&after_rows) < experts(&before_rows));
}
