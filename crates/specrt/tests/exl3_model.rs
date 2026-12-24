use kir::trellis::{Codebook, Trellis, f16_to_f64};
use safetensors::{Dtype, SafeTensors};
use specrt::family::Registry as Families;
use specrt::runtime::Runtime;
use specrt::spec::Spec;
use std::path::{Path, PathBuf};

const V41: &str = "tiny-deepseek-v41";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn expert_base(name: &str) -> Option<&str> {
    let base = name.strip_suffix(".weight")?;
    base.contains(".ffn.experts.").then_some(base)
}

struct Built {
    dir: PathBuf,
}

impl Drop for Built {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

fn to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
}

fn decoded(exl3: &SafeTensors, base: &str) -> (Vec<f32>, usize, usize) {
    let names: Vec<String> = exl3.names().into_iter().map(str::to_string).collect();
    let codebook = kir::trellis::MARKERS.iter().find(|(m, _)| names.contains(&format!("{base}.{m}"))).map_or(Codebook::ThreeInst, |(_, c)| *c);
    let t = exl3.tensor(&format!("{base}.trellis")).unwrap();
    let (trellis, shape) = Trellis::from_shape(t.shape(), codebook).unwrap();
    let words: Vec<u16> = t.data().chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    let halves = |n: &str| -> Vec<f32> { exl3.tensor(&format!("{base}.{n}")).unwrap().data().chunks(2).map(|b| f16_to_f64(u16::from_le_bytes([b[0], b[1]])) as f32).collect() };
    (trellis.weight(&words, &halves("suh"), &halves("svh"), shape), shape.k(), shape.n())
}

fn build(tag: &str, trellis: bool) -> Built {
    build_rounded(tag, trellis, to_bf16)
}

fn build_rounded(tag: &str, trellis: bool, round: fn(f32) -> u16) -> Built {
    let dir = std::env::temp_dir().join(format!("specrt-exl3-e2e-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let base_bytes = std::fs::read(fixtures().join(V41).join("model.safetensors")).unwrap();
    let base = SafeTensors::deserialize(&base_bytes).unwrap();
    let exl3_bytes = std::fs::read(fixtures().join("exl3/tiny-deepseek-v41-experts.safetensors")).unwrap();
    let exl3 = SafeTensors::deserialize(&exl3_bytes).unwrap();
    let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, view) in base.tensors() {
        match expert_base(&name) {
            Some(b) if trellis => {
                for (n, v) in exl3.tensors().into_iter().filter(|(n, _)| n.strip_prefix(b).is_some_and(|r| r.starts_with('.'))) {
                    owned.push((n, v.dtype(), v.shape().to_vec(), v.data().to_vec()));
                }
            }
            Some(b) => {
                let (w, k, n) = decoded(&exl3, b);
                let mut rows = Vec::with_capacity(k * n * 2);
                for o in 0..n {
                    for i in 0..k {
                        rows.extend_from_slice(&round(w[i * n + o]).to_le_bytes());
                    }
                }
                owned.push((name.clone(), Dtype::BF16, vec![n, k], rows));
            }
            None => owned.push((name.clone(), view.dtype(), view.shape().to_vec(), view.data().to_vec())),
        }
    }
    let views: Vec<(String, safetensors::tensor::TensorView)> = owned.iter().map(|(n, d, s, b)| (n.clone(), safetensors::tensor::TensorView::new(*d, s.clone(), b).unwrap())).collect();
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
    let mut config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fixtures().join(V41).join("config.json")).unwrap()).unwrap();
    let non_routed = serde_json::json!({"quant_method": "deepseek_v4_fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "scale_fmt": "ue8m0", "weight_block_size": [32, 32]});
    if trellis {
        let layers = config["text_config"]["num_hidden_layers"].as_u64().unwrap();
        let layer_bits: serde_json::Map<String, serde_json::Value> = (0..layers).map(|l| (l.to_string(), 3.into())).collect();
        config["quantization_config"] = serde_json::json!({
            "quant_method": "exl3", "bits": 3, "codebook": "mul1", "mtp_experts": "exl3", "layer_bits": layer_bits,
            "non_routed_quantization": non_routed
        });
    } else {
        config["quantization_config"] = non_routed;
    }
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    std::fs::copy(fixtures().join(V41).join("tokenizer.json"), dir.join("tokenizer.json")).unwrap();
    Built { dir }
}

fn spec(b: &Built) -> Spec {
    let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &std::fs::read_to_string(b.dir.join("config.json")).unwrap()).unwrap_or_else(|e| panic!("{e:#}"));
    spec.name = V41.into();
    spec.repo = b.dir.display().to_string();
    spec
}

#[test]
fn a_tiny_exl3_checkpoint_reads_as_trellis_experts_with_the_bf16_rest() {
    let b = build("spec", true);
    let s = spec(&b);
    s.runnable().unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(s.moe.as_ref().unwrap().expert_trellis, Some(Trellis { bits: 3, codebook: Codebook::Mul1 }));
    let ck = specrt::weights::Checkpoint::open(&b.dir).unwrap().renamed(&s.tensors);
    let l = ck.layer_at(&s, 0, 0).unwrap();
    let m = l.moe.unwrap();
    let specrt::weights::Stacked::Trellis { tiles, slots, shared } = &m.gate else { panic!("trellis experts") };
    let e = s.moe.as_ref().unwrap();
    let t = e.expert_trellis.unwrap();
    assert_eq!(tiles.len() as u64, e.experts as u64 * t.tile_bytes(s.dims.hidden, e.expert_intermediate));
    assert_eq!(slots.len() * 2, e.experts * kir::trellis::scale_slot_bytes(s.dims.hidden, e.expert_intermediate) as usize);
    assert_eq!(shared.len(), e.shared_slots() * e.expert_intermediate * s.dims.hidden);
}

fn logits(b: &Built, tokens: &[u32]) -> Vec<f32> {
    let mut rt = Runtime::load_batched(&spec(b), 256, 1).unwrap_or_else(|e| panic!("{e:#}"));
    rt.prompt_logits(tokens).unwrap()
}

fn offloaded_logits(b: &Built, tokens: &[u32], nvme: bool) -> Vec<f32> {
    let mut s = spec(b);
    let anatomy = specrt::anatomy::ModelAnatomy::new(&s, 0, None);
    let experts = anatomy.moe.as_ref().map(|m| m.routed_bytes).unwrap_or(0);
    let resident = anatomy.total_bytes.saturating_sub(experts);
    let budget = resident.max(experts / 2);
    let off = &mut s.runtime.offload;
    off.vram_budget = budget;
    off.host_budget = 0;
    off.nvme_path = nvme.then(|| b.dir.join("offload-nvme").display().to_string());
    let mut rt = Runtime::load_batched(&s, 256, 1).unwrap_or_else(|e| panic!("{e:#}"));
    rt.prompt_logits(tokens).unwrap()
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_tiny_exl3_model_runs_with_its_experts_offloaded_to_host_ram_and_nvme() {
    let tokens: Vec<u32> = (0..24u32).map(|i| (i * 37 + 5) % 500).collect();
    let b = build("offload", true);
    let want = logits(&b, &tokens);
    let got = offloaded_logits(&b, &tokens, false);
    assert_eq!(got, want, "host RAM offload changes the logits");
    let got = offloaded_logits(&b, &tokens, true);
    assert_eq!(got, want, "NVMe offload changes the logits");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn tiny_exl3_logits_match_the_same_model_with_cpu_decoded_bf16_experts() {
    let tokens: Vec<u32> = (0..24u32).map(|i| (i * 37 + 5) % 500).collect();
    let (trellis, plain) = (build("tr", true), build("bf", false));
    let truncated = build_rounded("bt", false, |v| (v.to_bits() >> 16) as u16);
    let other = logits(&truncated, &tokens);
    let got = logits(&trellis, &tokens);
    let want = logits(&plain, &tokens);
    let vocab = got.len() / tokens.len();
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let top = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let misses = (0..tokens.len()).filter(|r| top(&got[r * vocab..(r + 1) * vocab]) != top(&want[r * vocab..(r + 1) * vocab])).count();
    let noise = other.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let noise_misses = (0..tokens.len()).filter(|r| top(&other[r * vocab..(r + 1) * vocab]) != top(&want[r * vocab..(r + 1) * vocab])).count();
    eprintln!(
        "tiny exl3 vs cpu decoded bf16 twin: worst {worst:.3e} of logit scale {scale:.3}, argmax misses {misses} of {}; a one ulp different bf16 rounding of the same experts moves it {noise:.3e} with {noise_misses} misses",
        tokens.len()
    );
    assert!(worst <= noise, "worst {worst} beyond the spread {noise} that bf16 rounding of the same experts causes");
    assert!(misses <= noise_misses, "{misses} argmax misses beyond the {noise_misses} of the rounding spread");
}

fn draft(b: &Built, tokens: &[u32]) -> specrt::runtime::block_draft::Drafted {
    use specrt::runtime::block_draft::BlockDrafter;
    let mut s = spec(b);
    s.mtp.as_mut().unwrap().speculate = true;
    let pages = 512usize.div_ceil(specrt::codegen::PAGE);
    let layout = specrt::runtime::Layout { max_ctx: 512, slots: 1, kv_blocks: pages, prefill_chunk: 128, kv_planes: 1, kv_headroom: 0, state_on_demand: false };
    let mut rt = Runtime::load_layout(&s, layout).unwrap_or_else(|e| panic!("{e:#}"));
    rt.set_block_table(0, &(0..pages as u32).collect::<Vec<_>>()).unwrap();
    let mut st = rt.stepper().unwrap();
    let first = rt.prefill_slot(&mut st, 0, tokens, 0, Some((specrt::runtime::Sampling::GREEDY, 0))).unwrap().unwrap();
    let mut drafter = specrt::runtime::block_device::DeviceBlockDrafter { rt: &mut rt };
    drafter.draft(0, &Vec::new(), tokens.len(), first).unwrap_or_else(|e| panic!("{e:#}"))
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_tiny_exl3_drafter_runs_its_mcg_experts_like_the_cpu_decoded_bf16_twin() {
    let tokens: Vec<u32> = (0..24u32).map(|i| (i * 37 + 5) % 500).collect();
    let b = build("mtp", true);
    let s = spec(&b);
    let ck = specrt::weights::Checkpoint::open(&b.dir).unwrap().renamed(&s.tensors);
    assert!(ck.has("mtp.0.mlp.experts.0.gate_proj.mcg"), "the drafter experts are stored with the MCG codebook");
    let got = draft(&b, &tokens);
    let want = draft(&build("mtp-bf", false), &tokens);
    let other = draft(&build_rounded("mtp-bt", false, |v| (v.to_bits() >> 16) as u16), &tokens);
    let spread = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let (worst, noise) = (spread(&got.confidence, &want.confidence), spread(&other.confidence, &want.confidence));
    eprintln!("tiny exl3 drafter: tokens {:?} vs twin {:?} (rounding twin {:?}); confidence worst {worst:.3e}, rounding spread {noise:.3e}", got.tokens, want.tokens, other.tokens);
    assert_eq!(got.tokens.len(), want.tokens.len());
    assert!(worst <= noise.max(f32::EPSILON * 64.0), "drafter confidence {worst} beyond the bf16 rounding spread {noise}");
}
