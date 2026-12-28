#[path = "common/basalt_packs.rs"]
mod packs;

use specrt::engine::resolve_spec;
use specrt::pipeline::{Hop, Pipeline};
use specrt::runtime::{Layout, Runtime};
use specrt::spec::Spec;
use std::io::Read;

fn unzipped(name: &str) -> Vec<f32> {
    let packed = std::fs::File::open(packs::fixtures().join(name)).unwrap();
    let mut bytes = Vec::new();
    flate2::read::GzDecoder::new(packed).read_to_end(&mut bytes).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

fn top(row: &[f32]) -> u32 {
    row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

type Logits = Box<dyn FnMut(&[u32]) -> Vec<f32>>;

fn one_card(spec: &Spec) -> Logits {
    let mut rt = Runtime::load_batched(spec, 256, 1).unwrap_or_else(|e| panic!("{e:#}"));
    Box::new(move |seq| rt.prompt_logits(seq).unwrap_or_else(|e| panic!("{e:#}")))
}

fn two_stages(spec: &Spec) -> Logits {
    let layout = Layout { max_ctx: 256, slots: 1, kv_blocks: 8, prefill_chunk: 128, kv_planes: 1, kv_headroom: 0, state_on_demand: true };
    let cut = spec.layers.count / 2;
    let mut pipe = Pipeline::load_ranges(spec, &[(0, 0, cut), (0, cut, spec.layers.count)], layout, Hop::Direct).unwrap_or_else(|e| panic!("{e:#}"));
    Box::new(move |seq| pipe.prompt_logits(0, seq).unwrap_or_else(|e| panic!("{e:#}")))
}

fn matches_the_reference(pack: &str) {
    matches_the_reference_with(pack, |_| {}, one_card);
}

fn matches_the_reference_with(pack: &str, set: impl FnOnce(&mut Spec), load: fn(&Spec) -> Logits) {
    matches_table(pack, "f8", set, load);
}

fn matches_table(pack: &str, table: &str, set: impl FnOnce(&mut Spec), load: fn(&Spec) -> Logits) {
    let name = if table == "f8" { pack.to_string() } else { format!("{pack}-{table}") };
    let reference: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(packs::fixtures().join("greedy.json")).unwrap()).unwrap();
    let (dir, _) = packs::open("model", pack);
    let path = packs::with_engram_table(&dir, pack, table);
    let mut spec = resolve_spec(path.to_str().unwrap()).unwrap_or_else(|e| panic!("{e:#}"));
    set(&mut spec);
    let tokens = ids(&reference["tokens"]);
    let vocab = reference["vocab"].as_u64().unwrap() as usize;
    let mut run = load(&spec);
    let got = run(&tokens);
    let want = unzipped(&format!("{name}.logits.bin.gz"));
    assert_eq!(got.len(), want.len());
    let pack = name.as_str();
    let scale = reference[pack]["scale"].as_f64().unwrap() as f32;
    let worst = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("{pack}: worst logit error {worst:.3e} of scale {scale:.3}");
    assert!(worst < 2e-2 * scale, "{pack}: worst logit error {worst:.3e} of scale {scale:.3}");
    let greedy = ids(&reference[pack]["greedy"]);
    let mut seq = tokens.clone();
    for _ in 0..greedy.len() {
        let logits = run(&seq);
        seq.push(top(&logits[logits.len() - vocab..]));
    }
    assert_eq!(&seq[tokens.len()..], &greedy[..], "{pack}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_tiny_stq_pack_decodes_the_greedy_tokens_of_its_reference() {
    matches_the_reference(packs::PACKS[1]);
}

fn two_cached_experts(spec: &mut Spec) {
    spec.runtime.offload.vram_budget = u64::MAX / 4;
    spec.runtime.offload.expert_slots = 2;
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_tiny_stq_pack_matches_with_its_experts_behind_the_expert_cache() {
    matches_the_reference_with(packs::PACKS[1], two_cached_experts, one_card);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_tiny_stq_pack_matches_across_two_pipeline_stages_with_spilled_experts() {
    let dir = std::env::temp_dir().join(format!("basalt-stages-{}", std::process::id()));
    matches_the_reference_with(
        packs::PACKS[1],
        |spec| {
            two_cached_experts(spec);
            spec.runtime.offload.host_budget = 2;
            spec.runtime.offload.nvme_path = Some(dir.to_string_lossy().into_owned());
        },
        two_stages,
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_tiny_stq_pack_matches_with_its_experts_spilled_to_disk() {
    let dir = std::env::temp_dir().join(format!("basalt-spill-{}", std::process::id()));
    matches_the_reference_with(
        packs::PACKS[1],
        |spec| {
            two_cached_experts(spec);
            spec.runtime.offload.host_budget = 1;
            spec.runtime.offload.nvme_path = Some(dir.to_string_lossy().into_owned());
        },
        one_card,
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[ignore = "needs BASALT_PACK naming a real pack; reads every layer on the CPU"]
fn every_layer_of_a_real_pack_reads_on_the_cpu() {
    let Ok(path) = std::env::var("BASALT_PACK") else { return };
    let mut spec = resolve_spec(&path).unwrap_or_else(|e| panic!("{e:#}"));
    let ck = specrt::weights::Checkpoint::for_repo(&path).unwrap().renamed(&spec.tensors);
    ck.complete_prelude(&mut spec, 0).unwrap_or_else(|e| panic!("{e:#}"));
    ck.outside(&spec).unwrap_or_else(|e| panic!("{e:#}"));
    for i in 0..spec.layers.count {
        let started = std::time::Instant::now();
        ck.layer(&spec, i).unwrap_or_else(|e| panic!("layer {i}: {e:#}"));
        eprintln!("layer {i} read in {:?}", started.elapsed());
    }
    let mut offloaded = spec.runtime.clone();
    offloaded.offload.vram_budget = 90_000_000_000;
    let modules = specrt::engine::native_modules(&spec, Some(4096), Some(&offloaded), &kir::Target::sm_120()).unwrap_or_else(|e| panic!("{e:#}"));
    eprintln!("{} kernel modules generated", modules.len());
    for (i, m) in modules.iter().enumerate() {
        if let Ok(dir) = std::env::var("BASALT_DUMP") {
            std::fs::write(format!("{dir}/module{i}.cu"), m.source.to_string()).unwrap();
        }
        let started = std::time::Instant::now();
        let cubin = specrt::jit::cubin_for(&m.source, "sm_120", 1).unwrap_or_else(|e| panic!("module {i}: {e:#}"));
        eprintln!("module {i}: {} kernels, {} byte cubin in {:?}", m.kernels.len(), cubin.len(), started.elapsed());
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_tiny_stq_pack_with_a_q6k_table_decodes_the_greedy_tokens_of_its_reference() {
    matches_table(packs::PACKS[1], "q6k", |spec| spec.prelude.as_mut().unwrap().host.values_mut().for_each(|h| h.min_bytes = 0), one_card);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_tiny_fp4_pack_decodes_the_greedy_tokens_of_its_reference() {
    matches_the_reference(packs::PACKS[0]);
}
