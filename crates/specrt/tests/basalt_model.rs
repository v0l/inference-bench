#[path = "common/basalt_packs.rs"]
mod packs;

use specrt::engine::resolve_spec;
use specrt::runtime::{Runtime, Sampling};
use specrt::sched::{Config, Event, GpuExecutor, Request, Scheduler};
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

fn matches_the_reference(pack: &str) {
    matches_the_reference_with(pack, |_| {});
}

fn matches_the_reference_with(pack: &str, set: impl FnOnce(&mut Spec)) {
    matches_table(pack, "f8", set);
}

fn matches_table(pack: &str, table: &str, set: impl FnOnce(&mut Spec)) {
    let name = if table == "f8" { pack.to_string() } else { format!("{pack}-{table}") };
    let reference: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(packs::fixtures().join("greedy.json")).unwrap()).unwrap();
    let (dir, _) = packs::open("model", pack);
    let path = packs::with_engram_table(&dir, pack, table);
    let mut spec = resolve_spec(path.to_str().unwrap()).unwrap_or_else(|e| panic!("{e:#}"));
    set(&mut spec);
    let tokens = ids(&reference["tokens"]);
    let vocab = reference["vocab"].as_u64().unwrap() as usize;
    let mut rt = Runtime::load_batched(&spec, 256, 1).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(rt.has_vision(), "the pack's projector did not load as a vision tower");
    let mut run = |seq: &[u32]| rt.prompt_logits(seq).unwrap_or_else(|e| panic!("{e:#}"));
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

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_tiny_pack_with_packed_attention_gives_the_logits_of_its_bf16_load() {
    for pack in packs::PACKS {
        let (dir, _) = packs::open("packed", pack);
        let spec = resolve_spec(dir.file(pack, 0).to_str().unwrap()).unwrap_or_else(|e| panic!("{e:#}"));
        let mut plain = spec.clone();
        plain.attention.quant = None;
        let reference: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(packs::fixtures().join("greedy.json")).unwrap()).unwrap();
        let tokens = ids(&reference["tokens"]);
        let run = |spec: &Spec| {
            let mut rt = Runtime::load_batched(spec, 256, 1).unwrap_or_else(|e| panic!("{pack}: {e:#}"));
            let logits: Vec<Vec<f32>> = [1, 7, tokens.len()].iter().map(|&n| rt.prompt_logits(&tokens[..n]).unwrap_or_else(|e| panic!("{pack}: {e:#}"))).collect();
            (logits.concat(), rt.attention_weight_bytes())
        };
        let ((got, packed), (want, bf16)) = (run(&spec), run(&plain));
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("{pack}: worst logit difference {worst:.3e} of scale {scale:.3}, attention weights {packed} bytes packed, {bf16} bytes in the bf16 load");
        assert!(worst < 1e-3 * scale, "{pack}: {worst:.3e} of {scale:.3}");
        assert!(packed * 100 < bf16 * 55, "{pack}: {packed} of {bf16}");
    }
}

fn two_cached_experts(spec: &mut Spec) {
    spec.runtime.offload.vram_budget = u64::MAX / 4;
    spec.runtime.offload.expert_slots = 2;
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_tiny_stq_pack_matches_with_its_experts_behind_the_expert_cache() {
    matches_the_reference_with(packs::PACKS[1], two_cached_experts);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_tiny_stq_pack_matches_with_a_pointer_table_over_the_expert_cache() {
    matches_the_reference_with(packs::PACKS[1], |spec| {
        spec.runtime.offload.vram_budget = u64::MAX / 4;
        spec.runtime.offload.pointer_table = true;
    });
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_tiny_stq_pack_matches_with_its_experts_spilled_to_disk() {
    let dir = std::env::temp_dir().join(format!("basalt-spill-{}", std::process::id()));
    matches_the_reference_with(packs::PACKS[1], |spec| {
        two_cached_experts(spec);
        spec.runtime.offload.host_budget = 1;
        spec.runtime.offload.nvme_path = Some(dir.to_string_lossy().into_owned());
    });
    assert!(!dir.exists(), "pack experts were copied to disk in {}", dir.display());
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn evicted_pack_experts_come_back_from_host_memory_with_the_same_logits() {
    let (dir, _open) = packs::open("evicted", packs::PACKS[1]);
    let mut spec = resolve_spec(dir.file(packs::PACKS[1], 0).to_str().unwrap()).unwrap_or_else(|e| panic!("{e:#}"));
    spec.vision = None;
    spec.mtp = None;
    two_cached_experts(&mut spec);
    let tokens: Vec<u32> = (0..12).map(|i| 3 + i * 5 % 40).collect();
    let run = |spec: &Spec| {
        let mut rt = Runtime::load_batched(spec, 256, 1).unwrap_or_else(|e| panic!("{e:#}"));
        let before = rt.offload_stats().unwrap();
        let logits: Vec<Vec<f32>> = tokens.iter().map(|t| rt.prompt_logits(&[*t]).unwrap_or_else(|e| panic!("{e:#}"))).collect();
        let after = rt.offload_stats().unwrap();
        (logits, after.ram_hits - before.ram_hits, after.nvme_read_bytes - before.nvme_read_bytes, rt.expert_entry_bytes(), rt.expert_hotlist().unwrap())
    };
    spec.runtime.offload.host_budget = 1;
    let (want, none, disk, entry, hot) = run(&spec);
    assert_eq!(none, 0);
    assert!(disk > 0);
    spec.runtime.offload.host_budget = 3 * entry;
    let (got, hits, less, _, _) = run(&spec);
    assert_eq!(got, want);
    assert!(hits > 0 && less < disk, "{hits} loads from host memory, {less} of {disk} bytes read");
    let path = std::env::temp_dir().join(format!("evicted-{}.hotlist", std::process::id()));
    hot.save(&path).unwrap();
    spec.runtime.offload.hotlist = Some(path.display().to_string());
    let (seeded, hits, less, _, _) = run(&spec);
    std::fs::remove_file(path).unwrap();
    assert_eq!(seeded, want);
    assert!(hits > 0 && less < disk, "seeded: {hits} loads from host memory, {less} of {disk} bytes read");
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
        let started = std::time::Instant::now();
        let cubin = specrt::jit::cubin_for(&m.source, "sm_120", 1).unwrap_or_else(|e| panic!("module {i}: {e:#}"));
        eprintln!("module {i}: {} kernels, {} byte cubin in {:?}", m.kernels.len(), cubin.len(), started.elapsed());
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_tiny_stq_pack_with_a_q6k_table_decodes_the_greedy_tokens_of_its_reference() {
    matches_table(packs::PACKS[1], "q6k", |spec| spec.prelude.as_mut().unwrap().host.values_mut().for_each(|h| h.min_bytes = 0));
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_long_prompt_through_grouped_experts_gives_the_logits_of_the_resident_experts() {
    let (dir, _open) = packs::open("grouped", packs::PACKS[1]);
    let mut spec = resolve_spec(dir.file(packs::PACKS[1], 0).to_str().unwrap()).unwrap_or_else(|e| panic!("{e:#}"));
    spec.vision = None;
    spec.mtp = None;
    let tokens: Vec<u32> = (0..120).map(|i| 3 + (i * i + 5 * i) % 200).collect();
    let logits = |spec: &Spec| Runtime::load_batched(spec, 256, 1).and_then(|mut rt| rt.prompt_logits(&tokens)).unwrap_or_else(|e| panic!("{e:#}"));
    let want = logits(&spec);
    spec.runtime.offload.vram_budget = u64::MAX / 4;
    spec.runtime.offload.expert_slots = 5;
    spec.runtime.offload.host_budget = 1;
    let got = logits(&spec);
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let worst = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("grouped experts: worst logit error {worst:.3e} of scale {scale:.3}");
    assert!(scale > 0.0 && worst < 1e-2 * scale, "worst logit error {worst:.3e} of scale {scale:.3}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn eight_requests_decode_the_same_tokens_without_waiting_for_the_router_on_the_host() {
    let (dir, _open) = packs::open("eight", packs::PACKS[1]);
    let mut spec = resolve_spec(dir.file(packs::PACKS[1], 0).to_str().unwrap()).unwrap_or_else(|e| panic!("{e:#}"));
    spec.vision = None;
    spec.mtp = None;
    spec.runtime.offload.vram_budget = u64::MAX / 4;
    spec.runtime.offload.host_budget = 1;
    let prompts: Vec<Vec<u32>> = (0..8u32).map(|i| (0..40 + 3 * i).map(|j| 3 + (j * 7 + i * 11) % 200).collect()).collect();
    let serve = |slots: usize, gather: bool| {
        let mut spec = spec.clone();
        spec.runtime.offload.expert_slots = slots;
        spec.runtime.offload.async_gather = gather;
        let exec = GpuExecutor::new(Runtime::load_batched(&spec, 256, 8).unwrap_or_else(|e| panic!("{e:#}"))).unwrap();
        let mut sched = Scheduler::new(exec, Config { max_num_seqs: 8, max_batched_tokens: 1024, ..Config::default() });
        let ask = |p: &Vec<u32>| Request { prompt: p.clone(), max_tokens: 32, sampling: Sampling::GREEDY, stop: vec![], salt: String::new(), media: Vec::new(), grammar: None };
        let ids: Vec<u64> = prompts.iter().map(|p| sched.submit(ask(p)).unwrap()).collect();
        let mut got = vec![Vec::new(); ids.len()];
        while !sched.idle() {
            let mut events = Vec::new();
            sched.step(&mut events).unwrap();
            for e in events {
                if let Event::Token { id, token } = e {
                    got[ids.iter().position(|i| *i == id).unwrap()].push(token);
                }
            }
        }
        (got, sched.offload_stats().unwrap())
    };
    let (want, resident) = serve(8, false);
    assert!(want.iter().all(|t| !t.is_empty()));
    for slots in [8, 5] {
        let (got, stats) = serve(slots, true);
        assert_eq!(got, want, "{slots} slots");
        assert!(stats.router_syncs * 2 < resident.router_syncs, "{slots} slots: {} host waits against {}", stats.router_syncs, resident.router_syncs);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_tiny_fp4_pack_decodes_the_greedy_tokens_of_its_reference() {
    matches_the_reference(packs::PACKS[0]);
}
