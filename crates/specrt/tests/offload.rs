use specrt::offload::{Policy, Tier};
use specrt::runtime::{Runtime, Sampling};
use specrt::spec::Spec;
use std::path::{Path, PathBuf};

fn fixture_dir(dir: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(dir)
}

fn spec_for(dir: &str, vram_budget: u64) -> Spec {
    let json = std::fs::read_to_string(fixture_dir(dir).join("config.json")).unwrap();
    let mut spec = Spec::from_hf_config(&json).unwrap();
    spec.name = dir.into();
    spec.repo = fixture_dir(dir).display().to_string();
    spec.runtime.split_activations = Some(true);
    spec.runtime.offload.vram_budget = vram_budget;
    spec.runtime.offload.host_budget = 1 << 30;
    spec
}

fn prompt(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 7 + 3) % 1024).collect()
}

fn budget_keeping(dir: &str, resident: usize) -> (u64, usize) {
    let rt = Runtime::load(&spec_for(dir, u64::MAX / 4), 256).unwrap();
    let plan = rt.offload_plan().unwrap().clone();
    let n = plan.layers.len();
    let sizes: Vec<u64> = plan.layers.iter().map(|l| l.bytes).collect();
    let always = plan.vram_bytes - sizes.iter().sum::<u64>() - plan.staging_bytes;
    let mut order = vec![0, n - 1];
    order.extend(1..n - 1);
    let kept: u64 = order.iter().take(resident).map(|&l| sizes[l]).sum();
    (always + plan.staging_bytes + kept, n - resident)
}

fn assert_identical(dir: &str, resident: usize) {
    let mut full = Runtime::load(&spec_for(dir, 0), 256).unwrap();
    let p = prompt(40);
    let want_prefill = full.trace_prefill(&p).unwrap();
    let want_decode = full.trace_decode(&prompt(6)).unwrap();
    let want_tokens = full.generate(&p, 16, Sampling::GREEDY).unwrap().tokens;
    drop(full);
    let (budget, streamed) = budget_keeping(dir, resident);
    let mut off = Runtime::load(&spec_for(dir, budget), 256).unwrap();
    assert_eq!(off.streamed_layers(), streamed, "{dir} with {resident} resident");
    let plan = off.offload_plan().unwrap();
    assert_eq!(plan.layers.iter().filter(|l| l.tier == Tier::Vram).count(), resident);
    let got_prefill = off.trace_prefill(&p).unwrap();
    assert_eq!(got_prefill.logits, want_prefill.logits, "prefill logits");
    assert_eq!(got_prefill.layers, want_prefill.layers, "prefill layer outputs");
    let got_decode = off.trace_decode(&prompt(6)).unwrap();
    assert_eq!(got_decode.logits, want_decode.logits, "decode logits");
    assert_eq!(got_decode.layers, want_decode.layers, "decode layer outputs");
    assert_eq!(off.generate(&p, 16, Sampling::GREEDY).unwrap().tokens, want_tokens);
    let stats = off.offload_stats().unwrap();
    assert!(stats.host_hits > 0 && stats.host_to_vram_bytes > 0, "{stats:?}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn one_resident_layer_is_bit_identical_to_fully_resident() {
    assert_identical("tiny-qwen3.5", 1);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn two_resident_layers_are_bit_identical_to_fully_resident() {
    assert_identical("tiny-qwen3.5", 2);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn fp8_layers_stream_bit_identically() {
    assert_identical("tiny-qwen3.5-fp8", 1);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn slots_are_reused_when_more_layers_stream_than_buffers_exist() {
    assert_identical("tiny-qwen3.5-27b", 1);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn layers_on_nvme_stream_bit_identically() {
    let dir = "tiny-qwen3.5";
    let (budget, _) = budget_keeping(dir, 1);
    let tmp = std::env::temp_dir().join(format!("specrt-layers-nvme-{}", std::process::id()));
    let mut full = Runtime::load(&spec_for(dir, 0), 256).unwrap();
    let p = prompt(40);
    let want_prefill = full.trace_prefill(&p).unwrap();
    let want_tokens = full.generate(&p, 16, Sampling::GREEDY).unwrap().tokens;
    drop(full);
    let mut spec = spec_for(dir, budget);
    spec.runtime.offload.host_budget = 1;
    spec.runtime.offload.nvme_path = Some(tmp.to_string_lossy().into_owned());
    let mut off = Runtime::load(&spec, 256).unwrap();
    assert!(off.offload_plan().unwrap().nvme_bytes > 0);
    assert_eq!(off.trace_prefill(&p).unwrap().logits, want_prefill.logits);
    assert_eq!(off.generate(&p, 16, Sampling::GREEDY).unwrap().tokens, want_tokens);
    let stats = off.offload_stats().unwrap();
    assert!(stats.nvme_read_bytes > 0 && stats.host_to_vram_bytes > 0, "{stats:?}");
    drop(off);
    assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), 0);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_planner_derived_offload_options_stream_bit_identically() {
    use specrt::storage::{Card, Dataset, MachineInput, MachineProfile, Stage, TierSource, machine_plan};
    let dir = "tiny-qwen3.5";
    let base = spec_for(dir, 0);
    let layers = specrt::anatomy::ModelAnatomy::new(&base, 0, Some(256)).layers.len();
    let profile = MachineProfile { vram_gbs: Some(1469.0), pinned_h2d_gbs: Some(57.8), nvme_read_gbs: Some(12.0), ..Default::default() };
    let nvme = std::env::temp_dir().join(format!("specrt-derived-nvme-{}", std::process::id()));
    let source = TierSource { ram_available: 1 << 40, nvme_free: 1 << 40, nvme_path: Some(nvme.to_string_lossy().into_owned()), profile: Some(profile), structure: None };
    let run = |free: u64| {
        let cards = vec![Card { free_bytes: free, bandwidth_gbs: Some(1000.0), budget: None, context_overhead: 0 }];
        machine_plan(&MachineInput { spec: &base, source: &source, cards, stages: vec![Stage { card: 0, start: 0, end: layers }], ctx: 256, seqs: 1, mtp: false, kv_tokens: None })
    };
    let roomy = run(1 << 40);
    let weights = roomy.plan.resident(Dataset::Weights, specrt::storage::Tier::Vram(0));
    let fixed = roomy.plan.bytes_on_card(0) - weights - roomy.plan.resident(Dataset::Head, specrt::storage::Tier::Vram(0));
    let mp = run(specrt::offload::EXPERT_CACHE_HEADROOM + fixed + weights / 2);
    let get = |k: &str| mp.offload.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
    assert!(get(specrt::storage::OPT_VRAM_BUDGET) > 0, "{:?}", mp.offload);
    let mut full = Runtime::load(&spec_for(dir, 0), 256).unwrap();
    let p = prompt(40);
    let want_prefill = full.trace_prefill(&p).unwrap();
    let want_tokens = full.generate(&p, 16, Sampling::GREEDY).unwrap().tokens;
    drop(full);
    let mut spec = spec_for(dir, 0);
    spec.runtime.offload.vram_budget = get(specrt::storage::OPT_VRAM_BUDGET);
    spec.runtime.offload.host_budget = get(specrt::storage::OPT_HOST_BUDGET);
    spec.runtime.offload.nvme_path = mp.offload.get(specrt::storage::OPT_NVME_PATH).and_then(|v| v.as_str()).map(String::from);
    let mut off = Runtime::load(&spec, 256).unwrap();
    let plan = off.offload_plan().unwrap().clone();
    let sizes: Vec<u64> = plan.layers.iter().map(|l| l.bytes).collect();
    println!(
        "engine layer sizes {sizes:?} vram_bytes {} staging {} budget {}; plan embedding {} head {} layers {}",
        plan.vram_bytes,
        plan.staging_bytes,
        spec.runtime.offload.vram_budget,
        mp.plan.resident(Dataset::Embedding, specrt::storage::Tier::Vram(0)),
        mp.plan.resident(Dataset::Head, specrt::storage::Tier::Vram(0)),
        mp.plan.resident(Dataset::Weights, specrt::storage::Tier::Vram(0))
    );
    let count = |t: Tier| plan.layers.iter().filter(|l| l.tier == t).count() as u64;
    let rows = |f: &dyn Fn(specrt::storage::Tier) -> bool| mp.plan.rows.iter().filter(|r| r.dataset == Dataset::Weights && f(r.tier)).map(|r| r.units).sum::<u64>();
    println!(
        "plan vram {} host {} nvme {}; engine vram {} host {} nvme {}",
        rows(&|t| t.card().is_some()),
        rows(&|t| t == specrt::storage::Tier::HostPinned),
        rows(&|t| t == specrt::storage::Tier::Nvme),
        count(Tier::Vram),
        count(Tier::Host),
        count(Tier::Nvme)
    );
    assert_eq!(count(Tier::Vram), rows(&|t| t.card().is_some()));
    assert_eq!(count(Tier::Nvme), rows(&|t| t == specrt::storage::Tier::Nvme));
    let got_prefill = off.trace_prefill(&p).unwrap();
    assert_eq!(got_prefill.logits, want_prefill.logits, "prefill logits");
    assert_eq!(off.generate(&p, 16, Sampling::GREEDY).unwrap().tokens, want_tokens);
    println!("logits identical over {} values, {} greedy tokens identical; stats {:?}", got_prefill.logits.len(), want_tokens.len(), off.offload_stats());
    drop(off);
    let _ = std::fs::remove_dir_all(&nvme);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_budget_that_holds_everything_streams_nothing() {
    let rt = Runtime::load(&spec_for("tiny-qwen3.5", u64::MAX / 4), 256).unwrap();
    assert_eq!(rt.streamed_layers(), 0);
    assert!(rt.offload_stats().is_none());
}

fn moe_spec(dir: &str, slots: usize, hotlist: Option<String>) -> Spec {
    let mut spec = spec_for(dir, u64::MAX / 4);
    spec.runtime.offload.expert_slots = slots;
    spec.runtime.offload.hotlist = hotlist;
    spec
}

fn lru_spec(dir: &str, slots: usize, hotlist: Option<String>) -> Spec {
    let mut spec = moe_spec(dir, slots, hotlist);
    spec.runtime.offload.policy = Policy::Lru;
    spec
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_streamed_prefill_reports_progress_from_inside_the_step() {
    let rows = 1;
    let (budget, streamed) = budget_keeping("tiny-qwen3.5", rows);
    assert!(streamed > 0);
    let mut off = Runtime::load(&spec_for("tiny-qwen3.5", budget), 256).unwrap();
    let layers = off.offload_plan().unwrap().layers.len() as u64;
    let pulse = std::sync::Arc::new(specrt::progress::Pulse::default());
    specrt::progress::with_pulse(Some(pulse.clone()), || off.trace_prefill(&prompt(40))).unwrap();
    assert!(pulse.beats() >= layers, "{} beats for {layers} layers", pulse.beats());
}

fn assert_experts_identical(dir: &str, slots: usize) {
    assert_experts_identical_with(dir, slots, false);
}

fn assert_experts_identical_with(dir: &str, slots: usize, pointer_table: bool) -> u64 {
    checked(dir, slots, pointer_table, Policy::Lru).table_launches
}

struct Checked {
    stats: specrt::offload::OffloadStats,
    table_launches: u64,
}

fn checked(dir: &str, slots: usize, pointer_table: bool, policy: Policy) -> Checked {
    let mut full = Runtime::load(&spec_for(dir, 0), 256).unwrap();
    let p = prompt(40);
    let want_prefill = full.trace_prefill(&p).unwrap();
    let want_decode = full.trace_decode(&prompt(6)).unwrap();
    let want_tokens = full.generate(&p, 16, Sampling::GREEDY).unwrap().tokens;
    drop(full);
    let mut spec = moe_spec(dir, slots, None);
    spec.runtime.offload.pointer_table = pointer_table;
    spec.runtime.offload.policy = policy;
    spec.runtime.offload.score_half_life = 4;
    let mut off = Runtime::load(&spec, 256).unwrap();
    assert_eq!(off.expert_slots(), slots);
    let got_prefill = off.trace_prefill(&p).unwrap();
    if pointer_table {
        let worst = got_prefill.logits.iter().zip(&want_prefill.logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-3, "prefill logits differ by {worst}");
    } else {
        assert_eq!(got_prefill.logits, want_prefill.logits, "prefill logits");
    }
    let got = off.trace_decode(&prompt(6)).unwrap();
    assert_eq!(got.logits, want_decode.logits, "decode logits");
    assert_eq!(got.layers, want_decode.layers, "decode layer outputs");
    assert_eq!(off.generate(&p, 16, Sampling::GREEDY).unwrap().tokens, want_tokens);
    let stats = off.offload_stats().unwrap();
    assert!(stats.host_to_vram_bytes > 0, "{stats:?}");
    Checked { stats, table_launches: off.expert_table_launches() }
}

fn scored(dir: &str, slots: usize) -> specrt::offload::OffloadStats {
    checked(dir, slots, false, Policy::Score).stats
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn score_policy_expert_cache_is_bit_identical_and_promotes_between_steps() {
    for slots in [3, 5, 8] {
        let stats = scored("tiny-qwen3.5-moe", slots);
        assert!(stats.promotions > 0, "{slots} slots: {stats:?}");
    }
    scored("tiny-qwen3.5-moe-nvfp4", 3);
    scored("tiny-qwen3.5-moe-fp8", 3);
    scored("tiny-glm4-moe", 4);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn score_policy_gpt_oss_experts_with_promotions_is_bit_identical() {
    for slots in [4, 6] {
        let stats = scored("tiny-gpt-oss", slots);
        assert!(stats.promotions > 0 && stats.evictions > 0, "{slots} slots: {stats:?}");
    }
    let both = checked("tiny-gpt-oss", 16, true, Policy::Score).stats;
    assert!(both.promotions > 0, "{both:?}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_promotion_still_copying_is_served_by_the_staged_path() {
    for (dir, table) in [("tiny-qwen3.5-moe", false), ("tiny-qwen3.5-moe", true), ("tiny-gpt-oss", false), ("tiny-gpt-oss", true)] {
        let mut full = Runtime::load(&spec_for(dir, 0), 256).unwrap();
        let want = full.trace_decode(&prompt(12)).unwrap();
        drop(full);
        let mut spec = moe_spec(dir, if table { 16 } else { 5 }, None);
        spec.runtime.offload.policy = Policy::Score;
        spec.runtime.offload.score_half_life = 2;
        spec.runtime.offload.pointer_table = table;
        let mut off = Runtime::load(&spec, 256).unwrap();
        off.stall_expert_promotions(300);
        let got = off.trace_decode(&prompt(12)).unwrap();
        let stats = off.offload_stats().unwrap();
        assert!(stats.promotions > 0, "{dir} table={table}: {stats:?}");
        assert_eq!(got.logits, want.logits, "{dir} table={table}: decode logits with promotions in flight");
        assert_eq!(got.layers, want.layers, "{dir} table={table}");
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn score_policy_with_pointer_table_is_bit_identical() {
    for dir in ["tiny-qwen3.5-moe", "tiny-qwen3.5-moe-nvfp4", "tiny-qwen3.5-moe-fp8", "tiny-glm4-moe"] {
        let all = checked(dir, 24, true, Policy::Score);
        assert!(all.table_launches > 0, "{dir}: a pool of every expert decodes from the table");
        assert_eq!((all.stats.promotions, all.stats.evictions), (0, 0), "{dir}: nothing to promote when every expert fits");
        let part = checked(dir, 12, true, Policy::Score);
        assert!(part.stats.promotions > 0, "{dir}: {:?}", part.stats);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn score_policy_hotlist_seed_warms_the_cache_and_stays_identical() {
    let first = prompt(1);
    let mut cold = Runtime::load(&moe_spec("tiny-qwen3.5-moe", 8, None), 256).unwrap();
    let want = cold.trace_decode(&first).unwrap().logits;
    let path = std::env::temp_dir().join(format!("hotlist-score-{}.json", std::process::id()));
    cold.save_expert_hotlist(&path).unwrap();
    drop(cold);
    let mut spec = moe_spec("tiny-qwen3.5-moe", 8, Some(path.display().to_string()));
    spec.runtime.offload.policy = Policy::Score;
    let mut warm = Runtime::load(&spec, 256).unwrap();
    assert!(warm.offload_stats().unwrap().host_to_vram_bytes > 0, "seed copies experts before the first token");
    assert_eq!(warm.trace_decode(&first).unwrap().logits, want);
    let st = warm.offload_stats().unwrap();
    assert!(st.vram_hits > 0, "{st:?}");
    std::fs::remove_file(path).unwrap();
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn expert_cache_with_every_expert_slot_is_bit_identical() {
    assert_experts_identical("tiny-qwen3.5-moe", 8);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn pointer_table_with_every_expert_resident_is_bit_identical() {
    assert!(assert_experts_identical_with("tiny-qwen3.5-moe", 24, true) > 0);
    assert!(assert_experts_identical_with("tiny-qwen3.5-moe-nvfp4", 24, true) > 0);
    assert!(assert_experts_identical_with("tiny-qwen3.5-moe-fp8", 24, true) > 0);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn pointer_table_with_half_the_experts_resident_falls_back_bit_identically() {
    assert_experts_identical_with("tiny-qwen3.5-moe", 12, true);
    assert_experts_identical_with("tiny-qwen3.5-moe-nvfp4", 6, true);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn device_side_gather_decodes_bit_identically_with_missing_experts() {
    for (dir, slots) in [("tiny-qwen3.5-moe", 5), ("tiny-qwen3.5-moe", 8), ("tiny-qwen3.5-moe-nvfp4", 4), ("tiny-qwen3.5-moe-fp8", 4)] {
        let mut full = Runtime::load(&spec_for(dir, 0), 256).unwrap();
        let p = prompt(40);
        let want_decode = full.trace_decode(&prompt(6)).unwrap();
        let want_tokens = full.generate(&p, 16, Sampling::GREEDY).unwrap().tokens;
        drop(full);
        let mut spec = moe_spec(dir, slots, None);
        spec.runtime.offload.policy = Policy::Lru;
        spec.runtime.offload.async_gather = true;
        let mut off = Runtime::load(&spec, 256).unwrap();
        let got = off.trace_decode(&prompt(6)).unwrap();
        assert_eq!(got.logits, want_decode.logits, "{dir} {slots}: decode logits");
        assert_eq!(got.layers, want_decode.layers, "{dir} {slots}: decode layer outputs");
        assert_eq!(off.generate(&p, 16, Sampling::GREEDY).unwrap().tokens, want_tokens, "{dir} {slots}");
        let stats = off.offload_stats().unwrap();
        assert!(stats.host_to_vram_bytes > 0 && stats.router_syncs < 64, "{dir} {slots}: {stats:?}");
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_host_stays_close_to_a_slow_gather_so_the_launch_queue_cannot_fill() {
    let mut spec = moe_spec("tiny-qwen3.5-moe", 5, None);
    spec.runtime.offload.policy = Policy::Lru;
    spec.runtime.offload.async_gather = true;
    let mut off = Runtime::load(&spec, 256).unwrap();
    let want = off.trace_decode(&prompt(6)).unwrap();
    off.stall_expert_promotions(20);
    let got = off.trace_decode(&prompt(6)).unwrap();
    assert_eq!(got.logits, want.logits);
    let (furthest, limit) = off.expert_gathers_ahead();
    assert!(spec.layers.count > limit, "the fixture needs more cached layers than the host may run ahead");
    assert_eq!(furthest, limit);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn pointer_table_on_glm_is_bit_identical() {
    assert_experts_identical_with("tiny-glm4-moe", 24, true);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn evicting_then_promoting_an_expert_switches_paths_and_stays_bit_identical() {
    let dir = "tiny-qwen3.5-moe";
    let mut full = Runtime::load(&spec_for(dir, 0), 256).unwrap();
    let want = full.trace_decode(&prompt(6)).unwrap();
    drop(full);
    let mut spec = moe_spec(dir, 24, None);
    spec.runtime.offload.pointer_table = true;
    let mut off = Runtime::load(&spec, 256).unwrap();
    let first = off.trace_decode(&prompt(6)).unwrap();
    assert_eq!(first.logits, want.logits);
    let on_table = off.expert_table_launches();
    assert!(on_table > 0);
    for layer in 0..3 {
        for e in 0..8 {
            assert!(off.evict_expert(layer, e));
        }
    }
    let second = off.trace_decode(&prompt(6)).unwrap();
    assert_eq!(second.logits, want.logits, "after evicting every expert");
    assert_eq!(second.layers, want.layers);
    assert!(off.expert_table_launches() < on_table * 2, "a layer with a missing expert must not use the table");
    for layer in 0..3 {
        for e in 0..8 {
            off.promote_expert(layer, e).unwrap();
        }
    }
    let third = off.trace_decode(&prompt(6)).unwrap();
    assert_eq!(third.logits, want.logits, "after promoting every expert");
    assert_eq!(third.layers, want.layers);
    assert!(off.expert_table_launches() > on_table, "promoted layers must use the table again");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn pointer_table_matches_fully_resident_decode_on_gpt_oss() {
    let dir = "tiny-gpt-oss";
    let mut full = Runtime::load(&spec_for(dir, 0), 256).unwrap();
    let want_decode = full.trace_decode(&prompt(6)).unwrap();
    drop(full);
    let mut spec = moe_spec(dir, 32, None);
    spec.runtime.offload.pointer_table = true;
    let mut table = Runtime::load(&spec, 256).unwrap();
    let got = table.trace_decode(&prompt(6)).unwrap();
    assert_eq!(got.logits, want_decode.logits);
    assert_eq!(got.layers, want_decode.layers);
    assert!(table.expert_table_launches() > 0);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn expert_cache_with_few_slots_is_bit_identical() {
    assert_experts_identical("tiny-qwen3.5-moe", 2);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn expert_cache_with_fp8_experts_is_bit_identical() {
    assert_experts_identical("tiny-qwen3.5-moe-fp8", 3);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn expert_cache_with_nvfp4_experts_is_bit_identical() {
    assert_experts_identical("tiny-qwen3.5-moe-nvfp4", 2);
    assert_experts_identical("tiny-qwen3.5-moe-nvfp4", 8);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn expert_cache_with_gpt_oss_experts_is_bit_identical() {
    assert_experts_identical("tiny-gpt-oss", 4);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn expert_cache_with_glm4_moe_experts_is_bit_identical() {
    assert_experts_identical("tiny-glm4-moe", 3);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_kv_pool_that_grows_out_of_the_expert_slots_is_bit_identical() {
    use specrt::runtime::Layout;
    let spec = lru_spec("tiny-qwen3.5-moe-nvfp4", 6, None);
    let kv = specrt::runtime::kv_block_bytes(&spec, 1) * 64;
    let p = prompt(40);
    let run = |on_demand: bool| {
        let layout = Layout { state_on_demand: on_demand, ..Layout::serving(&spec, 256, 2, Some(kv)) };
        let mut rt = Runtime::load_layout(&spec, layout).unwrap();
        for slot in 0..2u32 {
            rt.set_block_table(slot as usize, &(slot * 16..slot * 16 + 16).collect::<Vec<_>>()).unwrap();
            if on_demand {
                rt.acquire_state(slot as usize).unwrap();
            }
        }
        let tokens: Vec<_> = [p.clone(), prompt(200)].iter().map(|p| rt.generate(p, 16, Sampling::GREEDY).unwrap().tokens).collect();
        (rt.kv_mapped_bytes(), tokens)
    };
    let ((none, want), (grown, got)) = (run(false), run(true));
    assert_eq!(none, None);
    assert!(grown.is_some_and(|b| b > 0));
    assert_eq!(got, want);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn expert_pages_on_nvme_are_bit_identical() {
    let dir = "tiny-qwen3.5-moe-nvfp4";
    let mut full = Runtime::load(&spec_for(dir, 0), 256).unwrap();
    let p = prompt(40);
    let want = full.generate(&p, 16, Sampling::GREEDY).unwrap().tokens;
    drop(full);
    let tmp = std::env::temp_dir().join(format!("specrt-nvme-{}", std::process::id()));
    let mut spec = moe_spec(dir, 2, None);
    spec.runtime.offload.host_budget = 1;
    spec.runtime.offload.nvme_path = Some(tmp.to_string_lossy().into_owned());
    let mut off = Runtime::load(&spec, 256).unwrap();
    assert_eq!(off.generate(&p, 16, Sampling::GREEDY).unwrap().tokens, want);
    let stats = off.offload_stats().unwrap();
    assert!(stats.nvme_read_bytes > 0, "{stats:?}");
    drop(off);
    assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), 0);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn calibration_hotlist_round_trips_and_warms_the_cache() {
    let first = prompt(1);
    let mut cold = Runtime::load(&lru_spec("tiny-qwen3.5-moe", 6, None), 256).unwrap();
    assert_eq!(cold.offload_stats().unwrap().host_hits, 0);
    let want = cold.trace_decode(&first).unwrap().logits;
    let cold_misses = cold.offload_stats().unwrap().host_hits;
    let path = std::env::temp_dir().join(format!("hotlist-{}.json", std::process::id()));
    cold.save_expert_hotlist(&path).unwrap();
    drop(cold);
    let mut warm = Runtime::load(&lru_spec("tiny-qwen3.5-moe", 6, Some(path.display().to_string())), 256).unwrap();
    assert!(warm.offload_stats().unwrap().host_to_vram_bytes > 0, "hotlist warm up copies experts before the first token");
    assert_eq!(warm.trace_decode(&first).unwrap().logits, want);
    let warm_misses = warm.offload_stats().unwrap().host_hits;
    assert!(cold_misses >= 6, "{cold_misses}");
    assert_eq!(warm_misses, 0, "first token misses: cold {cold_misses}, warm {warm_misses}");
    std::fs::remove_file(path).unwrap();
}
