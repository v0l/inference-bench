use specrt::family::Registry as Families;
use specrt::pipeline::with_stage_host_budget;
use specrt::runtime::kv_spare_bytes;
use specrt::spec::Spec;

fn spec() -> Spec {
    let config = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-deepseek-v41-ue8m0/config.json")).unwrap();
    Spec::from_hf_config_serving_in(Families::embedded(), &config).unwrap()
}

#[test]
fn the_pinned_host_budget_is_shared_by_the_stages_of_a_pipeline() {
    let mut s = spec();
    s.runtime.offload.host_budget = 24_000_000_000;
    let total: u64 = (0..2).map(|_| with_stage_host_budget(&s, 2).runtime.offload.host_budget).sum();
    assert_eq!(total, 24_000_000_000);
    assert_eq!(with_stage_host_budget(&s, 1).runtime.offload.host_budget, 24_000_000_000);
    s.runtime.offload.host_budget = 0;
    assert_eq!(with_stage_host_budget(&s, 2).runtime.offload.host_budget, 0);
}

fn sizing(budget: u64, resident: u64) -> specrt::offload::SlotSizing {
    specrt::offload::SlotSizing { explicit: 0, vram_budget: budget, resident, staging: 0, kv_reserve: 0, entry: 18_800_000, local: 384, cached_layers: 40, top_k: 6, device_free: u64::MAX }
}

#[test]
fn the_expert_cache_takes_the_vram_budget_not_one_layer_of_slots() {
    let slots = specrt::offload::expert_cache_slots(&sizing(78_000_000_000, 0));
    assert_eq!(slots, ((78_000_000_000 - specrt::offload::EXPERT_CACHE_HEADROOM) / 18_800_000) as usize);
    assert!(slots > 384);
}

#[test]
fn the_failed_two_card_run_replays_to_a_cache_that_leaves_stage_one_its_kv_pool() {
    use specrt::offload::{EXPERT_CACHE_HEADROOM, SlotSizing, alloc_shrinking, expert_cache_slots};
    use specrt::runtime::kv_spare_bytes;
    const ENTRY: u64 = 18_800_000;
    const BUDGET: u64 = 78_000_000_000;
    let stages = [(84_941_537_280u64, 98_000_633_856u64 - 84_941_537_280, 62_390_272u64), (89_730_318_336u64, 101_890_000_000u64 - 89_730_318_336, 48_758_784u64)];
    let old_slots = (BUDGET / 48_832).min(384 * 20) as usize;
    assert_eq!(old_slots, 7680);
    for (free, used, kv_reserve) in stages {
        let slots =
            expert_cache_slots(&SlotSizing { explicit: 0, vram_budget: BUDGET, resident: used, staging: 0, kv_reserve, entry: ENTRY, local: 384, cached_layers: 20, top_k: 6, device_free: free });
        assert!(slots < old_slots && slots > 3000, "{slots}");
        let cache = slots as u64 * ENTRY;
        assert!(cache + kv_reserve + EXPERT_CACHE_HEADROOM <= free, "{cache} does not fit {free}");
        let (got, _) = alloc_shrinking(slots, 6, |n| if n as u64 * ENTRY + kv_reserve + EXPERT_CACHE_HEADROOM <= free { Ok(n) } else { anyhow::bail!("oom") }).unwrap();
        assert_eq!(got, slots);
        let free_after = free - cache;
        let spare = kv_spare_bytes(free_after as usize, 1 << 30, BUDGET, (used + cache) as usize);
        assert!(spare as u64 >= kv_reserve, "stage with {free} free left only {spare} for a KV pool of {kv_reserve}");
    }
}

#[test]
fn each_pipeline_stage_writes_its_own_routing_trace() {
    use specrt::pipeline::stage_trace_path;
    assert_eq!(stage_trace_path("/t/trace.txt", 0, 1), "/t/trace.txt");
    assert_eq!(stage_trace_path("/t/trace.txt", 0, 2), "/t/trace.txt.stage0");
    assert_eq!(stage_trace_path("/t/trace.txt", 1, 2), "/t/trace.txt.stage1");
}

#[test]
fn a_rank_without_its_own_hotlist_file_keeps_the_whole_model_one() {
    let dir = std::env::temp_dir().join(format!("hotlist-part-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let whole = dir.join("m.hotlist").display().to_string();
    std::fs::write(format!("{whole}.rank1"), "{}").unwrap();
    let mut spec = spec();
    spec.runtime.offload.hotlist = Some(whole.clone());
    let of = |rank| specrt::pipeline::offload_part(&spec, "rank", rank, 2).runtime.offload.hotlist.unwrap();
    assert_eq!(of(0), whole);
    assert_eq!(of(1), format!("{whole}.rank1"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn each_card_of_a_split_model_takes_its_own_expert_slots() {
    let mut spec = spec();
    spec.runtime.offload.expert_slots = 7;
    let of = |spec: &Spec, part| specrt::pipeline::offload_part(spec, "rank", part, 2).runtime.offload;
    assert_eq!([of(&spec, 0).expert_slots, of(&spec, 1).expert_slots], [7, 7]);
    spec.runtime.offload.expert_slots_per_part = vec![9];
    assert_eq!([of(&spec, 0).expert_slots, of(&spec, 1).expert_slots], [9, 7]);
    spec.runtime.offload.expert_slots_per_part = vec![9, 5];
    assert_eq!([of(&spec, 0).expert_slots, of(&spec, 1).expert_slots], [9, 5]);
}

#[test]
fn resident_bytes_are_what_the_card_already_holds_not_weights_minus_host_pages() {
    use specrt::offload::device_in_use;
    assert_eq!(device_in_use(98_000_633_856, 84_941_537_280, 5_002_614_006), 13_059_096_576);
    assert_eq!(device_in_use(10, 20, 5_002_614_006), 5_002_614_006);
}

#[test]
fn a_cache_slot_count_from_the_old_sizing_left_stage_one_no_kv_pool() {
    use specrt::runtime::kv_spare_bytes;
    let (free_after, used_with_cache) = (15_847_653_376usize, 101_890_000_000usize - 15_847_653_376usize);
    assert_eq!(kv_spare_bytes(free_after, 1 << 30, 78_000_000_000, used_with_cache), 0);
}

#[test]
fn the_expert_cache_leaves_the_kv_pool_and_scratch_room_inside_the_budget() {
    let mut z = sizing(78_000_000_000, 5_000_000_000);
    z.kv_reserve = 50_000_000;
    let slots = specrt::offload::expert_cache_slots(&z) as u64;
    let used = 5_000_000_000 + slots * 18_800_000 + 50_000_000;
    assert!(used + specrt::offload::EXPERT_CACHE_HEADROOM <= 78_000_000_000, "{used}");
}

#[test]
fn the_expert_cache_never_asks_for_more_than_the_card_has_free() {
    let mut z = sizing(78_000_000_000, 0);
    z.device_free = 40_000_000_000;
    let slots = specrt::offload::expert_cache_slots(&z);
    assert!((slots as u64) * 18_800_000 + specrt::offload::EXPERT_CACHE_HEADROOM <= 40_000_000_000);
    assert!(slots > 384);
}

#[test]
fn a_cache_allocator_that_fails_n_times_ends_at_the_n_th_shrink() {
    let mut asked = Vec::new();
    let (got, slots) = specrt::offload::alloc_shrinking(1000, 6, |n| {
        asked.push(n);
        if asked.len() <= 3 { anyhow::bail!("oom") } else { Ok(n) }
    })
    .unwrap();
    assert_eq!(asked, vec![1000, 800, 640, 512]);
    assert_eq!((got, slots), (512, 512));
}

#[test]
fn an_allocator_that_always_fails_stops_after_one_top_k_pass_and_says_how_far_it_got() {
    let mut asked = Vec::new();
    let err = specrt::offload::alloc_shrinking::<()>(30, 6, |n| {
        asked.push(n);
        anyhow::bail!("oom")
    })
    .unwrap_err();
    assert_eq!(*asked.last().unwrap(), 6);
    assert!(asked.windows(2).all(|w| w[1] < w[0]));
    assert!(format!("{err:#}").contains("6 slots"), "{err:#}");
}

#[test]
fn a_host_budget_split_over_the_stages_never_becomes_the_unlimited_zero() {
    use specrt::storage::stage_host_budget;
    assert_eq!(stage_host_budget(1, 2), 1);
    assert_eq!(stage_host_budget(10, 2), 5);
    assert_eq!(stage_host_budget(0, 2), 0);
}

#[test]
fn the_pinned_budget_is_derived_from_the_free_ram_and_never_exceeds_it() {
    use specrt::offload::{describe_load_failure, pinned_limit};
    for (configured, available, reserve, want) in [(0, 30, 2, 28), (10, 30, 2, 10), (40, 30, 2, 28), (0, 1, 2, 0), (10, 0, 2, 10)] {
        assert_eq!(pinned_limit(configured, available, reserve), want, "{configured} {available} {reserve}");
    }
    let text = describe_load_failure("pinned host pool is full", &[]);
    assert!(text.starts_with("loading weights failed: pinned host pool is full") && !text.contains("0 bytes"), "{text}");
}

#[test]
fn the_expert_cache_leaves_room_for_the_whole_kv_pool_the_engine_allocates() {
    use specrt::offload::kv_reserve_bytes;
    assert_eq!(kv_reserve_bytes(100, 0, 10), 1000);
    assert_eq!(kv_reserve_bytes(100, 799, 10), 8000);
    assert_eq!(kv_reserve_bytes(100, 5, 10), 1000);
}

#[test]
fn an_allocation_failure_names_the_kind_the_bytes_both_cards_and_the_pinned_total() {
    use specrt::offload::{AllocKind, DeviceMemory, describe_alloc_failure};
    let text = describe_alloc_failure(
        AllocKind::DeviceCache,
        18_800_000_000,
        &[DeviceMemory { ordinal: 0, free: 5_000_000_000, total: 97_000_000_000 }, DeviceMemory { ordinal: 1, free: 90_000_000_000, total: 97_000_000_000 }],
        12_000_000_000,
    );
    assert_eq!(text, "device cache allocation of 18800000000 bytes failed; gpu0 free 5000000000 of 97000000000, gpu1 free 90000000000 of 97000000000; pinned host held 12000000000");
    for k in [AllocKind::DeviceWeights, AllocKind::KvPool, AllocKind::PinnedHost] {
        assert!(describe_alloc_failure(k, 1, &[], 0).starts_with(k.label()));
    }
}

#[test]
fn a_failed_cache_allocation_retries_with_fewer_slots_down_to_one_pass() {
    assert_eq!(specrt::offload::shrink_slots(1000, 6), Some(800));
    assert_eq!(specrt::offload::shrink_slots(7, 6), Some(6));
    assert_eq!(specrt::offload::shrink_slots(6, 6), None);
}

#[test]
fn each_stage_sizes_its_expert_cache_from_its_own_weights_and_kv() {
    let a = specrt::offload::expert_cache_slots(&sizing(78_000_000_000, 8_000_000_000));
    let mut z = sizing(78_000_000_000, 4_000_000_000);
    z.kv_reserve = 2_000_000_000;
    let b = specrt::offload::expert_cache_slots(&z);
    assert_eq!(a, ((70_000_000_000 - specrt::offload::EXPERT_CACHE_HEADROOM) / 18_800_000) as usize);
    assert_eq!(b, ((72_000_000_000 - specrt::offload::EXPERT_CACHE_HEADROOM) / 18_800_000) as usize);
    assert_eq!(specrt::offload::expert_cache_slots(&sizing(1, 0)), 6);
    assert_eq!(specrt::offload::expert_cache_slots(&sizing(u64::MAX / 2, 0)), 384 * 40);
}

#[test]
fn the_host_footprint_splits_anonymous_file_and_shared_memory() {
    let text = "Rss:  1000 kB\nAnonymous:  600 kB\nShared_Clean:  300 kB\nShared_Dirty:  50 kB\n";
    let f = specrt::weights::parse_smaps_rollup(text);
    assert_eq!((f.anonymous, f.file, f.shared), (600 * 1024, 400 * 1024, 350 * 1024));
    let own = specrt::weights::host_footprint().unwrap();
    assert!(own.anonymous > 0);
}

#[test]
fn an_auto_sized_kv_pool_never_takes_a_stage_past_its_vram_budget() {
    const GIB: usize = 1 << 30;
    let budget = 40 * GIB as u64;
    for (free, used) in [(96 * GIB, 13 * GIB), (88 * GIB, 20 * GIB), (10 * GIB, 45 * GIB)] {
        let spare = kv_spare_bytes(free, GIB, budget, used);
        assert!(used + spare <= budget as usize || spare == 0, "{used} + {spare} over {budget}");
    }
    assert_eq!(kv_spare_bytes(96 * GIB, GIB, 0, 13 * GIB), 95 * GIB);
}
