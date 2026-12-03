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
    assert_eq!(slots, 78_000_000_000 / 18_800_000);
    assert!(slots > 384);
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
    assert_eq!(a, 70_000_000_000 / 18_800_000);
    assert_eq!(b, 72_000_000_000 / 18_800_000);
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
