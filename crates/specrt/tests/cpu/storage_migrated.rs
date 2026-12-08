use specrt::pipeline::with_stage_host_budget;
use specrt::runtime::kv_spare_bytes;
use specrt::storage::{kv_spare, row_cache_bytes, stage_host_budget};

#[test]
fn the_kv_spare_rule_keeps_the_values_the_engine_gave_for_the_recorded_runs() {
    let cases = [
        (15_847_653_376usize, 1usize << 30, 78_000_000_000u64, 86_152_346_624usize, 0usize),
        (84_941_537_280, 1 << 30, 78_000_000_000, 13_059_096_576, 64_940_903_424),
        (89_730_318_336, 1 << 30, 0, 12_159_681_664, 88_656_576_512),
        (1 << 30, 2 << 30, 78_000_000_000, 0, 0),
    ];
    for (free, headroom, budget, used, want) in cases {
        assert_eq!(kv_spare(free, headroom, budget, used), want);
        assert_eq!(kv_spare_bytes(free, headroom, budget, used), want);
    }
}

#[test]
fn the_failed_two_card_run_leaves_stage_one_no_kv_pool_under_the_old_sizing_and_some_under_the_new() {
    assert_eq!(kv_spare(15_847_653_376, 1 << 30, 78_000_000_000, 101_890_000_000 - 15_847_653_376), 0);
    assert!(kv_spare(15_847_653_376, 1 << 30, 78_000_000_000, 60_000_000_000) > 0);
}

#[test]
fn the_stage_host_budget_splits_evenly_and_leaves_zero_and_one_stage_alone() {
    assert_eq!(stage_host_budget(24_000_000_000, 2), 12_000_000_000);
    assert_eq!(stage_host_budget(24_000_000_000, 1), 24_000_000_000);
    assert_eq!(stage_host_budget(0, 2), 0);
    assert_eq!(stage_host_budget(u64::MAX, 2), u64::MAX / 2);
    let mut spec = specrt::spec::Spec::from_hf_config(&std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-qwen3.5/config.json")).unwrap()).unwrap();
    spec.runtime.offload.host_budget = 24_000_000_000;
    let total: u64 = (0..2).map(|_| with_stage_host_budget(&spec, 2).runtime.offload.host_budget).sum();
    assert_eq!(total, 24_000_000_000);
}

#[test]
fn the_engram_row_cache_is_row_cache_mb_per_table() {
    assert_eq!(row_cache_bytes(512, 1), 512 << 20);
    assert_eq!(row_cache_bytes(512, 2), 1 << 30);
    assert_eq!(row_cache_bytes(0, 2), 0);
}
