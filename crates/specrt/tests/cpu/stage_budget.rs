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
