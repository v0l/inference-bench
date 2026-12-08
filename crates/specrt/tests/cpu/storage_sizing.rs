use specrt::offload::{EXPERT_CACHE_HEADROOM, SlotSizing, expert_cache_slots};
use specrt::storage::{Card, Dataset, Demand, MachineCaps, MachineTiers, SlotInputs, Tier, expert_slots, plan};

const ENTRY: u64 = 18_800_640;
const BUDGET: u64 = 78_000_000_000;

struct Stage {
    baseline_free: u64,
    resident: u64,
    kv_reserve: u64,
    slots: usize,
}

const STAGES: [Stage; 2] = [
    Stage { baseline_free: 98_000_633_856, resident: 13_059_096_576, kv_reserve: 62_390_272, slots: 3279 },
    Stage { baseline_free: 101_890_000_000, resident: 11_570_000_000, kv_reserve: 48_758_784, slots: 3359 },
];

fn inputs(s: &Stage) -> SlotInputs {
    SlotInputs { explicit: 0, vram_budget: BUDGET, resident: s.resident, staging: 0, kv_reserve: s.kv_reserve, entry: ENTRY, local: 384, cached_layers: 20, top_k: 6, device_free: s.baseline_free - s.resident, headroom: EXPERT_CACHE_HEADROOM }
}

#[test]
fn the_shared_rule_reproduces_the_1858_and_1864_slot_counts_exactly() {
    for s in &STAGES {
        assert_eq!(expert_slots(&inputs(s)), s.slots);
    }
}

#[test]
fn the_engine_function_is_the_shared_rule() {
    for s in &STAGES {
        let z = SlotSizing { explicit: 0, vram_budget: BUDGET, resident: s.resident, staging: 0, kv_reserve: s.kv_reserve, entry: ENTRY, local: 384, cached_layers: 20, top_k: 6, device_free: s.baseline_free - s.resident };
        assert_eq!(expert_cache_slots(&z), s.slots);
    }
}

#[test]
fn an_explicit_slot_count_and_the_clamps_are_kept() {
    let mut z = inputs(&STAGES[0]);
    z.explicit = 100;
    assert_eq!(expert_slots(&z), 100);
    z.explicit = 1_000_000;
    assert_eq!(expert_slots(&z), 384 * 20);
    z.explicit = 0;
    z.vram_budget = 0;
    assert_eq!(expert_slots(&z), 6);
}

#[test]
fn the_planner_places_the_same_slot_count_as_the_engine_rule_from_the_same_inputs() {
    for s in &STAGES {
        let caps = MachineCaps { cards: vec![Card { free_bytes: s.baseline_free, bandwidth_gbs: Some(1792.0), budget: Some(BUDGET), context_overhead: 0 }], unified: false, ram_available: 0, vram_reserve: EXPERT_CACHE_HEADROOM, ram_reserve: 0, nvme_free: 0, network_free: 0 };
        let tiers = MachineTiers::build(&caps, None);
        let demands = vec![
            Demand::uniform(Dataset::Weights, s.resident, 1, s.resident, 0).on_card(Some(0)),
            Demand::uniform(Dataset::Workspace, s.kv_reserve, 1, 0, 0).on_card(Some(0)),
            Demand::uniform(Dataset::Experts, ENTRY * 384 * 20, 384 * 20, ENTRY * 6 * 20, 0).on_card(Some(0)),
        ];
        let p = plan(&demands, &tiers);
        assert_eq!(p.units_on(Dataset::Experts, Tier::Vram(0)) as usize, s.slots);
    }
}
