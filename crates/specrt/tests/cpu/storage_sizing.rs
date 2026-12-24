use specrt::offload::{EXPERT_CACHE_HEADROOM, SlotSizing, expert_cache_slots};
use specrt::storage::{Card, Dataset, Demand, MachineCaps, MachineTiers, SlotInputs, Tier, expert_slots, plan};

const ENTRY: u64 = 18_800_640;
const BUDGET: u64 = 78_000_000_000;

struct Recorded {
    source: &'static str,
    baseline_free: u64,
    free_at_cache_build: u64,
    resident: u64,
    kv_reserve: u64,
    slots: usize,
}

const RECORDED: [Recorded; 6] = [
    Recorded {
        source: "stage_budget.rs replay of the #1858 failed run, stage 0",
        baseline_free: 98_000_633_856,
        free_at_cache_build: 84_941_537_280,
        resident: 13_059_096_576,
        kv_reserve: 62_390_272,
        slots: 3279,
    },
    Recorded {
        source: "stage_budget.rs replay of the #1858 failed run, stage 1",
        baseline_free: 101_890_000_000,
        free_at_cache_build: 89_730_318_336,
        resident: 12_159_681_664,
        kv_reserve: 48_758_784,
        slots: 3328,
    },
    Recorded {
        source: "scratch/ib1865/server.log line 10, 'expert cache sized' stage 0",
        baseline_free: 97_541_029_888,
        free_at_cache_build: 84_857_585_664,
        resident: 12_683_444_224,
        kv_reserve: 62_390_272,
        slots: 3299,
    },
    Recorded {
        source: "scratch/ib1865/server.log line 14, 'expert cache sized' stage 1",
        baseline_free: 101_367_414_784,
        free_at_cache_build: 89_768_067_072,
        resident: 11_599_347_712,
        kv_reserve: 48_758_784,
        slots: 3357,
    },
    Recorded {
        source: "scratch/ib1954/server-old4.log line 12 (#1954 run, kv_reserve 124,780,544), stage 0",
        baseline_free: 97_856_978_944,
        free_at_cache_build: 84_629_716_992,
        resident: 13_227_261_952,
        kv_reserve: 124_780_544,
        slots: 3267,
    },
    Recorded {
        source: "scratch/ib1954/server-old4.log line 17 (#1954 run, kv_reserve 97,517,568), stage 1",
        baseline_free: 101_281_300_480,
        free_at_cache_build: 89_768_001_536,
        resident: 11_513_298_944,
        kv_reserve: 97_517_568,
        slots: 3359,
    },
];

fn inputs(r: &Recorded) -> SlotInputs {
    SlotInputs {
        explicit: 0,
        vram_budget: BUDGET,
        resident: r.resident,
        staging: 0,
        kv_reserve: r.kv_reserve,
        entry: ENTRY,
        local: 384,
        cached_layers: 20,
        top_k: 6,
        device_free: r.free_at_cache_build,
        headroom: EXPERT_CACHE_HEADROOM,
    }
}

#[test]
fn the_shared_rule_gives_each_recorded_run_the_slots_that_run_logged() {
    for r in &RECORDED {
        assert_eq!(expert_slots(&inputs(r)), r.slots, "{}", r.source);
        assert!(r.baseline_free > r.free_at_cache_build, "{}", r.source);
    }
}

#[test]
fn the_engine_function_is_the_shared_rule() {
    for r in &RECORDED {
        let z = SlotSizing {
            explicit: 0,
            vram_budget: BUDGET,
            resident: r.resident,
            staging: 0,
            kv_reserve: r.kv_reserve,
            entry: ENTRY,
            local: 384,
            cached_layers: 20,
            top_k: 6,
            device_free: r.free_at_cache_build,
        };
        assert_eq!(expert_cache_slots(&z), r.slots, "{}", r.source);
    }
}

#[test]
fn an_explicit_slot_count_and_the_clamps_are_kept() {
    let mut z = inputs(&RECORDED[0]);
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
    for r in &RECORDED {
        let caps = MachineCaps {
            cards: vec![Card { free_bytes: r.free_at_cache_build + r.resident, bandwidth_gbs: Some(1792.0), budget: Some(BUDGET + r.resident - r.resident), context_overhead: 0 }],
            unified: false,
            ram_available: 0,
            vram_reserve: EXPERT_CACHE_HEADROOM,
            ram_reserve: 0,
            nvme_free: 0,
            network_free: 0,
        };
        let tiers = MachineTiers::build(&caps, None);
        let demands = vec![
            Demand::uniform(Dataset::Weights, r.resident, 1, r.resident, 0).on_card(Some(0)),
            Demand::uniform(Dataset::Workspace, r.kv_reserve, 1, 0, 0).on_card(Some(0)),
            Demand::uniform(Dataset::Experts, ENTRY * 384 * 20, 384 * 20, ENTRY * 6 * 20, 0).on_card(Some(0)),
        ];
        let p = plan(&demands, &tiers);
        assert_eq!(p.units_on(Dataset::Experts, Tier::Vram(0)) as usize, r.slots, "{}", r.source);
    }
}
