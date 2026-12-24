use specrt::offload::{OffloadPlan, OffloadSettings, Tier, plan_layers};
use specrt::storage::{Dataset, layer_stream_plan};

fn reference(layer_bytes: &[u64], always: u64, s: &OffloadSettings, host_staging: u64) -> Vec<Tier> {
    let n = layer_bytes.len();
    let staging = layer_bytes.iter().copied().max().unwrap_or(0) * (s.prefetch_depth.max(1) as u64 + 1);
    let mut vram_left = s.vram_budget - always - staging;
    let mut host_left = s.host_budget.saturating_sub(host_staging);
    let mut order: Vec<usize> = (0..n).collect();
    if n > 1 {
        order = vec![0, n - 1].into_iter().chain(1..n - 1).collect();
    }
    let mut tiers = vec![Tier::Nvme; n];
    for &l in &order {
        let b = layer_bytes[l];
        if b <= vram_left {
            vram_left -= b;
            tiers[l] = Tier::Vram;
        } else if b <= host_left {
            host_left -= b;
            tiers[l] = Tier::Host;
        }
    }
    tiers
}

fn tiers_of(p: &OffloadPlan) -> Vec<Tier> {
    p.layers.iter().map(|l| l.tier).collect()
}

fn settings(vram: u64, host: u64, depth: usize) -> OffloadSettings {
    OffloadSettings { vram_budget: vram, host_budget: host, prefetch_depth: depth, ..Default::default() }
}

#[test]
fn tiny_fixture_layers_place_as_the_engine_did() {
    let layers = vec![1_048_576u64; 8];
    for (vram, host) in [(64 << 20, u64::MAX), (4 << 20, u64::MAX), (4 << 20, 3 << 20), (4 << 20, 0), (3 << 20, 2 << 20)] {
        let s = settings(vram, host, 1);
        let p = plan_layers(&layers, 0, &s, 0).unwrap();
        let staging = p.host_staging_bytes;
        assert_eq!(tiers_of(&p), reference(&layers, 0, &s, staging), "vram {vram} host {host}");
    }
}

#[test]
fn v41_two_card_stage_layers_place_as_the_engine_did() {
    let recorded = [(13_059_096_576u64, 62_390_272u64), (12_159_681_664, 48_758_784)];
    for (resident, kv) in recorded {
        let per_layer = resident / 20;
        let layers = vec![per_layer; 20];
        for vram in [78_000_000_000u64, 3 * per_layer, 11 * per_layer + kv] {
            let s = settings(vram, 12_000_000_000, 1);
            let p = plan_layers(&layers, 0, &s, 0).unwrap();
            assert_eq!(tiers_of(&p), reference(&layers, 0, &s, p.host_staging_bytes), "vram {vram}");
        }
    }
}

#[test]
fn offload_plan_totals_equal_the_storage_plan_rows() {
    let layers = vec![10_000u64; 10];
    let s = settings(60_000, 30_000, 2);
    let p = plan_layers(&layers, 5_000, &s, 0).unwrap();
    let rows = layer_stream_plan(&layers, s.vram_budget - 5_000 - p.staging_bytes, s.host_budget.saturating_sub(p.host_staging_bytes));
    assert_eq!(p.host_bytes, rows.resident(Dataset::Weights, specrt::storage::Tier::HostPinned));
    assert_eq!(p.vram_bytes - 5_000 - p.staging_bytes, rows.resident(Dataset::Weights, specrt::storage::Tier::Vram(0)));
}

#[test]
fn uneven_layers_differ_from_the_old_greedy_by_a_bounded_amount() {
    let layers: Vec<u64> = (0..24).map(|i| if i % 6 == 0 { 30_000 } else { 10_000 }).collect();
    let s = settings(150_000, 50_000, 1);
    let p = plan_layers(&layers, 0, &s, 0).unwrap();
    let old = reference(&layers, 0, &s, p.host_staging_bytes);
    let count = |t: &[Tier], k: Tier| t.iter().filter(|x| **x == k).count();
    let new = tiers_of(&p);
    let moved = new.iter().zip(&old).filter(|(a, b)| a != b).count();
    println!("uneven: vram {} vs {}, host {} vs {}, layers that moved {moved}", count(&new, Tier::Vram), count(&old, Tier::Vram), count(&new, Tier::Host), count(&old, Tier::Host));
    assert!(count(&new, Tier::Vram) <= count(&old, Tier::Vram));
    assert!(p.vram_bytes <= s.vram_budget);
    assert!(count(&old, Tier::Vram) - count(&new, Tier::Vram) <= 2, "the plan uses the mean layer size, so it may place up to two fewer large layers in vram than the greedy fit");
}

mod v41 {
    use specrt::anatomy::ModelAnatomy;
    use specrt::family::Registry as Families;
    use specrt::offload::{EXPERT_CACHE_HEADROOM, SlotSizing, expert_cache_slots};
    use specrt::spec::Spec;
    use specrt::storage::{Card, Dataset, MachineCaps, MachineTiers, PlanParams, Stage, Tier, demands, extras_with_checkpoint, plan};

    const ENTRY: u64 = 18_800_640;
    const BUDGET: u64 = 78_000_000_000;
    const RECORDED: [(u64, u64, u64, u64, u64); 2] = [(98_000_633_856, 84_941_537_280, 13_059_096_576, 62_390_272, 3279), (101_890_000_000, 89_730_318_336, 12_159_681_664, 48_758_784, 3328)];

    fn planned_slots() -> Option<[u64; 2]> {
        let hub = std::path::PathBuf::from("/core/Backup/models/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots");
        let dir = std::fs::read_dir(hub).ok()?.flatten().map(|e| e.path()).find(|p| p.join("config.json").exists())?;
        let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &config).unwrap();
        let structure = specrt::structure::Structure::read_dir(&dir).unwrap();
        spec.apply_structure(&structure);
        let a = ModelAnatomy::new(&spec, 0, Some(2048));
        let x = extras_with_checkpoint(&spec, &structure, 2048);
        let mut params = PlanParams::new(2048, 1, 2048);
        params.stages = vec![Stage { card: 0, start: 0, end: 20 }, Stage { card: 1, start: 20, end: 40 }];
        let d = demands(&a, &x, &params);
        let caps = MachineCaps {
            cards: RECORDED.iter().map(|r| Card { free_bytes: r.0, bandwidth_gbs: Some(1792.0), budget: Some(BUDGET), context_overhead: 0 }).collect(),
            unified: false,
            ram_available: 24_000_000_000,
            vram_reserve: EXPERT_CACHE_HEADROOM,
            ram_reserve: 0,
            nvme_free: 0,
            network_free: 0,
        };
        let p = plan(&d, &MachineTiers::build(&caps, None));
        Some([p.units_on(Dataset::Experts, Tier::Vram(0)), p.units_on(Dataset::Experts, Tier::PeerVram(1))])
    }

    #[test]
    fn plan_and_engine_disagree_on_v41_expert_slots_by_a_stated_amount() {
        let Some(planned) = planned_slots() else { return };
        for (i, r) in RECORDED.iter().enumerate() {
            let engine = expert_cache_slots(&SlotSizing {
                explicit: 0,
                vram_budget: BUDGET,
                resident: r.2,
                staging: 0,
                kv_reserve: r.3,
                entry: ENTRY,
                local: 384,
                cached_layers: 20,
                top_k: 6,
                device_free: r.1,
            }) as u64;
            assert_eq!(engine, r.4);
            println!("stage {i}: planned {} engine {engine}, plan higher by {} slots", planned[i], planned[i] - engine);
        }
        assert_eq!(planned, [3468, 3502], "without the profile's tiny fixture overhead (37.8 MB, two slots) the plan gives 3468 and 3502; with it 3466 and 3500");
    }
}
