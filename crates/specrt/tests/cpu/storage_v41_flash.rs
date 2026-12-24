use specrt::anatomy::ModelAnatomy;
use specrt::family::Registry as Families;
use specrt::spec::Spec;
use specrt::storage::{Card, Dataset, MachineCaps, MachineProfile, MachineTiers, PlanParams, Stage, Tier, demands, plan};
use std::path::PathBuf;

const GB: u64 = 1_000_000_000;
const ENTRY: u64 = 18_800_640;

fn snapshot() -> Option<PathBuf> {
    let hub = PathBuf::from("/core/Backup/models/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots");
    std::fs::read_dir(hub).ok()?.flatten().map(|e| e.path()).find(|p| p.join("config.json").exists())
}

fn profile() -> Option<MachineProfile> {
    MachineProfile::load(&MachineProfile::default_path()).ok().flatten()
}

#[test]
fn v41_flash_two_card_plan_against_the_1858_and_1864_runs() {
    let Some(dir) = snapshot() else {
        eprintln!("DeepSeek V4.1 Flash is not in the HF cache, skipped");
        return;
    };
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &config).unwrap();
    let structure = specrt::structure::Structure::read_dir(&dir).unwrap();
    spec.apply_structure(&structure);
    let a = ModelAnatomy::new(&spec, 0, Some(2048));
    let x = specrt::storage::extras_with_checkpoint(&spec, &structure, 2048);
    let mut params = PlanParams::new(2048, 1, 2048);
    params.stages = vec![Stage { card: 0, start: 0, end: 20 }, Stage { card: 1, start: 20, end: 40 }];
    let d = demands(&a, &x, &params);
    for (i, st) in params.stages.iter().enumerate() {
        let kv: u64 = d.iter().filter(|x| x.card == Some(st.card) && matches!(x.dataset, Dataset::KvFull | Dataset::KvWindow | Dataset::KvCompressed)).map(|x| x.bytes_total).sum();
        println!("stage {i} kv planned at ctx 2048 {kv}; engine kv_reserve {}", [62_390_272u64, 48_758_784][i]);
    }

    let experts = d.iter().find(|x| x.dataset == Dataset::Experts).unwrap();
    println!("expert entry bytes planned {} engine {ENTRY}, units {}", experts.unit_bytes, experts.units);
    let baseline = [98_000_633_856u64, 101_890_000_000];
    let caps = MachineCaps {
        cards: baseline.iter().map(|&b| Card { free_bytes: b, bandwidth_gbs: Some(1792.0), budget: Some(78 * GB), context_overhead: 0 }).collect(),
        unified: false,
        ram_available: 24 * GB,
        vram_reserve: specrt::offload::EXPERT_CACHE_HEADROOM,
        ram_reserve: 0,
        nvme_free: 0,
        network_free: 0,
    };
    let p = profile();
    let caps = MachineCaps { nvme_free: p.as_ref().map_or(0, |p| p.nvme_path.as_ref().map_or(0, |d| specrt::sessions::available_bytes(std::path::Path::new(d)))), ..caps };
    let mut caps = caps;
    for (i, c) in caps.cards.iter_mut().enumerate() {
        c.context_overhead = p.as_ref().and_then(|p| p.overhead_of(i)).unwrap_or(0);
    }
    println!("profile present {}", p.is_some());
    let tiers = MachineTiers::build(&caps, p.as_ref());
    let plan = plan(&d, &tiers);

    println!("{:<18} {:<14} {:>14} {:>14} {:>7}", "dataset", "tier", "resident", "total", "frac");
    for r in &plan.rows {
        println!("{:<18} {:<14} {:>14} {:>14} {:>7.3}", r.dataset.label(), r.tier.label(), r.bytes_resident, r.bytes_total, r.fraction);
    }
    for pl in &plan.partial {
        println!("{}", pl.summary);
    }
    let slots_vram = plan.units_on_card(Dataset::Experts, 0) + plan.units_on_card(Dataset::Experts, 1);
    println!("planned expert slots card0 {} card1 {}; engine 3279 (stage 0) and 3359 (stage 1)", plan.units_on(Dataset::Experts, Tier::Vram(0)), plan.units_on(Dataset::Experts, Tier::PeerVram(1)));
    let _ = slots_vram;
    println!("planned vram bytes card0 {} card1 {}; engine GPU0 78.2 GB GPU1 75.0 GB", plan.bytes_on_card(0), plan.bytes_on_card(1));
    let non_expert = |c: usize| plan.bytes_on_card(c) - plan.rows.iter().filter(|r| r.dataset == Dataset::Experts && r.tier.card() == Some(c)).map(|r| r.bytes_resident).sum::<u64>();
    println!("planned non expert bytes on card0 {} card1 {}", non_expert(0), non_expert(1));
    let (s0, s1) = (plan.units_on(Dataset::Experts, Tier::Vram(0)), plan.units_on(Dataset::Experts, Tier::PeerVram(1)));
    let engine_slots = [3279u64, 3328];
    let engine_resident_and_kv = [13_059_096_576u64 + 62_390_272, 12_159_681_664 + 48_758_784];
    for (card, planned) in [(0usize, s0), (1usize, s1)] {
        let unmodelled_measured = engine_resident_and_kv[card] - non_expert(card);
        let extra = (planned - engine_slots[card].min(planned)) * ENTRY;
        println!(
            "card {card}: planned {planned} engine {} extra slots {} bytes {extra} recorded engine resident plus kv minus planned non expert {unmodelled_measured}",
            engine_slots[card],
            planned - engine_slots[card].min(planned)
        );
        assert!(planned >= engine_slots[card], "card {card}: planned {planned} under the engine's {}", engine_slots[card]);
        assert!(extra <= unmodelled_measured, "card {card}: {extra} extra bytes exceed the recorded unmodelled {unmodelled_measured}");
    }
    let host_per_stage: Vec<u64> =
        (0..2).map(|c| plan.rows.iter().filter(|r| r.tier == Tier::HostPinned && r.card == Some(c) && r.dataset == Dataset::Experts).map(|r| r.bytes_resident).sum()).collect();
    println!("host pinned experts per stage {host_per_stage:?}; engine 12 GB per stage");
    assert!(host_per_stage.iter().all(|b| *b <= 12 * GB));
    assert!(s0.abs_diff(s1) < 100, "cards are balanced: {s0} {s1}");
    assert!(plan.partial.iter().any(|x| x.dataset == Dataset::Engram), "engram is partial");
    let dust = plan.units_on(Dataset::Engram, Tier::Vram(0)) + plan.units_on(Dataset::Engram, Tier::PeerVram(1));
    let engram_vram: u64 = plan.rows.iter().filter(|r| r.dataset == Dataset::Engram && matches!(r.tier, Tier::Vram(_) | Tier::PeerVram(_))).map(|r| r.bytes_resident).sum();
    println!("engram rows left in vram by the greedy rule: {dust} rows, {engram_vram} bytes (leftover under one expert entry per card)");
    assert!(engram_vram < 2 * experts.unit_bytes, "engram may only take the remainder smaller than one expert");
}
