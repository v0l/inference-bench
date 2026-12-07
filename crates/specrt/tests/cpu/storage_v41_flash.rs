use specrt::anatomy::ModelAnatomy;
use specrt::family::Registry as Families;
use specrt::spec::Spec;
use specrt::storage::{Card, Dataset, MachineCaps, MachineProfile, MachineTiers, PlanParams, Tier, demands, plan};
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
    let a = ModelAnatomy::new(&spec, 0, Some(4096));
    let x = specrt::storage::extras_with_checkpoint(&spec, &structure, 512);
    let d = demands(&a, &x, &PlanParams { ctx: 4096, seqs: 1, prefill_chunk: 512 });

    let experts = d.iter().find(|x| x.dataset == Dataset::Experts).unwrap();
    println!("expert entry bytes planned {} engine {ENTRY}, units {}", experts.unit_bytes, experts.units);
    let caps = MachineCaps { cards: vec![Card { free_bytes: 78 * GB, bandwidth_gbs: Some(1792.0) }, Card { free_bytes: 78 * GB, bandwidth_gbs: Some(1792.0) }], unified: false, ram_available: 24 * GB, vram_reserve: specrt::offload::EXPERT_CACHE_HEADROOM, ram_reserve: 0, nvme_free: 600 * GB, network_free: 0 };
    let p = profile();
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
    let slots_vram = plan.units_on(Dataset::Experts, Tier::Vram(0)) + plan.units_on(Dataset::Experts, Tier::PeerVram(1));
    println!("planned expert slots in vram {slots_vram}; engine 3279 (stage 0) + 3359 (stage 1) = 6638");
    println!("planned vram bytes card0 {} card1 {}; engine GPU0 78.2 GB GPU1 75.0 GB", plan.rows.iter().filter(|r| r.tier == Tier::Vram(0)).map(|r| r.bytes_resident).sum::<u64>(), plan.rows.iter().filter(|r| r.tier == Tier::PeerVram(1)).map(|r| r.bytes_resident).sum::<u64>());
    println!("decode bound {:?}", plan.decode_bound);
    assert!(plan.partial.iter().any(|x| x.dataset == Dataset::Engram), "engram is partial");
    let dust = plan.units_on(Dataset::Engram, Tier::Vram(0)) + plan.units_on(Dataset::Engram, Tier::PeerVram(1));
    let engram_vram: u64 = plan.rows.iter().filter(|r| r.dataset == Dataset::Engram && matches!(r.tier, Tier::Vram(_) | Tier::PeerVram(_))).map(|r| r.bytes_resident).sum();
    println!("engram rows left in vram by the greedy rule: {dust} rows, {engram_vram} bytes (leftover under one expert entry per card)");
    assert!(engram_vram < 2 * experts.unit_bytes, "engram may only take the remainder smaller than one expert");
}
