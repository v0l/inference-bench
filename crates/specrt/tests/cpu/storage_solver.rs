use specrt::family::Registry as Families;
use specrt::options::Profile;
use specrt::placement::{DeviceConfig, LinkConfig};
use specrt::solve::{PlacementRequest, Solved, Target, solve};
use specrt::spec::Spec;
use specrt::storage::{MachineProfile, TierSource};
use std::path::PathBuf;

const GIB: u64 = 1 << 30;
const GB: f64 = 1e9;
const DESKTOP_NVME_GBS: f64 = 12.184625038290054;

fn snapshot() -> Option<PathBuf> {
    let hub = PathBuf::from("/core/Backup/models/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots");
    std::fs::read_dir(hub).ok()?.flatten().map(|e| e.path()).find(|p| p.join("config.json").exists())
}

fn model() -> Option<(Spec, specrt::structure::Structure)> {
    let dir = snapshot()?;
    let config = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &config).ok()?;
    let structure = specrt::structure::Structure::read_dir(&dir).ok()?;
    spec.apply_structure(&structure);
    Some((spec, structure))
}

fn card(i: usize, gib: u64) -> DeviceConfig {
    DeviceConfig {
        name: format!("box/gpu{i}"),
        memory_gib: gib as f64,
        bandwidth_gbs: 1792.0,
        tflops: 500.0,
        ordinal: Some(i),
        address: None,
        reserve_gib: None,
        link: LinkConfig::default(),
        offload: None,
        host: None,
        peer: None,
        wgpu: false,
    }
}

fn profile(nvme: Option<f64>) -> MachineProfile {
    MachineProfile { vram_gbs: Some(1469.0), pinned_h2d_gbs: Some(57.8), pageable_h2d_gbs: Some(28.7), nvme_read_gbs: nvme, ..Default::default() }
}

struct Machine {
    name: &'static str,
    cards: Vec<DeviceConfig>,
    ram: u64,
    nvme_free: u64,
    nvme_gbs: Option<f64>,
}

fn machines() -> Vec<Machine> {
    vec![
        Machine { name: "desktop two cards", cards: vec![card(0, 95), card(1, 95)], ram: 48 * GIB, nvme_free: 700 * GIB, nvme_gbs: Some(DESKTOP_NVME_GBS) },
        Machine {
            name: "24 GB card, 64 GB RAM, 2 TB NVMe (desktop NVMe profile supplied by the test)",
            cards: vec![card(0, 24)],
            ram: 64 * GIB,
            nvme_free: 2000 * GIB,
            nvme_gbs: Some(DESKTOP_NVME_GBS),
        },
        Machine { name: "12 GB card, 46 GB RAM (desktop NVMe profile supplied by the test)", cards: vec![card(0, 12)], ram: 46 * GIB, nvme_free: 800 * GIB, nvme_gbs: Some(DESKTOP_NVME_GBS) },
        Machine { name: "NVMe unmeasured", cards: vec![card(0, 24)], ram: 64 * GIB, nvme_free: 2000 * GIB, nvme_gbs: None },
    ]
}

fn run(spec: &Spec, structure: &specrt::structure::Structure, m: &Machine, nvme_free: u64) -> anyhow::Result<Solved> {
    let source = TierSource { ram_available: m.ram, nvme_free, nvme_path: Some("/nvme/experts".into()), profile: Some(profile(m.nvme_gbs)), structure: Some(structure.clone()) };
    let target = Target { context: Some(8192), memory: None, slots: Some(1) };
    solve(&PlacementRequest { mode: Profile::MaxPerformance, target, pins: Default::default(), devices: &m.cards, spec, tiers: Some(&source) })
}

fn expert_rows(s: &Solved) -> Vec<(String, u64, u64)> {
    s.storage.as_ref().unwrap().rows.iter().filter(|r| r.dataset == "experts").map(|r| (r.tier.clone(), r.units, r.resident_bytes)).collect()
}

#[test]
fn every_machine_gets_a_tiered_plan_with_a_ceiling_derived_from_its_profile() {
    let Some((spec, structure)) = model() else {
        eprintln!("DeepSeek V4.1 Flash 1017 is not in the HF cache, skipped");
        return;
    };
    for m in machines() {
        let s = run(&spec, &structure, &m, m.nvme_free).unwrap_or_else(|e| panic!("{}: {e:#}", m.name));
        let report = s.storage.as_ref().unwrap();
        let rows = expert_rows(&s);
        let total: u64 = rows.iter().map(|r| r.1).sum();
        let anatomy = specrt::anatomy::ModelAnatomy::new(&spec, 0, Some(8192));
        let units: u64 = anatomy.layers.iter().filter(|l| l.moe).count() as u64 * anatomy.moe.as_ref().unwrap().experts as u64;
        println!("{}: {} | {}", m.name, rows.iter().map(|r| format!("{} {}", r.1, r.0)).collect::<Vec<_>>().join(", "), report.decode.note);
        assert_eq!(total, units, "{}: every expert has a tier", m.name);
        let host: u64 = rows.iter().filter(|r| r.0 == "host pinned").map(|r| r.2).sum();
        let nvme: u64 = rows.iter().filter(|r| r.0 == "nvme").map(|r| r.2).sum();
        assert!(host <= m.ram, "{}: host {host} over {}", m.name, m.ram);
        assert!(nvme <= m.nvme_free, "{}", m.name);
        assert!(s.options.contains_key("runtime.offload.vram_budget"), "{}: the engine split is derived", m.name);
        assert!(s.options.contains_key("runtime.offload.host_budget"), "{}", m.name);
        if nvme > 0 {
            assert_eq!(s.options["runtime.offload.nvme_path"], "/nvme/experts", "{}", m.name);
        }
        match m.nvme_gbs {
            None => assert!(report.decode.note.starts_with("unmeasured"), "{}: {}", m.name, report.decode.note),
            Some(gbs) => {
                let moved: u64 = report.rows.iter().filter(|r| r.tier == "nvme").map(|r| r.decode_bytes_per_token).sum();
                let bound = report.decode.tokens_per_second.unwrap();
                assert!(report.decode.note.contains("ceiling, not a prediction"));
                assert!(bound <= 1.0 / (moved as f64 / (gbs * GB)) * 1.001, "{}: {bound} tok/s over {moved} bytes at {gbs} GB/s", m.name);
            }
        }
    }
}

#[test]
fn a_smaller_card_keeps_fewer_experts_in_vram_and_more_on_the_lower_tiers() {
    let Some((spec, structure)) = model() else { return };
    let ms = machines();
    let vram = |m: &Machine| expert_rows(&run(&spec, &structure, m, m.nvme_free).unwrap()).iter().filter(|r| r.0.starts_with("vram") || r.0.starts_with("peer")).map(|r| r.1).sum::<u64>();
    assert!(vram(&ms[1]) > vram(&ms[2]), "24 GB card holds more experts than the 12 GB card");
}

#[test]
fn an_nvme_that_is_too_small_refuses_naming_the_tier_and_the_missing_bytes() {
    let Some((spec, structure)) = model() else { return };
    let m = &machines()[2];
    let err = format!("{:#}", run(&spec, &structure, m, 20 * GIB).unwrap_err());
    println!("{err}");
    assert!(err.contains("NVMe"), "{err}");
    assert!(err.contains("fit on no tier"), "{err}");
    assert!(err.contains("GB of experts"), "{err}");
}

#[test]
fn a_machine_with_no_nvme_folder_names_the_missing_tier() {
    let Some((spec, structure)) = model() else { return };
    let m = &machines()[2];
    let err = format!("{:#}", run(&spec, &structure, m, 0).unwrap_err());
    assert!(err.contains("no NVMe tier"), "{err}");
}

#[test]
fn the_solver_and_the_storage_plan_print_the_same_rows_for_one_machine() {
    let Some((spec, structure)) = model() else { return };
    let m = &machines()[1];
    let a = run(&spec, &structure, m, m.nvme_free).unwrap();
    let b = run(&spec, &structure, m, m.nvme_free).unwrap();
    assert_eq!(a.storage, b.storage);
    let report = a.storage.unwrap();
    let source = TierSource { ram_available: m.ram, nvme_free: m.nvme_free, nvme_path: None, profile: Some(profile(m.nvme_gbs)), structure: Some(structure.clone()) };
    let cards = vec![specrt::storage::Card { free_bytes: (m.cards[0].memory_gib * GIB as f64) as u64, bandwidth_gbs: None, budget: None, context_overhead: 0 }];
    let direct = specrt::storage::machine_plan(&specrt::storage::MachineInput {
        spec: &spec,
        source: &source,
        cards,
        stages: vec![specrt::storage::Stage { card: 0, start: 0, end: spec.layers.count }],
        ctx: 8192,
        seqs: 1,
        mtp: false,
        kv_tokens: None,
    });
    assert_eq!(
        report.rows.iter().map(|r| (r.dataset.clone(), r.tier.clone(), r.units)).collect::<Vec<_>>(),
        direct.report.rows.iter().map(|r| (r.dataset.clone(), r.tier.clone(), r.units)).collect::<Vec<_>>()
    );
}

#[test]
fn only_the_storage_plan_decides_where_bytes_live() {
    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
    let owners = ["storage/plan.rs", "storage/machine.rs", "storage/layers.rs", "storage/sizing.rs"];
    let banned = ["offload_bytes", "offload_bandwidth", "vram_left -=", "host_left -=", "needed > available", "moved > device"];
    let mut found = Vec::new();
    let mut stack = vec![src.clone()];
    while let Some(dir) = stack.pop() {
        for e in std::fs::read_dir(&dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let rel = p.strip_prefix(&src).unwrap().to_string_lossy().to_string();
            if !rel.ends_with(".rs") || owners.contains(&rel.as_str()) || rel == "placement.rs" {
                continue;
            }
            let text = std::fs::read_to_string(&p).unwrap();
            for b in banned {
                if text.contains(b) {
                    found.push(format!("{rel}: {b}"));
                }
            }
        }
    }
    assert!(found.is_empty(), "a second placement rule outside storage::plan: {found:?}");
    let placement = std::fs::read_to_string(src.join("placement.rs")).unwrap();
    assert!(!placement.contains("offload_bytes") && !placement.contains("moved > device"), "placement.rs re-fits offload");
}
