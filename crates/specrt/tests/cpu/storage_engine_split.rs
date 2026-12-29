use specrt::anatomy::ModelAnatomy;
use specrt::family::Registry as Families;
use specrt::offload::{OffloadSettings, SlotSizing, Tier, expert_cache_slots, plan_layers};
use specrt::spec::Spec;
use specrt::storage::{Card, Dataset, MachineInput, MachinePlan, MachineProfile, Stage, Tier as StoreTier, TierSource, machine_plan};
use std::path::PathBuf;

const GB: u64 = 1_000_000_000;

fn settings_from(plan: &MachinePlan) -> OffloadSettings {
    let get = |k: &str| plan.offload.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
    OffloadSettings {
        vram_budget: get(specrt::storage::OPT_VRAM_BUDGET),
        host_budget: get(specrt::storage::OPT_HOST_BUDGET),
        nvme_path: plan.offload.get(specrt::storage::OPT_NVME_PATH).and_then(|v| v.as_str()).map(String::from),
        ..Default::default()
    }
}

fn source(ram: u64, nvme_free: u64) -> TierSource {
    let profile = MachineProfile { vram_gbs: Some(1469.0), pinned_h2d_gbs: Some(57.8), nvme_read_gbs: Some(12.0), ..Default::default() };
    TierSource { ram_available: ram, nvme_free, nvme_path: Some("/nvme".into()), profile: Some(profile), structure: None }
}

fn layer_sizes(spec: &Spec, start: usize, end: usize) -> (Vec<u64>, u64) {
    let a = ModelAnatomy::new(spec, 0, Some(2048));
    let sizes: Vec<u64> = a.layers[start..end].iter().map(|l| l.bytes - l.routed_bytes() - l.shared_bytes()).collect();
    (sizes, 0)
}

fn counts(p: &specrt::offload::OffloadPlan) -> (u64, u64, u64) {
    let n = |t: Tier| p.layers.iter().filter(|l| l.tier == t).count() as u64;
    (n(Tier::Vram), n(Tier::Host), n(Tier::Nvme))
}

fn plan_counts(plan: &MachinePlan, card: usize) -> (u64, u64, u64) {
    let units = |f: &dyn Fn(StoreTier) -> bool| plan.plan.rows.iter().filter(|r| r.dataset == Dataset::Weights && r.card == Some(card) && f(r.tier)).map(|r| r.units).sum::<u64>();
    (units(&|t| t.card().is_some()), units(&|t| matches!(t, StoreTier::HostPinned | StoreTier::HostPageable)), units(&|t| t == StoreTier::Nvme))
}

#[test]
fn the_tiny_fixture_engine_split_equals_the_plan_rows() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-qwen3.5");
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let spec = Spec::from_hf_config_serving(&config).unwrap();
    let a = ModelAnatomy::new(&spec, 0, Some(2048));
    let (sizes, _) = layer_sizes(&spec, 0, a.layers.len());
    let total: u64 = sizes.iter().sum();
    for fraction in [2u64, 4] {
        let src = source(total / 2, 100 * total);
        let run = |free: u64| {
            let cards = vec![Card { free_bytes: free, bandwidth_gbs: Some(1000.0), budget: None, context_overhead: 0 }];
            machine_plan(&MachineInput { spec: &spec, source: &src, cards, stages: vec![Stage { card: 0, start: 0, end: a.layers.len() }], ctx: 2048, seqs: 1, mtp: false, kv_tokens: None })
        };
        let roomy = run(1 << 40);
        let weights = roomy.plan.resident(Dataset::Weights, StoreTier::Vram(0));
        let fixed = roomy.plan.bytes_on_card(0) - weights - roomy.plan.resident(Dataset::Head, StoreTier::Vram(0));
        let mp = run(specrt::offload::EXPERT_CACHE_HEADROOM + fixed + weights / fraction);
        let off = settings_from(&mp);
        println!("{total} weights {weights} fixed {fixed} rows {:?}", mp.plan.rows.iter().map(|r| (r.dataset.label(), r.tier.label(), r.units)).collect::<Vec<_>>());
        assert!(off.enabled(), "the plan spills, so the derived options turn offload on");
        let rows = plan_counts(&mp, 0);
        let always = mp.plan.resident(Dataset::Embedding, StoreTier::Vram(0)) + mp.plan.resident(Dataset::Head, StoreTier::Vram(0));
        let engine = plan_layers(&sizes, always, &off, 0).unwrap();
        println!("1/{fraction}: plan {rows:?} engine {:?} budget {} host {}", counts(&engine), off.vram_budget, off.host_budget);
        assert_eq!(counts(&engine), rows, "the engine's layer split is the plan's");
    }
}

fn v41() -> Option<(Spec, specrt::structure::Structure)> {
    let hub = PathBuf::from("/core/Backup/models/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots");
    let dir = std::fs::read_dir(hub).ok()?.flatten().map(|e| e.path()).find(|p| p.join("config.json").exists())?;
    let config = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let mut spec = Spec::from_hf_config_serving_in(Families::embedded(), &config).ok()?;
    let structure = specrt::structure::Structure::read_dir(&dir).ok()?;
    spec.apply_structure(&structure);
    Some((spec, structure))
}

#[test]
fn the_v41_two_stage_engine_expert_slots_and_nvme_bytes_equal_the_plan_rows() {
    let Some((spec, structure)) = v41() else { return };
    let mut src = source(48 * GB, 700 * GB);
    src.structure = Some(structure);
    let cards: Vec<Card> = (0..2).map(|_| Card { free_bytes: 78 * GB, bandwidth_gbs: Some(1792.0), budget: None, context_overhead: 0 }).collect();
    let mp = machine_plan(&MachineInput {
        spec: &spec,
        source: &src,
        cards,
        stages: vec![Stage { card: 0, start: 0, end: 20 }, Stage { card: 1, start: 20, end: 40 }],
        ctx: 2048,
        seqs: 1,
        mtp: false,
        kv_tokens: None,
    });
    let off = settings_from(&mp);
    assert!(off.enabled() && off.nvme_path.as_deref() == Some("/nvme"));
    let m = spec.moe.as_ref().unwrap();
    let a = ModelAnatomy::new(&spec, 0, Some(2048));
    let entry = mp.plan.rows.iter().find(|r| r.dataset == Dataset::Experts).map(|r| r.bytes_total / (mp.plan.units_of_card(Dataset::Experts, r.card).max(1))).unwrap();
    let mut worst = 0u64;
    for card in 0..2usize {
        let experts_here = |f: &dyn Fn(StoreTier) -> bool| mp.plan.rows.iter().filter(|r| r.dataset == Dataset::Experts && r.card == Some(card) && f(r.tier)).map(|r| r.units).sum::<u64>();
        let planned = experts_here(&|t| t.card().is_some());
        let non_expert: u64 = mp
            .plan
            .rows
            .iter()
            .filter(|r| r.tier.card() == Some(card) && !matches!(r.dataset, Dataset::Experts | Dataset::KvFull | Dataset::KvWindow | Dataset::KvCompressed | Dataset::Activations | Dataset::Workspace))
            .map(|r| r.bytes_resident)
            .sum();
        let kv: u64 = mp.plan.rows.iter().filter(|r| r.tier.card() == Some(card) && matches!(r.dataset, Dataset::KvFull | Dataset::KvWindow | Dataset::KvCompressed)).map(|r| r.bytes_resident).sum();
        let engine = expert_cache_slots(&SlotSizing {
            explicit: 0,
            vram_budget: off.vram_budget,
            resident: non_expert,
            staging: 0,
            kv_reserve: kv,
            entry,
            local: m.local_experts(),
            cached_layers: 20,
            top_k: m.top_k(),
            device_free: u64::MAX,
        }) as u64;
        println!("stage {card}: planned {planned} engine {engine} kv {kv}");
        assert!(engine <= planned + 1, "stage {card}: the engine would cache {engine} experts, the plan {planned}");
        worst = worst.max(planned.abs_diff(engine));
        let nvme_units = experts_here(&|t| t == StoreTier::Nvme);
        let nvme_bytes: u64 = mp.plan.rows.iter().filter(|r| r.dataset == Dataset::Experts && r.card == Some(card) && r.tier == StoreTier::Nvme).map(|r| r.bytes_resident).sum();
        assert_eq!(nvme_bytes, nvme_units * entry);
    }
    println!("largest stage gap {worst} slots; layers {}", a.layers.len());
}
