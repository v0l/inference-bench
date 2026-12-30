#[path = "../common/sized_pack.rs"]
mod sized_pack;

use sized_pack::SizedPack;
use specrt::options::Profile;
use specrt::placement::{DeviceConfig, LinkConfig};
use specrt::solve::{PIN_POOL, PIN_SLOTS, PlacementRequest, Solved, Target, solve_on};
use specrt::spec::Spec;
use specrt::storage::{Card, Dataset, Demand, MachineCaps, MachineInput, MachinePlan, MachineTiers, Stage, Tier, TierSource, machine_plan, plan};

const CARD: u64 = 96 << 30;
const RAM: u64 = 60 << 30;
const DISK: u64 = 4 << 40;

fn spec(pack: &SizedPack) -> Spec {
    specrt::engine::resolve_spec(pack.file.to_str().unwrap()).unwrap()
}

fn planned(spec: &Spec, cards: usize) -> MachinePlan {
    let n = spec.layers.count;
    let stages = (0..cards).map(|c| Stage { card: c, start: n * c / cards, end: n * (c + 1) / cards }).collect();
    let cards = vec![Card { free_bytes: CARD, bandwidth_gbs: None, budget: None, context_overhead: 0 }; cards];
    let source = TierSource { ram_available: RAM, nvme_free: DISK, ..Default::default() };
    machine_plan(&MachineInput { spec, source: &source, cards, stages, ctx: 8192, seqs: 1, mtp: false, kv_tokens: None })
}

fn resident(p: &MachinePlan, dataset: Dataset) -> u64 {
    p.plan.rows.iter().filter(|r| r.dataset == dataset).map(|r| r.bytes_resident).sum()
}

fn solved(spec: &Spec, cards: usize) -> Solved {
    let devices: Vec<DeviceConfig> = (0..cards)
        .map(|i| DeviceConfig {
            name: format!("box/gpu{i}"),
            memory_gib: 96.0,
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
        })
        .collect();
    let source = TierSource { ram_available: RAM, nvme_free: DISK, ..Default::default() };
    let target = Target { context: Some(8192), memory: None, slots: Some(1) };
    let request = PlacementRequest { mode: Profile::MaxPerformance, target, pins: Default::default(), devices: &devices, spec, tiers: Some(&source) };
    solve_on(&request, &[specrt::codegen::default_target()]).unwrap()
}

const USER_FREE: [u64; 2] = [98_111_455_232, 98_065_907_712];
const USER_RAM: u64 = 34_181_931_008;
const USER_POOL: u64 = 56_908_316_672;

fn user_solve(spec: &Spec, source: &TierSource) -> anyhow::Result<Solved> {
    user_solve_on(USER_FREE, spec, source)
}

fn user_cards(free: [u64; 2]) -> Vec<DeviceConfig> {
    free
        .iter()
        .enumerate()
        .map(|(i, &free)| DeviceConfig {
            name: format!("box/gpu{i}"),
            memory_gib: free as f64 / (1u64 << 30) as f64,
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
        })
        .collect()
}

fn user_solve_on(free: [u64; 2], spec: &Spec, source: &TierSource) -> anyhow::Result<Solved> {
    let devices = user_cards(free);
    let pins = [(PIN_POOL.to_string(), serde_json::json!(USER_POOL)), (PIN_SLOTS.to_string(), serde_json::json!(8))].into_iter().collect();
    let target = Target { context: Some(262_144), memory: None, slots: Some(8) };
    let request = PlacementRequest { mode: Profile::MaxPerformance, target, pins, devices: &devices, spec, tiers: Some(source) };
    solve_on(&request, &[specrt::codegen::default_target()])
}

fn user_source(disk_free: u64) -> TierSource {
    TierSource { ram_available: USER_RAM, nvme_free: disk_free, nvme_path: Some("/disk/spill".into()), ..Default::default() }
}

#[test]
fn the_v41_pack_load_that_filled_the_host_pool_is_planned_without_a_spill_copy() {
    let pack = SizedPack::new("user-4230");
    let spec = spec(&pack);
    let s = user_solve(&spec, &user_source(4 << 40)).unwrap();
    assert!(s.shortfall.is_none(), "{:?}", s.shortfall);
    let host = s.options[specrt::storage::OPT_HOST_BUDGET].as_u64().unwrap();
    let experts = pack.section("experts");
    assert!(experts / s.placement.stages.len() as u64 > host / s.placement.stages.len() as u64);
    assert_eq!(s.options.get(specrt::storage::OPT_NVME_PATH), None, "{:?}", s.options);
    let kv: u64 = s.storage.as_ref().unwrap().rows.iter().filter(|r| r.dataset.starts_with("kv")).map(|r| r.total_bytes).sum();
    assert!(kv <= USER_POOL + USER_POOL / 20, "the plan holds {kv} bytes of KV for a pool of {USER_POOL}");
    assert_eq!(s.placement.stages.len(), 2, "{}", s.log_line());
}

#[test]
fn a_server_config_without_a_placement_spreads_a_pack_over_every_card() {
    let pack = SizedPack::new("no-placement-4285");
    let spec = spec(&pack);
    let cards: Vec<DeviceConfig> = user_cards(USER_FREE).into_iter().map(|d| DeviceConfig { ordinal: None, ..d }).collect();
    let opts = specrt::serve::ServeOptions { max_model_len: Some(262_144), max_num_seqs: 8, placement: Some(Default::default()), ..Default::default() };
    let s = specrt::solve::for_machine(&spec, &opts, &cards).unwrap().expect("a pack no card holds is planned");
    assert_eq!(s.placement.stages.len(), 2, "{}", s.log_line());
    assert!(s.options[specrt::storage::OPT_VRAM_BUDGET].as_u64().unwrap() > 0, "{:?}", s.options);
    assert!(!s.fallbacks.is_empty(), "a failed allocation has a next placement to try");

    let mut runtime = spec.runtime.clone();
    runtime.offload.vram_budget = 85_000_000_000;
    let pinned = specrt::serve::ServeOptions { runtime: Some(runtime), ..opts.clone() };
    assert!(specrt::solve::for_machine(&spec, &pinned, &cards).unwrap().is_none(), "a configured vram_budget is not planned over");
    assert!(specrt::solve::for_machine(&spec, &opts, &[]).unwrap().is_none());
    let wide: Vec<DeviceConfig> = cards.iter().map(|d| DeviceConfig { memory_gib: 4096.0, ..d.clone() }).collect();
    assert!(specrt::solve::for_machine(&spec, &opts, &wide).unwrap().is_none(), "a model one card holds stays on it");
}

#[test]
fn a_pack_plan_pins_no_more_than_the_ram_it_was_given() {
    let pack = SizedPack::new("ram-4285");
    let spec = spec(&pack);
    for ram in [1u64, 8 << 30, 24 << 30, 40 << 30] {
        let s = user_solve(&spec, &TierSource { ram_available: ram, ..user_source(4 << 40) }).unwrap();
        assert!(s.shortfall.is_none(), "{ram}: {:?}", s.shortfall);
        let host = s.options[specrt::storage::OPT_HOST_BUDGET].as_u64().unwrap();
        assert!(host <= ram, "{host} of {ram}");
        let staging = 2 * specrt::storage::expert_staging(13_499_922, 0);
        assert!(host <= ram.saturating_sub(staging).max(1), "{host} leaves no room for {staging} bytes of staging in {ram}");
    }
}

#[test]
fn a_proportional_cut_the_v41_layers_refuse_moves_instead_of_dropping_to_one_card() {
    let pack = SizedPack::new("uneven-4230");
    let spec = spec(&pack);
    for free in [[91_900_000_000, 92_400_000_000], [92_400_000_000, 91_900_000_000], [70_000_000_000, 95_000_000_000]] {
        let s = user_solve_on(free, &spec, &user_source(4 << 40)).unwrap();
        assert_eq!(s.placement.stages.len(), 2, "{free:?}: {}", s.log_line());
    }
}

#[test]
fn every_other_placement_of_the_v41_pack_is_kept_for_a_load_that_fails() {
    let pack = SizedPack::new("fallbacks-4230");
    let s = user_solve(&spec(&pack), &user_source(4 << 40)).unwrap();
    let cards = |s: &Solved| s.placement.stages.iter().map(|x| x.device).collect::<Vec<_>>();
    let mut all: Vec<Vec<usize>> = std::iter::once(&s).chain(&s.fallbacks).map(cards).collect();
    all.sort();
    assert_eq!(all, [vec![0], vec![0, 1], vec![1]]);
}

#[test]
fn a_v41_pack_reads_its_experts_in_place_and_needs_no_disk_for_them() {
    let pack = SizedPack::new("full-disk-4230");
    let s = user_solve(&spec(&pack), &user_source(1 << 30)).unwrap();
    assert!(s.shortfall.is_none(), "{:?}", s.shortfall);
}

#[test]
fn the_sizes_of_a_pack_add_up_to_its_sections() {
    let pack = SizedPack::new("sizes");
    let spec = spec(&pack);
    let s = spec.stored.as_ref().unwrap();
    let experts: Vec<u64> = s.experts.iter().flatten().copied().collect();
    assert_eq!(experts.len(), 15360);
    assert_eq!(experts.iter().sum::<u64>(), pack.section("experts"));
    assert_eq!((experts.iter().min(), experts.iter().max()), (Some(&10_735_104), Some(&13_499_904)));
    assert_eq!(s.table(), pack.section("engram"));
    assert_eq!(s.drafter, pack.section("dspark/gguf"));
    assert_eq!(s.projector, pack.section("vision/mmproj"));
    let dense = s.layers.iter().map(|l| l.resident()).sum::<u64>() + s.embedding + s.head;
    let tensors: u64 = pack.sizes["meta"]["tensors"].as_object().unwrap().iter().filter(|(n, _)| *n != "per_layer_token_embd.weight").map(|(_, t)| t["bytes"].as_u64().unwrap()).sum();
    assert_eq!(dense, tensors);
    assert_eq!((s.embedding, s.head), (1_323_827_200, 1_323_827_200 + 20_480));
    let shared: u64 = s.layers.iter().map(|l| l.shared).sum();
    let router: u64 = s.layers.iter().map(|l| l.router).sum();
    assert_eq!((shared, router), (3 * 486_604_800, 314_572_800 + 2 * 61_440));
}

#[test]
fn every_byte_of_a_pack_is_placed_on_one_and_on_two_cards() {
    let pack = SizedPack::new("placed");
    let spec = spec(&pack);
    let s = spec.stored.clone().unwrap();
    for cards in [1, 2] {
        let p = planned(&spec, cards);
        assert_eq!(p.shortfall(), None, "{cards} cards");
        println!("{cards} cards\n{}", p.report.text());
        assert_eq!(resident(&p, Dataset::Experts), pack.section("experts"));
        assert_eq!(resident(&p, Dataset::Engram), pack.section("engram"));
        assert_eq!(resident(&p, Dataset::Drafter), pack.section("dspark/gguf"));
        assert_eq!(resident(&p, Dataset::VisionTower), pack.section("vision/mmproj"));
        let dense: u64 = [Dataset::Weights, Dataset::SharedExperts, Dataset::HyperConnection, Dataset::Embedding, Dataset::Head].iter().map(|&d| resident(&p, d)).sum();
        assert_eq!(dense, s.layers.iter().map(|l| l.resident()).sum::<u64>() + s.embedding + s.head);
        let units = |f: &dyn Fn(Tier) -> bool| p.plan.rows.iter().filter(|r| r.dataset == Dataset::Experts && f(r.tier)).map(|r| r.units).sum::<u64>();
        let (vram, host, file) = (units(&|t| t.card().is_some()), units(&|t| t == Tier::HostPinned), units(&|t| t == Tier::ModelFile));
        assert_eq!(vram + host + file, 15360);
        assert!(vram > 0 && host > 0, "{cards} cards: {vram} vram, {host} host, {file} in the file");
        assert_eq!(file > 0, cards == 1, "{cards} cards: {vram} vram, {host} host, {file} in the file");
        for c in 0..cards {
            assert!(p.plan.bytes_on_card(c) <= CARD, "card {c}");
        }
    }
}

#[test]
fn a_slot_in_memory_holds_the_largest_expert() {
    let pack = SizedPack::new("slots");
    let p = planned(&spec(&pack), 1);
    let largest = 13_499_904;
    for r in p.plan.rows.iter().filter(|r| r.dataset == Dataset::Experts) {
        let slot = if r.tier == Tier::ModelFile { r.bytes_resident } else { r.units * largest };
        assert_eq!(r.bytes_reserved, slot, "{:?}", r.tier);
        assert!(r.bytes_resident <= r.bytes_reserved);
    }
}

#[test]
fn the_solver_offloads_a_pack_that_no_card_holds() {
    let pack = SizedPack::new("solve");
    let spec = spec(&pack);
    for cards in [1, 2] {
        let s = solved(&spec, cards);
        assert!(s.shortfall.is_none(), "{:?}", s.shortfall);
        assert_eq!(s.placement.stages.len(), cards);
        assert!(s.reasons.iter().any(|r| r.contains("in the model file")), "{:?}", s.reasons);
        for stage in &s.placement.stages {
            assert!(stage.offloaded_bytes > 0, "{cards} cards: {stage:?}");
            assert!(stage.offloaded_bytes <= stage.weight_bytes, "{cards} cards: {stage:?}");
            assert!(stage.used_bytes() <= stage.memory_bytes, "{cards} cards: {} of {}", stage.used_bytes(), stage.memory_bytes);
        }
    }
}

#[test]
fn stages_split_the_sizes_of_a_pack() {
    let pack = SizedPack::new("stages");
    let spec = spec(&pack);
    let whole = spec.stored.clone().unwrap();
    let (a, b) = (spec.stage(0, 20).stored.unwrap(), spec.stage(20, 40).stored.unwrap());
    assert_eq!(a.total() + b.total(), whole.total() + whole.embedding + whole.head);
    assert_eq!((a.drafter, b.projector), (0, 0));
    assert_eq!(b.experts[0], whole.experts[20]);
}

#[test]
fn the_hottest_units_keep_their_own_size() {
    let sizes = vec![30, 10, 20, 40];
    let d = Demand::uniform(Dataset::Experts, 100, 4, 100, 0).with_unit_sizes(0, sizes).with_skew(vec![1.0, 9.0, 8.0, 2.0]);
    let caps = MachineCaps {
        cards: vec![Card { free_bytes: 80, bandwidth_gbs: None, budget: None, context_overhead: 0 }],
        unified: false,
        ram_available: 40,
        vram_reserve: 0,
        ram_reserve: 0,
        nvme_free: 0,
        network_free: 0,
    };
    let p = plan(&[d], &MachineTiers::build(&caps, None).with_model_file(None));
    let row = |t: Tier| p.rows.iter().find(|r| r.tier == t).map(|r| (r.units, r.bytes_resident, r.bytes_reserved));
    assert_eq!(row(Tier::Vram(0)), Some((2, 30, 80)));
    assert_eq!(row(Tier::HostPinned), Some((1, 40, 40)));
    assert_eq!(row(Tier::ModelFile), Some((1, 30, 30)));
}
