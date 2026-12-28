#[path = "../common/sized_pack.rs"]
mod sized_pack;

use sized_pack::SizedPack;
use specrt::options::Profile;
use specrt::placement::{DeviceConfig, LinkConfig};
use specrt::solve::{PlacementRequest, Solved, Target, solve_on};
use specrt::spec::Spec;
use specrt::storage::{Card, Dataset, Demand, MachineCaps, MachineInput, MachinePlan, MachineTiers, Stage, Tier, TierSource, machine_plan, plan};

const CARD: u64 = 96 << 30;
const RAM: u64 = 60 << 30;

fn spec(pack: &SizedPack) -> Spec {
    specrt::engine::resolve_spec(pack.file.to_str().unwrap()).unwrap()
}

fn planned(spec: &Spec, cards: usize) -> MachinePlan {
    let n = spec.layers.count;
    let stages = (0..cards).map(|c| Stage { card: c, start: n * c / cards, end: n * (c + 1) / cards }).collect();
    let cards = vec![Card { free_bytes: CARD, bandwidth_gbs: None, budget: None, context_overhead: 0 }; cards];
    let source = TierSource { ram_available: RAM, ..Default::default() };
    machine_plan(&MachineInput { spec, source: &source, cards, stages, ctx: 8192, seqs: 1, mtp: false })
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
    let source = TierSource { ram_available: RAM, ..Default::default() };
    let target = Target { context: Some(8192), memory: None, slots: Some(1) };
    let request = PlacementRequest { mode: Profile::MaxPerformance, target, pins: Default::default(), devices: &devices, spec, tiers: Some(&source) };
    solve_on(&request, &[specrt::codegen::default_target()]).unwrap()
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
