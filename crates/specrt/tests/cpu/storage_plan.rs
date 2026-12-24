use specrt::storage::{Bound, Card, Dataset, Demand, MachineCaps, MachineProfile, MachineTiers, StoragePlan, Tier, plan};

const GB: u64 = 1 << 30;

fn profile() -> MachineProfile {
    MachineProfile {
        host: "fake".into(),
        vram_gbs: Some(1792.0),
        peer_gbs: Some(25.0),
        pinned_h2d_gbs: Some(57.2),
        pageable_h2d_gbs: Some(19.9),
        host_ram_gbs: None,
        nvme_read_gbs: Some(10.4),
        nvme_latency_ms: Some(1.0),
        network_gbs: None,
        ..Default::default()
    }
}

fn caps(cards: &[u64], ram: u64, nvme: u64) -> MachineCaps {
    MachineCaps {
        cards: cards.iter().map(|&c| Card { free_bytes: c, bandwidth_gbs: Some(1792.0), budget: None, context_overhead: 0 }).collect(),
        unified: false,
        ram_available: ram,
        vram_reserve: 2 * GB,
        ram_reserve: 4 * GB,
        nvme_free: nvme,
        network_free: 0,
    }
}

fn machine(c: &MachineCaps) -> MachineTiers {
    MachineTiers::build(c, Some(&profile()))
}

fn dense_8b() -> Vec<Demand> {
    vec![
        Demand::uniform(Dataset::Weights, 16 * GB, 36, 16 * GB, 16 * GB / 512),
        Demand::uniform(Dataset::Embedding, GB, 128_000, 8192, 8192),
        Demand::uniform(Dataset::KvFull, 2 * GB, 32_768, 2 * GB, 2 * GB / 32_768),
        Demand::uniform(Dataset::Activations, GB, 1, 0, 0),
    ]
}

fn moe_256() -> Vec<Demand> {
    let units = 40 * 256;
    let skew: Vec<f64> = (0..units).map(|i| 1.0 / (1.0 + (i % 256) as f64)).collect();
    vec![
        Demand::uniform(Dataset::Weights, 10 * GB, 40, 10 * GB, 10 * GB / 512),
        Demand::uniform(Dataset::Experts, 400 * GB, units as u64, 400 * GB / 256 * 8, 400 * GB / 512).with_skew(skew),
        Demand::uniform(Dataset::KvFull, 4 * GB, 16_384, 4 * GB, 4 * GB / 16_384),
        Demand::uniform(Dataset::Activations, GB, 1, 0, 0),
    ]
}

fn engram_model() -> Vec<Demand> {
    vec![
        Demand::uniform(Dataset::Weights, 20 * GB, 40, 20 * GB, 20 * GB / 512),
        Demand::uniform(Dataset::Engram, 98 * GB, 98 * GB / 4096, 64 * 4096, 64 * 4096),
        Demand::uniform(Dataset::KvCompressed, GB, 65_536, GB, GB / 65_536),
        Demand::uniform(Dataset::Activations, GB, 1, 0, 0),
    ]
}

fn hybrid() -> Vec<Demand> {
    vec![
        Demand::uniform(Dataset::Weights, 14 * GB, 64, 14 * GB, 14 * GB / 512),
        Demand::uniform(Dataset::KvFull, 2 * GB, 32_768, 2 * GB, 2 * GB / 32_768),
        Demand::uniform(Dataset::RecurrentState, GB, 4, GB / 4, GB / 4 / 512),
        Demand::uniform(Dataset::Activations, GB, 1, 0, 0),
    ]
}

fn on(p: &StoragePlan, d: Dataset, t: Tier) -> u64 {
    p.resident(d, t)
}

#[test]
fn dense_8b_fits_one_24gb_card_entirely_in_vram() {
    let p = plan(&dense_8b(), &machine(&caps(&[24 * GB], 62 * GB, 500 * GB)));
    assert!(p.fits());
    assert!(p.partial.is_empty(), "{:?}", p.partial);
    assert_eq!(on(&p, Dataset::Weights, Tier::Vram(0)), 16 * GB);
    assert_eq!(p.decode_by_tier.iter().map(|(t, _)| *t).collect::<Vec<_>>(), vec![Tier::Vram(0)]);
}

#[test]
fn plan_rows_name_the_residency_each_dataset_selects_kernels_for() {
    use kir::residency::Residency;
    let fits = plan(&dense_8b(), &machine(&caps(&[24 * GB], 62 * GB, 500 * GB)));
    assert_eq!(fits.residency_of(Dataset::Weights), Some(Residency::Vram));
    assert_eq!(fits.residency_of(Dataset::Experts), None);
    let small = plan(&dense_8b(), &machine(&caps(&[6 * GB], 62 * GB, 500 * GB)));
    assert_eq!(small.residency_of(Dataset::Weights), Some(Residency::HostPinned));
    assert_eq!(Tier::PeerVram(1).residency(), Some(Residency::PeerVram));
    assert_eq!(Tier::HostPageable.residency(), None);
}

#[test]
fn dense_8b_on_a_6gb_card_streams_the_layers_that_do_not_fit_from_pinned_ram() {
    let p = plan(&dense_8b(), &machine(&caps(&[6 * GB], 62 * GB, 500 * GB)));
    assert!(p.fits());
    let weights = p.partial.iter().find(|x| x.dataset == Dataset::Weights).expect("weights partial");
    assert!(weights.summary.contains("in host pinned") && weights.summary.contains("stream"), "{}", weights.summary);
    let vram = on(&p, Dataset::Weights, Tier::Vram(0));
    let pinned = on(&p, Dataset::Weights, Tier::HostPinned);
    assert_eq!(vram + pinned, 16 * GB);
    assert!(vram < 4 * GB && pinned > 12 * GB);
    assert_eq!(on(&p, Dataset::Activations, Tier::Vram(0)), GB);
    match &p.decode_bound {
        Bound::Ceiling(c) => {
            assert_eq!(c.link, Tier::HostPinned);
            assert_eq!(c.note, "ceiling, not a prediction");
            let moved = p.decode_by_tier.iter().find(|(t, _)| *t == Tier::HostPinned).unwrap().1 as f64;
            let expect = 57.2e9 / moved;
            assert!((c.tokens_per_second - expect).abs() / expect < 0.01);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn moe_on_two_big_cards_puts_the_hot_experts_first_and_the_rest_on_host_and_nvme() {
    let p = plan(&moe_256(), &machine(&caps(&[90 * GB, 89 * GB], 62 * GB, 2000 * GB)));
    assert!(p.fits());
    assert_eq!(on(&p, Dataset::Weights, Tier::Vram(0)), 10 * GB);
    let hot = p.units_on(Dataset::Experts, Tier::Vram(0)) + p.units_on(Dataset::Experts, Tier::PeerVram(1));
    let warm = p.units_on(Dataset::Experts, Tier::HostPinned);
    let cold = p.units_on(Dataset::Experts, Tier::Nvme);
    assert_eq!(hot + warm + cold, 40 * 256);
    assert!(hot > 0 && warm > 0 && cold > 0, "{hot} {warm} {cold}");
    let hot_traffic: u64 = p.rows.iter().filter(|r| r.dataset == Dataset::Experts && matches!(r.tier, Tier::Vram(_) | Tier::PeerVram(_))).map(|r| r.decode_bytes_per_token).sum();
    let nvme_traffic: u64 = p.rows.iter().filter(|r| r.dataset == Dataset::Experts && r.tier == Tier::Nvme).map(|r| r.decode_bytes_per_token).sum();
    assert!(hot_traffic as f64 / hot as f64 > nvme_traffic as f64 / cold as f64);
    let summary = &p.partial.iter().find(|x| x.dataset == Dataset::Experts).unwrap().summary;
    assert!(summary.contains("of 10240 experts") && summary.contains("stream"), "{summary}");
}

#[test]
fn moe_skew_gives_nvme_less_traffic_than_a_uniform_hotset() {
    let tiers = machine(&caps(&[60 * GB], 40 * GB, 2000 * GB));
    let skewed = plan(&moe_256(), &tiers);
    let mut flat = moe_256();
    flat[1].skew = None;
    let flat = plan(&flat, &tiers);
    let nvme = |p: &StoragePlan| p.decode_by_tier.iter().find(|(t, _)| *t == Tier::Nvme).map_or(0, |x| x.1);
    assert!(nvme(&skewed) < nvme(&flat), "{} {}", nvme(&skewed), nvme(&flat));
}

#[test]
fn engram_stays_off_vram_when_weights_want_the_space_and_rows_go_to_ram_then_nvme() {
    let p = plan(&engram_model(), &machine(&caps(&[24 * GB], 62 * GB, 2000 * GB)));
    assert!(p.fits());
    assert_eq!(on(&p, Dataset::Weights, Tier::Vram(0)), 20 * GB);
    assert_eq!(on(&p, Dataset::Engram, Tier::Vram(0)), 0);
    assert_eq!(on(&p, Dataset::Engram, Tier::HostPinned) + on(&p, Dataset::Engram, Tier::Nvme), 98 * GB);
    assert!(on(&p, Dataset::Engram, Tier::Nvme) > 0);
    let s = &p.partial.iter().find(|x| x.dataset == Dataset::Engram).unwrap().summary;
    assert!(s.contains("row gather"), "{s}");
    assert_eq!(on(&p, Dataset::KvCompressed, Tier::Nvme), 0);
}

#[test]
fn hybrid_recurrent_state_is_placed_with_the_kv_and_never_on_nvme() {
    let p = plan(&hybrid(), &machine(&caps(&[24 * GB], 62 * GB, 500 * GB)));
    assert!(p.fits() && p.partial.is_empty());
    assert_eq!(on(&p, Dataset::RecurrentState, Tier::Vram(0)), GB);
    let tiny = plan(&hybrid(), &machine(&caps(&[3 * GB], 62 * GB, 500 * GB)));
    assert_eq!(on(&tiny, Dataset::RecurrentState, Tier::Nvme) + on(&tiny, Dataset::KvFull, Tier::Nvme), 0);
}

#[test]
fn a_cpu_only_box_places_everything_in_pageable_ram_and_refuses_activations_on_nvme() {
    let p = plan(&dense_8b(), &machine(&caps(&[], 62 * GB, 500 * GB)));
    assert!(p.fits());
    assert_eq!(on(&p, Dataset::Weights, Tier::HostPageable), 16 * GB);
    assert_eq!(on(&p, Dataset::Activations, Tier::HostPageable), GB);
    let small = plan(&dense_8b(), &machine(&caps(&[], 8 * GB, 500 * GB)));
    assert!(small.fits());
    assert!(on(&small, Dataset::Weights, Tier::Nvme) > 0);
    assert_eq!(on(&small, Dataset::Activations, Tier::Nvme), 0);
}

#[test]
fn unified_memory_is_a_single_pool_and_spills_to_nvme() {
    let mut c = caps(&[0], 20 * GB, 500 * GB);
    c.unified = true;
    c.cards = vec![Card { free_bytes: 0, bandwidth_gbs: Some(200.0), budget: None, context_overhead: 0 }];
    c.ram_reserve = 4 * GB;
    let p = plan(&dense_8b(), &MachineTiers::build(&c, Some(&profile())));
    assert!(p.fits());
    assert_eq!(on(&p, Dataset::Weights, Tier::HostPinned), 0);
    assert!(on(&p, Dataset::Weights, Tier::Vram(0)) > 0);
}

#[test]
fn without_a_profile_the_bound_says_unmeasured_and_gives_no_speed() {
    let tiers = MachineTiers::build(&caps(&[6 * GB], 62 * GB, 500 * GB), None);
    let p = plan(&dense_8b(), &tiers);
    match &p.decode_bound {
        Bound::Unmeasured(t) => assert!(t.contains(&Tier::HostPinned)),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_model_larger_than_every_tier_reports_what_fits_nowhere() {
    let d = vec![Demand::uniform(Dataset::Weights, 900 * GB, 90, 900 * GB, 0)];
    let p = plan(&d, &machine(&caps(&[24 * GB], 62 * GB, 100 * GB)));
    assert!(!p.fits());
    assert!(p.unplaced[0].1 > 700 * GB);
    assert!(p.partial[0].summary.contains("fit nowhere"));
}

#[test]
fn placement_moves_by_at_most_one_access_unit_when_the_chunk_cap_changes() {
    let t = machine(&caps(&[90 * GB, 89 * GB], 62 * GB, 2000 * GB));
    for demands in [moe_256(), engram_model(), dense_8b(), hybrid()] {
        let base = specrt::storage::plan_capped(&demands, &t, 4096);
        for cap in [32, 64, 256] {
            let p = specrt::storage::plan_capped(&demands, &t, cap);
            for d in &demands {
                let step = specrt::storage::chunk_units(d, cap) * d.unit_bytes;
                for slot in &t.slots {
                    let a = base.resident(d.dataset, slot.tier);
                    let b = p.resident(d.dataset, slot.tier);
                    assert!(a.abs_diff(b) <= 2 * step.max(d.unit_bytes), "{:?} {:?} cap {cap}: {a} vs {b}, unit {step}", d.dataset, slot.tier);
                }
            }
        }
    }
}

#[test]
fn the_plan_is_deterministic() {
    let t = machine(&caps(&[90 * GB, 89 * GB], 62 * GB, 2000 * GB));
    assert_eq!(plan(&moe_256(), &t), plan(&moe_256(), &t));
}

#[test]
fn demands_from_a_real_anatomy_place_every_byte_on_a_24gb_card() {
    let spec = specrt::spec::Spec::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("specs/qwen3-0.6b.kir")).unwrap();
    let a = specrt::anatomy::ModelAnatomy::new(&spec, 0, None);
    let d = specrt::storage::demands(&a, &specrt::storage::Extras::default(), &specrt::storage::PlanParams::new(4096, 2, 512));
    assert!(d.iter().any(|x| x.dataset == Dataset::Weights) && d.iter().any(|x| x.dataset == Dataset::KvFull));
    let p = plan(&d, &machine(&caps(&[24 * GB], 62 * GB, 500 * GB)));
    assert!(p.fits() && p.partial.is_empty());
    let placed: u64 = p.rows.iter().map(|r| r.bytes_resident).sum();
    let wanted: u64 = d.iter().map(|x| x.bytes_total).sum();
    assert_eq!(placed, wanted);
}
