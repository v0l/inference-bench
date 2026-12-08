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
