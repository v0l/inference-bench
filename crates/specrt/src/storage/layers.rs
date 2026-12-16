use super::dataset::Dataset;
use super::plan::{Demand, StoragePlan, plan};
use super::tier::{MachineTiers, Tier, TierSlot};

pub fn layer_stream_plan(layer_bytes: &[u64], vram_left: u64, host_left: u64) -> StoragePlan {
    let n = layer_bytes.len();
    let mut order: Vec<usize> = (0..n).collect();
    if n > 1 {
        order = vec![0, n - 1].into_iter().chain(1..n - 1).collect();
    }
    let demands: Vec<Demand> = order.iter().map(|&l| Demand::uniform(Dataset::Weights, layer_bytes[l], 1, layer_bytes[l], 0)).collect();
    let tiers = MachineTiers {
        slots: vec![
            TierSlot { tier: Tier::Vram(0), capacity: vram_left, gbs: None, budget: None },
            TierSlot { tier: Tier::HostPinned, capacity: host_left, gbs: None, budget: None },
            TierSlot { tier: Tier::Nvme, capacity: u64::MAX, gbs: None, budget: None },
        ],
        profile_present: false,
    };
    plan(&demands, &tiers)
}

pub fn layer_split(layer_bytes: &[u64], vram_left: u64, host_left: u64) -> (usize, usize) {
    if layer_bytes.is_empty() {
        return (0, 0);
    }
    let p = layer_stream_plan(layer_bytes, vram_left, host_left);
    (p.units_on(Dataset::Weights, Tier::Vram(0)) as usize, p.units_on(Dataset::Weights, Tier::HostPinned) as usize)
}
