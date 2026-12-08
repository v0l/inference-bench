use super::dataset::Dataset;
use super::plan::{Demand, StoragePlan, plan};
use super::tier::{MachineTiers, Tier, TierSlot};

pub fn layer_stream_plan(layer_bytes: &[u64], vram_left: u64, host_left: u64) -> StoragePlan {
    let n = layer_bytes.len() as u64;
    let total: u64 = layer_bytes.iter().sum();
    let unit = total.div_ceil(n.max(1));
    let mut d = Demand::uniform(Dataset::Weights, unit * n, n, unit * n, 0);
    d.unit_bytes = unit;
    let tiers = MachineTiers {
        slots: vec![
            TierSlot { tier: Tier::Vram(0), capacity: vram_left, gbs: None, budget: None },
            TierSlot { tier: Tier::HostPinned, capacity: host_left, gbs: None, budget: None },
            TierSlot { tier: Tier::Nvme, capacity: u64::MAX, gbs: None, budget: None },
        ],
        profile_present: false,
    };
    plan(&[d], &tiers)
}

pub fn layer_split(layer_bytes: &[u64], vram_left: u64, host_left: u64) -> (usize, usize) {
    if layer_bytes.is_empty() {
        return (0, 0);
    }
    let p = layer_stream_plan(layer_bytes, vram_left, host_left);
    (p.units_on(Dataset::Weights, Tier::Vram(0)) as usize, p.units_on(Dataset::Weights, Tier::HostPinned) as usize)
}
