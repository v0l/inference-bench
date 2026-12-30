#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotInputs {
    pub explicit: usize,
    pub vram_budget: u64,
    pub resident: u64,
    pub staging: u64,
    pub kv_reserve: u64,
    pub entry: u64,
    pub local: usize,
    pub cached_layers: usize,
    pub top_k: usize,
    pub device_free: u64,
    pub headroom: u64,
}

const STAGED_EXPERTS: u64 = 64;
const LEAST_STAGING: u64 = 64 << 20;

pub fn expert_staging(slot: u64, largest_page: u64) -> u64 {
    (slot * STAGED_EXPERTS).max(LEAST_STAGING).max(largest_page)
}

pub fn kv_spare(free: usize, headroom: usize, vram_budget: u64, used: usize) -> usize {
    let spare = free.saturating_sub(headroom);
    if vram_budget == 0 { spare } else { spare.min((vram_budget as usize).saturating_sub(used)) }
}

pub fn layer_staging(largest_layer: u64, prefetch_depth: usize) -> u64 {
    largest_layer * (prefetch_depth.max(1) as u64 + 1)
}

pub fn host_layer_staging(largest_layer: u64, prefetch_depth: usize) -> u64 {
    largest_layer.div_ceil(4096) * 4096 * (prefetch_depth.max(1) as u64 + 1)
}

pub fn stage_host_budget(host_budget: u64, stages: usize) -> u64 {
    if host_budget > 0 && stages > 1 { (host_budget / stages as u64).max(1) } else { host_budget }
}

pub fn row_cache_bytes(row_cache_mb: u64, tables: u64) -> u64 {
    (row_cache_mb << 20) * tables
}

pub fn expert_slots(z: &SlotInputs) -> usize {
    let wanted = if z.explicit > 0 {
        z.explicit
    } else {
        let room = z.vram_budget.saturating_sub(z.resident + z.staging + z.kv_reserve + z.headroom);
        let fits = z.device_free.saturating_sub(z.headroom + z.kv_reserve);
        (room.min(fits) / z.entry.max(1)).min(usize::MAX as u64 / 2) as usize
    };
    wanted.clamp(z.top_k.min(z.local), z.local * z.cached_layers.max(1))
}
