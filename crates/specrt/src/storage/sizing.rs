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
