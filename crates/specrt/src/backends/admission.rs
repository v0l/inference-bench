use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

pub const MARGIN_PERCENT: u64 = 5;

pub fn budget(recommended: u64) -> u64 {
    recommended - recommended / 100 * MARGIN_PERCENT
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkingSetExceeded {
    pub device: String,
    pub requested: u64,
    pub resident: u64,
    pub limit: u64,
}

impl fmt::Display for WorkingSetExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} would pass its GPU working set: {} MiB resident plus {} MiB requested is over the {} MiB limit (recommendedMaxWorkingSetSize minus {}%)",
            self.device,
            self.resident >> 20,
            self.requested >> 20,
            self.limit >> 20,
            MARGIN_PERCENT
        )
    }
}

impl std::error::Error for WorkingSetExceeded {}

pub struct Admission {
    device: String,
    limit: AtomicU64,
    resident: AtomicU64,
}

impl Admission {
    pub fn new(device: impl Into<String>, limit: u64) -> Self {
        Admission { device: device.into(), limit: AtomicU64::new(limit), resident: AtomicU64::new(0) }
    }

    pub fn limit(&self) -> u64 {
        self.limit.load(Ordering::Relaxed)
    }

    pub fn set_limit(&self, limit: u64) {
        self.limit.store(limit, Ordering::Relaxed);
    }

    pub fn resident(&self) -> u64 {
        self.resident.load(Ordering::Relaxed)
    }

    pub fn admit(&self, bytes: u64) -> Result<(), WorkingSetExceeded> {
        let mut resident = self.resident.load(Ordering::Relaxed);
        loop {
            let limit = self.limit();
            if resident.saturating_add(bytes) > limit {
                return Err(WorkingSetExceeded { device: self.device.clone(), requested: bytes, resident, limit });
            }
            match self.resident.compare_exchange_weak(resident, resident + bytes, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Ok(()),
                Err(now) => resident = now,
            }
        }
    }

    pub fn release(&self, bytes: u64) {
        self.resident.fetch_sub(bytes, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_keeps_a_margin_below_the_recommended_size() {
        assert_eq!(budget(10_000), 9_500);
    }

    #[test]
    fn admission_refuses_before_the_limit_is_passed_and_names_the_device() {
        let a = Admission::new("Apple M1 Pro", 100 << 20);
        a.admit(60 << 20).unwrap();
        let e = a.admit(50 << 20).unwrap_err();
        assert_eq!(e, WorkingSetExceeded { device: "Apple M1 Pro".into(), requested: 50 << 20, resident: 60 << 20, limit: 100 << 20 });
        assert!(e.to_string().contains("Apple M1 Pro would pass its GPU working set"), "{e}");
        assert_eq!(a.resident(), 60 << 20);
        a.release(60 << 20);
        a.admit(100 << 20).unwrap();
    }
}
