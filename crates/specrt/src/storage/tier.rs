use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Tier {
    Vram(usize),
    PeerVram(usize),
    HostPinned,
    HostPageable,
    ModelFile,
    Nvme,
    Network,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TierKind {
    Vram,
    PeerVram,
    HostPinned,
    HostPageable,
    ModelFile,
    Nvme,
    Network,
}

impl Tier {
    pub fn residency(self) -> Option<kir::residency::Residency> {
        use kir::residency::Residency;
        match self {
            Tier::Vram(_) => Some(Residency::Vram),
            Tier::PeerVram(_) => Some(Residency::PeerVram),
            Tier::HostPinned => Some(Residency::HostPinned),
            Tier::ModelFile | Tier::Nvme => Some(Residency::Nvme),
            Tier::HostPageable | Tier::Network => None,
        }
    }
    pub fn card(self) -> Option<usize> {
        match self {
            Tier::Vram(c) | Tier::PeerVram(c) => Some(c),
            _ => None,
        }
    }

    pub fn kind(self) -> TierKind {
        match self {
            Tier::Vram(_) => TierKind::Vram,
            Tier::PeerVram(_) => TierKind::PeerVram,
            Tier::HostPinned => TierKind::HostPinned,
            Tier::HostPageable => TierKind::HostPageable,
            Tier::ModelFile => TierKind::ModelFile,
            Tier::Nvme => TierKind::Nvme,
            Tier::Network => TierKind::Network,
        }
    }

    pub fn label(self) -> String {
        match self {
            Tier::Vram(c) => format!("vram{c}"),
            Tier::PeerVram(c) => format!("peer vram{c}"),
            Tier::HostPinned => "host pinned".into(),
            Tier::HostPageable => "host pageable".into(),
            Tier::ModelFile => "model file".into(),
            Tier::Nvme => "nvme".into(),
            Tier::Network => "network".into(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MachineProfile {
    pub host: String,
    pub vram_gbs: Option<f64>,
    pub peer_gbs: Option<f64>,
    pub pinned_h2d_gbs: Option<f64>,
    pub pageable_h2d_gbs: Option<f64>,
    pub host_ram_gbs: Option<f64>,
    pub nvme_read_gbs: Option<f64>,
    pub nvme_latency_ms: Option<f64>,
    pub network_gbs: Option<f64>,
    pub nvme_path: Option<String>,
    pub disks: Vec<DiskProfile>,
    pub tiny_fixture_overhead_bytes: std::collections::BTreeMap<usize, u64>,
    pub real_model_overhead_bytes: Option<std::collections::BTreeMap<usize, u64>>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DiskProfile {
    pub name: String,
    pub path: String,
    pub file: String,
    pub read_gbs: f64,
    pub latency_ms: f64,
    pub free_bytes: u64,
}

#[cfg(unix)]
fn same_disk(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    matches!((std::fs::metadata(a), std::fs::metadata(b)), (Ok(a), Ok(b)) if a.dev() == b.dev())
}

#[cfg(not(unix))]
fn same_disk(_: &Path, _: &Path) -> bool {
    false
}

impl MachineProfile {
    pub fn read_gbs_of(&self, file: &Path) -> Option<f64> {
        self.disks.iter().find(|d| same_disk(Path::new(&d.path), file)).map(|d| d.read_gbs)
    }

    pub fn default_path() -> PathBuf {
        crate::sessions::default_dir().join("hostbench.json")
    }

    pub fn load(path: &Path) -> Result<Option<Self>> {
        match std::fs::read_to_string(path) {
            Ok(text) => Ok(Some(serde_json::from_str(&text).with_context(|| path.display().to_string())?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).with_context(|| path.display().to_string()),
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self)?).with_context(|| path.display().to_string())
    }

    pub fn merge(&mut self, newer: &MachineProfile) {
        macro_rules! take {
            ($($f:ident),*) => { $(if newer.$f.is_some() { self.$f = newer.$f; })* };
        }
        if !newer.host.is_empty() {
            self.host = newer.host.clone();
        }
        take!(vram_gbs, peer_gbs, pinned_h2d_gbs, pageable_h2d_gbs, host_ram_gbs, nvme_read_gbs, nvme_latency_ms, network_gbs);
        if newer.nvme_path.is_some() {
            self.nvme_path = newer.nvme_path.clone();
        }
        if newer.real_model_overhead_bytes.is_some() {
            self.real_model_overhead_bytes = newer.real_model_overhead_bytes.clone();
        }
        for (card, bytes) in &newer.tiny_fixture_overhead_bytes {
            self.tiny_fixture_overhead_bytes.insert(*card, *bytes);
        }
        for d in &newer.disks {
            match self.disks.iter_mut().find(|o| o.name == d.name) {
                Some(o) => *o = d.clone(),
                None => self.disks.push(d.clone()),
            }
        }
    }

    pub fn overhead_of(&self, card: usize) -> Option<u64> {
        if let Some(real) = &self.real_model_overhead_bytes {
            return real.get(&card).copied();
        }
        self.tiny_fixture_overhead_bytes.get(&card).copied().or_else(|| self.tiny_fixture_overhead_bytes.values().copied().max())
    }

    pub fn nvme_free(&self) -> Option<u64> {
        let path = self.nvme_path.as_ref()?;
        self.disks.iter().find(|d| &d.path == path).map(|d| d.free_bytes)
    }

    pub fn refresh_free(&mut self, free: &dyn Fn(&Path) -> u64) {
        for d in &mut self.disks {
            d.free_bytes = free(Path::new(&d.path));
        }
    }

    pub fn gbs(&self, tier: Tier) -> Option<f64> {
        match tier {
            Tier::Vram(_) => self.vram_gbs,
            Tier::PeerVram(_) => self.peer_gbs,
            Tier::HostPinned => self.pinned_h2d_gbs.or(self.host_ram_gbs),
            Tier::HostPageable => self.pageable_h2d_gbs.or(self.host_ram_gbs),
            Tier::Nvme => self.nvme_read_gbs,
            Tier::ModelFile => None,
            Tier::Network => self.network_gbs,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Card {
    pub free_bytes: u64,
    pub bandwidth_gbs: Option<f64>,
    pub budget: Option<u64>,
    pub context_overhead: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MachineCaps {
    pub cards: Vec<Card>,
    pub unified: bool,
    pub ram_available: u64,
    pub vram_reserve: u64,
    pub ram_reserve: u64,
    pub nvme_free: u64,
    pub network_free: u64,
}

impl MachineCaps {
    pub fn from_machine_and_profile(m: &crate::hardware::Machine, vram_reserve: u64, ram_reserve: u64, profile: Option<&MachineProfile>, free: &dyn Fn(&Path) -> u64) -> Self {
        let nvme_free = profile.and_then(|p| p.nvme_path.as_ref()).map_or(0, |path| free(Path::new(path)));
        let mut caps = Self::from_machine(m, vram_reserve, ram_reserve, nvme_free);
        for (i, c) in caps.cards.iter_mut().enumerate() {
            c.context_overhead = profile.and_then(|p| p.overhead_of(i)).unwrap_or(0);
        }
        caps
    }

    pub fn from_machine(m: &crate::hardware::Machine, vram_reserve: u64, ram_reserve: u64, nvme_free: u64) -> Self {
        MachineCaps {
            cards: m.gpus.iter().map(|g| Card { free_bytes: g.free_bytes, bandwidth_gbs: Some(g.bandwidth_gbs), budget: None, context_overhead: 0 }).collect(),
            unified: m.gpus.first().is_some_and(|g| g.backend == crate::hardware::GpuBackend::Metal),
            ram_available: m.ram_available_bytes,
            vram_reserve,
            ram_reserve,
            nvme_free,
            network_free: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TierSlot {
    pub tier: Tier,
    pub capacity: u64,
    pub gbs: Option<f64>,
    pub budget: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MachineTiers {
    pub slots: Vec<TierSlot>,
    pub profile_present: bool,
}

impl MachineTiers {
    pub fn build(caps: &MachineCaps, profile: Option<&MachineProfile>) -> Self {
        let none = MachineProfile::default();
        let p = profile.unwrap_or(&none);
        let ram = caps.ram_available.saturating_sub(caps.ram_reserve);
        let mut slots = Vec::new();
        if caps.unified {
            slots.push(TierSlot { tier: Tier::Vram(0), capacity: ram, gbs: caps.cards.first().and_then(|c| c.bandwidth_gbs).or(p.vram_gbs), budget: None });
        } else if caps.cards.is_empty() {
            slots.push(TierSlot { tier: Tier::HostPageable, capacity: ram, gbs: p.host_ram_gbs, budget: None });
        } else {
            for (i, c) in caps.cards.iter().enumerate() {
                let tier = if i == 0 { Tier::Vram(0) } else { Tier::PeerVram(i) };
                let gbs = if i == 0 { c.bandwidth_gbs.or(p.vram_gbs) } else { p.peer_gbs };
                slots.push(TierSlot {
                    tier,
                    capacity: c.free_bytes.saturating_sub(caps.vram_reserve + c.context_overhead),
                    gbs,
                    budget: c.budget.map(|b| b.saturating_sub(caps.vram_reserve + c.context_overhead)),
                });
            }
            slots.push(TierSlot { tier: Tier::HostPinned, capacity: ram, gbs: p.gbs(Tier::HostPinned), budget: None });
        }
        if caps.nvme_free > 0 {
            slots.push(TierSlot { tier: Tier::Nvme, capacity: caps.nvme_free, gbs: p.nvme_read_gbs, budget: None });
        }
        if caps.network_free > 0 {
            slots.push(TierSlot { tier: Tier::Network, capacity: caps.network_free, gbs: p.network_gbs, budget: None });
        }
        slots.sort_by_key(|s| s.tier);
        MachineTiers { slots, profile_present: profile.is_some() }
    }

    pub fn with_model_file(mut self, gbs: Option<f64>) -> Self {
        self.slots.push(TierSlot { tier: Tier::ModelFile, capacity: u64::MAX, gbs, budget: None });
        self.slots.sort_by_key(|s| s.tier);
        self
    }

    pub fn gbs(&self, tier: Tier) -> Option<f64> {
        self.slots.iter().find(|s| s.tier == tier).and_then(|s| s.gbs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_profile_file_is_none_and_a_saved_one_round_trips() {
        let dir = std::env::temp_dir().join(format!("tier-profile-{}", std::process::id()));
        let path = dir.join("hostbench.json");
        assert_eq!(MachineProfile::load(&path).unwrap(), None);
        let p = MachineProfile { host: "box".into(), pinned_h2d_gbs: Some(57.2), nvme_read_gbs: Some(10.4), ..Default::default() };
        p.save(&path).unwrap();
        assert_eq!(MachineProfile::load(&path).unwrap(), Some(p));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn merge_keeps_old_numbers_the_new_run_did_not_measure() {
        let mut a = MachineProfile { pinned_h2d_gbs: Some(57.2), ..Default::default() };
        a.merge(&MachineProfile { nvme_read_gbs: Some(10.4), ..Default::default() });
        assert_eq!((a.pinned_h2d_gbs, a.nvme_read_gbs), (Some(57.2), Some(10.4)));
    }

    #[test]
    fn unified_memory_is_one_pool_with_no_host_tier() {
        let caps = MachineCaps {
            cards: vec![Card { free_bytes: 0, bandwidth_gbs: Some(200.0), budget: None, context_overhead: 0 }],
            unified: true,
            ram_available: 20 << 30,
            vram_reserve: 0,
            ram_reserve: 4 << 30,
            nvme_free: 100 << 30,
            network_free: 0,
        };
        let m = MachineTiers::build(&caps, None);
        assert_eq!(m.slots.iter().map(|s| (s.tier, s.capacity)).collect::<Vec<_>>(), vec![(Tier::Vram(0), 16 << 30), (Tier::Nvme, 100 << 30)]);
    }
}
