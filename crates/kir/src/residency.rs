#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Residency {
    #[default]
    Vram,
    PeerVram,
    HostPinned,
    Nvme,
    Streamed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadPath {
    Direct,
    StagingRing,
    ZeroCopy,
    RowGather,
}

impl Residency {
    pub const ALL: [Residency; 5] = [Residency::Vram, Residency::PeerVram, Residency::HostPinned, Residency::Nvme, Residency::Streamed];

    pub fn label(self) -> &'static str {
        match self {
            Residency::Vram => "vram",
            Residency::PeerVram => "peer vram",
            Residency::HostPinned => "host pinned",
            Residency::Nvme => "nvme",
            Residency::Streamed => "streamed",
        }
    }

    pub fn on_card(self) -> bool {
        self == Residency::Vram
    }

    pub fn load_path(self, sequential: bool) -> LoadPath {
        match self {
            Residency::Vram => LoadPath::Direct,
            Residency::PeerVram => LoadPath::Direct,
            Residency::HostPinned if sequential => LoadPath::StagingRing,
            Residency::HostPinned => LoadPath::ZeroCopy,
            Residency::Nvme => LoadPath::RowGather,
            Residency::Streamed => LoadPath::StagingRing,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_is_the_default_and_the_only_direct_cp_async_residency_on_card() {
        assert_eq!(Residency::default(), Residency::Vram);
        assert!(Residency::Vram.on_card());
        assert!(Residency::ALL.iter().filter(|r| r.on_card()).count() == 1);
    }

    #[test]
    fn access_pattern_picks_the_host_load_path() {
        assert_eq!(Residency::HostPinned.load_path(true), LoadPath::StagingRing);
        assert_eq!(Residency::HostPinned.load_path(false), LoadPath::ZeroCopy);
        assert_eq!(Residency::Nvme.load_path(false), LoadPath::RowGather);
        assert_eq!(Residency::Streamed.load_path(true), LoadPath::StagingRing);
        assert_eq!(Residency::Vram.load_path(true), LoadPath::Direct);
    }
}
