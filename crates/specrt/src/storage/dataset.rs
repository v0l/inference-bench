use super::tier::TierKind;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Dataset {
    Weights,
    Experts,
    SharedExperts,
    Embedding,
    Head,
    KvFull,
    KvWindow,
    KvCompressed,
    RecurrentState,
    Engram,
    PleTable,
    HyperConnection,
    Drafter,
    VisionTower,
    PromptCache,
    Activations,
    Workspace,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Access {
    SequentialStream,
    RandomRowGather,
    HotSet,
    WriteHeavyAppend,
    Scratch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MissPolicy {
    Stream,
    RowGather,
    Recompute,
    Refuse,
}

impl MissPolicy {
    pub fn label(self) -> &'static str {
        match self {
            MissPolicy::Stream => "stream",
            MissPolicy::RowGather => "row gather",
            MissPolicy::Recompute => "recompute",
            MissPolicy::Refuse => "refuse",
        }
    }
}

impl Access {
    pub fn label(self) -> &'static str {
        match self {
            Access::SequentialStream => "sequential stream",
            Access::RandomRowGather => "random row gather",
            Access::HotSet => "hot set with skew",
            Access::WriteHeavyAppend => "write heavy append",
            Access::Scratch => "scratch",
        }
    }
}

const ANY_WEIGHT_HOME: &[TierKind] = &[TierKind::Vram, TierKind::PeerVram, TierKind::HostPinned, TierKind::HostPageable, TierKind::ModelFile, TierKind::Nvme, TierKind::Network];
const HOT_PATH: &[TierKind] = &[TierKind::Vram, TierKind::PeerVram, TierKind::HostPinned, TierKind::HostPageable];
const GATHERABLE: &[TierKind] = &[TierKind::Vram, TierKind::PeerVram, TierKind::HostPinned, TierKind::HostPageable, TierKind::ModelFile, TierKind::Nvme];
const COMPUTE_MEMORY: &[TierKind] = &[TierKind::Vram, TierKind::HostPageable];
const COLD_OK: &[TierKind] = &[TierKind::Vram, TierKind::PeerVram, TierKind::HostPinned, TierKind::HostPageable, TierKind::Nvme];

impl Dataset {
    pub const ALL: [Dataset; 17] = [
        Dataset::Weights,
        Dataset::Experts,
        Dataset::SharedExperts,
        Dataset::Embedding,
        Dataset::Head,
        Dataset::KvFull,
        Dataset::KvWindow,
        Dataset::KvCompressed,
        Dataset::RecurrentState,
        Dataset::Engram,
        Dataset::PleTable,
        Dataset::HyperConnection,
        Dataset::Drafter,
        Dataset::VisionTower,
        Dataset::PromptCache,
        Dataset::Activations,
        Dataset::Workspace,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Dataset::Weights => "weights",
            Dataset::Experts => "experts",
            Dataset::SharedExperts => "shared experts",
            Dataset::Embedding => "embedding",
            Dataset::Head => "head",
            Dataset::KvFull => "kv full attention",
            Dataset::KvWindow => "kv sliding window",
            Dataset::KvCompressed => "kv compressed",
            Dataset::RecurrentState => "recurrent state",
            Dataset::Engram => "engram tables",
            Dataset::PleTable => "ple table",
            Dataset::HyperConnection => "hyper connection",
            Dataset::Drafter => "drafter",
            Dataset::VisionTower => "vision tower",
            Dataset::PromptCache => "prompt cache",
            Dataset::Activations => "activations",
            Dataset::Workspace => "workspace",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Dataset::Weights | Dataset::HyperConnection | Dataset::Drafter | Dataset::VisionTower | Dataset::Head => "layers",
            Dataset::Experts | Dataset::SharedExperts => "experts",
            Dataset::Embedding | Dataset::Engram | Dataset::PleTable => "rows",
            Dataset::KvFull | Dataset::KvWindow | Dataset::KvCompressed => "token cells",
            Dataset::RecurrentState => "slots",
            Dataset::PromptCache => "checkpoints",
            Dataset::Activations | Dataset::Workspace => "bytes",
        }
    }

    pub fn access(self) -> Access {
        match self {
            Dataset::Weights | Dataset::SharedExperts | Dataset::Head | Dataset::HyperConnection | Dataset::Drafter | Dataset::VisionTower => Access::SequentialStream,
            Dataset::Experts => Access::HotSet,
            Dataset::Embedding | Dataset::Engram | Dataset::PleTable => Access::RandomRowGather,
            Dataset::KvFull | Dataset::KvWindow | Dataset::KvCompressed | Dataset::RecurrentState => Access::WriteHeavyAppend,
            Dataset::PromptCache => Access::HotSet,
            Dataset::Activations | Dataset::Workspace => Access::Scratch,
        }
    }

    pub fn legal(self) -> &'static [TierKind] {
        match self {
            Dataset::Weights | Dataset::Experts | Dataset::SharedExperts | Dataset::Head | Dataset::Drafter => ANY_WEIGHT_HOME,
            Dataset::Embedding | Dataset::Engram | Dataset::PleTable | Dataset::VisionTower => GATHERABLE,
            Dataset::HyperConnection => HOT_PATH,
            Dataset::KvFull | Dataset::KvWindow | Dataset::KvCompressed | Dataset::RecurrentState => HOT_PATH,
            Dataset::PromptCache => COLD_OK,
            Dataset::Activations | Dataset::Workspace => COMPUTE_MEMORY,
        }
    }

    pub fn legal_on(self, tier: TierKind) -> bool {
        self.legal().contains(&tier)
    }

    pub fn required_fast(self) -> bool {
        matches!(self, Dataset::Activations | Dataset::Workspace)
    }

    pub fn miss_policy(self) -> MissPolicy {
        match self {
            Dataset::Weights | Dataset::Experts | Dataset::SharedExperts | Dataset::Head | Dataset::Drafter | Dataset::HyperConnection | Dataset::VisionTower => MissPolicy::Stream,
            Dataset::Embedding | Dataset::Engram | Dataset::PleTable => MissPolicy::RowGather,
            Dataset::KvFull | Dataset::KvWindow | Dataset::KvCompressed => MissPolicy::Recompute,
            Dataset::RecurrentState | Dataset::PromptCache => MissPolicy::Recompute,
            Dataset::Activations | Dataset::Workspace => MissPolicy::Refuse,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_never_lives_on_nvme_and_engram_rows_may() {
        for d in [Dataset::KvFull, Dataset::KvWindow, Dataset::KvCompressed] {
            assert!(!d.legal_on(TierKind::Nvme), "{d:?}");
            assert!(d.legal_on(TierKind::HostPinned));
        }
        assert!(Dataset::Engram.legal_on(TierKind::Nvme));
        assert!(Dataset::Engram.legal_on(TierKind::HostPinned));
    }

    #[test]
    fn activations_stay_in_compute_memory() {
        for d in [Dataset::Activations, Dataset::Workspace] {
            assert!(d.legal_on(TierKind::Vram) && !d.legal_on(TierKind::Nvme) && !d.legal_on(TierKind::HostPinned));
            assert!(d.required_fast());
        }
    }

    #[test]
    fn every_dataset_has_a_legal_tier_a_label_and_a_unit() {
        for d in Dataset::ALL {
            assert!(!d.legal().is_empty() && !d.label().is_empty() && !d.unit().is_empty());
        }
        let mut seen = Dataset::ALL.to_vec();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), Dataset::ALL.len());
    }
}
