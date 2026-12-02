use crate::codegen::Module;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gpu {
    pub name: &'static str,
    pub compute_capability: (u32, u32),
    pub sms: u32,
    pub smem: u32,
}

pub const GPUS: &[Gpu] = &[
    Gpu { name: "a100", compute_capability: (8, 0), sms: 108, smem: 166_912 },
    Gpu { name: "rtx-4090", compute_capability: (8, 9), sms: 128, smem: 101_376 },
    Gpu { name: "l4", compute_capability: (8, 9), sms: 58, smem: 101_376 },
    Gpu { name: "l40s", compute_capability: (8, 9), sms: 142, smem: 101_376 },
    Gpu { name: "h100-sxm", compute_capability: (9, 0), sms: 132, smem: 232_448 },
    Gpu { name: "h100-pcie", compute_capability: (9, 0), sms: 114, smem: 232_448 },
    Gpu { name: "rtx-5090", compute_capability: (12, 0), sms: 170, smem: 101_376 },
    Gpu { name: "rtx-pro-6000", compute_capability: (12, 0), sms: 188, smem: 101_376 },
];

impl Gpu {
    pub fn parse(text: &str) -> Result<Gpu> {
        if let Some(g) = GPUS.iter().find(|g| g.name == text) {
            return Ok(*g);
        }
        let parts: Vec<&str> = text.split(':').collect();
        let [arch, sms, smem] = parts[..] else {
            bail!("{text:?} is not a known GPU ({}) or sm_XY:SMS:SMEM", GPUS.iter().map(|g| g.name).collect::<Vec<_>>().join(", "));
        };
        let digits = arch.strip_prefix("sm_").with_context(|| format!("{arch:?} does not start with sm_"))?;
        let (major, minor) = digits.split_at(digits.len().saturating_sub(1));
        let compute_capability = (major.parse().with_context(|| format!("{arch:?}"))?, minor.parse().with_context(|| format!("{arch:?}"))?);
        Ok(Gpu { name: "custom", compute_capability, sms: sms.parse().with_context(|| format!("SM count {sms:?}"))?, smem: smem.parse().with_context(|| format!("shared memory {smem:?}"))? })
    }

    pub fn target(&self) -> kir::Target {
        kir::Target::cuda(self.compute_capability.0, self.compute_capability.1, self.sms, self.smem)
    }
}

pub fn keys(modules: &[Module], gpu: &Gpu) -> Vec<String> {
    modules.iter().map(|m| crate::jit::prebuilt_key_for(m, gpu.compute_capability)).collect()
}

pub fn write(modules: &[Module], gpu: &Gpu, dir: &Path) -> Result<Vec<PathBuf>> {
    modules.iter().map(|m| crate::jit::prebuild(m, gpu.compute_capability, dir).with_context(|| format!("{} kernels for {}", m.kernels.len(), gpu.name))).collect()
}
