use crate::wgsl::WgslKernel;
use anyhow::Result;

pub mod admission;
#[cfg(any(feature = "wgpu", all(feature = "metal", target_os = "macos")))]
pub mod dense;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal;
#[cfg(feature = "wgpu")]
pub mod wgpu;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceLimits {
    pub max_buffer_bytes: u64,
    pub max_binding_bytes: u64,
    pub max_storage_buffers: u32,
    pub max_workgroup_invocations: u32,
    pub max_workgroup_storage: u32,
    pub max_workgroups_per_dimension: u32,
    pub subgroup_size: u32,
    pub shader_f16: bool,
    pub coop_matrix: bool,
}

impl DeviceLimits {
    pub fn target(&self) -> kir::Target {
        let t = kir::Target::wgpu_grid(self.max_workgroup_invocations, self.max_workgroup_storage, self.max_workgroups_per_dimension);
        let t = if self.subgroup_size > 0 { t.with_subgroups(self.subgroup_size) } else { t };
        let t = if self.shader_f16 { t.with_feature(kir::Feature::ShaderF16) } else { t };
        if self.coop_matrix { t.with_feature(kir::Feature::CoopMatrix) } else { t }
    }
}

pub trait Backend {
    type Buffer;

    fn description(&self) -> String;
    fn limits(&self) -> DeviceLimits;
    fn target(&self) -> kir::Target {
        self.limits().target()
    }
    fn alloc(&self, bytes: u64) -> Result<Self::Buffer>;
    fn upload(&self, buffer: &Self::Buffer, offset: u64, data: &[u8]);
    fn alloc_filled(&self, parts: &[&[u8]]) -> Result<Self::Buffer> {
        let bytes = parts.iter().map(|p| p.len() as u64).sum();
        let buffer = self.alloc(bytes)?;
        let mut at = 0u64;
        for part in parts {
            self.upload(&buffer, at, part);
            at += part.len() as u64;
        }
        Ok(buffer)
    }
    fn alloc_weights(&self, parts: &[&[u8]], _mapped: bool) -> Result<Self::Buffer> {
        self.alloc_filled(parts)
    }
    fn download(&self, buffer: &Self::Buffer, offset: u64, len: u64) -> Result<Vec<u8>>;
    fn compile(&mut self, kernels: &[WgslKernel]) -> Result<()>;
    fn dispatch(&mut self, kernel: &str, buffers: &[&Self::Buffer], params: [u32; 8], grid: [u32; 3]) -> Result<()>;
    fn submit(&mut self) -> Result<()>;
    fn pipeline_depth(&self) -> usize {
        0
    }
    fn submit_async(&mut self) -> Result<()> {
        self.submit()
    }
    fn wait_one(&mut self) -> Result<()> {
        Ok(())
    }
    fn replay_begin(&mut self, _key: u64) -> Result<()> {
        Ok(())
    }
    fn replay_end(&mut self) -> Result<()> {
        Ok(())
    }
}
