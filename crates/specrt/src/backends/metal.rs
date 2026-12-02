use super::{Backend, DeviceLimits};
use crate::wgsl::{Access, WgslKernel};
use anyhow::{Context, Result, anyhow, bail};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineDescriptor, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily,
    MTLLibrary, MTLPipelineOption, MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::ptr::NonNull;

const MAX_BUFFERS: u32 = 31;
const FAMILIES: [(MTLGPUFamily, u32); 4] = [(MTLGPUFamily::Apple10, 10), (MTLGPUFamily::Apple9, 9), (MTLGPUFamily::Apple8, 8), (MTLGPUFamily::Apple7, 7)];

pub struct Buffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    bytes: u64,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

struct Pipeline {
    state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    bindings: Vec<Access>,
    threads: u64,
}

pub struct Metal {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    family: u32,
    cores: u32,
    limits: DeviceLimits,
    pipelines: HashMap<&'static str, Pipeline>,
    command: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    cache_dir: Option<PathBuf>,
    archive: Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>>,
    archive_path: Option<PathBuf>,
}

unsafe impl Send for Metal {}

fn ns_error(e: Retained<objc2_foundation::NSError>) -> anyhow::Error {
    anyhow!("{}", e.localizedDescription())
}

fn gpu_cores(name: &str) -> u32 {
    let out = std::process::Command::new("ioreg").args(["-rc", "AGXAccelerator"]).output().ok();
    let text = out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    text.lines()
        .find_map(|l| l.split_once("\"gpu-core-count\" =").and_then(|(_, v)| v.trim().parse::<u32>().ok()))
        .unwrap_or_else(|| {
            tracing::warn!("no gpu-core-count for {name}");
            0
        })
}

impl Metal {
    pub fn new(cache_dir: Option<PathBuf>) -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| anyhow!("no Metal device is available"))?;
        let family = FAMILIES
            .iter()
            .find(|(f, _)| device.supportsFamily(*f))
            .map(|(_, n)| *n)
            .ok_or_else(|| anyhow!("{} is not an Apple7 or newer GPU", device.name()))?;
        let queue = device.newCommandQueue().ok_or_else(|| anyhow!("Metal refused a command queue on {}", device.name()))?;
        let name = device.name().to_string();
        let limits = DeviceLimits {
            max_buffer_bytes: device.maxBufferLength() as u64,
            max_binding_bytes: device.maxBufferLength() as u64,
            max_storage_buffers: MAX_BUFFERS,
            max_workgroup_invocations: kir::target::MSL_MAX_THREADS,
            max_workgroup_storage: device.maxThreadgroupMemoryLength() as u32,
            subgroup_size: kir::MSL_SIMD_WIDTH,
            shader_f16: true,
            coop_matrix: false,
        };
        let cores = gpu_cores(&name);
        let (archive, archive_path) = match &cache_dir {
            Some(dir) => {
                let _ = std::fs::create_dir_all(dir);
                let safe: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
                let path = dir.join(format!("metal-{safe}.archive"));
                (Self::open_archive(&device, &path), Some(path))
            }
            None => (None, None),
        };
        Ok(Metal { device, queue, family, cores, limits, pipelines: HashMap::new(), command: None, encoder: None, cache_dir, archive, archive_path })
    }

    fn open_archive(device: &ProtocolObject<dyn MTLDevice>, path: &std::path::Path) -> Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>> {
        let descriptor = MTLBinaryArchiveDescriptor::new();
        if path.exists() {
            descriptor.setUrl(Some(&NSURL::fileURLWithPath_isDirectory(&NSString::from_str(&path.to_string_lossy()), false)));
        }
        device.newBinaryArchiveWithDescriptor_error(&descriptor).ok()
    }

    pub fn family(&self) -> u32 {
        self.family
    }

    pub fn cores(&self) -> u32 {
        self.cores
    }

    pub fn archive_path(&self) -> Option<&std::path::Path> {
        self.archive_path.as_deref()
    }

    fn source_path(&self, kernel: &WgslKernel) -> Option<PathBuf> {
        let dir = self.cache_dir.as_ref()?;
        let options = vec![self.device.name().to_string(), format!("apple{}", self.family)];
        Some(dir.join(format!("{}.metal", crate::jit::cache_key(&kernel.source, "msl", &options))))
    }

    fn save_archive(&self) {
        if let (Some(archive), Some(path)) = (&self.archive, &self.archive_path) {
            let url = NSURL::fileURLWithPath_isDirectory(&NSString::from_str(&path.to_string_lossy()), false);
            if let Err(e) = archive.serializeToURL_error(&url) {
                tracing::warn!("metal archive not saved: {}", ns_error(e));
            }
        }
    }

    fn build(&self, k: &WgslKernel) -> Result<Pipeline> {
        let library = self
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(&k.source), None)
            .map_err(|e| anyhow!("kernel {} failed to compile on {}: {}", k.name, self.device.name(), ns_error(e)))?;
        let function = library.newFunctionWithName(&NSString::from_str(k.name)).with_context(|| format!("kernel {} has no entry point named {}", k.name, k.name))?;
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&function));
        if let Some(archive) = &self.archive {
            descriptor.setBinaryArchives(Some(&NSArray::from_retained_slice(std::slice::from_ref(archive))));
            let _ = archive.addComputePipelineFunctionsWithDescriptor_error(&descriptor);
        }
        let state = self
            .device
            .newComputePipelineStateWithDescriptor_options_reflection_error(&descriptor, MTLPipelineOption::None, None)
            .map_err(|e| anyhow!("kernel {} failed to build a pipeline on {}: {}", k.name, self.device.name(), ns_error(e)))?;
        let allowed = state.maxTotalThreadsPerThreadgroup() as u32;
        if allowed < k.threads {
            bail!("kernel {} asks for {} threads per threadgroup, Metal allows {allowed} on {}", k.name, k.threads, self.device.name());
        }
        let used = state.staticThreadgroupMemoryLength() as u32;
        if used < k.smem_bytes {
            bail!("kernel {} asks for {} bytes of threadgroup memory, the pipeline reserves {used} on {}", k.name, k.smem_bytes, self.device.name());
        }
        Ok(Pipeline { state, bindings: k.bindings.clone(), threads: k.threads as u64 })
    }

    fn encoder(&mut self) -> Result<&Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>> {
        if self.encoder.is_none() {
            let command = self.queue.commandBuffer().ok_or_else(|| anyhow!("Metal refused a command buffer on {}", self.device.name()))?;
            let encoder = command.computeCommandEncoder().ok_or_else(|| anyhow!("Metal refused a compute encoder on {}", self.device.name()))?;
            self.command = Some(command);
            self.encoder = Some(encoder);
        }
        Ok(self.encoder.as_ref().expect("an encoder is open"))
    }
}

impl Drop for Metal {
    fn drop(&mut self) {
        if let Some(e) = self.encoder.take() {
            e.endEncoding();
        }
        self.save_archive();
    }
}

impl Backend for Metal {
    type Buffer = Buffer;

    fn description(&self) -> String {
        format!("{} (Metal, Apple{}, {} cores)", self.device.name(), self.family, self.cores)
    }

    fn limits(&self) -> DeviceLimits {
        self.limits
    }

    fn target(&self) -> kir::Target {
        kir::Target::apple(self.family, self.cores.max(1), self.limits.max_workgroup_storage, kir::Target::apple_features(self.family))
    }

    fn alloc(&self, bytes: u64) -> Result<Buffer> {
        let padded = bytes.max(16).next_multiple_of(4);
        if padded > self.limits.max_buffer_bytes {
            bail!("a {padded} byte buffer exceeds maxBufferLength {} on {}", self.limits.max_buffer_bytes, self.device.name());
        }
        let raw = self
            .device
            .newBufferWithLength_options(padded as usize, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| anyhow!("Metal could not allocate {padded} bytes on {}", self.device.name()))?;
        unsafe { std::ptr::write_bytes(raw.contents().as_ptr().cast::<u8>(), 0, padded as usize) };
        Ok(Buffer { raw, bytes: padded })
    }

    fn upload(&self, buffer: &Buffer, offset: u64, data: &[u8]) {
        assert!(offset + data.len() as u64 <= buffer.bytes, "upload of {} bytes at {offset} overruns a {} byte buffer", data.len(), buffer.bytes);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buffer.raw.contents().as_ptr().cast::<u8>().add(offset as usize), data.len()) };
    }

    fn download(&self, buffer: &Buffer, offset: u64, len: u64) -> Result<Vec<u8>> {
        if offset + len > buffer.bytes {
            bail!("reading {len} bytes at {offset} overruns a {} byte buffer", buffer.bytes);
        }
        let mut out = vec![0u8; len as usize];
        unsafe { std::ptr::copy_nonoverlapping(buffer.raw.contents().as_ptr().cast::<u8>().add(offset as usize), out.as_mut_ptr(), len as usize) };
        Ok(out)
    }

    fn compile(&mut self, kernels: &[WgslKernel]) -> Result<()> {
        for k in kernels {
            let storage = k.bindings.iter().filter(|a| **a != Access::Uniform).count() as u32;
            if storage > MAX_BUFFERS {
                bail!("kernel {} needs {storage} buffers, Metal allows {MAX_BUFFERS}", k.name);
            }
            if let Some(path) = self.source_path(k)
                && !path.exists()
            {
                let _ = std::fs::write(&path, &k.source);
            }
            let pipeline = self.build(k)?;
            self.pipelines.insert(k.name, pipeline);
        }
        self.save_archive();
        Ok(())
    }

    fn dispatch(&mut self, kernel: &str, buffers: &[&Buffer], params: [u32; 8], grid: [u32; 3]) -> Result<()> {
        self.encoder()?;
        let p = self.pipelines.get(kernel).with_context(|| format!("kernel {kernel} was not compiled"))?;
        let encoder = self.encoder.as_ref().expect("an encoder is open");
        encoder.setComputePipelineState(&p.state);
        let mut data = buffers.iter();
        for (i, a) in p.bindings.iter().enumerate() {
            if *a == Access::Uniform {
                let bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
                unsafe { encoder.setBytes_length_atIndex(NonNull::new(bytes.as_ptr() as *mut _).expect("params"), bytes.len(), i) };
            } else {
                let b = data.next().with_context(|| format!("kernel {kernel} needs a buffer for binding {i}"))?;
                unsafe { encoder.setBuffer_offset_atIndex(Some(&b.raw), 0, i) };
            }
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: grid[0] as usize, height: grid[1] as usize, depth: grid[2] as usize },
            MTLSize { width: p.threads as usize, height: 1, depth: 1 },
        );
        Ok(())
    }

    fn submit(&mut self) -> Result<()> {
        let Some(encoder) = self.encoder.take() else { return Ok(()) };
        encoder.endEncoding();
        let command = self.command.take().expect("a command buffer is open");
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
            bail!("submitting work on {} failed: {why}", self.device.name());
        }
        Ok(())
    }
}
