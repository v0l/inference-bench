use super::admission::{Admission, budget};
use super::{Backend, DeviceLimits};
use crate::wgsl::{Access, Constant, WgslKernel};
use anyhow::{Context, Result, anyhow, bail, ensure};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSOperatingSystemVersion, NSProcessInfo, NSRange, NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineDescriptor, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLDispatchType, MTLFunctionConstantValues, MTLGPUFamily,
    MTLIndirectCommandBuffer, MTLIndirectCommandBufferDescriptor, MTLIndirectCommandType, MTLIndirectComputeCommand, MTLLanguageVersion, MTLLibrary, MTLPipelineOption, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResource, MTLResourceOptions, MTLResourceUsage, MTLSize,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

const OFFSET_ALIGN: u64 = 16;
const PARAM_STRIDE: usize = 256;
const RING: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalOptions {
    pub keep_warm_s: u32,
    pub nocopy_weights: bool,
    pub working_set_limit: Option<u64>,
    pub graphs: bool,
    pub pipeline_depth: u32,
}

impl Default for MetalOptions {
    fn default() -> Self {
        MetalOptions { keep_warm_s: crate::spec::DEFAULT_KEEP_WARM_S, nocopy_weights: true, working_set_limit: None, graphs: false, pipeline_depth: 0 }
    }
}

pub fn working_set_budget() -> Option<u64> {
    MTLCreateSystemDefaultDevice().map(|d| budget(d.recommendedMaxWorkingSetSize()))
}

struct Residency(Retained<ProtocolObject<dyn MTLResidencySet>>);

unsafe impl Send for Residency {}
unsafe impl Sync for Residency {}

struct Shared {
    admission: Admission,
    residency: Option<Residency>,
    dirty: AtomicBool,
    started: Instant,
    last_submit_ms: AtomicU64,
    ticks: AtomicU64,
    no_copy_buffers: AtomicU64,
}

impl Shared {
    fn track(&self, raw: &Retained<ProtocolObject<dyn MTLBuffer>>) {
        if let Some(r) = &self.residency {
            r.0.addAllocation(ProtocolObject::from_ref(&**raw));
            self.dirty.store(true, Ordering::Relaxed);
        }
    }

    fn untrack(&self, raw: &Retained<ProtocolObject<dyn MTLBuffer>>) {
        if let Some(r) = &self.residency {
            r.0.removeAllocation(ProtocolObject::from_ref(&**raw));
            self.dirty.store(true, Ordering::Relaxed);
        }
    }

    fn commit_residency(&self) {
        if let Some(r) = &self.residency
            && self.dirty.swap(false, Ordering::Relaxed)
        {
            r.0.commit();
            r.0.requestResidency();
        }
    }

    fn now_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }
}

struct Warm {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    scratch: Retained<ProtocolObject<dyn MTLBuffer>>,
}

unsafe impl Send for Warm {}

impl Warm {
    fn tick(&self) {
        let Some(command) = self.queue.commandBuffer() else { return };
        let Some(blit) = command.blitCommandEncoder() else { return };
        blit.fillBuffer_range_value(&self.scratch, NSRange { location: 0, length: 16 }, 0);
        blit.endEncoding();
        command.commit();
        command.waitUntilCompleted();
    }
}

fn keep_warm(shared: &Arc<Shared>, warm: Warm, every: Duration) -> Sender<()> {
    let (stop, rx) = channel::<()>();
    let weak: Weak<Shared> = Arc::downgrade(shared);
    std::thread::spawn(move || {
        while let Err(RecvTimeoutError::Timeout) = rx.recv_timeout(every) {
            let Some(shared) = weak.upgrade() else { break };
            let idle_ms = shared.now_ms().saturating_sub(shared.last_submit_ms.load(Ordering::Relaxed));
            if idle_ms >= every.as_millis() as u64 {
                shared.commit_residency();
                warm.tick();
                shared.ticks.fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    stop
}

fn page_size() -> u64 {
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as u64 }
}

const MAX_BUFFERS: u32 = 31;
const FAMILIES: [(MTLGPUFamily, u32); 4] = [(MTLGPUFamily::Apple10, 10), (MTLGPUFamily::Apple9, 9), (MTLGPUFamily::Apple8, 8), (MTLGPUFamily::Apple7, 7)];

pub struct Buffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: u64,
    bytes: u64,
    held: u64,
    shared: Arc<Shared>,
}

impl Buffer {
    fn base(&self) -> *mut u8 {
        unsafe { self.raw.contents().as_ptr().cast::<u8>().add(self.offset as usize) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.shared.untrack(&self.raw);
        self.shared.admission.release(self.held);
    }
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

struct Pipeline {
    state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    bindings: Vec<Access>,
    threads: u64,
}

type RawBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;

struct Recorded {
    name: &'static str,
    buffers: Vec<(RawBuffer, u64, bool)>,
    params: [u32; 8],
    grid: [u32; 3],
}

struct Ring {
    icb: Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>,
    params: RawBuffer,
}

struct Capture {
    rings: Vec<Ring>,
    next: usize,
    shape: Vec<(&'static str, [u32; 3])>,
    read_only: Vec<RawBuffer>,
    read_write: Vec<RawBuffer>,
}

enum Mode {
    Off,
    Record { key: u64, cmds: Vec<Recorded> },
    Replay { key: u64, slot: usize, at: usize },
}

pub struct Metal {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    family: u32,
    cores: u32,
    limits: DeviceLimits,
    pipelines: HashMap<&'static str, Pipeline>,
    captures: HashMap<u64, Capture>,
    mode: Mode,
    inflight: VecDeque<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    command: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    cache_dir: Option<PathBuf>,
    archive: Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>>,
    archive_path: Option<PathBuf>,
    shared: Arc<Shared>,
    options: MetalOptions,
    _stop_warm: Option<Sender<()>>,
    profile: Option<HashMap<String, (f64, u32)>>,
}

unsafe impl Send for Metal {}

fn ns_error(e: Retained<objc2_foundation::NSError>) -> anyhow::Error {
    anyhow!("{}", e.localizedDescription())
}

fn gpu_cores(name: &str) -> u32 {
    let out = std::process::Command::new("ioreg").args(["-rc", "AGXAccelerator"]).output().ok();
    let text = out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    text.lines().find_map(|l| l.split_once("\"gpu-core-count\" =").and_then(|(_, v)| v.trim().parse::<u32>().ok())).unwrap_or_else(|| {
        tracing::warn!("no gpu-core-count for {name}");
        0
    })
}

impl Metal {
    pub fn new(cache_dir: Option<PathBuf>) -> Result<Self> {
        Self::with_options(cache_dir, MetalOptions::default())
    }

    pub fn with_options(cache_dir: Option<PathBuf>, options: MetalOptions) -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| anyhow!("no Metal device is available"))?;
        let family = FAMILIES.iter().find(|(f, _)| device.supportsFamily(*f)).map(|(_, n)| *n).ok_or_else(|| anyhow!("{} is not an Apple7 or newer GPU", device.name()))?;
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
        let residency = Self::residency_set(&device, &queue);
        let limit = options.working_set_limit.unwrap_or_else(|| budget(device.recommendedMaxWorkingSetSize()));
        let shared = Arc::new(Shared {
            admission: Admission::new(name, limit),
            residency,
            dirty: AtomicBool::new(false),
            started: Instant::now(),
            last_submit_ms: AtomicU64::new(0),
            ticks: AtomicU64::new(0),
            no_copy_buffers: AtomicU64::new(0),
        });
        let stop_warm = if options.keep_warm_s > 0 {
            let scratch = device.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared).ok_or_else(|| anyhow!("Metal could not allocate the keep warm buffer on {}", device.name()))?;
            shared.track(&scratch);
            Some(keep_warm(&shared, Warm { queue: queue.clone(), scratch }, Duration::from_secs(options.keep_warm_s as u64)))
        } else {
            None
        };
        Ok(Metal {
            device,
            queue,
            family,
            cores,
            limits,
            pipelines: HashMap::new(),
            captures: HashMap::new(),
            mode: Mode::Off,
            inflight: VecDeque::new(),
            command: None,
            encoder: None,
            cache_dir,
            archive,
            archive_path,
            shared,
            options,
            _stop_warm: stop_warm,
            profile: None,
        })
    }

    pub fn profile_dispatches(&mut self, on: bool) {
        self.profile = on.then(HashMap::new);
    }

    pub fn take_profile(&mut self) -> Vec<(String, f64, u32)> {
        let mut rows: Vec<(String, f64, u32)> = self.profile.as_mut().map(|p| p.drain().map(|(k, (s, n))| (k, s, n)).collect()).unwrap_or_default();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        rows
    }

    fn residency_set(device: &ProtocolObject<dyn MTLDevice>, queue: &ProtocolObject<dyn MTLCommandQueue>) -> Option<Residency> {
        let sequoia = NSOperatingSystemVersion { majorVersion: 15, minorVersion: 0, patchVersion: 0 };
        if !NSProcessInfo::processInfo().isOperatingSystemAtLeastVersion(sequoia) {
            return None;
        }
        let set = device.newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new()).ok()?;
        queue.addResidencySet(&set);
        Some(Residency(set))
    }

    pub fn working_set_limit(&self) -> u64 {
        self.shared.admission.limit()
    }

    pub fn resident_bytes(&self) -> u64 {
        self.shared.admission.resident()
    }

    pub fn keep_warm_ticks(&self) -> u64 {
        self.shared.ticks.load(Ordering::Relaxed)
    }

    pub fn no_copy_buffers(&self) -> u64 {
        self.shared.no_copy_buffers.load(Ordering::Relaxed)
    }

    pub fn has_residency_set(&self) -> bool {
        self.shared.residency.is_some()
    }

    fn buffer(&self, raw: Retained<ProtocolObject<dyn MTLBuffer>>, offset: u64, bytes: u64, held: u64) -> Buffer {
        self.shared.track(&raw);
        Buffer { raw, offset, bytes, held, shared: self.shared.clone() }
    }

    fn no_copy(&self, part: &[u8]) -> Option<Result<Buffer>> {
        let page = page_size();
        let at = part.as_ptr() as u64;
        let start = at / page * page;
        let offset = at - start;
        let held = (offset + part.len() as u64).next_multiple_of(page);
        if part.is_empty() || !offset.is_multiple_of(OFFSET_ALIGN) || held > self.limits.max_buffer_bytes {
            return None;
        }
        Some((|| {
            self.shared.admission.admit(held)?;
            let ptr = NonNull::new(start as *mut std::ffi::c_void).expect("a mapped page");
            let raw = unsafe { self.device.newBufferWithBytesNoCopy_length_options_deallocator(ptr, held as usize, MTLResourceOptions::StorageModeShared, None) };
            let Some(raw) = raw else {
                self.shared.admission.release(held);
                bail!("Metal refused a no copy buffer of {held} bytes on {}", self.device.name());
            };
            self.shared.no_copy_buffers.fetch_add(1, Ordering::Relaxed);
            Ok(self.buffer(raw, offset, part.len() as u64, held))
        })())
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
        let options = k.needs_metal4().then(|| {
            let o = MTLCompileOptions::new();
            o.setLanguageVersion(MTLLanguageVersion::Version4_0);
            o
        });
        let library = self
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(&k.source), options.as_deref())
            .map_err(|e| anyhow!("kernel {} failed to compile on {}: {}", k.name, self.device.name(), ns_error(e)))?;
        let function = if k.constants.is_empty() {
            library.newFunctionWithName(&NSString::from_str(k.name)).with_context(|| format!("kernel {} has no entry point named {}", k.name, k.name))?
        } else {
            let values = MTLFunctionConstantValues::new();
            for (index, c) in &k.constants {
                match c {
                    Constant::Uint(v) => unsafe { values.setConstantValue_type_atIndex(NonNull::from(v).cast(), MTLDataType::UInt, *index as usize) },
                    Constant::Float(v) => unsafe { values.setConstantValue_type_atIndex(NonNull::from(v).cast(), MTLDataType::Float, *index as usize) },
                }
            }
            library
                .newFunctionWithName_constantValues_error(&NSString::from_str(k.name), &values)
                .map_err(|e| anyhow!("kernel {} failed to specialise on {}: {}", k.name, self.device.name(), ns_error(e)))?
        };
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&function));
        if self.options.graphs {
            descriptor.setSupportIndirectCommandBuffers(true);
        }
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
            if self.command.is_none() {
                let command = self.queue.commandBuffer().ok_or_else(|| anyhow!("Metal refused a command buffer on {}", self.device.name()))?;
                self.command = Some(command);
            }
            let encoder = self.command.as_ref().expect("a command buffer is open").computeCommandEncoder().ok_or_else(|| anyhow!("Metal refused a compute encoder on {}", self.device.name()))?;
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
        while let Some(command) = self.inflight.pop_front() {
            command.waitUntilCompleted();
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
        self.shared.admission.admit(padded)?;
        let Some(raw) = self.device.newBufferWithLength_options(padded as usize, MTLResourceOptions::StorageModeShared) else {
            self.shared.admission.release(padded);
            bail!("Metal could not allocate {padded} bytes on {}", self.device.name());
        };
        unsafe { std::ptr::write_bytes(raw.contents().as_ptr().cast::<u8>(), 0, padded as usize) };
        Ok(self.buffer(raw, 0, padded, padded))
    }

    fn alloc_weights(&self, parts: &[&[u8]], mapped: bool) -> Result<Buffer> {
        if mapped
            && self.options.nocopy_weights
            && let [part] = parts
            && let Some(buffer) = self.no_copy(part)
        {
            return buffer;
        }
        self.alloc_filled(parts)
    }

    fn upload(&self, buffer: &Buffer, offset: u64, data: &[u8]) {
        assert!(offset + data.len() as u64 <= buffer.bytes, "upload of {} bytes at {offset} overruns a {} byte buffer", data.len(), buffer.bytes);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buffer.base().add(offset as usize), data.len()) };
    }

    fn download(&self, buffer: &Buffer, offset: u64, len: u64) -> Result<Vec<u8>> {
        if offset + len > buffer.bytes {
            bail!("reading {len} bytes at {offset} overruns a {} byte buffer", buffer.bytes);
        }
        let mut out = vec![0u8; len as usize];
        unsafe { std::ptr::copy_nonoverlapping(buffer.base().add(offset as usize), out.as_mut_ptr(), len as usize) };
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
        self.captures.clear();
        self.save_archive();
        Ok(())
    }

    fn dispatch(&mut self, kernel: &str, buffers: &[&Buffer], params: [u32; 8], grid: [u32; 3]) -> Result<()> {
        if grid.contains(&0) {
            return Ok(());
        }
        match self.mode {
            Mode::Replay { .. } => return self.replay_dispatch(kernel, params, grid),
            Mode::Record { .. } => return self.record_dispatch(kernel, buffers, params, grid),
            Mode::Off => {}
        }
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
                unsafe { encoder.setBuffer_offset_atIndex(Some(&b.raw), b.offset as usize, i) };
            }
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: grid[0] as usize, height: grid[1] as usize, depth: grid[2] as usize },
            MTLSize { width: p.threads as usize, height: 1, depth: 1 },
        );
        if self.profile.is_some() {
            self.submit_async()?;
            let command = self.inflight.back().expect("the profiled dispatch was committed").clone();
            command.waitUntilCompleted();
            let secs = command.GPUEndTime() - command.GPUStartTime();
            let entry = self.profile.as_mut().expect("profiling is on").entry(kernel.to_string()).or_insert((0.0, 0));
            entry.0 += secs;
            entry.1 += 1;
        }
        Ok(())
    }

    fn submit(&mut self) -> Result<()> {
        self.submit_async()?;
        let mut first = Ok(());
        while !self.inflight.is_empty() {
            let r = self.wait_one();
            if first.is_ok() {
                first = r;
            }
        }
        first
    }

    fn pipeline_depth(&self) -> usize {
        (self.options.pipeline_depth as usize).min(RING - 1)
    }

    fn submit_async(&mut self) -> Result<()> {
        if let Some(encoder) = self.encoder.take() {
            encoder.endEncoding();
        }
        let Some(command) = self.command.take() else { return Ok(()) };
        self.shared.commit_residency();
        command.commit();
        self.inflight.push_back(command);
        Ok(())
    }

    fn wait_one(&mut self) -> Result<()> {
        let Some(command) = self.inflight.pop_front() else { return Ok(()) };
        command.waitUntilCompleted();
        self.shared.last_submit_ms.store(self.shared.now_ms(), Ordering::Relaxed);
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
            bail!("submitting work on {} failed: {why}", self.device.name());
        }
        Ok(())
    }

    fn replay_begin(&mut self, key: u64) -> Result<()> {
        if !self.options.graphs {
            return Ok(());
        }
        self.mode = match self.captures.get_mut(&key) {
            Some(c) => {
                let slot = c.next;
                c.next = (c.next + 1) % c.rings.len();
                Mode::Replay { key, slot, at: 0 }
            }
            None => Mode::Record { key, cmds: Vec::new() },
        };
        Ok(())
    }

    fn replay_end(&mut self) -> Result<()> {
        match std::mem::replace(&mut self.mode, Mode::Off) {
            Mode::Off => Ok(()),
            Mode::Record { key, cmds } => {
                let capture = self.build_capture(&cmds)?;
                self.captures.insert(key, capture);
                self.execute(key, 0)
            }
            Mode::Replay { key, slot, at } => {
                let expected = self.captures[&key].shape.len();
                ensure!(at == expected, "a replayed step wrote {at} dispatches, the captured one has {expected}");
                self.execute(key, slot)
            }
        }
    }
}

impl Metal {
    fn record_dispatch(&mut self, kernel: &str, buffers: &[&Buffer], params: [u32; 8], grid: [u32; 3]) -> Result<()> {
        let (name, p) = self.pipelines.get_key_value(kernel).with_context(|| format!("kernel {kernel} was not compiled"))?;
        let mut data = buffers.iter();
        let mut bound = Vec::new();
        for (i, a) in p.bindings.iter().enumerate() {
            if *a != Access::Uniform {
                let b = data.next().with_context(|| format!("kernel {kernel} needs a buffer for binding {i}"))?;
                bound.push((b.raw.clone(), b.offset, *a == Access::Write));
            }
        }
        let Mode::Record { cmds, .. } = &mut self.mode else { unreachable!("recording") };
        cmds.push(Recorded { name, buffers: bound, params, grid });
        Ok(())
    }

    fn replay_dispatch(&mut self, kernel: &str, params: [u32; 8], grid: [u32; 3]) -> Result<()> {
        let Mode::Replay { key, slot, at } = &mut self.mode else { unreachable!("replaying") };
        let capture = &self.captures[key];
        let Some((name, shape_grid)) = capture.shape.get(*at) else { bail!("a replayed step has more than the {} captured dispatches", capture.shape.len()) };
        ensure!(*name == kernel && *shape_grid == grid, "replayed dispatch {} is {kernel} {grid:?}, captured {name} {shape_grid:?}", *at);
        let bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), capture.rings[*slot].params.contents().as_ptr().cast::<u8>().add(*at * PARAM_STRIDE), bytes.len()) };
        *at += 1;
        Ok(())
    }

    fn barriers(cmds: &[Recorded]) -> Vec<bool> {
        let id = |b: &RawBuffer| Retained::as_ptr(b) as *const u8 as usize;
        let mut written: HashSet<usize> = HashSet::new();
        let mut read: HashSet<usize> = HashSet::new();
        cmds.iter()
            .enumerate()
            .map(|(i, c)| {
                let conflict = i == 0 || c.buffers.iter().any(|(b, _, w)| written.contains(&id(b)) || (*w && read.contains(&id(b))));
                if conflict {
                    written.clear();
                    read.clear();
                }
                for (b, _, w) in &c.buffers {
                    if *w {
                        written.insert(id(b));
                    } else {
                        read.insert(id(b));
                    }
                }
                conflict
            })
            .collect()
    }

    fn build_capture(&mut self, cmds: &[Recorded]) -> Result<Capture> {
        let barriers = Self::barriers(cmds);
        let descriptor = MTLIndirectCommandBufferDescriptor::new();
        descriptor.setCommandTypes(MTLIndirectCommandType::ConcurrentDispatch);
        descriptor.setInheritBuffers(false);
        descriptor.setInheritPipelineState(false);
        descriptor.setMaxKernelBufferBindCount(MAX_BUFFERS as usize);
        let mut rings = Vec::new();
        for _ in 0..RING {
            let icb = unsafe { self.device.newIndirectCommandBufferWithDescriptor_maxCommandCount_options(&descriptor, cmds.len(), MTLResourceOptions::StorageModeShared) }
                .ok_or_else(|| anyhow!("Metal refused an indirect command buffer of {} commands on {}", cmds.len(), self.device.name()))?;
            let params = self
                .device
                .newBufferWithLength_options(cmds.len() * PARAM_STRIDE, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| anyhow!("Metal could not allocate the params buffer of {} commands on {}", cmds.len(), self.device.name()))?;
            for (i, c) in cmds.iter().enumerate() {
                let p = &self.pipelines[c.name];
                let command = unsafe { icb.indirectComputeCommandAtIndex(i) };
                command.setComputePipelineState(&p.state);
                let mut data = c.buffers.iter();
                for (index, a) in p.bindings.iter().enumerate() {
                    if *a == Access::Uniform {
                        unsafe { command.setKernelBuffer_offset_atIndex(&params, i * PARAM_STRIDE, index) };
                    } else {
                        let (b, offset, _) = data.next().expect("a recorded buffer per binding");
                        unsafe { command.setKernelBuffer_offset_atIndex(b, *offset as usize, index) };
                    }
                }
                command.concurrentDispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: c.grid[0] as usize, height: c.grid[1] as usize, depth: c.grid[2] as usize },
                    MTLSize { width: p.threads as usize, height: 1, depth: 1 },
                );
                if barriers[i] {
                    command.setBarrier();
                }
            }
            rings.push(Ring { icb, params });
        }
        for ring in &rings {
            for (i, c) in cmds.iter().enumerate() {
                let bytes: Vec<u8> = c.params.iter().flat_map(|v| v.to_le_bytes()).collect();
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ring.params.contents().as_ptr().cast::<u8>().add(i * PARAM_STRIDE), bytes.len()) };
            }
        }
        let id = |b: &RawBuffer| Retained::as_ptr(b) as *const u8 as usize;
        let mut written = HashSet::new();
        let mut read_write = Vec::new();
        for c in cmds {
            for (b, _, w) in &c.buffers {
                if *w && written.insert(id(b)) {
                    read_write.push(b.clone());
                }
            }
        }
        let mut seen = HashSet::new();
        let mut read_only = Vec::new();
        for c in cmds {
            for (b, _, w) in &c.buffers {
                if !*w && !written.contains(&id(b)) && seen.insert(id(b)) {
                    read_only.push(b.clone());
                }
            }
        }
        Ok(Capture { rings, next: 1, shape: cmds.iter().map(|c| (c.name, c.grid)).collect(), read_only, read_write })
    }

    fn execute(&mut self, key: u64, slot: usize) -> Result<()> {
        if let Some(open) = self.encoder.take() {
            open.endEncoding();
        }
        if self.command.is_none() {
            self.command = Some(self.queue.commandBuffer().ok_or_else(|| anyhow!("Metal refused a command buffer on {}", self.device.name()))?);
        }
        let encoder = self
            .command
            .as_ref()
            .expect("a command buffer is open")
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .ok_or_else(|| anyhow!("Metal refused a concurrent compute encoder on {}", self.device.name()))?;
        let capture = &self.captures[&key];
        for (buffers, usage) in [(&capture.read_only, MTLResourceUsage::Read), (&capture.read_write, MTLResourceUsage::Read | MTLResourceUsage::Write)] {
            let resources: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = buffers.iter().map(|b| NonNull::from(ProtocolObject::from_ref(&**b))).collect();
            if let Some(first) = NonNull::new(resources.as_ptr() as *mut NonNull<ProtocolObject<dyn MTLResource>>) {
                unsafe { encoder.useResources_count_usage(first, resources.len(), usage) };
            }
        }
        encoder.useResource_usage(ProtocolObject::from_ref(&*capture.rings[slot].params), MTLResourceUsage::Read);
        unsafe { encoder.executeCommandsInBuffer_withRange(&capture.rings[slot].icb, NSRange { location: 0, length: capture.shape.len() }) };
        encoder.endEncoding();
        Ok(())
    }
}
