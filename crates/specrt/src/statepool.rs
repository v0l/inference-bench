use anyhow::{Result, ensure};
use cudarc::driver::sys::{self, CUdeviceptr};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DeviceRepr};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

fn check(r: sys::CUresult, what: &str) -> Result<()> {
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "{what}: {r:?}");
    Ok(())
}

fn device_memory(ctx: &Arc<CudaContext>) -> sys::CUmemAllocationProp {
    let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = ctx.ordinal() as i32;
    prop
}

pub struct DevicePage {
    handle: sys::CUmemGenericAllocationHandle,
}

impl DevicePage {
    pub fn new(ctx: &Arc<CudaContext>, bytes: usize) -> Result<Self> {
        let prop = device_memory(ctx);
        let mut handle: sys::CUmemGenericAllocationHandle = 0;
        check(unsafe { sys::cuMemCreate(&mut handle, bytes, &prop, 0) }, "allocate device page")?;
        Ok(DevicePage { handle })
    }
}

impl Drop for DevicePage {
    fn drop(&mut self) {
        unsafe { sys::cuMemRelease(self.handle) };
    }
}

pub struct PagedRange {
    ctx: Arc<CudaContext>,
    base: CUdeviceptr,
    granularity: usize,
    pages: usize,
    held: HashMap<usize, DevicePage>,
}

impl PagedRange {
    pub fn reserve(ctx: &Arc<CudaContext>, bytes: usize) -> Result<Self> {
        ctx.bind_to_thread()?;
        let prop = device_memory(ctx);
        let mut granularity = 0usize;
        check(unsafe { sys::cuMemGetAllocationGranularity(&mut granularity, &prop, sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM) }, "allocation granularity")?;
        let pages = bytes.max(1).div_ceil(granularity);
        let mut base: CUdeviceptr = 0;
        check(unsafe { sys::cuMemAddressReserve(&mut base, pages * granularity, 0, 0, 0) }, "reserve address range")?;
        Ok(PagedRange { ctx: ctx.clone(), base, granularity, pages, held: HashMap::new() })
    }

    pub fn filled(ctx: &Arc<CudaContext>, bytes: usize) -> Result<Self> {
        let mut range = Self::reserve(ctx, bytes)?;
        for page in 0..range.pages {
            range.map(page, None)?;
        }
        Ok(range)
    }

    pub fn slice<T: DeviceRepr>(&self, stream: &Arc<CudaStream>, len: usize) -> CudaSlice<T> {
        assert!(len * size_of::<T>() <= self.pages * self.granularity, "a slice longer than its address range");
        unsafe { stream.upgrade_device_ptr(self.base, len) }
    }

    pub fn granularity(&self) -> usize {
        self.granularity
    }

    pub fn pages(&self) -> usize {
        self.pages
    }

    pub fn mapped_bytes(&self) -> usize {
        self.held.len() * self.granularity
    }

    pub fn is_mapped(&self, page: usize) -> bool {
        self.held.contains_key(&page)
    }

    pub fn address(&self, page: usize) -> CUdeviceptr {
        self.base + (page * self.granularity) as u64
    }

    pub fn covering(&self, bytes: Range<usize>) -> Range<usize> {
        bytes.start / self.granularity..bytes.end.div_ceil(self.granularity).min(self.pages)
    }

    pub fn inside(&self, bytes: Range<usize>) -> Range<usize> {
        let start = bytes.start.div_ceil(self.granularity);
        start..(bytes.end / self.granularity).max(start)
    }

    pub fn map(&mut self, page: usize, from: Option<DevicePage>) -> Result<()> {
        ensure!(page < self.pages, "page {page} is outside a range of {}", self.pages);
        ensure!(!self.is_mapped(page), "page {page} is already mapped");
        let memory = match from {
            Some(m) => m,
            None => DevicePage::new(&self.ctx, self.granularity)?,
        };
        let at = self.address(page);
        check(unsafe { sys::cuMemMap(at, self.granularity, 0, memory.handle, 0) }, "map device page")?;
        let mut access: sys::CUmemAccessDesc = unsafe { std::mem::zeroed() };
        access.location = device_memory(&self.ctx).location;
        access.flags = sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if let Err(e) = check(unsafe { sys::cuMemSetAccess(at, self.granularity, &access, 1) }, "grant access") {
            unsafe { sys::cuMemUnmap(at, self.granularity) };
            return Err(e);
        }
        self.held.insert(page, memory);
        Ok(())
    }

    pub fn unmap(&mut self, page: usize) -> Option<DevicePage> {
        let memory = self.held.remove(&page)?;
        unsafe { sys::cuMemUnmap(self.address(page), self.granularity) };
        Some(memory)
    }
}

impl Drop for PagedRange {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        let pages: Vec<usize> = self.held.keys().copied().collect();
        for page in pages {
            self.unmap(page);
        }
        unsafe { sys::cuMemAddressFree(self.base, self.pages * self.granularity) };
    }
}

pub struct StatePool {
    range: PagedRange,
    stride: usize,
    slots: usize,
    refs: Vec<u32>,
    live: Vec<bool>,
}

impl StatePool {
    pub fn new(ctx: &Arc<CudaContext>, stride_bytes: usize, slots: usize) -> Result<Self> {
        let range = PagedRange::reserve(ctx, stride_bytes * slots)?;
        let pages = range.pages;
        Ok(StatePool { range, stride: stride_bytes, slots, refs: vec![0; pages], live: vec![false; slots] })
    }

    pub fn slice(&self, stream: &Arc<CudaStream>) -> CudaSlice<f32> {
        self.range.slice(stream, self.stride * self.slots / 4)
    }

    pub fn stride_bytes(&self) -> usize {
        self.stride
    }

    pub fn is_live(&self, slot: usize) -> bool {
        self.live.get(slot).copied().unwrap_or(false)
    }

    pub fn mapped_bytes(&self) -> usize {
        self.range.mapped_bytes()
    }

    pub fn outstanding_allocations(&self) -> usize {
        self.range.held.len()
    }

    pub fn live_slots(&self) -> usize {
        self.live.iter().filter(|&&l| l).count()
    }

    fn page_range(&self, slot: usize) -> Range<usize> {
        self.range.covering(slot * self.stride..(slot + 1) * self.stride)
    }

    pub fn acquire(&mut self, slot: usize) -> Result<()> {
        ensure!(slot < self.slots, "state slot {slot} out of {}", self.slots);
        ensure!(!self.live[slot], "state slot {slot} is already allocated");
        self.range.ctx.bind_to_thread()?;
        let pages = self.page_range(slot);
        let mut taken = Vec::new();
        for page in pages.clone() {
            if self.refs[page] == 0 {
                if let Err(e) = self.range.map(page, None) {
                    for p in taken {
                        self.range.unmap(p);
                    }
                    return Err(e);
                }
                taken.push(page);
            }
        }
        for page in pages {
            self.refs[page] += 1;
        }
        self.live[slot] = true;
        Ok(())
    }

    pub fn release(&mut self, slot: usize) {
        if slot >= self.slots || !self.live[slot] {
            return;
        }
        let _ = self.range.ctx.bind_to_thread();
        self.live[slot] = false;
        for page in self.page_range(slot) {
            self.refs[page] -= 1;
            if self.refs[page] == 0 {
                self.range.unmap(page);
            }
        }
    }
}

pub struct ElasticKv {
    ranges: Vec<PagedRange>,
    block_bytes: Vec<usize>,
    spare: Vec<DevicePage>,
}

impl ElasticKv {
    pub fn new(ctx: &Arc<CudaContext>, block_bytes: Vec<usize>, blocks: usize) -> Result<Self> {
        let ranges = block_bytes.iter().map(|b| PagedRange::reserve(ctx, b * blocks)).collect::<Result<_>>()?;
        Ok(ElasticKv { ranges, block_bytes, spare: Vec::new() })
    }

    pub fn slices(&self, stream: &Arc<CudaStream>, blocks: usize) -> Vec<CudaSlice<u16>> {
        self.ranges.iter().zip(&self.block_bytes).map(|(r, b)| r.slice(stream, b * blocks / 2)).collect()
    }

    pub fn mapped_bytes(&self) -> usize {
        self.ranges.iter().map(PagedRange::mapped_bytes).sum()
    }

    pub fn missing(&self, blocks: &[u32]) -> Vec<(usize, usize)> {
        let mut out = std::collections::BTreeSet::new();
        for (i, (range, bytes)) in self.ranges.iter().zip(&self.block_bytes).enumerate() {
            for &b in blocks {
                let at = b as usize * bytes;
                out.extend(range.covering(at..at + bytes).filter(|&p| !range.is_mapped(p)).map(|p| (i, p)));
            }
        }
        out.into_iter().collect()
    }

    pub fn map(&mut self, stream: &Arc<CudaStream>, missing: &[(usize, usize)], lend: impl Fn(usize) -> Result<Vec<DevicePage>>) -> Result<()> {
        stream.context().bind_to_thread()?;
        while self.spare.len() < missing.len() {
            let bytes = (missing.len() - self.spare.len()) * self.ranges[missing[0].0].granularity;
            let got = lend(bytes)?;
            if got.is_empty() {
                break;
            }
            self.spare.extend(got);
        }
        for &(range, page) in missing {
            let r = &mut self.ranges[range];
            r.map(page, self.spare.pop())?;
            unsafe { cudarc::driver::result::memset_d8_async(r.address(page), 0, r.granularity, stream.cu_stream()) }?;
        }
        Ok(())
    }
}
