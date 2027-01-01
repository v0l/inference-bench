use super::{Bias, StackWeights, Stacks};
use crate::hostpool::{HostPool, PinnedBuf};
use crate::offload::{Acquired, CopyEngine, EvictedBook, ExpertBook, ExpertHotlist, OffloadSettings, OffloadStats, Policy, SlotBook};
use crate::statepool::{DevicePage, PagedRange};
use crate::weights::filed::{Component, FiledKind, Page, read_pages};
use crate::weights::{MoeWeights, Stacked};
use anyhow::{Context, Result, ensure};
use cudarc::driver::sys::{CUdeviceptr, CUevent_flags};
use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, DevicePtr};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Bf16,
    Fp4,
    Fp8,
    Block,
    Ggml,
    Trellis,
}

#[derive(Clone)]
struct Part {
    offset: usize,
    per: usize,
    first: usize,
    held: usize,
    shared: bool,
}

struct Span {
    row: usize,
    skip: usize,
    count: usize,
}

impl Part {
    fn of(offset: usize, len: usize, row: usize, local: usize, shared: usize) -> Result<Self> {
        let entries = local + shared;
        let (first, held, by) = match row {
            0 => (0, local, local.max(1)),
            1 => (local, shared.max(1), shared.max(1)),
            _ => (0, entries, entries.max(1)),
        };
        ensure!(len.is_multiple_of(by), "expert tensor of {len} bytes does not split into {held} experts");
        Ok(Part { offset, per: len / held, first, held, shared: row == 1 })
    }

    fn span(&self, entry: usize, count: usize) -> Option<Span> {
        let from = entry.max(self.first);
        let to = (entry + count).min(self.first + self.held);
        (from < to).then(|| Span { row: from - self.first, skip: from - entry, count: to - from })
    }
}

enum Backing {
    Pinned(PinnedBuf),
    File { file: Arc<dyn crate::diskio::ReadAt>, path: std::path::PathBuf },
    Model { pack: Arc<crate::basalt::Pack>, files: Vec<Arc<dyn crate::diskio::ReadAt>>, parts: Vec<Vec<Page>> },
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Bytes(&'a [u8]),
    Pages(&'a crate::basalt::Pack, &'a Component),
}

impl Source<'_> {
    fn len(&self) -> usize {
        match self {
            Source::Bytes(b) => b.len(),
            Source::Pages(_, c) => c.len(),
        }
    }

    fn write(&self, out: &mut [u8]) -> Result<()> {
        match self {
            Source::Bytes(b) => out.copy_from_slice(b),
            Source::Pages(pack, c) => c.write(pack, out)?,
        }
        Ok(())
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::File { path, .. } = self {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[derive(Clone)]
pub(in crate::runtime) struct ExpertStore {
    pool: HostPool,
    dir: std::path::PathBuf,
    stacking: Arc<std::sync::Mutex<()>>,
    reserve: u64,
    limit: u64,
    layers: usize,
}

impl ExpertStore {
    pub(in crate::runtime) fn new(ctx: Arc<cudarc::driver::CudaContext>, host_budget: u64, dir: std::path::PathBuf, reserve: u64, layers: usize) -> Self {
        let pool = HostPool::new(ctx);
        pool.set_limit(host_budget as usize);
        ExpertStore { pool, dir, stacking: Arc::default(), reserve, limit: host_budget, layers }
    }

    pub(in crate::runtime) fn stacking(&self) -> std::sync::MutexGuard<'_, ()> {
        self.stacking.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub(in crate::runtime) struct HostExperts {
    buf: Backing,
    kinds: [Kind; 3],
    pub(in crate::runtime) input_globals: [f32; 3],
    parts: Vec<Part>,
}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn comps(s: &Stacked) -> (Kind, Vec<(Source<'_>, usize)>) {
    if let Stacked::Filed(f) = s {
        let kind = match f.kind {
            FiledKind::Trellis => Kind::Trellis,
            FiledKind::Block => Kind::Block,
        };
        return (kind, f.components.iter().map(|c| (Source::Pages(&f.pack, c), c.row)).collect());
    }
    let (kind, held): (Kind, Vec<(&[u8], usize)>) = match s {
        Stacked::Filed(_) => unreachable!("filed stacks are matched above"),
        Stacked::Bf16(w) => (Kind::Bf16, vec![(as_bytes(w), usize::MAX)]),
        Stacked::Fp4 { packed, scales, inv_global, .. } => (Kind::Fp4, vec![(packed, usize::MAX), (scales, usize::MAX), (as_bytes(inv_global), usize::MAX)]),
        Stacked::Fp8 { values, grid } => (Kind::Fp8, vec![(values, usize::MAX), (as_bytes(grid), usize::MAX)]),
        Stacked::Block { packed, scales } => (Kind::Block, vec![(packed, usize::MAX), (scales, usize::MAX)]),
        Stacked::Ggml { data, tables } => (Kind::Ggml, vec![(data, usize::MAX), (as_bytes(tables), usize::MAX)]),
        Stacked::Trellis { tiles, slots, shared } => (Kind::Trellis, vec![(tiles, 0), (as_bytes(slots), 0), (as_bytes(shared), 1)]),
    };
    (kind, held.into_iter().map(|(b, row)| (Source::Bytes(b), row)).collect())
}

impl HostExperts {
    pub(in crate::runtime) fn pack(store: &ExpertStore, m: &MoeWeights, local: usize, shared: usize) -> Result<Self> {
        let all: Vec<(Kind, Vec<(Source<'_>, usize)>)> = [&m.gate, &m.up, &m.down].into_iter().map(comps).collect();
        let total: usize = all.iter().flat_map(|(_, c)| c.iter()).map(|(c, _)| c.len()).sum();
        let mut parts = Vec::new();
        let mut at = 0;
        for (_, cs) in &all {
            for (c, row) in cs {
                parts.push(Part::of(at, c.len(), *row, local, shared)?);
                at += c.len();
            }
        }
        let flat = || all.iter().flat_map(|(_, cs)| cs.iter().map(|(c, _)| *c));
        let filed = flat()
            .map(|c| match c {
                Source::Pages(_, c) => Some(c.pages.clone()),
                Source::Bytes(_) => None,
            })
            .collect::<Option<Vec<_>>>();
        let pack = [&m.gate, &m.up, &m.down].into_iter().find_map(|s| match s {
            Stacked::Filed(f) => Some(f.pack.clone()),
            _ => None,
        });
        let fits = total as u64 <= crate::offload::pinned_limit(0, crate::offload::ram_available(), store.reserve);
        let every_layer = total as u64 * store.layers as u64;
        let pinned = if filed.is_some() && every_layer > store.limit {
            Err(anyhow::anyhow!("the experts of every layer take {every_layer} bytes, the host budget is {}; it holds evicted experts instead", store.limit))
        } else if fits {
            store.pool.alloc(total)
        } else {
            Err(anyhow::anyhow!("pinning {total} bytes would use up the free host RAM"))
        };
        let buf = match pinned {
            Ok(mut b) => {
                let dst = b.as_mut_slice()?;
                let mut at = 0;
                for c in flat() {
                    c.write(&mut dst[at..at + c.len()])?;
                    at += c.len();
                }
                Backing::Pinned(b)
            }
            Err(e) => match (pack, filed) {
                (Some(pack), Some(pages)) => {
                    tracing::info!(bytes = total, pack = %pack.parts()[0].display(), "experts read from the model file: {e:#}");
                    crate::diskio::remove_stale(&store.dir, "experts");
                    let files = pack.parts().into_iter().map(|p| Ok(Arc::new(crate::diskio::DirectFile::open(p)?) as Arc<dyn crate::diskio::ReadAt>)).collect::<Result<_>>()?;
                    Backing::Model { pack, files, parts: pages }
                }
                _ => {
                    let dir = &store.dir;
                    tracing::info!(bytes = total, dir = %dir.display(), "experts copied to disk: {e:#}");
                    std::fs::create_dir_all(dir)?;
                    crate::diskio::remove_stale(dir, "experts");
                    let path = crate::diskio::unique_path(dir, "experts");
                    let mut f = std::fs::File::create(&path)?;
                    for c in flat() {
                        let mut bytes = vec![0; c.len()];
                        c.write(&mut bytes)?;
                        std::io::Write::write_all(&mut f, &bytes)?;
                    }
                    f.sync_all()?;
                    drop(f);
                    Backing::File { file: Arc::new(crate::diskio::DirectFile::open(&path)?), path }
                }
            },
        };
        let ig = |s: &Stacked| if let Stacked::Fp4 { input_global, .. } = s { *input_global } else { 1.0 };
        Ok(HostExperts { buf, kinds: [all[0].0, all[1].0, all[2].0], input_globals: [ig(&m.gate), ig(&m.up), ig(&m.down)], parts })
    }

    fn staging_bytes(&self, largest_page: usize) -> usize {
        let part = self.parts.iter().map(|p| p.per).max().unwrap_or(0);
        crate::storage::expert_staging(self.slot_bytes(), part.max(largest_page) as u64) as usize
    }

    fn pinned_bytes(&self) -> u64 {
        match &self.buf {
            Backing::Pinned(b) => b.len() as u64,
            _ => 0,
        }
    }

    pub(in crate::runtime) fn is_pinned(&self) -> bool {
        matches!(self.buf, Backing::Pinned(_))
    }

    fn loads_ahead(&self) -> bool {
        self.is_pinned()
    }

    fn clears_for_bulk(&self) -> bool {
        self.is_pinned()
    }

    pub(in crate::runtime) fn slot_bytes(&self) -> u64 {
        self.parts.iter().filter(|p| !p.shared).map(|p| p.per).sum::<usize>().max(1) as u64
    }

    pub(in crate::runtime) fn shared_bytes(&self) -> u64 {
        self.parts.iter().filter(|p| p.shared).map(|p| p.per).sum::<usize>() as u64
    }

    pub(in crate::runtime) fn same_slots(&self, other: &HostExperts) -> bool {
        self.kinds == other.kinds && self.parts.len() == other.parts.len() && self.parts.iter().zip(&other.parts).all(|(a, b)| a.per == b.per)
    }

    fn allocate(&self, stream: &Arc<CudaStream>, cap: usize, held: usize, lends: bool) -> Result<(Stacks, Vec<PagedRange>)> {
        let mut memory = SlotMemory { stream, lends, ranges: Vec::new() };
        let mut per = self.parts.iter().map(|p| p.per);
        let mut one = |kind: Kind| -> Result<StackWeights> {
            Ok(match kind {
                Kind::Bf16 => StackWeights::Bf16(memory.alloc(cap * per.next().unwrap() / 2)?),
                Kind::Fp8 => StackWeights::Fp8 { values: memory.alloc(cap * per.next().unwrap())?, grid: memory.alloc(cap * per.next().unwrap() / 4)? },
                Kind::Block => StackWeights::Block { packed: memory.alloc(cap * per.next().unwrap())?, scales: memory.alloc(cap * per.next().unwrap())?, shared: None },
                Kind::Ggml => StackWeights::Ggml { data: memory.alloc(cap * per.next().unwrap())?, tables: memory.alloc(cap * per.next().unwrap() / 4)? },
                Kind::Trellis => StackWeights::Trellis {
                    tiles: memory.alloc(cap * per.next().unwrap())?,
                    slots: memory.alloc(cap * per.next().unwrap() / 2)?,
                    shared: memory.alloc(held * per.next().unwrap() / 2)?,
                },
                Kind::Fp4 => StackWeights::Fp4 {
                    input_global: 1.0,
                    packed: memory.alloc(cap * per.next().unwrap())?,
                    scales: memory.alloc(cap * per.next().unwrap())?,
                    inv_global: memory.alloc(cap * per.next().unwrap() / 4)?,
                },
            })
        };
        let stacks = Stacks { gate: one(self.kinds[0])?, up: one(self.kinds[1])?, down: one(self.kinds[2])? };
        let (got, want) = (stacks.gate.bytes() + stacks.up.bytes() + stacks.down.bytes(), cap as u64 * self.slot_bytes() + held as u64 * self.shared_bytes());
        ensure!(got == want, "{cap} expert cache slots and {held} shared experts allocated {got} bytes, not {want}");
        Ok((stacks, memory.ranges))
    }
}

struct SlotMemory<'a> {
    stream: &'a Arc<CudaStream>,
    lends: bool,
    ranges: Vec<PagedRange>,
}

impl SlotMemory<'_> {
    fn alloc<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(&mut self, len: usize) -> Result<CudaSlice<T>> {
        if !self.lends {
            return Ok(self.stream.alloc_zeros(len)?);
        }
        let range = PagedRange::filled(self.stream.context(), len * size_of::<T>())?;
        let slice = range.slice(self.stream, len);
        self.ranges.push(range);
        Ok(slice)
    }
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        let stacks = unsafe { std::mem::ManuallyDrop::take(&mut self.stacks) };
        if !self.lent.lock().unwrap().is_empty() {
            stacks.gate.leak();
            stacks.up.leak();
            stacks.down.leak();
        }
    }
}

fn address<T: cudarc::driver::DeviceRepr>(stream: &Arc<CudaStream>, s: &CudaSlice<T>) -> CUdeviceptr {
    let (ptr, _sync) = s.device_ptr(stream);
    ptr
}

fn pointers(stream: &Arc<CudaStream>, s: &Stacks) -> Vec<CUdeviceptr> {
    let mut out = Vec::new();
    for w in [&s.gate, &s.up, &s.down] {
        match w {
            StackWeights::Bf16(a) => out.push(address(stream, a)),
            StackWeights::Fp8 { values, grid } => out.extend([address(stream, values), address(stream, grid)]),
            StackWeights::Block { packed, scales, .. } => out.extend([address(stream, packed), address(stream, scales)]),
            StackWeights::Ggml { data, tables } => out.extend([address(stream, data), address(stream, tables)]),
            StackWeights::Trellis { tiles, slots, shared } => out.extend([address(stream, tiles), address(stream, slots), address(stream, shared)]),
            StackWeights::Fp4 { packed, scales, inv_global, .. } => out.extend([address(stream, packed), address(stream, scales), address(stream, inv_global)]),
        }
    }
    out
}

struct State {
    book: SlotBook,
    scored: Option<ExpertBook<CudaEvent>>,
    last: Vec<Vec<usize>>,
    seen: ExpertHotlist,
    prior: Option<ExpertHotlist>,
    mirror: Vec<Vec<i32>>,
    stale: bool,
    shared_ready: Vec<bool>,
    evicted: Option<EvictedTier>,
}

struct EvictedTier {
    buf: PinnedBuf,
    book: EvictedBook,
    slots: usize,
    entry: usize,
    keeps: Vec<bool>,
}

struct Miss {
    expert: usize,
    slot: usize,
    evicted: Option<usize>,
    swept: bool,
    passing: bool,
}

struct Promotions<'a> {
    cache: &'a ExpertCache,
    hosts: &'a [Cached<'a>],
    stats: OffloadStats,
}

pub(in crate::runtime) type Cached<'a> = (usize, &'a HostExperts, Bias<'a>);

impl CopyEngine for Promotions<'_> {
    type Ticket = CudaEvent;

    fn copy(&mut self, page: usize, slot: usize) -> Result<Option<CudaEvent>> {
        let (layer, e) = (page / self.cache.local, page % self.cache.local);
        let Some(&(_, host, bias)) = self.hosts.iter().find(|(l, _, _)| *l == layer) else { return Ok(None) };
        let Backing::Pinned(b) = &host.buf else { return Ok(None) };
        let promo = &self.cache.promo;
        self.cache.stall_promotion(promo)?;
        let src = b.as_slice()?;
        for (p, base) in host.parts.iter().zip(&self.cache.addrs) {
            let Some(span) = p.span(e, 1) else { continue };
            let from = &src[p.offset + span.row * p.per..p.offset + (span.row + 1) * p.per];
            unsafe { cudarc::driver::result::memcpy_htod_async(base + (slot * p.per) as u64, from, promo.cu_stream()) }?;
            self.stats.host_to_vram_bytes += p.per as u64;
        }
        if !matches!(host.kinds, [Kind::Trellis, Kind::Trellis, Kind::Trellis]) {
            self.cache.copy_bias(promo, bias, e, slot)?;
        }
        let ev = promo.context().new_event(Some(CUevent_flags::CU_EVENT_DISABLE_TIMING))?;
        ev.record(promo)?;
        Ok(Some(ev))
    }
}

pub(in crate::runtime) struct ExpertCache {
    copy: Arc<CudaStream>,
    promo: Arc<CudaStream>,
    mark: CudaEvent,
    copied: CudaEvent,
    pub(in crate::runtime) stacks: std::mem::ManuallyDrop<Stacks>,
    lent: Mutex<Vec<PagedRange>>,
    parts: Vec<Part>,
    addrs: Vec<CUdeviceptr>,
    pub(in crate::runtime) slots: usize,
    trace: Option<Mutex<std::io::BufWriter<std::fs::File>>>,
    pub(in crate::runtime) bias: Option<(CudaSlice<f32>, CudaSlice<f32>)>,
    bias_dims: Option<(usize, usize)>,
    stall_ms: std::sync::atomic::AtomicU64,
    tables: Option<Vec<CudaSlice<i32>>>,
    table_launches: std::sync::atomic::AtomicU64,
    router_syncs: std::sync::atomic::AtomicU64,
    router_wait_nanos: std::sync::atomic::AtomicU64,
    load_nanos: std::sync::atomic::AtomicU64,
    layer_picks: Mutex<Vec<(u64, u64)>>,
    hot_fraction: f64,
    cached_layers: usize,
    local: usize,
    top_k: usize,
    shared: usize,
    state: Mutex<State>,
    staging: Mutex<Staging>,
    staging_pool: HostPool,
    table_route: bool,
    scored_policy: bool,
    gather: Option<Gather>,
}

pub(in crate::runtime) struct Gathering {
    pub ring: u64,
    pub seq: i32,
    pub always: i32,
}

struct GatherJob {
    cache: usize,
    host: usize,
    layer: usize,
    seq: i32,
    pairs: usize,
}

struct Gather {
    table_stage: Mutex<PinnedBuf>,
    _ring: PinnedBuf,
    base: usize,
    seqs: Vec<std::sync::atomic::AtomicI32>,
    tx: Mutex<Option<std::sync::mpsc::Sender<GatherJob>>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    error: Mutex<Option<String>>,
    ahead: Mutex<std::collections::VecDeque<(usize, i32)>>,
    furthest: std::sync::atomic::AtomicUsize,
}

const GATHER_STRIDE: usize = kir::moe::GATHER_HEADER + kir::moe::GATHER_MAX_PAIRS;

pub const GATHERS_AHEAD: usize = 2;

fn spin_until(ready: impl Fn() -> bool) {
    let mut spins = 0u32;
    while !ready() {
        spins += 1;
        if spins > 2000 {
            std::thread::sleep(std::time::Duration::from_micros(20));
        } else {
            std::hint::spin_loop();
        }
    }
}

impl Gather {
    fn served(&self, layer: usize) -> i32 {
        let ring = (self.base as *const i32).wrapping_add(layer * GATHER_STRIDE + kir::moe::GATHER_SERVED);
        unsafe { std::ptr::read_volatile(ring) }
    }

    fn keep_close(&self, layer: usize, seq: i32) {
        let mut ahead = self.ahead.lock().unwrap();
        while ahead.len() >= GATHERS_AHEAD {
            let (l, s) = ahead[0];
            spin_until(|| self.served(l) >= s);
            ahead.pop_front();
        }
        ahead.push_back((layer, seq));
        let waiting = ahead.iter().filter(|&&(l, s)| self.served(l) < s).count();
        self.furthest.fetch_max(waiting, std::sync::atomic::Ordering::Relaxed);
    }
}

fn gather_serve(rx: std::sync::mpsc::Receiver<GatherJob>) {
    let mut bound = false;
    while let Ok(job) = rx.recv() {
        let cache = unsafe { &*(job.cache as *const ExpertCache) };
        let host = unsafe { &*(job.host as *const HostExperts) };
        let gather = cache.gather.as_ref().expect("gather state");
        let base = (gather.base as *mut i32).wrapping_add(job.layer * GATHER_STRIDE);
        let mut result = Ok(());
        if !bound {
            result = cache.copy.context().bind_to_thread().map_err(anyhow::Error::from);
            bound = result.is_ok();
        }
        spin_until(|| unsafe { std::ptr::read_volatile(base.add(kir::moe::GATHER_ROUTED)) } == job.seq);
        if result.is_ok() {
            let stall = cache.stall_ms.load(std::sync::atomic::Ordering::Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(stall));
            let routed: Vec<i32> = (0..job.pairs).map(|p| unsafe { std::ptr::read_volatile(base.add(kir::moe::GATHER_HEADER + p)) }).collect();
            result = cache.gather_stage(job.layer, host, &routed, unsafe { std::ptr::read_volatile(base.add(kir::moe::GATHER_ASKED)) } == job.seq);
        }
        if let Err(e) = result {
            gather.error.lock().unwrap().get_or_insert(format!("{e:#}"));
        }
        unsafe { std::ptr::write_volatile(base.add(kir::moe::GATHER_SERVED), job.seq) };
        crate::progress::beat();
    }
}

const BULK_MIN_EXPERTS: usize = 32;

pub(in crate::runtime) const TABLE_MAX_TOKENS: usize = super::MMA_MIN_TOKENS;

struct Staging {
    buf: Option<PinnedBuf>,
    used: CudaEvent,
}

pub(in crate::runtime) struct Staged {
    pub mapping: Vec<(usize, usize)>,
}

impl ExpertCache {
    pub(in crate::runtime) fn new(
        compute: &Arc<CudaStream>,
        like: &HostExperts,
        layers: usize,
        cached_layers: usize,
        slots: usize,
        local: usize,
        shared: usize,
        settings: &OffloadSettings,
        top_k: usize,
        prior: Option<ExpertHotlist>,
        bias_dims: Option<(usize, usize)>,
        lends: bool,
    ) -> Result<Self> {
        let held = if slots > local { shared * layers } else { shared };
        let bias = match bias_dims {
            Some((inter, hidden)) => Some((compute.alloc_zeros::<f32>((slots + held) * 2 * inter)?, compute.alloc_zeros::<f32>((slots + held) * hidden)?)),
            None => None,
        };
        let ctx = compute.context().clone();
        let (stacks, ranges) = like.allocate(compute, slots + held, held, lends)?;
        let addrs = pointers(compute, &stacks);
        let (lowest, _) = cudarc::driver::result::stream::get_priority_range()?;
        let scored = (settings.policy == Policy::Score).then(|| {
            let (scratch, per_step) = crate::offload::score_pool(slots, top_k, local * cached_layers, settings);
            ExpertBook::new(layers * local, slots, scratch, &OffloadSettings { promote_per_step: per_step, ..settings.clone() })
        });
        let gathers = settings.async_gather && !settings.pointer_table && settings.policy != Policy::Score && bias_dims.is_none();
        let tables = if settings.pointer_table || gathers { Some((0..layers).map(|_| compute.alloc_zeros::<i32>(local + shared)).collect::<Result<Vec<_>, _>>()?) } else { None };
        let gather = if gathers {
            let mut ring = HostPool::new(ctx.clone()).alloc(layers * GATHER_STRIDE * 4)?;
            ring.as_mut_slice()?.fill(0);
            let base = ring.as_mut_slice()?.as_mut_ptr() as usize;
            let (tx, rx) = std::sync::mpsc::channel();
            let worker = std::thread::Builder::new().name("expert-gather".into()).spawn({
                let pulse = crate::progress::pulse();
                move || crate::progress::with_pulse(pulse, || gather_serve(rx))
            })?;
            let table_stage = HostPool::new(ctx.clone()).alloc(layers * (local + shared) * 4)?;
            Some(Gather {
                table_stage: Mutex::new(table_stage),
                _ring: ring,
                base,
                seqs: (0..layers).map(|_| std::sync::atomic::AtomicI32::new(0)).collect(),
                tx: Mutex::new(Some(tx)),
                worker: Mutex::new(Some(worker)),
                error: Mutex::new(None),
                ahead: Mutex::default(),
                furthest: Default::default(),
            })
        } else {
            None
        };
        Ok(ExpertCache {
            copy: ctx.new_stream()?,
            promo: ctx.new_stream_with_priority(lowest)?,
            mark: ctx.new_event(Some(CUevent_flags::CU_EVENT_DISABLE_TIMING))?,
            copied: ctx.new_event(Some(CUevent_flags::CU_EVENT_DISABLE_TIMING))?,
            stacks: std::mem::ManuallyDrop::new(stacks),
            lent: Mutex::new(ranges),
            parts: like.parts.clone(),
            addrs,
            slots,
            bias,
            bias_dims,
            stall_ms: std::sync::atomic::AtomicU64::new(0),
            tables,
            trace: match &settings.routing_trace {
                Some(p) => Some(Mutex::new(std::io::BufWriter::new(std::fs::File::create(p).with_context(|| format!("routing trace {p}"))?))),
                None => None,
            },
            table_launches: std::sync::atomic::AtomicU64::new(0),
            router_syncs: std::sync::atomic::AtomicU64::new(0),
            router_wait_nanos: std::sync::atomic::AtomicU64::new(0),
            load_nanos: std::sync::atomic::AtomicU64::new(0),
            layer_picks: Mutex::new(vec![(0, 0); layers]),
            hot_fraction: settings.hot_fraction.clamp(0.0, 1.0),
            cached_layers,
            local,
            top_k,
            shared,
            staging: Mutex::new(Staging { buf: None, used: ctx.new_event(Some(CUevent_flags::CU_EVENT_DISABLE_TIMING))? }),
            staging_pool: HostPool::new(ctx.clone()),
            table_route: settings.pointer_table,
            scored_policy: settings.policy == Policy::Score,
            gather,
            state: Mutex::new(State {
                book: SlotBook::new(slots, settings.policy),
                scored,
                last: vec![Vec::new(); layers],
                seen: ExpertHotlist::new(layers, local),
                prior,
                mirror: vec![Vec::new(); layers],
                stale: true,
                shared_ready: vec![false; layers],
                evicted: None,
            }),
        })
    }

    pub(in crate::runtime) fn usable_slots(&self) -> usize {
        self.state.lock().unwrap().book.slots()
    }

    pub(in crate::runtime) fn lend(&self, compute: &Arc<CudaStream>, bytes: usize) -> Result<Vec<DevicePage>> {
        let mut ranges = self.lent.lock().unwrap();
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        compute.synchronize()?;
        self.copy.synchronize()?;
        let mut g = self.state.lock().unwrap();
        g.stale = true;
        let floor = self.top_k.min(self.local);
        let mut out = Vec::new();
        while out.len() * ranges[0].granularity() < bytes && g.book.slots() > floor {
            let keep = g.book.slots() - 1;
            g.book.retire(keep);
            for (range, part) in ranges.iter_mut().zip(&self.parts).filter(|(_, p)| !p.shared) {
                for page in range.inside(keep * part.per..self.slots * part.per) {
                    match range.unmap(page) {
                        Some(memory) => out.push(memory),
                        None => break,
                    }
                }
            }
        }
        Ok(out)
    }

    pub(in crate::runtime) fn take_back(&self, compute: &Arc<CudaStream>, mut pages: Vec<DevicePage>) -> Result<Vec<DevicePage>> {
        let mut ranges = self.lent.lock().unwrap();
        compute.synchronize()?;
        self.copy.synchronize()?;
        let mut g = self.state.lock().unwrap();
        while g.book.slots() < self.slots {
            let slot = g.book.slots();
            let bare: Vec<(usize, usize)> = ranges
                .iter()
                .zip(&self.parts)
                .enumerate()
                .filter(|(_, (_, p))| !p.shared)
                .flat_map(|(i, (r, p))| r.covering(slot * p.per..(slot + 1) * p.per).filter(|&at| !r.is_mapped(at)).map(move |at| (i, at)))
                .collect();
            if bare.len() > pages.len() {
                break;
            }
            for (i, at) in bare {
                ranges[i].map(at, pages.pop())?;
            }
            g.book.extend(slot + 1);
        }
        Ok(pages)
    }

    pub(in crate::runtime) fn stats(&self) -> OffloadStats {
        let g = self.state.lock().unwrap();
        let mut s = g.scored.as_ref().map_or(g.book.stats, |b| b.stats);
        s.router_syncs = self.router_syncs.load(std::sync::atomic::Ordering::Relaxed);
        s.router_wait_nanos = self.router_wait_nanos.load(std::sync::atomic::Ordering::Relaxed);
        s.load_nanos = self.load_nanos.load(std::sync::atomic::Ordering::Relaxed);
        s
    }

    pub(in crate::runtime) fn count_router_wait(&self, nanos: u64) {
        self.router_syncs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.router_wait_nanos.fetch_add(nanos, std::sync::atomic::Ordering::Relaxed);
    }

    fn count_picks(&self, layer: usize, hits: usize, total: usize) {
        if let Some(p) = self.layer_picks.lock().unwrap().get_mut(layer) {
            p.0 += hits as u64;
            p.1 += total as u64;
        }
    }

    pub(in crate::runtime) fn layer_picks(&self) -> Vec<(u64, u64)> {
        self.layer_picks.lock().unwrap().clone()
    }

    pub(in crate::runtime) fn count_load(&self, nanos: u64) {
        self.load_nanos.fetch_add(nanos, std::sync::atomic::Ordering::Relaxed);
    }

    pub(in crate::runtime) fn scored(&self) -> bool {
        self.state.lock().unwrap().scored.is_some()
    }

    pub(in crate::runtime) fn hotlist(&self) -> ExpertHotlist {
        self.state.lock().unwrap().seen.clone()
    }

    pub(in crate::runtime) fn shared_slot(&self, layer: usize, s: usize) -> usize {
        self.slots + if self.persistent_shared() { layer * self.shared } else { 0 } + s
    }

    fn persistent_shared(&self) -> bool {
        self.slots > self.local
    }

    fn take_shared_load(&self, g: &mut State, layer: usize) -> bool {
        !self.persistent_shared() || !std::mem::replace(&mut g.shared_ready[layer], true)
    }

    fn page(&self, layer: usize, expert: usize) -> usize {
        layer * self.local + expert
    }

    fn enqueue(&self, host: &HostExperts, entry: usize, slot: usize, stats: &mut OffloadStats) -> Result<()> {
        self.enqueue_run(host, entry, slot, 1, stats)
    }

    fn enqueue_all(&self, host: &HostExperts, copies: &mut Vec<(usize, usize)>, stats: &mut OffloadStats) -> Result<()> {
        copies.sort_unstable();
        let mut runs = Vec::new();
        let mut i = 0;
        while i < copies.len() {
            let (entry, slot) = copies[i];
            let mut n = 1;
            while i + n < copies.len() && copies[i + n] == (entry + n, slot + n) {
                n += 1;
            }
            runs.push((entry, slot, n));
            i += n;
        }
        copies.clear();
        match &host.buf {
            Backing::File { file, .. } => return self.read_runs(file, host, &runs, stats),
            Backing::Model { pack, files, parts } => return self.read_model(pack, files, parts, host, &runs, stats),
            Backing::Pinned(_) => {}
        }
        for (entry, slot, n) in runs {
            self.enqueue_run(host, entry, slot, n, stats)?;
        }
        Ok(())
    }

    fn read_runs(&self, file: &Arc<dyn crate::diskio::ReadAt>, host: &HostExperts, runs: &[(usize, usize, usize)], stats: &mut OffloadStats) -> Result<()> {
        let mut st = self.staging.lock().unwrap();
        let cap = host.staging_bytes(0);
        if st.buf.is_none() {
            st.buf = Some(self.staging_pool.alloc(cap)?);
        }
        let mut jobs: Vec<(usize, usize, usize, usize)> = Vec::new();
        for &(entry, slot, count) in runs {
            for (pi, p) in host.parts.iter().enumerate() {
                let Some(span) = p.span(entry, count) else { continue };
                let step = (cap / p.per).max(1);
                let mut done = 0;
                while done < span.count {
                    let take = step.min(span.count - done);
                    jobs.push((pi, span.row + done, slot + span.skip + done, take));
                    done += take;
                }
            }
        }
        let pool = crate::diskio::shared_pool();
        let mut j = 0;
        while j < jobs.len() {
            st.used.synchronize()?;
            let base_ptr = st.buf.as_mut().unwrap().as_mut_slice()?.as_mut_ptr();
            let mut at = 0;
            let mut batch = Vec::new();
            let mut tickets = Vec::new();
            while j < jobs.len() {
                let (pi, entry, slot, take) = jobs[j];
                let p = &host.parts[pi];
                let bytes = take * p.per;
                if at + bytes > cap {
                    break;
                }
                let t = unsafe { submit_counted(&pool, file, (p.offset + entry * p.per) as u64, base_ptr.add(at), bytes, stats) };
                tickets.push(t);
                batch.push((pi, slot, at, bytes));
                at += bytes.next_multiple_of(4096);
                j += 1;
            }
            wait_counted(tickets, stats)?;
            crate::progress::beat();
            let buf = st.buf.as_ref().unwrap().as_slice()?;
            for (pi, slot, off, bytes) in batch {
                let p = &host.parts[pi];
                unsafe { cudarc::driver::result::memcpy_htod_async(self.addrs[pi] + self.offset_of(p, slot), &buf[off..off + bytes], self.copy.cu_stream()) }?;
                stats.host_to_vram_bytes += bytes as u64;
            }
            st.used.record(&self.copy)?;
        }
        Ok(())
    }

    fn read_model(
        &self,
        pack: &crate::basalt::Pack,
        files: &[Arc<dyn crate::diskio::ReadAt>],
        pages: &[Vec<Page>],
        host: &HostExperts,
        runs: &[(usize, usize, usize)],
        stats: &mut OffloadStats,
    ) -> Result<()> {
        let mut units = Vec::new();
        for &(entry, slot, count) in runs {
            for e in 0..count {
                for (pi, p) in host.parts.iter().enumerate() {
                    let Some(span) = p.span(entry + e, 1) else { continue };
                    units.push((pi, &pages[pi][span.row], slot + e));
                }
            }
        }
        let largest = units.iter().map(|&(pi, page, _)| page.staged_len(host.parts[pi].per)).max().unwrap_or(0);
        let cap = host.staging_bytes(largest);
        let mut st = self.staging.lock().unwrap();
        st.used.synchronize()?;
        if st.buf.as_ref().is_none_or(|b| b.len() < cap) {
            st.buf = None;
            st.buf = Some(self.staging_pool.alloc(cap)?);
        }
        let pool = crate::diskio::shared_pool();
        let mut j = 0;
        while j < units.len() {
            st.used.synchronize()?;
            let mut at = 0;
            let mut batch = Vec::new();
            while j < units.len() {
                let (pi, page, _) = units[j];
                let need = page.staged_len(host.parts[pi].per);
                if at + need > cap {
                    break;
                }
                at += need;
                batch.push((page, host.parts[pi].per));
                j += 1;
            }
            ensure!(!batch.is_empty(), "an expert page does not fit {cap} bytes of staging");
            let buf = st.buf.as_mut().unwrap().as_mut_slice()?;
            let read = read_pages(&pool, files, pack, &batch, buf).inspect_err(|_| stats.nvme_read_failures += 1)?;
            stats.nvme_reads += read.reads;
            stats.nvme_read_bytes += read.bytes;
            stats.nvme_wait_nanos += read.wait_nanos;
            crate::progress::beat();
            for (&(pi, _, slot), off) in units[j - batch.len()..j].iter().zip(read.at) {
                let p = &host.parts[pi];
                unsafe { cudarc::driver::result::memcpy_htod_async(self.addrs[pi] + self.offset_of(p, slot), &buf[off..off + p.per], self.copy.cu_stream()) }?;
                stats.host_to_vram_bytes += p.per as u64;
            }
            st.used.record(&self.copy)?;
        }
        Ok(())
    }

    fn offset_of(&self, part: &Part, slot: usize) -> u64 {
        ((if part.shared { slot - self.slots } else { slot }) * part.per) as u64
    }

    fn enqueue_run(&self, host: &HostExperts, entry: usize, slot: usize, count: usize, stats: &mut OffloadStats) -> Result<()> {
        match &host.buf {
            Backing::Pinned(b) => {
                let src = b.as_slice()?;
                for (p, base) in host.parts.iter().zip(&self.addrs) {
                    let Some(span) = p.span(entry, count) else { continue };
                    let from = &src[p.offset + span.row * p.per..p.offset + (span.row + span.count) * p.per];
                    unsafe { cudarc::driver::result::memcpy_htod_async(base + self.offset_of(p, slot + span.skip), from, self.copy.cu_stream()) }?;
                    stats.host_to_vram_bytes += (p.per * span.count) as u64;
                }
            }
            Backing::File { file, .. } => self.read_runs(file, host, &[(entry, slot, count)], stats)?,
            Backing::Model { pack, files, parts } => self.read_model(pack, files, parts, host, &[(entry, slot, count)], stats)?,
        }
        Ok(())
    }

    pub(in crate::runtime) fn keep_evicted(&mut self, hosts: &[Cached], host_budget: u64, room: u64) {
        if self.scored() {
            return;
        }
        let entry: usize = self.parts.iter().filter(|p| !p.shared).map(|p| p.per).sum();
        let pinned = hosts.iter().map(|(_, h, _)| h.pinned_bytes()).sum();
        let mut keeps = Vec::new();
        for (layer, host, _) in hosts {
            keeps.resize(keeps.len().max(layer + 1), false);
            keeps[*layer] = !host.is_pinned();
        }
        let outside = (keeps.iter().filter(|k| **k).count() * self.local).saturating_sub(self.slots);
        let slots = crate::offload::evicted_slots(host_budget, pinned, room, entry as u64, outside);
        if slots == 0 {
            tracing::info!(host_budget, pinned, room, entry, outside, "no host memory to spare for evicted experts, misses are read from disk");
            return;
        }
        match self.staging_pool.alloc(slots * entry) {
            Ok(buf) => {
                tracing::info!(slots, bytes = slots * entry, host_budget, pinned, room, "host memory keeps evicted experts");
                self.state.lock().unwrap().evicted = Some(EvictedTier { buf, book: EvictedBook::new(slots), slots, entry, keeps });
            }
            Err(e) => tracing::warn!(slots, bytes = slots * entry, "no host memory for evicted experts: {e:#}"),
        }
    }

    fn bring(&self, tier: &mut Option<EvictedTier>, layer: usize, host: &HostExperts, misses: &[Miss], stats: &mut OffloadStats) -> Result<()> {
        let mut cold = Vec::with_capacity(misses.len());
        for m in misses {
            let Some(t) = tier.as_mut() else {
                cold.push((m.expert, m.slot));
                continue;
            };
            let evicted = m.evicted.filter(|p| !m.swept && t.keeps.get(p / self.local).copied().unwrap_or(false));
            let wanted = self.page(layer, m.expert);
            let swap = if m.passing { t.book.pass(wanted, evicted) } else { t.book.swap(wanted, evicted) };
            let own = || self.parts.iter().zip(&self.addrs).filter(|(p, _)| !p.shared);
            if let Some(to) = swap.store {
                let mut at = to * t.entry;
                let buf = t.buf.as_mut_slice()?;
                for (p, base) in own() {
                    unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut buf[at..at + p.per], base + (m.slot * p.per) as u64, self.copy.cu_stream()) }?;
                    at += p.per;
                }
            }
            let Some(from) = swap.load else {
                cold.push((m.expert, m.slot));
                continue;
            };
            let mut at = from * t.entry;
            let buf = t.buf.as_slice()?;
            for (p, base) in own() {
                unsafe { cudarc::driver::result::memcpy_htod_async(base + (m.slot * p.per) as u64, &buf[at..at + p.per], self.copy.cu_stream()) }?;
                at += p.per;
            }
            stats.host_to_vram_bytes += t.entry as u64;
            stats.ram_hits += 1;
        }
        self.enqueue_all(host, &mut cold, stats)
    }

    fn fence(&self, compute: &Arc<CudaStream>) -> Result<()> {
        self.copied.record(&self.copy)?;
        compute.wait(&self.copied)?;
        Ok(())
    }

    pub(in crate::runtime) fn stage(&self, compute: &Arc<CudaStream>, layer: usize, host: &HostExperts, wanted: &[usize], with_shared: bool, bulk: bool) -> Result<Staged> {
        let mut g = self.state.lock().unwrap();
        let g = &mut *g;
        if bulk && host.clears_for_bulk() && wanted.len() >= BULK_MIN_EXPERTS && g.book.misses(wanted.iter().map(|&e| self.page(layer, e))) * 2 > wanted.len() {
            g.book.clear_unpinned();
        }
        g.stale = true;
        self.mark.record(compute)?;
        self.copy.wait(&self.mark)?;
        let mut stats = OffloadStats::default();
        let mut mapping = Vec::with_capacity(wanted.len());
        let mut copies = Vec::new();
        let passing = bulk && !host.is_pinned() && wanted.len() * self.cached_layers > g.book.slots();
        for &e in wanted {
            let page = self.page(layer, e);
            let got = if passing { g.book.sweep(page) } else { g.book.acquire(page, true, false) };
            let Some(Acquired { slot, copy, evicted, swept }) = got else {
                anyhow::bail!("expert cache of {} slots cannot hold {} experts at once", self.slots, wanted.len());
            };
            if copy {
                copies.push(Miss { expert: e, slot, evicted, swept, passing });
            }
            mapping.push((e, slot));
        }
        self.count_picks(layer, mapping.len() - copies.len(), mapping.len());
        let load_shared = with_shared && self.take_shared_load(g, layer);
        let queued = self.bring(&mut g.evicted, layer, host, &copies, &mut stats).and_then(|_| {
            if load_shared {
                for s in 0..self.shared {
                    self.enqueue(host, self.local + s, self.shared_slot(layer, s), &mut stats)?;
                }
            }
            Ok(())
        });
        g.book.stats.absorb_io(&stats);
        queued?;
        self.fence(compute)?;
        Ok(Staged { mapping })
    }

    pub(in crate::runtime) fn table_for(&self, compute: &Arc<CudaStream>, layer: usize, host: &HostExperts, tokens: usize) -> Result<Option<&CudaSlice<i32>>> {
        let Some(tables) = &self.tables else { return Ok(None) };
        if !self.table_route {
            return Ok(None);
        }
        let mut g = self.state.lock().unwrap();
        let g = &mut *g;
        let (table, full) = match g.scored.as_mut() {
            Some(book) => {
                book.poll(|ev| ev.is_complete());
                crate::offload::pointer_table_of(|p| book.resident(p), |e| self.page(layer, e), self.local, self.shared, self.shared_slot(layer, 0))
            }
            None => crate::offload::pointer_table(&g.book, |e| self.page(layer, e), self.local, self.shared, self.shared_slot(layer, 0)),
        };
        if crate::offload::expert_route(true, full, tokens, TABLE_MAX_TOKENS) == crate::offload::ExpertRoute::Staged {
            return Ok(None);
        }
        self.table_launches.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(book) = g.scored.as_mut() {
            book.stats.vram_hits += 1;
            let share = self.top_k as f64 / self.local.max(1) as f64;
            for e in 0..self.local {
                book.record(self.page(layer, e), share);
            }
        } else {
            for e in 0..self.local {
                g.book.touch(self.page(layer, e));
            }
        }
        if g.mirror[layer] != table {
            let (ptr, _sync) = tables[layer].device_ptr(compute);
            unsafe { cudarc::driver::result::memcpy_htod_async(ptr, &table, compute.cu_stream()) }?;
            g.mirror[layer] = table;
        }
        if self.shared > 0 && self.take_shared_load(g, layer) {
            self.mark.record(compute)?;
            self.copy.wait(&self.mark)?;
            let mut stats = OffloadStats::default();
            let queued = (0..self.shared).try_for_each(|s| self.enqueue(host, self.local + s, self.shared_slot(layer, s), &mut stats));
            match g.scored.as_mut() {
                Some(b) => b.stats.absorb_io(&stats),
                None => g.book.stats.absorb_io(&stats),
            }
            queued?;
        }
        self.fence(compute)?;
        Ok(Some(&tables[layer]))
    }

    pub(in crate::runtime) fn gathers(&self) -> bool {
        self.gather.is_some() && self.bias.is_none() && !self.scored_policy
    }

    pub(in crate::runtime) fn gather_begin(&self, compute: &Arc<CudaStream>, layer: usize, host: &HostExperts, pairs: usize) -> Result<Gathering> {
        let g = self.gather.as_ref().context("async gather is off")?;
        self.gather_check()?;
        let always = {
            let mut state = self.state.lock().unwrap();
            if std::mem::replace(&mut state.stale, false) {
                for l in 0..state.mirror.len() {
                    let Some(table) = self.changed_table(&mut state, l) else { continue };
                    let (ptr, _sync) = self.table_of(l).device_ptr(compute);
                    unsafe { cudarc::driver::result::memcpy_htod_async(ptr, &table, compute.cu_stream()) }?;
                }
            }
            self.shared > 0 && !(self.persistent_shared() && state.shared_ready[layer])
        };
        let seq = g.seqs[layer].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        g.keep_close(layer, seq);
        let job = GatherJob { cache: self as *const ExpertCache as usize, host: host as *const HostExperts as usize, layer, seq, pairs };
        g.tx.lock().unwrap().as_ref().context("gather worker stopped")?.send(job).map_err(|_| anyhow::anyhow!("gather worker stopped"))?;
        Ok(Gathering { ring: (g.base + layer * GATHER_STRIDE * 4) as u64, seq, always: i32::from(always) })
    }

    pub(in crate::runtime) fn furthest_gather(&self) -> usize {
        self.gather.as_ref().map_or(0, |g| g.furthest.load(std::sync::atomic::Ordering::Relaxed))
    }

    pub(in crate::runtime) fn gather_check(&self) -> Result<()> {
        match self.gather.as_ref().and_then(|g| g.error.lock().unwrap().take()) {
            Some(e) => anyhow::bail!("expert gather: {e}"),
            None => Ok(()),
        }
    }

    fn changed_table(&self, g: &mut State, layer: usize) -> Option<Vec<i32>> {
        let (table, _) = crate::offload::pointer_table(&g.book, |e| self.page(layer, e), self.local, self.shared, self.shared_slot(layer, 0));
        (g.mirror[layer] != table).then(|| {
            g.mirror[layer].clone_from(&table);
            table
        })
    }

    pub(in crate::runtime) fn table_of(&self, layer: usize) -> &CudaSlice<i32> {
        &self.tables.as_ref().expect("pointer tables")[layer]
    }

    fn gather_stage(&self, layer: usize, host: &HostExperts, routed: &[i32], asked: bool) -> Result<()> {
        let mut used: Vec<usize> = routed.iter().filter(|&&e| e >= 0 && (e as usize) < self.local).map(|&e| e as usize).collect();
        used.sort_unstable();
        used.dedup();
        self.observe(layer, &used);
        let mut state = self.state.lock().unwrap();
        let g = &mut *state;
        let mut stats = OffloadStats::default();
        let mut copies = Vec::new();
        if !asked {
            for &e in used.iter().filter(|&&e| g.book.resident(self.page(layer, e)).is_some()).collect::<Vec<_>>() {
                g.book.acquire(self.page(layer, e), false, false);
            }
            self.count_picks(layer, used.len(), used.len());
            return Ok(());
        }
        for &e in &used {
            let Some(Acquired { slot, copy, evicted, swept }) = g.book.acquire(self.page(layer, e), true, false) else {
                anyhow::bail!("expert cache of {} slots cannot hold {} experts at once", self.slots, used.len());
            };
            if copy {
                copies.push(Miss { expert: e, slot, evicted, swept, passing: false });
            }
        }
        self.count_picks(layer, used.len() - copies.len(), used.len());
        let load_shared = self.shared > 0 && self.take_shared_load(g, layer);
        let queued = self.bring(&mut g.evicted, layer, host, &copies, &mut stats).and_then(|_| {
            if load_shared {
                for s in 0..self.shared {
                    self.enqueue(host, self.local + s, self.shared_slot(layer, s), &mut stats)?;
                }
            }
            Ok(())
        });
        g.book.stats.absorb_io(&stats);
        queued?;
        let mut touched: Vec<usize> = copies.iter().filter_map(|m| m.evicted.map(|p| p / self.local)).chain([layer]).collect();
        touched.sort_unstable();
        touched.dedup();
        let gather = self.gather.as_ref().expect("gather state");
        let mut stage = gather.table_stage.lock().unwrap();
        let width = (self.local + self.shared) * 4;
        for l in touched {
            let Some(table) = self.changed_table(g, l) else { continue };
            let (ptr, _sync) = self.table_of(l).device_ptr(&self.copy);
            let bytes = &mut stage.as_mut_slice()?[l * width..(l + 1) * width];
            bytes.copy_from_slice(as_bytes(&table));
            unsafe { cudarc::driver::result::memcpy_htod_async(ptr, &*bytes, self.copy.cu_stream()) }?;
        }
        g.book.unpin_all();
        drop(state);
        self.copy.synchronize()?;
        Ok(())
    }

    pub(in crate::runtime) fn table_launches(&self) -> u64 {
        self.table_launches.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(in crate::runtime) fn evict(&self, layer: usize, expert: usize) -> bool {
        let mut g = self.state.lock().unwrap();
        g.stale = true;
        let page = self.page(layer, expert);
        match g.scored.as_mut() {
            Some(b) => b.evict(page),
            None => g.book.evict(page),
        }
    }

    pub(in crate::runtime) fn promote(&self, compute: &Arc<CudaStream>, layer: usize, host: &HostExperts, expert: usize, bias: Bias) -> Result<()> {
        if self.scored() {
            let mut g = self.state.lock().unwrap();
            let book = g.scored.as_mut().expect("score policy");
            let Some(slot) = book.fill(&[self.page(layer, expert)]).first().map(|p| p.1) else { return Ok(()) };
            drop(g);
            self.load_group(compute, layer, host, &[(expert, slot, true)], false, bias)?;
            return Ok(());
        }
        self.prefetch(compute, layer, host, &[expert])?;
        self.fence(compute)
    }

    pub(in crate::runtime) fn release(&self) {
        self.state.lock().unwrap().book.unpin_all();
    }

    pub(in crate::runtime) fn plan_scored(&self, layer: usize, routed: &[(usize, usize)], rows: usize, borrow: bool) -> Result<Vec<Vec<(usize, usize, bool)>>> {
        let mut g = self.state.lock().unwrap();
        let book = g.scored.as_mut().expect("score policy");
        book.poll(|ev| ev.is_complete());
        let pages: Vec<usize> = routed.iter().map(|&(e, _)| self.page(layer, e)).collect();
        let groups = book.plan(&pages, borrow)?;
        let missed: usize = groups.iter().flatten().filter(|p| p.copy).count();
        self.count_picks(layer, pages.len() - missed.min(pages.len()), pages.len());
        for &(e, uses) in routed {
            book.record(self.page(layer, e), uses as f64 / rows.max(1) as f64);
        }
        Ok(groups.into_iter().map(|grp| grp.into_iter().map(|p| (p.page - layer * self.local, p.slot, p.copy)).collect()).collect())
    }

    pub(in crate::runtime) fn load_group(&self, compute: &Arc<CudaStream>, layer: usize, host: &HostExperts, group: &[(usize, usize, bool)], with_shared: bool, bias: Bias) -> Result<()> {
        let mut copies: Vec<(usize, usize)> = group.iter().filter(|g| g.2).map(|g| (g.0, g.1)).collect();
        for &(e, slot) in &copies {
            self.copy_bias(compute, bias, e, slot)?;
        }
        let with_shared = with_shared && self.take_shared_load(&mut self.state.lock().unwrap(), layer);
        if copies.is_empty() && !with_shared {
            return Ok(());
        }
        self.mark.record(compute)?;
        self.copy.wait(&self.mark)?;
        let mut stats = OffloadStats::default();
        let queued = self.enqueue_all(host, &mut copies, &mut stats).and_then(|_| {
            if with_shared {
                for s in 0..self.shared {
                    self.enqueue(host, self.local + s, self.shared_slot(layer, s), &mut stats)?;
                }
            }
            Ok(())
        });
        if let Some(b) = self.state.lock().unwrap().scored.as_mut() {
            b.stats.absorb_io(&stats);
        }
        queued?;
        self.fence(compute)
    }

    pub(in crate::runtime) fn end_step(&self, compute: &Arc<CudaStream>, hosts: &[Cached]) -> Result<()> {
        let mut g = self.state.lock().unwrap();
        let Some(book) = g.scored.as_mut() else { return Ok(()) };
        self.mark.record(compute)?;
        self.promo.wait(&self.mark)?;
        let mut engine = Promotions { cache: self, hosts, stats: OffloadStats::default() };
        let promoted = book.end_step(&mut engine);
        book.stats.absorb_io(&engine.stats);
        promoted.map(|_| ())
    }

    fn copy_bias(&self, stream: &Arc<CudaStream>, src: Bias, e: usize, slot: usize) -> Result<()> {
        let (Some((gate_up, down)), Some((inter, hidden))) = (&self.bias, self.bias_dims) else { return Ok(()) };
        for (from, to, per) in [(src.0, gate_up, 2 * inter), (src.1, down, hidden)] {
            let (s, _a) = from.device_ptr(stream);
            let (d, _b) = to.device_ptr(stream);
            unsafe { cudarc::driver::result::memcpy_dtod_async(d + (slot * per * 4) as u64, s + (e * per * 4) as u64, per * 4, stream.cu_stream()) }?;
        }
        Ok(())
    }

    pub(in crate::runtime) fn stall_promotions(&self, ms: u64) {
        self.stall_ms.store(ms, std::sync::atomic::Ordering::Relaxed);
    }

    fn stall_promotion(&self, stream: &Arc<CudaStream>) -> Result<()> {
        unsafe extern "C" fn sleep(ms: *mut std::ffi::c_void) {
            std::thread::sleep(std::time::Duration::from_millis(ms as u64));
        }
        let ms = self.stall_ms.load(std::sync::atomic::Ordering::Relaxed);
        if ms > 0 {
            unsafe { cudarc::driver::result::stream::launch_host_function(stream.cu_stream(), sleep, ms as usize as *mut std::ffi::c_void) }?;
        }
        Ok(())
    }

    pub(in crate::runtime) fn observe(&self, layer: usize, used: &[usize]) {
        if let Some(t) = &self.trace {
            use std::io::Write;
            let line: String = used.iter().map(|e| format!(" {e}")).collect();
            let _ = writeln!(t.lock().unwrap(), "{layer}{line}");
        }
        let mut g = self.state.lock().unwrap();
        for &e in used {
            g.seen.record(layer, e);
        }
        g.last[layer] = used.to_vec();
    }

    pub(in crate::runtime) fn predicted(&self, layer: usize, k: usize) -> Vec<usize> {
        let g = self.state.lock().unwrap();
        let mut v = g.last[layer].clone();
        if v.is_empty()
            && let Some(p) = &g.prior
        {
            v = p.top(layer, k);
        }
        v.sort_unstable();
        v
    }

    pub(in crate::runtime) fn prefetch(&self, compute: &Arc<CudaStream>, layer: usize, host: &HostExperts, experts: &[usize]) -> Result<()> {
        if !host.loads_ahead() {
            return Ok(());
        }
        self.mark.record(compute)?;
        self.copy.wait(&self.mark)?;
        let mut g = self.state.lock().unwrap();
        let g = &mut *g;
        g.stale = true;
        let mut stats = OffloadStats::default();
        let mut queued = Ok(());
        for &e in experts {
            if let Some(Acquired { slot, copy: true, evicted, swept }) = g.book.acquire(self.page(layer, e), false, true)
                && let Err(err) = self.bring(&mut g.evicted, layer, host, &[Miss { expert: e, slot, evicted, swept, passing: false }], &mut stats)
            {
                queued = Err(err);
                break;
            }
        }
        g.book.stats.absorb_io(&stats);
        queued
    }

    pub(in crate::runtime) fn warm(&self, compute: &Arc<CudaStream>, hosts: &[Cached], top_k: usize) -> Result<()> {
        if self.scored() {
            return self.warm_scored(compute, hosts, top_k);
        }
        let mut by_heat = Vec::new();
        let hot: Vec<(usize, usize)> = {
            let g = self.state.lock().unwrap();
            if self.tables.is_some() && self.slots >= self.local * hosts.len() {
                hosts.iter().flat_map(|(l, _, _)| (0..self.local).map(move |e| (*l, e))).collect()
            } else {
                let Some(prior) = &g.prior else { return Ok(()) };
                let reserve = (self.slots as f64 * self.hot_fraction) as usize;
                let spare = if reserve > 0 { 0 } else { g.evicted.as_ref().map_or(0, |t| t.slots) };
                let mut pairs = prior.hottest(if reserve > 0 { reserve } else { self.slots + spare });
                let mut warm = pairs.split_off(pairs.len().min(if reserve > 0 { reserve } else { self.slots }));
                by_heat.extend(pairs.iter().map(|&(l, e)| self.page(l, e)));
                pairs.sort_unstable();
                warm.reverse();
                warm.extend(pairs);
                warm
            }
        };
        let reserve = (self.slots as f64 * self.hot_fraction) as usize;
        self.mark.record(compute)?;
        self.copy.wait(&self.mark)?;
        let mut g = self.state.lock().unwrap();
        let g = &mut *g;
        let mut stats = OffloadStats::default();
        let mut queued = Ok(());
        for (layer, e) in hot {
            let Some((_, host, _)) = hosts.iter().find(|(l, _, _)| *l == layer) else { continue };
            let got = if reserve > 0 { g.book.reserve(self.page(layer, e)) } else { g.book.acquire(self.page(layer, e), false, true) };
            if let Some(Acquired { slot, copy: true, evicted, swept }) = got
                && let Err(err) = self.bring(&mut g.evicted, layer, host, &[Miss { expert: e, slot, evicted, swept, passing: false }], &mut stats)
            {
                queued = Err(err);
                break;
            }
        }
        g.book.stats.absorb_io(&stats);
        queued?;
        for page in by_heat.into_iter().rev() {
            g.book.touch(page);
        }
        self.fence(compute)?;
        tracing::info!(
            seeded = g.book.resident_count(),
            slots = self.slots,
            in_host_memory = g.evicted.as_ref().map_or(0, |t| t.book.len()),
            read_bytes = stats.nvme_read_bytes,
            "expert cache seeded"
        );
        Ok(())
    }

    fn warm_scored(&self, compute: &Arc<CudaStream>, hosts: &[Cached], top_k: usize) -> Result<()> {
        let mut g = self.state.lock().unwrap();
        let g = &mut *g;
        let book = g.scored.as_mut().expect("score policy");
        let placed = if self.tables.is_some() && self.slots >= self.local * hosts.len() {
            let pages: Vec<usize> = hosts.iter().flat_map(|(l, _, _)| (0..self.local).map(move |e| l * self.local + e)).collect();
            book.fill(&pages)
        } else {
            let Some(prior) = &g.prior else { return Ok(()) };
            book.seed(prior, self.local, top_k)
        };
        self.mark.record(compute)?;
        self.copy.wait(&self.mark)?;
        let mut stats = OffloadStats::default();
        let mut queued = Ok(());
        for (page, slot) in placed {
            let Some(&(_, host, bias)) = hosts.iter().find(|(l, _, _)| *l == page / self.local) else { continue };
            if let Err(err) = self.copy_bias(&self.copy, bias, page % self.local, slot) {
                queued = Err(err);
                break;
            }
            if let Err(err) = self.enqueue(host, page % self.local, slot, &mut stats) {
                queued = Err(err);
                break;
            }
        }
        book.stats.absorb_io(&stats);
        queued?;
        self.fence(compute)
    }

    pub(in crate::runtime) fn detach(&self, compute: &Arc<CudaStream>) {
        if let Some(g) = &self.gather {
            g.tx.lock().unwrap().take();
            if let Some(w) = g.worker.lock().unwrap().take() {
                let _ = w.join();
            }
        }
        let _ = compute.synchronize();
        let _ = self.copy.synchronize();
        let _ = self.promo.synchronize();
    }
}

unsafe fn submit_counted(pool: &crate::diskio::IoPool, file: &Arc<dyn crate::diskio::ReadAt>, offset: u64, dst: *mut u8, len: usize, stats: &mut OffloadStats) -> crate::diskio::Ticket {
    stats.nvme_reads += 1;
    stats.nvme_read_bytes += len as u64;
    unsafe { pool.read(file, offset, dst, len) }
}

fn wait_counted(tickets: Vec<crate::diskio::Ticket>, stats: &mut OffloadStats) -> Result<()> {
    let started = std::time::Instant::now();
    let mut first = Ok(());
    for t in tickets {
        if let Err(e) = t.wait() {
            stats.nvme_read_failures += 1;
            if first.is_ok() {
                first = Err(e);
            }
        }
    }
    stats.nvme_wait_nanos += started.elapsed().as_nanos() as u64;
    first
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diskio::{IoPool, ReadAt};
    use std::time::Duration;

    struct Throttled {
        bytes_per_sec: f64,
        fail: bool,
    }

    impl ReadAt for Throttled {
        fn read_at(&self, buf: &mut [u8], _: u64) -> std::io::Result<()> {
            std::thread::sleep(Duration::from_secs_f64(buf.len() as f64 / self.bytes_per_sec));
            if self.fail {
                return Err(std::io::Error::other("drive gone"));
            }
            buf.fill(7);
            Ok(())
        }
    }

    fn run(fail: bool, reads: usize, bytes: usize) -> (Result<()>, OffloadStats, Vec<u8>) {
        let pool = IoPool::new(2);
        let file: Arc<dyn ReadAt> = Arc::new(Throttled { bytes_per_sec: 200e6, fail });
        let mut dst = vec![0u8; reads * bytes];
        let mut stats = OffloadStats::default();
        let base = dst.as_mut_ptr();
        let tickets: Vec<_> = (0..reads).map(|i| unsafe { submit_counted(&pool, &file, (i * bytes) as u64, base.add(i * bytes), bytes, &mut stats) }).collect();
        let r = wait_counted(tickets, &mut stats);
        (r, stats, dst)
    }

    #[test]
    fn every_entry_of_every_stacked_kind_is_copied_from_its_own_bytes() {
        let (local, shared) = (4usize, 2usize);
        let entries = local + shared;
        let kinds = [
            (Stacked::Bf16(vec![0; entries * 4]), entries),
            (Stacked::Fp4 { packed: vec![0; entries * 8], scales: vec![0; entries * 4], inv_global: vec![0.0; entries], input_global: 1.0 }, entries),
            (Stacked::Fp8 { values: vec![0; entries * 8], grid: vec![0.0; entries] }, entries),
            (Stacked::Block { packed: vec![0; entries * 8], scales: vec![0; entries * 4] }, entries),
            (Stacked::Ggml { data: vec![0; entries * 8], tables: vec![0; entries] }, entries),
            (Stacked::Trellis { tiles: vec![0; local * 8], slots: vec![0; local * 4], shared: vec![0; shared * 4] }, local),
        ];
        for (stacked, routed) in &kinds {
            let (kind, comps) = comps(stacked);
            let parts: Vec<Part> = comps.iter().map(|(c, row)| Part::of(0, c.len(), *row, local, shared).unwrap()).collect();
            for entry in 0..entries {
                let copied = parts.iter().filter(|p| p.span(entry, 1).is_some()).count();
                let expected = if *routed == entries {
                    parts.len()
                } else if entry < local {
                    parts.len() - 1
                } else {
                    1
                };
                assert_eq!(copied, expected, "{kind:?} entry {entry}");
            }
            for p in &parts {
                let run = p.span(0, entries).unwrap();
                assert_eq!((run.row, run.skip, run.count), (0, p.first, p.held), "{kind:?}");
            }
        }
    }

    #[test]
    fn the_staging_buffer_is_sized_by_the_experts_and_not_by_the_table_they_share() {
        let part = |per: usize, shared: bool| Part { offset: 0, per, first: 0, held: 0, shared };
        let file: Arc<dyn ReadAt> = Arc::new(Throttled { bytes_per_sec: 1e9, fail: false });
        let host = |parts| HostExperts { buf: Backing::File { file: file.clone(), path: std::path::PathBuf::new() }, kinds: [Kind::Trellis; 3], input_globals: [1.0; 3], parts };
        assert_eq!(host(vec![part(13_500_000, false), part(70_000_000, true)]).staging_bytes(0), 13_500_000 * 64);
        assert_eq!(host(vec![part(1000, false), part(70_000_000, true)]).staging_bytes(0), 70_000_000, "one shared page still fits");
        assert_eq!(host(vec![part(1000, false)]).staging_bytes(90_000_000), 90_000_000);
    }

    #[test]
    fn experts_on_disk_are_neither_loaded_ahead_nor_cleared_for_a_prefill() {
        let file: Arc<dyn ReadAt> = Arc::new(Throttled { bytes_per_sec: 1e9, fail: false });
        let host = HostExperts { buf: Backing::File { file, path: std::path::PathBuf::new() }, kinds: [Kind::Trellis; 3], input_globals: [1.0; 3], parts: vec![] };
        assert!(!host.loads_ahead() && !host.clears_for_bulk());
    }

    #[test]
    fn a_cache_slot_is_one_expert_not_one_expert_divided_by_the_expert_count() {
        let file: Arc<dyn ReadAt> = Arc::new(Throttled { bytes_per_sec: 1e9, fail: false });
        let host = HostExperts {
            buf: Backing::File { file, path: std::path::PathBuf::new() },
            kinds: [Kind::Block, Kind::Block, Kind::Block],
            input_globals: [1.0; 3],
            parts: vec![Part { offset: 0, per: 10_000_000, first: 0, held: 0, shared: false }, Part { offset: 0, per: 8_800_000, first: 0, held: 0, shared: false }],
        };
        assert_eq!(host.slot_bytes(), 18_800_000);
    }

    #[test]
    fn expert_reads_count_reads_bytes_and_wait_time() {
        let (r, stats, dst) = run(false, 6, 1 << 20);
        r.unwrap();
        assert!(dst.iter().all(|&b| b == 7));
        assert_eq!(stats.nvme_reads, 6);
        assert_eq!(stats.nvme_read_bytes, 6 << 20);
        assert_eq!(stats.nvme_read_failures, 0);
        assert!(stats.nvme_wait_nanos > 0);
    }

    #[test]
    fn failed_expert_reads_are_counted() {
        let (r, stats, _) = run(true, 3, 4096);
        assert!(r.is_err());
        assert_eq!(stats.nvme_reads, 3);
        assert_eq!(stats.nvme_read_failures, 3);
    }
}
