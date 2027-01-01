use super::{DeviceLayer, Runtime, cfg};
use crate::weights::{MoeWeights, Stacked};
use anyhow::{Context, Result};
use cudarc::driver::{CudaFunction, CudaSlice, DevicePtr, LaunchConfig};
use std::sync::Arc;

pub(super) mod experts;

pub(super) enum StackWeights {
    Bf16(CudaSlice<u16>),
    Fp4 { packed: CudaSlice<u8>, scales: CudaSlice<u8>, inv_global: CudaSlice<f32>, input_global: f32 },
    Fp8 { values: CudaSlice<u8>, grid: CudaSlice<f32> },
    Block { packed: CudaSlice<u8>, scales: CudaSlice<u8>, shared: Option<CudaSlice<u16>> },
    Ggml { data: CudaSlice<u8>, tables: CudaSlice<u32> },
    Trellis { tiles: CudaSlice<u8>, slots: CudaSlice<u16>, shared: CudaSlice<u16> },
}

pub(super) struct DeviceMoe {
    router: CudaSlice<u16>,
    parallel: Option<DeviceParallel>,
    shared_gate: CudaSlice<f32>,
    score_bias: CudaSlice<f32>,
    image_bias: CudaSlice<f32>,
    router_bias: CudaSlice<f32>,
    gate_up_bias: CudaSlice<f32>,
    down_bias: CudaSlice<f32>,
    hash_table: CudaSlice<i32>,
    hashed: i32,
    stacks: Option<Stacks>,
    pub(super) host: Option<experts::HostExperts>,
    index: usize,
}

pub(super) type Bias<'a> = (&'a CudaSlice<f32>, &'a CudaSlice<f32>);

pub(super) struct DeviceParallel {
    router: CudaSlice<f32>,
    input: CudaSlice<f32>,
    expert_scale: CudaSlice<f32>,
    pub(super) post_dense: CudaSlice<f32>,
    pub(super) post_experts: CudaSlice<f32>,
}

impl DeviceParallel {
    fn upload(stream: &Arc<cudarc::driver::CudaStream>, n: &crate::weights::ParallelNorms) -> Result<Self> {
        Ok(DeviceParallel {
            router: stream.clone_htod(&n.router)?,
            input: stream.clone_htod(&n.input)?,
            expert_scale: stream.clone_htod(&n.expert_scale)?,
            post_dense: stream.clone_htod(&n.post_dense)?,
            post_experts: stream.clone_htod(&n.post_experts)?,
        })
    }

    fn bytes(&self) -> u64 {
        (self.router.num_bytes() + self.input.num_bytes() + self.expert_scale.num_bytes() + self.post_dense.num_bytes() + self.post_experts.num_bytes()) as u64
    }
}

pub(super) struct Stacks {
    pub(super) gate: StackWeights,
    pub(super) up: StackWeights,
    pub(super) down: StackWeights,
}

impl StackWeights {
    fn upload(stream: &Arc<cudarc::driver::CudaStream>, s: &Stacked) -> Result<Self> {
        Ok(match s {
            Stacked::Filed(f) => Self::upload(stream, &f.materialize()?)?,
            Stacked::Bf16(w) => StackWeights::Bf16(stream.clone_htod(w)?),
            Stacked::Fp8 { values, grid } => StackWeights::Fp8 { values: stream.clone_htod(values)?, grid: stream.clone_htod(grid)? },
            Stacked::Block { packed, scales } => StackWeights::Block { packed: stream.clone_htod(packed)?, scales: stream.clone_htod(scales)?, shared: None },
            Stacked::Ggml { data, tables } => StackWeights::Ggml { data: stream.clone_htod(data)?, tables: stream.clone_htod(tables)? },
            Stacked::Trellis { tiles, slots, shared } => {
                StackWeights::Trellis { tiles: stream.clone_htod(tiles)?, slots: stream.clone_htod(slots)?, shared: stream.clone_htod(if shared.is_empty() { &[0u16][..] } else { shared })? }
            }
            Stacked::Fp4 { packed, scales, inv_global, input_global } => {
                StackWeights::Fp4 { input_global: *input_global, packed: stream.clone_htod(packed)?, scales: stream.clone_htod(scales)?, inv_global: stream.clone_htod(inv_global)? }
            }
        })
    }

    fn bytes(&self) -> u64 {
        (match self {
            StackWeights::Bf16(w) => w.num_bytes(),
            StackWeights::Fp8 { values, grid } => values.num_bytes() + grid.num_bytes(),
            StackWeights::Block { packed, scales, shared } => packed.num_bytes() + scales.num_bytes() + shared.as_ref().map_or(0, |s| s.num_bytes()),
            StackWeights::Ggml { data, tables } => data.num_bytes() + tables.num_bytes(),
            StackWeights::Trellis { tiles, slots, shared } => tiles.num_bytes() + slots.num_bytes() + shared.num_bytes(),
            StackWeights::Fp4 { packed, scales, inv_global, .. } => packed.num_bytes() + scales.num_bytes() + inv_global.num_bytes(),
        }) as u64
    }

    fn mma_ready(&self) -> bool {
        matches!(self, StackWeights::Fp4 { .. } | StackWeights::Block { .. })
    }

    fn leak(self) {
        match self {
            StackWeights::Bf16(w) => {
                w.leak();
            }
            StackWeights::Fp8 { values, grid } => {
                values.leak();
                grid.leak();
            }
            StackWeights::Block { packed, scales, shared } => {
                packed.leak();
                scales.leak();
                shared.map(CudaSlice::leak);
            }
            StackWeights::Ggml { data, tables } => {
                data.leak();
                tables.leak();
            }
            StackWeights::Trellis { tiles, slots, shared } => {
                tiles.leak();
                slots.leak();
                shared.leak();
            }
            StackWeights::Fp4 { packed, scales, inv_global, .. } => {
                packed.leak();
                scales.leak();
                inv_global.leak();
            }
        }
    }

    fn leak_blocks(self) {
        if let StackWeights::Block { packed, scales, .. } = self {
            packed.leak();
            scales.leak();
        }
    }

    fn suffix(&self) -> &'static str {
        match self {
            StackWeights::Bf16(_) => "bf16",
            StackWeights::Fp4 { .. } => "fp4",
            StackWeights::Fp8 { .. } => "fp8",
            StackWeights::Block { .. } => "mx",
            StackWeights::Ggml { .. } => "gg",
            StackWeights::Trellis { .. } => "tr",
        }
    }
}

impl DeviceMoe {
    pub(super) fn upload(stream: &Arc<cudarc::driver::CudaStream>, m: &MoeWeights, index: usize, cached: Option<(&experts::ExpertStore, usize, usize)>) -> Result<Self> {
        let (stacks, host) = match cached {
            Some((pool, local, shared)) => (None, Some(experts::HostExperts::pack(pool, m, local, shared)?)),
            None => (Some(Stacks { gate: StackWeights::upload(stream, &m.gate)?, up: StackWeights::upload(stream, &m.up)?, down: StackWeights::upload(stream, &m.down)? }), None),
        };
        let stacks = match (stacks, &m.shared) {
            (Some(mut st), Some(rows)) => {
                for (w, values) in [&mut st.gate, &mut st.up, &mut st.down].into_iter().zip(rows) {
                    let StackWeights::Block { shared, .. } = w else { anyhow::bail!("a separate shared expert needs block experts") };
                    *shared = Some(stream.clone_htod(values)?);
                }
                Some(st)
            }
            (stacks, _) => stacks,
        };
        Self::around(stream, m, index, stacks, host)
    }

    pub(super) fn upload_paged(stream: &Arc<cudarc::driver::CudaStream>, m: &MoeWeights, index: usize, ranges: &mut Vec<crate::statepool::PagedRange>) -> Result<Self> {
        let rows = m.shared.as_ref().map(|r| r.iter().map(Some).collect::<Vec<_>>()).unwrap_or_else(|| vec![None; 3]);
        let mut stacks = Vec::new();
        for (s, shared) in [&m.gate, &m.up, &m.down].into_iter().zip(rows) {
            let Stacked::Block { packed, scales } = s else { anyhow::bail!("only block experts are held in pages") };
            let mut room = |len: usize| -> Result<CudaSlice<u8>> {
                let range = crate::statepool::PagedRange::reserve(stream.context(), len)?;
                let slice = range.slice(stream, len);
                ranges.push(range);
                Ok(slice)
            };
            stacks.push(StackWeights::Block { packed: room(packed.len())?, scales: room(scales.len())?, shared: shared.map(|v| stream.clone_htod(v)).transpose()? });
        }
        let [gate, up, down] = <[StackWeights; 3]>::try_from(stacks).map_err(|_| anyhow::anyhow!("three expert stacks"))?;
        Self::around(stream, m, index, Some(Stacks { gate, up, down }), None)
    }

    pub(super) fn fill_paged(&mut self, stream: &Arc<cudarc::driver::CudaStream>, from: &[Stacked; 3]) -> Result<()> {
        let st = self.stacks.as_mut().context("the experts are not resident")?;
        for (to, from) in [&mut st.gate, &mut st.up, &mut st.down].into_iter().zip(from) {
            let (StackWeights::Block { packed, scales, .. }, Stacked::Block { packed: p, scales: s }) = (to, from) else { anyhow::bail!("only block experts are held in pages") };
            stream.memcpy_htod(p, packed)?;
            stream.memcpy_htod(s, scales)?;
        }
        Ok(stream.synchronize()?)
    }

    pub(super) fn leak_paged(&mut self) {
        if let Some(st) = self.stacks.take() {
            st.gate.leak_blocks();
            st.up.leak_blocks();
            st.down.leak_blocks();
        }
    }

    fn around(stream: &Arc<cudarc::driver::CudaStream>, m: &MoeWeights, index: usize, stacks: Option<Stacks>, host: Option<experts::HostExperts>) -> Result<Self> {
        Ok(DeviceMoe {
            index,
            stacks,
            host,
            router: stream.clone_htod(&m.router)?,
            parallel: m.norms.as_ref().map(|n| DeviceParallel::upload(stream, n)).transpose()?,
            shared_gate: stream.clone_htod(m.shared_gate.as_deref().unwrap_or(&[0.0]))?,
            score_bias: stream.clone_htod(m.score_bias.as_deref().unwrap_or(&[0.0]))?,
            image_bias: stream.clone_htod(m.image_bias.as_deref().or(m.score_bias.as_deref()).unwrap_or(&[0.0]))?,
            router_bias: stream.clone_htod(m.router_bias.as_deref().unwrap_or(&[0.0]))?,
            gate_up_bias: stream.clone_htod(m.gate_up_bias.as_deref().unwrap_or(&[0.0]))?,
            down_bias: stream.clone_htod(m.down_bias.as_deref().unwrap_or(&[0.0]))?,
            hash_table: stream.clone_htod(m.hash_table.as_deref().unwrap_or(&[0]))?,
            hashed: i32::from(m.hash_table.is_some()),
        })
    }

    pub(super) fn upload_with<'a>(stream: &'a Arc<cudarc::driver::CudaStream>) -> impl Fn(&MoeWeights) -> Result<Self> + 'a {
        move |m| Self::upload(stream, m, usize::MAX, None)
    }

    pub(super) fn is_cached(&self) -> bool {
        self.host.is_some()
    }

    pub(super) fn parallel(&self) -> Option<&DeviceParallel> {
        self.parallel.as_ref()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.parallel.as_ref().map_or(0, DeviceParallel::bytes)
            + (self.router.num_bytes()
                + self.shared_gate.num_bytes()
                + self.score_bias.num_bytes()
                + self.image_bias.num_bytes()
                + self.router_bias.num_bytes()
                + self.gate_up_bias.num_bytes()
                + self.down_bias.num_bytes()
                + self.hash_table.num_bytes()) as u64
            + self.stacks.as_ref().map_or(0, |s| s.gate.bytes() + s.up.bytes() + s.down.bytes())
    }
}

pub(super) struct MoeBuffers {
    xn: CudaSlice<f32>,
    xp: CudaSlice<f32>,
    idx: CudaSlice<i32>,
    coef: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    act: CudaSlice<f32>,
    out: CudaSlice<f32>,
    offsets: CudaSlice<i32>,
    sorted: CudaSlice<i32>,
    row_groups: CudaSlice<i32>,
    mma: Option<MmaBuffers>,
    mma8: Option<Mma8Buffers>,
    mmb: Option<MmbBuffers>,
}

struct MmbBuffers {
    xh: CudaSlice<u16>,
    xl: CudaSlice<u16>,
    ah: CudaSlice<u16>,
    al: CudaSlice<u16>,
    tiles: CudaSlice<i32>,
}

struct Mma8Buffers {
    xq: CudaSlice<u8>,
    xs: CudaSlice<f32>,
    aq: CudaSlice<u8>,
    as_: CudaSlice<f32>,
    tiles: CudaSlice<i32>,
}

struct MmaBuffers {
    xq: CudaSlice<u8>,
    xs: CudaSlice<u8>,
    xq2: CudaSlice<u8>,
    xs2: CudaSlice<u8>,
    aq: CudaSlice<u8>,
    as_: CudaSlice<u8>,
    aq2: CudaSlice<u8>,
    as2: CudaSlice<u8>,
    tiles: CudaSlice<i32>,
}

pub const MMA_MIN_TOKENS: usize = 8;

pub const GROUP_MIN_TOKENS: usize = 17;

const GROUPED_ROWS_WORTH_IT: usize = 3;

impl MoeBuffers {
    pub(super) fn new(stream: &Arc<cudarc::driver::CudaStream>, rows: usize, spec: &crate::spec::Spec, mma: bool, mma8: bool, mmb: bool) -> Result<Self> {
        let m = spec.moe.as_ref().expect("moe buffers need [moe]");
        let pairs = rows * m.pairs();
        let scaled = m.input_scaled;
        let inputs = if scaled { pairs } else { rows };
        Ok(MoeBuffers {
            xn: stream.alloc_zeros(rows * spec.dims.hidden)?,
            xp: stream.alloc_zeros(if scaled { pairs * spec.dims.hidden } else { 1 })?,
            idx: stream.alloc_zeros(pairs)?,
            coef: stream.alloc_zeros(pairs)?,
            logits: stream.alloc_zeros(rows * (m.experts + 1))?,
            act: stream.alloc_zeros(pairs * m.expert_intermediate)?,
            out: stream.alloc_zeros(pairs * m.width(spec.dims.hidden))?,
            offsets: stream.alloc_zeros(m.experts + 2)?,
            sorted: stream.alloc_zeros(pairs)?,
            row_groups: stream.alloc_zeros(if m.expert_trellis.is_some() { 3 * (m.experts + m.shared_slots() + pairs / kir::trellis::GROUP_ROWS) } else { 1 })?,
            mma: if mma {
                let pad = crate::dequant::DEVICE_TILE;
                let (h, i) = (m.width(spec.dims.hidden).next_multiple_of(pad), m.expert_intermediate.next_multiple_of(pad));
                let tiles = m.experts + 1 + pairs / crate::codegen::MOE_MMA_BM_SMALL;
                Some(MmaBuffers {
                    xq: stream.alloc_zeros(inputs * h / 2)?,
                    xs: stream.alloc_zeros(inputs * h / 16)?,
                    xq2: stream.alloc_zeros(inputs * h / 2)?,
                    xs2: stream.alloc_zeros(inputs * h / 16)?,
                    aq: stream.alloc_zeros(pairs * i / 2)?,
                    as_: stream.alloc_zeros(pairs * i / 16)?,
                    aq2: stream.alloc_zeros(pairs * i / 2)?,
                    as2: stream.alloc_zeros(pairs * i / 16)?,
                    tiles: stream.alloc_zeros(2 * tiles)?,
                })
            } else {
                None
            },
            mmb: if mmb {
                let (h, i) = (m.width(spec.dims.hidden), m.expert_intermediate);
                let tiles = m.experts + 1 + pairs / crate::codegen::MOE_MMA_BM_SMALL;
                Some(MmbBuffers {
                    xh: stream.alloc_zeros(inputs * h)?,
                    xl: stream.alloc_zeros(inputs * h)?,
                    ah: stream.alloc_zeros(pairs * i)?,
                    al: stream.alloc_zeros(pairs * i)?,
                    tiles: stream.alloc_zeros(2 * tiles)?,
                })
            } else {
                None
            },
            mma8: if mma8 {
                let (h, i) = (m.width(spec.dims.hidden), m.expert_intermediate);
                let tiles = m.experts + 1 + pairs / crate::codegen::MOE_MMA_BM_SMALL;
                Some(Mma8Buffers {
                    xq: stream.alloc_zeros(inputs * h)?,
                    xs: stream.alloc_zeros(inputs * h / 32)?,
                    aq: stream.alloc_zeros(pairs * i)?,
                    as_: stream.alloc_zeros(pairs * i / 32)?,
                    tiles: stream.alloc_zeros(2 * tiles)?,
                })
            } else {
                None
            },
        })
    }
}

fn launch(l: kir::moe::Launch) -> LaunchConfig {
    LaunchConfig { grid_dim: (l.grid.0, l.grid.1, 1), block_dim: (l.threads, 1, 1), shared_mem_bytes: l.smem }
}

#[derive(Clone, Copy)]
pub(super) struct MoeUnit<'a> {
    pub(super) moe: &'a crate::spec::Moe,
    pub(super) buffers: &'a MoeBuffers,
    pub(super) kernels: &'a std::collections::HashMap<&'static str, CudaFunction>,
}

impl<'a> MoeUnit<'a> {
    fn kernel(&self, name: &str) -> &'a CudaFunction {
        self.kernels.get(name).unwrap_or_else(|| panic!("kernel {name} is not in the module"))
    }
}

impl Runtime {
    fn moe_unit(&self) -> MoeUnit<'_> {
        MoeUnit { moe: self.spec.moe.as_ref().expect("moe spec"), buffers: self.moe.as_ref().expect("moe buffers"), kernels: &self.kernels }
    }

    pub(super) fn moe_of<'a>(&self, layer: &'a DeviceLayer) -> &'a DeviceMoe {
        layer.moe.as_ref().expect("moe op on a dense layer")
    }

    pub(super) fn moe_route(&self, layer: &DeviceLayer, x: &CudaSlice<f32>, tokens: &CudaSlice<i32>, n: usize) -> Result<()> {
        self.moe_route_in(self.moe_unit(), layer, x, tokens, n)
    }

    pub(super) fn moe_route_in(&self, unit: MoeUnit, layer: &DeviceLayer, x: &CudaSlice<f32>, tokens: &CudaSlice<i32>, n: usize) -> Result<()> {
        let w = self.moe_of(layer);
        let (m, mb) = (unit.moe, unit.buffers);
        let experts = m.experts;
        let n_arg = n as i32;
        let mut b = self.launcher(unit.kernel("moe_route_logits"));
        match &w.parallel {
            Some(p) => b.arg(x).arg(&p.router).arg(&p.input),
            None => b.arg(x).arg(&layer.ln2),
        };
        b.arg(&w.router).arg(&w.shared_gate).arg(&w.router_bias).arg(&mb.xn).arg(&mb.logits).arg(&n_arg);
        let config = launch(kir::moe::route_logits_launch(experts, n, self.spec.dims.hidden));
        unsafe { b.launch(config) }?;
        let mut b = self.launcher(unit.kernel("moe_route"));
        let first = m.first_expert() as i32;
        b.arg(&mb.logits).arg(&w.score_bias);
        if let Some(p) = w.parallel.as_ref().filter(|_| m.expert_scale.is_some()) {
            b.arg(&p.expert_scale);
        }
        b.arg(&w.hash_table).arg(tokens).arg(&w.hashed).arg(&mb.idx).arg(&mb.coef).arg(&first);
        let image_id = self.spec.vision.as_ref().map_or(-1, |v| v.tokens.image as i32);
        if m.image_bias {
            b.arg(&w.image_bias).arg(&image_id);
        }
        unsafe { b.launch(cfg(n as u32, kir::moe::ROUTE_THREADS)) }?;
        if m.input_scaled {
            let mut b = self.launcher(unit.kernel("moe_scale_inputs"));
            b.arg(&mb.xn).arg(&mb.idx).arg(&mb.coef).arg(&mb.xp);
            let config = launch(kir::moe::rows_launch(self.spec.dims.hidden, n * m.pairs()));
            unsafe { b.launch(config) }?;
        }
        Ok(())
    }

    fn expert_inputs<'a>(&'a self, mb: &'a MoeBuffers, n: usize) -> (&'a CudaSlice<f32>, usize) {
        let m = self.spec.moe.as_ref().expect("moe spec");
        if m.latent.is_some() {
            return (&self.latent_bufs().latent, n);
        }
        if m.input_scaled { (&mb.xp, n * m.pairs()) } else { (&mb.xn, n) }
    }

    fn width(&self) -> usize {
        self.spec.moe.as_ref().map_or(self.spec.dims.hidden, |m| m.width(self.spec.dims.hidden))
    }

    fn stack_args<'a>(&'a self, b: &mut crate::launch::Launch<'a>, s: &'a StackWeights) {
        match s {
            StackWeights::Bf16(w) => b.arg(w).arg(&self.pre.dummy_u8).arg(&self.buf.dummy),
            StackWeights::Fp8 { values, grid } => b.arg(values).arg(&self.pre.dummy_u8).arg(grid),
            StackWeights::Fp4 { packed, scales, inv_global, .. } => b.arg(packed).arg(scales).arg(inv_global),
            StackWeights::Block { packed, scales, shared: Some(shared) } => b.arg(packed).arg(scales).arg(shared),
            StackWeights::Block { packed, scales, shared: None } => b.arg(packed).arg(scales).arg(&self.buf.dummy),
            StackWeights::Ggml { data, tables } => b.arg(data).arg(tables).arg(&self.buf.dummy),
            StackWeights::Trellis { tiles, slots, shared } => b.arg(tiles).arg(slots).arg(shared),
        };
    }

    pub(super) fn moe_experts(&self, layer: &DeviceLayer, n: usize) -> Result<()> {
        let w = self.moe_of(layer);
        match &w.stacks {
            Some(st) => self.moe_experts_with(w, st, None, None, None, n),
            None => self.moe_experts_cached(w, n),
        }
    }

    fn moe_experts_cached(&self, w: &DeviceMoe, n: usize) -> Result<()> {
        let m = self.spec.moe.as_ref().expect("moe spec");
        let mb = self.moe.as_ref().expect("moe buffers");
        let cache = self.expert_cache.as_ref().expect("expert cache");
        let host = w.host.as_ref().expect("cached layer has host experts");
        let by_pair = cache.slots > m.local_experts() || matches!(cache.stacks.gate, StackWeights::Trellis { .. });
        if w.stacks.is_none()
            && cache.gathers()
            && (by_pair || n < experts::TABLE_MAX_TOKENS)
            && n * m.pairs() <= kir::moe::GATHER_MAX_PAIRS
            && (n * m.pairs()).min(m.local_experts()) <= cache.usable_slots()
        {
            let pairs = (n * m.pairs()) as i32;
            let gathering = cache.gather_begin(&self.stream, w.index, host, pairs as usize)?;
            let mut b = self.launcher(self.kernel("moe_gather"));
            b.arg(&mb.idx).arg(cache.table_of(w.index)).arg(&gathering.ring).arg(&gathering.seq).arg(&pairs).arg(&gathering.always);
            unsafe { b.launch(cfg(1, kir::moe::GATHER_THREADS)) }?;
            self.moe_experts_with(w, &cache.stacks, Some(host.input_globals), Some(cache.table_of(w.index)), None, n)?;
            return Ok(());
        }
        if let Some(table) = cache.table_for(&self.stream, w.index, host, n)? {
            self.moe_experts_with(w, &cache.stacks, Some(host.input_globals), Some(table), None, n)?;
            return self.end_step_after(w.index, cache);
        }
        let total = n * m.pairs();
        let waited = std::time::Instant::now();
        let routed = self.stream.clone_dtoh(&mb.idx.slice(..total))?;
        cache.count_router_wait(waited.elapsed().as_nanos() as u64);
        let loading = std::time::Instant::now();
        let mut used: Vec<usize> = routed.iter().filter(|&&e| e >= 0 && (e as usize) < m.local_experts()).map(|&e| e as usize).collect();
        used.sort_unstable();
        used.dedup();
        cache.observe(w.index, &used);
        let shared_at = m.local_experts() as i32;
        let has_shared = routed.iter().any(|&e| e >= shared_at);
        if cache.scored() {
            let out = self.moe_experts_scored(w, cache, host, &routed, &used, has_shared, n);
            cache.count_load(loading.elapsed().as_nanos() as u64);
            return out;
        }
        let groups: Vec<&[usize]> = if used.is_empty() { vec![&[][..]] } else { used.chunks(cache.usable_slots()).collect() };
        for (g, group) in groups.iter().enumerate() {
            let staged = cache.stage(&self.stream, w.index, host, group, g == 0 && has_shared, n >= GROUP_MIN_TOKENS)?;
            crate::progress::beat();
            cache.count_load(loading.elapsed().as_nanos() as u64);
            let slot_of: std::collections::HashMap<usize, usize> = staged.mapping.iter().copied().collect();
            let remapped: Vec<i32> = routed
                .iter()
                .map(|&e| {
                    if e < 0 {
                        -1
                    } else if e >= shared_at {
                        if g == 0 { cache.shared_slot(w.index, (e - shared_at) as usize) as i32 } else { -1 }
                    } else {
                        slot_of.get(&(e as usize)).map_or(-1, |&s| s as i32)
                    }
                })
                .collect();
            {
                let (ptr, _sync) = mb.idx.device_ptr(&self.stream);
                unsafe { cudarc::driver::result::memcpy_htod_async(ptr, &remapped, self.stream.cu_stream()) }?;
            }
            if g == 0
                && let Some(next) = self.next_cached_layer(w.index)
            {
                let predicted = cache.predicted(next.0, m.top_k());
                cache.prefetch(&self.stream, next.0, next.1, &predicted)?;
            }
            if let Some((gate_up, down)) = &cache.bias {
                let (inter, hidden) = (m.expert_intermediate, self.width());
                let copy = |from: &CudaSlice<f32>, to: &CudaSlice<f32>, per: usize, e: usize, slot: usize| -> Result<()> {
                    let (src, _a) = from.device_ptr(&self.stream);
                    let (dst, _b) = to.device_ptr(&self.stream);
                    unsafe { cudarc::driver::result::memcpy_dtod_async(dst + (slot * per * 4) as u64, src + (e * per * 4) as u64, per * 4, self.stream.cu_stream())? };
                    Ok(())
                };
                for &(e, slot) in &staged.mapping {
                    copy(&w.gate_up_bias, gate_up, 2 * inter, e, slot)?;
                    copy(&w.down_bias, down, hidden, e, slot)?;
                }
            }
            let slot_bias = cache.bias.as_ref().map(|(a, b)| (a, b));
            let rows = (n >= GROUP_MIN_TOKENS && matches!(cache.stacks.gate, StackWeights::Trellis { .. })).then(|| kir::trellis::row_groups(&remapped));
            match rows.filter(|r| r.sorted.len() >= GROUPED_ROWS_WORTH_IT * r.tiles.len()) {
                Some(rows) => self.moe_trellis_grouped(slot_bias.unwrap_or((&w.gate_up_bias, &w.down_bias)), &cache.stacks, mb, n, &rows)?,
                None => self.moe_experts_with(w, &cache.stacks, Some(host.input_globals), None, slot_bias, n)?,
            }
            cache.release();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_experts_scored(&self, w: &DeviceMoe, cache: &experts::ExpertCache, host: &experts::HostExperts, routed: &[i32], used: &[usize], has_shared: bool, n: usize) -> Result<()> {
        let m = self.spec.moe.as_ref().expect("moe spec");
        let mb = self.moe.as_ref().expect("moe buffers");
        let shared_at = m.local_experts() as i32;
        let counted: Vec<(usize, usize)> = used.iter().map(|&e| (e, routed.iter().filter(|&&r| r == e as i32).count())).collect();
        let mut groups = cache.plan_scored(w.index, &counted, n, true)?;
        if groups.iter().all(Vec::is_empty) {
            groups.truncate(1);
        }
        for (g, group) in groups.iter().enumerate() {
            cache.load_group(&self.stream, w.index, host, group, g == 0 && has_shared, (&w.gate_up_bias, &w.down_bias))?;
            crate::progress::beat();
            let slot_of: std::collections::HashMap<usize, usize> = group.iter().map(|&(e, s, _)| (e, s)).collect();
            let remapped: Vec<i32> = routed
                .iter()
                .map(|&e| {
                    if e < 0 {
                        -1
                    } else if e >= shared_at {
                        if g == 0 { cache.shared_slot(w.index, (e - shared_at) as usize) as i32 } else { -1 }
                    } else {
                        slot_of.get(&(e as usize)).map_or(-1, |&s| s as i32)
                    }
                })
                .collect();
            {
                let (ptr, _sync) = mb.idx.device_ptr(&self.stream);
                unsafe { cudarc::driver::result::memcpy_htod_async(ptr, &remapped, self.stream.cu_stream()) }?;
            }
            let slot_bias = cache.bias.as_ref().map(|(a, b)| (a, b));
            self.moe_experts_with(w, &cache.stacks, Some(host.input_globals), None, slot_bias, n)?;
        }
        self.end_step_after(w.index, cache)
    }

    fn end_step_after(&self, layer: usize, cache: &experts::ExpertCache) -> Result<()> {
        if cache.scored() && self.next_cached_layer(layer).is_none() {
            cache.end_step(&self.stream, &self.cached_hosts())?;
        }
        Ok(())
    }

    pub(super) fn layer_bias(&self, layer: usize) -> Option<Bias<'_>> {
        self.layers.get(layer).and_then(|l| l.moe.as_ref()).map(|m| (&m.gate_up_bias, &m.down_bias))
    }

    pub(super) fn cached_hosts(&self) -> Vec<experts::Cached<'_>> {
        self.layers.iter().enumerate().filter_map(|(i, l)| l.moe.as_ref().and_then(|m| m.host.as_ref().map(|h| (i, h, (&m.gate_up_bias, &m.down_bias))))).collect()
    }

    fn next_cached_layer(&self, after: usize) -> Option<(usize, &experts::HostExperts)> {
        self.layers.iter().enumerate().skip(after + 1).find_map(|(i, l)| l.moe.as_ref().and_then(|m| m.host.as_ref()).map(|h| (i, h)))
    }

    fn moe_experts_with(&self, w: &DeviceMoe, st: &Stacks, igs: Option<[f32; 3]>, table: Option<&CudaSlice<i32>>, slot_bias: Option<Bias>, n: usize) -> Result<()> {
        let bias: Bias = slot_bias.unwrap_or((&w.gate_up_bias, &w.down_bias));
        let m = self.spec.moe.as_ref().expect("moe spec");
        let mb = self.moe.as_ref().expect("moe buffers");
        if matches!(st.gate, StackWeights::Trellis { .. }) {
            return self.moe_trellis(bias, st, mb, n, table);
        }
        let flat = igs.is_some() && self.expert_cache.as_ref().is_some_and(|c| c.slots > m.local_experts());
        if !flat && mb.mma.is_some() && st.gate.mma_ready() && n >= MMA_MIN_TOKENS {
            return self.moe_grouped_mma(bias, st, igs, mb, n);
        }
        if !flat && mb.mma8.is_some() && matches!(st.gate, StackWeights::Fp8 { .. }) && n >= MMA_MIN_TOKENS {
            return self.moe_grouped_mma8(bias, st, mb, n);
        }
        if !flat && mb.mmb.is_some() && matches!(st.gate, StackWeights::Bf16(_)) && n >= MMA_MIN_TOKENS {
            return self.moe_grouped_mmb(bias, st, mb, n);
        }
        if !flat && n >= GROUP_MIN_TOKENS {
            return self.moe_grouped(bias, st, mb, n);
        }
        self.moe_pairs_in(self.moe_unit(), bias, st, table, n)
    }

    pub(super) fn moe_experts_in(&self, unit: MoeUnit, layer: &DeviceLayer, n: usize) -> Result<()> {
        let w = self.moe_of(layer);
        let st = w.stacks.as_ref().expect("resident experts");
        self.moe_pairs_in(unit, (&w.gate_up_bias, &w.down_bias), st, None, n)
    }

    fn moe_pairs_in(&self, unit: MoeUnit, bias: Bias, st: &Stacks, table: Option<&CudaSlice<i32>>, n: usize) -> Result<()> {
        let (m, mb) = (unit.moe, unit.buffers);
        let pairs = (n * m.pairs()) as u32;
        let kind = st.gate.suffix();
        let (up, down) = if table.is_some() { (format!("moe_up_t_{kind}"), format!("moe_down_t_{kind}")) } else { (format!("moe_up_{kind}"), format!("moe_down_{kind}")) };
        let mut b = self.launcher(unit.kernel(&up));
        self.stack_args(&mut b, &st.gate);
        self.stack_args(&mut b, &st.up);
        b.arg(bias.0).arg(self.expert_inputs(mb, n).0).arg(&mb.idx).arg(&mb.act);
        if let Some(t) = table {
            b.arg(t);
        }
        let config = launch(kir::moe::expert_rows_launch(pairs, m.expert_intermediate));
        unsafe { b.launch(config) }?;
        let mut b = self.launcher(unit.kernel(&down));
        self.stack_args(&mut b, &st.down);
        b.arg(bias.1).arg(&mb.act).arg(&mb.idx).arg(&mb.out);
        if let Some(t) = table {
            b.arg(t);
        }
        let config = launch(kir::moe::expert_rows_launch(pairs, self.width()));
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn moe_trellis(&self, bias: Bias, st: &Stacks, mb: &MoeBuffers, n: usize, table: Option<&CudaSlice<i32>>) -> Result<()> {
        let m = self.spec.moe.as_ref().expect("moe spec");
        let pairs = (n * m.pairs()) as u32;
        let (h, inter) = (self.width(), m.expert_intermediate);
        let threads = kir::moe::trellis_threads(&self.target);
        let block = kir::trellis::HADAMARD_BLOCK;
        let (up, down) = if table.is_some() { ("moe_up_t_tr", "moe_down_t_tr") } else { ("moe_up_tr", "moe_down_tr") };
        let (sfrom, soff) = match self.expert_cache.as_ref() {
            Some(c) if std::ptr::eq(st, &*c.stacks) => (c.slots as i32, c.slots as i32),
            _ => (m.local_experts() as i32, m.local_experts() as i32),
        };
        let mut b = self.launcher(self.kernel(up));
        self.stack_args(&mut b, &st.gate);
        self.stack_args(&mut b, &st.up);
        b.arg(bias.0).arg(self.expert_inputs(mb, n).0).arg(&mb.idx).arg(&mb.act);
        if let Some(t) = table {
            b.arg(t).arg(&soff);
        } else {
            b.arg(&sfrom).arg(&soff);
        }
        let halves = self.spec.mlp.mapped.is_none() && 2 * pairs as usize * inter <= mb.act.len() && pairs * (inter / block) as u32 <= self.sms;
        let config = LaunchConfig { grid_dim: (pairs, (inter / block) as u32, 1 + u32::from(halves)), block_dim: (threads, 1, 1), shared_mem_bytes: self.smem["moe_up_tr"] };
        unsafe { b.launch(config) }?;
        let mut b = self.launcher(self.kernel(down));
        self.stack_args(&mut b, &st.down);
        b.arg(bias.1).arg(&mb.act).arg(&mb.idx).arg(&mb.out);
        if let Some(t) = table {
            b.arg(t).arg(&soff);
        } else {
            b.arg(&sfrom).arg(&soff);
        }
        let halves = i32::from(halves);
        b.arg(&halves);
        let config = LaunchConfig { grid_dim: (pairs, (h / block) as u32, 1), block_dim: (threads, 1, 1), shared_mem_bytes: self.smem["moe_down_tr"] };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn moe_trellis_grouped(&self, bias: Bias, st: &Stacks, mb: &MoeBuffers, n: usize, rows: &kir::trellis::RowGroups) -> Result<()> {
        let m = self.spec.moe.as_ref().expect("moe spec");
        let tiles = rows.tiles.as_flattened();
        anyhow::ensure!(tiles.len() <= mb.row_groups.len() && rows.sorted.len() <= mb.sorted.len(), "{} expert row groups do not fit their buffer", rows.tiles.len());
        if tiles.is_empty() {
            return Ok(());
        }
        for (to, from) in [(&mb.sorted, rows.sorted.as_slice()), (&mb.row_groups, tiles)] {
            let (ptr, _sync) = to.device_ptr(&self.stream);
            unsafe { cudarc::driver::result::memcpy_htod_async(ptr, from, self.stream.cu_stream()) }?;
        }
        let first_shared = self.expert_cache.as_ref().map_or(m.local_experts(), |c| c.slots) as i32;
        let config = |outputs: usize, name: &str| LaunchConfig {
            grid_dim: ((outputs / kir::trellis::HADAMARD_BLOCK) as u32, rows.tiles.len() as u32, 1),
            block_dim: (kir::moe::trellis_threads(&self.target), 1, 1),
            shared_mem_bytes: self.smem[name],
        };
        let mut b = self.launcher(self.kernel("moe_up_g_tr"));
        self.stack_args(&mut b, &st.gate);
        self.stack_args(&mut b, &st.up);
        b.arg(bias.0).arg(self.expert_inputs(mb, n).0).arg(&mb.sorted).arg(&mb.row_groups).arg(&mb.act).arg(&first_shared).arg(&first_shared);
        unsafe { b.launch(config(m.expert_intermediate, "moe_up_g_tr")) }?;
        let mut b = self.launcher(self.kernel("moe_down_g_tr"));
        self.stack_args(&mut b, &st.down);
        b.arg(bias.1).arg(&mb.act).arg(&mb.sorted).arg(&mb.row_groups).arg(&mb.out).arg(&first_shared).arg(&first_shared);
        unsafe { b.launch(config(self.width(), "moe_down_g_tr")) }?;
        Ok(())
    }

    fn moe_permute(&self, mb: &MoeBuffers, n: usize) -> Result<()> {
        let m = self.spec.moe.as_ref().expect("moe spec");
        let count = (n * m.pairs()) as i32;
        let mut b = self.launcher(self.kernel("moe_permute"));
        b.arg(&mb.idx).arg(&mb.offsets).arg(&mb.sorted).arg(&count);
        unsafe { b.launch(cfg(1, 1024)) }?;
        Ok(())
    }

    fn moe_grouped_mma(&self, bias: Bias, st: &Stacks, igs: Option<[f32; 3]>, mb: &MoeBuffers, n: usize) -> Result<()> {
        use crate::codegen::{MOE_MMA_BM, MOE_MMA_BM_SMALL, MOE_MMA_BN, moe_mma_smem};
        let m = self.spec.moe.as_ref().expect("moe spec");
        let mma = mb.mma.as_ref().expect("mma buffers");
        let block = matches!(st.gate, StackWeights::Block { .. });
        let (gw, gs, gg, gi, uw, us, ug, ui, dw, ds, dg, di) = match (&st.gate, &st.up, &st.down) {
            (
                StackWeights::Fp4 { packed: gw, scales: gs, inv_global: gg, input_global: gi },
                StackWeights::Fp4 { packed: uw, scales: us, inv_global: ug, input_global: ui },
                StackWeights::Fp4 { packed: dw, scales: ds, inv_global: dg, input_global: di },
            ) => {
                let [ig, iu, id] = igs.unwrap_or([*gi, *ui, *di]);
                (gw, gs, gg, ig, uw, us, ug, iu, dw, ds, dg, id)
            }
            (StackWeights::Block { packed: gw, scales: gs, .. }, StackWeights::Block { packed: uw, scales: us, .. }, StackWeights::Block { packed: dw, scales: ds, .. }) => {
                (gw, gs, &self.buf.dummy, 1.0, uw, us, &self.buf.dummy, 1.0, dw, ds, &self.buf.dummy, 1.0)
            }
            _ => unreachable!("the mma path needs NVFP4 or block scaled experts"),
        };
        let stem = if block { "moe_mma_mx" } else { "moe_mma" };
        let quant_kernel = if block { "moe_quant_mx" } else { "moe_quant_f32" };
        let (h, inter) = (self.width(), m.expert_intermediate);
        let slots = m.local_experts() + m.shared_slots();
        let pairs = n * m.pairs();
        let small = pairs / slots < MOE_MMA_BM / 2;
        let bm = if small { MOE_MMA_BM_SMALL } else { MOE_MMA_BM };
        let max_tiles = slots + pairs / bm;
        self.moe_permute(mb, n)?;
        let (bm_i, max_i) = (bm as i32, max_tiles as i32);
        let mut b = self.launcher(self.kernel("moe_tiles"));
        b.arg(&mb.offsets).arg(&mma.tiles).arg(&bm_i).arg(&max_i);
        unsafe { b.launch(cfg(1, 32)) }?;
        let igs_up = gi.min(ui);
        let (up_planes, down_planes) = (self.spec.mlp.up_act_planes, self.spec.mlp.down_act_planes);
        let quant = |x: &CudaSlice<f32>, q: &CudaSlice<u8>, s: &CudaSlice<u8>, q2: &CudaSlice<u8>, s2: &CudaSlice<u8>, planes: u8, rows: usize, width: usize, igs: f32| -> Result<()> {
            let width = width as i32;
            let none = 0u64;
            let mut b = self.launcher(self.kernel(quant_kernel));
            b.arg(x).arg(q).arg(s);
            if block {
                if planes == 2 {
                    b.arg(q2).arg(s2);
                } else {
                    b.arg(&none).arg(&none);
                }
            }
            b.arg(&width);
            if !block {
                b.arg(&igs);
            }
            unsafe { b.launch(cfg(rows as u32, 256)) }?;
            Ok(())
        };
        let (xin, xrows) = self.expert_inputs(mb, n);
        quant(xin, &mma.xq, &mma.xs, &mma.xq2, &mma.xs2, up_planes, xrows, h, igs_up)?;
        let inv_up = 1.0 / igs_up;
        let tag = |planes: u8| if planes == 2 { "2" } else { "" };
        let name = format!("{stem}_up{}{}", tag(up_planes), if small { "_s" } else { "" });
        let mut b = self.launcher(self.kernel(&name));
        b.arg(gw).arg(gs).arg(gg).arg(uw).arg(us).arg(ug).arg(bias.0).arg(&inv_up).arg(&mma.xq).arg(&mma.xs);
        if block {
            b.arg(&mma.xq2).arg(&mma.xs2);
        }
        b.arg(&mb.offsets).arg(&mb.sorted).arg(&mma.tiles).arg(&mb.act);
        let config = LaunchConfig { grid_dim: ((inter / MOE_MMA_BN) as u32, max_tiles as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: moe_mma_smem(bm, 2) };
        unsafe { b.launch(config) }?;
        quant(&mb.act, &mma.aq, &mma.as_, &mma.aq2, &mma.as2, down_planes, pairs, inter, di)?;
        let inv_down = 1.0 / di;
        let name = format!("{stem}_down{}{}", tag(down_planes), if small { "_s" } else { "" });
        let mut b = self.launcher(self.kernel(&name));
        b.arg(dw).arg(ds).arg(dg).arg(dw).arg(ds).arg(dg).arg(bias.1).arg(&inv_down).arg(&mma.aq).arg(&mma.as_);
        if block {
            b.arg(&mma.aq2).arg(&mma.as2);
        }
        b.arg(&mb.offsets).arg(&mb.sorted).arg(&mma.tiles).arg(&mb.out);
        let config = LaunchConfig { grid_dim: ((h / MOE_MMA_BN) as u32, max_tiles as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: moe_mma_smem(bm, 1) };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn moe_grouped_mmb(&self, bias: Bias, st: &Stacks, mb: &MoeBuffers, n: usize) -> Result<()> {
        use crate::codegen::{MOE_MMA_BM, MOE_MMA_BM_SMALL, MOE_MMA_BN, moe_mma_bf16_smem};
        let m = self.spec.moe.as_ref().expect("moe spec");
        let mma = mb.mmb.as_ref().expect("bf16 mma buffers");
        let (StackWeights::Bf16(gw), StackWeights::Bf16(uw), StackWeights::Bf16(dw)) = (&st.gate, &st.up, &st.down) else { unreachable!("the bf16 mma path needs bf16 experts") };
        let (h, inter) = (self.width(), m.expert_intermediate);
        let mapped = self.spec.mlp.mapped.is_some();
        let up_weights = if mapped { 1 } else { 2 };
        let (gw, uw) = if mapped { (uw, uw) } else { (gw, uw) };
        let slots = m.local_experts() + m.shared_slots();
        let pairs = n * m.pairs();
        let small = pairs / slots < MOE_MMA_BM / 2;
        let bm = if small { MOE_MMA_BM_SMALL } else { MOE_MMA_BM };
        let max_tiles = slots + pairs / bm;
        self.moe_permute(mb, n)?;
        let (bm_i, max_i) = (bm as i32, max_tiles as i32);
        let mut b = self.launcher(self.kernel("moe_tiles_b16"));
        b.arg(&mb.offsets).arg(&mma.tiles).arg(&bm_i).arg(&max_i);
        unsafe { b.launch(cfg(1, 32)) }?;
        let split = |x: &CudaSlice<f32>, hi: &CudaSlice<u16>, lo: &CudaSlice<u16>, rows: usize, width: usize| -> Result<()> {
            let width = width as i32;
            let mut b = self.launcher(self.kernel("moe_split_bf16"));
            b.arg(x).arg(hi).arg(lo).arg(&width);
            unsafe { b.launch(cfg(rows as u32, 256)) }?;
            Ok(())
        };
        let (xin, xrows) = self.expert_inputs(mb, n);
        split(xin, &mma.xh, &mma.xl, xrows, h)?;
        let tag = if small { "_s" } else { "" };
        let mut b = self.launcher(self.kernel(&format!("moe_mma_up_b16{tag}")));
        b.arg(gw).arg(uw).arg(bias.0).arg(&mma.xh).arg(&mma.xl).arg(&mb.offsets).arg(&mb.sorted).arg(&mma.tiles).arg(&mb.act);
        let config = LaunchConfig { grid_dim: ((inter / MOE_MMA_BN) as u32, max_tiles as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: moe_mma_bf16_smem(bm, up_weights) };
        unsafe { b.launch(config) }?;
        split(&mb.act, &mma.ah, &mma.al, pairs, inter)?;
        let mut b = self.launcher(self.kernel(&format!("moe_mma_down_b16{tag}")));
        b.arg(dw).arg(dw).arg(bias.1).arg(&mma.ah).arg(&mma.al).arg(&mb.offsets).arg(&mb.sorted).arg(&mma.tiles).arg(&mb.out);
        let config = LaunchConfig { grid_dim: ((h / MOE_MMA_BN) as u32, max_tiles as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: moe_mma_bf16_smem(bm, 1) };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn moe_grouped_mma8(&self, _bias: Bias, st: &Stacks, mb: &MoeBuffers, n: usize) -> Result<()> {
        use crate::codegen::{FP8_BLOCK, MOE_MMA_BM, MOE_MMA_BM_SMALL, MOE_MMA_BN, moe_mma8_smem};
        let m = self.spec.moe.as_ref().expect("moe spec");
        let mma = mb.mma8.as_ref().expect("fp8 mma buffers");
        let (StackWeights::Fp8 { values: gw, grid: gg }, StackWeights::Fp8 { values: uw, grid: ug }, StackWeights::Fp8 { values: dw, grid: dg }) = (&st.gate, &st.up, &st.down) else {
            unreachable!("the fp8 mma path needs FP8 experts")
        };
        let (h, inter) = (self.width(), m.expert_intermediate);
        let slots = m.local_experts() + m.shared_slots();
        let pairs = n * m.pairs();
        let small = pairs / slots < MOE_MMA_BM / 2;
        let bm = if small { MOE_MMA_BM_SMALL } else { MOE_MMA_BM };
        let max_tiles = slots + pairs / bm;
        self.moe_permute(mb, n)?;
        let (bm_i, max_i) = (bm as i32, max_tiles as i32);
        let mut b = self.launcher(self.kernel("moe_tiles_f8"));
        b.arg(&mb.offsets).arg(&mma.tiles).arg(&bm_i).arg(&max_i);
        unsafe { b.launch(cfg(1, 32)) }?;
        let quant = |x: &CudaSlice<f32>, q: &CudaSlice<u8>, s: &CudaSlice<f32>, rows: usize, width: usize| -> Result<()> {
            let w = width as i32;
            let mut b = self.launcher(self.kernel("moe_quant_f8"));
            b.arg(x).arg(q).arg(s).arg(&w);
            let config = LaunchConfig { grid_dim: (rows as u32, (width / FP8_BLOCK) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(config) }?;
            Ok(())
        };
        let (xin, xrows) = self.expert_inputs(mb, n);
        quant(xin, &mma.xq, &mma.xs, xrows, h)?;
        let name = if small { "moe_mma_up_f8_s" } else { "moe_mma_up_f8" };
        let mut b = self.launcher(self.kernel(name));
        b.arg(gw).arg(gg).arg(uw).arg(ug).arg(&mma.xq).arg(&mma.xs).arg(&mb.offsets).arg(&mb.sorted).arg(&mma.tiles).arg(&mb.act);
        let config = LaunchConfig { grid_dim: ((inter / MOE_MMA_BN) as u32, max_tiles as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: moe_mma8_smem(bm, 2) };
        unsafe { b.launch(config) }?;
        quant(&mb.act, &mma.aq, &mma.as_, pairs, inter)?;
        let name = if small { "moe_mma_down_f8_s" } else { "moe_mma_down_f8" };
        let mut b = self.launcher(self.kernel(name));
        b.arg(dw).arg(dg).arg(dw).arg(dg).arg(&mma.aq).arg(&mma.as_).arg(&mb.offsets).arg(&mb.sorted).arg(&mma.tiles).arg(&mb.out);
        let config = LaunchConfig { grid_dim: ((h / MOE_MMA_BN) as u32, max_tiles as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: moe_mma8_smem(bm, 1) };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn moe_grouped(&self, bias: Bias, st: &Stacks, mb: &MoeBuffers, n: usize) -> Result<()> {
        let m = self.spec.moe.as_ref().expect("moe spec");
        let slots = (m.local_experts() + m.shared_slots()) as u32;
        let count = (n * m.pairs()) as i32;
        let mut b = self.launcher(self.kernel("moe_permute"));
        b.arg(&mb.idx).arg(&mb.offsets).arg(&mb.sorted).arg(&count);
        unsafe { b.launch(cfg(1, 1024)) }?;
        let kind = st.gate.suffix();
        let (up, down) = (format!("moe_group_up_{kind}"), format!("moe_group_down_{kind}"));
        let mut b = self.launcher(self.kernel(&up));
        self.stack_args(&mut b, &st.gate);
        self.stack_args(&mut b, &st.up);
        b.arg(bias.0).arg(self.expert_inputs(mb, n).0).arg(&mb.offsets).arg(&mb.sorted).arg(&mb.act);
        let config = launch(kir::moe::expert_rows_launch(slots, m.expert_intermediate));
        unsafe { b.launch(config) }?;
        let mut b = self.launcher(self.kernel(&down));
        self.stack_args(&mut b, &st.down);
        b.arg(bias.1).arg(&mb.act).arg(&mb.offsets).arg(&mb.sorted).arg(&mb.out);
        let config = launch(kir::moe::expert_rows_launch(slots, self.width()));
        unsafe { b.launch(config) }?;
        Ok(())
    }

    pub(super) fn moe_combine(&self, x: &CudaSlice<f32>, n: usize) -> Result<()> {
        self.moe_combine_in(self.moe_unit(), x, n)
    }

    pub(super) fn moe_combine_in(&self, unit: MoeUnit, x: &CudaSlice<f32>, n: usize) -> Result<()> {
        let mb = unit.buffers;
        let mut b = self.launcher(unit.kernel("moe_combine"));
        b.arg(x).arg(&mb.out).arg(&mb.coef);
        let config = launch(kir::moe::rows_launch(self.width(), n));
        unsafe { b.launch(config) }?;
        Ok(())
    }

    pub(super) fn moe_block(&self, layer: &DeviceLayer, x: &CudaSlice<f32>, tokens: &CudaSlice<i32>, n: usize) -> Result<()> {
        self.moe_route(layer, x, tokens, n)?;
        self.moe_experts(layer, n)?;
        self.moe_combine(x, n)
    }

    pub(super) fn mlp_rows(&self, layer: &DeviceLayer, n: usize) -> Result<()> {
        if layer.moe.is_some() { self.moe_block(layer, &self.pre.x, &self.pre.tokens, n) } else { self.mlp_prefill(layer, n) }
    }
}
