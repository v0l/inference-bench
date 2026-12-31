use crate::codegen::{Module, PAGE};
use crate::jit::{Jit, default_cache_dir};
use crate::plan::Op;
use crate::spec::{LinearAttention, Spec};
use crate::statepool::{ElasticKv, StatePool};
use crate::weights::{Checkpoint, Feed, Matrix, Mixer, peak_rss_bytes};
use anyhow::{Context, Result, ensure};
use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::{CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, CudaView, LaunchConfig};
use kir::linear::LinearTuning;
use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::sync::Arc;
use std::time::Instant;

pub mod block_device;
pub mod block_draft;
mod exec;
mod fused;
mod moe;
mod mtp;
mod single;
pub(crate) mod snapshot;
mod stage;
pub mod step;
mod stream;
mod tune;
use exec::Plans;
pub use fused::PrefillPart;
pub use mtp::{SpecRow, SpecStats};
pub use stage::{StageRange, StageRole};
pub use step::{DecodeRow, GRAPH_SIZES, Mask, Stepper, pad_rows};
pub use tune::{TUNE_FILE, TunedPick, load_picks, tune_path};

struct Plan {
    groups: Vec<Vec<String>>,
    work: Vec<Work>,
}

pub fn planned_weight_names(ck: &Checkpoint, spec: &Spec) -> Vec<String> {
    let range = StageRange::whole(spec);
    weight_plan(ck, spec, range, StageRole::of(spec, range)).groups.into_iter().flatten().collect()
}

pub fn kv_spare_bytes(free: usize, headroom: usize, vram_budget: u64, used: usize) -> usize {
    crate::storage::kv_spare(free, headroom, vram_budget, used)
}

fn weight_plan(ck: &Checkpoint, spec: &Spec, range: StageRange, role: StageRole) -> Plan {
    let root = ck.root();
    let embed = format!("{root}.embed_tokens.weight");
    let tied = spec.dims.tie_embeddings;
    let mut head = Vec::new();
    if role.last {
        head.push(format!("{root}.norm.weight"));
        head.push(if tied { embed.clone() } else { "lm_head.weight".to_string() });
        if let Some(h) = spec.gated_residual() {
            head.extend(h.head_weights().into_iter().map(|(w, _)| format!("{}.{w}", crate::spec::GatedResidual::module_path(&h.module, root))));
        }
    }
    let mut plan = Plan { groups: Vec::new(), work: Vec::new() };
    let mut push = |names: Vec<String>, work: Work| {
        plan.groups.push(names);
        plan.work.push(work);
    };
    if role.last {
        push(ck.tensor_names(&head), Work::Head);
    }
    let layers: Vec<usize> = (0..spec.layers.count).collect();
    let half = layers.len() / 2;
    for &i in &layers[..half] {
        push(layer_names(ck, spec, i, range.start + i, &format!("{root}.layers.{}.", range.start + i)), Work::Layer(i));
    }
    if role.first && !(tied && role.last) {
        push(ck.tensor_names(&[embed]), Work::Embed);
    }
    if spec.speculative().is_some() {
        let lay = spec.mtp_layout();
        let mut names = ck.names_under(&format!("{}.", lay.layer));
        names.extend(ck.tensor_names(&[lay.fc, lay.norm_embed, lay.norm_hidden, lay.norm]));
        names.extend(lay.head.iter().filter(|h| ck.has(h)).cloned());
        push(names, Work::Mtp);
    }
    for &i in &layers[half..] {
        push(layer_names(ck, spec, i, range.start + i, &format!("{root}.layers.{}.", range.start + i)), Work::Layer(i));
    }
    plan
}

fn layer_names(ck: &Checkpoint, spec: &Spec, local: usize, global: usize, prefix: &str) -> Vec<String> {
    let hosted: Vec<String> = ck.host_prelude_tables(spec, local, global).map(|t| t.into_iter().map(|t| t.name).collect()).unwrap_or_default();
    ck.names_under(prefix).into_iter().filter(|n| !ck.is_part(n) && !ck.quant_store().is_some_and(|s| s.covers(n)) && !hosted.contains(n)).collect()
}

#[derive(Clone, Copy)]
enum Work {
    Head,
    Embed,
    Mtp,
    Layer(usize),
}

enum Uploaded {
    Head { norm: CudaSlice<f32>, lm_head: DeviceMatrix, embed: Option<CudaSlice<u16>>, draft: Option<DeviceMatrix>, gated: GatedWeights, ple: PleWeights },
    Embed(CudaSlice<u16>),
    Mtp(Option<mtp::DeviceMtp>),
    Layer(usize, DeviceLayer),
}

struct Weights {
    layers: Vec<DeviceLayer>,
    embed: CudaSlice<u16>,
    norm: CudaSlice<f32>,
    lm_head: DeviceMatrix,
    mtp: Option<mtp::DeviceMtp>,
    direct: bool,
    gated: GatedWeights,
    ple: PleWeights,
    read_bytes: u64,
}

type GatedWeights = std::collections::BTreeMap<String, CudaSlice<f32>>;
type StoredWeights = std::collections::BTreeMap<String, CudaSlice<u8>>;

struct HostRuntime {
    table: crate::weights::HostTable,
    rows: Arc<crate::rowcache::RowCache<Box<dyn crate::rowcache::RowSource>>>,
    gathers: std::sync::atomic::AtomicU64,
    staging: std::sync::Mutex<Option<CudaSlice<u8>>>,
    iota: std::sync::Mutex<Option<CudaSlice<i32>>>,
}

fn table_source(ck: &Checkpoint, spec: &Spec, table: &crate::weights::HostTable) -> Result<Box<dyn crate::rowcache::RowSource>> {
    if let Some(dir) = spec.runtime.offload.table_dir.as_ref().filter(|_| table.pack.is_none()) {
        let leaf = table.name.strip_prefix(&format!("{}.", ck.root())).unwrap_or(&table.name);
        let path = std::path::Path::new(dir).join(leaf);
        tracing::info!(table = %table.name, path = %path.display(), "hosted table read from a copy");
        return Ok(Box::new(crate::rowcache::FileRows::open(&path, table.rows, table.row_bytes)?));
    }
    Ok(Box::new(crate::weights::CheckpointRows::new(ck.with_staged(None), table.clone())))
}

fn host_tables(ck: &Checkpoint, spec: &Spec, i: usize, global: usize) -> Result<Vec<HostRuntime>> {
    let cache_bytes = crate::storage::row_cache_bytes(spec.runtime.offload.row_cache_mb, 1);
    ck.host_prelude_tables(spec, i, global)?
        .into_iter()
        .map(|table| {
            let source = table_source(ck, spec, &table)?;
            let rows = Arc::new(crate::rowcache::RowCache::new(source, cache_bytes));
            Ok(HostRuntime { table, rows, gathers: Default::default(), staging: Default::default(), iota: Default::default() })
        })
        .collect::<Result<_>>()
}

fn upload_stored(stream: &Arc<CudaStream>, ck: &Checkpoint, spec: &Spec, i: usize, global: usize) -> Result<StoredWeights> {
    let mut out = StoredWeights::new();
    for (name, s) in ck.stored_prelude(spec, i, global)? {
        let bytes: usize = s.parts.iter().map(|p| p.len()).sum();
        let mut dst = stream.alloc_zeros::<u8>(bytes)?;
        let mut at = 0;
        for part in &s.parts {
            stream.memcpy_htod(&part[..], &mut dst.slice_mut(at..at + part.len()))?;
            stream.synchronize()?;
            at += part.len();
        }
        out.insert(name, dst);
    }
    if !out.is_empty() {
        let pre = spec.prelude.as_ref().expect("stored weights come from a prelude");
        let module = format!("{}.layers.{global}.{}", ck.root(), pre.module);
        for w in out.keys() {
            ck.release_names(&ck.parts(&format!("{module}.{w}")));
        }
    }
    Ok(out)
}

const RES_HEAD: &str = "block residual output";

fn upload_prelude_ints(stream: &Arc<CudaStream>, ck: &Checkpoint, spec: &Spec, i: usize, global: usize) -> Result<std::collections::BTreeMap<String, CudaSlice<i32>>> {
    let Some(p) = spec.prelude.as_ref().filter(|p| p.slot(i).is_some()) else { return Ok(Default::default()) };
    let root = ck.root();
    let mut out: std::collections::BTreeMap<String, CudaSlice<i32>> =
        p.int_weights.values().map(|t| Ok((t.clone(), stream.clone_htod(&ck.ints(&format!("{root}.layers.{global}.{}.{t}", p.module))?)?))).collect::<Result<_>>()?;
    if let Some(t) = &p.token_map {
        let (map, _) = crate::weights::build_token_map(&crate::weights::tokenizer_json(&spec.repo)?, &t.normalizer)?;
        out.insert(t.weight.clone(), stream.clone_htod(&map)?);
    }
    Ok(out)
}

fn upload_gated(stream: &Arc<CudaStream>, weights: &[(String, Vec<f32>)]) -> Result<GatedWeights> {
    weights.iter().map(|(n, v)| Ok((n.clone(), stream.clone_htod(v)?))).collect()
}

fn upload_ple(stream: &Arc<CudaStream>, weights: &[(String, Vec<f32>)]) -> Result<PleWeights> {
    weights.iter().map(|(n, v)| Ok((n.clone(), stream.clone_htod(v)?))).collect()
}

fn expert_cache_mode(spec: &Spec) -> bool {
    spec.runtime.offload.enabled() && spec.moe.is_some()
}

fn upload_layer(stream: &Arc<CudaStream>, ck: &Checkpoint, spec: &Spec, store: &moe::experts::ExpertStore, i: usize, global: usize) -> Result<DeviceLayer> {
    let _stacking = expert_cache_mode(spec).then(|| store.stacking());
    let l = ck.layer_at(spec, i, global).with_context(|| format!("layer {global}"))?;
    let cached = match &spec.moe {
        Some(m) if expert_cache_mode(spec) && l.moe.is_some() => Some((store, m.local_experts(), m.shared_slots())),
        _ => None,
    };
    let up_m = |m: &Matrix| DeviceMatrix::upload(stream, m);
    let up_opt = |v: &Option<Vec<f32>>| -> Result<Option<CudaSlice<f32>>> {
        Ok(match v {
            Some(v) => Some(stream.clone_htod(v)?),
            None => None,
        })
    };
    let before = |linear: bool| (0..i).filter(|&j| spec.block(j).is_linear() == linear).count() as i32;
    let mixer = match &l.mixer {
        Mixer::None => DeviceMixer::None,
        Mixer::Attention(a) => DeviceMixer::Attention(DeviceAttn {
            qkv: up_m(&a.qkv)?,
            qkv_bias: up_opt(&a.qkv_bias)?,
            o_bias: up_opt(&a.o_bias)?,
            q_norm: up_opt(&a.q_norm)?,
            k_norm: up_opt(&a.k_norm)?,
            o: up_m(&a.o)?,
            kv: spec.kv_index(i) as i32,
            kind_kv: spec.kind_index(i) as i32,
            window: if spec.block(i).windowed() { spec.layers.window.unwrap_or(0) as i32 } else { 0 },
            nope: spec.nope(i),
            extra: a.extra.iter().map(|(n, v)| Ok((n.clone(), stream.clone_htod(v)?))).collect::<Result<_>>()?,
            packed: a.packed.iter().map(|(n, v)| Ok((n.clone(), stream.clone_htod(v.as_ref())?))).collect::<Result<_>>()?,
            layer: i,
        }),
        Mixer::Linear(g) => DeviceMixer::Linear(DeviceGdn {
            in_proj: up_m(&g.in_proj)?,
            ba: up_m(&g.ba)?,
            conv: stream.clone_htod(&g.conv)?,
            neg_a: stream.clone_htod(&g.neg_a)?,
            dt_bias: stream.clone_htod(&g.dt_bias)?,
            norm: stream.clone_htod(&g.norm)?,
            out: up_m(&g.out)?,
            slot: before(true),
        }),
        Mixer::Described(d) => DeviceMixer::Described(DeviceDescribed {
            in_proj: up_m(&d.in_proj)?,
            out: up_m(&d.out)?,
            extra: d.extra.iter().map(|(n, v)| Ok((n.clone(), stream.clone_htod(v)?))).collect::<Result<_>>()?,
            slot: before(true),
        }),
    };
    let layer = DeviceLayer {
        ln1: stream.clone_htod(&l.ln1)?,
        ln2: stream.clone_htod(&l.ln2)?,
        ln_pre_mlp: up_opt(&l.ln_pre_mlp)?,
        ln_post_mlp: up_opt(&l.ln_post_mlp)?,
        mixer,
        gate_up: up_m(&l.gate_up)?,
        down: up_m(&l.down)?,
        moe: l.moe.as_ref().map(|m| moe::DeviceMoe::upload(stream, m, i, cached.as_ref().map(|(p, n, s)| (*p, *n, *s)))).transpose()?,
        hyper: l.hyper.iter().map(|v| Ok(stream.clone_htod(v)?)).collect::<Result<_>>()?,
        gated: l.gated.iter().map(|s| upload_gated(stream, s)).collect::<Result<_>>()?,
        prelude: spec.prelude_slot(i).map(|s| Ok::<_, anyhow::Error>((s as i32, upload_gated(stream, &l.prelude)?))).transpose()?,
        prelude_stored: upload_stored(stream, ck, spec, i, global)?,
        prelude_host: host_tables(ck, spec, i, global)?,
        prelude_ints: upload_prelude_ints(stream, ck, spec, i, global)?,
        ple: upload_ple(stream, &l.ple)?,
        ple_at: i as i32,
        residual: l.residual.iter().map(|v| Ok(stream.clone_htod(v)?)).collect::<Result<_>>()?,
        latent: match &l.latent {
            Some(w) => Some(DeviceLatent { down: up_m(&w.down)?, up: up_m(&w.up)?, norm: stream.clone_htod(&w.norm)?, shared_gate_up: up_m(&w.shared_gate_up)?, shared_down: up_m(&w.shared_down)? }),
            None => None,
        },
        global,
    };
    copied(stream)?;
    Ok(layer)
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        if self.elastic_kv.is_some() {
            self.buf.caches.drain(..).for_each(|c| {
                c.leak();
            });
        }
        if let Some(c) = self.expert_cache.take() {
            c.detach(&self.stream);
        }
        if let Some(s) = self.streamer.take() {
            s.detach(&mut self.layers, &self.stream);
        }
    }
}

fn offload_layers(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    spec: &Spec,
    layers: &mut [DeviceLayer],
    weight_bytes: u64,
    swap_staging: u64,
) -> Result<(Option<stream::Streamer>, Option<crate::offload::OffloadPlan>)> {
    use crate::offload::{Tier, plan_layers};
    let off = &spec.runtime.offload;
    if !off.enabled() {
        return Ok((None, None));
    }
    let sizes: Vec<u64> = layers.iter().map(DeviceLayer::bytes).collect();
    let always = weight_bytes - sizes.iter().sum::<u64>();
    let mut settings = off.clone();
    settings.host_budget = crate::offload::pinned_limit(settings.host_budget, crate::offload::ram_available(), spec.runtime.loader.host_budget_bytes());
    let plan = plan_layers(&sizes, always, &settings, swap_staging)?;
    let dir = (plan.nvme_bytes > 0).then(|| off.spill_dir());
    let pool = crate::hostpool::HostPool::new(ctx.clone());
    let mut spilled = Vec::new();
    let mut writer = None;
    let mut disk_path = None;
    if let Some(dir) = &dir {
        std::fs::create_dir_all(dir)?;
        crate::diskio::remove_stale(dir, "layers");
        let path = crate::diskio::unique_path(dir, "layers");
        disk_path = Some(path.clone());
        writer = Some(crate::diskio::Appender::create(path)?);
    }
    for l in plan.layers.iter().filter(|l| l.tier != Tier::Vram) {
        match (&mut writer, l.tier) {
            (Some(w), Tier::Nvme) => spilled.push(stream::spill_to_disk(stream, &pool, w, l.layer, &mut layers[l.layer])?),
            _ => spilled.push(stream::spill(stream, &pool, l.layer, &mut layers[l.layer])?),
        }
    }
    if spilled.is_empty() {
        return Ok((None, Some(plan)));
    }
    let disk = match (writer, disk_path) {
        (Some(w), Some(path)) => {
            w.finish()?;
            let file: Arc<dyn crate::diskio::ReadAt> = Arc::new(crate::diskio::DirectFile::open(&path)?);
            Some(stream::DiskTier::new(file, path))
        }
        _ => None,
    };
    let streamer = stream::Streamer::new(stream, layers, spilled, off.prefetch_depth, disk, &pool)?;
    ctx.synchronize()?;
    unsafe {
        let pool = cudarc::driver::result::device::get_default_mem_pool(ctx.cu_device())?;
        cudarc::driver::result::mem_pool::trim_to(pool, 0)?;
    }
    Ok((Some(streamer), Some(plan)))
}

fn copied(stream: &Arc<CudaStream>) -> Result<()> {
    let done = stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))?;
    done.synchronize()?;
    Ok(())
}

fn upload_head(stream: &Arc<CudaStream>, ck: &Checkpoint, spec: &Spec, role: StageRole) -> Result<Uploaded> {
    let (norm, head) = ck.head(spec)?;
    let embed = if spec.dims.tie_embeddings && role.first { Some(stream.clone_htod(ck.embedding(spec)?.as_ref())?) } else { None };
    let up = Uploaded::Head {
        norm: stream.clone_htod(&norm)?,
        lm_head: DeviceMatrix::upload(stream, &head)?,
        embed,
        gated: {
            let mut g = upload_gated(stream, &ck.gated_head(spec)?)?;
            if spec.block_residual.is_some() {
                g.insert(RES_HEAD.into(), stream.clone_htod(&ck.residual_head(spec)?)?);
            }
            g
        },
        ple: upload_ple(stream, &ck.ple_head(spec)?)?,
        draft: match spec.draft_head_quant() {
            Some(q) => {
                let on_device = match q {
                    crate::spec::Quant::Nvfp4G16 => ck.draft_head_bf16(spec)?,
                    _ => None,
                };
                match on_device {
                    Some((w, cols)) => {
                        let cache = spec.runtime.cache_dir.clone().unwrap_or_else(default_cache_dir);
                        let d = crate::nvfp4::quantize_rows_on_device(stream, &cache, &w, cols, spec.head_rows())?;
                        Some(DeviceMatrix::Fp4 { packed: d.packed, scales: d.scales, act: false })
                    }
                    None => Some(DeviceMatrix::upload(stream, &ck.draft_head(spec, q)?)?),
                }
            }
            None => None,
        },
    };
    copied(stream)?;
    Ok(up)
}

fn upload_group(stream: &Arc<CudaStream>, ck: &Checkpoint, spec: &Spec, store: &moe::experts::ExpertStore, range: StageRange, role: StageRole, work: Work) -> Result<Uploaded> {
    match work {
        Work::Head => upload_head(stream, ck, spec, role),
        Work::Embed => {
            let e = stream.clone_htod(ck.embedding(spec)?.as_ref())?;
            copied(stream)?;
            Ok(Uploaded::Embed(e))
        }
        Work::Mtp => {
            let m = mtp::DeviceMtp::load(stream, ck, spec, false)?;
            copied(stream)?;
            Ok(Uploaded::Mtp(m))
        }
        Work::Layer(i) => Ok(Uploaded::Layer(i, upload_layer(stream, ck, spec, store, i, range.start + i)?)),
    }
}

fn load_weights(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, ck: &Checkpoint, spec: &Spec, range: StageRange, role: StageRole) -> Result<Weights> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    let opts = &spec.runtime.loader;
    let Plan { groups, work } = weight_plan(ck, spec, range, role);
    let count = groups.len();
    let names = groups.clone();
    let budget = crate::loader::Budget::new(opts.host_budget_bytes());
    let store = &moe::experts::ExpertStore::new(
        ctx.clone(),
        crate::offload::pinned_limit(spec.runtime.offload.host_budget, crate::offload::ram_available(), opts.host_budget_bytes()),
        spec.runtime.offload.spill_dir(),
        opts.host_budget_bytes(),
        spec.moe.as_ref().filter(|_| spec.runtime.offload.host_budget > 0).map_or(0, |m| (0..range.end - range.start).filter(|&l| m.is_sparse(l)).count()),
    );
    let feed = Mutex::new(Feed::new(ck, groups, opts, ctx, budget.clone())?);
    let direct = feed.lock().unwrap().direct();
    let read_bytes = feed.lock().unwrap().total();
    let reader = feed.lock().unwrap().reader();
    let next = Mutex::new(0usize);
    let failed = AtomicBool::new(false);
    let results: Mutex<Vec<Uploaded>> = Mutex::new(Vec::with_capacity(count));
    let errors: Mutex<Vec<anyhow::Error>> = Mutex::new(Vec::new());
    let sink = crate::progress::current();
    let workers = opts.workers.min(count).max(1);
    let streams = (0..workers).map(|_| ctx.new_stream()).collect::<Result<Vec<_>, _>>()?;
    std::thread::scope(|s| {
        for ws in &streams {
            let (feed, next, failed, results, errors, sink, names, work, budget) = (&feed, &next, &failed, &results, &errors, sink.clone(), &names, &work, &budget);
            s.spawn(move || {
                crate::progress::with_sink(sink, || {
                    let _ = ctx.bind_to_thread();
                    while !failed.load(Ordering::Relaxed) {
                        let claimed = {
                            let mut n = next.lock().unwrap();
                            if *n >= count {
                                break;
                            }
                            let g = *n;
                            *n += 1;
                            g
                        };
                        let reader = feed.lock().unwrap().reader();
                        let (claimed, lease) = match reader {
                            Some(r) => (r.take(claimed).map(|b| (claimed, Some(b))), None),
                            None => (Ok((claimed, None)), Some(budget.acquire(feed.lock().unwrap().size(claimed)))),
                        };
                        let outcome = claimed.and_then(|(g, batch)| {
                            let view = ck.with_staged(batch);
                            let up = upload_group(ws, &view, spec, store, range, role, work[g])?;
                            if let Some(w) = view.quant_writer() {
                                w.flush(&format!("group-{g:05}"));
                            }
                            if !view.has_staged() {
                                view.release_names(&names[g]);
                            }
                            drop(view);
                            Ok((g, up))
                        });
                        drop(lease);
                        match outcome {
                            Ok((g, up)) => {
                                results.lock().unwrap().push(up);
                                feed.lock().unwrap().finished(g);
                            }
                            Err(e) => {
                                failed.store(true, Ordering::Relaxed);
                                errors.lock().unwrap().push(e);
                            }
                        }
                    }
                })
            });
        }
    });
    if let Some(e) = errors.into_inner().unwrap().into_iter().next() {
        return Err(e);
    }
    drop(feed);
    drop(reader);
    ck.release();
    for ws in &streams {
        ws.synchronize()?;
    }
    stream.synchronize()?;
    let mut layers: Vec<Option<DeviceLayer>> = (0..spec.layers.count).map(|_| None).collect();
    let (mut head, mut embed, mut mtp, mut draft) = (None, None, None, None);
    let mut gated = GatedWeights::new();
    let mut ple = PleWeights::new();
    for up in results.into_inner().unwrap() {
        match up {
            Uploaded::Layer(i, l) => layers[i] = Some(l),
            Uploaded::Head { norm, lm_head, embed: tied, draft: d, gated: hw, ple: pw } => {
                head = Some((norm, lm_head));
                embed = embed.or(tied);
                draft = d;
                gated = hw;
                ple = pw;
            }
            Uploaded::Embed(e) => embed = Some(e),
            Uploaded::Mtp(m) => mtp = m,
        }
    }
    if let Some(m) = mtp.as_mut() {
        m.set_head(draft);
    }
    let embed = match embed {
        Some(e) => e,
        None if role.first => anyhow::bail!("the embedding was not loaded"),
        None => stream.alloc_zeros(1)?,
    };
    let (norm, lm_head) = match head {
        Some(h) => h,
        None if role.last => anyhow::bail!("the head was not loaded"),
        None => (stream.alloc_zeros(1)?, DeviceMatrix::Bf16(stream.alloc_zeros(1)?)),
    };
    let layers = layers.into_iter().enumerate().map(|(i, l)| l.with_context(|| format!("layer {} was not loaded", range.start + i))).collect::<Result<Vec<_>>>()?;
    Ok(Weights { layers, embed, norm, lm_head, mtp, direct, gated, ple, read_bytes })
}

enum DeviceMatrix {
    Bf16(CudaSlice<u16>),
    Q8 { values: CudaSlice<i8>, scales: CudaSlice<f32> },
    Fp8 { values: CudaSlice<u8>, scales: CudaSlice<f32> },
    Mxfp8 { codes: CudaSlice<u8>, scales: CudaSlice<u8> },
    Fp4 { packed: CudaSlice<u8>, scales: CudaSlice<u8>, act: bool },
    Ggml { data: CudaSlice<u8>, table: CudaSlice<u32> },
    Affine { words: CudaSlice<u8>, params: CudaSlice<u8>, affine: kir::dequant::Affine, cols: usize },
}

impl DeviceMatrix {
    fn upload(stream: &Arc<CudaStream>, m: &Matrix) -> Result<Self> {
        Ok(match m {
            Matrix::Bf16(w) => DeviceMatrix::Bf16(stream.clone_htod(w.as_ref())?),
            Matrix::Q8 { values, scales } => DeviceMatrix::Q8 { values: stream.clone_htod(values)?, scales: stream.clone_htod(scales)? },
            Matrix::Fp8 { values, scales } => DeviceMatrix::Fp8 { values: stream.clone_htod(values.as_ref())?, scales: stream.clone_htod(scales)? },
            Matrix::Mxfp8 { codes, scales } => DeviceMatrix::Mxfp8 { codes: stream.clone_htod(codes.as_ref())?, scales: stream.clone_htod(scales)? },
            Matrix::Ggml(m) => DeviceMatrix::Ggml { data: stream.clone_htod(m.data().as_ref())?, table: stream.clone_htod(&m.rows)? },
            Matrix::Affine { affine, cols, words, params } => DeviceMatrix::Affine { words: stream.clone_htod(words.as_ref())?, params: stream.clone_htod(params)?, affine: *affine, cols: *cols },
            Matrix::Fp4(m) => DeviceMatrix::Fp4 { packed: stream.clone_htod(m.packed.as_ref())?, scales: stream.clone_htod(&m.device_scales())?, act: m.input_global > 0.0 },
        })
    }

    fn bytes(&self) -> u64 {
        (match self {
            DeviceMatrix::Bf16(w) => w.num_bytes(),
            DeviceMatrix::Q8 { values, scales } => values.num_bytes() + scales.num_bytes(),
            DeviceMatrix::Fp8 { values, scales } => values.num_bytes() + scales.num_bytes(),
            DeviceMatrix::Mxfp8 { codes, scales } => codes.num_bytes() + scales.num_bytes(),
            DeviceMatrix::Fp4 { packed, scales, .. } => packed.num_bytes() + scales.num_bytes(),
            DeviceMatrix::Ggml { data, table } => data.num_bytes() + table.num_bytes(),
            DeviceMatrix::Affine { words, params, .. } => words.num_bytes() + params.num_bytes(),
        }) as u64
    }

    fn kind(&self) -> crate::codegen::WeightKind {
        use crate::codegen::WeightKind;
        match self {
            DeviceMatrix::Bf16(_) => WeightKind::Bf16,
            DeviceMatrix::Q8 { .. } => WeightKind::Q8,
            DeviceMatrix::Fp8 { .. } => WeightKind::Fp8,
            DeviceMatrix::Mxfp8 { .. } => WeightKind::Mxfp8,
            DeviceMatrix::Fp4 { .. } => WeightKind::Fp4,
            DeviceMatrix::Ggml { .. } => WeightKind::Ggml,
            DeviceMatrix::Affine { affine, .. } => WeightKind::Affine(crate::affine_quant::AffineQuant { bits: affine.bits, group: affine.group }),
        }
    }

    fn args<'a>(&'a self, b: &mut crate::launch::Launch<'a>, dummy: &'a CudaSlice<f32>) {
        match self {
            DeviceMatrix::Bf16(w) => b.arg(w).arg(dummy),
            DeviceMatrix::Q8 { values, scales } => b.arg(values).arg(scales),
            DeviceMatrix::Fp8 { values, scales } => b.arg(values).arg(scales),
            DeviceMatrix::Mxfp8 { codes, scales } => b.arg(codes).arg(scales),
            DeviceMatrix::Fp4 { packed, scales, .. } => b.arg(packed).arg(scales),
            DeviceMatrix::Ggml { data, table } => b.arg(data).arg(table),
            DeviceMatrix::Affine { words, params, .. } => b.arg(words).arg(params),
        };
    }
}

struct DescribedLaunch {
    name: &'static str,
    threads: u32,
    params: Vec<kir::Param>,
    chunk: Option<kir::recur::ChunkForm>,
    tile: bool,
    split: Option<kir::rows::SplitLaunch>,
}

struct SplitScratch {
    scores: CudaSlice<f32>,
    rows: usize,
    launches: std::sync::atomic::AtomicUsize,
}

impl SplitScratch {
    fn new(stream: &Arc<CudaStream>, described: &[Option<DescribedLaunch>], rows: usize) -> Result<Self> {
        let row_floats = described.iter().flatten().filter_map(|d| d.split.as_ref()).map(|s| s.row_floats).max().unwrap_or(0);
        let rows = if row_floats == 0 { 0 } else { rows };
        if rows > 0 {
            tracing::info!(rows, row_floats, bytes = rows * row_floats * 4, "split index_topk scores scratch, one part per decode row");
        }
        Ok(SplitScratch { scores: stream.alloc_zeros((rows * row_floats).max(1))?, rows, launches: Default::default() })
    }
}

impl DeviceAttn {
    fn weight_bytes(&self) -> u64 {
        self.qkv.bytes() + self.o.bytes() + self.extra.values().map(|v| v.num_bytes() as u64).sum::<u64>() + self.packed.values().map(|v| v.num_bytes() as u64).sum::<u64>()
    }
}

struct DeviceAttn {
    qkv: DeviceMatrix,
    qkv_bias: Option<CudaSlice<f32>>,
    o_bias: Option<CudaSlice<f32>>,
    q_norm: Option<CudaSlice<f32>>,
    k_norm: Option<CudaSlice<f32>>,
    o: DeviceMatrix,
    kv: i32,
    kind_kv: i32,
    window: i32,
    nope: bool,
    extra: std::collections::BTreeMap<String, CudaSlice<f32>>,
    packed: std::collections::BTreeMap<String, CudaSlice<u8>>,
    layer: usize,
}

struct DeviceGdn {
    in_proj: DeviceMatrix,
    ba: DeviceMatrix,
    conv: CudaSlice<f32>,
    neg_a: CudaSlice<f32>,
    dt_bias: CudaSlice<f32>,
    norm: CudaSlice<f32>,
    out: DeviceMatrix,
    slot: i32,
}

enum DeviceMixer {
    Attention(DeviceAttn),
    Linear(DeviceGdn),
    Described(DeviceDescribed),
    None,
}

struct DeviceDescribed {
    in_proj: DeviceMatrix,
    out: DeviceMatrix,
    extra: std::collections::BTreeMap<String, CudaSlice<f32>>,
    slot: i32,
}

struct SeqState {
    name: String,
    pool: StatePool,
    slice: ManuallyDrop<CudaSlice<f32>>,
}

struct MixBuffers {
    states: Vec<SeqState>,
    mix: CudaSlice<f32>,
    planes: Planes,
    scratch: std::collections::BTreeMap<String, CudaSlice<f32>>,
    chunk_state: CudaSlice<f32>,
    chunk_decay: CudaSlice<f32>,
}

impl MixBuffers {
    fn new(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, spec: &Spec, slots: usize, chunk: usize, (tiles, tile_floats): (usize, usize)) -> Result<Self> {
        let mut states = Vec::new();
        for s in crate::state::sequence(spec).filter(|s| s.layers == crate::state::Layers::Linear) {
            ensure!(s.dtype == crate::state::Dtype::F32, "[[state]] {} on a mixer is not f32", s.name);
            let pool = StatePool::new(ctx, s.sequence_bytes(spec), slots)?;
            let slice = ManuallyDrop::new(pool.slice(stream));
            states.push(SeqState { name: s.name.clone(), pool, slice });
        }
        let m = spec.mixer.as_ref().context("no [mixer]")?;
        let scratch = m.scratch.iter().map(|(n, w)| Ok((n.clone(), stream.alloc_zeros(chunk * crate::state::dim(spec, w)?)?))).collect::<Result<_>>()?;
        Ok(MixBuffers {
            states,
            mix: stream.alloc_zeros(chunk * spec.mix_in_rows())?,
            planes: Planes::new(stream, chunk * spec.mix_out_cols())?,
            scratch,
            chunk_state: stream.alloc_zeros(tile_floats.max(1))?,
            chunk_decay: stream.alloc_zeros(tiles.max(1))?,
        })
    }
}

impl Drop for MixBuffers {
    fn drop(&mut self) {
        for s in &mut self.states {
            unsafe { ManuallyDrop::take(&mut s.slice) }.leak();
        }
    }
}

struct PleBuffers {
    scratch: std::collections::BTreeMap<String, CudaSlice<f32>>,
    launch: Vec<DescribedLaunch>,
    head: PleWeights,
}

struct InputBuffers {
    streams: std::collections::BTreeMap<String, CudaSlice<f32>>,
    scratch: std::collections::BTreeMap<String, CudaSlice<f32>>,
    launch: Vec<DescribedLaunch>,
    weights: std::collections::BTreeMap<String, CudaSlice<f32>>,
}

struct GatedBuffers {
    streams: CudaSlice<f32>,
    scratch: std::collections::BTreeMap<String, CudaSlice<f32>>,
    launch: Vec<DescribedLaunch>,
    head: GatedWeights,
    trace: std::sync::Mutex<Option<GatedTrace>>,
}

struct GatedTrace {
    streams: CudaSlice<f32>,
    inject: std::collections::BTreeMap<usize, CudaSlice<f32>>,
}

struct SlotState {
    name: String,
    stride: usize,
    slice: CudaSlice<f32>,
}

impl SlotState {
    fn all(stream: &Arc<CudaStream>, spec: &Spec, slots: usize, layers: crate::state::Layers) -> Result<Vec<SlotState>> {
        crate::state::sequence(spec)
            .filter(|s| s.layers == layers)
            .map(|s| {
                let stride = s.sequence_bytes(spec).div_ceil(4);
                Ok(SlotState { name: s.name.clone(), stride, slice: stream.alloc_zeros(stride * slots)? })
            })
            .collect()
    }
}

struct PreludeBuffers {
    launch: Vec<DescribedLaunch>,
    scratch: std::collections::BTreeMap<String, CudaSlice<f32>>,
    int_scratch: std::collections::BTreeMap<String, CudaSlice<i32>>,
    states: Vec<SlotState>,
}

impl PreludeBuffers {
    fn new(stream: &Arc<CudaStream>, spec: &Spec, slots: usize, chunk: usize, max_ctx: usize, target: &kir::Target) -> Result<Option<Self>> {
        let Some(p) = &spec.prelude else { return Ok(None) };
        let launch = crate::codegen::prelude_kernels(spec, max_ctx, target)?
            .into_iter()
            .map(|k| DescribedLaunch { name: k.name, threads: k.threads, chunk: None, tile: false, split: None, params: k.params })
            .collect();
        if let Some(s) = crate::state::sequence(spec).find(|s| s.layers == crate::state::Layers::Prelude && s.dtype != crate::state::Dtype::F32) {
            anyhow::bail!("[[state]] {} on the prelude is not f32", s.name);
        }
        let states = SlotState::all(stream, spec, slots, crate::state::Layers::Prelude)?;
        Ok(Some(PreludeBuffers {
            launch,
            scratch: p.scratch.iter().map(|(n, w)| Ok((n.clone(), stream.alloc_zeros(chunk * crate::state::dim(spec, w)?)?))).collect::<Result<_>>()?,
            int_scratch: p.int_scratch.iter().map(|(n, w)| Ok((n.clone(), stream.alloc_zeros(chunk * crate::state::dim(spec, w)?)?))).collect::<Result<_>>()?,
            states,
        }))
    }
}

struct DeviceLayer {
    ln1: CudaSlice<f32>,
    ln2: CudaSlice<f32>,
    ln_pre_mlp: Option<CudaSlice<f32>>,
    ln_post_mlp: Option<CudaSlice<f32>>,
    mixer: DeviceMixer,
    gate_up: DeviceMatrix,
    down: DeviceMatrix,
    moe: Option<moe::DeviceMoe>,
    hyper: Vec<CudaSlice<f32>>,
    gated: Vec<GatedWeights>,
    prelude: Option<(i32, GatedWeights)>,
    prelude_stored: StoredWeights,
    prelude_host: Vec<HostRuntime>,
    prelude_ints: std::collections::BTreeMap<String, CudaSlice<i32>>,
    ple: PleWeights,
    ple_at: i32,
    residual: Vec<CudaSlice<f32>>,
    latent: Option<DeviceLatent>,
    global: usize,
}

struct DeviceLatent {
    down: DeviceMatrix,
    up: DeviceMatrix,
    norm: CudaSlice<f32>,
    shared_gate_up: DeviceMatrix,
    shared_down: DeviceMatrix,
}

struct ResidualBuffers {
    stack: CudaSlice<f32>,
    prefix: CudaSlice<f32>,
    head: CudaSlice<f32>,
}

struct LatentBuffers {
    latent: CudaSlice<f32>,
    latent_planes: Planes,
}

type PleWeights = std::collections::BTreeMap<String, CudaSlice<f32>>;

fn opt_bytes(v: &Option<CudaSlice<f32>>) -> u64 {
    v.as_ref().map_or(0, |s| s.num_bytes() as u64)
}

impl DeviceLayer {
    fn moe_norms(&self) -> (&CudaSlice<f32>, &CudaSlice<f32>) {
        let p = self.moe.as_ref().and_then(|m| m.parallel()).expect("a parallel moe layer has its post norms");
        (&p.post_dense, &p.post_experts)
    }

    fn bytes(&self) -> u64 {
        let mixer = match &self.mixer {
            DeviceMixer::Attention(a) => a.weight_bytes() + opt_bytes(&a.qkv_bias) + opt_bytes(&a.o_bias) + opt_bytes(&a.q_norm) + opt_bytes(&a.k_norm),
            DeviceMixer::Linear(g) => g.in_proj.bytes() + g.ba.bytes() + g.out.bytes() + (g.conv.num_bytes() + g.neg_a.num_bytes() + g.dt_bias.num_bytes() + g.norm.num_bytes()) as u64,
            DeviceMixer::Described(d) => d.in_proj.bytes() + d.out.bytes() + d.extra.values().map(|v| v.num_bytes() as u64).sum::<u64>(),
            DeviceMixer::None => 0,
        };
        mixer
            + self.gate_up.bytes()
            + self.down.bytes()
            + self.moe.as_ref().map_or(0, moe::DeviceMoe::bytes)
            + (self.ln1.num_bytes() + self.ln2.num_bytes()) as u64
            + self.hyper.iter().map(|v| v.num_bytes() as u64).sum::<u64>()
            + self.gated.iter().flat_map(|g| g.values()).chain(self.prelude.iter().flat_map(|(_, w)| w.values())).map(|v| v.num_bytes() as u64).sum::<u64>()
            + self.prelude_stored.values().map(|v| v.num_bytes() as u64).sum::<u64>()
            + self.prelude_ints.values().map(|v| v.num_bytes() as u64).sum::<u64>()
            + self.ple.values().map(|v| v.num_bytes() as u64).sum::<u64>()
            + self.residual.iter().map(|v| v.num_bytes() as u64).sum::<u64>()
            + self.latent.as_ref().map_or(0, |l| l.down.bytes() + l.up.bytes() + l.shared_gate_up.bytes() + l.shared_down.bytes() + l.norm.num_bytes() as u64)
    }
}

struct GdnBuffers {
    la: LinearAttention,
    ssm_dtype: crate::spec::SsmDtype,
    conv_pool: StatePool,
    ssm_pool: StatePool,
    conv_state: ManuallyDrop<CudaSlice<f32>>,
    ssm_state: ManuallyDrop<CudaSlice<f32>>,
    lin: CudaSlice<f32>,
    ba: CudaSlice<f32>,
    mix: CudaSlice<f32>,
    out: CudaSlice<f32>,
    pre_lin: CudaSlice<f32>,
    pre_ba: CudaSlice<f32>,
    pre_mix: CudaSlice<f32>,
    qn: CudaSlice<f32>,
    kn: CudaSlice<f32>,
    g: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    w: CudaSlice<f32>,
    u: CudaSlice<f32>,
    aqk: CudaSlice<f32>,
    gc: CudaSlice<f32>,
    qe: CudaSlice<f32>,
    kt: CudaSlice<f32>,
    o: CudaSlice<f32>,
    planes: Planes,
    overlap: ChunkOverlap,
}

struct ChunkOverlap {
    side: Arc<CudaStream>,
    fork: cudarc::driver::CudaEvent,
    join: cudarc::driver::CudaEvent,
    ready: CudaSlice<u32>,
    epoch: std::sync::atomic::AtomicU32,
    concurrent: bool,
}

impl ChunkOverlap {
    fn new(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, flags: usize) -> Result<Self> {
        let (_, top) = cudarc::driver::result::stream::get_priority_range()?;
        let quiet = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        Ok(ChunkOverlap {
            side: ctx.new_stream_with_priority(top)?,
            fork: ctx.new_event(quiet)?,
            join: ctx.new_event(quiet)?,
            ready: stream.alloc_zeros(flags)?,
            epoch: Default::default(),
            concurrent: false,
        })
    }

    fn next_epoch(&self) -> u32 {
        let e = self.epoch.fetch_add(1, std::sync::atomic::Ordering::Relaxed).wrapping_add(1);
        if e == 0 { self.next_epoch() } else { e }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BlockUse {
    threads: u32,
    regs: u32,
    smem: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SmLimits {
    sms: u32,
    threads: u32,
    regs: u32,
    smem: u32,
    blocks: u32,
}

impl SmLimits {
    fn of(ctx: &CudaContext) -> Result<Self> {
        use cudarc::driver::sys::CUdevice_attribute as A;
        let at = |a| -> Result<u32> { Ok(ctx.attribute(a)? as u32) };
        Ok(SmLimits {
            sms: at(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
            threads: at(A::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)?,
            regs: at(A::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)?,
            smem: at(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)?,
            blocks: at(A::CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR)?,
        })
    }
}

impl BlockUse {
    fn of(f: &CudaFunction, threads: u32, dynamic_smem: u32) -> Result<Self> {
        use cudarc::driver::sys::CUfunction_attribute as A;
        let regs = f.get_attribute(A::CU_FUNC_ATTRIBUTE_NUM_REGS)? as u32;
        let smem = f.get_attribute(A::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)? as u32 + dynamic_smem;
        Ok(BlockUse { threads, regs, smem })
    }

    fn warp_regs(&self) -> u32 {
        (self.regs * 32).div_ceil(256) * 256 * self.threads.div_ceil(32)
    }

    fn block_smem(&self) -> u32 {
        self.smem + 1024
    }
}

fn scan_beside_prep(sm: SmLimits, scan: BlockUse, scan_blocks: u32, prep: BlockUse) -> bool {
    let fewest = scan_blocks / sm.sms;
    fewest < sm.blocks && fewest * scan.threads + prep.threads <= sm.threads && fewest * scan.warp_regs() + prep.warp_regs() <= sm.regs && fewest * scan.block_smem() + prep.block_smem() <= sm.smem
}

impl GdnBuffers {
    #[allow(clippy::too_many_arguments)]
    fn new(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, la: &LinearAttention, layers: usize, slots: usize, chunk: usize, tuning: LinearTuning, ssm_dtype: crate::spec::SsmDtype) -> Result<Self> {
        let d = la.key_head_dim;
        let la_chunk = tuning.chunk;
        let conv_pool = StatePool::new(ctx, layers * la.conv_dim() * (la.conv_kernel - 1) * 4, slots)?;
        let ssm_pool = StatePool::new(ctx, layers * la.value_heads * d * d * ssm_dtype.bytes(), slots)?;
        let conv_state = ManuallyDrop::new(conv_pool.slice(stream));
        let ssm_state = ManuallyDrop::new(ssm_pool.slice(stream));
        let chunks = chunk.div_ceil(la_chunk);
        let padded = chunks * la_chunk;
        let zeros = |n: usize| stream.alloc_zeros::<f32>(n);
        Ok(GdnBuffers {
            la: la.clone(),
            ssm_dtype,
            conv_pool,
            ssm_pool,
            conv_state,
            ssm_state,
            lin: zeros(la.in_proj_rows())?,
            ba: zeros(la.ba_rows())?,
            mix: zeros(la.conv_dim())?,
            out: zeros(la.value_dim())?,
            pre_lin: zeros(chunk * la.in_proj_rows())?,
            pre_ba: zeros(chunk * la.ba_rows())?,
            pre_mix: zeros(chunk * la.conv_dim())?,
            qn: zeros(chunk * la.key_heads * d)?,
            kn: zeros(chunk * la.key_heads * d)?,
            g: zeros(chunk * la.value_heads)?,
            beta: zeros(chunk * la.value_heads)?,
            w: zeros(padded * la.value_heads * d)?,
            u: zeros(padded * la.value_heads * d)?,
            aqk: zeros(chunks * la.value_heads * la_chunk * la_chunk)?,
            gc: zeros(chunks * la.value_heads * la_chunk)?,
            qe: zeros(padded * la.value_heads * d)?,
            kt: zeros(padded * la.value_heads * d)?,
            o: zeros(chunk * la.value_dim())?,
            planes: Planes::new(stream, chunk * la.value_dim())?,
            overlap: ChunkOverlap::new(ctx, stream, chunks * la.value_heads)?,
        })
    }
}

impl GdnBuffers {
    fn ssm_words(&self) -> usize {
        self.ssm_pool.stride_bytes() / 4
    }

    fn conv_words(&self) -> usize {
        self.conv_pool.stride_bytes() / 4
    }

    fn ssm_floats(&self, words: Vec<f32>) -> Vec<f32> {
        let to = |h: u16| match self.ssm_dtype {
            crate::spec::SsmDtype::F32 => unreachable!(),
            crate::spec::SsmDtype::Bf16 => crate::weights::bf16_to_f32(h),
            crate::spec::SsmDtype::F16 => crate::weights::f16_to_f32(h),
        };
        if self.ssm_dtype.is_f32() {
            return words;
        }
        words
            .iter()
            .flat_map(|w| {
                let b = w.to_bits();
                [to(b as u16), to((b >> 16) as u16)]
            })
            .collect()
    }
}

impl Drop for GdnBuffers {
    fn drop(&mut self) {
        let conv = unsafe { ManuallyDrop::take(&mut self.conv_state) };
        let ssm = unsafe { ManuallyDrop::take(&mut self.ssm_state) };
        conv.leak();
        ssm.leak();
    }
}

pub struct Trace {
    pub layers: Vec<f32>,
    pub logits: Vec<f32>,
}

pub struct OpSnapshot {
    pub layer: usize,
    pub index: usize,
    pub op: String,
    pub buffers: Vec<(&'static str, Vec<f32>)>,
}

pub struct LinearStates {
    pub conv: Vec<f32>,
    pub state: Vec<f32>,
}

struct Buffers {
    x: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    attn_part: CudaSlice<f32>,
    step_acc: CudaSlice<f32>,
    step_ml: CudaSlice<f32>,
    gate_up: CudaSlice<f32>,
    act: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    caches: Vec<CudaSlice<u16>>,
    block_table: CudaSlice<i32>,
    zero_slots: CudaSlice<i32>,
    token: CudaSlice<i32>,
    pos: CudaSlice<i32>,
    history: CudaSlice<i32>,
    count: CudaSlice<i32>,
    dummy: CudaSlice<f32>,
}

impl Buffers {
    fn k_cache(&self) -> &CudaSlice<u16> {
        &self.caches[0]
    }

    fn v_cache(&self) -> &CudaSlice<u16> {
        self.caches.get(1).unwrap_or(&self.caches[0])
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub seed: u32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub logprobs: Option<u32>,
}

impl Sampling {
    pub const GREEDY: Sampling = Sampling { temperature: 0.0, seed: 0, top_k: 0, top_p: 1.0, min_p: 0.0, logprobs: None };

    pub fn new(temperature: f32, seed: u32) -> Sampling {
        Sampling { temperature, seed, ..Sampling::GREEDY }
    }

    pub fn truncated(self, top_k: u32, top_p: f32, min_p: f32) -> Sampling {
        Sampling { top_k, top_p, min_p, ..self }
    }

    pub fn with_logprobs(self, top: Option<u32>) -> Sampling {
        Sampling { logprobs: top, ..self }
    }

    pub fn inverse_temperature(&self) -> f32 {
        if self.temperature > 0.0 { 1.0 / self.temperature } else { 0.0 }
    }
}

struct Planes {
    hi: CudaSlice<u16>,
    lo: CudaSlice<u16>,
}

impl Planes {
    fn new(stream: &Arc<CudaStream>, len: usize) -> Result<Self> {
        Ok(Planes { hi: stream.alloc_zeros(len)?, lo: stream.alloc_zeros(len)? })
    }

    fn rows(&self, from: usize, to: usize, width: usize) -> (CudaView<'_, u16>, CudaView<'_, u16>) {
        (self.hi.slice(from * width..to * width), self.lo.slice(from * width..to * width))
    }

    fn all(&self) -> (CudaView<'_, u16>, CudaView<'_, u16>) {
        (self.hi.as_view(), self.lo.as_view())
    }
}

enum GemmOut<'a> {
    F32(&'a CudaSlice<f32>),
    Planes(&'a Planes),
}

struct Fp8Act {
    q: CudaSlice<u8>,
    scale: CudaSlice<f32>,
    per_token: bool,
}

struct Fp4Act {
    q: CudaSlice<u8>,
    scales: CudaSlice<u8>,
}

enum SwapScales<'a> {
    Fp4(&'a CudaSlice<u8>),
    Fp8(&'a CudaSlice<f32>),
}

struct PrefillBuffers {
    tokens: CudaSlice<i32>,
    x: CudaSlice<f32>,
    xn: CudaSlice<f32>,
    branch: CudaSlice<f32>,
    streams: CudaSlice<f32>,
    hyper_mix: CudaSlice<f32>,
    hyper_carry: CudaSlice<f32>,
    hyper_part: CudaSlice<f32>,
    hyper_count: CudaSlice<i32>,
    merged: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    gate_up: CudaSlice<f32>,
    act: CudaSlice<f32>,
    xn_planes: Planes,
    attn_planes: Planes,
    act_planes: Planes,
    dummy_u16: CudaSlice<u16>,
    dummy_u8: CudaSlice<u8>,
}

pub struct BatchGeneration {
    pub tokens: Vec<Vec<u32>>,
    pub prefill_secs: f64,
    pub decode_secs: f64,
}

struct BatchBuffers {
    tokens: CudaSlice<i32>,
    logits: CudaSlice<f32>,
    history: CudaSlice<i32>,
    part_acc: CudaSlice<f32>,
    part_ml: CudaSlice<f32>,
    pos: CudaSlice<i32>,
    slots: CudaSlice<i32>,
}

pub struct Generation {
    pub tokens: Vec<u32>,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub peak_device_bytes: u64,
}

pub struct Runtime {
    spec: Spec,
    max_ctx: usize,
    stream: Arc<CudaStream>,
    kernels: HashMap<&'static str, CudaFunction>,
    smem: std::collections::BTreeMap<&'static str, u32>,
    linear_tuning: LinearTuning,
    embed: CudaSlice<u16>,
    norm: CudaSlice<f32>,
    lm_head: DeviceMatrix,
    layers: Vec<DeviceLayer>,
    described: Vec<Option<DescribedLaunch>>,
    split_scratch: SplitScratch,
    scan_tile_off: std::sync::atomic::AtomicBool,
    scan_launches: [std::sync::atomic::AtomicUsize; 3],
    scratch: std::collections::BTreeMap<String, CudaSlice<f32>>,
    int_scratch: std::collections::BTreeMap<String, CudaSlice<i32>>,
    buf: Buffers,
    pre: PrefillBuffers,
    gdn: Option<GdnBuffers>,
    mixer: Option<MixBuffers>,
    mixer_launch: Vec<DescribedLaunch>,
    gated: Option<GatedBuffers>,
    hyper_head: GatedWeights,
    prelude: Option<PreludeBuffers>,
    windows: Vec<SlotState>,
    ple: Option<PleBuffers>,
    tap: CudaSlice<f32>,
    inputs: Option<InputBuffers>,
    residual: Option<ResidualBuffers>,
    latent: Option<LatentBuffers>,
    moe: Option<moe::MoeBuffers>,
    fp8_act: Option<Fp8Act>,
    fp4_act: Option<Fp4Act>,
    f4b_part: CudaSlice<f32>,
    f8b_part: CudaSlice<f32>,
    ggb_scratch: CudaSlice<u16>,
    chunk: usize,
    prefill_limit: usize,
    use_mma: bool,
    plans: Plans,
    role: StageRole,
    pdl: bool,
    sms: u32,
    target: kir::Target,
    seq: i32,
    batch: usize,
    slots: usize,
    pages: usize,
    kv_blocks: usize,
    kv_planes: usize,
    tables: Vec<i32>,
    pub cache_hit: bool,
    pub jit_key: String,
    pub jit_compile_secs: f64,
    pub jit_module_secs: f64,
    pub arch: String,
    pub device_bytes: u64,
    pub weight_bytes: u64,
    pub weight_secs: f64,
    pub quantized: crate::weights::Quantized,
    pub quant_cache: Option<crate::quant_cache::Usage>,
    pub bytes_read: u64,
    pub load_secs: f64,
    pub gemm_tune_secs: f64,
    pub gemm_picks: Vec<TunedPick>,
    pub peak_host_rss_bytes: u64,
    ctx: Arc<CudaContext>,
    baseline_free: usize,
    mtp: Option<mtp::MtpState>,
    block: Option<block_device::BlockState>,
    snap: snapshot::SnapshotPool,
    host: crate::hostpool::HostPool,
    streamer: Option<stream::Streamer>,
    expert_cache: Option<moe::experts::ExpertCache>,
    elastic_kv: Option<ElasticKv>,
    offload_plan: Option<crate::offload::OffloadPlan>,
    storage_plan: Option<crate::storage::PlanReport>,
    mm_meta: CudaSlice<i32>,
    mm_table: CudaSlice<i32>,
    mm_bidi: CudaSlice<i32>,
    media: Vec<Option<MediaDevice>>,
    vision: Option<Arc<crate::media_encode::MediaEncoder>>,
    partial: CudaSlice<f32>,
    head_part: Option<CudaSlice<f32>>,
    comm: Option<crate::allreduce::Comm>,
    key_limit: i32,
}

const HEAD_PART_ROWS: usize = 64;

struct MediaDevice {
    embeds: CudaSlice<f32>,
    deepstack: Vec<CudaSlice<f32>>,
    rows: Vec<i32>,
}

fn grid(n: usize, per_block: usize) -> u32 {
    n.div_ceil(per_block) as u32
}

fn cfg(grid: u32, block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

const GEMV_BLOCKS_PER_SM: u32 = crate::gemm::GEMV_BLOCKS_PER_SM;
const PREFILL_CHUNK: usize = 2048;
const STATE_FREE_MARGIN: usize = 256 << 20;
const ATTN_SPLITS: usize = 64;
const ATTN_BLOCK: u32 = 128;

fn combine_config(spec: &Spec, rows: usize) -> LaunchConfig {
    let (g, threads) = crate::codegen::decode_combine_launch(spec, rows);
    LaunchConfig { grid_dim: (g[0] as u32, g[1] as u32, g[2] as u32), block_dim: (threads as u32, 1, 1), shared_mem_bytes: 0 }
}
const GEMM_TILE: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    pub max_ctx: usize,
    pub slots: usize,
    pub kv_blocks: usize,
    pub prefill_chunk: usize,
    pub kv_planes: usize,
    pub kv_headroom: usize,
    pub state_on_demand: bool,
}

impl Layout {
    pub fn contiguous(max_ctx: usize, slots: usize) -> Layout {
        Layout { max_ctx, slots, kv_blocks: slots * max_ctx.div_ceil(PAGE), prefill_chunk: PREFILL_CHUNK, kv_planes: 2, kv_headroom: 0, state_on_demand: false }
    }

    pub fn serving(spec: &Spec, max_ctx: usize, slots: usize, kv_bytes: Option<usize>) -> Layout {
        Layout {
            max_ctx,
            slots,
            kv_blocks: kv_bytes.map_or(0, |b| (b / kv_block_bytes(spec, 1)).max(1)),
            prefill_chunk: spec.runtime.prefill_chunk.unwrap_or(PREFILL_CHUNK),
            kv_planes: 1,
            kv_headroom: (1 << 30) + slots * crate::serve::slot_state_bytes(spec) as usize,
            state_on_demand: true,
        }
    }

    pub fn pages(&self) -> usize {
        self.max_ctx.div_ceil(PAGE)
    }
}

pub fn kv_block_bytes(spec: &Spec, planes: usize) -> usize {
    crate::state::kv_block_bytes(spec, planes)
}

pub struct Warmup {
    pub key: String,
    pub cache_hit: bool,
    pub binary: bool,
    pub compile_secs: f64,
    pub module_secs: f64,
    pub cache_dir: std::path::PathBuf,
}

pub fn warmup_spec(spec: &Spec) -> Result<Spec> {
    let mut resolved = spec.clone();
    crate::engine::complete_spec(&mut resolved)?;
    crate::engine::apply_rope_extension(&resolved)
}

pub fn warmup(spec: &Spec, max_ctx: usize, slots: usize) -> Result<Warmup> {
    ensure!(slots >= 1, "need at least one slot");
    let resolved = warmup_spec(spec)?;
    let layout = Layout::serving(&resolved, max_ctx, slots, None);
    let layout = if resolved.runtime.kv_dtype.is_fp8() { Layout { kv_planes: 1, ..layout } } else { layout };
    let cache_dir = resolved.runtime.cache_dir.clone().unwrap_or_else(default_cache_dir);
    crate::hardware::ensure_nvrtc(&cache_dir)?;
    let ctx = crate::hardware::cuda_context(0).context("cuda init")?;
    let target = crate::codegen::cuda_target(&ctx)?;
    let module = Module::generate_kv(&resolved, layout.max_ctx, layout.kv_planes, &target)?;
    let jit = Jit::new(ctx, cache_dir.clone())?
        .with_limits(resolved.runtime.cache_max_bytes.unwrap_or(crate::jit::DEFAULT_CACHE_MAX_BYTES), resolved.runtime.compile_jobs.unwrap_or(crate::jit::default_compile_jobs()));
    let loaded = jit.load(&module)?;
    Ok(Warmup { key: loaded.key, cache_hit: loaded.cache_hit, binary: loaded.binary, compile_secs: loaded.compile_secs, module_secs: loaded.module_secs, cache_dir })
}

pub struct Staged {
    pub full: Spec,
    pub spec: Spec,
    pub role: StageRole,
}

pub fn staged_spec(spec: &Spec, range: StageRange, tp: Option<(usize, usize)>) -> Result<Staged> {
    ensure!(spec.cross.is_none(), "{} reads encoder states through cross attention, which runs in the speech decoder runner, not the token runtime", spec.name);
    ensure!(spec.tts.is_none() && spec.dims.head.is_none(), "{} is a text to speech flow LM with a named head, which runs in the speech TTS runner (speech::tts), not the token runtime", spec.name);
    let mut resolved = crate::engine::apply_rope_extension(spec)?;
    resolved.resolve_recipe()?;
    range.check(&resolved)?;
    let role = StageRole::of(&resolved, range);
    let full = if role.whole() { resolved.clone() } else { resolved.stage(range.start, range.end) };
    let mut staged = match tp {
        Some((n, rank)) => {
            ensure!(role.whole(), "a tensor parallel rank runs every layer");
            crate::tp::rank_spec_of(&full, n, rank)?
        }
        None => full.clone(),
    };
    staged.apply_quantize()?;
    if staged.runtime.offload.enabled() {
        staged.runtime.graphs = false;
    }
    if staged.prelude.is_some() {
        let ck = Checkpoint::for_repo(&staged.repo)?.renamed(&staged.tensors);
        ck.complete_prelude(&mut staged, range.start)?;
        if ck.hosts_prelude(&staged, range.start) {
            staged.runtime.graphs = false;
        }
    }
    if staged.mtp.is_some() && Checkpoint::for_repo(&staged.repo)?.renamed(&staged.tensors).drop_absent_mtp(&mut staged) {
        tracing::info!(repo = %staged.repo, "the checkpoint has no MTP layer, speculation is off");
    }
    Ok(Staged { full, spec: staged, role })
}

pub fn kernel_layout(spec: &Spec, layout: Layout) -> Layout {
    if spec.runtime.kv_dtype.is_fp8() { Layout { kv_planes: 1, ..layout } } else { layout }
}

pub fn decoder_module(staged: &Spec, layout: Layout, target: &kir::Target) -> Result<Module> {
    Module::generate_kv(staged, layout.max_ctx, layout.kv_planes, target)
}

pub fn load_modules(spec: &Spec, layout: Layout, target: &kir::Target) -> Result<Vec<Module>> {
    let staged = staged_spec(spec, StageRange::whole(spec), None)?.spec;
    let layout = kernel_layout(&staged, layout);
    let mut modules = vec![decoder_module(&staged, layout, target)?];
    if staged.draft_head_quant() == Some(crate::spec::Quant::Nvfp4G16) {
        modules.push(crate::nvfp4::weight_quant_module(target)?);
    }
    if let Some(own) = staged.drafter_spec() {
        modules.push(Module::drafter_experts(&own, target)?);
    }
    if let Some(v) = &staged.vision {
        modules.push(crate::vision_encoder::encoder_module(&v.config, staged.runtime.vision.precision, target)?);
    }
    Ok(modules)
}

impl Runtime {
    pub fn load(spec: &Spec, max_ctx: usize) -> Result<Self> {
        Self::load_batched(spec, max_ctx, 1)
    }

    pub fn load_batched(spec: &Spec, max_ctx: usize, batch: usize) -> Result<Self> {
        Self::load_batched_planes(spec, max_ctx, batch, 2)
    }

    pub fn load_batched_planes(spec: &Spec, max_ctx: usize, batch: usize, kv_planes: usize) -> Result<Self> {
        ensure!(batch >= 1, "batch must be at least 1");
        let mut rt = Self::load_layout(spec, Layout { kv_planes, ..Layout::contiguous(max_ctx, batch) })?;
        rt.batch = batch;
        let pages = rt.pages;
        for slot in 0..batch {
            let blocks: Vec<u32> = (0..pages as u32).rev().map(|p| (slot * pages) as u32 + p).collect();
            rt.set_block_table(slot, &blocks)?;
        }
        Ok(rt)
    }

    pub fn load_layout(spec: &Spec, layout: Layout) -> Result<Self> {
        Self::load_stage(spec, layout, StageRange::whole(spec))
    }

    pub fn load_stage(spec: &Spec, layout: Layout, range: StageRange) -> Result<Self> {
        Self::load_inner(spec, layout, range, None)
    }

    pub fn chunk_rows(layout: &Layout) -> usize {
        layout.max_ctx.min(layout.prefill_chunk).max(layout.slots) + crate::runtime::step::row_capacity(layout.slots)
    }

    pub fn load_rank(spec: &Spec, layout: Layout, device: usize, rank: usize, fabric: &crate::allreduce::Fabric) -> Result<Self> {
        let range = StageRange { device, ..StageRange::whole(spec) };
        Self::load_inner(spec, layout, range, Some((fabric.ranks(), rank, fabric)))
    }

    pub fn tp_rank(&self) -> Option<(usize, usize)> {
        self.comm.as_ref().map(|c| (c.ranks(), c.rank()))
    }

    pub fn head_rows(&self) -> std::ops::Range<usize> {
        self.spec.head_rows()
    }

    fn load_inner(spec: &Spec, layout: Layout, range: StageRange, tp: Option<(usize, usize, &crate::allreduce::Fabric)>) -> Result<Self> {
        let Staged { full, spec: staged, role } = staged_spec(spec, range, tp.map(|(n, rank, _)| (n, rank)))?;
        let spec = &staged;
        if spec.swap_rows_breaks_drafting_identity() {
            tracing::warn!(spec = %spec.name, "runtime.swap_rows is forced on with speculation: greedy output then depends on whether drafting is on");
        }
        ensure!(layout.slots >= 1, "need at least one slot");
        let layout = kernel_layout(spec, layout);
        let max_ctx = layout.max_ctx;
        let batch = 1;
        let load_started = Instant::now();
        let ctx = crate::hardware::cuda_context(range.device).context("cuda init")?;
        crate::hardware::set_wait(&ctx, spec.runtime.wait)?;
        let free_before = ctx.mem_get_info().map(|(free, _)| free).unwrap_or(0);
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let cache_dir = spec.runtime.cache_dir.clone().unwrap_or_else(default_cache_dir);
        let jit = Jit::new(ctx.clone(), cache_dir.clone())?
            .with_limits(spec.runtime.cache_max_bytes.unwrap_or(crate::jit::DEFAULT_CACHE_MAX_BYTES), spec.runtime.compile_jobs.unwrap_or(crate::jit::default_compile_jobs()));
        let comm = match tp {
            Some((n, rank, fabric)) => {
                let gather = match &spec.dims.head_rows {
                    Some(_) => Some((spec.dims.vocab as u32, crate::tp::vocab_each(spec.dims.vocab, n)? as u32)),
                    None => None,
                };
                Some(fabric.comm(rank, &stream, cache_dir, Some((spec.dims.hidden as u32, spec.norm.eps as f32)), gather)?)
            }
            None => None,
        };
        let target = crate::codegen::cuda_target(&ctx)?;
        let module = decoder_module(spec, layout, &target)?;
        crate::progress::report(crate::progress::Stage::Kernels, 0, 1);
        let jit_started = Instant::now();
        let loaded = jit.load(&module)?;
        let jit_secs = jit_started.elapsed().as_secs_f64();
        let mut kernels = HashMap::new();
        for &name in &module.kernels {
            let f = loaded.function(name)?;
            if let Some(&bytes) = module.smem.get(name) {
                crate::jit::set_smem(&f, bytes).with_context(|| format!("{name}: {bytes} bytes of shared memory"))?;
            }
            kernels.insert(name, f);
        }
        let smem = module.smem.clone();
        let described: Vec<Option<DescribedLaunch>> = crate::codegen::described_kernels(spec, layout.kv_planes, max_ctx, &target)?
            .into_iter()
            .map(|k| k.map(|k| DescribedLaunch { name: k.name, threads: k.threads, chunk: None, tile: k.tile_scan(), split: k.split_launch(), params: k.params }))
            .collect();
        let linear_tuning = LinearTuning::for_target(&target);
        crate::progress::report(crate::progress::Stage::Kernels, 1, 1);
        let checkpoint = match tp {
            Some((n, rank, _)) => Checkpoint::for_repo(&spec.repo)?.renamed(&spec.tensors).for_rank(crate::tp::RankCut::new(&full, crate::graph::Graph::decoder(), n, rank)?)?,
            None => Checkpoint::for_repo(&spec.repo)?.renamed(&spec.tensors).with_stacked(spec)?,
        };
        let attached = crate::quant_cache::attach(spec, &checkpoint.files, checkpoint.is_safetensors(), role.whole() && tp.is_none())?;
        let checkpoint = checkpoint.with_quant_cache(attached);
        checkpoint.check_quant_layout(&checkpoint.quant_map()?.renamed(&spec.tensors))?;
        let weights_started = Instant::now();
        let Weights { mut layers, embed, norm, lm_head, mtp: mtp_weights, direct: weights_direct, gated: mut gated_head, ple: ple_head, read_bytes } =
            load_weights(&ctx, &stream, &checkpoint, spec, range, role)
                .inspect_err(|e| tracing::error!("{}", crate::offload::describe_load_failure(&format!("{e:#}"), &crate::offload::device_memory())))?;
        let res_head = gated_head.remove(RES_HEAD);
        let weight_secs = weights_started.elapsed().as_secs_f64();
        let quantized = checkpoint.quantized();
        let quant_cache = match (checkpoint.quant_store(), checkpoint.quant_writer()) {
            (Some(s), _) => Some(crate::quant_cache::Usage { dir: s.dir.clone(), bytes: s.manifest.bytes, hit: true }),
            (None, Some(w)) => w.finish().unwrap_or_else(|e| {
                tracing::warn!(repo = %spec.repo, "{e:#}; the next start converts again");
                None
            }),
            (None, None) => None,
        };
        let weight_bytes = layers.iter().map(DeviceLayer::bytes).sum::<u64>() + (embed.num_bytes() + norm.num_bytes()) as u64 + lm_head.bytes() + mtp_weights.as_ref().map_or(0, mtp::DeviceMtp::bytes);
        let swap_staging = crate::offload::swap_staging_for((layout.pages() * kv_block_bytes(spec, layout.kv_planes)) as u64);
        let (streamer, offload_plan) = offload_layers(&ctx, &stream, spec, &mut layers, weight_bytes, swap_staging)?;
        let d = &spec.dims;
        let pages = layout.pages();
        let block_elems = kv_block_bytes(spec, layout.kv_planes) / 4;
        let prefill_limit = max_ctx.min(layout.prefill_chunk).max(layout.slots).min(spec.chunk_cap());
        let chunk = prefill_limit + crate::runtime::step::row_capacity(layout.slots);
        let use_mma = ctx.compute_capability()?.0 >= 8 && !spec.runtime.gemm_fp32;
        ensure!(described.iter().all(Option::is_none) || use_mma, "described attention needs the tensor core path (sm_80 or newer)");
        ensure!(
            use_mma || (spec.lm_head_quant() != crate::spec::Quant::Nvfp4G16 && spec.draft_head_quant() != Some(crate::spec::Quant::Nvfp4G16)),
            "head_quant = \"nvfp4_g16\" needs the tensor-core prefill path (an Ampere or newer GPU and [runtime] gemm_fp32 = false)"
        );
        ensure!(use_mma || tp.is_none(), "tensor parallel needs the tensor core path (an Ampere or newer GPU and [runtime] gemm_fp32 = false)");
        let mma_only = |n: usize| if use_mma { 1 } else { n };
        let step_parts = if module.kernels.contains(&"batch_decode_attention") { spec.attention.heads * crate::codegen::decode_step_splits(max_ctx) } else { 1 };
        let buf = Buffers {
            x: stream.alloc_zeros(d.hidden)?,
            qkv: stream.alloc_zeros(spec.qkv_rows())?,
            attn: stream.alloc_zeros(spec.q_dim())?,
            attn_part: stream.alloc_zeros(spec.attention.heads * ATTN_SPLITS * (spec.attention.head_dim + 2))?,
            step_acc: stream.alloc_zeros(step_parts * spec.attention.head_dim)?,
            step_ml: stream.alloc_zeros(step_parts * 2)?,
            gate_up: stream.alloc_zeros(2 * spec.max_intermediate())?,
            act: stream.alloc_zeros(spec.max_intermediate())?,
            logits: stream.alloc_zeros(d.vocab)?,
            caches: vec![stream.alloc_zeros(1)?],
            block_table: stream.alloc_zeros((layout.slots + 1) * pages)?,
            zero_slots: stream.alloc_zeros(chunk)?,
            token: stream.alloc_zeros(1)?,
            pos: stream.alloc_zeros(1)?,
            history: stream.alloc_zeros(max_ctx)?,
            count: stream.alloc_zeros(1)?,
            dummy: stream.alloc_zeros(1)?,
        };
        let pre = PrefillBuffers {
            tokens: stream.alloc_zeros(chunk)?,
            x: stream.alloc_zeros(chunk * d.hidden)?,
            xn: stream.alloc_zeros(mma_only(chunk * d.hidden))?,
            branch: stream.alloc_zeros(if spec.uses_branch() { chunk * d.hidden } else { 1 })?,
            streams: stream.alloc_zeros(spec.hyper.as_ref().map_or(1, |h| chunk * h.streams * d.hidden))?,
            hyper_mix: stream.alloc_zeros(spec.hyper.as_ref().map_or(1, |h| chunk * (2 + h.streams) * h.streams))?,
            hyper_carry: stream.alloc_zeros(spec.hyper.as_ref().filter(|h| h.carry).map_or(1, |h| chunk * h.streams))?,
            hyper_part: stream.alloc_zeros(spec.hyper.as_ref().map_or(1, |h| chunk * kir::rows::hyper_part_len(&target, h.streams as u32, d.hidden as u32)))?,
            hyper_count: stream.alloc_zeros(if spec.hyper.is_some() { chunk } else { 1 })?,
            merged: stream.alloc_zeros(if spec.parallel_moe() { chunk * d.hidden } else { 1 })?,
            qkv: stream.alloc_zeros(chunk * spec.qkv_rows())?,
            attn: stream.alloc_zeros(mma_only(chunk * spec.q_dim().max(spec.o_dim())))?,
            gate_up: stream.alloc_zeros(if spec.mlp.stored_gate_up { chunk * 2 * spec.max_intermediate() } else { mma_only(chunk * 2 * spec.max_intermediate()) })?,
            act: stream.alloc_zeros(mma_only(chunk * spec.max_intermediate()))?,
            xn_planes: Planes::new(&stream, chunk * d.hidden)?,
            attn_planes: Planes::new(&stream, chunk * spec.q_dim().max(spec.o_dim()))?,
            act_planes: Planes::new(&stream, chunk * spec.max_intermediate())?,
            dummy_u16: stream.alloc_zeros(8)?,
            dummy_u8: stream.alloc_zeros(8)?,
        };
        let mut gdn = match &spec.linear_attention {
            Some(la) => Some(GdnBuffers::new(&ctx, &stream, la, spec.linear_layers(), layout.slots + 1, chunk, linear_tuning, spec.runtime.ssm_dtype)?),
            None => None,
        };
        if let (Some(gb), Some(prep), Some(scan)) = (gdn.as_mut(), kernels.get("gdn_chunk_prep"), kernels.get("gdn_chunk_scan")) {
            let sm = SmLimits::of(&ctx)?;
            let scan_blocks = (gb.la.value_heads * (gb.la.key_head_dim / linear_tuning.cols)) as u32;
            let prep_use = BlockUse::of(prep, 256, smem["gdn_chunk_prep"])?;
            let scan_use = BlockUse::of(scan, linear_tuning.chunk_threads(), 0)?;
            let alone = !comm.as_ref().is_some_and(|c| c.shares_a_card());
            gb.overlap.concurrent = alone && scan_beside_prep(sm, scan_use, scan_blocks, prep_use);
        }
        ensure!(use_mma || gdn.is_none(), "linear attention needs the tensor core path (sm_80 or newer)");
        let mixer_launch: Vec<DescribedLaunch> = crate::codegen::mixer_kernels(spec, layout.kv_planes, max_ctx, &target)?
            .into_iter()
            .map(|k| DescribedLaunch { name: k.name, threads: k.threads, chunk: k.chunk_form().filter(|_| spec.runtime.chunked_scan), tile: false, split: None, params: k.params })
            .collect();
        let chunk_tiles = match &spec.mixer {
            Some(m) => mixer_launch
                .iter()
                .zip(&m.node)
                .filter_map(|(l, n)| Some((l.chunk.as_ref()?, n)))
                .map(|(f, n)| Ok((crate::state::dim(spec, &n.grid[0])? * chunk.div_ceil(f.min_rows as usize), f.state_floats as usize)))
                .collect::<Result<Vec<(usize, usize)>>>()?
                .into_iter()
                .fold((0, 0), |a, b| (a.0.max(b.0), a.1.max(b.0 * b.1))),
            None => (0, 0),
        };
        let mixer = match &spec.mixer {
            Some(_) => Some(MixBuffers::new(&ctx, &stream, spec, layout.slots + 1, chunk, chunk_tiles)?),
            None => None,
        };
        ensure!(use_mma || mixer.is_none(), "a described mixer needs the tensor core path (sm_80 or newer)");
        ensure!(use_mma || (!spec.layers.split && spec.mlp.mapped.is_none()), "mlp-only layers and non-gated mlps need the tensor core path (sm_80 or newer)");
        let widest = [d.hidden, spec.max_intermediate(), spec.q_dim()].into_iter().chain(spec.linear_attention.as_ref().map(|l| l.value_dim())).max().unwrap_or(d.hidden);
        let fp8_act = if spec.quant.is_fp8() && crate::codegen::fp8_act_enabled(spec) {
            Some(Fp8Act { q: stream.alloc_zeros(chunk * widest)?, scale: stream.alloc_zeros(chunk * widest / crate::codegen::FP8_BLOCK)?, per_token: spec.quant == crate::spec::Quant::Fp8Channel })
        } else {
            None
        };
        let fp4_act = if spec.mlp.quant == Some(crate::spec::Quant::Nvfp4G16) && crate::codegen::fp4_act_enabled(spec) {
            let widest = d.hidden.max(spec.max_intermediate());
            Some(Fp4Act { q: stream.alloc_zeros(chunk * widest / 2)?, scales: stream.alloc_zeros(chunk * widest / crate::nvfp4::GROUP)? })
        } else {
            None
        };
        let target = crate::codegen::cuda_target(&ctx)?;
        let sms = target.sm_count;
        let f4b_part = if spec.mlp.quant == Some(crate::spec::Quant::Nvfp4G16)
            || spec.serves_fp4_mlp()
            || !spec.served_linears(crate::spec::Quant::Nvfp4G16).is_empty()
            || spec.draft_head_quant() == Some(crate::spec::Quant::Nvfp4G16)
        {
            stream.alloc_zeros(crate::gemm::batch_part_len(spec, &target, true))?
        } else {
            stream.alloc_zeros(1)?
        };
        let f8b_part = if spec.quant == crate::spec::Quant::Gguf {
            stream.alloc_zeros(crate::gemm::ggml_part_len(spec, &target))?
        } else if spec.quant.is_fp8() || !spec.served_fp8_linears().is_empty() || !spec.served_linears(crate::spec::Quant::Mxfp8).is_empty() {
            stream.alloc_zeros(crate::gemm::batch_part_len(spec, &target, false))?
        } else {
            stream.alloc_zeros(1)?
        };
        let mm_meta = stream.alloc_zeros(2 * (layout.slots + 1))?;
        let mm_table = stream.alloc_zeros(if spec.rope.mrope.is_some() { (layout.slots + 1) * max_ctx * 3 } else { 1 })?;
        let mm_bidi = stream.alloc_zeros(if spec.vision.as_ref().is_some_and(|v| v.config.bidirectional) { (layout.slots + 1) * max_ctx } else { 1 })?;
        let mut rt = Runtime {
            smem,
            linear_tuning,
            pre,
            gdn,
            mixer,
            mixer_launch,
            residual: match (&spec.block_residual, res_head) {
                (Some(r), Some(head)) => Some(ResidualBuffers { stack: stream.alloc_zeros(chunk * r.blocks(spec.layers.count) * d.hidden)?, prefix: stream.alloc_zeros(chunk * d.hidden)?, head }),
                _ => None,
            },
            hyper_head: if spec.hyper.is_some() { std::mem::take(&mut gated_head) } else { GatedWeights::new() },
            latent: match spec.moe.as_ref().filter(|m| m.latent.is_some()) {
                Some(m) => Some(LatentBuffers { latent: stream.alloc_zeros(chunk * m.width(d.hidden))?, latent_planes: Planes::new(&stream, chunk * m.width(d.hidden))? }),
                None => None,
            },
            gated: match spec.gated_residual() {
                Some(h) => Some(GatedBuffers {
                    streams: stream.alloc_zeros(chunk * h.width(d.hidden))?,
                    scratch: h.scratch.iter().map(|(n, w)| Ok((n.clone(), stream.alloc_zeros(chunk * crate::state::dim(spec, w)?)?))).collect::<Result<_>>()?,
                    launch: crate::codegen::gated_kernels(spec, &target)?
                        .into_iter()
                        .map(|k| DescribedLaunch { name: k.name, threads: k.threads, chunk: None, tile: false, split: None, params: k.params })
                        .collect(),
                    head: gated_head,
                    trace: std::sync::Mutex::new(None),
                }),
                None => None,
            },
            prelude: PreludeBuffers::new(&stream, spec, layout.slots + 1, chunk, max_ctx, &target)?,
            windows: SlotState::all(&stream, spec, layout.slots + 1, crate::state::Layers::Attention)?,
            tap: stream.alloc_zeros(spec.hyper.as_ref().map_or(1, |h| (layout.slots + 1) * spec.tap_ring_rows() * h.taps.len() * d.hidden).max(1))?,
            ple: match spec.per_layer() {
                Some(p) => Some(PleBuffers {
                    scratch: p.scratch.iter().map(|(n, w)| Ok((n.clone(), stream.alloc_zeros(chunk * crate::state::dim(spec, w)?)?))).collect::<Result<_>>()?,
                    launch: crate::codegen::per_layer_kernels(spec, &target)?
                        .into_iter()
                        .map(|k| DescribedLaunch { name: k.name, threads: k.threads, chunk: None, tile: false, split: None, params: k.params })
                        .collect(),
                    head: ple_head,
                }),
                None => None,
            },
            inputs: match &spec.inputs {
                Some(p) if role.first => Some(InputBuffers {
                    streams: p.buffers().into_iter().map(|(n, w)| Ok((n, stream.alloc_zeros(chunk * w)?))).collect::<Result<_>>()?,
                    scratch: p.scratch.iter().map(|(n, w)| Ok((n.clone(), stream.alloc_zeros(chunk * crate::state::dim(spec, w)?)?))).collect::<Result<_>>()?,
                    launch: crate::codegen::input_kernels(spec, &target)?
                        .into_iter()
                        .map(|k| DescribedLaunch { name: k.name, threads: k.threads, chunk: None, tile: false, split: None, params: k.params })
                        .collect(),
                    weights: checkpoint.input_weights(spec)?.iter().map(|(n, v)| Ok((n.clone(), stream.clone_htod(v)?))).collect::<Result<_>>()?,
                }),
                _ => None,
            },
            moe: match &spec.moe {
                Some(_) => Some(moe::MoeBuffers::new(
                    &stream,
                    chunk,
                    spec,
                    crate::codegen::moe_mma_enabled(spec, &target),
                    crate::codegen::moe_mma_fp8_enabled(spec, &target),
                    crate::codegen::moe_mma_bf16_enabled(spec, &target),
                )?),
                None => None,
            },
            fp8_act,
            fp4_act,
            f4b_part,
            f8b_part,
            ggb_scratch: stream.alloc_zeros(if matches!(spec.quant, crate::spec::Quant::Gguf | crate::spec::Quant::Affine) { crate::codegen::ggb_scratch_len(spec) } else { 8 })?,
            chunk,
            prefill_limit,
            seq: 0,
            batch,
            slots: layout.slots,
            pages,
            kv_blocks: layout.kv_blocks,
            kv_planes: layout.kv_planes,
            tables: vec![0; (layout.slots + 1) * pages],
            pdl: spec.runtime.pdl && target.pdl,
            sms,
            target,
            use_mma,
            plans: {
                let opts = match tp {
                    Some(_) => crate::compile::Options::ranked(crate::graph::Graph::decoder().shards()?, spec.runtime.fuse, max_ctx),
                    None => crate::compile::Options::planes(max_ctx).with_delta_joins(spec.runtime.delta_joins),
                };
                Plans::compile(spec, use_mma, &target, &opts, role)?
            },
            partial: stream.alloc_zeros(if tp.is_some() { chunk * d.hidden } else { 1 })?,
            head_part: match (&spec.dims.head_rows, tp) {
                (Some(_), Some((n, _, _))) => Some(stream.alloc_zeros(HEAD_PART_ROWS.max(crate::runtime::step::row_capacity(layout.slots) + 1).min(chunk) * crate::tp::vocab_each(d.vocab, n)?)?),
                _ => None,
            },
            comm,
            key_limit: i32::MAX,
            role,
            spec: spec.clone(),
            max_ctx,
            embed,
            norm,
            lm_head,
            layers,
            split_scratch: SplitScratch::new(
                &stream,
                &described,
                (crate::runtime::step::row_capacity(layout.slots) + 1).max(spec.block_drafter().map_or(0, |(m, _)| layout.slots * (m.draft_tokens + 1))),
            )?,
            described,
            scan_launches: Default::default(),
            scan_tile_off: Default::default(),
            scratch: spec.attention.scratch.iter().map(|(n, w)| Ok((n.clone(), stream.alloc_zeros(chunk * crate::state::dim_at(spec, w, max_ctx)?)?))).collect::<Result<_>>()?,
            int_scratch: spec.attention.int_scratch.iter().map(|(n, w)| Ok((n.clone(), stream.alloc_zeros(chunk * crate::state::dim_at(spec, w, max_ctx)?)?))).collect::<Result<_>>()?,
            buf,
            kernels,
            stream,
            cache_hit: loaded.cache_hit,
            jit_key: loaded.key,
            jit_compile_secs: loaded.compile_secs,
            jit_module_secs: loaded.module_secs,
            arch: jit.arch().to_string(),
            device_bytes: 0,
            weight_bytes,
            weight_secs,
            quantized,
            quant_cache,
            bytes_read: read_bytes,
            load_secs: 0.0,
            gemm_tune_secs: 0.0,
            gemm_picks: Vec::new(),
            peak_host_rss_bytes: 0,
            ctx: ctx.clone(),
            baseline_free: free_before,
            mtp: None,
            block: None,
            snap: Default::default(),
            host: crate::hostpool::HostPool::new(ctx.clone()),
            streamer,
            expert_cache: None,
            elastic_kv: None,
            offload_plan,
            storage_plan: None,
            mm_meta,
            mm_table,
            mm_bidi,
            media: (0..=layout.slots).map(|_| None).collect(),
            vision: None,
        };
        if let Some(w) = mtp_weights {
            rt.mtp = Some(mtp::MtpState::new(&rt, w)?);
        }
        let elastic = layout.state_on_demand && layout.kv_blocks > 0 && rt.lends_expert_slots();
        if spec.block_drafter().is_some() && role.whole() {
            rt.block = Some(match tp {
                None => block_device::BlockState::load(&rt, spec, &checkpoint, false, elastic)?,
                Some(_) => {
                    let mut whole = staged_spec(&full, StageRange::whole(&full), None)?.spec;
                    if let (Some(all), Some(own)) = (whole.moe.as_mut(), spec.moe.as_ref()) {
                        all.local = own.local;
                    }
                    block_device::BlockState::load(&rt, &whole, &Checkpoint::for_repo(&whole.repo)?.renamed(&whole.tensors), true, elastic)?
                }
            });
        }
        let block = kv_block_bytes(spec, layout.kv_planes);
        let reserve = if elastic { 0 } else { crate::offload::kv_reserve_bytes(layout.pages(), layout.kv_blocks, block) };
        rt.build_expert_cache(weight_bytes, reserve, elastic, range.start, tp.map(|(_, rank, fabric)| (rank, fabric)))?;
        if use_mma && tp.is_none() && role.whole() && rt.streamer.is_none() && spec.runtime.gemm_select == crate::spec::GemmSelect::Measured {
            let started = Instant::now();
            rt.fill_tune_inputs()?;
            let picks = rt.tune_gemms()?;
            if !picks.is_empty() {
                rt.plans = Plans::compile(spec, use_mma, &target, &crate::compile::Options::planes(max_ctx).with_delta_joins(spec.runtime.delta_joins), role)?;
            }
            let measured = picks.iter().filter(|p| !p.cached).count();
            rt.gemm_tune_secs = started.elapsed().as_secs_f64();
            tracing::info!(spec = %spec.name, picks = picks.len(), measured, secs = rt.gemm_tune_secs, "gemm selection");
            rt.gemm_picks = picks;
        }
        let hosts_vision = role.first && tp.is_none_or(|(_, rank, _)| rank == 0);
        if let Some(v) = spec.vision.as_ref().filter(|_| hosts_vision)
            && crate::vision_encoder::has_tower(&checkpoint, &v.config)
        {
            let opts = spec.runtime.vision;
            let stream = rt.ctx.new_stream()?;
            let enc = crate::vision_encoder::VisionEncoder::load_with(&rt.ctx, &stream, &jit, &checkpoint, &v.config, opts.precision)?;
            rt.vision = Some(Arc::new(
                crate::media_encode::MediaEncoder::with_tiles(Box::new(enc), v.tokens.clone(), v.config.spatial_merge_size, if v.config.tile_grid() { v.config.tokens_per_tile() } else { 0 }, opts)
                    .with_deepstack_levels(v.config.deepstack_visual_indexes.len())
                    .with_padded_ratio(if v.config.padded() { v.config.downsample_ratio.unwrap_or(0) } else { 0 }),
            ));
            checkpoint.release();
        }
        rt.stream.synchronize()?;
        crate::progress::report(crate::progress::Stage::KvCache, 0, 1);
        let kv_blocks = match layout.kv_blocks {
            0 => {
                let free = ctx.mem_get_info().map(|(f, _)| f).unwrap_or(0);
                let spare = kv_spare_bytes(free, layout.kv_headroom, spec.runtime.offload.vram_budget, free_before.saturating_sub(free));
                ensure!(spare >= 2 * block_elems * 4, "no device memory left for the KV cache ({free} bytes free)");
                spare / (block_elems.max(1) * 4)
            }
            n => n,
        };
        let block_bytes: Vec<usize> = crate::state::positional(spec).map(|s| s.block_bytes(spec, layout.kv_planes)).collect();
        if elastic {
            let kv = ElasticKv::new(&ctx, block_bytes, kv_blocks + 1)?;
            rt.buf.caches = kv.slices(&rt.stream, kv_blocks + 1);
            rt.elastic_kv = Some(kv);
            rt.map_kv(&[0, kv_blocks as u32])?;
        } else {
            rt.buf.caches = crate::state::positional(spec)
                .zip(block_bytes)
                .map(|(s, per_block)| {
                    let bytes = ((kv_blocks + 1) * per_block / 2).max(1);
                    rt.stream
                        .alloc_zeros(bytes)
                        .inspect_err(|_| crate::offload::log_alloc_failure(crate::offload::AllocKind::KvPool, bytes as u64, rt.host.used() as u64))
                        .with_context(|| format!("KV cache {}", s.name))
                })
                .collect::<Result<_>>()?;
        }
        if rt.buf.caches.is_empty() {
            rt.buf.caches.push(rt.stream.alloc_zeros(1)?);
        }
        rt.kv_blocks = kv_blocks;
        let pad_row = layout.slots * pages;
        rt.tables[pad_row] = kv_blocks as i32;
        rt.stream.memcpy_htod(&[kv_blocks as i32], &mut rt.buf.block_table.slice_mut(pad_row..pad_row + 1))?;
        for slot in 0..if elastic { 0 } else { layout.slots.min(kv_blocks / pages.max(1)) } {
            let blocks: Vec<u32> = (0..pages as u32).map(|p| (slot * pages) as u32 + p).collect();
            rt.set_block_table(slot, &blocks)?;
        }
        rt.acquire_state(layout.slots)?;
        if !layout.state_on_demand {
            for slot in 0..layout.slots {
                rt.acquire_state(slot)?;
            }
        }
        rt.stream.synchronize()?;
        crate::progress::report(crate::progress::Stage::KvCache, 1, 1);
        if role.whole() && tp.is_none() {
            let structure = if checkpoint.is_safetensors() { crate::structure::Structure::read(&checkpoint.files).ok() } else { None };
            rt.storage_plan = Some(crate::storage::plan_report(&crate::storage::EnginePlanInput {
                spec,
                structure: structure.as_ref(),
                ctx: max_ctx,
                seqs: layout.slots,
                prefill_chunk: layout.prefill_chunk,
                vram_free: free_before as u64,
                vram_budget: spec.runtime.offload.vram_budget,
                host_budget: spec.runtime.offload.host_budget,
                table_dir: spec.runtime.offload.table_dir.as_deref(),
                checkpoint_dir: checkpoint.files.first().and_then(|f| f.parent()).and_then(|p| p.to_str()),
            }));
        }
        let free_after = ctx.mem_get_info().map(|(free, _)| free).unwrap_or(0);
        rt.device_bytes = free_before.saturating_sub(free_after) as u64;
        rt.load_secs = load_started.elapsed().as_secs_f64();
        rt.peak_host_rss_bytes = peak_rss_bytes().unwrap_or(0);
        if let Some(f) = crate::weights::host_footprint() {
            tracing::info!(anonymous_bytes = f.anonymous, file_bytes = f.file, shared_bytes = f.shared, "host footprint after stage load");
        }
        tracing::info!(
            spec = %rt.spec.name,
            jit_key = %rt.jit_key,
            jit_cache_hit = rt.cache_hit,
            jit_secs = jit_secs,
            jit_compile_secs = rt.jit_compile_secs,
            jit_module_secs = rt.jit_module_secs,
            arch = %rt.arch,
            shards = checkpoint.files.len(),
            weights_direct,
            weight_bytes = rt.weight_bytes,
            weight_secs = rt.weight_secs,
            peak_host_rss_bytes = rt.peak_host_rss_bytes,
            vram_before_bytes = free_before,
            vram_after_bytes = free_after,
            device_bytes = rt.device_bytes,
            load_secs = rt.load_secs,
            quantize = ?rt.spec.runtime.quantize,
            quantize_secs = rt.quantized.secs,
            quantize_tensors = rt.quantized.tensors,
            quantize_bf16_bytes = rt.quantized.bf16_bytes,
            quantize_cache = ?rt.quant_cache.as_ref().map(|c| (c.dir.display().to_string(), c.bytes, if c.hit { "read" } else { "written" })),
            bytes_read = rt.bytes_read,
            "runtime loaded"
        );
        Ok(rt)
    }

    fn launcher<'a>(&'a self, f: &'a CudaFunction) -> crate::launch::Launch<'a> {
        crate::launch::Launch::new(&self.stream, f, self.pdl, self.sms * 8)
    }

    pub fn set_scan_tile(&self, on: bool) {
        self.scan_tile_off.store(!on, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn scan_launches(&self) -> [usize; 3] {
        self.scan_launches.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    }

    pub fn split_launches(&self) -> usize {
        self.split_scratch.launches.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn module_kernel(&self, name: &str) -> Result<&CudaFunction> {
        self.kernels.get(name).with_context(|| format!("kernel {name} is not in the module"))
    }

    fn kernel(&self, name: &str) -> &CudaFunction {
        self.kernels.get(name).unwrap_or_else(|| panic!("kernel {name} is not in the module"))
    }

    fn slot_table(&self, slot: usize) -> CudaView<'_, i32> {
        self.buf.block_table.slice(slot * self.pages..(slot + 1) * self.pages)
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    pub fn attention_weight_bytes(&self) -> u64 {
        self.layers.iter().map(|l| if let DeviceMixer::Attention(a) = &l.mixer { a.weight_bytes() } else { 0 }).sum()
    }

    pub fn layer_bytes(&self) -> Vec<u64> {
        self.layers.iter().map(DeviceLayer::bytes).collect()
    }

    pub fn requantize_layer(&mut self, layer: usize, quant: crate::spec::LayerQuant) -> Result<u64> {
        ensure!(layer < self.layers.len(), "layer {layer} is outside the {} loaded layers", self.layers.len());
        ensure!(self.streamer.is_none() && self.expert_cache.is_none() && self.comm.is_none(), "requantising a layer needs every layer resident on one device");
        ensure!(!self.spec.quant_plan.layers.is_empty(), "requantising a layer needs a runtime loaded with a per layer quant plan");
        let mut spec = self.spec.clone();
        spec.quant_plan.layers[layer] = quant;
        ensure!(
            quant.format == crate::spec::Quant::Bf16 || spec.quant_plan.kernels.contains(&quant.format),
            "the runtime has no {:?} kernels; load it with that format in quant_plan.kernels",
            quant.format
        );
        let ck = Checkpoint::for_repo(&spec.repo)?.renamed(&spec.tensors).with_stacked(&spec)?;
        let store = moe::experts::ExpertStore::new(self.ctx.clone(), u64::MAX, self.spec.runtime.offload.spill_dir(), 0, 0);
        let global = self.layers[layer].global;
        self.stream.synchronize()?;
        let fresh = upload_layer(&self.stream, &ck, &spec, &store, layer, global)?;
        self.stream.synchronize()?;
        let bytes = fresh.bytes();
        self.weight_bytes = self.weight_bytes - self.layers[layer].bytes() + bytes;
        self.layers[layer] = fresh;
        self.plans = exec::Plans::compile(&spec, self.use_mma, &self.target, &crate::compile::Options::planes(self.max_ctx).with_delta_joins(spec.runtime.delta_joins), self.role)?;
        self.spec = spec;
        Ok(bytes)
    }

    pub fn row_cache_stats(&self) -> Option<crate::rowcache::RowCacheStats> {
        self.layers.iter().flat_map(|l| l.prelude_host.iter()).map(|h| h.rows.stats()).reduce(|a, b| a.plus(&b))
    }

    pub fn layer_picks(&self) -> Vec<(u64, u64)> {
        self.expert_cache.as_ref().map(|c| c.layer_picks()).unwrap_or_default()
    }

    pub fn expert_entry_bytes(&self) -> u64 {
        self.layers.iter().find_map(|l| l.moe.as_ref().and_then(|x| x.host.as_ref())).map_or(0, |h| h.slot_bytes())
    }

    pub fn offload_stats(&self) -> Option<crate::offload::OffloadStats> {
        let s = self.streamer.as_ref().map(|s| s.stats());
        let e = self.expert_cache.as_ref().map(|c| c.stats());
        match (s, e) {
            (Some(a), Some(b)) => Some(a.plus(&b)),
            (a, b) => a.or(b),
        }
    }

    pub fn expert_slots(&self) -> usize {
        self.expert_cache.as_ref().map_or(0, |c| c.slots)
    }

    pub fn expert_table_launches(&self) -> u64 {
        self.expert_cache.as_ref().map_or(0, |c| c.table_launches())
    }

    pub fn evict_expert(&self, layer: usize, expert: usize) -> bool {
        self.expert_cache.as_ref().is_some_and(|c| c.evict(layer, expert))
    }

    pub fn promote_expert(&self, layer: usize, expert: usize) -> Result<()> {
        let cache = self.expert_cache.as_ref().context("no expert cache is active")?;
        let host = self.layers[layer].moe.as_ref().and_then(|m| m.host.as_ref()).context("layer has no cached experts")?;
        let bias = self.layer_bias(layer).context("layer has no cached experts")?;
        cache.promote(&self.stream, layer, host, expert, bias)
    }

    pub fn expert_gathers_ahead(&self) -> (usize, usize) {
        (self.expert_cache.as_ref().map_or(0, |c| c.furthest_gather()), moe::experts::GATHERS_AHEAD)
    }

    pub fn stall_expert_promotions(&self, ms: u64) {
        if let Some(c) = &self.expert_cache {
            c.stall_promotions(ms);
        }
    }

    pub fn expert_hotlist(&self) -> Option<crate::offload::ExpertHotlist> {
        self.expert_cache.as_ref().map(|c| c.hotlist())
    }

    pub fn save_expert_hotlist(&self, path: &std::path::Path) -> Result<()> {
        let h = self.expert_hotlist().context("no expert cache is active")?;
        h.save(path)
    }

    pub fn kv_mapped_bytes(&self) -> Option<usize> {
        self.elastic_kv.as_ref().map(|kv| kv.mapped_bytes())
    }

    pub fn usable_expert_slots(&self) -> usize {
        self.expert_cache.as_ref().map_or(0, |c| c.usable_slots())
    }

    fn lends_expert_slots(&self) -> bool {
        let off = &self.spec.runtime.offload;
        let mut hosts = self.layers.iter().filter_map(|l| l.moe.as_ref().and_then(|x| x.host.as_ref())).peekable();
        let cached = expert_cache_mode(&self.spec) && hosts.peek().is_some();
        let policy = crate::offload::effective_policy(off.policy, hosts.all(|h| h.is_pinned()));
        cached && policy != crate::offload::Policy::Score
    }

    fn map_kv(&mut self, blocks: &[u32]) -> Result<()> {
        let Some(kv) = &mut self.elastic_kv else { return Ok(()) };
        let missing = kv.missing(blocks);
        if missing.is_empty() {
            return Ok(());
        }
        let cache = self.expert_cache.as_ref();
        kv.map(&self.stream, &missing, |bytes| cache.map_or(Ok(Vec::new()), |c| c.lend(&self.stream, bytes)))?;
        tracing::debug!(kv_mapped_bytes = kv.mapped_bytes(), expert_slots = cache.map_or(0, |c| c.usable_slots()), "kv pool grew");
        Ok(())
    }

    fn build_expert_cache(&mut self, weight_bytes: u64, kv_reserve: u64, lends: bool, first_layer: usize, ranks: Option<(usize, &crate::allreduce::Fabric)>) -> Result<()> {
        let Some(m) = self.spec.moe.as_ref().filter(|_| expert_cache_mode(&self.spec)) else { return Ok(()) };
        let Some(like) = self.layers.iter().find_map(|l| l.moe.as_ref().and_then(|x| x.host.as_ref())) else { return Ok(()) };
        if let Some(i) = self.layers.iter().position(|l| l.moe.as_ref().and_then(|x| x.host.as_ref()).is_some_and(|h| !h.same_slots(like))) {
            anyhow::bail!("layer {i} stores its experts at a different size than the first cached layer, so they cannot share expert cache slots");
        }
        let off = &self.spec.runtime.offload;
        let (local, shared, top_k) = (m.local_experts(), m.shared_slots(), m.top_k());
        let entry = like.slot_bytes();
        let free = self.ctx.mem_get_info().map(|(f, _)| f as u64).unwrap_or(u64::MAX);
        let cached_layers = self.layers.iter().filter(|l| l.moe.as_ref().is_some_and(|x| x.host.is_some())).count().max(1);
        let resident = crate::offload::device_in_use(self.baseline_free as u64, free, weight_bytes) + (shared * cached_layers) as u64 * like.shared_bytes();
        let slots = crate::offload::expert_cache_slots(&crate::offload::SlotSizing {
            explicit: off.expert_slots,
            vram_budget: off.vram_budget,
            resident,
            staging: self.staging_bytes(),
            kv_reserve,
            entry,
            local,
            cached_layers,
            top_k,
            device_free: free,
        });
        tracing::info!(
            slots,
            entry_bytes = entry,
            resident,
            staging = self.staging_bytes(),
            kv_reserve,
            free,
            baseline_free = self.baseline_free,
            vram_budget = off.vram_budget,
            top_k,
            local,
            cached_layers,
            "expert cache sized"
        );
        let pinned = self.layers.iter().filter_map(|l| l.moe.as_ref().and_then(|x| x.host.as_ref())).all(|h| h.is_pinned());
        let policy = crate::offload::effective_policy(off.policy, pinned);
        if policy != off.policy {
            tracing::info!(configured = ?off.policy, using = ?policy, "expert pages are not all pinned in host memory, so the score policy cannot promote them; using lru");
        }
        let off = &crate::offload::OffloadSettings { policy, ..off.clone() };
        let first = m.first_expert();
        let mine = |h: crate::offload::ExpertHotlist| h.part(first_layer..first_layer + self.layers.len(), first..first + local);
        let prior = match off.hotlist.as_deref().map(std::path::Path::new) {
            Some(p) if p.as_os_str().is_empty() => None,
            Some(p) if p.exists() => Some(mine(crate::offload::ExpertHotlist::load(p)?).with_context(|| p.display().to_string())?),
            Some(p) => {
                tracing::warn!(hotlist = %p.display(), "expert hotlist file not found, the expert cache starts empty");
                None
            }
            None => crate::offload::ExpertHotlist::shipped(&self.spec.name, m.experts)
                .and_then(|h| mine(h).inspect_err(|e| tracing::warn!(model = %self.spec.name, "the shipped expert hotlist does not fit: {e:#}")).ok()),
        };
        let floor = top_k.min(local);
        let explicit = off.expert_slots > 0;
        let (mut cache, slots) = crate::offload::alloc_shrinking(slots, if explicit { slots } else { floor }, |n| {
            moe::experts::ExpertCache::new(
                &self.stream,
                like,
                self.layers.len(),
                cached_layers,
                n,
                local,
                shared,
                off,
                top_k,
                prior.clone(),
                m.expert_bias.then_some((m.expert_intermediate, self.spec.dims.hidden)),
                lends,
            )
            .inspect_err(|_| crate::offload::log_alloc_failure(crate::offload::AllocKind::DeviceCache, n as u64 * entry, self.host.used() as u64))
        })?;
        tracing::info!(slots, "expert cache allocated");
        let hosts = self.cached_hosts();
        let room = crate::offload::pinned_limit(0, crate::offload::ram_available(), self.spec.runtime.loader.host_budget_bytes());
        let room = match ranks {
            Some((rank, fabric)) => fabric.share_host_room(rank, room)?,
            None => room,
        };
        cache.keep_evicted(&hosts, off.host_budget, room);
        cache.warm(&self.stream, &hosts, top_k)?;
        self.expert_cache = Some(cache);
        self.stream.synchronize()?;
        Ok(())
    }

    pub fn offload_plan(&self) -> Option<&crate::offload::OffloadPlan> {
        self.offload_plan.as_ref()
    }

    pub fn storage_plan(&self) -> Option<&crate::storage::PlanReport> {
        self.storage_plan.as_ref()
    }

    pub fn storage_measured(&self) -> Vec<crate::storage::Measured> {
        use crate::storage::{Dataset, Measured, Tier};
        let mut out = Vec::new();
        if let Some(c) = &self.expert_cache {
            let entry = self.expert_entry_bytes();
            let s = c.stats();
            out.push(Measured {
                dataset: Dataset::Experts,
                tier: Tier::Vram(0),
                resident_bytes: c.slots as u64 * entry,
                hit_ratio: Some(s.hit_ratio()),
                moved_bytes: Some(s.host_to_vram_bytes + s.nvme_read_bytes),
            });
        }
        let kv = self.kv_blocks as u64 * kv_block_bytes(&self.spec, self.kv_planes) as u64;
        if kv > 0 {
            out.push(Measured { dataset: Dataset::KvFull, tier: Tier::Vram(0), resident_bytes: kv, hit_ratio: None, moved_bytes: None });
        }
        let tables: Vec<&HostRuntime> = self.layers.iter().flat_map(|l| l.prelude_host.iter()).collect();
        if !tables.is_empty() {
            let resident: u64 = tables.iter().map(|h| h.rows.capacity_rows() as u64 * h.table.row_bytes as u64).sum();
            let stats = tables.iter().map(|h| h.rows.stats()).reduce(|a, b| a.plus(&b)).unwrap_or_default();
            out.push(Measured { dataset: Dataset::Engram, tier: Tier::HostPinned, resident_bytes: resident, hit_ratio: Some(stats.ratio()), moved_bytes: Some(stats.read_bytes) });
        }
        out
    }

    pub fn streamed_layers(&self) -> usize {
        self.streamer.as_ref().map_or(0, |s| s.streamed_layers())
    }

    pub fn staging_bytes(&self) -> u64 {
        self.streamer.as_ref().map_or(0, |s| s.slot_bytes())
    }

    fn enter_layer(&self, layer: usize) -> Result<()> {
        match &self.streamer {
            Some(s) => s.enter(layer, &self.stream),
            None => Ok(()),
        }
    }

    fn leave_layer(&self, layer: usize) -> Result<()> {
        if let Some(s) = &self.streamer {
            s.leave(layer, &self.stream)?;
        }
        crate::progress::beat();
        Ok(())
    }

    pub fn kv_blocks(&self) -> usize {
        self.kv_blocks
    }

    pub fn host_pool(&self) -> &crate::hostpool::HostPool {
        &self.host
    }

    pub fn kv_planes(&self) -> usize {
        self.kv_planes
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn set_block_table(&mut self, slot: usize, blocks: &[u32]) -> Result<()> {
        ensure!(slot < self.slots, "slot {slot} out of {}", self.slots);
        ensure!(blocks.len() <= self.pages, "{} blocks for a table of {}", blocks.len(), self.pages);
        ensure!(blocks.iter().all(|&b| (b as usize) < self.kv_blocks), "block outside the pool");
        self.map_kv(blocks)?;
        let row = &mut self.tables[slot * self.pages..(slot + 1) * self.pages];
        let old = row[..blocks.len()].to_vec();
        for (dst, &b) in row.iter_mut().zip(blocks) {
            *dst = b as i32;
        }
        let changed = old.iter().zip(blocks).position(|(&o, &b)| o != b as i32);
        let Some(from) = changed else { return Ok(()) };
        let at = slot * self.pages + from;
        let host = self.tables[at..slot * self.pages + blocks.len()].to_vec();
        self.stream.memcpy_htod(&host, &mut self.buf.block_table.slice_mut(at..at + host.len()))?;
        Ok(())
    }

    fn step(&self) -> Result<()> {
        self.step_traced(None)
    }

    fn trace_layer(&self, trace: Option<&CudaSlice<f32>>, layer: usize, tokens: usize) -> Result<()> {
        if let Some(hb) = &self.gated
            && let Some(t) = hb.trace.lock().unwrap().as_ref()
        {
            let n = tokens * hb.streams.len() / self.chunk;
            let dst = t.streams.slice(layer * n..(layer + 1) * n);
            self.copy_rows(&hb.streams.slice(..n), &dst, n)?;
        }
        let Some(trace) = trace else { return Ok(()) };
        if let Some(h) = &self.spec.hyper {
            let n = tokens * h.streams * self.spec.dims.hidden;
            return self.copy_rows(&self.pre.streams.slice(..n), &trace.slice(layer * n..(layer + 1) * n), n);
        }
        let n = tokens * self.spec.dims.hidden;
        let src = if tokens == 1 { self.buf.x.slice(..n) } else { self.pre.x.slice(..n) };
        let dst = trace.slice(layer * n..(layer + 1) * n);
        self.copy_rows(&src, &dst, n)
    }

    fn copy_rows(&self, src: &CudaView<f32>, dst: &CudaView<f32>, n: usize) -> Result<()> {
        let mut b = self.launcher(self.kernel("copy_rows"));
        let count = n as i32;
        b.arg(src).arg(dst).arg(&count);
        unsafe { b.launch(cfg(grid(n, 256).min(1024), 256)) }?;
        Ok(())
    }

    fn step_traced(&self, trace: Option<&CudaSlice<f32>>) -> Result<()> {
        ensure!(self.head_part.is_none(), "a vocabulary sharded rank decodes through the plan, not the single stream step");
        ensure!(
            self.spec.mixer.is_none() && self.spec.hyper.is_none() && self.spec.gated_residual().is_none() && !self.spec.layers.split && self.spec.mlp.mapped.is_none(),
            "mixers, hyper-connections, gated residuals, mlp-only layers and non-gated mlps run on the batched decode path (generate_batch and the scheduler), not the single stream step"
        );
        if !self.spec.attention.node.is_empty() || !self.spec.requanted_linears().is_empty() {
            ensure!(self.use_mma, "described attention and requantised projections need the tensor core path");
            let run = exec::Run { n: 1, tokens: &self.buf.token, logits: &self.buf.logits, rows: 0..1, bb: None, start: None, qlen: 1, windows: None, mtp: None };
            return crate::executor::run_plan(self, &self.plans.prefill, &run, &mut |i| {
                let Some(trace) = trace else { return Ok(()) };
                let n = self.spec.dims.hidden;
                self.copy_rows(&self.pre.x.slice(..n), &trace.slice(i * n..(i + 1) * n), n)
            });
        }
        let plan = self.plans.single.as_ref().map_err(|e| anyhow::anyhow!("the single stream step has no plan: {e}"))?;
        crate::executor::run_plan(self, plan, &single::Single, &mut |i| self.trace_layer(trace, i, 1))
    }

    fn gemm(&self, name: &str, w: &DeviceMatrix, bias: Option<&CudaSlice<f32>>, x: &CudaView<f32>, out: &CudaSlice<f32>, rows: usize, tokens: usize) -> Result<()> {
        let mut b = self.launcher(self.kernel(name));
        w.args(&mut b, &self.buf.dummy);
        let n = tokens as i32;
        b.arg(bias.unwrap_or(&self.buf.dummy)).arg(x).arg(out).arg(&n);
        let config = LaunchConfig { grid_dim: (grid(rows, GEMM_TILE), grid(tokens, GEMM_TILE), 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn tc(&self, name: &str, w: &DeviceMatrix, bias: Option<&CudaSlice<f32>>, x: (CudaView<u16>, CudaView<u16>), out: GemmOut, rows: usize, tokens: usize) -> Result<()> {
        let choice = crate::codegen::select_act(&self.spec, &self.target, name, tokens, w.kind(), !matches!(w, DeviceMatrix::Fp4 { act: false, .. }))?;
        self.tc_choice(&choice, w, bias, x, out, rows, tokens)
    }

    #[allow(clippy::too_many_arguments)]
    fn tc_choice(
        &self,
        choice: &crate::codegen::KernelChoice,
        w: &DeviceMatrix,
        bias: Option<&CudaSlice<f32>>,
        x: (CudaView<u16>, CudaView<u16>),
        out: GemmOut,
        rows: usize,
        tokens: usize,
    ) -> Result<()> {
        use crate::codegen::GemmPath;
        match (choice.path, &self.fp8_act, &self.fp4_act) {
            (GemmPath::F8a, Some(fa), _) => return self.tc_fp8(fa, choice, w, bias, x, out, rows, tokens),
            (GemmPath::F4a, _, Some(fa)) => return self.tc_fp4(fa, choice, w, x, out, rows, tokens),
            (GemmPath::F8b, _, _) => return self.tc_f8b(choice, w, bias, x, out, rows, tokens),
            (GemmPath::F4b, _, _) => return self.tc_f4b(choice, w, x, out, rows, tokens),
            (GemmPath::F4s, _, Some(fa)) => {
                self.quant_fp4(fa, choice, w, x, rows, tokens)?;
                return self.tc_swap(choice, w, None, (&fa.q, SwapScales::Fp4(&fa.scales)), out, rows, tokens);
            }
            (GemmPath::F8s, Some(fa), _) => {
                self.quant_fp8(fa, choice, w, x, rows, tokens)?;
                return self.tc_swap(choice, w, bias, (&fa.q, SwapScales::Fp8(&fa.scale)), out, rows, tokens);
            }
            (GemmPath::Rows, _, _) => return self.tc_rows(choice, w, x, out, rows, tokens),
            (GemmPath::Ggr, _, _) => return self.tc_ggr(choice, w, bias, x, out, rows, tokens),
            (GemmPath::Ggv, _, _) => return self.tc_ggv(choice, w, bias, x, out, rows),
            (GemmPath::Ggb, _, _) => return self.tc_ggb(choice, w, bias, x, out, rows, tokens),
            (GemmPath::Affb, _, _) => return self.tc_affb(choice, w, bias, x, out, rows, tokens),
            _ => {}
        }
        let (kernel, tile) = (choice.name.as_str(), choice.tile);
        let mut b = self.launcher(self.kernel(kernel));
        w.args(&mut b, &self.buf.dummy);
        b.arg(bias.unwrap_or(&self.buf.dummy)).arg(&x.0).arg(&x.1);
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        let n = tokens as i32;
        b.arg(&n);
        let config = LaunchConfig { grid_dim: (grid(rows, tile.bn), grid(tokens, tile.bm), 1), block_dim: (tile.threads(), 1, 1), shared_mem_bytes: self.smem[kernel] };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn tc_rows(&self, choice: &crate::codegen::KernelChoice, w: &DeviceMatrix, x: (CudaView<u16>, CudaView<u16>), out: GemmOut, rows: usize, tokens: usize) -> Result<()> {
        let GemmOut::F32(o) = out else { unreachable!("tc_rows writes f32") };
        let n = tokens as i32;
        let mut b = self.launcher(self.kernel(&choice.name));
        w.args(&mut b, &self.buf.dummy);
        b.arg(&self.buf.dummy).arg(&x.0).arg(&x.1).arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16).arg(&n);
        unsafe { b.launch(LaunchConfig { grid_dim: (rows as u32, tokens.div_ceil(crate::codegen::ROWS_MAX_TOKENS) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn tc_ggb(
        &self,
        choice: &crate::codegen::KernelChoice,
        w: &DeviceMatrix,
        bias: Option<&CudaSlice<f32>>,
        x: (CudaView<u16>, CudaView<u16>),
        out: GemmOut,
        rows: usize,
        tokens: usize,
    ) -> Result<()> {
        let DeviceMatrix::Ggml { data, table } = w else { unreachable!("tc_ggb takes GGUF weights") };
        let cols = self.ggb_cols(choice.name.as_str());
        let chunks = rows * cols / 8;
        let (r, c) = (rows as i32, cols as i32);
        let mut b = self.launcher(self.kernel("gg_dequant_bf16"));
        b.arg(data).arg(table).arg(&self.ggb_scratch).arg(&r).arg(&c);
        unsafe { b.launch(cfg(grid(chunks, 256), 256)) }?;
        let tile = choice.tile;
        let kernel = choice.name.as_str();
        let mut b = self.launcher(self.kernel(kernel));
        b.arg(&self.ggb_scratch).arg(&self.buf.dummy);
        b.arg(bias.unwrap_or(&self.buf.dummy)).arg(&x.0).arg(&x.1);
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        let n = tokens as i32;
        b.arg(&n);
        let config = LaunchConfig { grid_dim: (grid(tokens, tile.bm), grid(rows, tile.bn), 1), block_dim: (tile.threads(), 1, 1), shared_mem_bytes: self.smem[kernel] };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn tc_affb(
        &self,
        choice: &crate::codegen::KernelChoice,
        w: &DeviceMatrix,
        bias: Option<&CudaSlice<f32>>,
        x: (CudaView<u16>, CudaView<u16>),
        out: GemmOut,
        rows: usize,
        tokens: usize,
    ) -> Result<()> {
        let DeviceMatrix::Affine { words, params, affine, cols } = w else { unreachable!("tc_affb takes affine weights") };
        let (r, c, bits, group, has_bias, awq) = (rows as i32, *cols as i32, affine.bits as i32, affine.group as i32, affine.bias.is_some() as i32, (affine.order == kir::dequant::Pack::Awq) as i32);
        let mut b = self.launcher(self.kernel("affine_dequant_bf16"));
        b.arg(words).arg(params).arg(&self.ggb_scratch).arg(&r).arg(&c).arg(&bits).arg(&group).arg(&has_bias).arg(&awq);
        unsafe { b.launch(cfg(grid(rows * cols, 256), 256)) }?;
        let tile = choice.tile;
        let kernel = choice.name.as_str();
        let mut b = self.launcher(self.kernel(kernel));
        b.arg(&self.ggb_scratch).arg(&self.buf.dummy);
        b.arg(bias.unwrap_or(&self.buf.dummy)).arg(&x.0).arg(&x.1);
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        let n = tokens as i32;
        b.arg(&n);
        let config = LaunchConfig { grid_dim: (grid(rows, tile.bn), grid(tokens, tile.bm), 1), block_dim: (tile.threads(), 1, 1), shared_mem_bytes: self.smem[kernel] };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn tc_ggv(&self, choice: &crate::codegen::KernelChoice, w: &DeviceMatrix, bias: Option<&CudaSlice<f32>>, x: (CudaView<u16>, CudaView<u16>), out: GemmOut, rows: usize) -> Result<()> {
        let DeviceMatrix::Ggml { data, table } = w else { unreachable!("tc_ggv takes GGUF weights") };
        let mut b = self.launcher(self.kernel(&choice.name));
        b.arg(data).arg(table);
        b.arg(bias.unwrap_or(&self.buf.dummy)).arg(&x.0).arg(&x.1);
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        b.arg(&self.f8b_part).arg(&0i32).arg(&0i32);
        let per_block = crate::codegen::GGML_GEMV_THREADS as usize / 32 * crate::gemm::ggml_gemv_rows(rows);
        let blocks = grid(rows, per_block).min(self.sms * GEMV_BLOCKS_PER_SM);
        unsafe { b.launch(cfg(blocks, crate::codegen::GGML_GEMV_THREADS)) }?;
        Ok(())
    }

    fn tc_ggr(
        &self,
        choice: &crate::codegen::KernelChoice,
        w: &DeviceMatrix,
        bias: Option<&CudaSlice<f32>>,
        x: (CudaView<u16>, CudaView<u16>),
        out: GemmOut,
        rows: usize,
        tokens: usize,
    ) -> Result<()> {
        use crate::codegen::{BATCH_REDUCE_BLOCK as GGR_REDUCE_BLOCK, BatchShape};
        let DeviceMatrix::Ggml { data, table } = w else { unreachable!("tc_ggr takes GGUF weights") };
        let linear = choice.name.split("_ggr").next().expect("a ggr kernel");
        let cols = crate::codegen::linear_dims(&self.spec, linear).1;
        let shape = BatchShape::for_ggml(tokens);
        let splits = shape.ggml_splits(&self.target, rows, cols);
        let (n, s) = (tokens as i32, splits as i32);
        let mut b = self.launcher(self.kernel(&choice.name));
        b.arg(data).arg(table);
        b.arg(bias.unwrap_or(&self.buf.dummy)).arg(&x.0).arg(&x.1);
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        b.arg(&self.f8b_part).arg(&n).arg(&s);
        let config = LaunchConfig { grid_dim: (grid(rows, shape.rows()), splits as u32, 1), block_dim: (shape.threads(), 1, 1), shared_mem_bytes: shape.smem() };
        unsafe { b.launch(config) }?;
        if splits == 1 {
            return Ok(());
        }
        let reduce = choice.reduce.as_deref().expect("ggr has a reduce kernel");
        let mut b = self.launcher(self.kernel(reduce));
        b.arg(&self.f8b_part).arg(bias.unwrap_or(&self.buf.dummy));
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        let outs = match out {
            GemmOut::Planes(_) => tokens * self.spec.gate_up_out(rows),
            GemmOut::F32(_) => tokens * rows,
        };
        b.arg(&n).arg(&s);
        unsafe { b.launch(cfg(grid(outs, GGR_REDUCE_BLOCK), GGR_REDUCE_BLOCK as u32)) }?;
        Ok(())
    }

    fn ggb_cols(&self, kernel: &str) -> usize {
        let linear = crate::codegen::GGB_LINEARS.iter().find(|l| kernel.starts_with(&format!("{l}_ggb"))).expect("a ggb kernel");
        crate::codegen::linear_dims(&self.spec, linear).1
    }

    #[allow(clippy::too_many_arguments)]
    fn tc_f8b(
        &self,
        choice: &crate::codegen::KernelChoice,
        w: &DeviceMatrix,
        bias: Option<&CudaSlice<f32>>,
        x: (CudaView<u16>, CudaView<u16>),
        out: GemmOut,
        rows: usize,
        tokens: usize,
    ) -> Result<()> {
        use crate::codegen::{BATCH_REDUCE_BLOCK as F8B_REDUCE_BLOCK, BatchShape};
        let (DeviceMatrix::Fp8 { values, .. } | DeviceMatrix::Mxfp8 { codes: values, .. }) = w else { unreachable!("tc_f8b takes FP8 weights") };
        let width = values.len() / rows;
        let shape = choice.kernel.as_ref().and_then(|k| k.batch_shape()).unwrap_or(BatchShape::for_tokens(tokens));
        let splits = shape.splits(&self.target, rows, width);
        let (n, s) = (tokens as i32, splits as i32);
        let mut b = self.launcher(self.kernel(&choice.name));
        w.args(&mut b, &self.buf.dummy);
        b.arg(bias.unwrap_or(&self.buf.dummy)).arg(&x.0).arg(&x.1);
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        b.arg(&self.f8b_part).arg(&n).arg(&s);
        let config = LaunchConfig { grid_dim: (grid(rows, shape.rows()), splits as u32, 1), block_dim: (shape.threads(), 1, 1), shared_mem_bytes: shape.smem() };
        unsafe { b.launch(config) }?;
        if splits == 1 {
            return Ok(());
        }
        let reduce = choice.reduce.as_deref().expect("f8b has a reduce kernel");
        let mut b = self.launcher(self.kernel(reduce));
        b.arg(&self.f8b_part).arg(bias.unwrap_or(&self.buf.dummy));
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        let outs = match out {
            GemmOut::Planes(_) => tokens * self.spec.gate_up_out(rows),
            GemmOut::F32(_) => tokens * rows,
        };
        b.arg(&n).arg(&s);
        unsafe { b.launch(cfg(grid(outs, F8B_REDUCE_BLOCK), F8B_REDUCE_BLOCK as u32)) }?;
        Ok(())
    }

    fn tc_f4b(&self, choice: &crate::codegen::KernelChoice, w: &DeviceMatrix, x: (CudaView<u16>, CudaView<u16>), out: GemmOut, rows: usize, tokens: usize) -> Result<()> {
        use crate::codegen::{BATCH_REDUCE_BLOCK as F4B_REDUCE_BLOCK, BatchShape};
        let DeviceMatrix::Fp4 { packed, .. } = w else { unreachable!("tc_f4b takes NVFP4 weights") };
        let width = packed.len() * 2 / rows;
        let shape = choice.kernel.as_ref().and_then(|k| k.batch_shape()).unwrap_or(BatchShape::for_tokens(tokens));
        let splits = shape.splits(&self.target, rows, width);
        let (n, s) = (tokens as i32, splits as i32);
        let mut b = self.launcher(self.kernel(&choice.name));
        w.args(&mut b, &self.buf.dummy);
        b.arg(&x.0).arg(&x.1);
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        b.arg(&self.f4b_part).arg(&n).arg(&s);
        let config = LaunchConfig { grid_dim: (grid(rows, shape.rows()), splits as u32, 1), block_dim: (shape.threads(), 1, 1), shared_mem_bytes: shape.smem() };
        unsafe { b.launch(config) }?;
        if splits == 1 {
            return Ok(());
        }
        let reduce = choice.reduce.as_deref().expect("f4b has a reduce kernel");
        let mut b = self.launcher(self.kernel(reduce));
        b.arg(&self.f4b_part);
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        let outs = match out {
            GemmOut::Planes(_) => tokens * self.spec.gate_up_out(rows),
            GemmOut::F32(_) => tokens * rows,
        };
        b.arg(&n).arg(&s);
        unsafe { b.launch(cfg(grid(outs, F4B_REDUCE_BLOCK), F4B_REDUCE_BLOCK as u32)) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn tc_swap(
        &self,
        choice: &crate::codegen::KernelChoice,
        w: &DeviceMatrix,
        bias: Option<&CudaSlice<f32>>,
        xq: (&CudaSlice<u8>, SwapScales),
        out: GemmOut,
        rows: usize,
        tokens: usize,
    ) -> Result<()> {
        use crate::codegen::BATCH_REDUCE_BLOCK;
        let fp4 = matches!(w, DeviceMatrix::Fp4 { .. });
        let width = match w {
            DeviceMatrix::Fp4 { packed, .. } => packed.len() * 2 / rows,
            DeviceMatrix::Fp8 { values, .. } => values.len() / rows,
            _ => unreachable!("tc_swap takes FP8 or NVFP4 weights"),
        };
        let shape = choice.kernel.as_ref().and_then(|k| k.swap_shape()).expect("a swapped rows kernel");
        let splits = shape.splits(&self.target, rows, width);
        let (n, s) = (tokens as i32, splits as i32);
        let part = if fp4 { &self.f4b_part } else { &self.f8b_part };
        let mut b = self.launcher(self.kernel(&choice.name));
        w.args(&mut b, &self.buf.dummy);
        if !fp4 {
            b.arg(bias.unwrap_or(&self.buf.dummy));
        }
        b.arg(xq.0);
        match xq.1 {
            SwapScales::Fp4(sc) => b.arg(sc),
            SwapScales::Fp8(sc) => b.arg(sc),
        };
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        b.arg(part).arg(&n).arg(&s);
        let config = LaunchConfig { grid_dim: (grid(rows, shape.rows()), splits as u32, 1), block_dim: (shape.threads(), 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        if splits == 1 {
            return Ok(());
        }
        let reduce = choice.reduce.as_deref().expect("swapped rows have a reduce kernel");
        let mut b = self.launcher(self.kernel(reduce));
        b.arg(part);
        if !fp4 {
            b.arg(bias.unwrap_or(&self.buf.dummy));
        }
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        let outs = match out {
            GemmOut::Planes(_) => tokens * self.spec.gate_up_out(rows),
            GemmOut::F32(_) => tokens * rows,
        };
        b.arg(&n).arg(&s);
        unsafe { b.launch(cfg(grid(outs, BATCH_REDUCE_BLOCK), BATCH_REDUCE_BLOCK as u32)) }?;
        Ok(())
    }

    fn quant_fp4(&self, fa: &Fp4Act, choice: &crate::codegen::KernelChoice, w: &DeviceMatrix, x: (CudaView<u16>, CudaView<u16>), rows: usize, tokens: usize) -> Result<()> {
        let DeviceMatrix::Fp4 { packed, scales, .. } = w else { unreachable!("quant_fp4 takes NVFP4 weights") };
        let width = packed.len() * 2 / rows;
        let width_i = width as i32;
        let groups = width / crate::nvfp4::GROUP;
        let mut b = self.launcher(self.kernel(choice.quant.expect("the path quantises its input")));
        b.arg(&x.0).arg(&x.1).arg(scales).arg(&fa.q).arg(&fa.scales).arg(&width_i);
        let config = LaunchConfig { grid_dim: (grid(groups, 128), tokens as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn quant_fp8(&self, fa: &Fp8Act, choice: &crate::codegen::KernelChoice, w: &DeviceMatrix, x: (CudaView<u16>, CudaView<u16>), rows: usize, tokens: usize) -> Result<()> {
        let width = match w {
            DeviceMatrix::Fp8 { values, .. } => values.len() / rows,
            _ => unreachable!("quant_fp8 takes FP8 weights"),
        };
        let width_i = width as i32;
        let mut b = self.launcher(self.kernel(choice.quant.expect("the path quantises its input")));
        b.arg(&x.0).arg(&x.1).arg(&fa.q).arg(&fa.scale).arg(&width_i);
        let config = if fa.per_token {
            LaunchConfig { grid_dim: (tokens as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
        } else {
            LaunchConfig { grid_dim: ((width / crate::codegen::FP8_BLOCK) as u32, tokens as u32, 1), block_dim: ((crate::codegen::FP8_BLOCK / 2) as u32, 1, 1), shared_mem_bytes: 0 }
        };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn tc_fp4(&self, fa: &Fp4Act, choice: &crate::codegen::KernelChoice, w: &DeviceMatrix, x: (CudaView<u16>, CudaView<u16>), out: GemmOut, rows: usize, tokens: usize) -> Result<()> {
        let DeviceMatrix::Fp4 { packed, scales, .. } = w else { unreachable!("tc_fp4 takes NVFP4 weights") };
        self.quant_fp4(fa, choice, w, x, rows, tokens)?;
        let (kernel, tile) = (choice.name.as_str(), choice.tile);
        let instance = choice.kernel.as_ref();
        let mut b = self.launcher(self.kernel(kernel));
        let maps;
        if instance.and_then(|k| k.fp4_pipe()) == Some(kir::gemm::Fp4Pipe::Tma) {
            use cudarc::driver::DevicePtr;
            let k = instance.and_then(|k| k.gemm_shape()).map_or(0, |s| s.k);
            let ptr = |s: &CudaSlice<u8>| s.device_ptr(&self.stream).0;
            let ops = crate::tma::Fp4Operands { xq: ptr(&fa.q), xs: ptr(&fa.scales), w: ptr(packed), ws: ptr(scales) };
            maps = crate::tma::fp4_act_maps(&ops, tokens, rows, k, tile.bm, tile.bn)?;
            b.arg(&maps[0]).arg(&maps[1]).arg(&maps[2]).arg(&maps[3]).arg(&maps[4]).arg(&maps[5]).arg(scales);
        } else {
            b.arg(packed).arg(scales).arg(&fa.q).arg(&fa.scales);
        }
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        let n = tokens as i32;
        b.arg(&n);
        let config = LaunchConfig {
            grid_dim: instance.map_or((grid(rows, tile.bn), grid(tokens, tile.bm), 1), |k| k.grid(rows, tokens)),
            block_dim: (instance.map_or(tile.threads(), |k| k.threads), 1, 1),
            shared_mem_bytes: self.smem[kernel],
        };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn tc_fp8(
        &self,
        fa: &Fp8Act,
        choice: &crate::codegen::KernelChoice,
        w: &DeviceMatrix,
        bias: Option<&CudaSlice<f32>>,
        x: (CudaView<u16>, CudaView<u16>),
        out: GemmOut,
        rows: usize,
        tokens: usize,
    ) -> Result<()> {
        self.quant_fp8(fa, choice, w, x, rows, tokens)?;
        let (kernel, tile) = (choice.name.as_str(), choice.tile);
        let mut b = self.launcher(self.kernel(kernel));
        w.args(&mut b, &self.buf.dummy);
        b.arg(bias.unwrap_or(&self.buf.dummy)).arg(&fa.q).arg(&fa.scale);
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        let n = tokens as i32;
        b.arg(&n);
        let config = LaunchConfig { grid_dim: (grid(rows, tile.bn), grid(tokens, tile.bm), 1), block_dim: (tile.threads(), 1, 1), shared_mem_bytes: self.smem[kernel] };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn rms_split(&self, x: &CudaView<f32>, w: &CudaSlice<f32>, out: &Planes, tokens: usize) -> Result<()> {
        self.rms_split_into(x, w, &out.hi.as_view(), &out.lo.as_view(), tokens)
    }

    fn rms_split_into(&self, x: &CudaView<f32>, w: &CudaSlice<f32>, hi: &CudaView<u16>, lo: &CudaView<u16>, tokens: usize) -> Result<()> {
        let mut b = self.launcher(self.kernel("rms_split"));
        b.arg(x).arg(w).arg(hi).arg(lo);
        unsafe { b.launch(cfg(tokens as u32, 256)) }?;
        Ok(())
    }

    fn rmsnorm_rows(&self, x: &CudaSlice<f32>, w: &CudaSlice<f32>, out: &CudaSlice<f32>, tokens: usize) -> Result<()> {
        let mut b = self.launcher(self.kernel("rmsnorm"));
        b.arg(x).arg(w).arg(out);
        unsafe { b.launch(cfg(tokens as u32, 1024)) }?;
        Ok(())
    }

    fn prefill_chunk(&mut self, tokens: &[u32], start: usize, all_logits: Option<&CudaSlice<f32>>) -> Result<()> {
        self.prefill_chunk_traced(tokens, start, all_logits, None)
    }

    fn gdn_prefill_rows(&self, g: &DeviceGdn, n: usize, at: usize) -> Result<()> {
        for op in [Op::GdnConv, Op::GdnQkNorm, Op::GdnGates, Op::GdnScan, Op::GdnGatedNorm] {
            self.gdn_prefill_op(op, g, n, at)?;
        }
        Ok(())
    }

    fn gdn_prefill_op(&self, op: Op, g: &DeviceGdn, n: usize, at: usize) -> Result<()> {
        let gb = self.gdn.as_ref().expect("linear layers have gdn buffers");
        let la = &gb.la;
        let slot = g.slot + self.seq * self.spec.linear_layers() as i32;
        let d = la.key_head_dim;
        let lin = gb.pre_lin.slice(at * la.in_proj_rows()..);
        let ba = gb.pre_ba.slice(at * la.ba_rows()..);
        let mix = gb.pre_mix.slice(at * la.conv_dim()..);
        let o = gb.o.slice(at * la.value_dim()..);
        let hi = gb.planes.hi.slice(at * la.value_dim()..);
        let lo = gb.planes.lo.slice(at * la.value_dim()..);
        let launch = |grid_dim: (u32, u32, u32), block: u32| LaunchConfig { grid_dim, block_dim: (block, 1, 1), shared_mem_bytes: 0 };
        let ntok = n as i32;
        match op {
            Op::GdnConv => {
                let mut b = self.launcher(self.kernel("gdn_conv_prefill"));
                b.arg(&lin).arg(&g.conv).arg(&*gb.conv_state).arg(&mix).arg(&slot).arg(&ntok);
                unsafe { b.launch(launch((grid(la.conv_dim(), 256), n.div_ceil(8) as u32, 1), 256)) }?;
                let mut b = self.launcher(self.kernel("gdn_conv_keep"));
                b.arg(&lin).arg(&*gb.conv_state).arg(&slot).arg(&ntok);
                unsafe { b.launch(cfg(grid(la.conv_dim(), 256), 256)) }?;
            }
            Op::GdnQkNorm => {
                let mut b = self.launcher(self.kernel("delta_qk_norm"));
                b.arg(&mix).arg(&gb.qn).arg(&gb.kn);
                unsafe { b.launch(launch((la.key_heads as u32, n as u32, 1), d as u32)) }?;
            }
            Op::GdnGates => {
                let mut b = self.launcher(self.kernel("delta_gates"));
                b.arg(&ba).arg(&g.neg_a).arg(&g.dt_bias).arg(&gb.g).arg(&gb.beta);
                unsafe { b.launch(launch((1, n as u32, 1), 64)) }?;
            }
            Op::GdnScan => self.gdn_scan_rows(&mix, &o, slot, n)?,
            Op::GdnGatedNorm => {
                let mut b = self.launcher(self.kernel("delta_gated_norm"));
                b.arg(&o).arg(&lin).arg(&g.norm).arg(&hi).arg(&lo);
                unsafe { b.launch(launch((la.value_heads as u32, n as u32, 1), (d / 2) as u32)) }?;
            }
            other => unreachable!("{} is not a delta-net prefill op", other.label()),
        }
        Ok(())
    }

    fn gdn_conv_qk_norm(&self, g: &DeviceGdn, threads: u32, n: usize) -> Result<()> {
        let gb = self.gdn.as_ref().expect("linear layers have gdn buffers");
        let la = &gb.la;
        let slot = g.slot + self.seq * self.spec.linear_layers() as i32;
        let ntok = n as i32;
        let mut b = self.launcher(self.kernel(crate::codegen::DELTA_CONV_QK_NORM));
        b.arg(&gb.pre_lin).arg(&g.conv).arg(&*gb.conv_state).arg(&slot).arg(&gb.pre_mix).arg(&gb.qn).arg(&gb.kn);
        unsafe { b.launch(LaunchConfig { grid_dim: (la.conv_dim().div_ceil(threads as usize) as u32, n as u32, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }) }?;
        let mut b = self.launcher(self.kernel("gdn_conv_keep"));
        b.arg(&gb.pre_lin).arg(&*gb.conv_state).arg(&slot).arg(&ntok);
        unsafe { b.launch(cfg(grid(la.conv_dim(), 256), 256)) }?;
        Ok(())
    }

    fn gdn_norm_quant(&self, g: &DeviceGdn, weight: crate::plan::Weight, threads: u32, n: usize) -> Result<bool> {
        let choice = crate::codegen::select_act(&self.spec, &self.target, weight.name(), n, g.out.kind(), true)?;
        let (Some(fa), crate::codegen::GemmPath::F8a, Some("quant_rows_fp8_token")) = (&self.fp8_act, choice.path, choice.quant) else { return Ok(false) };
        if !fa.per_token || !self.kernels.contains_key(crate::codegen::DELTA_GATED_NORM_QUANT) {
            return Ok(false);
        }
        let gb = self.gdn.as_ref().expect("linear layers have gdn buffers");
        let mut b = self.launcher(self.kernel(crate::codegen::DELTA_GATED_NORM_QUANT));
        b.arg(&gb.o).arg(&gb.pre_lin).arg(&g.norm).arg(&gb.planes.hi).arg(&gb.planes.lo).arg(&fa.q).arg(&fa.scale);
        unsafe { b.launch(LaunchConfig { grid_dim: (1, n as u32, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(true)
    }

    fn tc_quantised(&self, name: &str, w: &DeviceMatrix, bias: Option<&CudaSlice<f32>>, out: GemmOut, rows: usize, tokens: usize) -> Result<()> {
        let choice = crate::codegen::select_act(&self.spec, &self.target, name, tokens, w.kind(), true)?;
        let fa = self.fp8_act.as_ref().context("a quantised input needs fp8 act buffers")?;
        let (kernel, tile) = (choice.name.as_str(), choice.tile);
        let mut b = self.launcher(self.kernel(kernel));
        w.args(&mut b, &self.buf.dummy);
        b.arg(bias.unwrap_or(&self.buf.dummy)).arg(&fa.q).arg(&fa.scale);
        match out {
            GemmOut::F32(o) => b.arg(o).arg(&self.pre.dummy_u16).arg(&self.pre.dummy_u16),
            GemmOut::Planes(p) => b.arg(&self.buf.dummy).arg(&p.hi).arg(&p.lo),
        };
        let n = tokens as i32;
        b.arg(&n);
        let config = LaunchConfig { grid_dim: (grid(rows, tile.bn), grid(tokens, tile.bm), 1), block_dim: (tile.threads(), 1, 1), shared_mem_bytes: self.smem[kernel] };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn gdn_scan_rows(&self, mix: &CudaView<f32>, o: &CudaView<f32>, slot: i32, n: usize) -> Result<()> {
        let gb = self.gdn.as_ref().expect("linear layers have gdn buffers");
        let la = &gb.la;
        let d = la.key_head_dim;
        let ntok = n as i32;
        let launch = |grid_dim: (u32, u32, u32), block: u32, smem: u32| LaunchConfig { grid_dim, block_dim: (block, 1, 1), shared_mem_bytes: smem };
        let chunks = n.div_ceil(self.linear_tuning.chunk) as u32;
        let ov = &gb.overlap;
        let epoch = ov.next_epoch();
        if ov.concurrent {
            ov.fork.record(&self.stream)?;
            ov.side.wait(&ov.fork)?;
        }
        let mut b = self.launcher(self.kernel("gdn_chunk_prep"));
        b.arg(&gb.qn).arg(&gb.kn).arg(mix).arg(&gb.g).arg(&gb.beta).arg(&gb.w).arg(&gb.u).arg(&gb.aqk).arg(&gb.gc).arg(&gb.qe).arg(&gb.kt).arg(&ntok).arg(&ov.ready).arg(&epoch);
        let smem = self.smem["gdn_chunk_prep"];
        unsafe { b.launch(launch((la.value_heads as u32, chunks, 1), 256, smem)) }?;
        let scan = self.kernel("gdn_chunk_scan");
        let scan_grid = (la.value_heads as u32, (d / self.linear_tuning.cols) as u32, 1);
        let scan_cfg = launch(scan_grid, self.linear_tuning.chunk_threads(), 0);
        let run_scan = || -> Result<(), cudarc::driver::DriverError> {
            let mut b = if ov.concurrent { crate::launch::Launch::new(&ov.side, scan, false, 0) } else { self.launcher(scan) };
            b.arg(&gb.w).arg(&gb.qe).arg(&gb.kt).arg(&gb.u).arg(&gb.aqk).arg(&gb.gc).arg(&*gb.ssm_state).arg(o).arg(&slot).arg(&ntok).arg(&ov.ready).arg(&epoch);
            unsafe { b.launch(scan_cfg) }
        };
        if ov.concurrent {
            crate::launch::one_spinner_per_device(&ov.side, run_scan)?;
            ov.join.record(&ov.side)?;
            self.stream.wait(&ov.join)?;
        } else {
            run_scan()?;
        }
        Ok(())
    }

    fn attn_prefill_rows(&self, l: &DeviceAttn, n: usize, at: usize) -> Result<()> {
        self.attn_rope_rows(l, n, at)?;
        self.attn_flash_rows(l, n, at)
    }

    fn attn_rope_rows(&self, l: &DeviceAttn, n: usize, at: usize) -> Result<()> {
        let a = &self.spec.attention;
        let pre = &self.pre;
        let buf = &self.buf;
        let table = self.slot_table(self.seq as usize);
        let mm_stride = self.max_ctx as i32;
        let qkv = pre.qkv.slice(at * self.spec.qkv_rows()..);
        let mut b = self.launcher(self.kernel("kv_norm_rope"));
        b.arg(&qkv)
            .arg(l.q_norm.as_ref().unwrap_or(&buf.dummy))
            .arg(l.k_norm.as_ref().unwrap_or(&buf.dummy))
            .arg(buf.k_cache())
            .arg(buf.v_cache())
            .arg(&table)
            .arg(&buf.pos)
            .arg(&l.kv)
            .arg(&self.mm_meta)
            .arg(&self.mm_table)
            .arg(&mm_stride)
            .arg(&self.seq);
        let config = LaunchConfig { grid_dim: ((2 * a.kv_heads) as u32, n as u32, 1), block_dim: (a.head_dim.max(32) as u32, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn attn_flash_rows(&self, l: &DeviceAttn, n: usize, at: usize) -> Result<()> {
        let a = &self.spec.attention;
        let pre = &self.pre;
        let buf = &self.buf;
        let table = self.slot_table(self.seq as usize);
        let mm_stride = self.max_ctx as i32;
        let qkv = pre.qkv.slice(at * self.spec.qkv_rows()..);
        let hi = pre.attn_planes.hi.slice(at * self.spec.q_dim()..);
        let lo = pre.attn_planes.lo.slice(at * self.spec.q_dim()..);
        let mut b = self.launcher(self.kernel("flash_mma"));
        let ntok = n as i32;
        b.arg(&qkv)
            .arg(l.q_norm.as_ref().unwrap_or(&buf.dummy))
            .arg(buf.k_cache())
            .arg(buf.v_cache())
            .arg(&table)
            .arg(&buf.pos)
            .arg(&l.kv)
            .arg(&hi)
            .arg(&lo)
            .arg(&ntok)
            .arg(&self.mm_meta)
            .arg(&self.mm_table)
            .arg(&mm_stride)
            .arg(&self.seq)
            .arg(&l.window)
            .arg(&self.mm_bidi)
            .arg(&self.key_limit);
        let rows = crate::codegen::flash_rows(a.head_dim, self.kv_planes);
        let config = LaunchConfig { grid_dim: (grid(n, rows), a.heads as u32, 1), block_dim: (rows as u32 * 2, 1, 1), shared_mem_bytes: self.smem["flash_mma"] };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn mlp_prefill(&self, l: &DeviceLayer, n: usize) -> Result<()> {
        if l.moe.is_some() {
            return self.moe_block(l, &self.pre.x, &self.pre.tokens, n);
        }
        let pre = &self.pre;
        let (hidden, inter) = (self.spec.dims.hidden, self.spec.dims.intermediate);
        self.rms_split(&pre.x.as_view(), &l.ln2, &pre.xn_planes, n)?;
        self.tc("gate_up", &l.gate_up, None, pre.xn_planes.all(), GemmOut::Planes(&pre.act_planes), 2 * inter, n)?;
        self.tc("down", &l.down, None, pre.act_planes.all(), GemmOut::F32(&pre.x), hidden, n)
    }

    fn prefill_chunk_traced(&mut self, tokens: &[u32], start: usize, all_logits: Option<&CudaSlice<f32>>, trace: Option<&CudaSlice<f32>>) -> Result<()> {
        let n = tokens.len();
        self.check_tokens(tokens)?;
        self.settle([self.seq as usize])?;
        self.block_forget(self.seq as usize);
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        self.stream.memcpy_htod(&ids, &mut self.pre.tokens.slice_mut(..n))?;
        self.stream.memcpy_htod(&[start as i32], &mut self.buf.pos)?;
        let plan = &self.plans.prefill;
        let out = all_logits.unwrap_or(&self.buf.logits);
        let rows = if all_logits.is_some() { 0..n } else { n - 1..n };
        let run = exec::Run { n, tokens: &self.pre.tokens, logits: out, rows, bb: None, start: Some(start), qlen: 1, windows: None, mtp: None };
        crate::executor::run_plan(self, plan, &run, &mut |i| {
            self.add_deepstack(i, self.seq as usize, start, n, 0)?;
            self.trace_layer(trace, i, n)
        })
    }

    fn prefill(&mut self, tokens: &[u32], all_logits: bool) -> Result<Vec<f32>> {
        let vocab = self.spec.dims.vocab;
        let scratch = if all_logits { Some(self.stream.alloc_zeros::<f32>(self.prefill_limit * vocab)?) } else { None };
        let mut out = Vec::new();
        for (c, piece) in tokens.chunks(self.prefill_limit).enumerate() {
            self.prefill_chunk(piece, c * self.prefill_limit, scratch.as_ref())?;
            if let Some(scratch) = &scratch {
                out.extend(self.stream.clone_dtoh(&scratch.slice(..piece.len() * vocab))?);
            }
        }
        Ok(out)
    }

    fn advance(&self, sampling: Sampling) -> Result<()> {
        let buf = &self.buf;
        let mut b = self.launcher(self.kernel("argmax_advance"));
        b.arg(&buf.logits).arg(&buf.token).arg(&buf.pos).arg(&buf.history).arg(&buf.count);
        let inv_temp = sampling.inverse_temperature();
        let top_k = sampling.top_k as i32;
        b.arg(&inv_temp).arg(&sampling.seed).arg(&top_k).arg(&sampling.top_p).arg(&sampling.min_p);
        unsafe { b.launch(cfg(1, kir::prims::ARGMAX_THREADS)) }?;
        Ok(())
    }

    fn check_tokens(&self, tokens: &[u32]) -> Result<()> {
        let vocab = self.spec.dims.vocab;
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= vocab) {
            anyhow::bail!("token id {t} outside the vocabulary of {vocab}");
        }
        Ok(())
    }

    fn set(&mut self, token: u32, pos: usize) -> Result<()> {
        self.check_tokens(&[token])?;
        self.stream.memcpy_htod(&[token as i32], &mut self.buf.token)?;
        self.stream.memcpy_htod(&[pos as i32], &mut self.buf.pos)?;
        Ok(())
    }

    pub fn prompt_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(tokens.len() <= self.max_ctx, "prompt longer than max_ctx");
        self.reset_linear_state()?;
        self.prefill(tokens, true)
    }

    fn capture(&self, sampling: Sampling) -> Result<CudaGraph> {
        self.stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let recorded = self.step().and_then(|_| self.advance(sampling));
        let graph = self.stream.end_capture(CUgraphInstantiate_flags(0))?;
        recorded?;
        graph.context("empty graph")
    }

    pub fn generate(&mut self, prompt: &[u32], new_tokens: usize, sampling: Sampling) -> Result<Generation> {
        self.generate_with(prompt, new_tokens, sampling, &[], false, &mut |_| true)
    }

    pub fn generate_until(&mut self, prompt: &[u32], new_tokens: usize, sampling: Sampling, stop: &[u32], on_tokens: &mut dyn FnMut(&[u32]) -> bool) -> Result<Generation> {
        self.generate_with(prompt, new_tokens, sampling, stop, true, on_tokens)
    }

    pub fn generate_with(&mut self, prompt: &[u32], new_tokens: usize, sampling: Sampling, stop: &[u32], chunked: bool, on_tokens: &mut dyn FnMut(&[u32]) -> bool) -> Result<Generation> {
        ensure!(self.comm.is_none(), "a tensor parallel rank generates through the scheduler, not the single stream loop");
        ensure!(!prompt.is_empty() && new_tokens > 0, "empty prompt or nothing to generate");
        ensure!(prompt.len() + new_tokens <= self.max_ctx, "prompt plus generation exceeds max_ctx");
        let started = Instant::now();
        self.stream.memcpy_htod(&[0i32], &mut self.buf.count)?;
        self.reset_linear_state()?;
        self.prefill(prompt, false)?;
        self.stream.memcpy_htod(&[prompt.len() as i32 - 1], &mut self.buf.pos)?;
        self.advance(sampling)?;
        self.stream.synchronize()?;
        let prefill_secs = started.elapsed().as_secs_f64();
        let graph = if self.spec.runtime.graphs && self.spec.requanted_linears().is_empty() {
            let graph = self.capture(sampling)?;
            graph.upload()?;
            Some(graph)
        } else {
            None
        };
        self.stream.synchronize()?;
        let started = Instant::now();
        let mut made = 1;
        let mut tokens: Vec<u32>;
        let mut shown = 0;
        loop {
            let seen = self.stream.clone_dtoh(&self.buf.history.slice(..made))?;
            tokens = seen.iter().map(|&t| t as u32).collect();
            let (kept, stopped) = cut_at_stop(&tokens, stop);
            let mut wanted = true;
            if kept > shown {
                wanted = on_tokens(&tokens[shown..kept]);
                shown = kept;
            }
            if stopped || !wanted || made >= new_tokens {
                tokens.truncate(kept);
                break;
            }
            let step = if chunked { DECODE_CHUNK.min(new_tokens - made) } else { new_tokens - made };
            for _ in 0..step {
                match &graph {
                    Some(graph) => graph.launch()?,
                    None => {
                        self.step()?;
                        self.advance(sampling)?;
                    }
                }
            }
            made += step;
        }
        self.stream.synchronize()?;
        let decode_secs = started.elapsed().as_secs_f64();
        let free_now = self.ctx.mem_get_info().map(|(free, _)| free).unwrap_or(0);
        let peak_device_bytes = (self.baseline_free.saturating_sub(free_now) as u64).max(self.device_bytes);
        Ok(Generation { tokens, prefill_secs, decode_secs, peak_device_bytes })
    }

    fn first_token(&self, bb: &BatchBuffers, seq: usize) -> Result<()> {
        let stride = self.max_ctx as i32;
        let mut b = self.launcher(self.kernel("argmax_rows"));
        let tokens = bb.tokens.slice(seq..seq + 1);
        let history = bb.history.slice(seq * self.max_ctx..);
        b.arg(&self.buf.logits).arg(&tokens).arg(&history).arg(&self.buf.count).arg(&stride);
        unsafe { b.launch(cfg(1, kir::prims::ARGMAX_THREADS)) }?;
        Ok(())
    }

    fn gdn_decode_rows(&self, g: &DeviceGdn, slots: &CudaSlice<i32>, n: usize) -> Result<()> {
        let gb = self.gdn.as_ref().expect("linear layers have gdn buffers");
        let la = &gb.la;
        let seq_slots = self.spec.linear_layers() as i32;
        let mut b = self.launcher(self.kernel("gdn_conv_step"));
        b.arg(&gb.pre_lin).arg(&g.conv).arg(&*gb.conv_state).arg(&gb.pre_mix).arg(&g.slot).arg(&seq_slots).arg(slots);
        let config = LaunchConfig { grid_dim: (grid(la.conv_dim(), 256), n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        let mut b = self.launcher(self.kernel("gdn_step"));
        b.arg(&gb.pre_mix).arg(&gb.pre_lin).arg(&gb.pre_ba).arg(&g.neg_a).arg(&g.dt_bias).arg(&g.norm).arg(&*gb.ssm_state).arg(&gb.o).arg(&g.slot).arg(&seq_slots).arg(slots);
        let config = LaunchConfig { grid_dim: (la.value_heads as u32, n as u32, 1), block_dim: ((la.value_head_dim * self.linear_tuning.ksplit) as u32, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        let mut b = self.launcher(self.kernel("split_rows"));
        let count = (n * la.value_dim()) as i32;
        b.arg(&gb.o).arg(&gb.planes.hi).arg(&gb.planes.lo).arg(&count);
        unsafe { b.launch(cfg(grid(n * la.value_dim(), 512), 256)) }?;
        Ok(())
    }

    fn reset_linear_state(&mut self) -> Result<()> {
        self.reset_slot(self.seq as usize)
    }

    pub fn state_slot_bytes(&self) -> usize {
        if let Some(mb) = &self.mixer {
            return mb.states.iter().map(|s| s.pool.stride_bytes()).sum();
        }
        self.gdn.as_ref().map_or(0, |gb| gb.conv_pool.stride_bytes() + gb.ssm_pool.stride_bytes())
    }

    pub fn trim_device_pool(&mut self) -> bool {
        let _ = self.ctx.synchronize();
        unsafe {
            let Ok(pool) = cudarc::driver::result::device::get_default_mem_pool(self.ctx.cu_device()) else { return false };
            cudarc::driver::result::mem_pool::trim_to(pool, 0).is_ok()
        }
    }

    pub fn state_mapped_bytes(&self) -> usize {
        if let Some(mb) = &self.mixer {
            return mb.states.iter().map(|s| s.pool.mapped_bytes()).sum();
        }
        self.gdn.as_ref().map_or(0, |gb| gb.conv_pool.mapped_bytes() + gb.ssm_pool.mapped_bytes())
    }

    pub fn state_live_slots(&self) -> usize {
        if let Some(mb) = &self.mixer {
            return mb.states.first().map_or(0, |s| s.pool.live_slots());
        }
        self.gdn.as_ref().map_or(0, |gb| gb.ssm_pool.live_slots())
    }

    fn mixer_state_live(&self, slot: usize) -> bool {
        self.mixer.as_ref().is_none_or(|mb| mb.states.iter().all(|s| s.pool.is_live(slot)))
    }

    fn acquire_mixer_state(&mut self, slot: usize, free: usize) -> Result<()> {
        let need = self.state_slot_bytes();
        let Some(mb) = self.mixer.as_mut() else { return Ok(()) };
        if mb.states.iter().all(|s| s.pool.is_live(slot)) {
            return Ok(());
        }
        ensure!(free >= need + STATE_FREE_MARGIN, "{free} bytes of device memory free, a recurrent state slot needs {need} plus a margin");
        for i in 0..mb.states.len() {
            if let Err(e) = mb.states[i].pool.acquire(slot) {
                for s in &mut mb.states[..i] {
                    s.pool.release(slot);
                }
                return Err(e);
            }
        }
        for s in &mut mb.states {
            let n = s.pool.stride_bytes() / 4;
            self.stream.memset_zeros(&mut s.slice.slice_mut(slot * n..(slot + 1) * n))?;
        }
        Ok(())
    }

    fn zero_mixer_state(&mut self, slot: usize) -> Result<()> {
        ensure!(self.mixer_state_live(slot), "recurrent state of slot {slot} is not allocated");
        let Some(mb) = self.mixer.as_mut() else { return Ok(()) };
        for s in &mut mb.states {
            let n = s.pool.stride_bytes() / 4;
            self.stream.memset_zeros(&mut s.slice.slice_mut(slot * n..(slot + 1) * n))?;
        }
        Ok(())
    }

    pub fn acquire_state(&mut self, slot: usize) -> Result<()> {
        ensure!(slot <= self.slots, "slot {slot} out of {}", self.slots);
        self.block_forget(slot);
        self.zero_slot_states(slot)?;
        let need = self.state_slot_bytes();
        let free = self.ctx.mem_get_info().map(|(f, _)| f).unwrap_or(usize::MAX);
        if self.mixer.is_some() {
            return self.acquire_mixer_state(slot, free);
        }
        let Some(gb) = self.gdn.as_mut() else { return Ok(()) };
        if gb.ssm_pool.is_live(slot) {
            return Ok(());
        }
        ensure!(free >= need + STATE_FREE_MARGIN, "{free} bytes of device memory free, a recurrent state slot needs {need} plus a margin");
        gb.conv_pool.acquire(slot)?;
        if let Err(e) = gb.ssm_pool.acquire(slot) {
            gb.conv_pool.release(slot);
            return Err(e);
        }
        self.forget_deferred(slot)?;
        let gb = self.gdn.as_mut().expect("checked above");
        let conv = gb.conv_pool.stride_bytes() / 4;
        let ssm = gb.ssm_pool.stride_bytes() / 4;
        self.stream.memset_zeros(&mut gb.conv_state.slice_mut(slot * conv..(slot + 1) * conv))?;
        self.stream.memset_zeros(&mut gb.ssm_state.slice_mut(slot * ssm..(slot + 1) * ssm))?;
        Ok(())
    }

    fn slot_states(&self) -> impl Iterator<Item = &SlotState> {
        self.prelude.iter().flat_map(|pb| &pb.states).chain(&self.windows)
    }

    fn slot_states_mut(&mut self) -> impl Iterator<Item = &mut SlotState> {
        self.prelude.iter_mut().flat_map(|pb| &mut pb.states).chain(&mut self.windows)
    }

    fn zero_slot_states(&mut self, slot: usize) -> Result<()> {
        let stream = self.stream.clone();
        for s in self.slot_states_mut() {
            stream.memset_zeros(&mut s.slice.slice_mut(slot * s.stride..(slot + 1) * s.stride))?;
        }
        Ok(())
    }

    pub(super) fn slot_state_floats(&self) -> usize {
        self.slot_states().map(|s| s.stride).sum()
    }

    pub(super) fn slot_states_to(&self, slot: usize, dst: &mut cudarc::driver::CudaViewMut<f32>) -> Result<()> {
        let mut at = 0;
        for s in self.slot_states() {
            self.stream.memcpy_dtod(&s.slice.slice(slot * s.stride..(slot + 1) * s.stride), &mut dst.slice_mut(at..at + s.stride))?;
            at += s.stride;
        }
        Ok(())
    }

    pub(super) fn slot_states_host(&self, slot: usize) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(self.slot_state_floats());
        for s in self.slot_states() {
            out.extend(self.stream.clone_dtoh(&s.slice.slice(slot * s.stride..(slot + 1) * s.stride))?);
        }
        Ok(out)
    }

    pub(super) fn slot_states_from(&mut self, slot: usize, host: &[f32]) -> Result<()> {
        let want = self.slot_state_floats();
        ensure!(host.len() == want, "per sequence state of {} values, expected {want}", host.len());
        let stream = self.stream.clone();
        let mut at = 0;
        for s in self.slot_states_mut() {
            stream.memcpy_htod(&host[at..at + s.stride], &mut s.slice.slice_mut(slot * s.stride..(slot + 1) * s.stride))?;
            at += s.stride;
        }
        Ok(())
    }

    pub fn release_state(&mut self, slot: usize) {
        if slot >= self.slots {
            return;
        }
        let _ = self.forget_deferred(slot);
        let _ = self.stream.synchronize();
        if let Some(gb) = self.gdn.as_mut() {
            gb.ssm_pool.release(slot);
            gb.conv_pool.release(slot);
        }
        if let Some(mb) = self.mixer.as_mut() {
            for s in &mut mb.states {
                s.pool.release(slot);
            }
        }
    }

    pub fn reset_slot(&mut self, seq: usize) -> Result<()> {
        ensure!(seq < self.slots, "slot {seq} out of {}", self.slots);
        self.mtp_forget(seq);
        self.forget_deferred(seq)?;
        self.zero_slot_states(seq)?;
        if self.mixer.is_some() {
            return self.zero_mixer_state(seq);
        }
        if let Some(gb) = self.gdn.as_ref() {
            ensure!(gb.ssm_pool.is_live(seq), "recurrent state of slot {seq} is not allocated");
        }
        let Some(gb) = self.gdn.as_mut() else { return Ok(()) };
        let conv = gb.conv_words();
        let ssm = gb.ssm_words();
        self.stream.memset_zeros(&mut gb.conv_state.slice_mut(seq * conv..(seq + 1) * conv))?;
        self.stream.memset_zeros(&mut gb.ssm_state.slice_mut(seq * ssm..(seq + 1) * ssm))?;
        Ok(())
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn plan_media(&mut self, prompt: &[u32], media: &[crate::sched::MediaInput]) -> Result<Arc<crate::vision::MediaPlan>> {
        let enc = self.vision.as_ref().context("this model was loaded without a vision encoder")?;
        Ok(Arc::new(enc.plan(prompt, media)?))
    }

    pub fn media_encoder(&self) -> Option<Arc<crate::media_encode::MediaEncoder>> {
        self.vision.clone()
    }

    pub fn set_media(&mut self, slot: usize, plan: Option<&crate::vision::MediaPlan>) -> Result<()> {
        ensure!(slot < self.slots, "slot {slot} out of {}", self.slots);
        let Some(plan) = plan else {
            self.media[slot] = None;
            self.stream.memcpy_htod(&[0i32, 0], &mut self.mm_meta.slice_mut(2 * slot..2 * slot + 2))?;
            return Ok(());
        };
        ensure!(self.spec.rope.mrope.is_some() || self.spec.vision.as_ref().is_some_and(|v| v.config.tile_grid() || v.config.padded()), "the model has no mrope section in its spec");
        let n = plan.positions.len();
        ensure!(n <= self.max_ctx, "media prompt longer than max_ctx");
        let hidden = self.spec.dims.hidden;
        ensure!(plan.embeds.len() % hidden == 0, "media embeddings are not rows of {hidden}");
        let table: Vec<i32> = plan.positions.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        let base = slot * self.max_ctx * 3;
        if self.spec.rope.mrope.is_some() {
            self.stream.memcpy_htod(&table, &mut self.mm_table.slice_mut(base..base + table.len()))?;
        }
        self.stream.memcpy_htod(&[n as i32, plan.delta], &mut self.mm_meta.slice_mut(2 * slot..2 * slot + 2))?;
        if !plan.spans.is_empty() && self.mm_bidi.len() >= (slot + 1) * self.max_ctx {
            self.stream.memcpy_htod(&plan.spans, &mut self.mm_bidi.slice_mut(slot * self.max_ctx..slot * self.max_ctx + n))?;
        }
        let rows: Vec<i32> = plan.positions.iter().map(|p| p[3]).collect();
        let embeds = if self.role.first { self.stream.clone_htod(plan.embeds.as_slice())? } else { self.stream.alloc_zeros(1)? };
        let deepstack = if self.role.first { plan.deepstack.iter().map(|d| self.stream.clone_htod(d.as_slice())).collect::<std::result::Result<Vec<_>, _>>()? } else { Vec::new() };
        self.media[slot] = Some(MediaDevice { embeds, deepstack, rows });
        Ok(())
    }

    pub(super) fn splice_media(&self, slot: usize, start: usize, n: usize, row_offset: usize) -> Result<()> {
        self.media_rows(slot, start, n, row_offset, None)
    }

    pub(super) fn add_deepstack(&self, layer: usize, slot: usize, start: usize, n: usize, row_offset: usize) -> Result<()> {
        self.media_rows(slot, start, n, row_offset, Some(layer))
    }

    fn media_rows(&self, slot: usize, start: usize, n: usize, row_offset: usize, level: Option<usize>) -> Result<()> {
        if !self.role.first {
            return Ok(());
        }
        let Some(m) = self.media.get(slot).and_then(|m| m.as_ref()) else { return Ok(()) };
        let (kernel, src) = match level {
            None => ("splice_rows", &m.embeds),
            Some(l) => match m.deepstack.get(l) {
                Some(d) => ("add_rows", d),
                None => return Ok(()),
            },
        };
        let rows: Vec<i32> = (0..n).map(|i| m.rows.get(start + i).copied().unwrap_or(-1)).collect();
        if rows.iter().all(|&r| r < 0) {
            return Ok(());
        }
        let hidden = self.spec.dims.hidden;
        let rows_dev = self.stream.clone_htod(&rows)?;
        let x = self.pre.x.slice(row_offset * hidden..);
        let mut b = self.launcher(self.kernel(kernel));
        b.arg(&x).arg(&rows_dev).arg(src);
        unsafe { b.launch(LaunchConfig { grid_dim: (grid(hidden, 256), n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }

    pub fn last_logits(&self) -> Result<Vec<f32>> {
        Ok(self.stream.clone_dtoh(&self.buf.logits)?)
    }

    pub fn set_inputs(&mut self, rows: usize, values: &[(&str, &[f32])]) -> Result<()> {
        let p = self.spec.inputs.clone().context("the spec declares no [inputs]")?;
        let ib = self.inputs.as_mut().context("this stage holds no input streams")?;
        ensure!(rows <= self.chunk, "{rows} input rows for a chunk of {}", self.chunk);
        for (name, _) in values {
            ensure!(p.width_of(name).is_some(), "{name} is not a declared input stream or mask");
        }
        for (name, width) in p.buffers() {
            let buf = ib.streams.get_mut(&name).expect("every declared input has a buffer");
            self.stream.memset_zeros(buf)?;
            if let Some((_, v)) = values.iter().find(|(n, _)| *n == name) {
                ensure!(v.len() == rows * width, "{name} has {} values, not {rows} rows of {width}", v.len());
                self.stream.memcpy_htod(*v, &mut buf.slice_mut(..v.len()))?;
            }
        }
        Ok(())
    }

    pub fn input_buffer(&mut self, name: &str) -> Result<&mut CudaSlice<f32>> {
        let ib = self.inputs.as_mut().context("this stage holds no input streams")?;
        ib.streams.get_mut(name).with_context(|| format!("{name} is not a declared input stream or mask"))
    }

    pub fn input_capacity(&self) -> usize {
        self.chunk
    }

    pub fn normed_planes(&self) -> (&CudaSlice<u16>, &CudaSlice<u16>) {
        (&self.pre.xn_planes.hi, &self.pre.xn_planes.lo)
    }

    pub fn embed_table(&self) -> &CudaSlice<u16> {
        &self.embed
    }

    pub fn kv_pages(&self) -> usize {
        self.pages
    }

    pub fn block_table_of(&self, slot: usize) -> Vec<u32> {
        self.tables[slot * self.pages..(slot + 1) * self.pages].iter().map(|&b| b as u32).collect()
    }

    pub fn set_position_offset(&mut self, slot: usize, delta: i32) -> Result<()> {
        ensure!(slot < self.slots, "slot {slot} out of {}", self.slots);
        ensure!(delta == 0 || self.spec.rope.mrope.is_some(), "a rope position offset needs the mrope position table");
        ensure!(self.media.get(slot).is_none_or(Option::is_none), "slot {slot} holds media positions");
        self.stream.memcpy_htod(&[0i32, delta], &mut self.mm_meta.slice_mut(2 * slot..2 * slot + 2))?;
        Ok(())
    }

    pub fn normed_rows(&self, rows: usize) -> Result<Vec<f32>> {
        let n = rows * self.spec.dims.hidden;
        let hi = self.stream.clone_dtoh(&self.pre.xn_planes.hi.slice(..n))?;
        let lo = self.stream.clone_dtoh(&self.pre.xn_planes.lo.slice(..n))?;
        Ok(hi.iter().zip(&lo).map(|(h, l)| crate::weights::bf16_to_f32(*h) + crate::weights::bf16_to_f32(*l)).collect())
    }

    pub fn linear_states(&self) -> Result<LinearStates> {
        self.settle_all()?;
        let gb = self.gdn.as_ref().context("no linear layers")?;
        let conv = self.slots * gb.conv_words();
        let ssm = self.slots * gb.ssm_words();
        Ok(LinearStates { conv: self.stream.clone_dtoh(&gb.conv_state.slice(..conv))?, state: gb.ssm_floats(self.stream.clone_dtoh(&gb.ssm_state.slice(..ssm))?) })
    }

    pub fn hidden_states(&mut self, tokens: &[u32], real: usize, layers: &[usize]) -> Result<Vec<f32>> {
        let n = tokens.len();
        let h = self.spec.dims.hidden;
        let count = self.spec.layers.count;
        ensure!(n >= 2 && n <= self.prefill_limit, "a hidden state run takes 2 to {} tokens, not {n}", self.prefill_limit);
        ensure!(real >= 1 && real <= n, "{real} real tokens of {n}");
        ensure!(layers.iter().all(|&l| l < count), "hidden states {layers:?} must come before the final norm (layer {count})");
        ensure!(self.spec.hyper.is_none() && self.gated.is_none() && self.role.first, "hidden states read the single residual stream");
        let last = layers.iter().copied().max().context("no hidden state layers")?;
        self.check_tokens(tokens)?;
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        self.stream.memcpy_htod(&ids, &mut self.pre.tokens.slice_mut(..n))?;
        self.stream.memcpy_htod(&[0i32], &mut self.buf.pos)?;
        self.reset_linear_state()?;
        let out = self.stream.alloc_zeros::<f32>(layers.len() * n * h)?;
        self.key_limit = real as i32;
        let ran = self.hidden_rows(n, last, layers, &out);
        self.key_limit = i32::MAX;
        ran?;
        Ok(self.stream.clone_dtoh(&out)?)
    }

    fn hidden_rows(&self, n: usize, last: usize, layers: &[usize], out: &CudaSlice<f32>) -> Result<()> {
        use crate::executor::{PlanBackend, run_ops};
        let per = n * self.spec.dims.hidden;
        let keep = |after: usize| -> Result<()> {
            for (slot, _) in layers.iter().enumerate().filter(|(_, l)| **l == after) {
                self.copy_rows(&self.pre.x.slice(..per), &out.slice(slot * per..(slot + 1) * per), per)?;
            }
            Ok(())
        };
        let plan = &self.plans.prefill;
        let run = exec::Run { n, tokens: &self.pre.tokens, logits: &self.buf.logits, rows: n - 1..n, bb: None, start: Some(0), qlen: 1, windows: None, mtp: None };
        run_ops(self, &plan.head, None, &run)?;
        keep(0)?;
        for i in 0..last {
            let be: &dyn PlanBackend<exec::Run<'_>> = self;
            be.enter_layer(i)?;
            run_ops(self, plan.layer_for(be.block(i), be.sparse(i), be.tail(i)), Some(i), &run)?;
            run_ops(self, &plan.per_layer, Some(i), &run)?;
            be.leave_layer(i)?;
            keep(i + 1)?;
        }
        Ok(())
    }

    pub fn trace_prefill(&mut self, tokens: &[u32]) -> Result<Trace> {
        ensure!(tokens.len() <= self.prefill_limit, "trace prefill fits one chunk");
        let s = &self.spec;
        let n = tokens.len();
        let layers = self.stream.alloc_zeros::<f32>(s.layers.count * n * s.dims.hidden * s.hyper.as_ref().map_or(1, |h| h.streams))?;
        let logits = self.stream.alloc_zeros::<f32>(n * s.dims.vocab)?;
        self.reset_linear_state()?;
        self.prefill_chunk_traced(tokens, 0, Some(&logits), Some(&layers))?;
        Ok(Trace { layers: self.stream.clone_dtoh(&layers)?, logits: self.stream.clone_dtoh(&logits)? })
    }

    pub fn trace_streams(&mut self, tokens: &[u32], inject: &std::collections::BTreeMap<usize, Vec<f32>>) -> Result<Trace> {
        ensure!(tokens.len() <= self.prefill_limit, "trace prefill fits one chunk");
        let width = self.gated.as_ref().context("the spec has no [gated_residual]")?.streams.len() / self.chunk;
        let n = tokens.len();
        let mut deltas = std::collections::BTreeMap::new();
        for (&layer, d) in inject {
            ensure!(d.len() == n * width && layer < self.spec.layers.count, "injected delta for layer {layer} has {} floats, not {}", d.len(), n * width);
            deltas.insert(layer, self.stream.clone_htod(d)?);
        }
        let streams = self.stream.alloc_zeros::<f32>(self.spec.layers.count * n * width)?;
        let logits = self.stream.alloc_zeros::<f32>(n * self.spec.dims.vocab)?;
        *self.gated.as_ref().unwrap().trace.lock().unwrap() = Some(GatedTrace { streams, inject: deltas });
        self.reset_linear_state()?;
        let ran = self.prefill_chunk_traced(tokens, 0, Some(&logits), None);
        let t = self.gated.as_ref().unwrap().trace.lock().unwrap().take().unwrap();
        ran?;
        Ok(Trace { layers: self.stream.clone_dtoh(&t.streams)?, logits: self.stream.clone_dtoh(&logits)? })
    }

    pub fn trace_decode(&mut self, tokens: &[u32]) -> Result<Trace> {
        let s = self.spec.clone();
        let per_step = s.layers.count * s.dims.hidden;
        let layers = self.stream.alloc_zeros::<f32>(per_step)?;
        self.reset_linear_state()?;
        let mut trace = Trace { layers: Vec::new(), logits: Vec::new() };
        for (pos, &t) in tokens.iter().enumerate() {
            self.set(t, pos)?;
            self.step_traced(Some(&layers))?;
            trace.layers.extend(self.stream.clone_dtoh(&layers)?);
            trace.logits.extend(self.stream.clone_dtoh(&self.buf.logits)?);
        }
        Ok(trace)
    }

    pub fn prefill_then_decode(&mut self, prompt: &[u32], decode: &[u32]) -> Result<Vec<f32>> {
        ensure!(prompt.len() + decode.len() <= self.max_ctx, "longer than max_ctx");
        self.reset_linear_state()?;
        self.prefill(prompt, false)?;
        let mut logits = self.stream.clone_dtoh(&self.buf.logits)?;
        for (i, &t) in decode.iter().enumerate() {
            self.set(t, prompt.len() + i)?;
            self.step()?;
            logits.extend(self.stream.clone_dtoh(&self.buf.logits)?);
        }
        Ok(logits)
    }

    fn batch_step(&self, bb: &BatchBuffers, n: usize) -> Result<()> {
        self.decode_rows(bb, n)?;
        let stride = self.max_ctx as i32;
        let mut b = self.launcher(self.kernel("argmax_rows"));
        b.arg(&bb.logits).arg(&bb.tokens).arg(&bb.history).arg(&self.buf.count).arg(&stride);
        unsafe { b.launch(cfg(n as u32, kir::prims::ARGMAX_THREADS)) }?;
        let mut b = self.launcher(self.kernel("bump"));
        b.arg(&bb.pos).arg(&self.buf.count);
        unsafe { b.launch(cfg(1, n as u32)) }?;
        Ok(())
    }

    fn decode_rope_rows(&self, l: &DeviceAttn, bb: &BatchBuffers, n: usize) -> Result<()> {
        let a = &self.spec.attention;
        let (pages, mm_stride) = (self.pages as i32, self.max_ctx as i32);
        let pre = &self.pre;
        let buf = &self.buf;
        let mut b = self.launcher(self.kernel("qk_norm_rope"));
        b.arg(&pre.qkv)
            .arg(l.q_norm.as_ref().unwrap_or(&buf.dummy))
            .arg(l.k_norm.as_ref().unwrap_or(&buf.dummy))
            .arg(buf.k_cache())
            .arg(buf.v_cache())
            .arg(&buf.block_table)
            .arg(&bb.pos)
            .arg(&bb.slots)
            .arg(&l.kv)
            .arg(&1i32)
            .arg(&pages)
            .arg(&mm_stride)
            .arg(&self.mm_meta)
            .arg(&self.mm_table)
            .arg(&0i32);
        let config = LaunchConfig { grid_dim: ((a.heads + 2 * a.kv_heads) as u32, n as u32, 1), block_dim: (a.head_dim.max(32) as u32, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn attn_decode_rows(&self, l: &DeviceAttn, bb: &BatchBuffers, n: usize, qlen: usize) -> Result<()> {
        let a = &self.spec.attention;
        debug_assert!(n.is_multiple_of(qlen) && qlen <= crate::codegen::DECODE_MAX_QLEN);
        let qlen_i = qlen as i32;
        let (pages, _) = (self.pages as i32, self.max_ctx as i32);
        let splits_i = crate::codegen::decode_splits(self.max_ctx) as i32;
        let pre = &self.pre;
        let buf = &self.buf;
        self.decode_rope_rows(l, bb, n)?;
        let mut b = self.launcher(self.kernel("batch_decode_attention"));
        b.arg(&pre.qkv)
            .arg(buf.k_cache())
            .arg(buf.v_cache())
            .arg(&buf.block_table)
            .arg(&bb.pos)
            .arg(&bb.slots)
            .arg(&l.kv)
            .arg(&qlen_i)
            .arg(&pages)
            .arg(&splits_i)
            .arg(&bb.part_acc)
            .arg(&bb.part_ml)
            .arg(&l.window);
        let config = LaunchConfig {
            grid_dim: (a.kv_heads as u32, (n / qlen) as u32, crate::codegen::decode_splits(self.max_ctx) as u32),
            block_dim: (crate::codegen::decode_threads(&self.spec, qlen) as u32, 1, 1),
            shared_mem_bytes: self.smem["batch_decode_attention"],
        };
        unsafe { b.launch(config) }?;
        let mut b = self.launcher(self.kernel("batch_decode_combine"));
        b.arg(&bb.part_acc).arg(&bb.part_ml).arg(&pre.qkv).arg(&bb.pos).arg(&qlen_i).arg(&splits_i).arg(&pre.attn_planes.hi).arg(&pre.attn_planes.lo);
        let config = combine_config(&self.spec, n);
        unsafe { b.launch(config) }?;
        Ok(())
    }

    fn decode_rows(&self, bb: &BatchBuffers, n: usize) -> Result<()> {
        let plan = &self.plans.decode;
        let run = exec::Run { n, tokens: &bb.tokens, logits: &bb.logits, rows: 0..n, bb: Some(bb), start: None, qlen: 1, windows: None, mtp: None };
        crate::executor::run_plan(self, plan, &run, &mut |_| Ok(()))
    }

    fn batch_buffers(&self, rows: usize) -> Result<BatchBuffers> {
        let parts = rows * self.spec.attention.heads * crate::codegen::decode_splits(self.max_ctx);
        Ok(BatchBuffers {
            tokens: self.stream.alloc_zeros(rows)?,
            logits: self.stream.alloc_zeros(rows * self.spec.dims.vocab)?,
            history: self.stream.alloc_zeros(rows * self.max_ctx)?,
            part_acc: self.stream.alloc_zeros(parts * self.spec.attention.head_dim)?,
            part_ml: self.stream.alloc_zeros(parts * 2)?,
            pos: self.stream.alloc_zeros(rows)?,
            slots: self.stream.alloc_zeros(rows)?,
        })
    }

    pub fn generate_batch(&mut self, prompts: &[Vec<u32>], new_tokens: usize) -> Result<BatchGeneration> {
        ensure!(self.use_mma, "batch decode needs the tensor core path");
        ensure!(prompts.len() == self.batch, "expected {} prompts", self.batch);
        let len = prompts[0].len();
        ensure!(len > 0 && new_tokens > 0, "empty prompt or nothing to generate");
        ensure!(prompts.iter().all(|p| p.len() == len), "batch prompts must have the same length");
        ensure!(len + new_tokens <= self.max_ctx, "prompt plus generation exceeds max_ctx");
        let mut bb = self.batch_buffers(self.batch)?;
        let started = Instant::now();
        self.stream.memcpy_htod(&[0i32], &mut self.buf.count)?;
        for (seq, p) in prompts.iter().enumerate() {
            self.seq = seq as i32;
            let prefilled = self.reset_linear_state().and_then(|_| self.prefill(p, false));
            self.seq = 0;
            prefilled?;
            self.first_token(&bb, seq)?;
        }
        let slots: Vec<i32> = (0..self.batch as i32).collect();
        self.stream.memcpy_htod(&slots, &mut bb.slots)?;
        self.stream.memcpy_htod(&vec![len as i32; self.batch], &mut bb.pos)?;
        self.stream.memcpy_htod(&[1i32], &mut self.buf.count)?;
        self.stream.synchronize()?;
        let prefill_secs = started.elapsed().as_secs_f64();
        self.stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let recorded = self.batch_step(&bb, self.batch);
        let graph = self.stream.end_capture(CUgraphInstantiate_flags(0))?;
        recorded?;
        let graph = graph.context("empty graph")?;
        graph.upload()?;
        self.stream.synchronize()?;
        let started = Instant::now();
        for _ in 1..new_tokens {
            graph.launch()?;
        }
        self.stream.synchronize()?;
        let decode_secs = started.elapsed().as_secs_f64();
        let history = self.stream.clone_dtoh(&bb.history)?;
        let tokens = history.chunks(self.max_ctx).map(|h| h[..new_tokens].iter().map(|&t| t as u32).collect()).collect();
        Ok(BatchGeneration { tokens, prefill_secs, decode_secs })
    }
}

const DECODE_CHUNK: usize = 16;

fn argmax_host(row: &[f32]) -> u32 {
    (0..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best }) as u32
}

pub fn cut_at_stop(tokens: &[u32], stop: &[u32]) -> (usize, bool) {
    match tokens.iter().position(|t| stop.contains(t)) {
        Some(i) => (i, true),
        None => (tokens.len(), false),
    }
}

#[cfg(test)]
mod tests {
    use super::{BlockUse, SmLimits, cut_at_stop, scan_beside_prep};

    const SM120: SmLimits = SmLimits { sms: 188, threads: 1536, regs: 65536, smem: 102400, blocks: 32 };

    #[test]
    fn the_27b_chunk_scan_fits_beside_a_prep_block() {
        let scan = BlockUse { threads: 128, regs: 255, smem: 26624 };
        let prep = BlockUse { threads: 256, regs: 128, smem: 50176 };
        assert!(scan_beside_prep(SM120, scan, 192, prep));
    }

    #[test]
    fn a_scan_that_crowds_out_prep_runs_after_it() {
        let prep = BlockUse { threads: 256, regs: 128, smem: 50176 };
        assert!(!scan_beside_prep(SM120, BlockUse { threads: 128, regs: 255, smem: 60000 }, 192, prep));
        assert!(!scan_beside_prep(SM120, BlockUse { threads: 128, regs: 255, smem: 26624 }, 4 * 188, prep));
        assert!(!scan_beside_prep(SmLimits { sms: 8, ..SM120 }, BlockUse { threads: 128, regs: 255, smem: 0 }, 192, prep));
    }

    #[test]
    fn generation_is_cut_before_the_first_stop_token() {
        assert_eq!(cut_at_stop(&[5, 6, 151645, 9, 9], &[151645, 151643]), (2, true));
        assert_eq!(cut_at_stop(&[5, 6], &[151645]), (2, false));
        assert_eq!(cut_at_stop(&[151643], &[151645, 151643]), (0, true));
        assert_eq!(cut_at_stop(&[1, 2, 3], &[]), (3, false));
    }
}
