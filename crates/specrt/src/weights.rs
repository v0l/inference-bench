use crate::codegen::{FP8_BLOCK, Q8_GROUP};
use crate::gguf::{DeviceRows, GgmlType, Gguf};
use crate::spec::{Block, Quant, Spec};
use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
#[cfg(unix)]
use memmap2::UncheckedAdvice;
use safetensors::tensor::Metadata;
use safetensors::{Dtype, SafeTensors};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub mod filed;

pub enum Matrix<'a> {
    Bf16(Cow<'a, [u16]>),
    Q8 { values: Vec<i8>, scales: Vec<f32> },
    Fp8 { values: Cow<'a, [u8]>, scales: Vec<f32> },
    Mxfp8 { codes: Cow<'a, [u8]>, scales: Vec<u8> },
    Fp4(crate::nvfp4::Fp4<'a>),
    Ggml(DeviceRows<'a>),
    Affine { affine: kir::dequant::Affine, cols: usize, words: Cow<'a, [u8]>, params: Vec<u8> },
}

pub struct Attn<'a> {
    pub qkv: Matrix<'a>,
    pub qkv_bias: Option<Vec<f32>>,
    pub o_bias: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub o: Matrix<'a>,
    pub extra: Vec<(String, Vec<f32>)>,
    pub packed: Vec<(String, Cow<'a, [u8]>)>,
}

pub struct Gdn<'a> {
    pub in_proj: Matrix<'a>,
    pub ba: Matrix<'a>,
    pub conv: Vec<f32>,
    pub neg_a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
    pub out: Matrix<'a>,
}

pub struct Described<'a> {
    pub in_proj: Matrix<'a>,
    pub out: Matrix<'a>,
    pub extra: Vec<(String, Vec<f32>)>,
}

pub enum Mixer<'a> {
    Attention(Attn<'a>),
    Linear(Gdn<'a>),
    Described(Described<'a>),
    None,
}

fn split_gate_up<T: Copy>(fused: &[T], row_len: usize, experts: usize, inter: usize, interleaved: bool) -> (Vec<T>, Vec<T>) {
    let (mut gate, mut up) = (Vec::with_capacity(fused.len() / 2), Vec::with_capacity(fused.len() / 2));
    for e in 0..experts {
        let rows = &fused[e * 2 * inter * row_len..(e + 1) * 2 * inter * row_len];
        for r in 0..2 * inter {
            let into = if interleaved {
                if r % 2 == 0 { &mut gate } else { &mut up }
            } else if r < inter {
                &mut gate
            } else {
                &mut up
            };
            into.extend_from_slice(&rows[r * row_len..(r + 1) * row_len]);
        }
    }
    (gate, up)
}

pub enum Stacked {
    Bf16(Vec<u16>),
    Fp4 { packed: Vec<u8>, scales: Vec<u8>, inv_global: Vec<f32>, input_global: f32 },
    Fp8 { values: Vec<u8>, grid: Vec<f32> },
    Block { packed: Vec<u8>, scales: Vec<u8> },
    Ggml { data: Vec<u8>, tables: Vec<u32> },
    Trellis { tiles: Vec<u8>, slots: Vec<u16>, shared: Vec<u16> },
    Filed(filed::FiledStack),
}

fn pair1_pages(pack: &crate::basalt::Pack, experts: &[crate::basalt::Expert]) -> Result<[Vec<filed::Component>; 3]> {
    use filed::{Component, Form, Page};
    let strides = pack.pair1_strides()?;
    let mut out: [(Vec<Page>, Vec<Page>, usize); 3] = Default::default();
    for expert in experts {
        for ((linear, stride), (tiles, slots, per_slot)) in pack.pair1_packed(expert)?.into_iter().zip(strides).zip(&mut out) {
            tiles.push(Page::stored(pack, linear.tiles, Form::Padded)?);
            let slot = linear.trellis.scale_slot(&crate::basalt::halves(linear.suh), &crate::basalt::halves(linear.svh));
            let mut slot = crate::basalt::halves(&slot);
            kir::trellis::place_slot(&mut slot, stride).map_err(anyhow::Error::msg)?;
            *per_slot = slot.len() * 2;
            slots.push(Page::Held(slot.iter().flat_map(|v| v.to_le_bytes()).collect()));
        }
    }
    let mut strides = strides.into_iter();
    Ok(out.map(|(tiles, slots, per_slot)| {
        let stride = strides.next().unwrap_or_default();
        vec![Component { per: stride, row: 0, pages: tiles }, Component { per: per_slot, row: 0, pages: slots }, Component { per: 0, row: 1, pages: Vec::new() }]
    }))
}

fn expert_rows(kind: crate::gguf::GgmlType, data: &[u8], rows: usize, cols: usize) -> Result<crate::gguf::DeviceRows<'static>> {
    let packed = crate::gguf::DeviceRows::pack(kind, data, rows, cols)?;
    Ok(crate::gguf::DeviceRows { parts: vec![Cow::Owned(packed.data().into_owned())], rows: packed.rows, cols })
}

pub fn pair1_stacks(pack: &crate::basalt::Pack, experts: &[crate::basalt::Expert]) -> Result<[Stacked; 3]> {
    let [gate, up, down] = pair1_pages(pack, experts)?;
    let made = |c: &[filed::Component]| filed::materialize(pack, filed::FiledKind::Trellis, c);
    Ok([made(&gate)?, made(&up)?, made(&down)?])
}

pub fn ggml_stack(g: &Gguf, name: &str, shared: Option<&str>, experts: usize, rows: usize, cols: usize, min_stride: usize) -> Result<Stacked> {
    let info = g.tensor(name).with_context(|| format!("{name} is not in the GGUF file"))?;
    ensure!(info.shape == [experts, rows, cols], "{name} has shape {:?}, expected {:?}", info.shape, [experts, rows, cols]);
    let all = g.data(info);
    let per = all.len() / experts;
    let mut packed: Vec<crate::gguf::DeviceRows> = (0..experts).map(|x| expert_rows(info.kind, &all[x * per..(x + 1) * per], rows, cols)).collect::<Result<_>>()?;
    if let Some(s) = shared {
        let si = g.tensor(s).with_context(|| format!("{s} is not in the GGUF file"))?;
        ensure!(si.shape == [rows, cols], "{s} has shape {:?}, expected {:?}", si.shape, [rows, cols]);
        packed.push(expert_rows(si.kind, g.data(si), rows, cols)?);
    }
    let routed = &packed[..experts];
    let stride = routed.iter().map(|p| p.len_bytes().next_multiple_of(16)).max().unwrap_or(16).max(min_stride);
    ensure!(stride / 16 < 1 << 29, "an expert of {stride} bytes is too large for the row table");
    let mut data = Vec::with_capacity(packed.iter().map(|p| p.len_bytes().next_multiple_of(16).max(stride)).sum());
    let mut tables = Vec::with_capacity((rows + 1) * packed.len());
    for p in &packed {
        let at = data.len();
        data.extend_from_slice(&p.data());
        data.resize(at + p.len_bytes().next_multiple_of(16).max(stride), 0);
        tables.extend_from_slice(&p.rows);
        tables.push((stride / 16) as u32);
    }
    Ok(Stacked::Ggml { data, tables })
}

pub fn ggml_stride(g: &Gguf, which: &str, rows: usize, cols: usize) -> Result<usize> {
    let mut stride = 16;
    for t in g.tensors.values() {
        let Some(rest) = t.name.strip_prefix("blk.") else { continue };
        let Some((_, tail)) = rest.split_once('.') else { continue };
        if tail == format!("ffn_{which}_exps.weight") || tail == format!("ffn_{which}_shexp.weight") {
            stride = stride.max(crate::gguf::DeviceRows::packed_len(t.kind, rows, cols)?.next_multiple_of(16));
        }
    }
    Ok(stride)
}

pub fn ggml_expert_row(data: &[u8], tables: &[u32], rows: usize, cols: usize, expert: usize, row: usize) -> Vec<f32> {
    let t = &tables[expert * (rows + 1)..(expert + 1) * (rows + 1)];
    let stride = t[rows] as usize * 16;
    let end = if expert + 1 == tables.len() / (rows + 1) { data.len() } else { (expert + 1) * stride };
    let one = crate::gguf::DeviceRows { parts: vec![Cow::Borrowed(&data[expert * stride..end])], rows: t[..rows].to_vec(), cols };
    one.row_f32(row)
}

pub struct MoeWeights {
    pub router: Vec<u16>,
    pub shared_gate: Option<Vec<f32>>,
    pub score_bias: Option<Vec<f32>>,
    pub image_bias: Option<Vec<f32>>,
    pub router_bias: Option<Vec<f32>>,
    pub gate_up_bias: Option<Vec<f32>>,
    pub down_bias: Option<Vec<f32>>,
    pub hash_table: Option<Vec<i32>>,
    pub norms: Option<ParallelNorms>,
    pub gate: Stacked,
    pub up: Stacked,
    pub down: Stacked,
    pub shared: Option<[Vec<u16>; 3]>,
}

pub struct ParallelNorms {
    pub router: Vec<f32>,
    pub input: Vec<f32>,
    pub expert_scale: Vec<f32>,
    pub post_dense: Vec<f32>,
    pub post_experts: Vec<f32>,
}

pub struct Layer<'a> {
    pub ln1: Vec<f32>,
    pub ln2: Vec<f32>,
    pub ln_pre_mlp: Option<Vec<f32>>,
    pub ln_post_mlp: Option<Vec<f32>>,
    pub mixer: Mixer<'a>,
    pub gate_up: Matrix<'a>,
    pub down: Matrix<'a>,
    pub moe: Option<MoeWeights>,
    pub hyper: Vec<Vec<f32>>,
    pub gated: Vec<Vec<(String, Vec<f32>)>>,
    pub prelude: Vec<(String, Vec<f32>)>,
    pub ple: Vec<(String, Vec<f32>)>,
    pub residual: Vec<Vec<f32>>,
    pub latent: Option<LatentWeights<'a>>,
}

pub struct LatentWeights<'a> {
    pub down: Matrix<'a>,
    pub up: Matrix<'a>,
    pub norm: Vec<f32>,
    pub shared_gate_up: Matrix<'a>,
    pub shared_down: Matrix<'a>,
}

pub struct Outside<'a> {
    pub embed: Cow<'a, [u16]>,
    pub norm: Vec<f32>,
    pub lm_head: Matrix<'a>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum NodeMatrix {
    Floats(Vec<f32>),
    Blocks(Vec<u8>),
}

impl NodeMatrix {
    pub fn floats(&self) -> Result<Vec<f32>> {
        match self {
            NodeMatrix::Floats(v) => Ok(v.clone()),
            NodeMatrix::Blocks(b) => {
                let (format, codes, scales) = crate::gguf::split_blocks(crate::gguf::MXFP8_BLOCKS, b)?.context("MXFP8 is a block type")?;
                Ok(format.decode_bf16(&codes, &scales)?.iter().map(|&v| bf16_to_f32(v)).collect())
            }
        }
    }
}

pub struct BlockLayerWeights {
    pub ln1: Vec<f32>,
    pub ln2: Vec<f32>,
    pub hyper: Vec<Vec<f32>>,
    pub extra: Vec<(String, Vec<f32>)>,
    pub matrices: Vec<(String, NodeMatrix)>,
    pub moe: Option<MoeWeights>,
}

pub struct BlockDraftWeights<L = BlockLayerWeights> {
    pub main_proj: NodeMatrix,
    pub main_norm: Vec<f32>,
    pub layers: Vec<L>,
    pub final_norm: Vec<f32>,
    pub markov_embed: Vec<f32>,
    pub markov_head: Vec<f32>,
    pub confidence: Vec<f32>,
}

pub struct MtpWeights<'a> {
    pub fc: Matrix<'a>,
    pub fc_hidden: Option<Matrix<'a>>,
    pub norm_embed: Vec<f32>,
    pub norm_hidden: Vec<f32>,
    pub layer: Layer<'a>,
    pub norm: Vec<f32>,
    pub mixer: Vec<(String, Vec<f32>)>,
}

pub fn hub_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("HF_HUB_CACHE") {
        return PathBuf::from(dir);
    }
    if let Some(home) = std::env::var_os("HF_HOME") {
        return PathBuf::from(home).join("hub");
    }
    dirs::home_dir().unwrap_or_default().join(".cache/huggingface/hub")
}

const INDEX: &str = "model.safetensors.index.json";
const SINGLE: &str = "model.safetensors";

pub fn find_checkpoint(repo: &str) -> Result<PathBuf> {
    let has = |dir: &Path| dir.join(INDEX).exists() || dir.join(SINGLE).exists();
    let local = Path::new(repo);
    if local.is_dir() {
        ensure!(has(local), "no {SINGLE} or {INDEX} in {repo}");
        return Ok(local.to_path_buf());
    }
    let snapshots = hub_dir().join(format!("models--{}", repo.replace('/', "--"))).join("snapshots");
    for entry in std::fs::read_dir(&snapshots).with_context(|| snapshots.display().to_string())? {
        let dir = entry?.path();
        if has(&dir) {
            return Ok(dir);
        }
    }
    bail!("no {SINGLE} or {INDEX} for {repo} under {}", snapshots.display())
}

struct Shard {
    map: Mmap,
    data_start: usize,
    meta: Metadata,
}

#[derive(Clone)]
struct StackedRow {
    shard: std::sync::Arc<Shard>,
    stored: String,
    row: usize,
}

pub struct Checkpoint {
    gguf: Option<std::sync::Arc<Gguf>>,
    shards: std::sync::Arc<Vec<Shard>>,
    names: std::sync::Arc<HashMap<String, (usize, String)>>,
    joined: std::sync::Arc<HashMap<String, Vec<String>>>,
    stacked: std::sync::Arc<HashMap<String, StackedRow>>,
    staged: Option<crate::loader::Batch>,
    cut: Option<std::sync::Arc<crate::tp::RankCut>>,
    owned: std::sync::Arc<std::sync::Mutex<Vec<Box<[u8]>>>>,
    quantized: std::sync::Arc<QuantStats>,
    quant_store: Option<std::sync::Arc<crate::quant_cache::Store>>,
    quant_writer: Option<std::sync::Arc<crate::quant_cache::Writer>>,
    pub files: Vec<PathBuf>,
    affine: std::sync::Arc<std::sync::OnceLock<Option<crate::affine_quant::AffinePlan>>>,
}

#[derive(Default)]
pub struct QuantStats {
    nanos: std::sync::atomic::AtomicU64,
    bytes: std::sync::atomic::AtomicU64,
    tensors: std::sync::atomic::AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Quantized {
    pub secs: f64,
    pub bf16_bytes: u64,
    pub tensors: u64,
}

impl QuantStats {
    fn record(&self, started: std::time::Instant, bf16_bytes: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        self.nanos.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        self.bytes.fetch_add(bf16_bytes as u64, Relaxed);
        self.tensors.fetch_add(1, Relaxed);
    }

    fn read(&self) -> Quantized {
        use std::sync::atomic::Ordering::Relaxed;
        Quantized { secs: self.nanos.load(Relaxed) as f64 / 1e9, bf16_bytes: self.bytes.load(Relaxed), tensors: self.tensors.load(Relaxed) }
    }
}

pub struct View<'a> {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: &'a [u8],
}

#[derive(Clone, Debug)]
pub struct HostTable {
    pub weight: String,
    pub name: String,
    pub index: String,
    pub row_bytes: usize,
    pub rows: usize,
    pub pack: Option<PackRows>,
}

#[derive(Clone, Debug)]
pub struct PackRows {
    pub tensor: String,
    pub first: usize,
    pub scale: bool,
}

fn pack_row(kind: GgmlType, scale: bool, row: &[u8], out: &mut [u8]) -> Result<()> {
    let Some((format, codes, scales)) = crate::gguf::split_blocks(kind, row)? else {
        out[..row.len()].copy_from_slice(row);
        out[row.len()..].fill(0);
        return Ok(());
    };
    if scale {
        out.copy_from_slice(&scales);
    } else if format.elem == crate::dequant::Elem::E4m3 {
        out.copy_from_slice(&codes);
    } else {
        for (pair, c) in out.chunks_exact_mut(2).zip(codes) {
            pair[0] = f32_to_e4m3(crate::nvfp4::e2m1_to_f32(c & 0xf));
            pair[1] = f32_to_e4m3(crate::nvfp4::e2m1_to_f32(c >> 4));
        }
    }
    Ok(())
}

fn padded_mxfp4(data: &[u8], cols: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let (format, p, s) = crate::gguf::split_blocks(GgmlType::Other(crate::basalt::MXFP4_TYPE), data)?.context("MXFP4 is a block type")?;
    let padded = format.padded_cols(cols);
    Ok((format.pad_rows(&p, cols / 2, padded / 2), format.pad_rows(&s, cols / format.group, padded / format.group)))
}

pub fn mxfp4_stacks(pack: &crate::basalt::Pack, experts: &[crate::basalt::Expert]) -> Result<[Stacked; 3]> {
    let [gate, up, down] = mxfp4_pages(pack, experts)?;
    let made = |c: &[filed::Component]| filed::materialize(pack, filed::FiledKind::Block, c);
    Ok([made(&gate)?, made(&up)?, made(&down)?])
}

fn mxfp4_pages(pack: &crate::basalt::Pack, experts: &[crate::basalt::Expert]) -> Result<[Vec<filed::Component>; 3]> {
    use filed::{Component, Form, Page};
    let kind = GgmlType::Other(crate::basalt::MXFP4_TYPE);
    let arch = pack.metadata()["general.architecture"].as_str().context("the pack has no architecture")?;
    let dim = |k: &str| pack.metadata()[format!("{arch}.{k}")].as_u64().map(|v| v as usize).with_context(|| format!("the pack has no {arch}.{k}"));
    let (hidden, inter) = (dim("embedding_length")?, dim("expert_feed_forward_length")?);
    let shapes = [(inter, hidden), (inter, hidden), (hidden, inter)];
    let format = crate::dequant::MXFP4;
    let mut out: [(Vec<Page>, Vec<Page>); 3] = Default::default();
    for expert in experts {
        let types = [expert.gate_up, expert.up, expert.down];
        ensure!(types.iter().all(|&t| GgmlType::from_id(t) == kind), "layer {} expert {} has tensor types {types:?}, not MXFP4", expert.layer, expert.expert);
        let mut blob = pack.expert(expert)?;
        for ((rows, cols), (packed, scales)) in shapes.into_iter().zip(&mut out) {
            let bytes = rows * kind.row_bytes(cols)?;
            ensure!(blob.len() >= bytes, "layer {} expert {} is shorter than its matrices", expert.layer, expert.expert);
            let (matrix, rest) = blob.split_at(bytes);
            blob = rest;
            packed.push(Page::stored(pack, matrix, Form::Packed { cols })?);
            scales.push(Page::stored(pack, matrix, Form::Scales { cols })?);
        }
        ensure!(blob.is_empty(), "layer {} expert {} has {} bytes beyond its matrices", expert.layer, expert.expert, blob.len());
    }
    let mut shapes = shapes.into_iter();
    Ok(out.map(|(packed, scales)| {
        let (rows, cols) = shapes.next().unwrap_or_default();
        let padded = format.padded_cols(cols);
        vec![Component { per: rows * padded / 2, row: usize::MAX, pages: packed }, Component { per: rows * padded / format.group, row: usize::MAX, pages: scales }]
    }))
}

pub struct CheckpointRows {
    ck: Checkpoint,
    table: HostTable,
}

impl CheckpointRows {
    pub fn new(ck: Checkpoint, table: HostTable) -> Self {
        CheckpointRows { ck, table }
    }
}

impl crate::rowcache::RowSource for CheckpointRows {
    fn rows(&self) -> usize {
        self.table.rows
    }

    fn row_bytes(&self) -> usize {
        self.table.row_bytes
    }

    fn read_row(&self, id: usize, out: &mut [u8]) -> Result<()> {
        self.ck.host_row(&self.table, id, out)
    }
}

pub struct StoredParts<'a> {
    pub elem: usize,
    pub parts: Vec<Cow<'a, [u8]>>,
}

fn row_shard(name: &str) -> Option<(String, usize)> {
    let at = name.find(".shard_")?;
    let rest = &name[at + ".shard_".len()..];
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return None;
    }
    let index = rest[..digits].parse().ok()?;
    if digits == rest.len() {
        return Some((name[..at].to_string(), index));
    }
    let leaf = rest[digits..].strip_prefix('.')?;
    if leaf.is_empty() {
        return None;
    }
    Some((format!("{}.{leaf}", &name[..at]), index))
}

fn join_row_shards(names: &HashMap<String, (usize, String)>) -> HashMap<String, Vec<String>> {
    joined_names(names.keys(), |n| names.contains_key(n))
}

pub fn joined_names<'a>(names: impl Iterator<Item = &'a String>, stored: impl Fn(&str) -> bool) -> HashMap<String, Vec<String>> {
    let mut groups: HashMap<String, Vec<(usize, String)>> = HashMap::new();
    for name in names {
        if let Some((whole, i)) = row_shard(name) {
            groups.entry(whole).or_default().push((i, name.clone()));
        }
    }
    groups
        .into_iter()
        .filter_map(|(whole, mut parts)| {
            parts.sort_unstable();
            let complete = parts.iter().enumerate().all(|(k, (i, _))| k == *i) && !stored(&whole);
            complete.then(|| (whole, parts.into_iter().map(|(_, n)| n).collect()))
        })
        .collect()
}

fn shard_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let diffusers = ["diffusion_pytorch_model.safetensors.index.json", "diffusion_pytorch_model.safetensors"];
    let (index_name, single_name) =
        if !dir.join(INDEX).exists() && !dir.join(SINGLE).exists() && (dir.join(diffusers[0]).exists() || dir.join(diffusers[1]).exists()) { (diffusers[0], diffusers[1]) } else { (INDEX, SINGLE) };
    let index = dir.join(index_name);
    if !index.exists() {
        return Ok(vec![dir.join(single_name)]);
    }
    let text = std::fs::read_to_string(&index).with_context(|| index.display().to_string())?;
    let json: serde_json::Value = serde_json::from_str(&text).with_context(|| index.display().to_string())?;
    let map = json["weight_map"].as_object().with_context(|| format!("{} has no weight_map", index.display()))?;
    let mut files: Vec<&str> = map.values().filter_map(|v| v.as_str()).collect();
    files.sort_unstable();
    files.dedup();
    ensure!(!files.is_empty(), "{} names no shards", index.display());
    Ok(files.into_iter().map(|f| dir.join(f)).collect())
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self> {
        if crate::gguf::holds_gguf_tables(dir) {
            return Ok(Self::of_gguf(Gguf::open(dir)?, vec![dir.to_path_buf()]));
        }
        let files = shard_files(dir)?;
        let mut shards = Vec::with_capacity(files.len());
        let mut names = HashMap::new();
        for (i, path) in files.iter().enumerate() {
            let file = std::fs::File::open(path).with_context(|| path.display().to_string())?;
            let map = unsafe { Mmap::map(&file)? };
            let (header, meta) = SafeTensors::read_metadata(&map).with_context(|| path.display().to_string())?;
            for name in meta.tensors().into_keys() {
                if let Some((prev, _)) = names.insert(name.clone(), (i, name.clone())) {
                    bail!("{name} is in both {} and {}", files[prev].display(), path.display());
                }
            }
            shards.push(Shard { map, data_start: 8 + header, meta });
        }
        let joined = std::sync::Arc::new(join_row_shards(&names));
        Ok(Checkpoint {
            gguf: None,
            shards: std::sync::Arc::new(shards),
            names: std::sync::Arc::new(names),
            joined,
            stacked: Default::default(),
            staged: None,
            cut: None,
            owned: Default::default(),
            quantized: Default::default(),
            quant_store: None,
            quant_writer: None,
            files,
            affine: Default::default(),
        })
    }

    fn of_gguf(gguf: Gguf, files: Vec<PathBuf>) -> Checkpoint {
        Checkpoint {
            gguf: Some(std::sync::Arc::new(gguf)),
            shards: Default::default(),
            names: Default::default(),
            joined: Default::default(),
            stacked: Default::default(),
            staged: None,
            cut: None,
            owned: Default::default(),
            quantized: Default::default(),
            quant_store: None,
            quant_writer: None,
            files,
            affine: Default::default(),
        }
    }

    pub fn drafter(&self) -> Result<Option<Checkpoint>> {
        let Some(g) = &self.gguf else { return Ok(None) };
        Ok(g.drafter()?.map(|d| Self::of_gguf(d, self.files.clone())))
    }

    pub fn for_rank(&self, cut: crate::tp::RankCut) -> Result<Checkpoint> {
        ensure!(self.gguf.as_ref().is_none_or(|g| g.pack().is_some()), "tp does not slice GGUF checkpoints");
        Ok(Checkpoint { cut: Some(std::sync::Arc::new(cut)), owned: Default::default(), ..self.with_staged(None) })
    }

    pub fn rank_cut(&self) -> Option<&crate::tp::RankCut> {
        self.cut.as_deref()
    }

    fn keep(&self, bytes: Vec<u8>) -> &[u8] {
        let boxed = bytes.into_boxed_slice();
        let (ptr, len) = (boxed.as_ptr(), boxed.len());
        self.owned.lock().unwrap().push(boxed);
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }

    pub fn for_repo(repo: &str) -> Result<Self> {
        if crate::gguf::holds_gguf_tables(repo) {
            return Self::open(Path::new(repo));
        }
        Self::open(&find_checkpoint(repo)?)
    }

    pub fn renamed(mut self, rules: &std::collections::BTreeMap<String, String>) -> Checkpoint {
        if rules.is_empty() || self.gguf.is_some() {
            return self;
        }
        let mut names = HashMap::new();
        for (name, at) in self.names.iter() {
            let mut public = name.clone();
            for (from, to) in rules {
                public = crate::weights::rename(&public, from, to);
            }
            names.insert(public, at.clone());
        }
        self.joined = std::sync::Arc::new(join_row_shards(&names));
        self.names = std::sync::Arc::new(names);
        self
    }

    pub fn with_stacked(mut self, spec: &crate::spec::Spec) -> Result<Self> {
        let Some(s) = &spec.stacked else { return Ok(self) };
        let path = self.files.first().and_then(|f| f.parent()).context("the checkpoint has no folder")?.join(&s.file);
        let file = std::fs::File::open(&path).with_context(|| path.display().to_string())?;
        let map = unsafe { Mmap::map(&file)? };
        let (header, meta) = SafeTensors::read_metadata(&map).with_context(|| path.display().to_string())?;
        let shard = std::sync::Arc::new(Shard { map, data_start: 8 + header, meta });
        let layers: Vec<usize> = spec.attention.layer_values.get(&s.only).into_iter().flatten().enumerate().filter(|(_, v)| **v != 0.0).map(|(l, _)| l).collect();
        let root = self.root();
        let mut rows = HashMap::new();
        for (stored, info) in shard.meta.tensors() {
            let Some(name) = stored.strip_prefix(&s.prefix) else { continue };
            ensure!(info.shape.first() == Some(&layers.len()), "{stored} in {} has shape {:?}, the config names {} layers for it", path.display(), info.shape, layers.len());
            for (row, layer) in layers.iter().enumerate() {
                rows.insert(format!("{root}.layers.{layer}.{}.{name}", s.module), StackedRow { shard: shard.clone(), stored: stored.clone(), row });
            }
        }
        self.stacked = std::sync::Arc::new(rows);
        Ok(self)
    }

    pub fn has(&self, name: &str) -> bool {
        if self.stacked.contains_key(name) {
            return true;
        }
        match &self.gguf {
            Some(g) => g.constant(name).is_some() || matches!(g.projected(name), Ok(Some(_))) || g.tensor_for_hf(name).is_some_and(|n| g.tensors.contains_key(&n)),
            None => self.names.contains_key(name) || self.joined.contains_key(name),
        }
    }

    pub fn parts(&self, name: &str) -> Vec<String> {
        match self.joined.get(name) {
            Some(parts) => parts.clone(),
            None => vec![name.to_string()],
        }
    }

    pub fn is_part(&self, name: &str) -> bool {
        row_shard(name).is_some_and(|(whole, _)| self.joined.contains_key(&whole))
    }

    pub fn joined(&self) -> Vec<String> {
        let mut out: Vec<String> = self.joined.keys().cloned().collect();
        out.sort();
        out
    }

    pub fn dtype_of(&self, name: &str) -> Result<Dtype> {
        let first = &self.parts(name)[0];
        let (i, stored) = self.names.get(first).with_context(|| format!("{name} is not in the checkpoint"))?;
        Ok(self.shards[*i].meta.info(stored).context("tensor info")?.dtype)
    }

    fn joined_info(&self, name: &str, parts: &[String]) -> Result<(Dtype, Vec<usize>)> {
        let mut rows = 0;
        let mut head: Option<(Dtype, Vec<usize>)> = None;
        for part in parts {
            let (i, stored) = self.names.get(part).with_context(|| format!("{part} is not in the checkpoint"))?;
            let info = self.shards[*i].meta.info(stored).context("tensor info")?;
            ensure!(!info.shape.is_empty(), "{part} is a scalar and cannot be joined along rows");
            rows += info.shape[0];
            match &head {
                None => head = Some((info.dtype, info.shape[1..].to_vec())),
                Some((dtype, tail)) => {
                    ensure!(*dtype == info.dtype && tail[..] == info.shape[1..], "{part} is {:?} {:?}, unlike the first part of {name} ({dtype:?} [_, {tail:?}])", info.dtype, info.shape)
                }
            }
        }
        let (dtype, tail) = head.with_context(|| format!("{name} has no parts"))?;
        Ok((dtype, std::iter::once(rows).chain(tail).collect()))
    }

    pub fn view(&self, name: &str) -> Result<View<'_>> {
        let full = self.full_view(name)?;
        let Some(cut) = self.cut.as_deref() else { return Ok(full) };
        let Some(rule) = cut.rule(name, &full.shape)? else { return Ok(full) };
        let elem = full.dtype.bitsize() / 8;
        let (shape, bytes) = crate::tp::cut_bytes(full.data, &full.shape, elem, &rule).with_context(|| format!("slicing {name} for rank {}", cut.rank))?;
        Ok(View {
            dtype: full.dtype,
            shape,
            data: match bytes {
                std::borrow::Cow::Borrowed(b) => b,
                std::borrow::Cow::Owned(v) => self.keep(v),
            },
        })
    }

    fn rank_rule(&self, name: &str, shape: &[usize]) -> Result<Option<crate::tp::Cut>> {
        self.cut.as_deref().map_or(Ok(None), |c| c.rule(name, shape))
    }

    fn rank_shape(&self, name: &str) -> Result<Vec<usize>> {
        let mut shape = self.shape_of(name)?;
        match self.rank_rule(name, &shape)? {
            Some(crate::tp::Cut::Rows(r)) => shape[0] = r.iter().map(|r| r.len()).sum(),
            Some(crate::tp::Cut::Cols(c)) => shape[1] = c.len(),
            _ => {}
        }
        Ok(shape)
    }

    pub fn shape_of(&self, name: &str) -> Result<Vec<usize>> {
        if let Some(g) = &self.gguf {
            let info = g.tensor_for_hf(name).and_then(|n| g.tensor(&n)).with_context(|| format!("{name} is not in the GGUF file"))?;
            return Ok(info.shape.clone());
        }
        if let Some(parts) = self.joined.get(name) {
            return Ok(self.joined_info(name, parts)?.1);
        }
        let (i, stored) = self.names.get(name).with_context(|| format!("{name} is not in the checkpoint"))?;
        Ok(self.shards[*i].meta.info(stored).context("tensor info")?.shape.clone())
    }

    fn full_view(&self, name: &str) -> Result<View<'_>> {
        if let Some(s) = self.stacked.get(name) {
            let info = s.shard.meta.info(&s.stored).context("tensor info")?;
            let (from, to) = info.data_offsets;
            let row = (to - from) / info.shape[0];
            let at = s.shard.data_start + from + s.row * row;
            return Ok(View { dtype: info.dtype, shape: info.shape[1..].to_vec(), data: &s.shard.map[at..at + row] });
        }
        if let Some(parts) = self.joined.get(name) {
            let (dtype, shape) = self.joined_info(name, parts)?;
            let mut bytes = Vec::new();
            for part in parts {
                bytes.extend_from_slice(self.full_view(part)?.data);
            }
            return Ok(View { dtype, shape, data: self.keep(bytes) });
        }
        let (i, stored) = self.names.get(name).with_context(|| format!("{name} is not in the checkpoint"))?;
        crate::quant_cache::note_read(name);
        let shard = &self.shards[*i];
        let info = shard.meta.info(stored).context("tensor info")?;
        let (from, to) = info.data_offsets;
        let data = match self.staged.as_ref().and_then(|b| b.get(name)) {
            Some(staged) => staged,
            None => &shard.map[shard.data_start + from..shard.data_start + to],
        };
        Ok(View { dtype: info.dtype, shape: info.shape.clone(), data })
    }

    pub fn extents(&self, names: &[String]) -> Result<Vec<crate::loader::Item>> {
        let mut items = Vec::with_capacity(names.len());
        for name in names {
            let (file, stored) = self.names.get(name).with_context(|| format!("{name} is not in the checkpoint"))?;
            let file = *file;
            let shard = &self.shards[file];
            let (from, to) = shard.meta.info(stored).context("tensor info")?.data_offsets;
            items.push(crate::loader::Item { name: name.clone(), file, offset: (shard.data_start + from) as u64, len: (to - from) as u64 });
        }
        items.sort_by_key(|i| (i.file, i.offset));
        Ok(items)
    }

    pub fn quant_config(&self) -> Result<Option<serde_json::Value>> {
        let Some(dir) = self.files.first().and_then(|f| f.parent()).filter(|_| self.gguf.is_none()) else { return Ok(None) };
        let read = |name: &str| -> Result<Option<serde_json::Value>> {
            let path = dir.join(name);
            if !path.is_file() {
                return Ok(None);
            }
            let text = std::fs::read_to_string(&path).with_context(|| path.display().to_string())?;
            Ok(Some(serde_json::from_str(&text).with_context(|| path.display().to_string())?))
        };
        if let Some(q) = read("hf_quant_config.json")? {
            let producer = q.get("producer").and_then(|p| p.get("name")).cloned();
            let mut inner = q.get("quantization").filter(|v| v.is_object()).cloned().unwrap_or(q);
            if let (Some(name), Some(map)) = (producer, inner.as_object_mut()) {
                map.entry("quant_method").or_insert(name);
            }
            return Ok(Some(inner));
        }
        Ok(read("config.json")?.and_then(|c| c.get("quantization_config").or_else(|| c.get("text_config")?.get("quantization_config")).cloned()))
    }

    pub fn quant_map(&self) -> Result<crate::quant_map::QuantMap> {
        match self.quant_config()? {
            Some(q) => crate::quant_map::QuantMap::from_quant_config(&q),
            None => Ok(Default::default()),
        }
    }

    pub fn check_quant_layout(&self, map: &crate::quant_map::QuantMap) -> Result<()> {
        if map.is_empty() {
            return Ok(());
        }
        let mut tensors = std::collections::BTreeMap::new();
        for (name, (i, stored)) in self.names.iter() {
            let info = self.shards[*i].meta.info(stored).context("tensor info")?;
            tensors.insert(name.clone(), crate::quant_map::Tensor { dtype: info.dtype, shape: info.shape.clone() });
        }
        map.check_layout(&tensors)
    }

    pub fn names_under(&self, prefix: &str) -> Vec<String> {
        self.names.keys().filter(|n| n.starts_with(prefix)).cloned().collect()
    }

    pub fn tensor_names(&self, wanted: &[String]) -> Vec<String> {
        wanted.iter().filter(|n| self.names.contains_key(*n)).cloned().collect()
    }

    pub fn is_safetensors(&self) -> bool {
        self.gguf.is_none()
    }

    pub fn has_staged(&self) -> bool {
        self.staged.is_some()
    }

    pub fn release_names(&self, names: &[String]) {
        let page = 4096usize;
        for name in names {
            let Some((i, stored)) = self.names.get(name) else { continue };
            let sh = &self.shards[*i];
            let Ok(info) = sh.meta.info(stored).context("tensor info") else { continue };
            let (from, to) = info.data_offsets;
            #[cfg(unix)]
            {
                let start = (sh.data_start + from).div_ceil(page) * page;
                let end = (sh.data_start + to) / page * page;
                if end > start {
                    let _ = unsafe { sh.map.unchecked_advise_range(UncheckedAdvice::DontNeed, start, end - start) };
                }
            }
            #[cfg(not(unix))]
            let _ = (sh, from, to, page);
        }
    }

    #[cfg(not(unix))]
    pub fn resident_fraction(&self) -> f64 {
        0.0
    }

    #[cfg(unix)]
    pub fn resident_fraction(&self) -> f64 {
        let page = 4096usize;
        let (mut resident, mut total) = (0usize, 0usize);
        for sh in self.shards.iter() {
            let len = sh.map.len();
            if len == 0 {
                continue;
            }
            let mut vec = vec![0u8; len.div_ceil(page)];
            let ok = unsafe { libc::mincore(sh.map.as_ptr() as *mut libc::c_void, len, vec.as_mut_ptr() as *mut _) } == 0;
            if !ok {
                return 0.0;
            }
            resident += vec.iter().filter(|&&b| b & 1 == 1).count();
            total += vec.len();
        }
        if total == 0 { 0.0 } else { resident as f64 / total as f64 }
    }

    pub fn cached(&self, opts: &crate::loader::LoaderOptions) -> bool {
        opts.skip_cached && self.is_safetensors() && self.resident_fraction() >= 0.8
    }

    pub fn with_staged(&self, batch: Option<crate::loader::Batch>) -> Checkpoint {
        Checkpoint {
            gguf: self.gguf.clone(),
            shards: self.shards.clone(),
            names: self.names.clone(),
            joined: self.joined.clone(),
            stacked: self.stacked.clone(),
            staged: batch,
            cut: self.cut.clone(),
            owned: Default::default(),
            quantized: self.quantized.clone(),
            quant_store: self.quant_store.clone(),
            quant_writer: self.quant_writer.clone(),
            files: self.files.clone(),
            affine: self.affine.clone(),
        }
    }

    pub fn with_quant_cache(mut self, attached: crate::quant_cache::Attached) -> Checkpoint {
        match attached {
            crate::quant_cache::Attached::Off => {}
            crate::quant_cache::Attached::Hit(store) => self.quant_store = Some(std::sync::Arc::new(store)),
            crate::quant_cache::Attached::Miss(writer) => self.quant_writer = Some(std::sync::Arc::new(writer)),
        }
        self
    }

    pub fn quant_store(&self) -> Option<&crate::quant_cache::Store> {
        self.quant_store.as_deref()
    }

    pub fn quant_writer(&self) -> Option<&crate::quant_cache::Writer> {
        self.quant_writer.as_deref()
    }

    fn cached_matrix(&self, what: &str) -> Result<Option<Matrix<'_>>> {
        let Some(store) = &self.quant_store else { return Ok(None) };
        for q in [Quant::Nvfp4G16, Quant::Fp8Channel] {
            if let Some(m) = store.matrix(what, q)? {
                return Ok(Some(m));
            }
        }
        Ok(None)
    }

    pub fn quantized(&self) -> Quantized {
        self.quantized.read()
    }

    fn served<'s>(&'s self, spec: &Spec, raw: impl FnOnce() -> Result<Raw<'s>>, quant: Quant, what: &str, search: bool) -> Result<Matrix<'s>> {
        let quantizes = spec.quantized_at_load() && matches!(quant, Quant::Nvfp4G16 | Quant::Fp8Channel);
        if quantizes && let Some(m) = self.cached_matrix(what)? {
            return Ok(m);
        }
        let recording = quantizes && self.quant_writer.is_some();
        let (raw, sources) = if recording { crate::quant_cache::recording(raw) } else { (raw(), Vec::new()) };
        let raw = raw?;
        let Raw::Bf16 { w, cols } = &raw else { return raw.into_matrix(quant, what) };
        if !quantizes {
            return raw.into_matrix(quant, what);
        }
        let started = std::time::Instant::now();
        let m = match (quant, search) {
            (Quant::Nvfp4G16, true) => Matrix::Fp4(crate::quantize::nvfp4_search(w, *cols)),
            (Quant::Nvfp4G16, false) => Matrix::Fp4(quantize_nvfp4(w, *cols)),
            (_, true) => {
                let (values, scales) = crate::quantize::fp8_channel_search(w, *cols);
                Matrix::Fp8 { values: Cow::Owned(values), scales }
            }
            (_, false) => {
                let (values, scales) = quantize_fp8_channel(w, *cols);
                Matrix::Fp8 { values: Cow::Owned(values), scales }
            }
        };
        self.quantized.record(started, w.len() * 2);
        if let Some(writer) = &self.quant_writer {
            writer.stage(what, &m, sources);
        }
        Ok(m)
    }

    pub fn release(&self) {
        if let Some(g) = &self.gguf {
            g.release();
        }
        for s in self.shards.iter() {
            #[cfg(unix)]
            let _ = unsafe { s.map.unchecked_advise(UncheckedAdvice::DontNeed) };
            #[cfg(not(unix))]
            let _ = &s.map;
        }
    }

    pub fn root(&self) -> &'static str {
        if self.gguf.is_some() {
            "model"
        } else if self.has("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else if self.has("language_model.model.embed_tokens.weight") {
            "language_model.model"
        } else {
            "model"
        }
    }

    fn shaped(&self, name: &str, shape: &[usize]) -> Result<View<'_>> {
        let v = self.view(name)?;
        ensure!(v.shape == shape, "{name} has shape {:?}, expected {shape:?}", v.shape);
        Ok(v)
    }

    pub fn affine_plan(&self) -> Result<Option<&crate::affine_quant::AffinePlan>> {
        if self.affine.get().is_none() {
            let plan = match self.files.first().and_then(|f| f.parent()).filter(|_| self.gguf.is_none()).map(|d| d.join("config.json")).filter(|p| p.is_file()) {
                Some(path) => {
                    let config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).with_context(|| path.display().to_string())?)?;
                    let family = crate::family::Registry::embedded().describing()?;
                    crate::affine_quant::AffinePlan::from_config(&family.quantization, &config)?
                }
                None => None,
            };
            let _ = self.affine.set(plan);
        }
        Ok(self.affine.get().and_then(Option::as_ref))
    }

    fn affine_raw(&self, weight: &str, rows: usize, cols: usize) -> Result<Option<Raw<'_>>> {
        let Some(module) = weight.strip_suffix(".weight") else { return Ok(None) };
        let (scales, biases) = (format!("{module}.scales"), format!("{module}.biases"));
        if self.gguf.is_some() || !self.has(&scales) || self.dtype_of(weight)? != Dtype::U32 {
            return Ok(None);
        }
        let plan = self.affine_plan()?.with_context(|| format!("{module} has scales but config.json has no quantization"))?;
        let q = plan.module(module).with_context(|| format!("{module} stores scales but config.json leaves it unquantised"))?;
        let info = |name: &str| -> Result<crate::quant_map::Tensor> {
            let v = self.view(name)?;
            Ok(crate::quant_map::Tensor { dtype: v.dtype, shape: v.shape })
        };
        let have_biases = self.has(&biases);
        let bias_info = if have_biases { Some(info(&biases)?) } else { None };
        let m = crate::affine_quant::read_matrix(module, q, &info(weight)?, &info(&scales)?, bias_info.as_ref())?;
        ensure!(m.rows == rows && m.cols == cols, "{weight} holds {}x{} values, expected {rows}x{cols}", m.rows, m.cols);
        let to_f32 = |name: &str| -> Result<Vec<f32>> {
            let v = self.view(name)?;
            Ok(match v.dtype {
                Dtype::F32 => v.data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
                Dtype::F16 => v.data.as_chunks::<2>().0.iter().map(|b| f16_to_f32(u16::from_le_bytes(*b))).collect(),
                _ => v.data.as_chunks::<2>().0.iter().map(|b| bf16_to_f32(u16::from_le_bytes(*b))).collect(),
            })
        };
        let s = to_f32(&scales)?;
        let b = if have_biases { Some(to_f32(&biases)?) } else { None };
        let groups = m.affine.groups(cols);
        let mut params = Vec::with_capacity(s.len() * 4 * if have_biases { 2 } else { 1 });
        for r in 0..rows {
            params.extend(s[r * groups..(r + 1) * groups].iter().flat_map(|v| v.to_le_bytes()));
            if let Some(b) = &b {
                params.extend(b[r * groups..(r + 1) * groups].iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        let affine = kir::dequant::Affine { scale: kir::Scalar::F32, bias: have_biases.then_some(kir::Scalar::F32), ..m.affine };
        Ok(Some(Raw::Affine { affine, cols, words: Cow::Borrowed(self.view(weight)?.data), params }))
    }

    pub fn bf16(&self, name: &str, shape: &[usize]) -> Result<Cow<'_, [u16]>> {
        if let Some(g) = &self.gguf {
            return Ok(Cow::Owned(self.gguf_f32(g, name, shape)?.into_iter().map(f32_to_bf16).collect()));
        }
        if shape.len() == 2
            && let Some(raw) = self.affine_raw(name, shape[0], shape[1])?
        {
            return match raw.dequantized() {
                Raw::Bf16 { w, .. } => Ok(w),
                _ => bail!("{name} did not dequantise to bf16"),
            };
        }
        let v = self.shaped(name, shape)?;
        let pairs = || v.data.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes([b[0], b[1]]));
        Ok(match v.dtype {
            Dtype::BF16 if cfg!(target_endian = "little") && v.data.as_ptr().align_offset(2) == 0 => Cow::Borrowed(unsafe { std::slice::from_raw_parts(v.data.as_ptr().cast(), v.data.len() / 2) }),
            Dtype::BF16 => Cow::Owned(pairs().collect()),
            Dtype::F16 => Cow::Owned(pairs().map(|h| f32_to_bf16(f16_to_f32(h))).collect()),
            Dtype::F32 => Cow::Owned(v.data.as_chunks::<4>().0.iter().map(|b| f32_to_bf16(f32::from_le_bytes(*b))).collect()),
            Dtype::F8_E4M3 if shape.len() == 2 && (self.has(&format!("{name}_scale")) || self.has(&format!("{name}_scale_inv")) || self.block_scale(name).is_some()) => {
                match self.raw(name, shape[0], shape[1])?.dequantized() {
                    Raw::Bf16 { w, .. } => w,
                    _ => bail!("{name} did not decode to bf16"),
                }
            }
            Dtype::F8_E4M3 => bail!("{name} is FP8; use quant = \"fp8_block128\""),
            other => bail!("{name} is {other:?}, expected bf16, f16 or f32"),
        })
    }

    pub fn f32_values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.floats(name, shape)
    }

    fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        if let Some(g) = &self.gguf {
            return self.gguf_f32(g, name, shape);
        }
        let v = self.shaped(name, shape)?;
        match v.dtype {
            Dtype::F32 => Ok(v.data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()),
            Dtype::F16 => Ok(v.data.as_chunks::<2>().0.iter().map(|b| f16_to_f32(u16::from_le_bytes(*b))).collect()),
            Dtype::F8_E4M3 if v.shape.len() == 2 => Ok(self.bf16(name, &v.shape.clone())?.iter().map(|&b| bf16_to_f32(b)).collect()),
            _ => Ok(self.bf16(name, shape)?.iter().map(|&b| bf16_to_f32(b)).collect()),
        }
    }

    fn f32(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        self.floats(name, &[len])
    }

    fn flat(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let shape = match &self.gguf {
            Some(g) if g.constant(name).is_some() => vec![len],
            Some(_) => self.rank_shape(name)?,
            None => self.view(name)?.shape.clone(),
        };
        ensure!(shape.iter().product::<usize>() == len, "{name} has shape {shape:?}, expected {len} values");
        self.floats(name, &shape)
    }

    fn mxfp8_blocks(&self, name: &str, len: usize) -> Result<Cow<'_, [u8]>> {
        let g = self.gguf.as_ref().with_context(|| format!("{name} is not in a pack"))?;
        let shape = self.rank_shape(name)?;
        let (info, data) = self.gguf_rows(g, name, &shape)?;
        ensure!(info.kind == crate::gguf::MXFP8_BLOCKS && shape.iter().product::<usize>() == len, "{name} is {} {:?}, expected {len} MXFP8 values", info.kind.name(), info.shape);
        Ok(data)
    }

    fn block_scale(&self, weight: &str) -> Option<String> {
        let name = format!("{}.scale", weight.strip_suffix(".weight")?);
        (self.has(&name) && self.view(&name).is_ok_and(|v| v.dtype == Dtype::F8_E8M0)).then_some(name)
    }

    fn scale_rows(&self, weight: &str, scale: &str, rows: usize, cols: usize) -> Result<Vec<u8>> {
        let s = self.view(scale)?;
        let group = crate::dequant::MXFP8.group;
        ensure!(s.shape.len() == 2 && cols.is_multiple_of(group) && s.shape[1] == cols / group, "{scale} has shape {:?}, expected [_, {}] for {weight}", s.shape, cols / group);
        let sr = s.shape[0];
        ensure!(sr > 0 && rows.is_multiple_of(sr), "{scale} has {sr} scale rows for the {rows} rows of {weight}");
        let per = rows / sr;
        let width = s.shape[1];
        Ok((0..rows).flat_map(|r| s.data[r / per * width..(r / per + 1) * width].iter().copied()).collect())
    }

    fn decode_scaled_fp8(&self, weight: &str, scale: &str, rows: usize, cols: usize) -> Result<Vec<u16>> {
        let w = self.shaped(weight, &[rows, cols])?;
        let per_row = self.scale_rows(weight, scale, rows, cols)?;
        crate::dequant::MXFP8.decode_bf16(w.data, &per_row).with_context(|| weight.to_string())
    }

    fn raw(&self, weight: &str, rows: usize, cols: usize) -> Result<Raw<'_>> {
        if let Some(g) = &self.gguf {
            return self.gguf_raw(g, weight, rows, cols);
        }
        if let Some(module) = weight.strip_suffix(".weight")
            && self.is_fp4(module)
        {
            return Ok(Raw::Fp4(self.fp4(module, rows, cols)?));
        }
        if let Some(raw) = self.affine_raw(weight, rows, cols)? {
            return Ok(raw);
        }
        let v = self.view(weight)?;
        if v.dtype != Dtype::F8_E4M3 {
            return Ok(Raw::Bf16 { w: self.bf16(weight, &[rows, cols])?, cols });
        }
        ensure!(v.shape == [rows, cols], "{weight} has shape {:?}, expected {:?}", v.shape, [rows, cols]);
        if let Some(scale) = self.block_scale(weight) {
            return Ok(Raw::Bf16 { w: Cow::Owned(self.decode_scaled_fp8(weight, &scale, rows, cols)?), cols });
        }
        let kb = cols.div_ceil(FP8_BLOCK);
        let channel = format!("{weight}_scale");
        if self.has(&channel) && self.view(&channel)?.dtype == Dtype::U8 {
            let s = self.shaped(&channel, &[rows, cols / crate::dequant::MXFP8.group])?;
            let w = crate::dequant::MXFP8.decode_bf16(v.data, s.data).with_context(|| weight.to_string())?;
            return Ok(Raw::Bf16 { w: Cow::Owned(w), cols });
        }
        if self.has(&channel) && self.view(&channel)?.shape.len() == 4 {
            let grid = self.floats(&channel, &[rows.div_ceil(FP8_BLOCK), 1, kb, 1])?;
            let map = (0..rows).map(|r| (r / FP8_BLOCK * kb) as u32).collect();
            return Ok(Raw::Fp8 { w: Cow::Borrowed(v.data), grid, map, cols });
        }
        if !self.has(&format!("{weight}_scale_inv")) && self.has(&channel) {
            let per_row =
                if self.view(&channel)?.shape.iter().product::<usize>() == 1 { vec![self.floats(&channel, &self.view(&channel)?.shape)?[0]; rows] } else { self.floats(&channel, &[rows, 1])? };
            let grid = per_row.iter().flat_map(|&s| std::iter::repeat_n(s, kb)).collect();
            let map = (0..rows).map(|r| (r * kb) as u32).collect();
            return Ok(Raw::Fp8 { w: Cow::Borrowed(v.data), grid, map, cols });
        }
        let grid = self.floats(&format!("{weight}_scale_inv"), &[rows.div_ceil(FP8_BLOCK), kb])?;
        let map = (0..rows).map(|r| (r / FP8_BLOCK * kb) as u32).collect();
        Ok(Raw::Fp8 { w: Cow::Borrowed(v.data), grid, map, cols })
    }
}

fn unpermute_rows(data: &[u8], heads: usize, rows: usize) -> Vec<u8> {
    let row_bytes = data.len() / rows;
    let head_dim = rows / heads;
    let half = head_dim / 2;
    let mut out = Vec::with_capacity(data.len());
    for h in 0..heads {
        for t in 0..2 {
            for j in 0..half {
                let src = h * head_dim + j * 2 + t;
                out.extend_from_slice(&data[src * row_bytes..(src + 1) * row_bytes]);
            }
        }
    }
    out
}

impl Checkpoint {
    fn gguf_tensor<'g>(&self, g: &'g Gguf, name: &str, shape: &[usize]) -> Result<(&'g crate::gguf::TensorInfo, Cow<'g, [u8]>)> {
        let mapped = g.tensor_for_hf(name).with_context(|| format!("{name} has no GGUF tensor name"))?;
        let info = g.tensor(&mapped).with_context(|| format!("{mapped} is not in the GGUF file"))?;
        let squeeze = |s: &[usize]| s.iter().copied().filter(|&d| d != 1).collect::<Vec<_>>();
        ensure!(squeeze(&info.shape) == squeeze(shape), "{mapped} has shape {:?}, expected {shape:?}", info.shape);
        let data = g.data(info);
        let naming = g.naming().context("no family for the GGUF architecture")?;
        let arch = g.architecture()?;
        let heads = match mapped.rsplit_once('.') {
            Some((m, "weight")) if naming.family.permuted_qk && m.ends_with(".attn_q") => g.count(&naming.family.key("head_count", arch)?),
            Some((m, "weight")) if naming.family.permuted_qk && m.ends_with(".attn_k") => g.count(&naming.family.key("head_count_kv", arch)?).or(g.count(&naming.family.key("head_count", arch)?)),
            _ => None,
        };
        Ok(match heads {
            Some(h) => (info, Cow::Owned(unpermute_rows(data, h, info.rows()))),
            None => (info, Cow::Borrowed(data)),
        })
    }

    fn gguf_rows<'g>(&self, g: &'g Gguf, name: &str, shape: &[usize]) -> Result<(&'g crate::gguf::TensorInfo, Cow<'g, [u8]>)> {
        if self.cut.is_none() || g.tensor_for_hf(name).is_none() {
            return self.gguf_tensor(g, name, shape);
        }
        let full = self.shape_of(name)?;
        let rule = match self.rank_rule(name, &full)? {
            Some(rule @ crate::tp::Cut::Rows(_)) => rule,
            _ => return self.gguf_tensor(g, name, shape),
        };
        let (info, data) = self.gguf_tensor(g, name, &full)?;
        let (own, rows) = match data {
            Cow::Borrowed(d) => crate::tp::cut_bytes(d, &full, 1, &rule)?,
            Cow::Owned(d) => {
                let (own, rows) = crate::tp::cut_bytes(&d, &full, 1, &rule)?;
                (own, Cow::Owned(rows.into_owned()))
            }
        };
        ensure!(own == shape, "{name} is {own:?} on this rank, expected {shape:?}");
        Ok((info, rows))
    }

    fn gguf_f32(&self, g: &Gguf, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        if let Some(value) = g.constant(name) {
            return Ok(vec![value; shape.iter().product()]);
        }
        if let Some((projector, parts)) = g.projected(name)? {
            let width: usize = shape.iter().skip(1).product();
            let fits = parts.iter().all(|t| t.shape.iter().skip(1).product::<usize>() == width) && parts.iter().map(|t| t.shape.first().copied().unwrap_or(0)).sum::<usize>() == shape[0];
            ensure!(fits, "{name} has shapes {:?} in the projector, expected {shape:?}", parts.iter().map(|t| &t.shape).collect::<Vec<_>>());
            let mut out = vec![0f32; shape.iter().product()];
            let mut at = 0;
            for t in parts {
                let values = t.shape.iter().product::<usize>();
                crate::gguf::dequantize(t.kind, projector.data(t), &mut out[at..at + values]).with_context(|| name.to_string())?;
                at += values;
            }
            return Ok(out);
        }
        let (info, data) = self.gguf_rows(g, name, shape)?;
        let mut out = vec![0f32; shape.iter().product()];
        crate::gguf::dequantize(info.kind, &data, &mut out).with_context(|| name.to_string())?;
        Ok(out)
    }

    fn gguf_raw<'s>(&'s self, g: &'s Gguf, weight: &str, rows: usize, cols: usize) -> Result<Raw<'s>> {
        if self.cut.is_some() {
            let full = self.shape_of(weight)?;
            if let Some(crate::tp::Cut::Cols(c)) = self.rank_rule(weight, &full)? {
                ensure!(full[0] == rows && c.len() == cols, "{weight} is {:?} on this rank, expected {:?}", [full[0], c.len()], [rows, cols]);
                return self.gguf_whole(g, weight, rows, full[1])?.slice_cols(c).with_context(|| weight.to_string());
            }
        }
        self.gguf_whole(g, weight, rows, cols)
    }

    fn gguf_whole<'s>(&'s self, g: &'s Gguf, weight: &str, rows: usize, cols: usize) -> Result<Raw<'s>> {
        let (info, data) = self.gguf_rows(g, weight, &[rows, cols])?;
        if g.weight_quant() == Quant::Gguf && info.kind.block().is_some() {
            let packed = match data {
                Cow::Borrowed(d) => DeviceRows::pack(info.kind, d, rows, cols),
                Cow::Owned(d) => {
                    DeviceRows::pack(info.kind, &d, rows, cols).map(|p| DeviceRows { parts: p.parts.into_iter().map(|c| Cow::Owned(c.into_owned())).collect(), rows: p.rows, cols: p.cols })
                }
            };
            return Ok(Raw::Ggml(packed.with_context(|| weight.to_string())?));
        }
        if info.kind == GgmlType::Q8_0 {
            let (values, scales) = crate::gguf::q8_0_split(&data);
            return Ok(Raw::Q8 { values, scales, cols });
        }
        if crate::gguf::is_mxfp8(info.kind) {
            let (_, codes, scales) = crate::gguf::split_blocks(info.kind, &data).with_context(|| weight.to_string())?.context("MXFP8 is a block type")?;
            return Ok(Raw::Mxfp8 { codes: Cow::Owned(codes), scales, cols });
        }
        let mut out = vec![0f32; rows * cols];
        crate::gguf::dequantize(info.kind, &data, &mut out).with_context(|| weight.to_string())?;
        Ok(Raw::Bf16 { w: Cow::Owned(out.into_iter().map(f32_to_bf16).collect()), cols })
    }
}

pub struct HostFootprint {
    pub anonymous: u64,
    pub file: u64,
    pub shared: u64,
}

pub fn parse_smaps_rollup(text: &str) -> HostFootprint {
    let kb = |key: &str| -> u64 { text.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) * 1024 };
    HostFootprint { anonymous: kb("Anonymous:"), file: kb("Rss:").saturating_sub(kb("Anonymous:")), shared: kb("Shared_Clean:") + kb("Shared_Dirty:") }
}

pub fn host_footprint() -> Option<HostFootprint> {
    Some(parse_smaps_rollup(&std::fs::read_to_string("/proc/self/smaps_rollup").ok()?))
}

pub fn peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

enum Raw<'a> {
    Bf16 { w: Cow<'a, [u16]>, cols: usize },
    Q8 { values: Vec<i8>, scales: Vec<f32>, cols: usize },
    Ggml(DeviceRows<'a>),
    Fp8 { w: Cow<'a, [u8]>, grid: Vec<f32>, map: Vec<u32>, cols: usize },
    Mxfp8 { codes: Cow<'a, [u8]>, scales: Vec<u8>, cols: usize },
    Fp4(crate::nvfp4::Fp4<'a>),
    Affine { affine: kir::dequant::Affine, cols: usize, words: Cow<'a, [u8]>, params: Vec<u8> },
}

const E8M0_ONE: u8 = 127;

fn affine_row_bytes(a: &kir::dequant::Affine, cols: usize) -> (usize, usize) {
    (a.row_bytes(cols), a.params_per_row(cols) * 4)
}

fn affine_fuses(parts: &[Raw<'_>]) -> bool {
    let mats: Vec<crate::affine_quant::AffineMatrix> =
        parts.iter().filter_map(|p| if let Raw::Affine { affine, cols, .. } = p { Some(crate::affine_quant::AffineMatrix { affine: *affine, rows: p.rows(), cols: *cols }) } else { None }).collect();
    mats.len() == parts.len() && crate::affine_quant::can_fuse(&mats)
}

fn pad_cols(raw: Raw<'_>, cols: usize) -> Raw<'_> {
    match raw {
        Raw::Bf16 { w, cols: have } => {
            let mut out = Vec::with_capacity(w.len() / have * cols);
            for row in w.chunks(have) {
                out.extend_from_slice(row);
                out.resize(out.len() + cols - have, 0);
            }
            Raw::Bf16 { w: Cow::Owned(out), cols }
        }
        Raw::Fp8 { w, grid, map, cols: have } if have.is_multiple_of(FP8_BLOCK) && cols.is_multiple_of(FP8_BLOCK) => {
            let (kb, kb_new) = (have / FP8_BLOCK, cols / FP8_BLOCK);
            let mut out = Vec::with_capacity(w.len() / have * cols);
            let mut g = Vec::with_capacity(map.len() * kb_new);
            for (row, &m) in w.chunks(have).zip(&map) {
                out.extend_from_slice(row);
                out.resize(out.len() + cols - have, 0);
                g.extend_from_slice(&grid[m as usize..m as usize + kb]);
                g.resize(g.len() + kb_new - kb, 1.0);
            }
            let map = (0..map.len() as u32).map(|r| r * kb_new as u32).collect();
            Raw::Fp8 { w: Cow::Owned(out), grid: g, map, cols }
        }
        other => pad_cols(other.dequantized(), cols),
    }
}

impl Raw<'_> {
    fn zero_rows(&self, rows: usize) -> Raw<'static> {
        let cols = self.cols();
        match self {
            Raw::Q8 { .. } => Raw::Q8 { values: vec![0; rows * cols], scales: vec![0.0; rows * cols / Q8_GROUP], cols },
            Raw::Fp8 { .. } => Raw::Fp8 { w: Cow::Owned(vec![0; rows * cols]), grid: vec![1.0; cols.div_ceil(FP8_BLOCK)], map: vec![0; rows], cols },
            Raw::Mxfp8 { .. } => Raw::Mxfp8 { codes: Cow::Owned(vec![0; rows * cols]), scales: vec![E8M0_ONE; rows * cols / crate::dequant::MXFP8.group], cols },
            Raw::Affine { affine, .. } => {
                let (rb, pb) = affine_row_bytes(affine, cols);
                Raw::Affine { affine: *affine, cols, words: Cow::Owned(vec![0; rows * rb]), params: vec![0; rows * pb] }
            }
            Raw::Bf16 { .. } | Raw::Ggml(_) | Raw::Fp4(_) => Raw::Bf16 { w: Cow::Owned(vec![0; rows * cols]), cols },
        }
    }
}

pub fn fp8_scales(grid: &[f32], map: &[u32]) -> Vec<f32> {
    let rows = map.len() as u32;
    map.iter().map(|&m| f32::from_bits(rows + m)).chain(grid.iter().copied()).collect()
}

impl<'a> Raw<'a> {
    fn cols(&self) -> usize {
        match self {
            Raw::Bf16 { cols, .. } | Raw::Q8 { cols, .. } | Raw::Fp8 { cols, .. } | Raw::Mxfp8 { cols, .. } | Raw::Affine { cols, .. } => *cols,
            Raw::Fp4(f) => f.cols,
            Raw::Ggml(d) => d.cols,
        }
    }

    fn rows(&self) -> usize {
        match self {
            Raw::Bf16 { w, cols } => w.len() / cols,
            Raw::Q8 { values, cols, .. } => values.len() / cols,
            Raw::Ggml(d) => d.rows.len(),
            Raw::Fp8 { w, cols, .. } => w.len() / cols,
            Raw::Mxfp8 { codes, cols, .. } => codes.len() / cols,
            Raw::Fp4(f) => f.rows(),
            Raw::Affine { affine, cols, words, .. } => words.len() / affine.row_bytes(*cols),
        }
    }

    fn slice_cols(self, c: std::ops::Range<usize>) -> Result<Raw<'a>> {
        let own = c.len();
        Ok(match self {
            Raw::Mxfp8 { codes, scales, cols } => {
                let group = crate::dequant::MXFP8.group;
                ensure!(c.start.is_multiple_of(group) && c.end.is_multiple_of(group), "columns {c:?} cut a {group} wide scale group");
                Raw::Mxfp8 { codes: Cow::Owned(crate::tp::take_cols(&codes, cols, c.clone())), scales: crate::tp::take_cols(&scales, cols / group, c.start / group..c.end / group), cols: own }
            }
            other => {
                let Raw::Bf16 { w, cols } = other.dequantized() else { bail!("a column cut needs plain rows") };
                Raw::Bf16 { w: Cow::Owned(crate::tp::take_cols(&w, cols, c)), cols: own }
            }
        })
    }

    fn slice_rows(&self, from: usize, to: usize) -> Raw<'a> {
        match self {
            Raw::Bf16 { w, cols } => Raw::Bf16 { w: Cow::Owned(w[from * cols..to * cols].to_vec()), cols: *cols },
            Raw::Q8 { values, scales, cols } => {
                let groups = cols / Q8_GROUP;
                Raw::Q8 { values: values[from * cols..to * cols].to_vec(), scales: scales[from * groups..to * groups].to_vec(), cols: *cols }
            }
            Raw::Ggml(d) => Raw::Ggml(DeviceRows { parts: d.parts.clone(), rows: d.rows[from..to].to_vec(), cols: d.cols }),
            Raw::Fp4(f) => Raw::Fp4(f.slice_rows(from, to)),
            Raw::Mxfp8 { codes, scales, cols } => {
                let groups = cols / crate::dequant::MXFP8.group;
                Raw::Mxfp8 { codes: Cow::Owned(codes[from * cols..to * cols].to_vec()), scales: scales[from * groups..to * groups].to_vec(), cols: *cols }
            }
            Raw::Affine { affine, cols, words, params } => {
                let (rb, pb) = affine_row_bytes(affine, *cols);
                Raw::Affine { affine: *affine, cols: *cols, words: Cow::Owned(words[from * rb..to * rb].to_vec()), params: params[from * pb..to * pb].to_vec() }
            }
            Raw::Fp8 { w, grid, map, cols } => {
                let kb = cols.div_ceil(FP8_BLOCK) as u32;
                let map = &map[from..to];
                let lo = map.iter().min().map_or(0, |m| m / kb * kb);
                let hi = map.iter().max().map_or(0, |m| m / kb * kb + kb);
                Raw::Fp8 { w: Cow::Owned(w[from * cols..to * cols].to_vec()), grid: grid[lo as usize..hi as usize].to_vec(), map: map.iter().map(|m| m - lo).collect(), cols: *cols }
            }
        }
    }

    fn split_groups(&self, groups: usize, widths: &[usize]) -> Result<Vec<Raw<'a>>> {
        let stride: usize = widths.iter().sum();
        ensure!(self.rows() == groups * stride, "fused rows {} do not split into {groups} groups of {stride}", self.rows());
        let mut out = Vec::new();
        let mut offset = 0;
        for &width in widths {
            let parts = (0..groups).map(|g| self.slice_rows(g * stride + offset, g * stride + offset + width)).collect();
            out.push(Raw::concat(parts)?);
            offset += width;
        }
        Ok(out)
    }

    fn dequantized(self) -> Raw<'a> {
        match self {
            Raw::Mxfp8 { codes, scales, cols } => {
                let out = crate::dequant::MXFP8.decode_bf16(&codes, &scales).expect("mxfp8 rows are whole groups");
                Raw::Bf16 { w: Cow::Owned(out), cols }
            }
            Raw::Fp8 { w, grid, map, cols } => {
                let kb = cols.div_ceil(FP8_BLOCK);
                let out = w
                    .chunks(cols)
                    .zip(&map)
                    .flat_map(|(row, &m)| {
                        let scales = &grid[m as usize..m as usize + kb];
                        row.iter().enumerate().map(move |(c, &b)| f32_to_bf16(e4m3_to_f32(b) * scales[c / FP8_BLOCK]))
                    })
                    .collect();
                Raw::Bf16 { w: Cow::Owned(out), cols }
            }
            Raw::Q8 { values, scales, cols } => {
                let out = values.chunks(Q8_GROUP).zip(&scales).flat_map(|(g, &s)| g.iter().map(move |&q| f32_to_bf16(q as f32 * s))).collect();
                Raw::Bf16 { w: Cow::Owned(out), cols }
            }
            Raw::Ggml(d) => {
                let out = (0..d.rows.len()).flat_map(|r| d.row_f32(r)).map(f32_to_bf16).collect();
                Raw::Bf16 { w: Cow::Owned(out), cols: d.cols }
            }
            Raw::Fp4(f) => {
                let out = (0..f.rows()).flat_map(|r| f.dequant_row(r)).map(f32_to_bf16).collect();
                Raw::Bf16 { w: Cow::Owned(out), cols: f.cols }
            }
            Raw::Affine { affine, cols, words, params } => {
                let (rb, pb) = affine_row_bytes(&affine, cols);
                let half = if affine.bias.is_some() { pb / 2 } else { pb };
                let out = words
                    .chunks(rb)
                    .zip(params.chunks(pb))
                    .flat_map(|(row, p)| {
                        let (s, b) = p.split_at(half);
                        (0..cols).map(move |i| f32_to_bf16(affine.value(row, s, b, i)))
                    })
                    .collect();
                Raw::Bf16 { w: Cow::Owned(out), cols }
            }
            bf16 => bf16,
        }
    }

    fn into_ggml(self) -> Result<DeviceRows<'a>> {
        match self {
            Raw::Ggml(d) => Ok(d),
            Raw::Bf16 { w, cols } => DeviceRows::from_bf16(&w, cols),
            other => other.dequantized().into_ggml(),
        }
    }

    fn concat(parts: Vec<Raw<'a>>) -> Result<Raw<'a>> {
        let mut parts = parts;
        if parts.iter().any(|p| matches!(p, Raw::Ggml(_))) {
            let mut rows = parts.into_iter().map(Raw::into_ggml);
            let mut out = rows.next().context("nothing to concatenate")??;
            for more in rows {
                let more = more?;
                ensure!(more.cols == out.cols, "fused rows have different widths");
                let table = out.append(more);
                out.rows.extend(table);
            }
            return Ok(Raw::Ggml(out));
        }
        if parts.iter().any(|p| matches!(p, Raw::Q8 { .. })) && !parts.iter().all(|p| matches!(p, Raw::Q8 { .. })) {
            parts = parts.into_iter().map(Raw::dequantized).collect();
        }
        if parts.iter().any(|p| matches!(p, Raw::Affine { .. })) && !affine_fuses(&parts) {
            parts = parts.into_iter().map(Raw::dequantized).collect();
        }
        if parts.iter().any(|p| matches!(p, Raw::Fp8 { .. })) && !parts.iter().all(|p| matches!(p, Raw::Fp8 { .. })) {
            parts = parts.into_iter().map(Raw::dequantized).collect();
        }
        if parts.iter().any(|p| matches!(p, Raw::Mxfp8 { .. })) && !parts.iter().all(|p| matches!(p, Raw::Mxfp8 { .. })) {
            parts = parts.into_iter().map(Raw::dequantized).collect();
        }
        if parts.iter().any(|p| matches!(p, Raw::Fp4(_))) {
            let fp4: Vec<crate::nvfp4::Fp4<'a>> = parts.iter().filter_map(|p| if let Raw::Fp4(f) = p { Some(f.clone()) } else { None }).collect();
            return Ok(match (fp4.len() == parts.len()).then(|| crate::nvfp4::Fp4::concat(fp4)).and_then(Result::ok) {
                Some(f) => Raw::Fp4(f),
                None => Raw::concat(parts.into_iter().map(Raw::dequantized).collect())?,
            });
        }
        let mut parts = parts.into_iter();
        let mut out = parts.next().context("nothing to concatenate")?;
        for p in parts {
            ensure!(p.cols() == out.cols(), "fused rows have different widths");
            match (&mut out, p) {
                (Raw::Q8 { values, scales, .. }, Raw::Q8 { values: v, scales: s, .. }) => {
                    values.extend(v);
                    scales.extend(s);
                }
                (Raw::Bf16 { w, .. }, Raw::Bf16 { w: more, .. }) => w.to_mut().extend_from_slice(&more),
                (Raw::Mxfp8 { codes, scales, .. }, Raw::Mxfp8 { codes: c, scales: s, .. }) => {
                    codes.to_mut().extend_from_slice(&c);
                    scales.extend(s);
                }
                (Raw::Affine { words, params, .. }, Raw::Affine { words: w, params: p, .. }) => {
                    words.to_mut().extend_from_slice(&w);
                    params.extend(p);
                }
                (Raw::Fp8 { w, grid, map, .. }, Raw::Fp8 { w: more, grid: g, map: m, .. }) => {
                    w.to_mut().extend_from_slice(&more);
                    let base = grid.len() as u32;
                    map.extend(m.iter().map(|r| r + base));
                    grid.extend(g);
                }
                _ => bail!("fused projections mix FP8 and bf16"),
            }
        }
        Ok(out)
    }

    fn interleave(a: Raw<'a>, b: Raw<'a>) -> Result<Raw<'a>> {
        ensure!(a.rows() == b.rows() && a.cols() == b.cols(), "gate and up differ in shape");
        if matches!(a, Raw::Ggml(_)) || matches!(b, Raw::Ggml(_)) {
            let mut out = a.into_ggml()?;
            let gate = std::mem::take(&mut out.rows);
            let up = out.append(b.into_ggml()?);
            out.rows = interleave_rows(&gate, &up, 1);
            return Ok(Raw::Ggml(out));
        }
        Ok(match (a, b) {
            (Raw::Q8 { values: va, scales: sa, cols }, Raw::Q8 { values: vb, scales: sb, .. }) => {
                Raw::Q8 { values: interleave_rows(&va, &vb, cols), scales: interleave_rows(&sa, &sb, cols / Q8_GROUP), cols }
            }
            (Raw::Affine { affine, cols, words: wa, params: pa }, Raw::Affine { affine: other, words: wb, params: pb, .. }) if affine == other => {
                let (rb, pbytes) = affine_row_bytes(&affine, cols);
                Raw::Affine { affine, cols, words: Cow::Owned(interleave_rows(&wa, &wb, rb)), params: interleave_rows(&pa, &pb, pbytes) }
            }
            (a @ Raw::Affine { .. }, b) | (a, b @ Raw::Affine { .. }) => return Raw::interleave(a.dequantized(), b.dequantized()),
            (a @ Raw::Q8 { .. }, b) | (a, b @ Raw::Q8 { .. }) => return Raw::interleave(a.dequantized(), b.dequantized()),
            (a @ Raw::Fp4(_), b) | (a, b @ Raw::Fp4(_)) => return Raw::interleave(a.dequantized(), b.dequantized()),
            (a @ Raw::Mxfp8 { .. }, b) | (a, b @ Raw::Mxfp8 { .. }) => return Raw::interleave(a.dequantized(), b.dequantized()),
            (Raw::Bf16 { w: a, cols }, Raw::Bf16 { w: b, .. }) => Raw::Bf16 { w: Cow::Owned(interleave_rows(&a, &b, cols)), cols },
            (Raw::Fp8 { w: a, grid: ga, map: ma, cols }, Raw::Fp8 { w: b, grid: gb, map: mb, .. }) => {
                let base = ga.len() as u32;
                let mb: Vec<u32> = mb.iter().map(|r| r + base).collect();
                Raw::Fp8 { w: Cow::Owned(interleave_rows(&a, &b, cols)), grid: [ga, gb].concat(), map: interleave_rows(&ma, &mb, 1), cols }
            }
            _ => bail!("gate and up mix FP8 and bf16"),
        })
    }

    fn into_matrix(self, quant: Quant, what: &str) -> Result<Matrix<'a>> {
        if matches!(self, Raw::Q8 { .. } | Raw::Ggml(_)) && !matches!(quant, Quant::Q8 | Quant::Gguf) {
            return self.dequantized().into_matrix(quant, what);
        }
        if let Raw::Affine { affine, cols, words, params } = self {
            return match quant {
                Quant::Affine => Ok(Matrix::Affine { affine, cols, words, params }),
                _ => Raw::Affine { affine, cols, words, params }.dequantized().into_matrix(quant, what),
            };
        }
        if quant == Quant::Gguf {
            return Ok(Matrix::Ggml(self.into_ggml()?));
        }
        if matches!(self, Raw::Ggml(_)) {
            return self.dequantized().into_matrix(quant, what);
        }
        if let Raw::Fp4(f) = self {
            return match quant {
                Quant::Nvfp4G16 => Ok(Matrix::Fp4(f)),
                _ => Raw::Fp4(f).dequantized().into_matrix(quant, what),
            };
        }
        Ok(match (self, quant) {
            (Raw::Mxfp8 { codes, scales, .. }, Quant::Mxfp8) => Matrix::Mxfp8 { codes, scales },
            (raw @ Raw::Mxfp8 { .. }, _) => return raw.dequantized().into_matrix(quant, what),
            (Raw::Q8 { values, scales, .. }, _) => Matrix::Q8 { values, scales },
            (Raw::Bf16 { w, .. }, Quant::Bf16) => Matrix::Bf16(w),
            (Raw::Bf16 { w, cols }, Quant::Q8) => {
                let (values, scales) = quantize_q8(&w, cols);
                Matrix::Q8 { values, scales }
            }
            (raw @ Raw::Fp8 { .. }, Quant::Nvfp4G16 | Quant::Bf16) => return raw.dequantized().into_matrix(quant, what),
            (Raw::Bf16 { w, cols }, Quant::Fp8Channel) => {
                let (values, scales) = quantize_fp8_channel(&w, cols);
                Matrix::Fp8 { values: Cow::Owned(values), scales }
            }
            (Raw::Bf16 { w, cols }, Quant::Nvfp4G16) => Matrix::Fp4(quantize_nvfp4(&w, cols)),
            (Raw::Fp8 { w, grid, map, .. }, q) if q.is_fp8() => Matrix::Fp8 { values: w, scales: fp8_scales(&grid, &map) },
            (Raw::Bf16 { w, cols }, q) if q.is_fp8() => {
                let (values, grid, map) = quantize_fp8_block128(&w, cols);
                Matrix::Fp8 { values: Cow::Owned(values), scales: fp8_scales(&grid, &map) }
            }
            (Raw::Bf16 { .. }, q) => bail!("{what} is bf16 but the spec says {q:?}"),
            (Raw::Ggml(_) | Raw::Fp4(_) | Raw::Affine { .. }, _) => unreachable!("ggml rows, nvfp4 and affine are handled above"),
            (Raw::Fp8 { .. }, _) => bail!("{what} is FP8; use quant = \"fp8_block128\" or \"fp8_channel\""),
        })
    }
}

pub fn f16_to_f32(v: u16) -> f32 {
    let sign = if v & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((v >> 10) & 0x1f) as i32;
    let frac = (v & 0x3ff) as f32;
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 if frac == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

pub fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

pub fn e4m3_to_f32(b: u8) -> f32 {
    let mag = b & 0x7f;
    let exp = (mag >> 3) as i32;
    let man = (mag & 7) as f32;
    let v = if exp == 0 { man * 2f32.powi(-9) } else { (1.0 + man / 8.0) * 2f32.powi(exp - 7) };
    if b & 0x80 != 0 { -v } else { v }
}

pub fn f32_to_e4m3(v: f32) -> u8 {
    let a = v.abs();
    let code = if a < 0.015625 {
        (a * 512.0).round_ties_even() as u32
    } else {
        let bits = a.to_bits().min(0x43f0_0000);
        let bits = bits + 0x7ffff + ((bits >> 20) & 1);
        ((((bits >> 23) as i32 - 120) as u32) << 3) | ((bits >> 20) & 7)
    };
    code.min(0x7e) as u8 | if v.is_sign_negative() { 0x80 } else { 0 }
}

fn par_rows<A: Send, B: Send>(w: &[u16], cols: usize, (a, a_cols): (&mut [A], usize), (b, b_cols): (&mut [B], usize), f: impl Fn(&[u16], &mut [A], &mut [B]) + Sync) {
    let rows = w.len() / cols;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for ((src, da), db) in w.chunks(per * cols).zip(a.chunks_mut(per * a_cols)).zip(b.chunks_mut(per * b_cols)) {
            let f = &f;
            s.spawn(move || {
                for ((row, ra), rb) in src.chunks_exact(cols).zip(da.chunks_exact_mut(a_cols)).zip(db.chunks_exact_mut(b_cols)) {
                    f(row, ra, rb);
                }
            });
        }
    });
}

pub fn quantize_block_e2m1(w: &[u16], cols: usize, group: usize) -> (Vec<u8>, Vec<u8>) {
    let mut packed = Vec::with_capacity(w.len() / 2);
    let mut scales = Vec::with_capacity(w.len() / group);
    for block in w.chunks(group) {
        let amax = block.iter().map(|&b| bf16_to_f32(b).abs()).fold(0f32, f32::max);
        let exp = if amax > 0.0 { (amax / 6.0).log2().ceil().clamp(-126.0, 127.0) as i32 } else { 0 };
        scales.push((exp + 127) as u8);
        let inv = 2f32.powi(-exp);
        for pair in block.chunks(2) {
            let lo = crate::nvfp4::f32_to_e2m1(bf16_to_f32(pair[0]) * inv);
            let hi = crate::nvfp4::f32_to_e2m1(bf16_to_f32(pair[1]) * inv);
            packed.push(lo | hi << 4);
        }
    }
    debug_assert!(cols.is_multiple_of(group));
    (packed, scales)
}

pub fn quantize_fp8_block128(w: &[u16], cols: usize) -> (Vec<u8>, Vec<f32>, Vec<u32>) {
    let rows = w.len() / cols;
    let kb = cols.div_ceil(FP8_BLOCK);
    let rb = rows.div_ceil(FP8_BLOCK);
    let mut grid = vec![1f32; rb * kb];
    for br in 0..rb {
        for bc in 0..kb {
            let mut max = 0f32;
            for r in br * FP8_BLOCK..((br + 1) * FP8_BLOCK).min(rows) {
                for c in bc * FP8_BLOCK..((bc + 1) * FP8_BLOCK).min(cols) {
                    max = max.max(bf16_to_f32(w[r * cols + c]).abs());
                }
            }
            if max > 0.0 {
                grid[br * kb + bc] = max / 448.0;
            }
        }
    }
    let mut values = vec![0u8; w.len()];
    for r in 0..rows {
        for c in 0..cols {
            values[r * cols + c] = f32_to_e4m3(bf16_to_f32(w[r * cols + c]) / grid[(r / FP8_BLOCK) * kb + c / FP8_BLOCK]);
        }
    }
    let map = (0..rows).map(|r| ((r / FP8_BLOCK) * kb) as u32).collect();
    (values, grid, map)
}

pub fn quantize_fp8_channel(w: &[u16], cols: usize) -> (Vec<u8>, Vec<f32>) {
    let rows = w.len() / cols;
    let kb = cols.div_ceil(FP8_BLOCK);
    let mut values = vec![0u8; w.len()];
    let mut row_scales = vec![0f32; rows];
    par_rows(w, cols, (&mut values, cols), (&mut row_scales, 1), |row, out, scale| {
        let max = row.iter().map(|&v| bf16_to_f32(v).abs()).fold(0f32, f32::max);
        scale[0] = if max == 0.0 { 1.0 } else { max / 448.0 };
        for (o, &v) in out.iter_mut().zip(row) {
            *o = f32_to_e4m3(bf16_to_f32(v) / scale[0]);
        }
    });
    let grid = row_scales.iter().flat_map(|&s| std::iter::repeat_n(s, kb)).collect::<Vec<_>>();
    let map = (0..rows).map(|r| (r * kb) as u32).collect::<Vec<_>>();
    (values, fp8_scales(&grid, &map))
}

pub fn nvfp4_global_scale(w: &[u16]) -> f32 {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = w.len().div_ceil(threads).max(1 << 16);
    let amax = std::thread::scope(|s| {
        let parts: Vec<_> = w.chunks(per).map(|c| s.spawn(move || c.iter().map(|&v| bf16_to_f32(v).abs()).fold(0f32, f32::max))).collect();
        parts.into_iter().map(|h| h.join().unwrap_or(f32::NAN)).fold(0f32, f32::max)
    });
    if amax == 0.0 { 1.0 } else { 448.0 * 6.0 / amax }
}

pub fn quantize_nvfp4(w: &[u16], cols: usize) -> crate::nvfp4::Fp4<'static> {
    quantize_nvfp4_with(w, cols, nvfp4_global_scale(w))
}

fn head_rows_matrix<'a>(raw: Raw<'a>, quant: Quant, rows: std::ops::Range<usize>, what: &str) -> Result<Matrix<'a>> {
    if rows.start == 0 && rows.end == raw.rows() {
        return raw.into_matrix(quant, what);
    }
    ensure!(rows.end <= raw.rows(), "{what}: rows {rows:?} past its {} rows", raw.rows());
    match raw {
        Raw::Bf16 { w, cols } if quant == Quant::Nvfp4G16 => {
            let global = nvfp4_global_scale(&w);
            Ok(Matrix::Fp4(quantize_nvfp4_with(&w[rows.start * cols..rows.end * cols], cols, global)))
        }
        Raw::Bf16 { w: Cow::Borrowed(w), cols } => Raw::Bf16 { w: Cow::Borrowed(&w[rows.start * cols..rows.end * cols]), cols }.into_matrix(quant, what),
        other => other.slice_rows(rows.start, rows.end).into_matrix(quant, what),
    }
}

pub fn quantize_nvfp4_with(w: &[u16], cols: usize, global: f32) -> crate::nvfp4::Fp4<'static> {
    use crate::nvfp4::{Fp4, GROUP, f32_to_e2m1};
    let mut packed = vec![0u8; w.len() / 2];
    let mut scales = vec![0u8; w.len() / GROUP];
    par_rows(w, cols, (&mut packed, cols / 2), (&mut scales, cols / GROUP), |row, out, row_scales| {
        for ((g, group), code) in row.chunks_exact(GROUP).enumerate().zip(row_scales.iter_mut()) {
            let amax = group.iter().map(|&v| bf16_to_f32(v).abs()).fold(0f32, f32::max);
            *code = f32_to_e4m3((amax / 6.0 * global).min(448.0));
            let s = e4m3_to_f32(*code) / global;
            for (i, &v) in group.iter().enumerate() {
                let q = if s > 0.0 { f32_to_e2m1(bf16_to_f32(v) / s) } else { 0 };
                let at = g * GROUP + i;
                out[at / 2] |= if at.is_multiple_of(2) { q } else { q << 4 };
            }
        }
    });
    let rows = w.len() / cols;
    Fp4::new(Cow::Owned(packed), Cow::Owned(scales), global, rows, cols).expect("nvfp4 head shape")
}

pub fn quantize_q8(w: &[u16], cols: usize) -> (Vec<i8>, Vec<f32>) {
    let mut values = Vec::with_capacity(w.len());
    let mut scales = Vec::with_capacity(w.len() / Q8_GROUP);
    for row in w.chunks_exact(cols) {
        for group in row.as_chunks::<Q8_GROUP>().0 {
            let max = group.iter().map(|&v| bf16_to_f32(v).abs()).fold(0f32, f32::max);
            let scale = if max == 0.0 { 1.0 } else { max / 127.0 };
            scales.push(scale);
            values.extend(group.iter().map(|&v| (bf16_to_f32(v) / scale).round().clamp(-127.0, 127.0) as i8));
        }
    }
    (values, scales)
}

pub fn interleave_rows<T: Copy>(a: &[T], b: &[T], cols: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    for (ra, rb) in a.chunks_exact(cols).zip(b.chunks_exact(cols)) {
        out.extend_from_slice(ra);
        out.extend_from_slice(rb);
    }
    out
}

impl Checkpoint {
    fn norm(&self, spec: &Spec, name: &str, len: usize) -> Result<Vec<f32>> {
        let offset = if spec.norm.unit_offset { 1.0 } else { 0.0 };
        Ok(self.f32(name, len)?.into_iter().map(|w| w + offset).collect())
    }

    fn attention(&self, spec: &Spec, attn: &str, block: Block, shared: bool, layer: usize) -> Result<Attn<'_>> {
        self.attention_as(spec, attn, false, block, shared, layer)
    }

    fn attention_as(&self, spec: &Spec, attn: &str, bf16: bool, block: Block, shared: bool, layer: usize) -> Result<Attn<'_>> {
        let a = &spec.attention;
        let (qkv_quant, o_quant) = if bf16 { (Quant::Bf16, Quant::Bf16) } else { (spec.linear_quant("qkv", layer), spec.linear_quant("o", layer)) };
        let (h, q, kv) = (spec.dims.hidden, spec.q_dim(), spec.kv_dim());
        let w = |p: &str, rows: usize, cols: usize| self.raw(&format!("{attn}.{p}.weight"), rows, cols).map(|r| if bf16 { r.dequantized() } else { r });
        let qkv_raw = || -> Result<Raw<'_>> {
            let mut parts = Vec::new();
            let mut gates = Vec::new();
            if a.projection.iter().any(|p| !p.append) {
                let mut first: Option<Raw<'_>> = None;
                let mut layout: Vec<(Option<usize>, usize, usize)> = Vec::new();
                let mut loaded = Vec::new();
                for (group, width) in spec.projection_groups() {
                    let live: Vec<_> = group.iter().filter(|p| spec.projection_live_at(p, block, shared, Some(layer))).collect();
                    ensure!(live.len() <= 1, "{attn}: {} projections share one slot in {} layers", live.len(), block.name());
                    match live.first() {
                        Some(p) => {
                            let rows = crate::state::dim(spec, &p.rows)?;
                            let raw = w(&p.tensor, rows, h)?;
                            if first.is_none() {
                                first = Some(raw.zero_rows(0));
                            }
                            layout.push((Some(loaded.len()), rows, width));
                            loaded.push(raw);
                        }
                        None => layout.push((None, 0, width)),
                    }
                }
                let zero = first.unwrap_or(Raw::Bf16 { w: Cow::Owned(Vec::new()), cols: h });
                let mut loaded = loaded.into_iter();
                for (at, rows, width) in layout {
                    if at.is_some() {
                        parts.push(loaded.next().context("projection order")?);
                    }
                    if width > rows {
                        parts.push(zero.zero_rows(width - rows));
                    }
                }
            } else if a.fused_qkv {
                ensure!(!a.output_gate, "fused qkv with an output gate is not supported");
                parts.push(w("qkv_proj", q + 2 * kv, h)?);
            } else {
                if a.output_gate {
                    let both = w("q_proj", 2 * q, h)?;
                    let hd = a.head_dim;
                    for head in 0..a.heads {
                        parts.push(both.slice_rows(2 * head * hd, (2 * head + 1) * hd));
                        gates.push(both.slice_rows((2 * head + 1) * hd, (2 * head + 2) * hd));
                    }
                } else {
                    parts.push(w("q_proj", q, h)?);
                }
                parts.push(w("k_proj", kv, h)?);
                parts.push(w("v_proj", kv, h)?);
            }
            parts.extend(gates);
            if a.projection.iter().any(|p| p.append) {
                for (group, width) in spec.projection_groups() {
                    let live: Vec<_> = group.iter().filter(|p| spec.projection_live_at(p, block, shared, Some(layer))).collect();
                    ensure!(live.len() <= 1, "{attn}: {} appended projections share one slot in {} layers", live.len(), block.name());
                    let rows = match live.first() {
                        Some(p) => {
                            let rows = crate::state::dim(spec, &p.rows)?;
                            parts.push(w(&p.tensor, rows, h)?);
                            rows
                        }
                        None => 0,
                    };
                    if width > rows {
                        let zero = parts.first().context("appended projection without q")?.zero_rows(width - rows);
                        parts.push(zero);
                    }
                }
            }
            Raw::concat(parts)
        };
        let qkv_bias = if a.qkv_bias {
            ensure!(!a.output_gate, "qkv bias with an output gate is not supported");
            let mut b = self.f32(&format!("{attn}.q_proj.bias"), q)?;
            b.extend(self.f32(&format!("{attn}.k_proj.bias"), kv)?);
            b.extend(self.f32(&format!("{attn}.v_proj.bias"), kv)?);
            Some(b)
        } else {
            None
        };
        let (q_len, k_len) = if a.qk_norm_full { (q, kv) } else { (a.head_dim, a.head_dim) };
        let (q_norm, k_norm) = if a.qk_norm && !a.qk_norm_unit {
            (Some(self.norm(spec, &format!("{attn}.q_norm.weight"), q_len)?), Some(self.norm(spec, &format!("{attn}.k_norm.weight"), k_len)?))
        } else {
            (None, None)
        };
        let mut extra = Vec::new();
        let mut packed: Vec<(String, Cow<'_, [u8]>)> = Vec::new();
        let blocks = crate::codegen::packed_node_weights(spec);
        for bind in spec.attention.node.iter().filter(|n| n.present_in(block) && !(shared && n.owner_only()) && spec.layer_on(n.on.as_deref(), Some(layer))).flat_map(|n| n.bind.values()) {
            if let crate::graph::Bind::Weight { weight, len } = bind
                && !extra.iter().any(|(n, _): &(String, Vec<f32>)| n == weight)
            {
                let name = format!("{attn}.{weight}");
                if blocks.contains(weight) {
                    if !packed.iter().any(|(n, _)| n == weight) {
                        packed.push((weight.clone(), self.mxfp8_blocks(&name, spec.weight_len(len)?)?));
                    }
                    continue;
                }
                extra.push((weight.clone(), self.flat(&name, spec.weight_len(len)?)?));
            }
        }
        Ok(Attn {
            extra,
            packed,
            qkv: self.served(spec, qkv_raw, qkv_quant, &format!("{attn}.qkv"), spec.quant_search(layer))?,
            qkv_bias,
            o_bias: if a.o_bias { Some(self.f32(&format!("{attn}.o_proj.bias"), h)?) } else { None },
            q_norm,
            k_norm,
            o: {
                let (full, cols) = (spec.o_dim(), spec.o_cols_in(block));
                let raw = || -> Result<Raw<'_>> {
                    let raw = w(a.o_tensor.as_deref().unwrap_or("o_proj"), h, cols)?;
                    Ok(if cols < full { pad_cols(raw, full) } else { raw })
                };
                self.served(spec, raw, o_quant, &format!("{attn}.{}", a.o_tensor.as_deref().unwrap_or("o_proj")), spec.quant_search(layer))?
            },
        })
    }

    fn neg_a(&self, name: &str, heads: usize) -> Result<Vec<f32>> {
        let stored = self.f32(name, heads)?;
        let negated = self.gguf.as_ref().and_then(|g| g.naming()).is_some_and(|n| n.family.a_stored_negated);
        Ok(if negated { stored } else { stored.into_iter().map(|a| -a.exp()).collect() })
    }

    fn gated_delta_net(&self, spec: &Spec, p: &str, layer: usize) -> Result<Gdn<'_>> {
        let la = spec.linear_attention.as_ref().context("no [linear_attention]")?;
        let h = spec.dims.hidden;
        let (conv_dim, value_dim, heads) = (la.conv_dim(), la.value_dim(), la.value_heads);
        let w = |n: &str, rows: usize, cols: usize| self.raw(&format!("{p}.{n}.weight"), rows, cols);
        let in_proj = || -> Result<Raw<'_>> {
            if la.fused_interleaved {
                let (key_dim, value_per_group) = (la.key_head_dim, heads / la.key_heads * la.value_head_dim);
                let mut pieces = w("in_proj_qkvz", la.in_proj_rows(), h)?.split_groups(la.key_heads, &[key_dim, key_dim, value_per_group, value_per_group])?;
                let z = pieces.pop().context("no z rows")?;
                Raw::concat(vec![pieces.remove(0), pieces.remove(0), pieces.remove(0), z])
            } else {
                Raw::concat(vec![w("in_proj_qkv", conv_dim, h)?, w("in_proj_z", value_dim, h)?])
            }
        };
        let ba = if la.fused_interleaved {
            let per_group = heads / la.key_heads;
            let pair = w("in_proj_ba", la.ba_rows(), h)?.split_groups(la.key_heads, &[per_group, per_group])?;
            let Raw::Bf16 { w: b, .. } = Raw::concat(pair)?.dequantized() else { bail!("{p}.in_proj_ba is not bf16") };
            b.into_owned()
        } else {
            let mut ba = self.bf16(&format!("{p}.in_proj_b.weight"), &[heads, h])?.into_owned();
            ba.extend_from_slice(&self.bf16(&format!("{p}.in_proj_a.weight"), &[heads, h])?);
            ba
        };
        Ok(Gdn {
            in_proj: self.served(spec, in_proj, spec.linear_quant("lin_in", layer), &format!("{p}.in_proj"), spec.quant_search(layer))?,
            ba: Matrix::Bf16(Cow::Owned(ba)),
            conv: self.floats(&format!("{p}.conv1d.weight"), &[conv_dim, 1, la.conv_kernel])?,
            neg_a: self.neg_a(&format!("{p}.A_log"), heads)?,
            dt_bias: self.f32(&format!("{p}.dt_bias"), heads)?,
            norm: self.f32(&format!("{p}.norm.weight"), la.value_head_dim)?,
            out: self.served(spec, || w("out_proj", h, value_dim), spec.linear_quant("lin_out", layer), &format!("{p}.out_proj"), spec.quant_search(layer))?,
        })
    }

    fn described_mixer(&self, spec: &Spec, p: &str) -> Result<Described<'_>> {
        let m = spec.mixer.as_ref().context("no [mixer]")?;
        let h = spec.dims.hidden;
        let module = format!("{p}.{}", m.module);
        let mut parts = Vec::new();
        for proj in &m.projection {
            parts.push(self.raw(&format!("{module}.{}.weight", proj.tensor), crate::state::dim(spec, &proj.rows)?, h)?);
        }
        let mut extra: Vec<(String, Vec<f32>)> = Vec::new();
        for bind in m.node.iter().flat_map(|n| n.bind.values()) {
            if let crate::graph::Bind::Weight { weight, len } = bind
                && !extra.iter().any(|(n, _)| n == weight)
            {
                extra.push((weight.clone(), self.flat(&format!("{module}.{weight}"), spec.weight_len(len)?)?));
            }
        }
        Ok(Described {
            in_proj: self.served(spec, || Raw::concat(parts), spec.quant, &format!("{module}.in_proj"), true)?,
            out: self.served(spec, || self.raw(&format!("{module}.{}.weight", m.out_tensor), h, spec.mix_out_cols()), spec.quant, &format!("{module}.out_proj"), true)?,
            extra,
        })
    }

    pub fn layer(&self, spec: &Spec, i: usize) -> Result<Layer<'_>> {
        self.layer_at(spec, i, i)
    }

    pub fn layer_attention(&self, spec: &Spec, i: usize) -> Result<Attn<'_>> {
        ensure!(spec.block(i).is_attention(), "layer {i} is not an attention layer");
        self.attention(spec, &format!("{}.layers.{i}.self_attn", self.root()), spec.block(i), spec.shares_kv(i), i)
    }

    pub fn layer_at(&self, spec: &Spec, i: usize, global: usize) -> Result<Layer<'_>> {
        let (h, inter) = (spec.dims.hidden, spec.layer_intermediate(i));
        let p = format!("{}.layers.{global}", self.root());
        self.require_activation_scales(spec, i, global, &p)?;
        let mixer = if !spec.has_mixer(i) {
            Mixer::None
        } else if spec.block(i).is_linear() && spec.mixer.is_some() {
            Mixer::Described(self.described_mixer(spec, &p)?)
        } else if spec.block(i).is_linear() {
            Mixer::Linear(self.gated_delta_net(spec, &format!("{p}.linear_attn"), i)?)
        } else {
            Mixer::Attention(self.attention(spec, &format!("{p}.self_attn"), spec.block(i), spec.shares_kv(i), i)?)
        };
        let mlp = spec.mlp_quant(i);
        let served = spec.served_mlp_quant(i);
        let sparse = spec.moe.as_ref().is_some_and(|m| m.is_sparse(i)) && spec.has_mlp(i);
        let moe = if sparse { Some(self.moe_layer_searched(spec, &p, spec.expert_quant(i), spec.quant_search(i))?) } else { None };
        let none = || (Matrix::Bf16(Cow::Owned(vec![0; 8])), Matrix::Bf16(Cow::Owned(vec![0; 8])));
        let dense_beside = sparse && spec.parallel_moe();
        let (gate_up, down) = if (sparse && !dense_beside) || !spec.has_mlp(i) {
            none()
        } else if spec.mlp.mapped.is_some() {
            let up = || self.raw(&format!("{p}.mlp.up_proj.weight"), inter, h);
            let down = || self.raw(&format!("{p}.mlp.down_proj.weight"), h, inter);
            (self.served(spec, up, mlp, &format!("{p}.mlp.up_proj"), spec.quant_search(i))?, self.served(spec, down, mlp, &format!("{p}.mlp.down_proj"), spec.quant_search(i))?)
        } else if mlp == Quant::Nvfp4G16 {
            let gate = self.fp4(&format!("{p}.mlp.gate_proj"), inter, h)?;
            let up = self.fp4(&format!("{p}.mlp.up_proj"), inter, h)?;
            (Matrix::Fp4(crate::nvfp4::Fp4::interleave(gate, up)?), Matrix::Fp4(self.fp4(&format!("{p}.mlp.down_proj"), h, inter)?))
        } else {
            let gate_up = || -> Result<Raw<'_>> {
                let (gate, up) = if spec.mlp.fused_gate_up {
                    let both = self.raw(&format!("{p}.mlp.gate_up_proj.weight"), 2 * inter, h)?;
                    (both.slice_rows(0, inter), both.slice_rows(inter, 2 * inter))
                } else {
                    (self.raw(&format!("{p}.mlp.gate_proj.weight"), inter, h)?, self.raw(&format!("{p}.mlp.up_proj.weight"), inter, h)?)
                };
                Raw::interleave(gate, up)
            };
            let down = || self.raw(&format!("{p}.mlp.down_proj.weight"), h, inter);
            (self.served(spec, gate_up, served, &format!("{p}.mlp.gate_up"), spec.quant_search(i))?, self.served(spec, down, served, &format!("{p}.mlp.down_proj"), spec.quant_search(i))?)
        };
        let ln1 = if spec.norm.pre { self.norm(spec, &format!("{p}.input_layernorm.weight"), h)? } else { vec![0.0; 1] };
        let ln2 = if spec.layers.split {
            ln1.clone()
        } else if spec.gated_residual().is_some_and(|g| g.tags().is_empty()) {
            vec![0.0; 1]
        } else {
            self.norm(spec, &format!("{p}.post_attention_layernorm.weight"), h)?
        };
        let layer_scale = match &spec.norm.layer_scale {
            Some(t) => {
                let root = self.root();
                let mut c = 1.0f64;
                for j in 0..global {
                    c *= self.flat(&format!("{root}.layers.{j}.{t}"), 1)?[0] as f64;
                }
                ensure!(c.is_finite() && c != 0.0, "{p}: the product of the earlier {t} values is {c}");
                1.0 / c
            }
            None => 1.0,
        };
        let branch = |w: Vec<f32>| {
            let s = spec.norm.residual_scale.filter(|_| spec.norm.sandwich).unwrap_or(1.0) * layer_scale;
            if s == 1.0 { w } else { w.into_iter().map(|v| (v as f64 * s) as f32).collect() }
        };
        let ple_factor = spec.norm.residual_scale.filter(|_| spec.norm.sandwich).unwrap_or(1.0) * layer_scale;
        Ok(Layer {
            ln1,
            ln2: if spec.norm.sandwich { branch(ln2) } else { ln2 },
            ln_pre_mlp: if spec.norm.sandwich && spec.norm.pre { Some(self.norm(spec, &format!("{p}.pre_feedforward_layernorm.weight"), h)?) } else { None },
            ln_post_mlp: if spec.norm.sandwich { Some(branch(self.norm(spec, &format!("{p}.post_feedforward_layernorm.weight"), h)?)) } else { None },
            mixer,
            gate_up,
            down,
            moe,
            hyper: self.hyper(spec, &p)?,
            gated: self.gated_sites(spec, &p)?,
            prelude: self.prelude_weights(spec, i, &p)?,
            ple: self.ple_layer(spec, &p, ple_factor)?,
            residual: match &spec.block_residual {
                Some(r) => r.sites.iter().map(|s| self.residual_score(spec, &format!("{p}.{s}"))).collect::<Result<_>>()?,
                None => Vec::new(),
            },
            latent: if sparse && spec.moe.as_ref().is_some_and(|m| m.latent.is_some()) { Some(self.latent(spec, &p)?) } else { None },
        })
    }

    pub fn residual_score(&self, spec: &Spec, module: &str) -> Result<Vec<f32>> {
        let h = spec.dims.hidden;
        let norm = self.f32(&format!("{module}_norm.weight"), h)?;
        let proj = self.floats(&format!("{module}_proj.weight"), &[1, h])?;
        Ok(norm.iter().zip(&proj).map(|(a, b)| a * b).collect())
    }

    pub fn residual_head(&self, spec: &Spec) -> Result<Vec<f32>> {
        match &spec.block_residual {
            Some(r) => self.residual_score(spec, &format!("{}.{}", self.root(), r.output)),
            None => Ok(vec![0.0]),
        }
    }

    fn latent(&self, spec: &Spec, p: &str) -> Result<LatentWeights<'_>> {
        let m = spec.moe.as_ref().context("no [moe]")?;
        let l = m.latent.as_ref().context("no [moe] latent")?;
        let (h, w, s) = (spec.dims.hidden, l.width, m.shared_intermediate);
        let q = spec.quant;
        let shared = format!("{p}.mlp.{}", m.shared_module);
        let gate = self.raw(&format!("{shared}.gate_proj.weight"), s, h)?;
        let up = self.raw(&format!("{shared}.up_proj.weight"), s, h)?;
        Ok(LatentWeights {
            down: self.raw(&format!("{p}.mlp.{}.weight", l.down), w, h)?.into_matrix(q, &format!("{p}.mlp.{}", l.down))?,
            up: self.raw(&format!("{p}.mlp.{}.weight", l.up), h, w)?.into_matrix(q, &format!("{p}.mlp.{}", l.up))?,
            norm: match &l.norm {
                Some(n) => self.norm(spec, &format!("{p}.mlp.{n}.weight"), w)?,
                None => vec![1.0; w],
            },
            shared_gate_up: Raw::interleave(gate, up)?.into_matrix(q, &format!("{shared}.gate_up"))?,
            shared_down: self.raw(&format!("{shared}.down_proj.weight"), h, s)?.into_matrix(q, &format!("{shared}.down_proj"))?,
        })
    }

    fn hyper(&self, spec: &Spec, p: &str) -> Result<Vec<Vec<f32>>> {
        let Some(hc) = &spec.hyper else { return Ok(Vec::new()) };
        let (n, h) = (hc.streams, spec.dims.hidden);
        let m = (2 + n) * n;
        let mut out = Vec::new();
        for site in &hc.sites {
            out.push(self.floats(&format!("{p}.{site}_fn"), &[m, n * h])?);
            out.push(self.floats(&format!("{p}.{site}_base"), &[m])?);
            out.push(self.floats(&format!("{p}.{site}_scale"), &[3])?);
        }
        Ok(out)
    }

    pub fn gated_weights(&self, spec: &Spec, module: &str, stage: crate::spec::GatedStage) -> Result<Vec<(String, Vec<f32>)>> {
        let Some(h) = spec.gated_residual() else { return Ok(Vec::new()) };
        self.gated_load(spec, module, h.weights(stage))
    }

    fn gated_load(&self, spec: &Spec, module: &str, weights: Vec<(String, String)>) -> Result<Vec<(String, Vec<f32>)>> {
        weights.into_iter().map(|(w, len)| Ok((w.clone(), self.flat(&format!("{module}.{w}"), spec.weight_len(&len)?)?))).collect()
    }

    fn gated_sites(&self, spec: &Spec, p: &str) -> Result<Vec<Vec<(String, Vec<f32>)>>> {
        let Some(h) = spec.gated_residual() else { return Ok(Vec::new()) };
        let weights = h.layer_weights();
        h.sites.iter().map(|s| self.gated_load(spec, &crate::spec::GatedResidual::module_path(s, p), weights.clone())).collect()
    }

    fn prelude_weights(&self, spec: &Spec, i: usize, p: &str) -> Result<Vec<(String, Vec<f32>)>> {
        let Some(pre) = spec.prelude.as_ref().filter(|pre| pre.slot(i).is_some()) else { return Ok(Vec::new()) };
        pre.weights()
            .into_iter()
            .filter(|(w, _)| pre.stored_as(w).is_none_or(|(_, dtype)| dtype == "f32") && !pre.int_weights.values().any(|t| t == w) && pre.token_map.as_ref().is_none_or(|t| &t.weight != w))
            .map(|(w, len)| Ok((w.clone(), self.flat(&format!("{p}.{}.{w}", pre.module), spec.prelude_weight_len(&len, i)?)?)))
            .collect()
    }

    pub fn host_prelude_tables(&self, spec: &Spec, i: usize, global: usize) -> Result<Vec<HostTable>> {
        let Some(pre) = spec.prelude.as_ref().filter(|pre| pre.slot(i).is_some() && !pre.host.is_empty()) else { return Ok(Vec::new()) };
        let p = format!("{}.layers.{global}.{}", self.root(), pre.module);
        let mut out = Vec::new();
        for (w, h) in &pre.host {
            let Some((_, dtype)) = pre.stored_as(w).filter(|(_, d)| *d != "f32" && *d != "absent") else { continue };
            let name = format!("{p}.{w}");
            if let Some(table) = self.pack_prelude_table(spec, i, global, w)? {
                if (table.rows * table.row_bytes) as u64 >= h.min_bytes {
                    out.push(table);
                }
                continue;
            }
            ensure!(self.names.contains_key(&name) || self.joined.contains_key(&name), "{name} is not in the checkpoint");
            let (row, all) = match dtype {
                "int4s16" => {
                    let shape = self.shape_of(&name)?;
                    let row = *shape.last().context("{name} has no shape")?;
                    (row, shape.iter().product::<usize>())
                }
                "f16" => {
                    let shape = self.shape_of(&name)?;
                    let rows = spec.prelude_weight_len(&h.row, i)? * 2;
                    (rows, shape[0] * rows)
                }
                "bf16" => (spec.prelude_weight_len(&h.row, i)? * 2, self.shape_of(&name)?.iter().product::<usize>() * 2),
                _ => (spec.prelude_weight_len(&h.row, i)?, self.shape_of(&name)?.iter().product::<usize>()),
            };
            ensure!(row > 0 && all.is_multiple_of(row), "{name} holds {all} bytes, not whole rows of {row}");
            if (all as u64) < h.min_bytes {
                continue;
            }
            out.push(HostTable { weight: w.clone(), name, index: h.index.clone(), row_bytes: row, rows: all / row, pack: None });
        }
        Ok(out)
    }

    pub fn hosts_prelude(&self, spec: &Spec, first_layer: usize) -> bool {
        let Some(pre) = spec.prelude.as_ref() else { return false };
        pre.layers.iter().any(|&l| self.host_prelude_tables(spec, l, first_layer + l).is_ok_and(|t| !t.is_empty()))
    }

    pub fn host_rows(&self, table: &HostTable, ids: &[i32], out: &mut Vec<u8>) -> Result<()> {
        out.clear();
        out.resize(ids.len() * table.row_bytes, 0);
        for (&id, row) in ids.iter().zip(out.chunks_mut(table.row_bytes)) {
            self.host_row(table, usize::try_from(id).ok().filter(|r| *r < table.rows).unwrap_or(0), row)?;
        }
        Ok(())
    }

    fn host_row(&self, table: &HostTable, id: usize, out: &mut [u8]) -> Result<()> {
        let Some(pack) = &table.pack else {
            let rb = table.row_bytes;
            let mut at = id * rb;
            for part in self.parts(&table.name) {
                let data = self.full_view(&part)?.data;
                if at < data.len() {
                    out.copy_from_slice(&data[at..at + rb]);
                    return Ok(());
                }
                at -= data.len();
            }
            bail!("row {id} is past the end of {}", table.name);
        };
        let g = self.gguf.as_ref().context("a pack table needs a pack")?;
        let info = g.tensor(&pack.tensor).with_context(|| format!("{} is not in the pack", pack.tensor))?;
        let rb = info.kind.row_bytes(info.shape[1])?;
        pack_row(info.kind, pack.scale, &g.data(info)[(pack.first + id) * rb..][..rb], out)
    }

    fn pack_tensor(&self, prefix: &str) -> Result<Option<&crate::gguf::TensorInfo>> {
        let Some(g) = &self.gguf else { return Ok(None) };
        let registry = crate::family::active();
        let Some(name) = registry.for_gguf(g.architecture()?).and_then(|f| f.gguf.tensors.get(prefix)) else { return Ok(None) };
        let info = g.tensor(name).with_context(|| format!("{name} is not in the pack"))?;
        ensure!(info.shape.len() == 2, "{name} has shape {:?}, expected a table of rows", info.shape);
        Ok(Some(info))
    }

    fn pack_prelude_table(&self, spec: &Spec, i: usize, global: usize, weight: &str) -> Result<Option<HostTable>> {
        let Some(pre) = spec.prelude.as_ref() else { return Ok(None) };
        let Some((prefix, dtype)) = pre.stored_as(weight).filter(|(_, d)| *d != "absent") else { return Ok(None) };
        let (Some(g), Some(info)) = (&self.gguf, self.pack_tensor(prefix)?) else { return Ok(None) };
        let h = pre.host.get(weight).with_context(|| format!("{weight} comes from {} and needs a [prelude.host] entry", info.name))?;
        let full = g.spec()?;
        let layers = full.prelude.as_ref().context("the pack's spec has no [prelude]")?;
        let (_, len) = layers.weights().into_iter().find(|(w, _)| w == weight).with_context(|| format!("the pack's spec has no prelude weight {weight}"))?;
        let (mut first, mut rows, mut total) = (0, 0, 0);
        for &l in &layers.layers {
            let here = full.prelude_weight_len(&len, l)? / full.prelude_weight_len(&h.row, l)?.max(1);
            first += if l < global { here } else { 0 };
            rows = if l == global { here } else { rows };
            total += here;
        }
        ensure!(rows > 0 && total == info.shape[0], "{} has {} rows, the layers use {total} and layer {global} uses {rows}", info.name, info.shape[0]);
        let cols = info.shape[1];
        let row_bytes = match (dtype, h.scale) {
            ("q6k", false) => crate::gguf::DeviceRows::packed_len(info.kind, 1, cols)?,
            ("fp8g", false) => cols,
            ("e8m0", true) => cols / crate::dequant::MXFP8.group,
            _ => bail!("{weight} of layer {i} cannot be read as {dtype} from {}", info.name),
        };
        let name = format!("{}.layers.{global}.{}.{weight}", self.root(), pre.module);
        let pack = Some(PackRows { tensor: info.name.clone(), first, scale: h.scale });
        Ok(Some(HostTable { weight: weight.to_string(), name, index: h.index.clone(), row_bytes, rows, pack }))
    }

    pub fn stored_prelude(&self, spec: &Spec, i: usize, global: usize) -> Result<Vec<(String, StoredParts<'_>)>> {
        let Some(pre) = spec.prelude.as_ref().filter(|pre| pre.slot(i).is_some()) else { return Ok(Vec::new()) };
        let p = format!("{}.layers.{global}.{}", self.root(), pre.module);
        let mut out = Vec::new();
        let hosted: Vec<String> = self.host_prelude_tables(spec, i, global)?.into_iter().map(|t| t.weight).collect();
        for (w, len) in pre.weights() {
            if hosted.contains(&w) {
                continue;
            }
            let Some((_, dtype)) = pre.stored_as(&w).filter(|(_, d)| *d != "f32") else { continue };
            let name = format!("{p}.{w}");
            if let Some(table) = self.pack_prelude_table(spec, i, global, &w)? {
                let mut bytes = Vec::new();
                self.host_rows(&table, &(0..table.rows as i32).collect::<Vec<_>>(), &mut bytes)?;
                out.push((w, StoredParts { elem: 1, parts: vec![Cow::Owned(bytes)] }));
                continue;
            }
            let want = match dtype {
                "bf16" => Dtype::BF16,
                "fp8" | "fp8g" => Dtype::F8_E4M3,
                "e8m0" => Dtype::F8_E8M0,
                "int4s16" | "f16" => {
                    let v = self.view(&name)?;
                    out.push((w, StoredParts { elem: v.dtype.bitsize() / 8, parts: vec![Cow::Borrowed(v.data)] }));
                    continue;
                }
                "absent" => {
                    out.push((w, StoredParts { elem: 1, parts: vec![Cow::Borrowed(&[0u8])] }));
                    continue;
                }
                o => bail!("{name} is stored as {o:?}, which the loader does not keep"),
            };
            let parts: Vec<&[u8]> = self
                .parts(&name)
                .iter()
                .map(|n| self.full_view(n))
                .map(|v| v.and_then(|v| if v.dtype == want { Ok(v.data) } else { bail!("{name} holds {:?}, not {want:?}", v.dtype) }))
                .collect::<Result<_>>()?;
            let bytes: usize = parts.iter().map(|b| b.len()).sum();
            let elem = want.bitsize() / 8;
            let expect = if dtype == "f16" { spec.prelude_weight_len(&len, i)? / 2 } else { spec.prelude_weight_len(&len, i)? };
            ensure!(bytes == expect * elem, "{name} holds {} values, expected {expect}", bytes / elem);
            out.push((w, StoredParts { elem, parts: parts.into_iter().map(Cow::Borrowed).collect() }));
        }
        Ok(out)
    }

    pub fn complete_prelude(&self, spec: &mut Spec, first_layer: usize) -> Result<()> {
        let root = self.root();
        let repo = spec.repo.clone();
        let Some(pre) = spec.prelude.as_mut() else { return Ok(()) };
        if let Some(t) = pre.token_map.clone() {
            let (map, size) = build_token_map(&tokenizer_json(&repo)?, &t.normalizer)?;
            ensure!(size == t.size, "[prelude.token_map] the tokenizer gives {size} compressed ids, the config expects {}; every hash multiplier derives from it", t.size);
            pre.params.insert(format!("{}_len", t.weight), map.len() as f64);
            pre.params.insert(format!("{}_pad", t.weight), f64::from(*map.get(t.pad).with_context(|| format!("pad token {} is outside the vocabulary", t.pad))?));
        }
        for (name, measure) in pre.measured.clone() {
            let (how, tensor) = measure.split_once(':').with_context(|| format!("[prelude.measured] {name} = {measure:?} is not max:<tensor> or len:<tensor>"))?;
            let mut rows = Vec::new();
            for &local in &pre.layers {
                let full = format!("{root}.layers.{}.{}.{tensor}", first_layer + local, pre.module);
                let ints = self.ints(&full)?;
                let v = match how {
                    "max" => {
                        let top = ints.iter().copied().max().with_context(|| format!("{full} is empty"))?;
                        ensure!(top >= 0, "{full} holds no non-negative id");
                        top as f64 + 1.0
                    }
                    "len" => ints.len() as f64,
                    o => bail!("[prelude.measured] {name}: {o:?} is not max or len"),
                };
                rows.push(vec![v]);
            }
            pre.lists.insert(name, rows);
        }
        let Some(&local) = pre.layers.first() else { return Ok(()) };
        let layer = first_layer + local;
        let mut words: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
        let mut params: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
        let module = pre.module.clone();
        let mut head_bytes: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        if let Some(p) = spec.prelude.as_ref() {
            for (w, h) in &p.host {
                head_bytes.insert(w.clone(), spec.prelude_weight_len(&h.row, local).unwrap_or(0));
            }
        }
        let pre = spec.prelude.as_mut().expect("a prelude");
        for (prefix, weight) in pre.stored.clone() {
            let name = format!("{root}.layers.{layer}.{module}.{weight}");
            if let Some(info) = self.pack_tensor(&prefix)? {
                let scale = weight.ends_with(".scale");
                let dtype = match (info.kind, scale) {
                    (GgmlType::Q6K, false) => "q6k",
                    (GgmlType::Q6K, true) => "absent",
                    (GgmlType::Other(39 | 43 | 46), false) => "fp8g",
                    (GgmlType::Other(39 | 43 | 46), true) => "e8m0",
                    (kind, _) => bail!("{} is {}, which the gather does not read", info.name, kind.name()),
                };
                words.insert(format!("{prefix}_dtype"), dtype.into());
                let group = crate::dequant::MXFP8.group;
                if dtype == "fp8g" {
                    params.insert(format!("{prefix}_group"), group as f64);
                    params.insert(format!("{prefix}_scale_cols"), (info.shape[1] / group) as f64);
                }
                continue;
            }
            if self.gguf.is_some() {
                continue;
            }
            if !self.has(&name) {
                if name.ends_with(".scale") {
                    let group = self.view(&name).is_ok_and(|v| v.dtype == Dtype::F16) && self.has(&format!("{}.weight", name.strip_suffix(".scale").unwrap()));
                    words.insert(format!("{prefix}_dtype"), if group { "int4s16" } else { "absent" }.into());
                }
                continue;
            }
            let paired_weight = name.strip_suffix(".scale").map(|m| format!("{m}.weight")).filter(|w| self.has(w));
            if paired_weight.is_some() && self.view(&name).is_ok_and(|v| v.dtype == Dtype::F16) {
                continue;
            }
            let grouped = name.strip_suffix(".weight").map(|m| format!("{m}.scale")).filter(|s| self.has(s) && self.view(s).is_ok_and(|v| v.dtype == Dtype::F8_E8M0));
            let pair = name.strip_suffix(".weight").map(|m| format!("{m}.scale")).filter(|s| self.has(s));
            let f16s = pair.clone().filter(|s| self.view(s).is_ok_and(|v| v.dtype == Dtype::F16));
            let dtype = match self.dtype_of(&name)? {
                Dtype::BF16 => "bf16",
                Dtype::F8_E4M3 if grouped.is_some() => "fp8g",
                Dtype::F8_E4M3 => "fp8",
                Dtype::F8_E8M0 => "e8m0",
                d if f16s.is_some() && matches!(d, Dtype::U8 | Dtype::I8 | Dtype::I32) => "int4s16",
                _ => "f32",
            };
            words.insert(format!("{prefix}_dtype"), dtype.into());
            params.remove(&format!("{prefix}_scale"));
            if let Some(scale) = &pair {
                let (scale_cols, scale_bytes) = self.view(scale).map(|v| (v.shape[v.shape.len() - 1], v.dtype.bitsize() / 8)).unwrap_or((0, 0));
                if scale_cols > 0 {
                    params.insert(format!("{prefix}_scale_cols"), scale_cols as f64);
                }
                let rows = (scale_cols > 0 && dtype != "int4s16").then(|| self.shape_of(&name).ok().map(|s| s.iter().product::<usize>() / scale_cols)).flatten();
                if let Some(rows) = rows {
                    params.insert(format!("{prefix}_group"), (rows * 8 / scale_bytes) as f64);
                }
            }
            if let ("fp8g", Some(scale)) = (dtype, &grouped) {
                let (w, s) = (self.shape_of(&name)?, self.shape_of(scale)?);
                ensure!(w.len() == 2 && s.len() == 2 && s[0] == w[0] && s[1] > 0 && w[1].is_multiple_of(s[1]), "{scale} {s:?} does not hold one e8m0 scale per group of {name} {w:?}");
                params.insert(format!("{prefix}_group"), (w[1] / s[1]) as f64);
            }
            if let ("int4s16", Some(scale)) = (dtype, &f16s) {
                let (w, s) = (self.shape_of(&name)?, self.shape_of(scale)?);
                ensure!(w.len() == 2 && s.len() == 2 && s[0] == w[0] && s[1] > 0 && w[1].is_multiple_of(s[1]), "{scale} {s:?} does not hold one f16 scale per group of {name} {w:?}");
                words.insert(format!("{prefix}_scale_dtype"), "f16".into());
                params.insert(format!("{prefix}_group"), (w[1] * 2 / s[1]) as f64);
            }
            if dtype == "fp8" {
                let scale_name = format!("{name}_scale");
                let s = self.floats(&scale_name, &self.view(&scale_name).with_context(|| format!("{name} is fp8 with no {scale_name} beside it"))?.shape)?;
                ensure!(s.len() == 1 && s[0].is_finite() && s[0] > 0.0, "{scale_name} is {s:?}, expected one positive scale for the whole table");
                params.insert(format!("{prefix}_scale"), s[0] as f64);
            }
        }
        pre.words = words;
        for (k, v) in params {
            pre.params.insert(k, v);
        }
        Ok(())
    }

    pub fn gated_head(&self, spec: &Spec) -> Result<Vec<(String, Vec<f32>)>> {
        if let Some(hc) = spec.hyper.as_ref().filter(|h| h.head.is_some()) {
            let module = hc.head.as_deref().unwrap_or_default();
            let (n, h) = (hc.streams, spec.dims.hidden);
            let root = self.root();
            return Ok(vec![
                ("hc_head_fn".into(), self.floats(&format!("{root}.{module}_fn"), &[n, n * h])?),
                ("hc_head_base".into(), self.floats(&format!("{root}.{module}_base"), &[n])?),
                ("hc_head_scale".into(), self.floats(&format!("{root}.{module}_scale"), &[1])?),
            ]);
        }
        let Some(h) = spec.gated_residual() else { return Ok(Vec::new()) };
        self.gated_load(spec, &crate::spec::GatedResidual::module_path(&h.module, self.root()), h.head_weights())
    }

    pub fn ple_layer(&self, spec: &Spec, p: &str, factor: f64) -> Result<Vec<(String, Vec<f32>)>> {
        let Some(pl) = spec.per_layer() else { return Ok(Vec::new()) };
        pl.weights("layer")
            .into_iter()
            .map(|(w, len)| {
                let values = self.flat(&format!("{p}.{w}"), spec.weight_len(&len)?)?;
                Ok((w.clone(), if factor == 1.0 { values } else { values.into_iter().map(|v| (v as f64 * factor) as f32).collect() }))
            })
            .collect()
    }

    pub fn input_weights(&self, spec: &Spec) -> Result<Vec<(String, Vec<f32>)>> {
        let Some(p) = &spec.inputs else { return Ok(Vec::new()) };
        p.weights().into_iter().map(|(w, len)| Ok((w.clone(), self.flat(&w, spec.weight_len(&len)?)?))).collect()
    }

    pub fn ple_head(&self, spec: &Spec) -> Result<Vec<(String, Vec<f32>)>> {
        let Some(pl) = spec.per_layer() else { return Ok(Vec::new()) };
        pl.weights("head").into_iter().map(|(w, len)| Ok((w.clone(), self.flat(&format!("{}.{w}", self.root()), spec.weight_len(&len)?)?))).collect()
    }

    fn gguf_stack(&self, g: &Gguf, name: &str, shape: &[usize], out: &mut Vec<u16>) -> Result<()> {
        let mapped = name.to_string();
        let info = g.tensor(&mapped).with_context(|| format!("{mapped} is not in the GGUF file"))?;
        ensure!(info.shape == shape, "{mapped} has shape {:?}, expected {shape:?}", info.shape);
        let mut values = vec![0f32; shape.iter().product()];
        crate::gguf::dequantize(info.kind, g.data(info), &mut values).with_context(|| mapped.clone())?;
        out.extend(values.into_iter().map(f32_to_bf16));
        Ok(())
    }

    fn gguf_moe_layer(&self, g: &Gguf, spec: &Spec, global: usize) -> Result<MoeWeights> {
        let m = spec.moe.as_ref().context("no [moe]")?;
        let (h, inter, e) = (spec.dims.hidden, m.expert_intermediate, m.experts);
        let shared = m.shared_intermediate > 0;
        ensure!(!shared || m.shared_intermediate == inter, "the shared expert must be as wide as the routed experts");
        let blk = format!("blk.{global}");
        let stack = |which: &str, rows: usize, cols: usize| -> Result<Stacked> {
            if m.quantized_experts {
                let shexp = format!("{blk}.ffn_{which}_shexp.weight");
                let uniform = if spec.runtime.offload.enabled() { ggml_stride(g, which, rows, cols)? } else { 0 };
                return ggml_stack(g, &format!("{blk}.ffn_{which}_exps.weight"), shared.then_some(shexp.as_str()), e, rows, cols, uniform);
            }
            let mut w = Vec::with_capacity((e + 1) * rows * cols);
            self.gguf_stack(g, &format!("{blk}.ffn_{which}_exps.weight"), &[e, rows, cols], &mut w)?;
            if shared {
                self.gguf_stack(g, &format!("{blk}.ffn_{which}_shexp.weight"), &[rows, cols], &mut w)?;
            }
            Ok(Stacked::Bf16(w))
        };
        let mut router = Vec::with_capacity(e * h);
        self.gguf_stack(g, &format!("{blk}.ffn_gate_inp.weight"), &[e, h], &mut router)?;
        let shared_gate = if m.shared_gate {
            let name = format!("{blk}.ffn_gate_inp_shexp.weight");
            let info = g.tensor(&name).with_context(|| format!("{name} is not in the GGUF file"))?;
            let mut v = vec![0f32; h];
            crate::gguf::dequantize(info.kind, g.data(info), &mut v)?;
            Some(v)
        } else {
            None
        };
        Ok(MoeWeights {
            router,
            shared_gate,
            score_bias: None,
            image_bias: None,
            router_bias: None,
            gate_up_bias: None,
            down_bias: None,
            hash_table: None,
            norms: None,
            gate: stack("gate", inter, h)?,
            up: stack("up", inter, h)?,
            down: stack("down", h, inter)?,
            shared: None,
        })
    }

    fn moe_layer(&self, spec: &Spec, p: &str, quant: Quant) -> Result<MoeWeights> {
        self.moe_layer_searched(spec, p, quant, true)
    }

    fn moe_layer_searched(&self, spec: &Spec, p: &str, quant: Quant, search: bool) -> Result<MoeWeights> {
        let pack = self.gguf.as_ref().and_then(|g| g.pack()).filter(|p| p.has_experts());
        if let Some(g) = &self.gguf
            && pack.is_none()
        {
            let global: usize = p.rsplit('.').next().and_then(|n| n.parse().ok()).context("GGUF layer index")?;
            return self.gguf_moe_layer(g, spec, global);
        }
        let m = spec.moe.as_ref().context("no [moe]")?;
        let (h, inter, e) = (m.width(spec.dims.hidden), m.expert_intermediate, m.experts);
        let router_cols = spec.dims.hidden;
        let (local, first) = (m.local_experts(), m.first_expert());
        let shared_slots = m.shared_slots();
        let total = local + shared_slots;
        let shared_module = format!("{p}.mlp.{}", m.shared_module);
        let module = |i: usize, which: &str| {
            if i < local { format!("{p}.mlp.experts.{}.{which}_proj", first + i) } else { format!("{shared_module}.{which}_proj") }
        };
        let stack = |which: &str, rows: usize, cols: usize| -> Result<Stacked> {
            if quant.is_fp8() {
                let mut values = Vec::with_capacity(total * rows * cols);
                let mut grid = Vec::new();
                for i in 0..total {
                    let (w, g) = match self.raw(&format!("{}.weight", module(i, which)), rows, cols)? {
                        Raw::Fp8 { w, grid: g, map, .. } if quant == Quant::Fp8Channel => (w, map.iter().flat_map(|&m| g[m as usize..m as usize + cols.div_ceil(FP8_BLOCK)].iter().copied()).collect()),
                        Raw::Fp8 { w, grid: g, .. } => (w, g),
                        other => match other.dequantized() {
                            Raw::Bf16 { w, cols } if quant == Quant::Fp8Channel => {
                                let (values, scales) = quantize_fp8_channel(&w, cols);
                                (Cow::Owned(values), scales[rows..].to_vec())
                            }
                            Raw::Bf16 { w, cols } => {
                                let (values, grid, _) = quantize_fp8_block128(&w, cols);
                                (Cow::Owned(values), grid)
                            }
                            _ => bail!("{} is not FP8", module(i, which)),
                        },
                    };
                    values.extend_from_slice(&w);
                    grid.extend_from_slice(&g);
                }
                Ok(Stacked::Fp8 { values, grid })
            } else if quant == Quant::Nvfp4G16 {
                let mut packed = Vec::with_capacity(total * rows * cols / 2);
                let mut scales = Vec::with_capacity(total * rows * cols / crate::nvfp4::GROUP);
                let mut inv_global = Vec::with_capacity(total);
                let mut input_global = f32::MAX;
                for i in 0..total {
                    let f = self.fp4_or_requant(spec, &module(i, which), rows, cols, search)?;
                    packed.extend_from_slice(&f.packed);
                    scales.extend_from_slice(&f.scales);
                    inv_global.push(1.0 / f.global);
                    if f.input_global > 0.0 {
                        input_global = input_global.min(f.input_global);
                    }
                }
                Ok(Stacked::Fp4 { packed, scales, inv_global, input_global })
            } else {
                let mut w = Vec::with_capacity(total * rows * cols);
                for i in 0..local {
                    w.extend_from_slice(&self.bf16(&format!("{}.weight", module(i, which)), &[rows, cols])?);
                }
                if shared_slots == 1 {
                    w.extend_from_slice(&self.bf16(&format!("{}.weight", module(local, which)), &[rows, cols])?);
                } else if shared_slots > 1 {
                    let name = format!("{}.weight", module(local, which));
                    if which == "down" {
                        let all = self.bf16(&name, &[rows, cols * shared_slots])?;
                        for s in 0..shared_slots {
                            for r in 0..rows {
                                let start = r * cols * shared_slots + s * cols;
                                w.extend_from_slice(&all[start..start + cols]);
                            }
                        }
                    } else {
                        w.extend_from_slice(&self.bf16(&name, &[rows * shared_slots, cols])?);
                    }
                }
                Ok(Stacked::Bf16(w))
            }
        };
        let shared_gate = if m.shared_gate { Some(self.floats(&format!("{shared_module}_gate.weight"), &[1, router_cols])?) } else { None };
        let (gate, up, down) = match &m.expert_block {
            _ if pack.is_some() => self.pack_moe_stacks(pack.context("a pack")?, spec, p, &shared_module)?,
            _ if m.expert_trellis.is_some() => {
                let t = m.expert_trellis.unwrap();
                let [gate, up, down] = ["gate", "up", "down"].map(|which| {
                    let (rows, cols) = if which == "down" { (h, inter) } else { (inter, h) };
                    self.trellis_stack(t, &module, local, shared_slots, which, rows, cols)
                });
                (gate?, up?, down?)
            }
            Some(format) => {
                let per_expert = self.has(&format!("{p}.mlp.experts.0.gate_proj.weight"));
                ensure!(shared_slots == 0 || (per_expert && shared_slots == 1), "block quantised experts do not support wide shared experts yet");
                ensure!(per_expert || local == e, "stacked block quantised experts do not support an expert split yet");
                if per_expert {
                    let both = ["gate", "up", "down"].map(|which| {
                        let (rows, cols) = if which == "down" { (h, inter) } else { (inter, h) };
                        self.block_per_expert(format, &module, local, shared_slots, which, rows, cols)
                    });
                    let [gate, up, down] = both;
                    (gate?, up?, down?)
                } else {
                    let (gate, up) = self.block_gate_up(format, &format!("{p}.mlp.experts.gate_up_proj"), e, inter, h, m.gate_up_interleaved)?;
                    (gate, up, self.block_stack(format, &format!("{p}.mlp.experts.down_proj"), e, h, inter)?)
                }
            }
            None if m.experts_transposed && self.has(&format!("{p}.mlp.experts.gate_up_proj")) => {
                ensure!(quant == Quant::Bf16, "transposed fused experts are bf16 only");
                ensure!(shared_slots <= 1, "transposed fused experts take at most one shared expert");
                let fused = self.bf16(&format!("{p}.mlp.experts.gate_up_proj"), &[e, h, 2 * inter])?;
                let stored_down = self.bf16(&format!("{p}.mlp.experts.down_proj"), &[e, inter, h])?;
                let (mut gate, mut up, mut down) = (Vec::new(), Vec::new(), Vec::new());
                for x in first..first + local {
                    let (g, d) = (&fused[x * h * 2 * inter..(x + 1) * h * 2 * inter], &stored_down[x * inter * h..(x + 1) * inter * h]);
                    for r in 0..inter {
                        gate.extend((0..h).map(|c| g[c * 2 * inter + r]));
                        up.extend((0..h).map(|c| g[c * 2 * inter + inter + r]));
                    }
                    for r in 0..h {
                        down.extend((0..inter).map(|c| d[c * h + r]));
                    }
                }
                if shared_slots == 1 {
                    gate.extend_from_slice(&self.bf16(&format!("{shared_module}.gate_proj.weight"), &[inter, h])?);
                    up.extend_from_slice(&self.bf16(&format!("{shared_module}.up_proj.weight"), &[inter, h])?);
                    down.extend_from_slice(&self.bf16(&format!("{shared_module}.down_proj.weight"), &[h, inter])?);
                }
                (Stacked::Bf16(gate), Stacked::Bf16(up), Stacked::Bf16(down))
            }
            None if m.fused_experts && self.fused_expert_name(p, "gate_up_proj").is_some() => {
                ensure!(quant == Quant::Bf16, "fused experts are bf16 only");
                let shared = m.shared_intermediate;
                let fused = self.bf16(&self.fused_expert_name(p, "gate_up_proj").unwrap_or_default(), &[e, 2 * inter, h])?;
                let (mut gate, mut up) = split_gate_up(&fused[first * 2 * inter * h..(first + local) * 2 * inter * h], h, local, inter, false);
                let down_name = self.fused_expert_name(p, "down_proj").with_context(|| format!("{p}.mlp.experts has a fused gate_up_proj but no fused down_proj"))?;
                let mut down = self.bf16(&down_name, &[e, h, inter])?[first * h * inter..(first + local) * h * inter].to_vec();
                if shared > 0 && self.has(&format!("{shared_module}.input_linear.weight")) {
                    let both = self.bf16(&format!("{shared_module}.input_linear.weight"), &[2 * shared, h])?;
                    gate.extend_from_slice(&both[..shared * h]);
                    up.extend_from_slice(&both[shared * h..]);
                    let all = self.bf16(&format!("{shared_module}.output_linear.weight"), &[h, shared])?;
                    for s in 0..shared_slots {
                        for r in 0..h {
                            let start = r * shared + s * inter;
                            down.extend_from_slice(&all[start..start + inter]);
                        }
                    }
                } else if shared > 0 && shared_slots > 0 {
                    ensure!(shared_slots == 1, "fused experts take one shared expert of the routed width");
                    gate.extend_from_slice(&self.bf16(&format!("{shared_module}.gate_proj.weight"), &[inter, h])?);
                    up.extend_from_slice(&self.bf16(&format!("{shared_module}.up_proj.weight"), &[inter, h])?);
                    down.extend_from_slice(&self.bf16(&format!("{shared_module}.down_proj.weight"), &[h, inter])?);
                }
                (Stacked::Bf16(gate), Stacked::Bf16(up), Stacked::Bf16(down))
            }
            None if spec.mlp.mapped.is_some() => (Stacked::Bf16(vec![0; 8]), stack("up", inter, h)?, stack("down", h, inter)?),
            None => (stack("gate", inter, h)?, stack("up", inter, h)?, stack("down", h, inter)?),
        };
        Ok(MoeWeights {
            router: self.bf16(&format!("{p}.mlp.{}.weight", m.router_module), &[e, router_cols])?.into_owned(),
            shared_gate,
            score_bias: if m.score_bias && !m.is_hashed(layer_index(p)) { Some(self.floats(&format!("{p}.mlp.{}.e_score_correction_bias", m.router_module), &[e])?) } else { None },
            image_bias: if m.image_bias && m.score_bias && !m.is_hashed(layer_index(p)) { Some(self.floats(&format!("{p}.mlp.{}.e_score_correction_bias_vl", m.router_module), &[e])?) } else { None },
            router_bias: if m.router_bias { Some(self.floats(&format!("{p}.mlp.{}.bias", m.router_module), &[e])?) } else { None },
            gate_up_bias: if m.expert_bias { Some(self.expert_gate_up_bias(&format!("{p}.mlp.experts.gate_up_proj_bias"), e, inter, m.gate_up_interleaved)?) } else { None },
            down_bias: if m.expert_bias { Some(self.floats(&format!("{p}.mlp.experts.down_proj_bias"), &[e, h])?) } else { None },
            hash_table: match (&m.hash_table, m.is_hashed(layer_index(p))) {
                (Some(t), true) => Some(self.int_table(&format!("{p}.mlp.{}.{t}", m.router_module), m.top_k())?),
                _ => None,
            },
            norms: if m.parallel_dense { Some(self.parallel_norms(spec, m, p)?) } else { None },
            gate,
            up,
            down,
            shared: None,
        })
    }

    fn drafter_moe_layer(&self, g: &Gguf, spec: &Spec, p: &str) -> Result<MoeWeights> {
        let m = spec.moe.as_ref().context("no [moe]")?;
        let (h, inter, e) = (spec.dims.hidden, m.expert_intermediate, m.experts);
        ensure!(m.shared_slots() == 1, "a pack's drafter has one shared expert, the spec has {}", m.shared_slots());
        let dims = [("gate", inter, h), ("up", inter, h), ("down", h, inter)];
        let [gate, up, down] = self.drafter_routed(g, spec, p)?;
        let shared = |(which, rows, cols): (&str, usize, usize)| -> Result<Vec<u16>> { Ok(self.bf16(&format!("{p}.mlp.{}.{which}_proj.weight", m.shared_module), &[rows, cols])?.into_owned()) };
        Ok(MoeWeights {
            router: self.bf16(&format!("{p}.mlp.{}.weight", m.router_module), &[e, h])?.into_owned(),
            shared_gate: None,
            score_bias: m.score_bias.then(|| self.floats(&format!("{p}.mlp.{}.e_score_correction_bias", m.router_module), &[e])).transpose()?,
            image_bias: None,
            router_bias: None,
            gate_up_bias: None,
            down_bias: None,
            hash_table: None,
            norms: None,
            gate,
            up,
            down,
            shared: Some([shared(dims[0])?, shared(dims[1])?, shared(dims[2])?]),
        })
    }

    fn drafter_routed(&self, g: &Gguf, spec: &Spec, p: &str) -> Result<[Stacked; 3]> {
        let m = spec.moe.as_ref().context("no [moe]")?;
        let (h, inter, e) = (spec.dims.hidden, m.expert_intermediate, m.experts);
        let routed = |(which, rows, cols): (&str, usize, usize)| -> Result<Stacked> {
            let (info, data) = self.gguf_tensor(g, &format!("{p}.mlp.experts.{which}_proj.weight"), &[e, rows, cols])?;
            ensure!(info.kind == GgmlType::Other(crate::basalt::MXFP4_TYPE), "{} is {}, not MXFP4", info.name, info.kind.name());
            let each = data.len() / e;
            let (packed, scales) = padded_mxfp4(&data[m.first_expert() * each..(m.first_expert() + m.local_experts()) * each], cols)?;
            Ok(Stacked::Block { packed, scales })
        };
        Ok([routed(("gate", inter, h))?, routed(("up", inter, h))?, routed(("down", h, inter))?])
    }

    pub fn drafter_experts(&self, spec: &Spec, layer: usize) -> Result<[Stacked; 3]> {
        let own = spec.drafter_spec().context("the drafter has no experts of its own")?;
        let drafter = self.drafter()?.context("the checkpoint has no drafter section")?;
        let g = drafter.gguf.as_ref().context("the drafter is not a GGUF section")?;
        drafter.drafter_routed(g, &own, &format!("mtp.{layer}"))
    }

    fn pack_moe_stacks(&self, pack: &crate::basalt::Pack, spec: &Spec, p: &str, shared_module: &str) -> Result<(Stacked, Stacked, Stacked)> {
        let m = spec.moe.as_ref().context("no [moe]")?;
        let (h, inter, shared) = (m.width(spec.dims.hidden), m.expert_intermediate, m.shared_slots());
        let layout = pack.expert_layout()?.context("the pack has no expert layout")?;
        ensure!(layout.experts_per_layer == m.experts, "the pack has {} experts per layer, the model has {}", layout.experts_per_layer, m.experts);
        let layer = layer_index(p);
        let first = layer * m.experts + m.first_expert();
        let experts = layout.experts.get(first..first + m.local_experts()).filter(|e| e.iter().all(|e| e.layer == layer)).with_context(|| format!("the pack has no experts for layer {layer}"))?;
        ensure!(shared <= 1, "a pack takes at most one shared expert");
        let shared_name = |_: usize, which: &str| format!("{shared_module}.{which}_proj");
        let dims = [("gate", inter, h), ("up", inter, h), ("down", h, inter)];
        let (kind, mut stacks) = match &m.expert_block {
            Some(_) => (filed::FiledKind::Block, mxfp4_pages(pack, experts)?),
            None => (filed::FiledKind::Trellis, pair1_pages(pack, experts)?),
        };
        for (components, (which, rows, cols)) in stacks.iter_mut().zip(dims) {
            if shared == 0 {
                continue;
            }
            if let Some(format) = m.expert_block {
                let Stacked::Block { packed, scales } = self.block_per_expert(&format, &shared_name, 0, 1, which, rows, cols)? else { bail!("shared {which} did not pack") };
                for (component, bytes) in components.iter_mut().zip([packed, scales]) {
                    ensure!(bytes.len() == component.per, "shared {which} packs to {} bytes, an expert to {}", bytes.len(), component.per);
                    component.pages.push(filed::Page::Held(bytes));
                }
            } else {
                let rows = self.bf16(&format!("{}.weight", shared_name(0, which)), &[rows, cols])?;
                let component = components.last_mut().context("trellis experts have a shared component")?;
                component.per = rows.len() * 2;
                component.pages.push(filed::Page::Held(rows.iter().flat_map(|v| v.to_le_bytes()).collect()));
            }
        }
        let pack = self.gguf.as_ref().and_then(|g| g.shared_pack()).context("a pack")?;
        let [gate, up, down] = stacks.map(|components| Stacked::Filed(filed::FiledStack { pack: pack.clone(), kind, components }));
        Ok((gate, up, down))
    }

    fn fused_expert_name(&self, p: &str, which: &str) -> Option<String> {
        let bare = format!("{p}.mlp.experts.{which}");
        [format!("{bare}.weight"), bare].into_iter().find(|n| self.has(n))
    }

    fn parallel_norms(&self, spec: &Spec, m: &crate::spec::Moe, p: &str) -> Result<ParallelNorms> {
        let h = spec.dims.hidden;
        let router = match &m.router_norm {
            Some(t) => self.f32(&format!("{p}.{t}"), h)?.into_iter().map(|v| (v as f64 * m.router_norm_scale) as f32).collect(),
            None => vec![m.router_norm_scale as f32; h],
        };
        Ok(ParallelNorms {
            router,
            input: match &m.input_norm {
                Some(t) => self.norm(spec, &format!("{p}.{t}"), h)?,
                None => self.norm(spec, &format!("{p}.post_attention_layernorm.weight"), h)?,
            },
            expert_scale: match &m.expert_scale {
                Some(t) => self.f32(&format!("{p}.{t}"), m.experts)?,
                None => vec![1.0; m.experts],
            },
            post_dense: self.norm(spec, &format!("{p}.{}", crate::plan::NormKind::PostDense.tensor()), h)?,
            post_experts: self.norm(spec, &format!("{p}.{}", crate::plan::NormKind::PostExperts.tensor()), h)?,
        })
    }

    fn expert_gate_up_bias(&self, name: &str, experts: usize, inter: usize, interleaved: bool) -> Result<Vec<f32>> {
        let fused = self.floats(name, &[experts, 2 * inter])?;
        let mut out = Vec::with_capacity(fused.len());
        for e in 0..experts {
            let row = &fused[e * 2 * inter..(e + 1) * 2 * inter];
            let part = |which: usize| (0..inter).map(move |r| row[if interleaved { 2 * r + which } else { which * inter + r }]);
            out.extend(part(0));
            out.extend(part(1));
        }
        Ok(out)
    }

    fn int_table(&self, name: &str, width: usize) -> Result<Vec<i32>> {
        let v = self.view(name)?;
        ensure!(v.shape.len() == 2 && v.shape[1] == width, "{name} has shape {:?}, expected [vocab, {width}]", v.shape);
        self.ints(name)
    }

    pub fn ints(&self, name: &str) -> Result<Vec<i32>> {
        let v = self.view(name)?;
        match v.dtype {
            Dtype::I64 => Ok(v.data.as_chunks::<8>().0.iter().map(|b| i64::from_le_bytes(*b) as i32).collect()),
            Dtype::I32 => Ok(v.data.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect()),
            other => bail!("{name} is {other:?}, expected an integer table"),
        }
    }

    fn block_per_expert(&self, format: &crate::dequant::BlockFormat, module: &dyn Fn(usize, &str) -> String, local: usize, shared: usize, which: &str, rows: usize, cols: usize) -> Result<Stacked> {
        ensure!(format.device_packed() && cols.is_multiple_of(format.group), "{which} experts with {cols} columns do not fit {format:?}");
        let padded = format.padded_cols(cols);
        let (mut packed, mut scales) = (Vec::new(), Vec::new());
        for i in 0..local + shared {
            let name = format!("{}.weight", module(i, which));
            let scale = format!("{}.scale", module(i, which));
            let (p, s) = if self.has(&scale) && self.view(&scale)?.dtype == Dtype::F8_E8M0 && matches!(self.view(&name)?.dtype, Dtype::I8 | Dtype::U8 | Dtype::I32) {
                let (w, s) = (self.shaped(&name, &[rows, cols / 2])?, self.shaped(&scale, &[rows, cols / format.group])?);
                (w.data.to_vec(), s.data.to_vec())
            } else {
                quantize_block_e2m1(&self.bf16(&name, &[rows, cols])?, cols, format.group)
            };
            packed.extend(format.pad_rows(&p, cols / 2, padded / 2));
            scales.extend(format.pad_rows(&s, cols / format.group, padded / format.group));
        }
        Ok(Stacked::Block { packed, scales })
    }

    fn trellis_stack(&self, t: kir::trellis::Trellis, module: &dyn Fn(usize, &str) -> String, local: usize, shared: usize, which: &str, rows: usize, cols: usize) -> Result<Stacked> {
        let (k, n) = (cols, rows);
        let (mut tiles, mut slots, mut shared_rows) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..local {
            let m = module(i, which);
            let trellis = self.view(&format!("{m}.trellis"))?;
            ensure!(trellis.dtype == Dtype::I16, "{m}.trellis is {:?}, not I16", trellis.dtype);
            let codebook = kir::trellis::MARKERS.iter().find(|(name, _)| self.has(&format!("{m}.{name}"))).map_or(kir::trellis::Codebook::ThreeInst, |(_, c)| *c);
            let (stored, shape) = kir::trellis::Trellis::from_shape(&trellis.shape, codebook).map_err(|e| anyhow::anyhow!("{m}: {e}"))?;
            ensure!(stored.words == t.words, "{m} stores {} bits per weight but the config says {}", stored.bits(), t.bits());
            ensure!((shape.k(), shape.n()) == (k, n), "{m}.trellis covers {}x{}, expected {k}x{n}", shape.k(), shape.n());
            let half = |name: &str, len: usize| -> Result<Vec<u16>> {
                let v = self.shaped(&format!("{m}.{name}"), &[len])?;
                ensure!(v.dtype == Dtype::F16, "{m}.{name} is {:?}, not F16", v.dtype);
                Ok(v.data.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect())
            };
            tiles.extend_from_slice(trellis.data);
            slots.extend(stored.scale_slot(&half("suh", k)?, &half("svh", n)?).as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)));
        }
        for s in 0..shared {
            shared_rows.extend_from_slice(&self.bf16(&format!("{}.weight", module(local + s, which)), &[rows, cols])?);
        }
        Ok(Stacked::Trellis { tiles, slots, shared: shared_rows })
    }

    fn block_stack(&self, format: &crate::dequant::BlockFormat, name: &str, experts: usize, rows: usize, cols: usize) -> Result<Stacked> {
        let blocks = self.view(&format!("{name}_blocks"))?;
        let scales = self.view(&format!("{name}_scales"))?;
        ensure!(blocks.dtype == Dtype::U8 && scales.dtype == Dtype::U8, "{name} blocks and scales must be U8");
        ensure!(blocks.shape.first() == Some(&experts) && scales.shape.first() == Some(&experts), "{name} is not stacked over {experts} experts");
        ensure!(
            blocks.data.len() == format.packed_len(experts * rows * cols),
            "{name}_blocks holds {} bytes, expected {} for {experts}x{rows}x{cols}",
            blocks.data.len(),
            format.packed_len(experts * rows * cols)
        );
        if format.device_packed() {
            ensure!(cols.is_multiple_of(format.group), "{name} has {cols} columns, not a whole number of groups of {}", format.group);
            ensure!(scales.data.len() == experts * rows * cols / format.group, "{name}_scales holds {} bytes, expected {}", scales.data.len(), experts * rows * cols / format.group);
            let padded = format.padded_cols(cols);
            let packed = format.pad_rows(blocks.data, cols / 2, padded / 2);
            let scales = format.pad_rows(scales.data, cols / format.group, padded / format.group);
            return Ok(Stacked::Block { packed, scales });
        }
        Ok(Stacked::Bf16(format.decode_bf16(blocks.data, scales.data).with_context(|| name.to_string())?))
    }

    fn block_gate_up(&self, format: &crate::dequant::BlockFormat, name: &str, experts: usize, inter: usize, h: usize, interleaved: bool) -> Result<(Stacked, Stacked)> {
        Ok(match self.block_stack(format, name, experts, 2 * inter, h)? {
            Stacked::Block { packed, scales } => {
                let padded = format.padded_cols(h);
                let (gp, up) = split_gate_up(&packed, padded / 2, experts, inter, interleaved);
                let (gs, us) = split_gate_up(&scales, padded / format.group, experts, inter, interleaved);
                (Stacked::Block { packed: gp, scales: gs }, Stacked::Block { packed: up, scales: us })
            }
            Stacked::Bf16(fused) => {
                let (gate, up) = split_gate_up(&fused, h, experts, inter, interleaved);
                (Stacked::Bf16(gate), Stacked::Bf16(up))
            }
            _ => unreachable!("block stacks are packed or bf16"),
        })
    }

    fn has_input_scale(&self, module: &str) -> bool {
        self.has(&format!("{module}.input_scale")) || self.has(&format!("{module}.input_global_scale"))
    }

    fn require_activation_scales(&self, spec: &Spec, i: usize, global: usize, p: &str) -> Result<()> {
        use crate::spec::ActQuant;
        let mut modules: Vec<String> = Vec::new();
        if spec.mlp.act_quant == ActQuant::Fp4 && spec.mlp_quant(i) == Quant::Nvfp4G16 && !spec.moe.as_ref().is_some_and(|m| m.is_sparse(i)) {
            modules.extend(["gate_proj", "up_proj", "down_proj"].map(|m| format!("{p}.mlp.{m}")));
        }
        if let Some(missing) = modules.iter().find(|m| !self.has_input_scale(m)) {
            bail!("layer {global}: {missing} has no input_scale, so this checkpoint is weight-only for those layers; remove act_quant (and [mlp] act_quant) from the spec");
        }
        Ok(())
    }

    fn is_fp4(&self, module: &str) -> bool {
        self.has(&format!("{module}.weight_packed")) || (self.has(&format!("{module}.weight_scale_2")) && self.view(&format!("{module}.weight")).is_ok_and(|v| v.dtype == Dtype::U8))
    }

    fn scalar(&self, name: &str) -> Result<f32> {
        let shape = self.view(name)?.shape;
        ensure!(shape.iter().product::<usize>() == 1, "{name} has shape {shape:?}, expected one value");
        Ok(self.floats(name, &shape)?[0])
    }

    fn global_scale(&self, module: &str, divisor: &str, multiplier: &str) -> Result<Option<f32>> {
        if self.has(&format!("{module}.{divisor}")) {
            return Ok(Some(self.scalar(&format!("{module}.{divisor}"))?));
        }
        if self.has(&format!("{module}.{multiplier}")) {
            return Ok(Some(1.0 / self.scalar(&format!("{module}.{multiplier}"))?));
        }
        Ok(None)
    }

    fn fp4_or_requant(&self, spec: &Spec, module: &str, rows: usize, cols: usize, search: bool) -> Result<crate::nvfp4::Fp4<'_>> {
        if self.is_fp4(module) {
            return self.fp4(module, rows, cols);
        }
        if spec.quantized_at_load() {
            return match self.served(spec, || Ok(self.raw(&format!("{module}.weight"), rows, cols)?.dequantized()), Quant::Nvfp4G16, module, search)? {
                Matrix::Fp4(f) => Ok(f),
                _ => bail!("{module} did not quantise to nvfp4"),
            };
        }
        match self.raw(&format!("{module}.weight"), rows, cols)?.dequantized() {
            Raw::Bf16 { w, cols } => Ok(quantize_nvfp4(&w, cols)),
            _ => bail!("{module} did not decode to bf16"),
        }
    }

    pub fn fp4(&self, module: &str, rows: usize, cols: usize) -> Result<crate::nvfp4::Fp4<'_>> {
        use crate::nvfp4::GROUP;
        let weight = if self.has(&format!("{module}.weight_packed")) { format!("{module}.weight_packed") } else { format!("{module}.weight") };
        let packed = self.shaped(&weight, &[rows, cols / 2])?;
        ensure!(packed.dtype == Dtype::U8, "{weight} is {:?}, expected U8", packed.dtype);
        let scale_name = format!("{module}.weight_scale");
        let decoded;
        let scale_bytes: Cow<'_, [u8]> = if !self.has(&scale_name) && self.has(&format!("{scale_name}.csf32_bases")) {
            decoded = self.csf_scales(&scale_name, rows, cols / GROUP)?;
            Cow::Owned(decoded)
        } else {
            let scales = self.shaped(&scale_name, &[rows, cols / GROUP])?;
            ensure!(scales.dtype == Dtype::F8_E4M3, "{module}.weight_scale is {:?}, expected F8_E4M3", scales.dtype);
            Cow::Borrowed(scales.data)
        };
        let global = self.global_scale(module, "weight_global_scale", "weight_scale_2")?.with_context(|| format!("{module} has no weight_global_scale or weight_scale_2"))?;
        let mut m = crate::nvfp4::Fp4::new(Cow::Borrowed(packed.data), scale_bytes, global, rows, cols)?;
        m.input_global = self.global_scale(module, "input_global_scale", "input_scale")?.unwrap_or(0.0);
        Ok(m)
    }

    pub fn csf_scales(&self, scale: &str, rows: usize, columns: usize) -> Result<Vec<u8>> {
        let part = |p: &str, dtype: Dtype| -> Result<&[u8]> {
            let name = format!("{scale}.csf32_{p}");
            let v = self.view(&name)?;
            ensure!(v.dtype == dtype && v.shape.len() == 1, "{name} is {:?} {:?}, expected {dtype:?} [n]", v.dtype, v.shape);
            Ok(v.data)
        };
        let words16 = |b: &[u8]| -> Vec<u16> { b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() };
        let page_bases: Vec<u32> = part("page_bases", Dtype::U32)?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let offsets = words16(part("offsets", Dtype::U16)?);
        let exceptions = words16(part("exceptions", Dtype::U16)?);
        let plane = crate::csf::CsfPlane { rows, columns, bases: part("bases", Dtype::U8)?, codes: part("codes", Dtype::U8)?, page_bases: &page_bases, offsets: &offsets, exceptions: &exceptions };
        plane.decode().with_context(|| scale.to_string())
    }

    pub fn drop_absent_mtp(&self, spec: &mut Spec) -> bool {
        let probe = match spec.mtp.as_ref().and_then(|m| m.block.as_ref()) {
            Some(_) => "mtp.0.main_proj.weight".to_string(),
            None => spec.mtp_layout().fc,
        };
        let drafter = self.gguf.as_ref().is_some_and(|g| g.has_drafter());
        let absent = spec.mtp.is_some() && !drafter && !self.has(&probe);
        if absent {
            spec.mtp = None;
        }
        absent
    }

    pub fn block_draft(&self, spec: &Spec) -> Result<BlockDraftWeights> {
        self.block_draft_with(spec, |_, layer| Ok(layer))
    }

    pub fn block_draft_with<L>(&self, spec: &Spec, place: impl FnMut(usize, BlockLayerWeights) -> Result<L>) -> Result<BlockDraftWeights<L>> {
        match self.drafter()? {
            Some(d) => d.block_draft_weights(spec, place),
            None => self.block_draft_weights(spec, place),
        }
    }

    fn drafter_matrix(&self, spec: &Spec, tensor: &str, name: &str, shape: &[usize]) -> Result<NodeMatrix> {
        if spec.drafter_stores_blocks(tensor) {
            return Ok(NodeMatrix::Blocks(self.mxfp8_blocks(name, shape.iter().product())?.into_owned()));
        }
        Ok(NodeMatrix::Floats(self.floats(name, shape)?))
    }

    fn block_draft_weights<L>(&self, spec: &Spec, mut place: impl FnMut(usize, BlockLayerWeights) -> Result<L>) -> Result<BlockDraftWeights<L>> {
        let own = spec.drafter_spec();
        let moe_spec = own.as_ref().unwrap_or(spec);
        let (m, b) = spec.block_drafter().context("the spec has no block drafter")?;
        let h = spec.dims.hidden;
        let taps = spec.hyper.as_ref().map_or(0, |x| x.taps.len());
        let mut layers = Vec::new();
        for s in 0..m.layers {
            let p = format!("mtp.{s}");
            let attn = format!("{p}.self_attn");
            let mut extra = Vec::new();
            for bind in spec.attention.node.iter().flat_map(|n| n.bind.values()) {
                if let crate::graph::Bind::Weight { weight, len } = bind
                    && weight == "sinks"
                    && !extra.iter().any(|(n, _): &(String, Vec<f32>)| n == weight)
                {
                    extra.push((weight.clone(), self.flat(&format!("{attn}.{weight}"), spec.weight_len(len)?)?));
                }
            }
            for t in ["q_a_norm", "kv_norm"] {
                let name = format!("{attn}.{t}.weight");
                ensure!(self.has(&name), "the checkpoint has no {name}");
                let shape = self.shape_of(&name)?;
                extra.push((t.to_string(), self.floats(&name, &shape)?));
            }
            let mut matrices = Vec::new();
            for t in ["q_a_proj", "q_b_proj", "kv_proj", "o_a_proj", "o_b_proj"] {
                let name = format!("{attn}.{t}.weight");
                ensure!(self.has(&name), "the checkpoint has no {name}");
                matrices.push((t.to_string(), self.drafter_matrix(spec, t, &name, &self.shape_of(&name)?)?));
            }
            let moe = Some(match &self.gguf {
                Some(g) => self.drafter_moe_layer(g, moe_spec, &p)?,
                None => self.moe_layer_searched(moe_spec, &p, if spec.quant == Quant::Fp8Block128 { Quant::Fp8Block128 } else { Quant::Bf16 }, false)?,
            });
            let layer = BlockLayerWeights {
                ln1: self.norm(spec, &format!("{p}.input_layernorm.weight"), h)?,
                ln2: self.norm(spec, &format!("{p}.post_attention_layernorm.weight"), h)?,
                hyper: self.hyper(spec, &p)?,
                extra,
                matrices,
                moe,
            };
            layers.push(place(s, layer)?);
        }
        let last = format!("mtp.{}", m.layers - 1);
        let rank = b.markov_rank;
        Ok(BlockDraftWeights {
            main_proj: self.drafter_matrix(spec, "main_proj", "mtp.0.main_proj.weight", &[h, taps * h])?,
            main_norm: self.f32("mtp.0.main_norm.weight", h)?,
            layers,
            final_norm: self.f32(&format!("{last}.norm.weight"), h)?,
            markov_embed: self.floats(&format!("{last}.markov_head.embed.weight"), &[spec.dims.vocab, rank])?,
            markov_head: self.floats(&format!("{last}.markov_head.head.weight"), &[spec.dims.vocab, rank])?,
            confidence: self.floats(&format!("{last}.confidence_head.proj.weight"), &[1, h + rank])?,
        })
    }

    pub fn mtp<'a>(&'a self, spec: &Spec) -> Result<MtpWeights<'a>> {
        let (h, inter) = (spec.dims.hidden, spec.dims.intermediate);
        let lay = spec.mtp_layout();
        ensure!(self.has(&lay.fc), "the checkpoint has no {}", lay.fc);
        let bf16 = |r: Raw<'a>, what: &str| -> Result<Matrix<'a>> { r.dequantized().into_matrix(Quant::Bf16, what) };
        let p = lay.layer.as_str();
        let attn = self.attention_as(spec, &format!("{p}.self_attn"), true, Block::Full, false, 0)?;
        let sparse = spec.moe.is_some();
        let (gate_up, down, moe) = if sparse {
            let dummy = || Matrix::Bf16(Cow::Owned(vec![0; 8]));
            (dummy(), dummy(), Some(self.moe_layer(spec, p, if spec.quant == Quant::Fp8Block128 { Quant::Fp8Block128 } else { Quant::Bf16 })?))
        } else {
            let gate = self.raw(&format!("{p}.mlp.gate_proj.weight"), inter, h)?.dequantized();
            let up = self.raw(&format!("{p}.mlp.up_proj.weight"), inter, h)?.dequantized();
            let down = self.raw(&format!("{p}.mlp.down_proj.weight"), h, inter)?;
            (Raw::interleave(gate, up)?.into_matrix(Quant::Bf16, "mtp gate_up")?, bf16(down, "mtp down_proj")?, None)
        };
        let streamed = spec.streamed_mtp();
        let gated = spec.gated_residual().is_some();
        let width = spec.draft_width();
        Ok(MtpWeights {
            fc: bf16(self.raw(&lay.fc, h, if streamed { h } else { 2 * h })?, "mtp.fc")?,
            fc_hidden: match lay.fc_hidden.as_deref() {
                Some(name) => Some(bf16(self.raw(name, h, h)?, "mtp.fc_hidden")?),
                None => None,
            },
            norm_embed: self.norm(spec, &lay.norm_embed, h)?,
            norm_hidden: self.norm(spec, &lay.norm_hidden, width)?,
            layer: Layer {
                ln1: if gated { vec![0.0; 1] } else { self.norm(spec, &format!("{p}.input_layernorm.weight"), h)? },
                ln2: if gated { vec![0.0; 1] } else { self.norm(spec, &format!("{p}.post_attention_layernorm.weight"), h)? },
                ln_pre_mlp: None,
                ln_post_mlp: None,
                mixer: Mixer::Attention(attn),
                gate_up,
                down,
                moe,
                hyper: Vec::new(),
                gated: self.gated_sites(spec, p)?,
                prelude: Vec::new(),
                ple: Vec::new(),
                residual: Vec::new(),
                latent: None,
            },
            norm: if lay.norm.is_empty() { vec![0.0; 1] } else { self.norm(spec, &lay.norm, h)? },
            mixer: match lay.mixer.as_deref() {
                Some(module) => self.gated_weights(spec, module, crate::spec::GatedStage::Collapse)?,
                None => Vec::new(),
            },
        })
    }

    pub fn outside(&self, spec: &Spec) -> Result<Outside<'_>> {
        let embed = self.embedding(spec)?;
        let (norm, lm_head) = self.head_from(spec, &embed)?;
        Ok(Outside { norm, lm_head, embed })
    }

    pub fn embedding(&self, spec: &Spec) -> Result<Cow<'_, [u16]>> {
        let d = &spec.dims;
        self.bf16(&format!("{}.embed_tokens.weight", self.root()), &[d.vocab, d.hidden])
    }

    pub fn head(&self, spec: &Spec) -> Result<(Vec<f32>, Matrix<'_>)> {
        let embed = if self.gguf.is_some() || !spec.dims.tie_embeddings { Cow::Borrowed(&[][..]) } else { self.embedding(spec)? };
        self.head_from(spec, &embed)
    }

    pub fn embedding_rows(&self, spec: &Spec) -> Result<DeviceRows<'_>> {
        let d = &spec.dims;
        if self.gguf.is_some()
            && let Raw::Ggml(rows) = self.raw(&format!("{}.embed_tokens.weight", self.root()), d.vocab, d.hidden)?
        {
            return Ok(rows);
        }
        DeviceRows::from_bf16(&self.embedding(spec)?, d.hidden)
    }

    fn head_from<'s>(&'s self, spec: &Spec, embed: &Cow<'s, [u16]>) -> Result<(Vec<f32>, Matrix<'s>)> {
        let d = &spec.dims;
        let norm = if spec.gated_residual().is_some_and(|g| !g.final_norm) { vec![0.0; 1] } else { self.norm(spec, &format!("{}.norm.weight", self.root()), d.hidden)? };
        let lm_head = head_rows_matrix(self.head_raw(spec, embed)?, spec.lm_head_quant(), spec.head_rows(), "lm_head")?;
        Ok((norm, lm_head))
    }

    fn head_name(&self) -> String {
        let nested = self.root().strip_suffix(".model").map(|p| format!("{p}.lm_head.weight"));
        match nested {
            Some(n) if self.has(&n) => n,
            _ => "lm_head.weight".to_string(),
        }
    }

    fn head_raw<'s>(&'s self, spec: &Spec, embed: &Cow<'s, [u16]>) -> Result<Raw<'s>> {
        let d = &spec.dims;
        if d.tie_embeddings && self.gguf.is_some() {
            self.raw(&format!("{}.embed_tokens.weight", self.root()), d.vocab, d.hidden)
        } else if d.tie_embeddings {
            Ok(Raw::Bf16 { w: embed.clone(), cols: d.hidden })
        } else {
            self.raw(&self.head_name(), d.vocab, d.hidden)
        }
    }

    pub fn draft_head_bf16(&self, spec: &Spec) -> Result<Option<(Cow<'_, [u16]>, usize)>> {
        let embed = self.bf16(&format!("{}.embed_tokens.weight", self.root()), &[spec.dims.vocab, spec.dims.hidden])?;
        Ok(match self.head_raw(spec, &embed)? {
            Raw::Bf16 { w, cols } => Some((w, cols)),
            _ => None,
        })
    }

    pub fn draft_head(&self, spec: &Spec, quant: Quant) -> Result<Matrix<'_>> {
        if let Some(name) = spec.mtp_layout().head {
            return head_rows_matrix(self.raw(&name, spec.dims.vocab, spec.dims.hidden)?, quant, spec.head_rows(), "mtp lm_head");
        }
        let embed = self.bf16(&format!("{}.embed_tokens.weight", self.root()), &[spec.dims.vocab, spec.dims.hidden])?;
        head_rows_matrix(self.head_raw(spec, &embed)?, quant, spec.head_rows(), "mtp lm_head")
    }
}

pub fn rename(name: &str, from: &str, to: &str) -> String {
    match from.strip_prefix('^') {
        Some(head) => match name.strip_prefix(head) {
            Some(rest) => format!("{to}{rest}"),
            None => name.to_string(),
        },
        None => name.replace(from, to),
    }
}

pub fn build_token_map(tokenizer_json: &str, normalizer_json: &str) -> Result<(Vec<i32>, usize)> {
    use tokenizers::{NormalizedString, Normalizer, Tokenizer};
    let tok: Tokenizer = std::str::FromStr::from_str(tokenizer_json).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let normalizer: tokenizers::NormalizerWrapper = serde_json::from_str(normalizer_json).context("[prelude.token_map] normalizer")?;
    let size = tok.get_vocab_size(true);
    let mut keys: HashMap<String, i32> = HashMap::new();
    let mut out = Vec::with_capacity(size);
    for id in 0..size as u32 {
        let text = tok.decode(&[id], false).map_err(|e| anyhow::anyhow!("decode {id}: {e}"))?;
        let key = if text.contains('\u{fffd}') {
            tok.id_to_token(id).unwrap_or_default()
        } else {
            let mut n = NormalizedString::from(text.as_str());
            normalizer.normalize(&mut n).map_err(|e| anyhow::anyhow!("normalize {id}: {e}"))?;
            let s = n.get().to_string();
            if s.is_empty() { text } else { s }
        };
        let next = keys.len() as i32;
        out.push(*keys.entry(key).or_insert(next));
    }
    Ok((out, keys.len()))
}

pub fn tokenizer_json(repo: &str) -> Result<String> {
    if crate::gguf::holds_gguf_tables(repo) {
        return Gguf::open(Path::new(repo))?.tokenizer_json();
    }
    Ok(std::fs::read_to_string(find_in_snapshot(repo, "tokenizer.json")?)?)
}

pub fn find_in_snapshot(repo: &str, file: &str) -> Result<PathBuf> {
    let local = Path::new(repo).join(file);
    if Path::new(repo).is_dir() && local.exists() {
        return Ok(local);
    }
    let snapshots = hub_dir().join(format!("models--{}", repo.replace('/', "--"))).join("snapshots");
    for entry in std::fs::read_dir(&snapshots).with_context(|| snapshots.display().to_string())? {
        if let Some(path) = find_tokenizer_file(&entry?.path(), file) {
            return Ok(path);
        }
    }
    bail!("no {file} for {repo} under {}", snapshots.display())
}

pub fn collect_pack_files(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_pack_files(&path, out)?;
        } else if crate::speech::transducer::pack::is_pack(&path) {
            out.push(path);
        }
    }
    Ok(())
}

fn find_tokenizer_file(snapshot: &Path, file: &str) -> Option<PathBuf> {
    [snapshot.join(file), snapshot.join("tokenizer-compat").join(file)].into_iter().find(|p| p.exists())
}

pub struct Feed {
    done: u64,
    total: u64,
    sizes: Vec<u64>,
    reader: Option<std::sync::Arc<crate::loader::Prefetcher>>,
}

impl Feed {
    pub fn new(
        ck: &Checkpoint,
        groups: Vec<Vec<String>>,
        opts: &crate::loader::LoaderOptions,
        ctx: &std::sync::Arc<cudarc::driver::CudaContext>,
        budget: std::sync::Arc<crate::loader::Budget>,
    ) -> Result<Feed> {
        let mut items = Vec::with_capacity(groups.len());
        for g in &groups {
            items.push(ck.extents(g)?);
        }
        let sizes: Vec<u64> = items.iter().map(|g| g.iter().map(|i| i.len).sum()).collect();
        let total = sizes.iter().sum();
        let reader = if opts.enabled && ck.is_safetensors() && !groups.is_empty() && !ck.cached(opts) {
            Some(std::sync::Arc::new(crate::loader::Prefetcher::start(&ck.files, items, *opts, Some(ctx.clone()), budget)?))
        } else {
            None
        };
        crate::progress::report(crate::progress::Stage::Weights, 0, total);
        Ok(Feed { done: 0, total, sizes, reader })
    }

    pub fn direct(&self) -> bool {
        self.reader.as_ref().is_some_and(|r| r.direct)
    }

    pub fn total(&self) -> u64 {
        self.total
    }

    pub fn reader(&self) -> Option<std::sync::Arc<crate::loader::Prefetcher>> {
        self.reader.clone()
    }

    pub fn size(&self, group: usize) -> u64 {
        self.sizes.get(group).copied().unwrap_or(0)
    }

    pub fn finished(&mut self, group: usize) {
        if let Some(&size) = self.sizes.get(group) {
            self.done += size;
            crate::progress::report(crate::progress::Stage::Weights, self.done, self.total);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_in_snapshot_reads_a_local_checkpoint_directory() {
        let dir = std::env::temp_dir().join(format!("specrt-local-ckpt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        let repo = dir.display().to_string();
        assert_eq!(find_in_snapshot(&repo, "tokenizer.json").unwrap(), dir.join("tokenizer.json"));
        assert!(find_in_snapshot(&repo, "missing.json").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn find_in_snapshot_reads_the_tokenizer_compat_folder() {
        let root = std::env::temp_dir().join(format!("specrt-compat-{}", std::process::id()));
        let compat = root.join("models--acme--tok").join("snapshots").join("abc").join("tokenizer-compat");
        std::fs::create_dir_all(&compat).unwrap();
        std::fs::write(compat.join("tokenizer.json"), "{}").unwrap();
        let snapshots = root.join("models--acme--tok").join("snapshots");
        let found = std::fs::read_dir(&snapshots).unwrap().flatten().map(|e| e.path()).find_map(|s| find_tokenizer_file(&s, "tokenizer.json"));
        assert_eq!(found, Some(compat.join("tokenizer.json")));
        assert!(std::fs::read_dir(&snapshots).unwrap().flatten().all(|e| find_tokenizer_file(&e.path(), "missing.json").is_none()));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn fused_interleaved_rows_split_by_key_group() {
        let rows: Vec<u16> = (0..12).collect();
        let fused = Raw::Bf16 { w: Cow::Owned(rows), cols: 1 };
        let parts = fused.split_groups(2, &[1, 2, 3]).unwrap();
        let flat = |r: &Raw| match r {
            Raw::Bf16 { w, .. } => w.to_vec(),
            _ => unreachable!(),
        };
        assert_eq!(flat(&parts[0]), vec![0, 6]);
        assert_eq!(flat(&parts[1]), vec![1, 2, 7, 8]);
        assert_eq!(flat(&parts[2]), vec![3, 4, 5, 9, 10, 11]);
        assert!(Raw::Bf16 { w: Cow::Owned(vec![0; 5]), cols: 1 }.split_groups(2, &[1, 2]).is_err());
    }

    #[test]
    fn f16_converts_to_bf16() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(bf16_to_f32(f32_to_bf16(f16_to_f32(0x3555))), 0.333_984_38);
    }

    #[test]
    fn a_q8_0_shared_expert_does_not_pad_every_q4_k_routed_expert_to_its_size() {
        use crate::gguf::writer::{Kv, build};
        let (h, inter, e) = (256usize, 16usize, 8usize);
        let q4k = |n: usize| -> Vec<u8> {
            (0..n / 256)
                .flat_map(|b| {
                    let mut blk = vec![0u8; 144];
                    blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                    blk[16..].iter_mut().enumerate().for_each(|(i, v)| *v = (i * 7 + b) as u8);
                    blk
                })
                .collect()
        };
        let q8 = |n: usize| -> Vec<u8> {
            (0..n / 32)
                .flat_map(|b| {
                    let mut blk = vec![0u8; 34];
                    blk[0..2].copy_from_slice(&0x2c00u16.to_le_bytes());
                    blk[2..].iter_mut().enumerate().for_each(|(i, v)| *v = (i as i8 - 16 + b as i8 % 3) as u8);
                    blk
                })
                .collect()
        };
        let (routed, shared) = (q4k(e * inter * h), q8(inter * h));
        let bytes = build(
            3,
            &[("general.architecture", Kv::Str("tinymoe"))],
            &[("blk.0.ffn_gate_exps.weight", &[h as u64, inter as u64, e as u64], 12, &routed), ("blk.0.ffn_gate_shexp.weight", &[h as u64, inter as u64], 8, &shared)],
        );
        let g = Gguf::from_bytes(bytes).unwrap();
        let Stacked::Ggml { data, tables } = ggml_stack(&g, "blk.0.ffn_gate_exps.weight", Some("blk.0.ffn_gate_shexp.weight"), e, inter, h, 0).unwrap() else { panic!("ggml") };
        let (q4k_expert, q8_expert) = (inter * 144, inter * 272);
        assert_eq!(data.len(), e * q4k_expert + q8_expert, "routed experts keep their Q4_K size, the shared one its Q8_0 size");
        let mut want = vec![0f32; inter * h];
        for x in 0..=e {
            let (kind, src) = if x < e { (crate::gguf::GgmlType::Q4K, &routed[x * inter * 144..(x + 1) * inter * 144]) } else { (crate::gguf::GgmlType::Q8_0, &shared[..]) };
            crate::gguf::dequantize(kind, src, &mut want).unwrap();
            for row in [0, inter - 1] {
                assert_eq!(ggml_expert_row(&data, &tables, inter, h, x, row), want[row * h..(row + 1) * h], "expert {x} row {row}");
            }
        }
    }

    #[test]
    fn gguf_expert_tensors_become_stacked_experts_with_the_shared_expert_last() {
        use crate::gguf::writer::{Kv, build};
        let (h, inter, e) = (256usize, 16usize, 3usize);
        let f32s = |n: usize, base: f32| -> Vec<u8> { (0..n).flat_map(|i| (base + i as f32).to_le_bytes()).collect() };
        let gate = f32s(e * inter * h, 0.0);
        let shared_gate = f32s(inter * h, 1000.0);
        let router = f32s(e * h, 0.0);
        let gate_inp_shexp = f32s(h, 5.0);
        let up = f32s(e * inter * h, 0.0);
        let shared_up = f32s(inter * h, 0.0);
        let down = f32s(e * h * inter, 0.0);
        let shared_down = f32s(h * inter, 0.0);
        let embd = f32s(8 * h, 0.0);
        let bytes = build(
            3,
            &[
                ("general.architecture", Kv::Str("qwen3moe")),
                ("qwen3moe.block_count", Kv::U32(1)),
                ("qwen3moe.embedding_length", Kv::U32(h as u32)),
                ("qwen3moe.attention.head_count", Kv::U32(2)),
                ("qwen3moe.attention.head_count_kv", Kv::U32(1)),
                ("qwen3moe.attention.key_length", Kv::U32(4)),
                ("qwen3moe.attention.layer_norm_rms_epsilon", Kv::F32(1e-6)),
                ("qwen3moe.expert_count", Kv::U32(e as u32)),
                ("qwen3moe.expert_used_count", Kv::U32(2)),
                ("qwen3moe.expert_feed_forward_length", Kv::U32(inter as u32)),
                ("qwen3moe.expert_shared_feed_forward_length", Kv::U32(inter as u32)),
            ],
            &[
                ("token_embd.weight", &[h as u64, 8], 0, &embd),
                ("blk.0.ffn_gate_inp.weight", &[h as u64, e as u64], 0, &router),
                ("blk.0.ffn_gate_inp_shexp.weight", &[h as u64], 0, &gate_inp_shexp),
                ("blk.0.ffn_gate_exps.weight", &[h as u64, inter as u64, e as u64], 0, &gate),
                ("blk.0.ffn_up_exps.weight", &[h as u64, inter as u64, e as u64], 0, &up),
                ("blk.0.ffn_down_exps.weight", &[inter as u64, h as u64, e as u64], 0, &down),
                ("blk.0.ffn_gate_shexp.weight", &[h as u64, inter as u64], 0, &shared_gate),
                ("blk.0.ffn_up_shexp.weight", &[h as u64, inter as u64], 0, &shared_up),
                ("blk.0.ffn_down_shexp.weight", &[inter as u64, h as u64], 0, &shared_down),
            ],
        );
        let g = Gguf::from_bytes(bytes).unwrap();
        let spec = g.spec().unwrap();
        let m = spec.moe.as_ref().unwrap();
        assert_eq!((m.experts, m.top_k(), m.expert_intermediate, m.shared_intermediate, m.shared_gate), (e, 2, inter, inter, true));
        spec.check_moe_runnable().unwrap();
        let ck = Checkpoint {
            gguf: Some(std::sync::Arc::new(g)),
            shards: Default::default(),
            names: Default::default(),
            joined: Default::default(),
            stacked: Default::default(),
            staged: None,
            cut: None,
            owned: Default::default(),
            quantized: Default::default(),
            quant_store: None,
            quant_writer: None,
            files: Vec::new(),
            affine: Default::default(),
        };
        let w = ck.moe_layer(&spec, "model.layers.0", Quant::Bf16).unwrap();
        let Stacked::Bf16(gate) = &w.gate else { panic!("bf16 stack") };
        assert_eq!(gate.len(), (e + 1) * inter * h);
        assert_eq!(bf16_to_f32(gate[0]), 0.0);
        assert_eq!(bf16_to_f32(gate[inter * h]), 4096.0);
        assert_eq!(bf16_to_f32(gate[e * inter * h]), 1000.0);
        assert_eq!(w.router.len(), e * h);
        assert_eq!(w.shared_gate.as_deref(), Some(&(0..h).map(|v| 5.0 + v as f32).collect::<Vec<_>>()[..]));
    }

    #[test]
    fn fp8_scale_map_follows_rows_through_split_concat_and_interleave() {
        let (rows, cols, kb) = (384usize, 256usize, 2usize);
        let source = |tag: f32| {
            let grid: Vec<f32> = (0..rows / FP8_BLOCK * kb).map(|i| tag + i as f32).collect();
            let map = (0..rows).map(|r| (r / FP8_BLOCK * kb) as u32).collect();
            Raw::Fp8 { w: Cow::Owned(vec![0; rows * cols]), grid, map, cols }
        };
        let expect = |tag: f32, r: usize, b: usize| tag + (r / FP8_BLOCK * kb + b) as f32;
        let lookup = |raw: &Raw, r: usize, b: usize| {
            let Raw::Fp8 { grid, map, .. } = raw else { unreachable!() };
            let scales = fp8_scales(grid, map);
            scales[scales[r].to_bits() as usize + b]
        };
        let a = source(1000.0);
        let fused = Raw::concat(vec![a.slice_rows(200, 300), source(2000.0), a.slice_rows(10, 140)]).unwrap();
        assert_eq!(fused.rows(), 100 + rows + 130);
        let Raw::Fp8 { grid, .. } = &fused else { unreachable!() };
        assert_eq!(grid.len(), 2 * kb + rows / FP8_BLOCK * kb + 2 * kb);
        for b in 0..kb {
            assert_eq!(lookup(&fused, 0, b), expect(1000.0, 200, b));
            assert_eq!(lookup(&fused, 99, b), expect(1000.0, 299, b));
            assert_eq!(lookup(&fused, 100 + 130, b), expect(2000.0, 130, b));
            assert_eq!(lookup(&fused, 100 + rows + 120, b), expect(1000.0, 130, b));
        }
        let both = Raw::interleave(source(1000.0), source(2000.0)).unwrap();
        for r in [0, 127, 128, 383] {
            for b in 0..kb {
                assert_eq!(lookup(&both, 2 * r, b), expect(1000.0, r, b));
                assert_eq!(lookup(&both, 2 * r + 1, b), expect(2000.0, r, b));
            }
        }
    }

    fn exhaustive_e4m3(v: f32) -> u8 {
        let sign = if v.is_sign_negative() { 0x80 } else { 0 };
        let a = v.abs().min(448.0);
        let mut best = 0u8;
        for code in 1..=0x7eu8 {
            let (d, b) = ((e4m3_to_f32(code) - a).abs(), (e4m3_to_f32(best) - a).abs());
            if d < b || (d == b && code & 1 == 0) {
                best = code;
            }
        }
        best | sign
    }

    #[test]
    fn e4m3_encode_matches_the_nearest_even_search_on_every_bf16_and_random_f32() {
        for bits in 0..=u16::MAX {
            let v = bf16_to_f32(bits);
            if v.is_finite() {
                assert_eq!(f32_to_e4m3(v), exhaustive_e4m3(v), "{v} ({bits:#06x})");
            }
        }
        let mut x = 0x2545f491u32;
        for i in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let v = (x as f32 / u32::MAX as f32 - 0.5) * if i % 2 == 0 { 1000.0 } else { 0.05 };
            assert_eq!(f32_to_e4m3(v), exhaustive_e4m3(v), "{v}");
        }
        assert_eq!(f32_to_e4m3(f32::MAX), 0x7e);
        assert_eq!(f32_to_e4m3(-0.0), 0x80);
    }

    #[test]
    fn mxfp8_columns_split_on_scale_groups_and_decode_to_the_same_columns() {
        let (rows, cols, group) = (3usize, 256usize, crate::dequant::MXFP8.group);
        let codes: Vec<u8> = (0..rows * cols).map(|i| (i * 7 % 120) as u8).collect();
        let scales: Vec<u8> = (0..rows * cols / group).map(|i| 120 + (i % 9) as u8).collect();
        let raw = || Raw::Mxfp8 { codes: Cow::Owned(codes.clone()), scales: scales.clone(), cols };
        let whole = crate::dequant::MXFP8.decode_bf16(&codes, &scales).unwrap();
        for rank in 0..2 {
            let span = rank * cols / 2..(rank + 1) * cols / 2;
            let Raw::Mxfp8 { codes: c, scales: s, cols: own } = raw().slice_cols(span.clone()).unwrap() else { panic!("the slice left mxfp8") };
            assert_eq!((own, s.len()), (cols / 2, rows * cols / 2 / group));
            let want: Vec<u16> = whole.chunks(cols).flat_map(|r| r[span.clone()].iter().copied()).collect();
            assert_eq!(crate::dequant::MXFP8.decode_bf16(&c, &s).unwrap(), want, "rank {rank}");
        }
        assert!(raw().slice_cols(8..136).is_err(), "a cut inside a scale group is refused");
    }

    fn head_rows(rows: usize, cols: usize) -> Vec<u16> {
        (0..rows * cols)
            .map(|i| {
                let r = i / cols;
                let scale = [0.001, 0.7, 3.0, 0.0][r % 4];
                f32_to_bf16(((i * 37 % 101) as f32 - 50.0) * scale * if i % 29 == 0 { 9.0 } else { 1.0 })
            })
            .collect()
    }

    #[test]
    fn fp8_channel_head_scales_each_row_by_its_absmax_and_rounds_to_nearest() {
        let (rows, cols) = (5, 256);
        let w = head_rows(rows, cols);
        let (values, scales) = quantize_fp8_channel(&w, cols);
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let amax = row.iter().map(|&v| bf16_to_f32(v).abs()).fold(0f32, f32::max);
            let s = scales[scales[r].to_bits() as usize];
            assert_eq!(s, if amax == 0.0 { 1.0 } else { amax / 448.0 });
            for b in 0..cols / FP8_BLOCK {
                assert_eq!(scales[scales[r].to_bits() as usize + b], s);
            }
            for c in 0..cols {
                assert_eq!(values[r * cols + c], exhaustive_e4m3(bf16_to_f32(row[c]) / s), "{r} {c}");
            }
        }
    }

    #[test]
    fn nvfp4_head_matches_the_reference_quantiser_with_a_global_scale_from_the_absmax() {
        let (rows, cols) = (6, 64);
        let w = head_rows(rows, cols);
        let m = quantize_nvfp4(&w, cols);
        let f: Vec<f32> = w.iter().map(|&v| bf16_to_f32(v)).collect();
        let amax = f.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert_eq!(m.global, 448.0 * 6.0 / amax);
        let (packed, scales) = crate::nvfp4::quantize(&f, cols, m.global);
        assert_eq!(m.packed.as_ref(), packed.as_slice());
        assert_eq!(m.scales.as_ref(), scales.as_slice());
        assert_eq!(m.rows(), rows);
        assert!(m.scales.contains(&0x7e), "the largest group uses the top e4m3 scale");
    }

    #[test]
    fn e4m3_encode_inverts_decode_and_saturates() {
        for code in 0..=0x7eu8 {
            assert_eq!(f32_to_e4m3(e4m3_to_f32(code)), code, "{code:#x}");
            assert_eq!(f32_to_e4m3(-e4m3_to_f32(code)) & 0x7f, code);
        }
        assert_eq!(f32_to_e4m3(1e6), 0x7e);
        assert_eq!(f32_to_e4m3(1.0625), 0x38);
    }

    #[test]
    fn e4m3_decodes_normals_subnormals_and_sign() {
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0x7e), 448.0);
        assert_eq!(e4m3_to_f32(0xfe), -448.0);
        assert_eq!(e4m3_to_f32(0x01), 2f32.powi(-9));
        assert_eq!(e4m3_to_f32(0x07), 7.0 * 2f32.powi(-9));
        assert_eq!(e4m3_to_f32(0x08), 2f32.powi(-6));
        assert_eq!(e4m3_to_f32(0x80), -0.0);
    }
}

#[cfg(test)]
mod fp8_block_tests {
    use super::*;

    #[test]
    fn bf16_rows_requantise_to_128_blocks_that_decode_close_to_the_source() {
        let (rows, cols) = (130, 260);
        let w: Vec<u16> = (0..rows * cols).map(|i| f32_to_bf16(((i % 37) as f32 - 18.0) * if i / cols >= 128 { 0.01 } else { 1.0 })).collect();
        let (values, grid, map) = quantize_fp8_block128(&w, cols);
        let kb = cols.div_ceil(FP8_BLOCK);
        assert_eq!(grid.len(), rows.div_ceil(FP8_BLOCK) * kb);
        assert_eq!(map.len(), rows);
        assert_eq!(map[127], 0);
        assert_eq!(map[128], kb as u32);
        for r in [0, 127, 128, 129] {
            for c in [0, 129, 259] {
                let got = e4m3_to_f32(values[r * cols + c]) * grid[map[r] as usize + c / FP8_BLOCK];
                let want = bf16_to_f32(w[r * cols + c]);
                assert!((got - want).abs() <= want.abs() * 0.07 + 1e-6, "{r},{c}: {got} vs {want}");
            }
        }
    }
}

#[cfg(test)]
mod block_expert_tests {
    use super::*;
    use crate::dequant::MXFP4;
    use safetensors::tensor::TensorView;

    fn checkpoint(dir: &Path, experts: usize, inter: usize, h: usize) -> (Vec<u8>, Vec<u8>) {
        let mut blocks = vec![0u8; experts * 2 * inter * h / 2];
        let mut scales = vec![127u8; experts * 2 * inter * h / 32];
        for (i, b) in blocks.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        scales[1] = 128;
        let down_blocks = vec![0x22u8; experts * h * inter / 2];
        let down_scales = vec![127u8; experts * h * inter / 32];
        let views = vec![
            ("model.layers.0.mlp.experts.gate_up_proj_blocks".to_string(), TensorView::new(Dtype::U8, vec![experts, 2 * inter, h / 32, 16], &blocks).unwrap()),
            ("model.layers.0.mlp.experts.gate_up_proj_scales".to_string(), TensorView::new(Dtype::U8, vec![experts, 2 * inter, h / 32], &scales).unwrap()),
            ("model.layers.0.mlp.experts.down_proj_blocks".to_string(), TensorView::new(Dtype::U8, vec![experts, h, inter / 32, 16], &down_blocks).unwrap()),
            ("model.layers.0.mlp.experts.down_proj_scales".to_string(), TensorView::new(Dtype::U8, vec![experts, h, inter / 32], &down_scales).unwrap()),
        ];
        safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
        (blocks, scales)
    }

    #[test]
    fn mxfp4_expert_blocks_decode_into_gate_and_up_with_the_declared_row_order() {
        let (experts, inter, h) = (2usize, 32usize, 160usize);
        let dir = std::env::temp_dir().join(format!("mxfp4-experts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (blocks, scales) = checkpoint(&dir, experts, inter, h);
        let ck = Checkpoint::open(&dir).unwrap();
        let name = "model.layers.0.mlp.experts.gate_up_proj";
        let mut all = Vec::new();
        MXFP4.decode(&blocks, &scales, &mut all).unwrap();
        let want = |r: usize, e: usize| -> Vec<u16> { all[(e * 2 * inter + r) * h..(e * 2 * inter + r + 1) * h].iter().map(|v| f32_to_bf16(*v)).collect() };
        let row = |s: &Stacked, r: usize| -> Vec<u16> {
            let Stacked::Block { packed, scales } = s else { panic!("packed") };
            let mut f = Vec::new();
            let ph = MXFP4.padded_cols(h);
            MXFP4.decode(&packed[r * ph / 2..r * ph / 2 + h / 2], &scales[r * ph / 32..r * ph / 32 + h / 32], &mut f).unwrap();
            assert!(packed[r * ph / 2 + h / 2..(r + 1) * ph / 2].iter().all(|b| *b == 0) && scales[r * ph / 32 + h / 32..(r + 1) * ph / 32].iter().all(|b| *b == 0));
            f.into_iter().map(f32_to_bf16).collect()
        };
        let (g, u) = ck.block_gate_up(&MXFP4, name, experts, inter, h, true).unwrap();
        assert_eq!(row(&g, 3), want(6, 0));
        assert_eq!(row(&u, 3), want(7, 0));
        assert_eq!(row(&g, inter + 1), want(2, 1));
        let (g, u) = ck.block_gate_up(&MXFP4, name, experts, inter, h, false).unwrap();
        assert_eq!(row(&g, 3), want(3, 0));
        assert_eq!(row(&u, 3), want(inter + 3, 0));
        let Stacked::Block { packed, scales } = ck.block_stack(&MXFP4, "model.layers.0.mlp.experts.down_proj", experts, h, inter).unwrap() else { panic!("packed") };
        let pi = MXFP4.padded_cols(inter);
        assert_eq!((packed.len(), scales.len()), (experts * h * pi / 2, experts * h * pi / 32));
        assert!(packed.chunks(pi / 2).all(|r| r[..inter / 2].iter().all(|b| *b == 0x22) && r[inter / 2..].iter().all(|b| *b == 0)));
        assert!(scales.chunks(pi / 32).all(|r| r[..inter / 32].iter().all(|s| *s == 127) && r[inter / 32..].iter().all(|s| *s == 0)));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_blocks_tensor_of_the_wrong_size_is_an_error() {
        let dir = std::env::temp_dir().join(format!("mxfp4-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        checkpoint(&dir, 2, 32, 160);
        let ck = Checkpoint::open(&dir).unwrap();
        assert!(ck.block_stack(&MXFP4, "model.layers.0.mlp.experts.gate_up_proj", 2, 32, 160).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod per_expert_transposed_tests {
    use super::*;
    use safetensors::tensor::TensorView;

    fn tiny_spec(h: usize, inter: usize, e: usize) -> Spec {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/llama4-scout.config.json")).unwrap();
        let mut config: serde_json::Value = serde_json::from_str(&text).unwrap();
        config.as_object_mut().unwrap().remove("vision_config");
        let t = &mut config["text_config"];
        t["hidden_size"] = h.into();
        t["intermediate_size"] = inter.into();
        t["intermediate_size_mlp"] = (2 * inter).into();
        t["num_local_experts"] = e.into();
        t["num_hidden_layers"] = 1.into();
        t["no_rope_layers"] = serde_json::json!([1]);
        t["num_attention_heads"] = 2.into();
        t["num_key_value_heads"] = 1.into();
        t["head_dim"] = 64.into();
        Spec::from_hf_config_serving_in(crate::family::Registry::embedded(), &config.to_string()).unwrap()
    }

    #[test]
    fn nvfp4_experts_stored_one_by_one_load_in_the_transposed_layout() {
        let (h, inter, e) = (128usize, 64usize, 2usize);
        let dir = std::env::temp_dir().join(format!("per-expert-nvfp4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut module = |name: String, rows: usize, cols: usize, fill: u8| {
            owned.push((format!("{name}.weight_packed"), Dtype::U8, vec![rows, cols / 2], vec![fill; rows * cols / 2]));
            owned.push((format!("{name}.weight_scale"), Dtype::F8_E4M3, vec![rows, cols / 16], vec![0x38; rows * cols / 16]));
            owned.push((format!("{name}.weight_global_scale"), Dtype::F32, vec![1], 1.0f32.to_le_bytes().to_vec()));
            owned.push((format!("{name}.input_global_scale"), Dtype::F32, vec![1], 1.0f32.to_le_bytes().to_vec()));
        };
        let p = "model.layers.0.mlp";
        for x in 0..e {
            module(format!("{p}.experts.{x}.gate_proj"), inter, h, 0x22);
            module(format!("{p}.experts.{x}.up_proj"), inter, h, 0x22);
            module(format!("{p}.experts.{x}.down_proj"), h, inter, 0x22);
        }
        module(format!("{p}.shared_expert.gate_proj"), inter, h, 0x22);
        module(format!("{p}.shared_expert.up_proj"), inter, h, 0x22);
        module(format!("{p}.shared_expert.down_proj"), h, inter, 0x22);
        owned.push((format!("{p}.router.weight"), Dtype::BF16, vec![e, h], vec![0u8; e * h * 2]));
        let views: Vec<(String, TensorView)> = owned.iter().map(|(n, d, s, b)| (n.clone(), TensorView::new(*d, s.clone(), b).unwrap())).collect();
        safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let spec = tiny_spec(h, inter, e);
        let w = ck.moe_layer(&spec, "model.layers.0", Quant::Nvfp4G16).unwrap();
        let Stacked::Fp4 { packed, inv_global, .. } = &w.gate else { panic!("an fp4 stack") };
        assert_eq!(packed.len(), (e + 1) * inter * h / 2);
        assert_eq!(inv_global.len(), e + 1);
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod ue8m0_checkpoint_tests {
    use super::*;
    use safetensors::tensor::TensorView;

    #[test]
    fn fp8_32x32_weights_decode_with_the_dot_scale_grid_and_mxfp4_experts_stay_packed() {
        let (rows, cols) = (64usize, 64usize);
        let dir = std::env::temp_dir().join(format!("ue8m0-ck-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let w = vec![0x38u8; rows * cols];
        let mut grid = vec![127u8; rows / 32 * (cols / 32)];
        grid[1] = 128;
        let packed = vec![0x22u8; rows * cols / 2];
        let scales = vec![127u8; rows * cols / 32];
        let views = vec![
            ("layers.0.attn.wq_a.weight".to_string(), TensorView::new(Dtype::F8_E4M3, vec![rows, cols], &w).unwrap()),
            ("layers.0.attn.wq_a.scale".to_string(), TensorView::new(Dtype::F8_E8M0, vec![rows / 32, cols / 32], &grid).unwrap()),
            ("layers.0.ffn.experts.0.w1.weight".to_string(), TensorView::new(Dtype::I8, vec![rows, cols / 2], &packed).unwrap()),
            ("layers.0.ffn.experts.0.w1.scale".to_string(), TensorView::new(Dtype::F8_E8M0, vec![rows, cols / 32], &scales).unwrap()),
        ];
        safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let got = ck.bf16("layers.0.attn.wq_a.weight", &[rows, cols]).unwrap();
        let one = e4m3_to_f32(0x38);
        assert_eq!(bf16_to_f32(got[0]), one);
        assert_eq!(bf16_to_f32(got[32]), one * 2.0);
        assert_eq!(bf16_to_f32(got[32 * cols]), one);
        let module = |i: usize, which: &str| format!("layers.0.ffn.experts.{i}.{which}");
        let fmt = crate::dequant::MXFP4;
        let Stacked::Block { packed: p, scales: s } = ck.block_per_expert(&fmt, &module, 1, 0, "w1", rows, cols).unwrap() else { panic!("packed") };
        assert_eq!((p.len(), s.len()), (rows * fmt.padded_cols(cols) / 2, rows * fmt.padded_cols(cols) / 32));
        assert!(p.chunks(fmt.padded_cols(cols) / 2).all(|r| r[..cols / 2].iter().all(|b| *b == 0x22)));
        std::fs::remove_dir_all(&dir).ok();
    }
}

fn layer_index(prefix: &str) -> usize {
    let mut parts = prefix.rsplit('.');
    let last = parts.next();
    if parts.next() == Some("mtp") {
        return usize::MAX;
    }
    last.and_then(|n| n.parse().ok()).unwrap_or(usize::MAX)
}
