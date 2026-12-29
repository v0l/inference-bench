use crate::gguf::{GgmlType, Gguf, bpe_tokenizer_json};
use anyhow::{Context, Result, bail, ensure};
use kir::pair1;
use kir::trellis::{Codebook, HADAMARD_BLOCK, TILE, Trellis, TrellisShape, f16_to_f64};
use memmap2::Mmap;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"BASALTMF";
const VERSION_ONE_FILE: u32 = 2;
const VERSION: u32 = 3;
const SECTION_ALIGN: u64 = 2 << 20;
const HEADER_BYTES: usize = 64 << 10;
const FILE_HEADER_BYTES: usize = 64;
const SECTION_ENTRY_BYTES: usize = 128;
const PART_ENTRY_BYTES: usize = 40;
const SECTION_NAME_BYTES: usize = 64;
const MAX_PARTS: usize = 99;
const FIRST_SUFFIX: &str = "-01.basalt";
const TENSOR_SECTION: &str = "gguf";
const DRAFTER_SECTIONS: [&str; 2] = ["dspark/", "mtp/"];
const PROJECTOR_SECTIONS: &str = "vision/";
const EXPERT_LAYOUT_VERSION: u32 = 8;
const PAIR1_FIRST_TYPE: u32 = 192;

pub fn pair1_trellis(id: u32) -> Option<Trellis> {
    let step = id.checked_sub(PAIR1_FIRST_TYPE).filter(|&s| (s as usize) < pair1::ROWS.len())?;
    Some(Trellis { words: pair1::LOWEST_WORDS + pair1::WORDS_STEP * step as u16, codebook: Codebook::Pair1 })
}

pub fn codebook_table(meta: &Value) -> Option<&str> {
    ["/checkpoint/experts/codebook", "/stq/codebook"].iter().find_map(|at| meta.pointer(at)?.as_str())
}

pub fn expert_type_name(id: u32) -> String {
    pair1_trellis(id).map_or_else(|| GgmlType::from_id(id).name(), |t| format!("STQ-PAIR1 {} bpw", t.bits()))
}

pub const MXFP4_TYPE: u32 = 39;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertFormat {
    Pair1(Trellis),
    Mxfp4,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pair1Linear {
    pub trellis: Trellis,
    pub shape: TrellisShape,
    pub tiles: Vec<u16>,
    pub suh: Vec<u16>,
    pub svh: Vec<u16>,
}

impl Pair1Linear {
    pub fn inner(&self) -> Vec<u16> {
        self.trellis.inner(&self.tiles, self.shape)
    }

    pub fn weight(&self) -> Vec<f32> {
        let wide = |v: &[u16]| v.iter().map(|&h| f16_to_f64(h) as f32).collect::<Vec<_>>();
        self.trellis.weight(&self.tiles, &wide(&self.suh), &wide(&self.svh), self.shape)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pair1Expert {
    pub gate: Pair1Linear,
    pub up: Pair1Linear,
    pub down: Pair1Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair1Packed<'a> {
    pub trellis: Trellis,
    pub shape: TrellisShape,
    pub tiles: &'a [u8],
    pub suh: &'a [u8],
    pub svh: &'a [u8],
}

pub(crate) fn halves(bytes: &[u8]) -> Vec<u16> {
    bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect()
}

fn split_pair1_expert(blob: &[u8], types: [u32; 3], hidden: usize, intermediate: usize) -> Result<[Pair1Packed<'_>; 3]> {
    for (name, d) in [("embedding_length", hidden), ("expert_feed_forward_length", intermediate)] {
        ensure!(d > 0 && d.is_multiple_of(HADAMARD_BLOCK), "{name} {d} is not a whole number of {HADAMARD_BLOCK} wide Hadamard blocks");
    }
    let dims = [(hidden, intermediate), (hidden, intermediate), (intermediate, hidden)];
    let mut plans = Vec::with_capacity(types.len());
    for (id, (k, n)) in types.into_iter().zip(dims) {
        let trellis = pair1_trellis(id).with_context(|| format!("expert type {} is not STQ PAIR1", expert_type_name(id)))?;
        plans.push((trellis, TrellisShape { tiles_k: k / TILE, tiles_n: n / TILE }));
    }
    let want = plans.iter().map(|(t, s)| t.tile_bytes(s.k(), s.n()) + 2 * (s.k() + s.n()) as u64).sum::<u64>();
    ensure!(blob.len() as u64 == want, "a PAIR1 expert of {hidden}x{intermediate} takes {want} bytes, this one has {}", blob.len());
    let mut rest = blob;
    let mut take = |bytes: usize| {
        let (head, tail) = rest.split_at(bytes);
        rest = tail;
        head
    };
    let stored: Vec<&[u8]> = plans.iter().map(|(t, s)| take(t.tile_bytes(s.k(), s.n()) as usize)).collect();
    let mut linears = Vec::with_capacity(plans.len());
    for ((trellis, shape), tiles) in plans.into_iter().zip(stored) {
        let (suh, svh) = (take(2 * shape.k()), take(2 * shape.n()));
        linears.push(Pair1Packed { trellis, shape, tiles, suh, svh });
    }
    Ok(linears.try_into().expect("three linears"))
}

fn parse_pair1_expert(packed: [Pair1Packed<'_>; 3]) -> Result<Pair1Expert> {
    let mut linears = Vec::with_capacity(packed.len());
    for Pair1Packed { trellis, shape, tiles, suh, svh } in packed {
        let tiles = pair1::pair_major_to_tiles(&halves(tiles), shape, trellis.tile_words()).map_err(anyhow::Error::msg)?;
        linears.push(Pair1Linear { trellis, shape, tiles, suh: halves(suh), svh: halves(svh) });
    }
    let [gate, up, down]: [Pair1Linear; 3] = linears.try_into().expect("three linears");
    Ok(Pair1Expert { gate, up, down })
}

pub const EXTENSION: &str = "basalt";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    pub part: usize,
    pub offset: u64,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub section: String,
    pub kind: GgmlType,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub bytes: u64,
}

impl Tensor {
    pub fn cols(&self) -> usize {
        *self.shape.last().unwrap_or(&1)
    }

    pub fn rows(&self) -> usize {
        self.shape.iter().rev().skip(1).product()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expert {
    pub layer: usize,
    pub expert: usize,
    pub gate_up: u32,
    pub up: u32,
    pub down: u32,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertLayout {
    pub version: u32,
    pub experts_per_layer: usize,
    pub experts: Vec<Expert>,
}

struct Part {
    path: PathBuf,
    map: Arc<Mmap>,
}

pub struct Pack {
    pub version: u32,
    parts: Vec<Part>,
    sections: Vec<Section>,
    meta: Value,
    tensors: Vec<Tensor>,
}

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("four bytes"))
}

fn le64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("eight bytes"))
}

struct Header<'a> {
    bytes: &'a [u8],
}

impl<'a> Header<'a> {
    fn version(&self) -> u32 {
        le32(self.bytes, 8)
    }

    fn sections(&self) -> usize {
        le32(self.bytes, 12) as usize
    }

    fn file_bytes(&self) -> u64 {
        le64(self.bytes, 16)
    }

    fn part(&self) -> usize {
        self.bytes[24] as usize
    }

    fn extra_parts(&self) -> usize {
        self.bytes[25] as usize
    }

    fn pack_id(&self) -> &'a [u8] {
        &self.bytes[32..64]
    }
}

fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

fn map_part(path: &Path) -> Result<Mmap> {
    let file = std::fs::File::open(path).with_context(|| path.display().to_string())?;
    let map = unsafe { Mmap::map(&file) }.with_context(|| path.display().to_string())?;
    ensure!(map.len() >= FILE_HEADER_BYTES && &map[..MAGIC.len()] == MAGIC, "{}: not a basalt file (bad magic)", file_name(path));
    ensure!(map.len() >= HEADER_BYTES, "{}: truncated inside its header", file_name(path));
    Ok(map)
}

fn part_path(first: &Path, index: usize) -> Result<PathBuf> {
    let name = file_name(first);
    let stem = name.strip_suffix(FIRST_SUFFIX).with_context(|| format!("{name}: a pack in parts is opened through part 1, named NAME{FIRST_SUFFIX}"))?;
    Ok(first.with_file_name(format!("{stem}-{:02}.{EXTENSION}", index + 1)))
}

impl Pack {
    pub fn open(path: &Path) -> Result<Pack> {
        let started = std::time::Instant::now();
        let first = map_part(path)?;
        let head = Header { bytes: &first };
        let name = file_name(path);
        let version = head.version();
        ensure!(matches!(version, VERSION_ONE_FILE | VERSION), "{name}: basalt version {version}, this build reads versions {VERSION_ONE_FILE} and {VERSION}");
        ensure!(head.part() == 0, "{name}: not part 1");
        let (count, extra) = (head.sections(), head.extra_parts());
        ensure!(version == VERSION || extra == 0, "{name}: version {version} has no parts");
        ensure!(extra < MAX_PARTS, "{name}: {} parts, a pack has at most {MAX_PARTS}", extra + 1);
        let table_end = count.checked_mul(SECTION_ENTRY_BYTES).map(|n| FILE_HEADER_BYTES + n + extra * PART_ENTRY_BYTES).filter(|&n| n <= HEADER_BYTES);
        ensure!(table_end.is_some(), "{name}: {count} sections do not fit the header");
        ensure!(first.len() as u64 >= head.file_bytes(), "{name}: truncated ({} of {} bytes)", first.len(), head.file_bytes());

        let mut sizes = vec![head.file_bytes()];
        let mut later = Vec::with_capacity(extra);
        for index in 1..=extra {
            let at = FILE_HEADER_BYTES + count * SECTION_ENTRY_BYTES + (index - 1) * PART_ENTRY_BYTES;
            let (size, id) = (le64(&first, at), &first[at + 8..at + PART_ENTRY_BYTES]);
            let file = part_path(path, index)?;
            let part = file_name(&file);
            ensure!(file.exists(), "{part}: missing");
            let map = map_part(&file)?;
            let h = Header { bytes: &map };
            ensure!(
                h.version() == VERSION && h.part() == index && h.extra_parts() == extra && h.pack_id() == head.pack_id() && id == head.pack_id() && h.file_bytes() == size,
                "{part}: not this pack"
            );
            ensure!(map.len() as u64 >= size, "{part}: truncated ({} of {size} bytes)", map.len());
            sizes.push(size);
            later.push(Part { path: file, map: Arc::new(map) });
        }

        let mut sections: Vec<Section> = Vec::with_capacity(count);
        for i in 0..count {
            let e = &first[FILE_HEADER_BYTES + i * SECTION_ENTRY_BYTES..][..SECTION_ENTRY_BYTES];
            let raw = &e[..SECTION_NAME_BYTES];
            let section = std::str::from_utf8(&raw[..raw.iter().position(|&b| b == 0).unwrap_or(raw.len())]).with_context(|| format!("{name}: section {i} has a name that is not UTF-8"))?;
            let (offset, bytes) = (le64(e, 64), le64(e, 72));
            let part = e[112] as usize;
            ensure!(part <= extra, "{name}: section {section} names a part the pack does not have");
            ensure!(offset.is_multiple_of(SECTION_ALIGN), "{name}: section {section} is not aligned to {SECTION_ALIGN} bytes");
            ensure!(offset.checked_add(bytes).is_some_and(|end| end <= sizes[part]), "{name}: section {section} lies outside its file");
            ensure!(sections.iter().all(|s| s.name != section), "{name}: section {section} appears twice");
            sections.push(Section { name: section.to_string(), part, offset, bytes, sha256: e[80..112].try_into().expect("32 bytes") });
        }

        let mut parts = vec![Part { path: path.to_path_buf(), map: Arc::new(first) }];
        parts.extend(later);
        let mut pack = Pack { version, parts, sections, meta: Value::Null, tensors: Vec::new() };
        pack.meta = serde_json::from_slice(pack.section("meta")?).with_context(|| format!("{name}: the meta section is not JSON"))?;
        pack.tensors = pack.read_tensors().with_context(|| name.clone())?;
        tracing::info!("basalt pack {}: version {version}, {} parts, {} sections, {} tensors in {:?}", path.display(), pack.parts.len(), pack.sections.len(), pack.tensors.len(), started.elapsed());
        Ok(pack)
    }

    fn read_tensors(&self) -> Result<Vec<Tensor>> {
        let table = self.meta["tensors"].as_object().context("meta has no tensors")?;
        let mut out = Vec::with_capacity(table.len());
        for (name, t) in table {
            let number = |key: &str| t[key].as_u64().with_context(|| format!("tensor {name} has no {key}"));
            let section = t["section"].as_str().unwrap_or(TENSOR_SECTION).to_string();
            let kind = GgmlType::from_id(u32::try_from(number("type_id")?)?);
            let mut shape = t["shape"]
                .as_array()
                .with_context(|| format!("tensor {name} has no shape"))?
                .iter()
                .map(|d| d.as_u64().map(|d| d as usize).with_context(|| format!("tensor {name} has a bad shape")))
                .collect::<Result<Vec<_>>>()?;
            ensure!(!shape.is_empty(), "tensor {name} has no dimensions");
            shape.reverse();
            let tensor = Tensor { name: name.clone(), section, kind, shape, offset: number("offset")?, bytes: number("bytes")? };
            ensure!(tensor.offset.checked_add(tensor.bytes).is_some_and(|end| self.find(&tensor.section).is_some_and(|s| end <= s.bytes)), "tensor {name} lies outside section {}", tensor.section);
            if kind.stored_block().is_some() {
                let want = (kind.row_bytes(tensor.cols())? as u64).checked_mul(tensor.rows() as u64);
                ensure!(want == Some(tensor.bytes), "tensor {name}: {} bytes, its shape {:?} of {} takes {want:?}", tensor.bytes, tensor.shape, kind.name());
            }
            out.push(tensor);
        }
        out.sort_by(|a, b| (&a.section, a.offset).cmp(&(&b.section, b.offset)));
        Ok(out)
    }

    pub fn is_later_part(path: &Path) -> Result<bool> {
        Ok(Header { bytes: &map_part(path)? }.part() > 0)
    }

    pub fn is_companion(&self, section: &str) -> bool {
        DRAFTER_SECTIONS.iter().chain([&PROJECTOR_SECTIONS]).any(|p| section.starts_with(*p))
    }

    fn bytes_under(&self, prefixes: &[&str]) -> u64 {
        self.sections.iter().filter(|s| prefixes.iter().any(|p| s.name.starts_with(p))).map(|s| s.bytes).sum()
    }

    pub fn drafter_bytes(&self) -> u64 {
        self.bytes_under(&DRAFTER_SECTIONS)
    }

    pub fn projector_bytes(&self) -> u64 {
        self.bytes_under(&[PROJECTOR_SECTIONS])
    }

    pub fn table_section(&self) -> Option<&str> {
        self.meta["engram"]["section"].as_str()
    }

    pub fn table_row_bytes(&self) -> Option<u64> {
        self.meta["engram"]["row_bytes"].as_u64()
    }

    pub fn has_section(&self, name: &str) -> bool {
        self.find(name).is_some()
    }

    pub fn has_experts(&self) -> bool {
        self.find("experts").is_some()
    }

    pub fn parts(&self) -> Vec<&Path> {
        self.parts.iter().map(|p| p.path.as_path()).collect()
    }

    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    fn find(&self, name: &str) -> Option<&Section> {
        self.sections.iter().find(|s| s.name == name)
    }

    fn range(&self, s: &Section) -> std::ops::Range<usize> {
        s.offset as usize..(s.offset + s.bytes) as usize
    }

    pub fn locate(&self, bytes: &[u8]) -> Option<(usize, u64)> {
        let at = bytes.as_ptr() as usize;
        self.parts.iter().enumerate().find_map(|(part, p)| {
            let start = p.map.as_ptr() as usize;
            (at >= start && at + bytes.len() <= start + p.map.len()).then(|| (part, (at - start) as u64))
        })
    }

    pub fn part_bytes(&self, part: usize) -> Result<u64> {
        Ok(self.parts.get(part).context("the pack has no such part")?.map.len() as u64)
    }

    pub fn bytes_at(&self, part: usize, offset: u64, len: usize) -> Result<&[u8]> {
        let map = &self.parts.get(part).context("the pack has no such part")?.map;
        map.get(offset as usize..offset as usize + len).context("a span ends past the end of the pack")
    }

    pub fn section(&self, name: &str) -> Result<&[u8]> {
        let s = self.find(name).with_context(|| format!("the pack has no {name} section"))?;
        Ok(&self.parts[s.part].map[self.range(s)])
    }

    fn text(&self, name: &str) -> Result<&str> {
        std::str::from_utf8(self.section(name)?).with_context(|| format!("section {name} is not UTF-8"))
    }

    pub fn verify(&self, name: &str) -> Result<bool> {
        let want = self.find(name).with_context(|| format!("the pack has no {name} section"))?.sha256;
        Ok(<[u8; 32]>::from(Sha256::digest(self.section(name)?)) == want)
    }

    pub fn meta(&self) -> &Value {
        &self.meta
    }

    pub fn name(&self) -> &str {
        self.meta["name"].as_str().unwrap_or("")
    }

    pub fn metadata(&self) -> &Value {
        &self.meta["gguf_kv"]
    }

    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn data(&self, tensor: &Tensor) -> Result<&[u8]> {
        let section = self.section(&tensor.section)?;
        section.get(tensor.offset as usize..(tensor.offset + tensor.bytes) as usize).with_context(|| format!("tensor {} lies outside section {}", tensor.name, tensor.section))
    }

    pub fn gguf(&self, name: &str) -> Result<Gguf> {
        let s = self.find(name).with_context(|| format!("the pack has no {name} section"))?;
        Gguf::from_mapped(self.parts[s.part].map.clone(), self.range(s)).with_context(|| format!("section {name}"))
    }

    pub fn tokenizer_json(&self) -> Result<String> {
        let config: Value = serde_json::from_str(self.text("tokenizer/tokenizer.json")?).context("tokenizer/tokenizer.json")?;
        let model = config["model"].as_str().unwrap_or("");
        ensure!(model == "gpt2", "tokenizer model {model:?} is not supported (gpt2 byte-level BPE is)");
        let patterns: Vec<&str> = match config["pre_patterns"].as_array() {
            Some(list) => list.iter().map(|p| p.as_str().context("a pre_patterns entry is not a string")).collect::<Result<_>>()?,
            None => vec![config["pre_pattern"].as_str().context("tokenizer/tokenizer.json has no pre_patterns")?],
        };
        let vocab: serde_json::Map<String, Value> = serde_json::from_str(self.text("tokenizer/vocab.json")?).context("tokenizer/vocab.json")?;
        let mut tokens = vec![None; vocab.len()];
        for (token, id) in &vocab {
            let slot = id.as_u64().and_then(|id| tokens.get_mut(id as usize)).with_context(|| format!("tokenizer/vocab.json: {token:?} has an id outside the vocabulary"))?;
            ensure!(slot.replace(token.as_str()).is_none(), "tokenizer/vocab.json: two tokens share an id");
        }
        let tokens: Vec<&str> = tokens.into_iter().map(|t| t.context("tokenizer/vocab.json skips an id")).collect::<Result<_>>()?;
        let kinds: Vec<u64> = serde_json::from_str(self.text("tokenizer/token_type.json")?).context("tokenizer/token_type.json")?;
        let merges: Vec<&str> = self.text("tokenizer/merges.txt")?.lines().filter(|l| !l.is_empty()).collect();
        Ok(bpe_tokenizer_json(&tokens, &kinds, &merges, &patterns, false))
    }

    pub fn chat_template(&self) -> Result<Option<&str>> {
        let name = "tokenizer/chat_template.jinja";
        self.find(name).map(|_| self.text(name)).transpose()
    }

    pub fn expert_layout(&self) -> Result<Option<ExpertLayout>> {
        if self.find("experts.layout").is_none() {
            return Ok(None);
        }
        let section = self.find("experts").context("the pack has an experts.layout and no experts section")?;
        parse_expert_layout(self.text("experts.layout")?, section.bytes).map(Some)
    }

    pub fn expert_format(&self) -> Result<Option<ExpertFormat>> {
        let Some(layout) = self.expert_layout()? else { return Ok(None) };
        let types: std::collections::BTreeSet<u32> = layout.experts.iter().flat_map(|e| [e.gate_up, e.up, e.down]).collect();
        if types.iter().all(|&t| t == MXFP4_TYPE) {
            return Ok(Some(ExpertFormat::Mxfp4));
        }
        if let Some(widest) = types.iter().map(|&t| pair1_trellis(t)).collect::<Option<Vec<_>>>().and_then(|t| t.into_iter().max_by_key(|t| t.words)) {
            return Ok(Some(ExpertFormat::Pair1(widest)));
        }
        let names: Vec<String> = types.into_iter().map(expert_type_name).collect();
        bail!("the engine runs routed experts that are all STQ PAIR1 or all MXFP4, this pack has {}", names.join(", "))
    }

    pub fn expert(&self, expert: &Expert) -> Result<&[u8]> {
        let section = self.section("experts")?;
        section.get(expert.offset as usize..(expert.offset + expert.bytes) as usize).context("an expert lies outside the experts section")
    }

    pub fn pair1_packed(&self, expert: &Expert) -> Result<[Pair1Packed<'_>; 3]> {
        let table = codebook_table(&self.meta).context("the pack names no stq codebook")?;
        ensure!(table == pair1::TABLE, "codebook table {table:?} is not {}", pair1::TABLE);
        let (hidden, intermediate) = self.expert_dims()?;
        let types = [expert.gate_up, expert.up, expert.down];
        split_pair1_expert(self.expert(expert)?, types, hidden, intermediate).with_context(|| format!("layer {} expert {}", expert.layer, expert.expert))
    }

    pub fn pair1_expert(&self, expert: &Expert) -> Result<Pair1Expert> {
        parse_pair1_expert(self.pair1_packed(expert)?)
    }

    pub fn pair1_strides(&self) -> Result<[usize; 3]> {
        let layout = self.expert_layout()?.context("the pack has no expert layout")?;
        let (hidden, intermediate) = self.expert_dims()?;
        let dims = [(hidden, intermediate), (hidden, intermediate), (intermediate, hidden)];
        let mut out = [0usize; 3];
        for expert in &layout.experts {
            for ((stride, id), (k, n)) in out.iter_mut().zip([expert.gate_up, expert.up, expert.down]).zip(dims) {
                let trellis = pair1_trellis(id).with_context(|| format!("expert type {} is not STQ PAIR1", expert_type_name(id)))?;
                *stride = (*stride).max(trellis.tile_bytes(k, n) as usize);
            }
        }
        Ok(out)
    }

    fn expert_dims(&self) -> Result<(usize, usize)> {
        let dim = |key: &str| self.meta["geometry"][key].as_u64().map(|d| d as usize).with_context(|| format!("the pack's geometry has no {key}"));
        Ok((dim("embedding_length")?, dim("expert_feed_forward_length")?))
    }
}

struct Layer {
    gate_up: u32,
    up: u32,
    down: u32,
    offset: u64,
    slot: u64,
}

pub fn parse_expert_layout(text: &str, section_bytes: u64) -> Result<ExpertLayout> {
    let mut lines = text.lines();
    let header = lines.next().context("the expert layout is empty")?;
    let version: u32 = header.strip_prefix("# experts v").and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next()).and_then(|v| v.parse().ok()).context("the expert layout has no version")?;
    ensure!(version <= EXPERT_LAYOUT_VERSION, "the expert layout is v{version}, this build reads up to v{EXPERT_LAYOUT_VERSION}");
    let per_layer: usize = header.split_once("(n_expert ").and_then(|(_, r)| r.split([',', ')']).next()).and_then(|v| v.trim().parse().ok()).context("the expert layout has no n_expert")?;
    ensure!(per_layer > 0, "the expert layout has no experts");
    let mut layers = std::collections::BTreeMap::new();
    let mut own = std::collections::HashMap::new();
    for line in lines.filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let per_expert = line.strip_prefix("e ");
        let fields: Vec<u64> = per_expert.unwrap_or(line).split_whitespace().map(|f| f.parse().with_context(|| format!("a malformed layout line: {line}"))).collect::<Result<_>>()?;
        let kind = |v: u64| u32::try_from(v).with_context(|| format!("a type id out of range: {line}"));
        match (per_expert, fields.as_slice()) {
            (Some(_), &[layer, expert, gate_up, down, up, bytes]) if version >= 8 => {
                ensure!((expert as usize) < per_layer, "expert {expert} of layer {layer} is past n_expert {per_layer}");
                ensure!(own.insert((layer as usize, expert as usize), (kind(gate_up)?, kind(up)?, kind(down)?, bytes)).is_none(), "expert {expert} of layer {layer} appears twice");
            }
            (None, &[layer, gate_up, down, offset, slot, ref rest @ ..]) if rest.len() == usize::from(version >= 7) => {
                let up = rest.first().copied().unwrap_or(gate_up);
                let entry = Layer { gate_up: kind(gate_up)?, up: kind(up)?, down: kind(down)?, offset, slot };
                ensure!(layers.insert(layer as usize, entry).is_none(), "layer {layer} appears twice");
            }
            _ => bail!("a malformed layout line: {line}"),
        }
    }
    let mut experts = Vec::with_capacity(layers.len().saturating_mul(per_layer).min(text.len()));
    let mut at = 0u64;
    for (index, (&layer, l)) in layers.iter().enumerate() {
        ensure!(index == layer && l.offset == at, "layer {layer} is missing or not contiguous");
        let varies = own.contains_key(&(layer, 0));
        for expert in 0..per_layer {
            let (gate_up, up, down, bytes) =
                if varies { *own.get(&(layer, expert)).with_context(|| format!("layer {layer} has no line for expert {expert}"))? } else { (l.gate_up, l.up, l.down, l.slot) };
            ensure!(bytes > 0 && bytes <= l.slot, "expert {expert} of layer {layer} is {bytes} bytes, its slot is {}", l.slot);
            experts.push(Expert { layer, expert, gate_up, up, down, offset: at, bytes });
            at = at.checked_add(bytes).filter(|&end| end <= section_bytes).context("the expert layout runs past the experts section")?;
        }
    }
    ensure!(at == section_bytes, "the expert layout covers {at} bytes of a {section_bytes} byte experts section");
    Ok(ExpertLayout { version, experts_per_layer: per_layer, experts })
}
