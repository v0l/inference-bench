use crate::basalt::{ExpertFormat, Pack};
use crate::spec::{ActQuant, Activation, Attention, AttentionKind, Block, Dims, Layers, Mlp, Norm, NormKind, Quant, Rope, RopeScaling, RopeScalingKind, RopeStyle, RuntimeOptions, Spec};
use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use serde_json::{Value as Json, json};
use std::collections::HashMap;
use std::path::Path;

pub const DEFAULT_ALIGNMENT: usize = 32;
const QK_K: usize = 256;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v.into()),
            Value::U16(v) => Some(v.into()),
            Value::U32(v) => Some(v.into()),
            Value::U64(v) => Some(v),
            Value::I8(v) => u64::try_from(v).ok(),
            Value::I16(v) => u64::try_from(v).ok(),
            Value::I32(v) => u64::try_from(v).ok(),
            Value::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v.into()),
            Value::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q5_0,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Iq(Iq),
    Other(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Iq {
    Xxs2,
    Xs2,
    S2,
    Xxs3,
    S3,
    S1,
    M1,
    Nl4,
    Xs4,
}

impl Iq {
    pub const ALL: [Iq; 9] = [Iq::Xxs2, Iq::Xs2, Iq::S2, Iq::Xxs3, Iq::S3, Iq::S1, Iq::M1, Iq::Nl4, Iq::Xs4];

    pub fn from_id(id: u32) -> Option<Iq> {
        Some(match id {
            16 => Iq::Xxs2,
            17 => Iq::Xs2,
            22 => Iq::S2,
            18 => Iq::Xxs3,
            21 => Iq::S3,
            19 => Iq::S1,
            29 => Iq::M1,
            20 => Iq::Nl4,
            23 => Iq::Xs4,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Iq::Xxs2 => "IQ2_XXS",
            Iq::Xs2 => "IQ2_XS",
            Iq::S2 => "IQ2_S",
            Iq::Xxs3 => "IQ3_XXS",
            Iq::S3 => "IQ3_S",
            Iq::S1 => "IQ1_S",
            Iq::M1 => "IQ1_M",
            Iq::Nl4 => "IQ4_NL",
            Iq::Xs4 => "IQ4_XS",
        }
    }

    pub fn device_id(self) -> u32 {
        8 + Iq::ALL.iter().position(|k| *k == self).expect("listed") as u32
    }

    pub fn from_device_id(id: u32) -> Option<Iq> {
        Iq::ALL.iter().copied().find(|k| k.device_id() == id)
    }

    pub fn superblock_bytes(self) -> usize {
        match self {
            Iq::Xxs2 => 66,
            Iq::Xs2 => 74,
            Iq::S2 => 82,
            Iq::Xxs3 => 98,
            Iq::S3 => 110,
            Iq::S1 => 50,
            Iq::M1 => 56,
            Iq::Nl4 => 144,
            Iq::Xs4 => 136,
        }
    }

    pub fn block(self) -> (usize, usize) {
        (QK_K, self.superblock_bytes())
    }

    pub fn dequantize(self, block: &[u8], out: &mut [f32]) {
        use crate::gguf_iq::*;
        match self {
            Iq::Xxs2 => dequantize_iq2_xxs(block, out),
            Iq::Xs2 => dequantize_iq2_xs(block, out),
            Iq::S2 => dequantize_iq2_s(block, out),
            Iq::Xxs3 => dequantize_iq3_xxs(block, out),
            Iq::S3 => dequantize_iq3_s(block, out),
            Iq::S1 => dequantize_iq1_s(block, out),
            Iq::M1 => dequantize_iq1_m(block, out),
            Iq::Nl4 => dequantize_iq4_nl(block, out),
            Iq::Xs4 => dequantize_iq4_xs(block, out),
        }
    }
}

impl GgmlType {
    pub fn from_id(id: u32) -> GgmlType {
        match id {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            6 => GgmlType::Q5_0,
            8 => GgmlType::Q8_0,
            12 => GgmlType::Q4K,
            13 => GgmlType::Q5K,
            14 => GgmlType::Q6K,
            30 => GgmlType::Bf16,
            other => Iq::from_id(other).map_or(GgmlType::Other(other), GgmlType::Iq),
        }
    }

    pub fn name(self) -> String {
        match self {
            GgmlType::F32 => "F32".into(),
            GgmlType::F16 => "F16".into(),
            GgmlType::Bf16 => "BF16".into(),
            GgmlType::Q4_0 => "Q4_0".into(),
            GgmlType::Q5_0 => "Q5_0".into(),
            GgmlType::Q8_0 => "Q8_0".into(),
            GgmlType::Q4K => "Q4_K".into(),
            GgmlType::Q5K => "Q5_K".into(),
            GgmlType::Q6K => "Q6_K".into(),
            GgmlType::Iq(k) => k.name().into(),
            GgmlType::Other(id) => match id {
                3 => "Q4_1".into(),
                7 => "Q5_1".into(),
                9 => "Q8_1".into(),
                10 => "Q2_K".into(),
                11 => "Q3_K".into(),
                15 => "Q8_K".into(),
                39 => "MXFP4".into(),
                43 => "F8_E4M3".into(),
                46 => "MXFP8".into(),
                id => format!("type {id}"),
            },
        }
    }

    pub fn block(self) -> Option<(usize, usize)> {
        Some(match self {
            GgmlType::F32 => (1, 4),
            GgmlType::F16 | GgmlType::Bf16 => (1, 2),
            GgmlType::Q4_0 => (32, 18),
            GgmlType::Q5_0 => (32, 22),
            GgmlType::Q8_0 => (32, 34),
            GgmlType::Q4K => (QK_K, 144),
            GgmlType::Q5K => (QK_K, 176),
            GgmlType::Q6K => (QK_K, 210),
            GgmlType::Iq(k) => k.block(),
            GgmlType::Other(_) => return None,
        })
    }

    pub fn stored_block(self) -> Option<(usize, usize)> {
        self.block().or(match self {
            GgmlType::Other(39) => Some((32, 17)),
            GgmlType::Other(43) => Some((32, 33)),
            GgmlType::Other(46) => Some((128, 132)),
            _ => None,
        })
    }

    pub fn quantised(self) -> bool {
        !matches!(self, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16)
    }

    pub fn row_bytes(self, cols: usize) -> Result<usize> {
        let (elems, bytes) = self.stored_block().with_context(|| format!("GGUF tensor type {} is not supported", self.name()))?;
        ensure!(cols.is_multiple_of(elems), "a {} row of {cols} is not a whole number of {elems}-element blocks", self.name());
        Ok(cols / elems * bytes)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub kind: GgmlType,
    pub offset: usize,
    pub bytes: usize,
}

impl TensorInfo {
    pub fn cols(&self) -> usize {
        *self.shape.last().unwrap_or(&1)
    }

    pub fn rows(&self) -> usize {
        self.shape.iter().rev().skip(1).product()
    }
}

enum Backing {
    Map(Mmap),
    Owned(Vec<u8>),
    Shared(std::sync::Arc<Mmap>, std::ops::Range<usize>),
    Pack(std::sync::Arc<Pack>),
}

pub fn holds_gguf_tables(path: impl AsRef<Path>) -> bool {
    path.as_ref().extension().is_some_and(|e| e == "gguf" || e == crate::basalt::EXTENSION)
}

fn from_json(v: &Json) -> Result<Value> {
    Ok(match v {
        Json::Bool(b) => Value::Bool(*b),
        Json::String(s) => Value::Str(s.clone()),
        Json::Array(a) => Value::Array(a.iter().map(from_json).collect::<Result<_>>()?),
        Json::Number(n) => match (n.as_u64(), n.as_i64()) {
            (Some(u), _) => Value::U64(u),
            (None, Some(i)) => Value::I64(i),
            _ => Value::F32(n.as_f64().context("a number out of range")? as f32),
        },
        Json::Null | Json::Object(_) => bail!("{v} is not a GGUF metadata value"),
    })
}

fn to_json(v: &Value) -> Json {
    match v {
        Value::Bool(b) => json!(b),
        Value::Str(s) => json!(s),
        Value::Array(a) => Json::Array(a.iter().map(to_json).collect()),
        Value::F32(f) if f.fract() == 0.0 && *f >= 0.0 => json!(*f as u64),
        Value::F32(f) => json!(f.to_string().parse::<f64>().unwrap_or(f64::from(*f))),
        Value::F64(f) => json!(f),
        Value::I8(i) => json!(i),
        Value::I16(i) => json!(i),
        Value::I32(i) => json!(i),
        Value::I64(i) => json!(i),
        Value::U8(_) | Value::U16(_) | Value::U32(_) | Value::U64(_) => json!(v.as_u64()),
    }
}

fn set_dotted(root: &mut serde_json::Map<String, Json>, path: &str, value: Json) -> Result<()> {
    match path.split_once('.') {
        None => {
            root.insert(path.to_string(), value);
            Ok(())
        }
        Some((head, tail)) => {
            let child = root.entry(head).or_insert_with(|| Json::Object(Default::default()));
            set_dotted(child.as_object_mut().with_context(|| format!("{head} is not a table"))?, tail, value)
        }
    }
}

impl Backing {
    fn bytes(&self) -> &[u8] {
        match self {
            Backing::Map(m) => m,
            Backing::Owned(v) => v,
            Backing::Shared(m, range) => &m[range.clone()],
            Backing::Pack(_) => &[],
        }
    }
}

pub struct Naming {
    pub family: crate::family::FamilyGguf,
    pub main_layers: usize,
}

pub struct Gguf {
    backing: Backing,
    naming: std::sync::OnceLock<Option<Naming>>,
    projector: std::sync::OnceLock<Option<Box<Gguf>>>,
    pub version: u32,
    pub alignment: usize,
    pub metadata: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    data_start: usize,
    header_only: bool,
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len()).context("the GGUF file ends early")?;
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().expect("take returned N bytes"))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn string(&mut self) -> Result<String> {
        let len = usize::try_from(self.u64()?)?;
        String::from_utf8(self.take(len)?.to_vec()).context("a GGUF string is not UTF-8")
    }

    fn value(&mut self, kind: u32) -> Result<Value> {
        Ok(match kind {
            0 => Value::U8(self.array::<1>()?[0]),
            1 => Value::I8(self.array::<1>()?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.array()?)),
            3 => Value::I16(i16::from_le_bytes(self.array()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.array()?)),
            6 => Value::F32(f32::from_le_bytes(self.array()?)),
            7 => match self.array::<1>()?[0] {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                b => bail!("a GGUF bool is {b}"),
            },
            8 => Value::Str(self.string()?),
            9 => {
                let inner = self.u32()?;
                let count = usize::try_from(self.u64()?)?;
                ensure!(count <= self.bytes.len() - self.pos, "a GGUF array of {count} items does not fit in the file");
                Value::Array((0..count).map(|_| self.value(inner)).collect::<Result<_>>()?)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.array()?)),
            12 => Value::F64(f64::from_le_bytes(self.array()?)),
            other => bail!("GGUF metadata value type {other} is unknown"),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        if path.extension().is_some_and(|e| e == crate::basalt::EXTENSION) {
            return Self::from_pack(std::sync::Arc::new(Pack::open(path)?)).with_context(|| path.display().to_string());
        }
        let file = std::fs::File::open(path).with_context(|| path.display().to_string())?;
        let map = unsafe { Mmap::map(&file)? };
        #[cfg(unix)]
        if std::env::var_os("SPECRT_NO_MADVISE").is_none() {
            let _ = map.advise(memmap2::Advice::WillNeed);
        }
        Self::parse(Backing::Map(map), false).with_context(|| path.display().to_string())
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::parse(Backing::Owned(bytes), false)
    }

    pub fn from_header(bytes: Vec<u8>) -> Result<Self> {
        Self::parse(Backing::Owned(bytes), true)
    }

    pub(crate) fn from_mapped(map: std::sync::Arc<Mmap>, range: std::ops::Range<usize>) -> Result<Self> {
        ensure!(range.start <= range.end && range.end <= map.len(), "the range lies outside the file");
        Self::parse(Backing::Shared(map, range), false)
    }

    fn from_pack(pack: std::sync::Arc<Pack>) -> Result<Self> {
        let table = pack.metadata().as_object().context("meta has no gguf_kv")?;
        let metadata = table.iter().map(|(k, v)| Ok((k.clone(), from_json(v).with_context(|| k.clone())?))).collect::<Result<_>>()?;
        let tensors = pack
            .tensors()
            .iter()
            .map(|t| {
                pack.data(t)?;
                let info = TensorInfo { name: t.name.clone(), shape: t.shape.clone(), kind: t.kind, offset: t.offset as usize, bytes: t.bytes as usize };
                Ok((t.name.clone(), info))
            })
            .collect::<Result<_>>()?;
        let version = pack.version;
        Ok(Gguf {
            backing: Backing::Pack(pack),
            naming: std::sync::OnceLock::new(),
            projector: Default::default(),
            version,
            alignment: DEFAULT_ALIGNMENT,
            metadata,
            tensors,
            data_start: 0,
            header_only: false,
        })
    }

    fn parse(backing: Backing, header_only: bool) -> Result<Self> {
        let bytes: &[u8] = backing.bytes();
        let mut r = Reader { bytes, pos: 0 };
        ensure!(r.take(4).is_ok_and(|m| m == b"GGUF"), "not a GGUF file (bad magic)");
        let version = r.u32()?;
        ensure!(matches!(version, 2 | 3), "GGUF version {version} is not supported (2 and 3 are)");
        let tensor_count = usize::try_from(r.u64()?)?;
        let kv_count = usize::try_from(r.u64()?)?;
        ensure!(tensor_count <= bytes.len() && kv_count <= bytes.len(), "the GGUF counts are larger than the file");
        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = r.string()?;
            let kind = r.u32()?;
            let value = r.value(kind).with_context(|| key.clone())?;
            ensure!(metadata.insert(key.clone(), value).is_none(), "GGUF key {key} appears twice");
        }
        let alignment = match metadata.get("general.alignment") {
            Some(v) => v.as_u64().context("general.alignment is not a number")? as usize,
            None => DEFAULT_ALIGNMENT,
        };
        ensure!(alignment.is_power_of_two(), "general.alignment {alignment} is not a power of two");
        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut order = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = r.string()?;
            let dims = r.u32()? as usize;
            ensure!((1..=4).contains(&dims), "tensor {name} has {dims} dimensions");
            let mut shape = (0..dims).map(|_| Ok(usize::try_from(r.u64()?)?)).collect::<Result<Vec<usize>>>()?;
            shape.reverse();
            let kind = GgmlType::from_id(r.u32()?);
            let offset = usize::try_from(r.u64()?)?;
            let cols = *shape.last().expect("at least one dimension");
            let rows: usize = shape.iter().rev().skip(1).product();
            let bytes = match kind.stored_block() {
                Some(_) => kind.row_bytes(cols).with_context(|| name.clone())?.checked_mul(rows).context("tensor size overflows")?,
                None => 0,
            };
            order.push(name.clone());
            ensure!(tensors.insert(name.clone(), TensorInfo { name: name.clone(), shape, kind, offset, bytes }).is_none(), "tensor {name} appears twice");
        }
        let data_start = r.pos.next_multiple_of(alignment);
        ensure!(header_only || tensors.is_empty() || data_start <= bytes.len(), "the GGUF file ends before its tensor data");
        for info in tensors.values().filter(|_| !header_only) {
            ensure!(info.offset.is_multiple_of(alignment) && data_start + info.offset + info.bytes <= bytes.len(), "tensor {} lies outside the file or is not aligned", info.name);
        }
        Ok(Gguf { backing, naming: std::sync::OnceLock::new(), projector: Default::default(), version, alignment, metadata, tensors, data_start, header_only })
    }

    fn bytes(&self) -> &[u8] {
        self.backing.bytes()
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn data(&self, info: &TensorInfo) -> &[u8] {
        if let Backing::Pack(pack) = &self.backing {
            return pack.tensor(&info.name).and_then(|t| pack.data(t).ok()).expect("from_pack checked every tensor");
        }
        let from = self.data_start + info.offset;
        &self.bytes()[from..from + info.bytes]
    }

    pub fn release(&self) {
        if let Backing::Map(m) = &self.backing {
            #[cfg(unix)]
            let _ = unsafe { m.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
            #[cfg(not(unix))]
            let _ = m;
        }
    }

    pub fn string(&self, key: &str) -> Option<&str> {
        self.metadata.get(key)?.as_str()
    }

    pub fn number(&self, key: &str) -> Option<f64> {
        self.metadata.get(key)?.as_f64()
    }

    pub fn count(&self, key: &str) -> Option<usize> {
        self.metadata.get(key)?.as_u64().map(|v| v as usize)
    }

    pub fn architecture(&self) -> Result<&str> {
        self.string("general.architecture").context("the GGUF file has no general.architecture")
    }

    fn count_declared(&self, names: &crate::family::FamilyGguf, canonical: &str, arch: &str) -> Option<usize> {
        self.count(&names.key_if_declared(canonical, arch)?)
    }

    pub fn has_layer_tensor(&self, suffix: &str) -> bool {
        self.tensors.keys().any(|n| n.strip_prefix("blk.").and_then(|r| r.split_once('.')).is_some_and(|(i, t)| t == suffix && i.bytes().all(|b| b.is_ascii_digit())))
    }

    pub fn naming(&self) -> Option<&Naming> {
        self.naming
            .get_or_init(|| {
                let arch = self.architecture().ok()?;
                let registry = crate::family::active();
                let family = registry.for_gguf(arch)?;
                let total = self.count(&family.gguf.key("block_count", arch).ok()?)?;
                let nextn = self.count_declared(&family.gguf, "nextn_predict_layers", arch).unwrap_or(0);
                let defaults = crate::family::Registry::embedded().named("base").map(|b| b.gguf.clone()).unwrap_or_default();
                Some(Naming { family: family.gguf.with_default_names(&defaults), main_layers: total.saturating_sub(nextn) })
            })
            .as_ref()
    }

    pub fn tensor_for_hf(&self, hf: &str) -> Option<String> {
        let naming = self.naming()?;
        naming.family.hf_to_gguf(hf, naming.main_layers)
    }

    pub fn weight_type_bytes(&self) -> Vec<(GgmlType, usize)> {
        let mut by: HashMap<String, (GgmlType, usize)> = HashMap::new();
        for t in self.tensors.values().filter(|t| t.shape.len() == 2) {
            let e = by.entry(t.kind.name()).or_insert((t.kind, 0));
            e.1 += t.bytes;
        }
        let mut out: Vec<_> = by.into_values().collect();
        out.sort_by_key(|&(_, b)| std::cmp::Reverse(b));
        out
    }

    pub fn stored_sizes(&self, spec: &Spec) -> Result<Option<std::sync::Arc<crate::stored::StoredSizes>>> {
        let Backing::Pack(pack) = &self.backing else { return Ok(None) };
        crate::stored::StoredSizes::read(pack, self.naming(), spec).map(|s| Some(std::sync::Arc::new(s)))
    }

    pub fn shared_pack(&self) -> Option<std::sync::Arc<Pack>> {
        match &self.backing {
            Backing::Pack(pack) => Some(pack.clone()),
            _ => None,
        }
    }

    pub fn pack(&self) -> Option<&Pack> {
        match &self.backing {
            Backing::Pack(pack) => Some(pack),
            _ => None,
        }
    }

    pub fn adopt_pack(&self, spec: &mut Spec) -> Result<()> {
        if let Some(format) = self.pack().map(Pack::expert_format).transpose()?.flatten()
            && let Some(moe) = spec.moe.as_mut()
        {
            (moe.expert_block, moe.expert_trellis) = match format {
                ExpertFormat::Pair1(trellis) => (None, Some(trellis)),
                ExpertFormat::Mxfp4 => (Some(crate::dequant::MXFP4), None),
            };
        }
        self.adopt_mxfp8(spec);
        if let Some(block) = spec.mtp.as_mut().and_then(|m| m.block.as_mut())
            && let Some(drafter) = self.drafter()?
        {
            block.expert_block = drafter.drafter_expert_block()?;
            let layers = spec.mtp.as_ref().map_or(0, |m| m.layers);
            let stored = |module: &String| drafter.tensor_for_hf(&format!("{module}.weight")).and_then(|n| drafter.tensor(&n)).is_some_and(|t| t.kind == MXFP8_BLOCKS);
            let modules = crate::codegen::DRAFT_MATRICES.iter().flat_map(|(_, tensor)| Spec::drafter_modules(tensor, layers)).filter(stored);
            spec.quant_map.0.extend(modules.map(|m| (m, crate::quant_map::TensorQuant::Mxfp8)));
        }
        spec.stored = self.stored_sizes(spec)?;
        Ok(())
    }

    fn adopt_mxfp8(&self, spec: &mut Spec) {
        if self.pack().is_none() || spec.quant != Quant::Bf16 || spec.attention.quant.is_some() {
            return;
        }
        let kind = |module: &str| self.tensor_for_hf(&format!("{module}.weight")).and_then(|n| self.tensor(&n)).map(|t| t.kind);
        let mut packed = Vec::new();
        for layer in 0..spec.layers.count {
            let module = |tensor: &str| format!("model.layers.{layer}.self_attn.{tensor}");
            for linear in ["qkv", "o"] {
                packed.extend(spec.attention_tensors(linear, layer).into_iter().map(module).filter(|m| kind(m).is_some_and(is_mxfp8)));
            }
            for bind in spec.attention.node.iter().filter(|n| spec.attention_node_on(n, layer)).flat_map(|n| n.bind.values()) {
                if let crate::graph::Bind::Weight { weight, .. } = bind
                    && let Some(m) = weight.strip_suffix(".weight").map(module)
                    && kind(&m) == Some(MXFP8_BLOCKS)
                {
                    packed.push(m);
                }
            }
        }
        if packed.is_empty() {
            return;
        }
        spec.quant_map.0.extend(packed.into_iter().map(|m| (m, crate::quant_map::TensorQuant::Mxfp8)));
        spec.attention.quant = Some(Quant::Mxfp8);
    }

    fn draft_section(&self) -> Option<(&Pack, &Naming, &crate::family::FamilyGgufDraft)> {
        let (pack, naming) = (self.pack()?, self.naming()?);
        let draft = naming.family.draft.as_ref().filter(|d| pack.has_section(&d.section))?;
        Some((pack, naming, draft))
    }

    pub fn has_drafter(&self) -> bool {
        self.draft_section().is_some()
    }

    pub fn drafter(&self) -> Result<Option<Gguf>> {
        let Some((pack, naming, draft)) = self.draft_section() else { return Ok(None) };
        let mut out = pack.gguf(&draft.section)?;
        let arch = out.architecture()?;
        ensure!(arch == draft.architecture, "section {} holds a {arch} model, expected {}", draft.section, draft.architecture);
        let layers = out.count(&format!("{arch}.block_count")).with_context(|| format!("section {} has no {arch}.block_count", draft.section))?;
        out.naming = std::sync::OnceLock::from(Some(Naming { family: naming.family.drafter_names(draft, layers), main_layers: layers }));
        Ok(Some(out))
    }

    fn drafter_expert_block(&self) -> Result<Option<crate::dequant::BlockFormat>> {
        let name = self.tensor_for_hf("mtp.0.mlp.experts.gate_proj.weight").context("the drafter names no routed experts")?;
        let info = self.tensor(&name).with_context(|| format!("{name} is not in the drafter"))?;
        ensure!(info.kind == GgmlType::Other(crate::basalt::MXFP4_TYPE), "the drafter's routed experts are {}, only MXFP4 is supported", info.kind.name());
        Ok(Some(crate::dequant::MXFP4))
    }

    pub fn weight_label(&self) -> Result<String> {
        let mut by = std::collections::BTreeMap::<String, u64>::new();
        if let Backing::Pack(pack) = &self.backing
            && let Some(layout) = pack.expert_layout()?
        {
            for e in &layout.experts {
                let name = crate::basalt::expert_type_name(e.gate_up);
                *by.entry(name.split(' ').next().unwrap_or(&name).to_string()).or_default() += e.bytes;
            }
        } else {
            by.extend(self.weight_type_bytes().into_iter().map(|(k, b)| (k.name(), b as u64)));
        }
        Ok(by.into_iter().max_by_key(|(_, b)| *b).map(|(name, _)| name).unwrap_or_default())
    }

    pub fn context_length(&self) -> Option<u64> {
        self.count(&format!("{}.context_length", self.architecture().ok()?)).map(|c| c as u64)
    }

    pub fn unsupported(&self) -> Option<String> {
        let mut types: Vec<String> = self.tensors.values().filter(|t| t.kind.stored_block().is_none()).map(|t| t.kind.name()).collect();
        types.sort();
        types.dedup();
        if !types.is_empty() {
            return Some(format!("tensor types the engine does not load: {}", types.join(", ")));
        }
        self.pack().and_then(|p| p.expert_format().err()).map(|e| format!("{e:#}"))
    }

    pub fn spec(&self) -> Result<Spec> {
        let mut spec = self.spec_of_tables()?;
        self.adopt_pack(&mut spec)?;
        Ok(spec)
    }

    fn spec_of_tables(&self) -> Result<Spec> {
        let arch = self.architecture()?;
        let registry = crate::family::active();
        let supported = registry.gguf_architectures();
        let packed = matches!(self.backing, Backing::Pack(_));
        ensure!(registry.for_gguf(arch).is_some() && (packed || supported.contains(&arch)), "GGUF architecture {arch} is not supported ({} are)", supported.join(", "));
        let family = registry.for_gguf(arch).context("no family for the GGUF architecture")?;
        let names = &family.gguf;
        if !names.config.is_empty() {
            return self.spec_from_config(&registry, names, arch);
        }
        let key = |canonical: &str| names.key(canonical, arch);
        let need = |canonical: &str| -> Result<usize> {
            let full = key(canonical)?;
            self.count(&full).with_context(|| format!("the GGUF file has no {full}"))
        };
        let hidden = need("embedding_length")?;
        let total_layers = need("block_count")?;
        let nextn = self.count_declared(&family.gguf, "nextn_predict_layers", arch).unwrap_or(0);
        let layers = total_layers - nextn.min(total_layers.saturating_sub(1));
        let heads = need("head_count")?;
        let kv_heads = self.count(&key("head_count_kv")?).unwrap_or(heads);
        let experts = self.count(&key("expert_count")?).filter(|&e| e > 0);
        let expert_width = self.count(&key("expert_feed_forward_length")?);
        let intermediate = match (self.count(&key("feed_forward_length")?), expert_width) {
            (Some(i), _) => i,
            (None, Some(w)) if experts.is_some() => w,
            _ => need("feed_forward_length")?,
        };
        let head_dim = self.count(&key("key_length")?).unwrap_or(hidden / heads);
        let value_dim = self.count(&key("value_length")?).unwrap_or(head_dim);
        ensure!(value_dim == head_dim, "GGUF key_length {head_dim} and value_length {value_dim} differ");
        let rotary = self.count(&key("rope_dimension_count")?).filter(|&r| r != head_dim);
        let eps_key = key("norm_epsilon")?;
        let eps = self.number(&eps_key).with_context(|| format!("the GGUF file has no {eps_key}"))?;
        let theta = self.number(&key("rope_freq_base")?).unwrap_or(10000.0);
        let (linear_attention, pattern) = self.linear_attention(family, arch, layers)?;
        let mrope = self.mrope(family, arch, rotary.unwrap_or(head_dim))?;
        let embd_name = names.tensor("embedding")?;
        let vocab = match self.tensor(embd_name) {
            Some(embd) => {
                ensure!(embd.shape == [embd.rows(), hidden], "{embd_name} has shape {:?}, expected [vocab, {hidden}]", embd.shape);
                embd.rows()
            }
            None if self.header_only => self.metadata.get("tokenizer.ggml.tokens").and_then(|t| t.as_array()).map_or(0, |t| t.len()),
            None => bail!("the GGUF file has no {embd_name}"),
        };
        let tied = !self.tensors.contains_key(names.tensor("output")?);
        let mut unsupported: Vec<String> = self.tensors.values().filter(|t| t.kind.block().is_none()).map(|t| format!("{} ({})", t.name, t.kind.name())).collect();
        unsupported.sort();
        if let Some(first) = unsupported.first().filter(|_| !self.header_only) {
            bail!("GGUF tensor type is not supported: {first} and {} more (F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K and the IQ types are)", unsupported.len() - 1);
        }
        let quant = match self.weight_quant() {
            Quant::Q8 if linear_attention.is_some() => Quant::Gguf,
            q => q,
        };
        let moe = match experts {
            Some(experts) => {
                let width = expert_width.context("the GGUF file has no expert_feed_forward_length")?;
                let shared = self.count(&key("expert_shared_feed_forward_length")?).unwrap_or(0);
                Some(crate::spec::Moe {
                    experts,
                    active: self.count(&key("expert_used_count")?),
                    expert_intermediate: width,
                    shared_intermediate: shared,
                    dense_layers: Vec::new(),
                    sparse_step: 1,
                    router: crate::spec::RouterAct::Softmax,
                    norm_topk: true,
                    shared_gate: shared > 0 && self.tensors.contains_key("blk.0.ffn_gate_inp_shexp.weight"),
                    shared_module: crate::spec::DEFAULT_SHARED_MODULE.to_string(),
                    routed_scale: 1.0,
                    groups: 0,
                    topk_group: 0,
                    score_bias: false,
                    image_bias: false,
                    expert_block: None,
                    expert_trellis: None,
                    shared_bf16: false,
                    gate_up_interleaved: false,
                    router_bias: false,
                    expert_bias: false,
                    router_module: "gate".to_string(),
                    out_scale: 1.0,
                    fused_experts: false,
                    input_scaled: false,
                    experts_transposed: false,
                    quantized_experts: family.moe.quantized_experts,
                    hash_layers: 0,
                    hash_table: None,
                    tp_split: crate::spec::TpSplit::Auto,
                    parallel_dense: false,
                    router_norm: None,
                    router_norm_scale: 1.0,
                    input_norm: None,
                    expert_scale: None,
                    latent: None,
                    gated: None,
                    local: None,
                })
            }
            None => None,
        };
        let mut spec = Spec {
            name: self.string("general.name").unwrap_or(arch).to_lowercase().replace(' ', "-"),
            min_engine: 0,
            repo: String::new(),
            quant,
            head_quant: None,
            act_quant: ActQuant::None,
            dims: Dims { hidden, intermediate, vocab, tie_embeddings: tied, embed_scale: None, logit_softcap: None, logit_scale: None, positions: None, head: None, head_rows: None },
            layers: Layers { count: layers, pattern, window: None, split: false, shared_tail: 0 },
            norm: Norm { kind: NormKind::Rmsnorm, eps, unit_offset: false, sandwich: false, pre: true, residual_scale: None, layer_scale: None },
            attention: Attention {
                kind: AttentionKind::Gqa,
                heads,
                kv_heads,
                head_dim,
                qkv_bias: self.has_layer_tensor(names.tensor("q_bias")?),
                k_bias: true,
                o_bias: false,
                qk_norm: self.has_layer_tensor(names.tensor("q_norm")?),
                output_gate: family.gguf.output_gate,
                rotary_dim: rotary,
                softcap: None,
                query_scalar: None,
                qk_norm_full: false,
                qk_norm_unit: false,
                fused_qkv: false,
                node: Vec::new(),
                params: Default::default(),
                layer_values: Default::default(),
                layer_base: 0,
                reads: Vec::new(),
                max_chunk: None,
                projection: Vec::new(),
                o_cols: None,
                o_cols_by: Vec::new(),
                scratch: Default::default(),
                int_scratch: Default::default(),
                o_tensor: None,
                tp_split: Vec::new(),
                indexer: None,
                quant: None,
            },
            rope: Rope { style: RopeStyle::Neox, theta: Some(theta), scaling: self.rope_scaling(family, head_dim)?, mrope, local_theta: None, nope_layers: Vec::new() },
            mlp: Mlp {
                activation: Activation::Swiglu,
                quant: None,
                quant_until: None,
                act_quant: ActQuant::None,
                up_act_planes: 1,
                down_act_planes: 1,
                fused_gate_up: false,
                gated: None,
                mapped: None,
                wide_shared_tail: false,
                stored_gate_up: false,
                bias: false,
            },
            moe,
            linear_attention,
            mixer: None,
            hyper: None,
            gated_residual: None,
            prelude: None,
            refused: Vec::new(),
            per_layer: None,
            block_residual: None,
            inputs: None,
            duplex: None,
            cross: None,
            speech_decode: None,
            tts: None,
            tensors: Default::default(),
            stacked: None,
            mtp: (family.mtp && nextn > 0).then(|| crate::spec::Mtp { head_quant: Some(Quant::Bf16), ..crate::spec::Mtp::new(nextn) }),
            vision: None,
            stored: None,
            plain_activations: false,
            iq_quants: self.tensors.values().any(|t| matches!(t.kind, GgmlType::Iq(_))),
            affine: None,
            quant_map: Default::default(),
            quant_keep: Default::default(),
            quant_plan: Default::default(),
            state: crate::state::stock(),
            runtime: RuntimeOptions { unsplit: Vec::new(), big_tile: if quant == Quant::Gguf { Some([256, 128, 4, 2]) } else { None }, ..RuntimeOptions::default() },
        };
        if quant == Quant::Gguf {
            let hybrid: &[&str] = if spec.linear_attention.is_some() { &["lin_in", "lin_out"] } else { &[] };
            spec.runtime.unsplit = crate::codegen::GGB_LINEARS.iter().chain(hybrid).map(|l| l.to_string()).collect();
        }
        spec.validate()?;
        Ok(spec)
    }

    fn config_value(&self, entry: &crate::family::GgufConfig, arch: &str) -> Result<Option<Json>> {
        if let Some(value) = &entry.value {
            return Ok(Some(value.clone()));
        }
        if let Some(tensor) = &entry.rows {
            return Ok(self.tensor(tensor).map(|t| json!(t.rows())));
        }
        if let Some(token) = &entry.token {
            return Ok(self.vocab().ok().and_then(|v| v.iter().position(|t| t == token)).map(|id| json!(id)));
        }
        let key = entry.key.as_deref().context("a GGUF config entry needs key, rows, token or value")?.replace("{arch}", arch);
        let Some(found) = self.metadata.get(&key) else { return Ok(None) };
        if let Some(item) = entry.item {
            return Ok(Some(to_json(found.as_array().and_then(|a| a.get(item)).with_context(|| format!("{key} has no item {item}"))?)));
        }
        if let Some(groups) = &entry.groups {
            let groups = groups.replace("{arch}", arch);
            let count = self.metadata.get(&groups).and_then(Value::as_array).map(<[Value]>::len).with_context(|| format!("the GGUF file has no list {groups}"))?;
            let list = found.as_array().with_context(|| format!("{key} is not a list"))?;
            ensure!(count > 0 && list.len().is_multiple_of(count), "{key} holds {} values, not one group for each of {groups}", list.len());
            let sums = list.chunks(list.len() / count).map(|c| c.iter().map(|v| v.as_u64().with_context(|| format!("{key} holds a value that is not a count"))).sum::<Result<u64>>());
            return Ok(Some(json!(sums.collect::<Result<Vec<_>>>()?)));
        }
        Ok(Some(to_json(found)))
    }

    fn projector(&self, declared: &crate::family::FamilyProjector) -> Result<Option<&Gguf>> {
        if let Some(found) = self.projector.get() {
            return Ok(found.as_deref());
        }
        let section = declared.section.as_str();
        let found = match self.pack() {
            Some(pack) if pack.sections().iter().any(|s| s.name == section) => Some(Box::new(pack.gguf(section)?)),
            _ => None,
        };
        Ok(self.projector.get_or_init(|| found).as_deref())
    }

    pub fn projected(&self, hf: &str) -> Result<Option<(&Gguf, Vec<&TensorInfo>)>> {
        let Some(naming) = self.naming() else { return Ok(None) };
        let declared = &naming.family.projector;
        let Some(names) = declared.tensors(hf) else { return Ok(None) };
        let Some(projector) = self.projector(declared)? else { return Ok(None) };
        let parts = names.iter().map(|n| projector.tensor(n).with_context(|| format!("{n} is not in {}", declared.section))).collect::<Result<Vec<_>>>()?;
        Ok(Some((projector, parts)))
    }

    fn spec_from_config(&self, registry: &crate::family::Registry, names: &crate::family::FamilyGguf, arch: &str) -> Result<Spec> {
        let mut config = serde_json::Map::new();
        for (path, entry) in &names.config {
            if let Some(value) = self.config_value(entry, arch).with_context(|| format!("[gguf.config] {path}"))? {
                set_dotted(&mut config, path, value)?;
            }
        }
        if let (Some(draft), Some(drafter)) = (&names.draft, self.drafter()?) {
            let layers = drafter.naming().map_or(0, |n| n.main_layers);
            set_dotted(&mut config, &draft.layers_key, layers.into())?;
        }
        if let Some(projector) = self.projector(&names.projector)? {
            config.remove("language_model_only");
            for (path, entry) in &names.projector.config {
                if let Some(value) = projector.config_value(entry, arch).with_context(|| format!("[gguf.projector.config] {path}"))? {
                    set_dotted(&mut config, path, value)?;
                }
            }
        }
        let mut spec = Spec::from_hf_config_serving_in(registry, &Json::Object(config).to_string())?;
        spec.name = self.string("general.name").unwrap_or(arch).to_lowercase().replace(' ', "-");
        Ok(spec)
    }

    pub fn constant(&self, hf: &str) -> Option<f32> {
        let (_, tail) = hf.strip_prefix("model.layers.")?.split_once('.')?;
        self.naming()?.family.constants.get(tail).copied()
    }

    pub fn weight_quant(&self) -> Quant {
        let kinds: Vec<GgmlType> = self.tensors.values().filter(|t| t.name.starts_with("blk.") && t.shape.len() == 2).map(|t| t.kind).collect();
        let packed = kinds.iter().any(|k| k.quantised() && !matches!(k, GgmlType::Q8_0 | GgmlType::Other(_)));
        let mixed_q8 = kinds.contains(&GgmlType::Q8_0) && kinds.iter().any(|k| matches!(k, GgmlType::F16 | GgmlType::Bf16));
        if packed || mixed_q8 {
            Quant::Gguf
        } else if kinds.contains(&GgmlType::Q8_0) {
            Quant::Q8
        } else {
            Quant::Bf16
        }
    }

    fn linear_attention(&self, family: &crate::family::Family, arch: &str, layers: usize) -> Result<(Option<crate::spec::LinearAttention>, Vec<Block>)> {
        let names = &family.gguf;
        let count = |canonical: &str| -> Result<Option<usize>> { Ok(self.count_declared(names, canonical, arch)) };
        let Some(conv_kernel) = count("ssm_conv_kernel")? else { return Ok((None, vec![Block::Dense])) };
        let need = |canonical: &str| count(canonical)?.with_context(|| format!("the GGUF file has no {}", names.key_if_declared(canonical, arch).unwrap_or_default()));
        let (key_heads, value_heads, state, inner) = (need("ssm_group_count")?, need("ssm_time_step_rank")?, need("ssm_state_size")?, need("ssm_inner_size")?);
        ensure!(value_heads > 0 && inner.is_multiple_of(value_heads), "ssm inner size {inner} is not a multiple of the {value_heads} time step heads");
        let marker = names.tensors.get("linear_layer");
        let by_tensor = |i: usize| marker.map(|m| self.tensors.contains_key(&format!("blk.{i}.{m}")));
        let flags = names.key_if_declared("recurrent_layers", arch).and_then(|k| self.metadata.get(&k)).and_then(Value::as_array).filter(|a| a.len() >= layers);
        let interval = count("full_attention_interval")?.filter(|&n| n > 1);
        let pattern: Vec<Block> = (0..layers)
            .map(|i| {
                let linear = match (by_tensor(i), flags, interval) {
                    (Some(l), _, _) => l,
                    (None, Some(f), _) => matches!(f[i], Value::Bool(true)),
                    (None, None, Some(n)) => (i + 1) % n != 0,
                    _ => true,
                };
                if linear { Block::Linear } else { Block::Full }
            })
            .collect();
        let period = (1..=pattern.len()).find(|p| pattern.len().is_multiple_of(*p) && pattern.iter().enumerate().all(|(i, b)| *b == pattern[i % p])).unwrap_or(pattern.len());
        let pattern = pattern[..period].to_vec();
        let la = crate::spec::LinearAttention {
            kind: crate::spec::LinearKind::GatedDeltaNet,
            key_heads,
            value_heads,
            key_head_dim: state,
            value_head_dim: inner / value_heads,
            conv_kernel,
            v_heads: names.v_heads,
            fused_interleaved: false,
            gate_sigmoid: false,
            numerics: crate::spec::Numerics::Exact,
            act_products: crate::spec::ChunkProduct::gate_safe(),
            quant: None,
        };
        Ok((Some(la), pattern))
    }

    fn mrope(&self, family: &crate::family::Family, arch: &str, rotary: usize) -> Result<Option<crate::spec::Mrope>> {
        let Some(sections) = family.gguf.key_if_declared("rope_sections", arch).and_then(|k| self.metadata.get(&k)).and_then(Value::as_array) else { return Ok(None) };
        let mut it = sections.iter().filter_map(Value::as_u64).map(|v| v as usize);
        let (Some(t), Some(h), Some(w)) = (it.next(), it.next(), it.next()) else { return Ok(None) };
        let section = [t, h, w];
        Ok((section.iter().sum::<usize>() == rotary / 2).then_some(crate::spec::Mrope { section, interleaved: family.gguf.mrope_interleaved }))
    }

    fn rope_scaling(&self, family: &crate::family::Family, head_dim: usize) -> Result<Option<RopeScaling>> {
        let names = &family.gguf;
        let arch = self.architecture()?;
        let kind = self.string(&names.key("rope_scaling_type", arch)?).unwrap_or("");
        let factor = self.number(&names.key("rope_scaling_factor", arch)?);
        if kind.is_empty() || names.unscaled.iter().any(|u| u == kind) {
            return match self.tensor(names.tensor("rope_freqs")?).filter(|_| !self.header_only) {
                Some(t) => Ok(Some(self.banded_scaling(family, t, head_dim)?)),
                None => Ok(None),
            };
        }
        match names.rope_scaling.get(kind) {
            Some(RopeScalingKind::Linear) => Ok(Some(RopeScaling {
                kind: RopeScalingKind::Linear,
                factor: factor.with_context(|| format!("rope scaling type is {kind} but there is no scaling factor"))?,
                low_freq_factor: None,
                high_freq_factor: None,
                original_max_positions: None,
                yarn: None,
                longrope: None,
            })),
            _ => bail!("GGUF rope scaling {kind} is not supported"),
        }
    }

    fn banded_scaling(&self, family: &crate::family::Family, t: &TensorInfo, head_dim: usize) -> Result<RopeScaling> {
        let names = &family.gguf;
        let arch = self.architecture()?;
        let freqs_name = names.tensor("rope_freqs")?;
        ensure!(t.kind == GgmlType::F32 && t.shape == [head_dim / 2], "{freqs_name} has an unexpected shape or type");
        let freqs: Vec<f32> = self.data(t).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes"))).collect();
        let factor = freqs.iter().copied().fold(1.0f32, f32::max) as f64;
        let scaling = RopeScaling {
            kind: RopeScalingKind::Banded,
            factor,
            low_freq_factor: Some(1.0),
            high_freq_factor: Some(4.0),
            original_max_positions: Some(self.number(&names.key("rope_original_context", arch)?).unwrap_or(8192.0)),
            yarn: None,
            longrope: None,
        };
        let theta = self.number(&names.key("rope_freq_base", arch)?).unwrap_or(10000.0);
        let expected = banded_factors(theta, head_dim, &scaling);
        for (i, (a, b)) in freqs.iter().zip(&expected).enumerate() {
            ensure!((*a as f64 - b).abs() <= 1e-5 * b.abs().max(1.0), "{freqs_name}[{i}] is {a} but banded scaling with factor {factor} gives {b}; this rope scaling is not supported");
        }
        Ok(scaling)
    }

    pub fn vocab(&self) -> Result<Vec<&str>> {
        let tokens = self.metadata.get("tokenizer.ggml.tokens").and_then(Value::as_array).context("the GGUF file has no tokenizer.ggml.tokens")?;
        tokens.iter().map(|t| t.as_str().context("a token is not a string")).collect()
    }

    pub fn tokenizer_json(&self) -> Result<String> {
        if let Backing::Pack(pack) = &self.backing {
            return pack.tokenizer_json();
        }
        let model = self.string("tokenizer.ggml.model").unwrap_or("");
        ensure!(model == "gpt2", "GGUF tokenizer model {model:?} is not supported (gpt2 byte-level BPE is)");
        let pre = self.string("tokenizer.ggml.pre").unwrap_or("default");
        let registry = crate::family::active();
        let family = registry.for_gguf(self.architecture()?).context("no family for the GGUF architecture")?;
        let Some(pattern) = family.gguf.pretokenizers.get(pre) else {
            let known: Vec<&str> = family.gguf.pretokenizers.keys().map(String::as_str).collect();
            bail!("GGUF pre-tokenizer {pre:?} is not supported ({} are)", known.join(", "));
        };
        let tokens = self.vocab()?;
        let kinds = self.metadata.get("tokenizer.ggml.token_type").and_then(Value::as_array);
        let merges = self.metadata.get("tokenizer.ggml.merges").and_then(Value::as_array).context("the GGUF file has no tokenizer.ggml.merges")?;
        let merges: Vec<&str> = merges.iter().map(|m| m.as_str().context("a merge is not a string")).collect::<Result<_>>()?;
        let kinds: Vec<u64> = kinds.map(|k| k.iter().map(|v| v.as_u64().unwrap_or(1)).collect()).unwrap_or_default();
        let nfc = matches!(self.metadata.get("tokenizer.ggml.normalizer.nfc"), Some(Value::Bool(true)));
        let patterns: Vec<&str> = pattern.list().iter().map(String::as_str).collect();
        Ok(bpe_tokenizer_json(&tokens, &kinds, &merges, &patterns, nfc))
    }

    fn token(&self, key: &str) -> Option<String> {
        let id = self.count(key)?;
        self.vocab().ok()?.get(id).map(|t| t.to_string())
    }

    pub fn tokenizer_config_json(&self) -> Option<String> {
        let template = match &self.backing {
            Backing::Pack(pack) => pack.chat_template().ok()?,
            _ => self.string("tokenizer.chat_template"),
        }?;
        Some(
            json!({
                "chat_template": template,
                "bos_token": self.token("tokenizer.ggml.bos_token_id"),
                "eos_token": self.token("tokenizer.ggml.eos_token_id"),
            })
            .to_string(),
        )
    }

    pub fn generation_config_json(&self) -> String {
        let mut ids: Vec<u64> = ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"].iter().filter_map(|k| self.metadata.get(*k)?.as_u64()).collect();
        ids.sort_unstable();
        ids.dedup();
        json!({"eos_token_id": ids}).to_string()
    }
}

pub(crate) fn bpe_tokenizer_json(tokens: &[&str], kinds: &[u64], merges: &[&str], patterns: &[&str], nfc: bool) -> String {
    let mut vocab = serde_json::Map::with_capacity(tokens.len());
    let mut added = Vec::new();
    for (id, t) in tokens.iter().enumerate() {
        vocab.insert((*t).to_string(), json!(id));
        let kind = kinds.get(id).copied().unwrap_or(1);
        if kind == 3 || kind == 4 {
            added.push(json!({"id": id, "content": t, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": kind == 3}));
        }
    }
    let mut pretokenizers: Vec<Json> = patterns.iter().map(|p| json!({"type": "Split", "pattern": {"Regex": p}, "behavior": "Isolated", "invert": false})).collect();
    pretokenizers.push(json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}));
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": if nfc { json!({"type": "NFC"}) } else { Json::Null },
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": pretokenizers},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "",
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": merges}
    })
    .to_string()
}

pub fn quant_label_supported(label: &str) -> bool {
    quant_label_supported_on(label, false)
}

pub fn quant_label_supported_on(label: &str, wgpu: bool) -> bool {
    let upper = label.to_uppercase();
    let upper = upper.strip_prefix("UD-").unwrap_or(&upper);
    if wgpu && upper.starts_with("IQ") {
        return false;
    }
    ["Q4_0", "Q5_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "BF16", "F16", "F32"].iter().any(|q| upper.starts_with(q))
}

pub fn banded_factors(theta: f64, head_dim: usize, s: &RopeScaling) -> Vec<f64> {
    let (low, high, orig) = (s.low_freq_factor.unwrap_or(1.0), s.high_freq_factor.unwrap_or(4.0), s.original_max_positions.unwrap_or(8192.0));
    let (low_wavelen, high_wavelen) = (orig / low, orig / high);
    (0..head_dim / 2)
        .map(|i| {
            let freq = 1.0 / theta.powf(2.0 * i as f64 / head_dim as f64);
            let wavelen = 2.0 * std::f64::consts::PI / freq;
            if wavelen < high_wavelen {
                1.0
            } else if wavelen > low_wavelen {
                s.factor
            } else {
                let smooth = (orig / wavelen - low) / (high - low);
                1.0 / ((1.0 - smooth) / s.factor + smooth)
            }
        })
        .collect()
}

fn f16(b: &[u8]) -> f32 {
    crate::weights::f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 { (q[j] & 63, q[j + 4] & 63) } else { ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)) }
}

pub fn dequantize_q4_0(block: &[u8], out: &mut [f32]) {
    let d = f16(block);
    for j in 0..16 {
        let q = block[2 + j];
        out[j] = d * ((q & 0xf) as i32 - 8) as f32;
        out[j + 16] = d * ((q >> 4) as i32 - 8) as f32;
    }
}

pub fn dequantize_q5_0(block: &[u8], out: &mut [f32]) {
    let d = f16(block);
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    for j in 0..16 {
        let q = block[6 + j];
        let lo = ((q & 0xf) as u32 | ((qh >> j) << 4) & 0x10) as i32 - 16;
        let hi = ((q >> 4) as u32 | (qh >> (j + 12)) & 0x10) as i32 - 16;
        out[j] = d * lo as f32;
        out[j + 16] = d * hi as f32;
    }
}

pub fn q4_0_as_q8_0(block: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&block[..2]);
    let mut q = [0u8; 32];
    for j in 0..16 {
        q[j] = (((block[2 + j] & 0xf) as i32 - 8) as i8) as u8;
        q[j + 16] = (((block[2 + j] >> 4) as i32 - 8) as i8) as u8;
    }
    out.extend_from_slice(&q);
}

pub fn q5_0_as_q8_0(block: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&block[..2]);
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let mut q = [0u8; 32];
    for j in 0..16 {
        let lo = ((block[6 + j] & 0xf) as u32 | ((qh >> j) << 4) & 0x10) as i32 - 16;
        let hi = ((block[6 + j] >> 4) as u32 | (qh >> (j + 12)) & 0x10) as i32 - 16;
        q[j] = (lo as i8) as u8;
        q[j + 16] = (hi as i8) as u8;
    }
    out.extend_from_slice(&q);
}

pub fn as_q8_0(kind: GgmlType, data: &[u8]) -> Option<Vec<u8>> {
    let (_, bytes) = kind.block()?;
    let convert: fn(&[u8], &mut Vec<u8>) = match kind {
        GgmlType::Q4_0 => q4_0_as_q8_0,
        GgmlType::Q5_0 => q5_0_as_q8_0,
        _ => return None,
    };
    let mut out = Vec::with_capacity(data.len() / bytes * 34);
    for block in data.chunks_exact(bytes) {
        convert(block, &mut out);
    }
    Some(out)
}

pub fn dequantize_q8_0(block: &[u8], out: &mut [f32]) {
    let d = f16(block);
    for (o, &q) in out.iter_mut().zip(&block[2..34]) {
        *o = d * (q as i8) as f32;
    }
}

pub fn dequantize_q4_k(block: &[u8], out: &mut [f32]) {
    let (d, min) = (f16(block), f16(&block[2..]));
    let scales = &block[4..16];
    let qs = &block[16..144];
    for j in 0..4 {
        let (sc1, m1) = scale_min_k4(2 * j, scales);
        let (sc2, m2) = scale_min_k4(2 * j + 1, scales);
        let (d1, mm1) = (d * sc1 as f32, min * m1 as f32);
        let (d2, mm2) = (d * sc2 as f32, min * m2 as f32);
        let q = &qs[32 * j..32 * j + 32];
        for l in 0..32 {
            out[64 * j + l] = d1 * (q[l] & 0xf) as f32 - mm1;
            out[64 * j + 32 + l] = d2 * (q[l] >> 4) as f32 - mm2;
        }
    }
}

pub fn dequantize_q5_k(block: &[u8], out: &mut [f32]) {
    let (d, min) = (f16(block), f16(&block[2..]));
    let scales = &block[4..16];
    let qh = &block[16..48];
    let ql = &block[48..176];
    for j in 0..4 {
        let (sc1, m1) = scale_min_k4(2 * j, scales);
        let (sc2, m2) = scale_min_k4(2 * j + 1, scales);
        let (d1, mm1) = (d * sc1 as f32, min * m1 as f32);
        let (d2, mm2) = (d * sc2 as f32, min * m2 as f32);
        let (u1, u2) = (1u8 << (2 * j), 2u8 << (2 * j));
        let q = &ql[32 * j..32 * j + 32];
        for l in 0..32 {
            let hi1 = if qh[l] & u1 != 0 { 16 } else { 0 };
            let hi2 = if qh[l] & u2 != 0 { 16 } else { 0 };
            out[64 * j + l] = d1 * ((q[l] & 0xf) + hi1) as f32 - mm1;
            out[64 * j + 32 + l] = d2 * ((q[l] >> 4) + hi2) as f32 - mm2;
        }
    }
}

pub fn dequantize_q6_k(block: &[u8], out: &mut [f32]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let sc = &block[192..208];
    let d = f16(&block[208..]);
    for half in 0..2 {
        let (ql, qh, sc, y) = (&ql[64 * half..], &qh[32 * half..], &sc[8 * half..], &mut out[128 * half..]);
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
            y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

pub const MXFP8_BLOCKS: GgmlType = GgmlType::Other(46);

pub fn is_mxfp8(kind: GgmlType) -> bool {
    kind == MXFP8_BLOCKS || kind == GgmlType::Other(43)
}

pub fn split_blocks(kind: GgmlType, data: &[u8]) -> Result<Option<(crate::dequant::BlockFormat, Vec<u8>, Vec<u8>)>> {
    let (format, head) = match kind {
        GgmlType::Other(39) => (crate::dequant::MXFP4, 1),
        GgmlType::Other(43) => (crate::dequant::MXFP8, 1),
        GgmlType::Other(46) => (crate::dequant::MXFP8, 4),
        _ => return Ok(None),
    };
    let (_, bytes) = kind.stored_block().context("a block type has a block size")?;
    ensure!(data.len().is_multiple_of(bytes), "{} data of {} bytes is not a whole number of {bytes}-byte blocks", kind.name(), data.len());
    let (mut codes, mut scales) = (Vec::with_capacity(data.len()), Vec::with_capacity(data.len() / bytes * head));
    for block in data.chunks_exact(bytes) {
        let (s, body) = block.split_at(head);
        scales.extend_from_slice(s);
        if format.elem == crate::dequant::Elem::E2m1 {
            let nibble = |v: usize| (body[v % 16] >> (4 * (v / 16))) & 0xf;
            codes.extend((0..16).map(|i| nibble(2 * i) | (nibble(2 * i + 1) << 4)));
        } else {
            codes.extend_from_slice(body);
        }
    }
    Ok(Some((format, codes, scales)))
}

pub fn dequantize(kind: GgmlType, data: &[u8], out: &mut [f32]) -> Result<()> {
    if let Some((format, codes, scales)) = split_blocks(kind, data)? {
        let mut values = Vec::with_capacity(out.len());
        format.decode(&codes, &scales, &mut values)?;
        ensure!(values.len() == out.len(), "{} data of {} bytes does not fill {} values", kind.name(), data.len(), out.len());
        out.copy_from_slice(&values);
        return Ok(());
    }
    let (elems, bytes) = kind.block().with_context(|| format!("GGUF tensor type {} is not supported", kind.name()))?;
    ensure!(data.len() / bytes * elems == out.len() && data.len().is_multiple_of(bytes), "{} data of {} bytes does not fill {} values", kind.name(), data.len(), out.len());
    match kind {
        GgmlType::F32 => out.iter_mut().zip(data.chunks_exact(4)).for_each(|(o, b)| *o = f32::from_le_bytes(b.try_into().expect("4 bytes"))),
        GgmlType::F16 => out.iter_mut().zip(data.chunks_exact(2)).for_each(|(o, b)| *o = f16(b)),
        GgmlType::Bf16 => out.iter_mut().zip(data.chunks_exact(2)).for_each(|(o, b)| *o = crate::weights::bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))),
        _ => {
            let f: Box<dyn Fn(&[u8], &mut [f32])> = match kind {
                GgmlType::Q4_0 => Box::new(dequantize_q4_0),
                GgmlType::Q5_0 => Box::new(dequantize_q5_0),
                GgmlType::Q8_0 => Box::new(dequantize_q8_0),
                GgmlType::Q4K => Box::new(dequantize_q4_k),
                GgmlType::Q5K => Box::new(dequantize_q5_k),
                GgmlType::Iq(k) => Box::new(move |b, y| k.dequantize(b, y)),
                _ => Box::new(dequantize_q6_k),
            };
            for (block, y) in data.chunks_exact(bytes).zip(out.chunks_exact_mut(elems)) {
                f(block, y);
            }
        }
    }
    Ok(())
}

pub const DEVICE_SUPERBLOCK: usize = 256;
pub const IQ_HEADER_BYTES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceRow {
    Q4K = 0,
    Q5K = 1,
    Q6K = 2,
    Q8 = 3,
    Bf16 = 4,
    F16 = 5,
    Ext = 7,
}

impl DeviceRow {
    pub fn of(kind: GgmlType) -> Result<DeviceRow> {
        Ok(match kind {
            GgmlType::Q4K => DeviceRow::Q4K,
            GgmlType::Q5K => DeviceRow::Q5K,
            GgmlType::Q6K => DeviceRow::Q6K,
            GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0 => DeviceRow::Q8,
            GgmlType::Bf16 | GgmlType::F32 => DeviceRow::Bf16,
            GgmlType::F16 => DeviceRow::F16,
            GgmlType::Iq(_) => DeviceRow::Ext,
            GgmlType::Other(_) => bail!("GGUF tensor type {} is not supported", kind.name()),
        })
    }

    fn from_code(code: u32) -> DeviceRow {
        match code {
            0 => DeviceRow::Q4K,
            1 => DeviceRow::Q5K,
            2 => DeviceRow::Q6K,
            3 => DeviceRow::Q8,
            4 => DeviceRow::Bf16,
            7 => DeviceRow::Ext,
            _ => DeviceRow::F16,
        }
    }

    pub fn bytes(self) -> usize {
        match self {
            DeviceRow::Q4K => 144,
            DeviceRow::Q5K => 176,
            DeviceRow::Q6K => 224,
            DeviceRow::Q8 => 272,
            DeviceRow::Bf16 | DeviceRow::F16 => 512,
            DeviceRow::Ext => 0,
        }
    }
}

pub struct DeviceRows<'a> {
    pub parts: Vec<std::borrow::Cow<'a, [u8]>>,
    pub rows: Vec<u32>,
    pub cols: usize,
}

impl<'a> DeviceRows<'a> {
    pub fn pack(kind: GgmlType, data: &'a [u8], rows: usize, cols: usize) -> Result<DeviceRows<'a>> {
        let row = DeviceRow::of(kind)?;
        ensure!(cols.is_multiple_of(DEVICE_SUPERBLOCK), "a {} row of {cols} is not a whole number of 256-element blocks", kind.name());
        let src_row = kind.row_bytes(cols)?;
        ensure!(data.len() == src_row * rows, "{} data of {} bytes is not {rows} rows of {cols}", kind.name(), data.len());
        if let GgmlType::Iq(k) = kind {
            let stored = (IQ_HEADER_BYTES + src_row).next_multiple_of(16);
            let mut out = Vec::with_capacity(stored * rows);
            for r in data.chunks_exact(src_row) {
                let at = out.len();
                out.extend_from_slice(&k.device_id().to_le_bytes());
                out.resize(at + IQ_HEADER_BYTES, 0);
                out.extend_from_slice(r);
                out.resize(at + stored, 0);
            }
            ensure!(out.len() / 16 < 1 << 29, "a GGUF matrix of {} bytes is too large for the row table", out.len());
            let table = (0..rows).map(|r| ((r * stored / 16) as u32) << 3 | DeviceRow::Ext as u32).collect();
            return Ok(DeviceRows { parts: vec![std::borrow::Cow::Owned(out)], rows: table, cols });
        }
        if let Some(q8) = as_q8_0(kind, data) {
            let packed = DeviceRows::pack(GgmlType::Q8_0, &q8, rows, cols)?;
            return Ok(DeviceRows { parts: packed.parts.into_iter().map(|p| std::borrow::Cow::Owned(p.into_owned())).collect(), rows: packed.rows, cols });
        }
        let per_row = cols / DEVICE_SUPERBLOCK * row.bytes();
        let part = match kind {
            GgmlType::Q6K => {
                let mut out = Vec::with_capacity(per_row * rows);
                for b in data.chunks_exact(210) {
                    out.extend_from_slice(b);
                    out.extend_from_slice(&[0u8; 14]);
                }
                std::borrow::Cow::Owned(out)
            }
            GgmlType::F32 => std::borrow::Cow::Owned(data.chunks_exact(4).flat_map(|b| crate::weights::f32_to_bf16(f32::from_le_bytes(b.try_into().expect("4 bytes"))).to_le_bytes()).collect()),
            _ => std::borrow::Cow::Borrowed(data),
        };
        let table = (0..rows).map(|r| ((r * per_row / 16) as u32) << 3 | row as u32).collect();
        ensure!(part.len() / 16 < 1 << 29, "a GGUF matrix of {} bytes is too large for the row table", part.len());
        Ok(DeviceRows { parts: vec![part], rows: table, cols })
    }

    pub fn from_bf16(w: &[u16], cols: usize) -> Result<DeviceRows<'static>> {
        ensure!(cols.is_multiple_of(DEVICE_SUPERBLOCK), "a bf16 row of {cols} is not a whole number of 256-element blocks");
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rows = w.len() / cols;
        let per_row = cols / DEVICE_SUPERBLOCK * DeviceRow::Bf16.bytes();
        let table = (0..rows).map(|r| ((r * per_row / 16) as u32) << 3 | DeviceRow::Bf16 as u32).collect();
        Ok(DeviceRows { parts: vec![std::borrow::Cow::Owned(bytes)], rows: table, cols })
    }

    pub fn len_bytes(&self) -> usize {
        self.parts.iter().map(|p| p.len()).sum()
    }

    pub fn packed_len(kind: GgmlType, rows: usize, cols: usize) -> Result<usize> {
        let src_row = kind.row_bytes(cols)?;
        Ok(match kind {
            GgmlType::Iq(_) => rows * (IQ_HEADER_BYTES + src_row).next_multiple_of(16),
            GgmlType::F32 => rows * cols * 2,
            _ => rows * cols / DEVICE_SUPERBLOCK * DeviceRow::of(kind)?.bytes(),
        })
    }

    pub fn data(&self) -> std::borrow::Cow<'_, [u8]> {
        match self.parts.as_slice() {
            [one] => std::borrow::Cow::Borrowed(one),
            parts => std::borrow::Cow::Owned(parts.concat()),
        }
    }

    pub fn slice(&self, from: usize, len: usize) -> &[u8] {
        let mut start = 0;
        for p in &self.parts {
            if from < start + p.len() {
                return &p[from - start..from - start + len];
            }
            start += p.len();
        }
        &[]
    }

    pub fn append(&mut self, other: DeviceRows<'a>) -> Vec<u32> {
        let base = (self.len_bytes() / 16) as u32;
        self.parts.extend(other.parts);
        other.rows.into_iter().map(|e| e + (base << 3)).collect()
    }

    pub fn row_f32(&self, r: usize) -> Vec<f32> {
        let entry = self.rows[r];
        let row = DeviceRow::from_code(entry & 7);
        let start = (entry >> 3) as usize * 16;
        let blocks = self.cols / DEVICE_SUPERBLOCK;
        if row == DeviceRow::Ext {
            let id = u32::from_le_bytes(self.slice(start, 4).try_into().expect("4 bytes"));
            let k = Iq::from_device_id(id).expect("known i-quant id");
            let (elems, bytes) = k.block();
            let body = self.slice(start + IQ_HEADER_BYTES, self.cols / elems * bytes);
            let mut out = vec![0f32; self.cols];
            for (b, y) in body.chunks_exact(bytes).zip(out.chunks_exact_mut(elems)) {
                k.dequantize(b, y);
            }
            return out;
        }
        let mut out = vec![0f32; self.cols];
        for (b, y) in out.chunks_exact_mut(DEVICE_SUPERBLOCK).enumerate().take(blocks) {
            let sb = self.slice(start + b * row.bytes(), row.bytes());
            match row {
                DeviceRow::Q4K => dequantize_q4_k(sb, y),
                DeviceRow::Q5K => dequantize_q5_k(sb, y),
                DeviceRow::Q6K => dequantize_q6_k(&sb[..210], y),
                DeviceRow::Q8 => sb.chunks_exact(34).zip(y.chunks_exact_mut(32)).for_each(|(q, o)| dequantize_q8_0(q, o)),
                DeviceRow::Bf16 => y.iter_mut().zip(sb.chunks_exact(2)).for_each(|(o, h)| *o = crate::weights::bf16_to_f32(u16::from_le_bytes([h[0], h[1]]))),
                DeviceRow::F16 => y.iter_mut().zip(sb.chunks_exact(2)).for_each(|(o, h)| *o = f16(h)),
                DeviceRow::Ext => unreachable!(),
            }
        }
        out
    }
}

pub fn q8_0_split(data: &[u8]) -> (Vec<i8>, Vec<f32>) {
    let blocks = data.len() / 34;
    let mut values = Vec::with_capacity(blocks * 32);
    let mut scales = Vec::with_capacity(blocks);
    for b in data.chunks_exact(34) {
        scales.push(f16(b));
        values.extend(b[2..].iter().map(|&q| q as i8));
    }
    (values, scales)
}

pub mod writer {
    use super::DEFAULT_ALIGNMENT;

    pub enum Kv<'a> {
        U8(u8),
        I8(i8),
        U16(u16),
        I16(i16),
        U32(u32),
        I32(i32),
        F32(f32),
        Bool(bool),
        Str(&'a str),
        U64(u64),
        I64(i64),
        F64(f64),
        Strs(&'a [&'a str]),
        U32s(&'a [u32]),
    }

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    fn put_kv(out: &mut Vec<u8>, kv: &Kv) {
        match kv {
            Kv::U8(v) => {
                out.extend(0u32.to_le_bytes());
                out.push(*v);
            }
            Kv::I8(v) => {
                out.extend(1u32.to_le_bytes());
                out.push(*v as u8);
            }
            Kv::U16(v) => {
                out.extend(2u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Kv::I16(v) => {
                out.extend(3u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Kv::U32(v) => {
                out.extend(4u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Kv::I32(v) => {
                out.extend(5u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Kv::F32(v) => {
                out.extend(6u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Kv::Bool(v) => {
                out.extend(7u32.to_le_bytes());
                out.push(*v as u8);
            }
            Kv::Str(s) => {
                out.extend(8u32.to_le_bytes());
                put_str(out, s);
            }
            Kv::U64(v) => {
                out.extend(10u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Kv::I64(v) => {
                out.extend(11u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Kv::F64(v) => {
                out.extend(12u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Kv::Strs(list) => {
                out.extend(9u32.to_le_bytes());
                out.extend(8u32.to_le_bytes());
                out.extend((list.len() as u64).to_le_bytes());
                list.iter().for_each(|s| put_str(out, s));
            }
            Kv::U32s(list) => {
                out.extend(9u32.to_le_bytes());
                out.extend(4u32.to_le_bytes());
                out.extend((list.len() as u64).to_le_bytes());
                list.iter().for_each(|v| out.extend(v.to_le_bytes()));
            }
        }
    }

    pub fn build(version: u32, kvs: &[(&str, Kv)], tensors: &[(&str, &[u64], u32, &[u8])]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(version.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend((kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            put_str(&mut out, k);
            put_kv(&mut out, v);
        }
        let alignment = kvs
            .iter()
            .find_map(|(k, v)| match (*k, v) {
                ("general.alignment", Kv::U32(a)) => Some(*a as usize),
                _ => None,
            })
            .unwrap_or(DEFAULT_ALIGNMENT);
        let mut offset = 0usize;
        let mut placed = Vec::new();
        for (name, dims, ty, data) in tensors {
            put_str(&mut out, name);
            out.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| out.extend(d.to_le_bytes()));
            out.extend(ty.to_le_bytes());
            out.extend((offset as u64).to_le_bytes());
            placed.push(offset);
            offset = (offset + data.len()).next_multiple_of(alignment);
        }
        out.resize(out.len().next_multiple_of(alignment), 0);
        let base = out.len();
        for ((_, _, _, data), at) in tensors.iter().zip(placed) {
            out.resize(base + at, 0);
            out.extend(*data);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::writer::*;
    use super::*;

    #[test]
    fn every_metadata_type_and_array_round_trips() {
        let bytes = build(
            3,
            &[
                ("a.u8", Kv::U8(200)),
                ("a.i8", Kv::I8(-5)),
                ("a.u16", Kv::U16(60000)),
                ("a.i16", Kv::I16(-300)),
                ("a.u32", Kv::U32(4_000_000_000)),
                ("a.i32", Kv::I32(-7)),
                ("a.f32", Kv::F32(1.5)),
                ("a.bool", Kv::Bool(true)),
                ("a.str", Kv::Str("héllo")),
                ("a.u64", Kv::U64(1 << 40)),
                ("a.i64", Kv::I64(-(1 << 40))),
                ("a.f64", Kv::F64(0.25)),
                ("a.strs", Kv::Strs(&["x", "", "yz"])),
                ("a.u32s", Kv::U32s(&[1, 2, 3])),
            ],
            &[],
        );
        let g = Gguf::from_bytes(bytes).unwrap();
        let m = &g.metadata;
        assert_eq!(m["a.u8"], Value::U8(200));
        assert_eq!(m["a.i8"], Value::I8(-5));
        assert_eq!(m["a.u16"], Value::U16(60000));
        assert_eq!(m["a.i16"], Value::I16(-300));
        assert_eq!(m["a.u32"], Value::U32(4_000_000_000));
        assert_eq!(m["a.i32"], Value::I32(-7));
        assert_eq!(m["a.f32"], Value::F32(1.5));
        assert_eq!(m["a.bool"], Value::Bool(true));
        assert_eq!(m["a.str"], Value::Str("héllo".into()));
        assert_eq!(m["a.u64"], Value::U64(1 << 40));
        assert_eq!(m["a.i64"], Value::I64(-(1 << 40)));
        assert_eq!(m["a.f64"], Value::F64(0.25));
        assert_eq!(m["a.strs"], Value::Array(vec![Value::Str("x".into()), Value::Str("".into()), Value::Str("yz".into())]));
        assert_eq!(m["a.u32s"].as_array().unwrap().len(), 3);
        assert_eq!(g.version, 3);
        assert_eq!(g.alignment, 32);
    }

    #[test]
    fn tensor_data_starts_on_the_alignment_and_shapes_are_rows_first() {
        let a: Vec<u8> = (0..24).flat_map(|v| (v as f32).to_le_bytes()).collect();
        let b: Vec<u8> = (0..8).flat_map(|v| (100.0 + v as f32).to_le_bytes()).collect();
        for alignment in [32u32, 64] {
            let bytes = build(3, &[("general.alignment", Kv::U32(alignment))], &[("a", &[6, 4], 0, &a), ("b", &[8], 0, &b)]);
            let g = Gguf::from_bytes(bytes).unwrap();
            assert_eq!(g.alignment, alignment as usize);
            let (ta, tb) = (g.tensor("a").unwrap(), g.tensor("b").unwrap());
            assert_eq!((ta.shape.clone(), ta.rows(), ta.cols()), (vec![4, 6], 4, 6));
            assert_eq!(tb.shape, vec![8]);
            assert_eq!(g.data(ta), a.as_slice());
            assert_eq!(g.data(tb), b.as_slice());
            assert_eq!(tb.offset % alignment as usize, 0);
        }
    }

    #[test]
    fn a_bad_magic_a_bad_version_and_a_truncated_file_are_refused() {
        let good = build(3, &[("a.u8", Kv::U8(1))], &[]);
        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        let e = Gguf::from_bytes(bad_magic).err().unwrap().to_string();
        assert!(e.contains("bad magic"), "{e}");
        for v in [1u32, 4, 0] {
            let e = Gguf::from_bytes(build(v, &[], &[])).err().unwrap().to_string();
            assert!(e.contains(&format!("GGUF version {v} is not supported")), "{e}");
        }
        let e = Gguf::from_bytes(good[..20].to_vec()).err().unwrap().to_string();
        assert!(e.contains("ends early"), "{e}");
        let data = [0u8; 16];
        let mut short = build(3, &[], &[("t", &[4], 0, &data)]);
        short.truncate(short.len() - 4);
        let e = Gguf::from_bytes(short).err().unwrap().to_string();
        assert!(e.contains("outside the file"), "{e}");
    }

    #[test]
    fn an_unknown_tensor_type_parses_and_is_named_when_used() {
        let g = Gguf::from_bytes(build(3, &[], &[("t", &[256], 10, &[0u8; 84])])).unwrap();
        let t = g.tensor("t").unwrap();
        assert_eq!(t.kind.name(), "Q2_K");
        let e = dequantize(t.kind, g.data(t), &mut [0.0; 256]).err().unwrap().to_string();
        assert!(e.contains("Q2_K is not supported"), "{e}");
    }

    #[test]
    fn an_unsupported_architecture_is_named() {
        let g = Gguf::from_bytes(build(3, &[("general.architecture", Kv::Str("gemma3"))], &[])).unwrap();
        let e = g.spec().err().unwrap().to_string();
        assert!(e.contains("architecture gemma3 is not supported"), "{e}");
    }

    fn tiny_qwen3() -> Vec<u8> {
        let norm = [0u8; 4 * 8];
        let embd = vec![0u8; 4 * 8 * 16];
        build(
            3,
            &[
                ("general.architecture", Kv::Str("qwen3")),
                ("general.name", Kv::Str("Tiny Q")),
                ("qwen3.block_count", Kv::U32(2)),
                ("qwen3.embedding_length", Kv::U32(8)),
                ("qwen3.feed_forward_length", Kv::U32(16)),
                ("qwen3.attention.head_count", Kv::U32(4)),
                ("qwen3.attention.head_count_kv", Kv::U32(2)),
                ("qwen3.attention.key_length", Kv::U32(4)),
                ("qwen3.attention.value_length", Kv::U32(4)),
                ("qwen3.attention.layer_norm_rms_epsilon", Kv::F32(1e-6)),
                ("qwen3.rope.freq_base", Kv::F32(1000000.0)),
            ],
            &[("token_embd.weight", &[8, 16], 0, &embd), ("blk.0.attn_q_norm.weight", &[4], 0, &norm[..16])],
        )
    }

    #[test]
    fn metadata_becomes_a_spec() {
        let g = Gguf::from_bytes(tiny_qwen3()).unwrap();
        let s = g.spec().unwrap();
        assert_eq!(s.name, "tiny-q");
        assert_eq!((s.dims.hidden, s.dims.intermediate, s.dims.vocab, s.dims.tie_embeddings), (8, 16, 16, true));
        assert_eq!((s.layers.count, s.attention.heads, s.attention.kv_heads, s.attention.head_dim), (2, 4, 2, 4));
        assert!(s.attention.qk_norm && !s.attention.qkv_bias);
        assert_eq!((s.rope.theta, s.norm.eps as f32, s.quant), (Some(1000000.0), 1e-6, Quant::Bf16));
        assert!(s.rope.scaling.is_none() && s.attention.rotary_dim.is_none());
    }

    #[test]
    fn the_llama3_scale_factors_match_the_converter_for_llama_3_2_1b() {
        let s = RopeScaling { kind: RopeScalingKind::Banded, factor: 32.0, low_freq_factor: Some(1.0), high_freq_factor: Some(4.0), original_max_positions: Some(8192.0), yarn: None, longrope: None };
        let f = banded_factors(500000.0, 64, &s);
        assert_eq!(f.len(), 32);
        assert_eq!(f[0], 1.0);
        assert_eq!(f[31], 32.0);
        assert!(f.windows(2).all(|w| w[0] <= w[1]));
    }
}
