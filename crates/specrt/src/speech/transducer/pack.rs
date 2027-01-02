use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use std::io::Read;
use std::path::{Path, PathBuf};

pub struct Pack {
    pub config: serde_json::Value,
    pub pieces: Vec<String>,
    pub tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
}

fn bytemuck_bytes(values: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) }
}

fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut e = 113;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (s << 31) | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xff << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).with_context(|| "the pack is truncated")?;
        ensure!(end <= self.data.len(), "the pack is truncated");
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<usize> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]) as usize)
    }
    fn u32(&mut self) -> Result<usize> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u16()?;
        String::from_utf8(self.take(n)?.to_vec()).context("the pack holds a bad utf-8 string")
    }
    fn align4(&mut self) {
        self.pos += (4 - self.pos % 4) % 4;
    }
}

fn decode_int(raw: &[u8], scales: &[f32], bits: u8, group: usize, row: usize, dims: &[usize]) -> Result<Vec<f32>> {
    let rows = dims[0];
    let cols: usize = dims[1..].iter().product();
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let i = r * row + c;
            let code = if bits == 8 {
                raw[i] as i8
            } else {
                let b = raw[i / 2];
                let nibble = if i % 2 == 0 { b & 15 } else { b >> 4 };
                nibble as i8 - 8
            };
            out.push(f32::from(code) * scales[r * (row / group) + c / group]);
        }
    }
    Ok(out)
}

pub fn parse(bytes: &[u8]) -> Result<Pack> {
    let mut r = Cursor { data: bytes, pos: 0 };
    let magic = r.take(4)?;
    ensure!(magic == b"TZF3" || magic == b"TZF4" || magic == b"TZF5" || magic == b"TZF6" || magic == b"TZF7", "not a TinyASR pack (magic {:?})", String::from_utf8_lossy(magic));
    let mut runtime_config = serde_json::Map::new();
    for _ in 0..r.u32()? {
        runtime_config.insert(r.string()?, serde_json::json!(r.i32()?));
    }
    let mut text_config = serde_json::Map::new();
    for _ in 0..r.u32()? {
        text_config.insert(r.string()?, serde_json::json!(r.string()?));
    }
    let mut tensors = Vec::new();
    for _ in 0..r.u32()? {
        let name = r.string()?;
        let integer = r.u8()? == 1;
        let nd = r.u8()? as usize;
        let dims = (0..nd).map(|_| r.u32()).collect::<Result<Vec<_>>>()?;
        let n: usize = dims.iter().product();
        ensure!(n > 0, "the pack holds an empty tensor {name}");
        if !integer {
            r.align4();
            let raw = r.take(n * 4)?;
            let values = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            tensors.push((name, dims, values));
            continue;
        }
        let (bits, group, scale_type) = (r.u8()?, r.u32()?, r.u8()?);
        ensure!(bits == 4 || bits == 8, "the pack holds {bits}-bit weights in {name}");
        ensure!(group > 0 && !dims.is_empty(), "the pack holds a bad quant header in {name}");
        r.align4();
        let rows = dims[0];
        let row = (n / rows).div_ceil(group) * group;
        let total = rows * row;
        let raw_len = if bits == 8 { total } else { total.div_ceil(2) };
        let raw = r.take(raw_len)?.to_vec();
        r.align4();
        let scale_count = total / group;
        let scale_raw = r.take(scale_count * if scale_type == 1 { 2 } else { 4 })?;
        let scales: Vec<f32> = if scale_type == 1 {
            scale_raw.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect()
        } else {
            scale_raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
        };
        let decoded = decode_int(&raw, &scales, bits, group, row, &dims)?;
        tensors.push((name, dims, decoded));
    }
    let mut pieces = Vec::new();
    for _ in 0..r.u32()? {
        pieces.push(r.string()?);
    }
    ensure!(r.pos == bytes.len(), "the pack has {} trailing bytes", bytes.len() - r.pos);
    let mut config = serde_json::Map::new();
    config.insert("format".into(), serde_json::json!("TZF3"));
    config.insert("architecture".into(), serde_json::json!("zipformer"));
    config.insert("runtime_config".into(), serde_json::Value::Object(runtime_config));
    config.insert("text_config".into(), serde_json::Value::Object(text_config));
    Ok(Pack { config: serde_json::Value::Object(config), pieces, tensors })
}

pub fn is_pack(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    name.ends_with(".tzf") || name.ends_with(".tzf.gz")
}

fn plain(bytes: &[u8]) -> Result<Vec<u8>> {
    if bytes.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::new();
        GzDecoder::new(bytes).read_to_end(&mut out).context("the pack is not a valid gzip file")?;
        Ok(out)
    } else {
        Ok(bytes.to_vec())
    }
}

pub fn load(path: &Path) -> Result<Pack> {
    let raw = std::fs::read(path).with_context(|| format!("{}: {}", path.display(), "the pack cannot be read"))?;
    parse(&plain(&raw)?)
}

pub fn config_of(path: &Path) -> Result<serde_json::Value> {
    Ok(load(path)?.config)
}

pub fn pack_dir(pack: &Path) -> PathBuf {
    let name = pack.file_name().and_then(|n| n.to_str()).unwrap_or("pack");
    let stem = name.strip_suffix(".tzf.gz").or_else(|| name.strip_suffix(".tzf")).unwrap_or(name);
    pack.with_file_name(format!("{stem}-pack"))
}

pub fn materialize(pack: &Path) -> Result<PathBuf> {
    let loaded = load(pack)?;
    let dir = pack_dir(pack);
    let marker = dir.join(".pack-source");
    let source_ok = marker.is_file() && std::fs::read(&marker).is_ok_and(|b| b == std::fs::read(pack).unwrap_or_default());
    if !source_ok || !dir.join("model.safetensors").is_file() || !dir.join("config.json").is_file() || !dir.join("tokens.json").is_file() {
        std::fs::create_dir_all(&dir).with_context(|| dir.display().to_string())?;
        let mut views: Vec<(&str, TensorView)> = loaded
            .tensors
            .iter()
            .map(|(name, shape, values)| TensorView::new(Dtype::F32, shape.clone(), bytemuck_bytes(values)).map(|v| (name.as_str(), v)).context("the pack holds a tensor that does not fit its shape"))
            .collect::<Result<_>>()?;
        views.sort_by_key(|(name, _)| *name);
        ensure!(!views.is_empty(), "the pack held no tensors");
        safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&loaded.config).unwrap()).with_context(|| dir.join("config.json").display().to_string())?;
        std::fs::write(dir.join("tokens.json"), serde_json::to_string(&loaded.pieces).unwrap()).with_context(|| dir.join("tokens.json").display().to_string())?;
        std::fs::write(&marker, std::fs::read(pack)?).with_context(|| marker.display().to_string())?;
    }
    Ok(dir)
}

pub fn pack_for(dir: &Path) -> Option<PathBuf> {
    let parent = dir.parent()?;
    let stem = dir.file_name()?.to_str()?.strip_suffix("-pack")?;
    [format!("{stem}.tzf.gz"), format!("{stem}.tzf")].into_iter().map(|n| parent.join(n)).find(|p| p.is_file())
}
