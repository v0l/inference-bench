use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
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

enum Source<'a> {
    Bytes(&'a [u8]),
    Stream(Box<dyn Read + 'a>),
}

struct Cursor<'a> {
    source: Source<'a>,
    pos: usize,
    buf: Vec<u8>,
    done: bool,
}

impl<'a> Cursor<'a> {
    fn bytes(data: &'a [u8]) -> Self {
        Self { source: Source::Bytes(data), pos: 0, buf: Vec::new(), done: false }
    }
    fn stream(reader: Box<dyn Read + 'a>) -> Self {
        Self { source: Source::Stream(reader), pos: 0, buf: Vec::new(), done: false }
    }
    fn fill(&mut self, n: usize) -> Result<()> {
        if self.buf.len() >= n || self.done {
            return Ok(());
        }
        match &mut self.source {
            Source::Bytes(data) => {
                ensure!(self.pos + n <= data.len(), "the pack is truncated");
                self.buf.extend_from_slice(&data[self.pos..self.pos + n]);
            }
            Source::Stream(reader) => {
                let mut chunk = [0u8; 64 * 1024];
                while self.buf.len() < n && !self.done {
                    match reader.read(&mut chunk) {
                        Ok(0) => self.done = true,
                        Ok(read) => self.buf.extend_from_slice(&chunk[..read]),
                        Err(e) => return Err(e).context("the pack cannot be read"),
                    }
                }
            }
        }
        Ok(())
    }
    fn take(&mut self, n: usize) -> Result<Vec<u8>> {
        self.fill(n)?;
        ensure!(self.buf.len() >= n, "the pack is truncated");
        self.pos += n;
        Ok(self.buf.drain(..n).collect())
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
        String::from_utf8(self.take(n)?).context("the pack holds a bad utf-8 string")
    }
    fn align4(&mut self) -> Result<()> {
        let pad = (4 - self.pos % 4) % 4;
        if pad > 0 {
            self.take(pad)?;
        }
        Ok(())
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

fn header(r: &mut Cursor) -> Result<serde_json::Value> {
    let magic = r.take(4)?;
    ensure!(magic == b"TZF3" || magic == b"TZF4" || magic == b"TZF5" || magic == b"TZF6" || magic == b"TZF7", "not a TinyASR pack (magic {:?})", String::from_utf8_lossy(&magic));
    let mut runtime_config = serde_json::Map::new();
    for _ in 0..r.u32()? {
        runtime_config.insert(r.string()?, serde_json::json!(r.i32()?));
    }
    let mut text_config = serde_json::Map::new();
    for _ in 0..r.u32()? {
        text_config.insert(r.string()?, serde_json::json!(r.string()?));
    }
    let mut config = serde_json::Map::new();
    config.insert("format".into(), serde_json::json!("TZF3"));
    config.insert("architecture".into(), serde_json::json!("zipformer"));
    config.insert("runtime_config".into(), serde_json::Value::Object(runtime_config));
    config.insert("text_config".into(), serde_json::Value::Object(text_config));
    Ok(serde_json::Value::Object(config))
}

pub fn parse(bytes: &[u8]) -> Result<Pack> {
    let mut r = Cursor::bytes(bytes);
    let config = header(&mut r)?;
    let mut tensors = Vec::new();
    for _ in 0..r.u32()? {
        let name = r.string()?;
        let integer = r.u8()? == 1;
        let nd = r.u8()? as usize;
        let dims = (0..nd).map(|_| r.u32()).collect::<Result<Vec<_>>>()?;
        let n: usize = dims.iter().product();
        ensure!(n > 0, "the pack holds an empty tensor {name}");
        if !integer {
            r.align4()?;
            let raw = r.take(n * 4)?;
            let values = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            tensors.push((name, dims, values));
            continue;
        }
        let (bits, group, scale_type) = (r.u8()?, r.u32()?, r.u8()?);
        ensure!(bits == 4 || bits == 8, "the pack holds {bits}-bit weights in {name}");
        ensure!(group > 0 && !dims.is_empty(), "the pack holds a bad quant header in {name}");
        r.align4()?;
        let rows = dims[0];
        let row = (n / rows).div_ceil(group) * group;
        let total = rows * row;
        let raw_len = if bits == 8 { total } else { total.div_ceil(2) };
        let raw = r.take(raw_len)?;
        r.align4()?;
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
    Ok(Pack { config, pieces, tensors })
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
    let file = std::fs::File::open(path).with_context(|| format!("{}: {}", path.display(), "the pack cannot be read"))?;
    let reader: Box<dyn Read> = if path.extension().is_some_and(|e| e == "gz") {
        Box::new(GzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut r = Cursor::stream(reader);
    header(&mut r)
}

pub fn stem(pack: &Path) -> &str {
    let name = pack.file_name().and_then(|n| n.to_str()).unwrap_or("pack");
    name.strip_suffix(".tzf.gz").or_else(|| name.strip_suffix(".tzf")).unwrap_or(name)
}

fn cache_root() -> PathBuf {
    crate::jit::default_cache_dir().join("transducer-packs")
}

fn pack_cache_key(pack: &Path) -> Result<(u64, String)> {
    let meta = std::fs::metadata(pack).with_context(|| format!("{}: {}", pack.display(), "the pack cannot be read"))?;
    let mut hasher = Sha256::new();
    let mut file = std::fs::File::open(pack).with_context(|| format!("{}: {}", pack.display(), "the pack cannot be read"))?;
    let mut chunk = [0u8; 64 * 1024];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => hasher.update(&chunk[..read]),
            Err(e) => return Err(e).context("the pack cannot be read"),
        }
    }
    Ok((meta.len(), format!("{:x}", hasher.finalize())))
}

fn pack_dir(pack: &Path) -> Result<PathBuf> {
    let (size, digest) = pack_cache_key(pack)?;
    Ok(cache_root().join(format!("{}-{}-{digest}", stem(pack), size)))
}

pub fn materialize(pack: &Path) -> Result<PathBuf> {
    let (size, digest) = pack_cache_key(pack)?;
    let dir = pack_dir(pack)?;
    let marker = dir.join(".pack-source");
    let current = dir.join("model.safetensors").is_file() && dir.join("config.json").is_file() && dir.join("tokens.json").is_file() && marker.is_file() && std::fs::read_to_string(&marker).is_ok_and(|stored| stored.trim() == format!("{}:{}", size, digest));
    if !current {
        let loaded = load(pack)?;
        let mut views: Vec<(&str, TensorView)> = loaded
            .tensors
            .iter()
            .map(|(name, shape, values)| TensorView::new(Dtype::F32, shape.clone(), bytemuck_bytes(values)).map(|v| (name.as_str(), v)).context("the pack holds a tensor that does not fit its shape"))
            .collect::<Result<_>>()?;
        views.sort_by_key(|(name, _)| *name);
        ensure!(!views.is_empty(), "the pack held no tensors");
        std::fs::create_dir_all(&dir).with_context(|| dir.display().to_string())?;
        let tmp = dir.with_file_name(format!(".{}-tmp-{}-{}", dir.file_name().unwrap_or_default().to_string_lossy(), std::process::id(), TEMP_ID.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&tmp).with_context(|| tmp.display().to_string())?;
        safetensors::serialize_to_file(views, None, &tmp.join("model.safetensors")).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        std::fs::write(tmp.join("config.json"), serde_json::to_string_pretty(&loaded.config).unwrap()).with_context(|| tmp.join("config.json").display().to_string())?;
        std::fs::write(tmp.join("tokens.json"), serde_json::to_string(&loaded.pieces).unwrap()).with_context(|| tmp.join("tokens.json").display().to_string())?;
        std::fs::write(tmp.join(".pack-source"), format!("{}:{}", size, digest)).with_context(|| tmp.join(".pack-source").display().to_string())?;
        let old = dir.with_file_name(format!(".{}-old-{}-{}", dir.file_name().unwrap_or_default().to_string_lossy(), std::process::id(), TEMP_ID.fetch_add(1, Ordering::Relaxed)));
        let had_old = dir.exists();
        if had_old {
            std::fs::rename(&dir, &old).with_context(|| dir.display().to_string())?;
        }
        match std::fs::rename(&tmp, &dir) {
            Ok(()) => {
                if had_old {
                    let _ = std::fs::remove_dir_all(&old);
                }
            }
            Err(e) => {
                if had_old {
                    let _ = std::fs::rename(&old, &dir);
                }
                let _ = std::fs::remove_dir_all(&tmp);
                return Err(e).with_context(|| dir.display().to_string());
            }
        }
    }
    Ok(dir)
}

static TEMP_ID: AtomicU64 = AtomicU64::new(0);

pub fn pack_for(_dir: &Path) -> Option<PathBuf> {
    None
}
