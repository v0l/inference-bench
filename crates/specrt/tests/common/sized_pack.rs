use serde_json::Value;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const HEADER_BYTES: usize = 64 << 10;

pub struct SizedPack {
    dir: PathBuf,
    pub file: PathBuf,
    pub sizes: Value,
}

impl SizedPack {
    pub fn new(test: &str) -> SizedPack {
        let packed = std::fs::File::open(Path::new(env!("CARGO_MANIFEST_DIR")).join("../specrt/tests/fixtures/basalt/v41-stq-sizes.json.gz")).unwrap();
        let mut text = String::new();
        flate2::read::GzDecoder::new(packed).read_to_string(&mut text).unwrap();
        let sizes: Value = serde_json::from_str(&text).unwrap();
        let dir = std::env::temp_dir().join(format!("sized-pack-{test}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("DeepSeek-V4.1-Flash-STQ.basalt");
        write(&file, &sizes);
        SizedPack { dir, file, sizes }
    }

    pub fn section(&self, name: &str) -> u64 {
        self.sizes["sections"].as_array().unwrap().iter().find(|s| s[0] == name).unwrap()[2].as_u64().unwrap()
    }
}

impl Drop for SizedPack {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn drafter_header() -> Vec<u8> {
    let text = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
    let mut out = [&b"GGUF"[..], &3u32.to_le_bytes(), &1u64.to_le_bytes(), &2u64.to_le_bytes()].concat();
    out.extend([text("general.architecture"), 8u32.to_le_bytes().to_vec(), text("dflash")].concat());
    out.extend([text("dflash.block_count"), 4u32.to_le_bytes().to_vec(), 3u32.to_le_bytes().to_vec()].concat());
    out.extend([text("blk.0.ffn_gate_exps.weight"), 3u32.to_le_bytes().to_vec()].concat());
    out.extend([5120u64, 2304, 128].iter().flat_map(|d| d.to_le_bytes()));
    out.extend([&39u32.to_le_bytes()[..], &0u64.to_le_bytes()].concat());
    out
}

fn write(path: &Path, sizes: &Value) {
    let drafter = drafter_header();
    let sections = sizes["sections"].as_array().unwrap();
    let meta = serde_json::to_vec(&sizes["meta"]).unwrap();
    let layout = sizes["layout"].as_str().unwrap().as_bytes();
    let mut header = vec![0u8; HEADER_BYTES];
    header[..8].copy_from_slice(b"BASALTMF");
    header[8..12].copy_from_slice(&2u32.to_le_bytes());
    header[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    header[16..24].copy_from_slice(&sizes["file_bytes"].as_u64().unwrap().to_le_bytes());
    let mut file = std::fs::File::create(path).unwrap();
    file.set_len(sizes["file_bytes"].as_u64().unwrap()).unwrap();
    for (i, s) in sections.iter().enumerate() {
        let (name, offset) = (s[0].as_str().unwrap(), s[1].as_u64().unwrap());
        let content: &[u8] = match name {
            "meta" => &meta,
            "experts.layout" => layout,
            "dspark/gguf" => &drafter,
            _ => &[],
        };
        let bytes = if content.is_empty() || name == "dspark/gguf" { s[2].as_u64().unwrap() } else { content.len() as u64 };
        let entry = &mut header[64 + i * 128..][..128];
        entry[..name.len()].copy_from_slice(name.as_bytes());
        entry[64..72].copy_from_slice(&offset.to_le_bytes());
        entry[72..80].copy_from_slice(&bytes.to_le_bytes());
        file.seek(SeekFrom::Start(offset)).unwrap();
        file.write_all(content).unwrap();
    }
    file.seek(SeekFrom::Start(0)).unwrap();
    file.write_all(&header).unwrap();
}
