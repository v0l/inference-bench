use serde_json::Value;
use specrt::basalt::Pack;
use std::io::Read;
use std::path::{Path, PathBuf};

pub const PACKS: [&str; 2] = ["tiny-deepseek-v41", "tiny-deepseek-v41-stq"];

pub fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../specrt/tests/fixtures/basalt")
}

pub fn manifest() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join("manifest.json")).unwrap()).unwrap()
}

pub struct Unpacked(PathBuf);

impl Unpacked {
    pub fn new(test: &str, pack: &str) -> Unpacked {
        let dir = std::env::temp_dir().join(format!("basalt-{test}-{pack}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in manifest()[pack]["files"].as_array().unwrap() {
            let name = f.as_str().unwrap();
            let packed = std::fs::File::open(fixtures().join(format!("{name}.gz"))).unwrap();
            let mut bytes = Vec::new();
            flate2::read::GzDecoder::new(packed).read_to_end(&mut bytes).unwrap();
            std::fs::write(dir.join(name), bytes).unwrap();
        }
        Unpacked(dir)
    }

    pub fn file(&self, pack: &str, part: usize) -> PathBuf {
        self.0.join(manifest()[pack]["files"][part].as_str().unwrap())
    }
}

impl Drop for Unpacked {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub const TABLE: &str = "per_layer_token_embd.weight";

pub fn with_engram_table(dir: &Unpacked, pack: &str, variant: &str) -> PathBuf {
    let path = dir.file(pack, 0);
    if variant == "f8" {
        return path;
    }
    let want = manifest()["engram"][variant].clone();
    let mut data = Vec::new();
    let packed = std::fs::File::open(fixtures().join(format!("engram-{variant}.bin.gz"))).unwrap();
    flate2::read::GzDecoder::new(packed).read_to_end(&mut data).unwrap();
    let opened = Pack::open(&path).unwrap();
    let table = opened.tensor(TABLE).unwrap().clone();
    let section = |name: &str| {
        let s = opened.sections().iter().find(|s| s.name == name).unwrap();
        (s.part, s.offset as usize..(s.offset + s.bytes) as usize)
    };
    let ((table_part, from), (meta_part, meta)) = (section("engram"), section("meta"));
    drop(opened);
    let target = dir.file(pack, table_part);
    let mut bytes = std::fs::read(&target).unwrap();
    bytes[from.start + table.offset as usize..][..data.len()].copy_from_slice(&data);
    std::fs::write(&target, bytes).unwrap();
    let described = dir.file(pack, meta_part);
    let mut bytes = std::fs::read(&described).unwrap();
    let text = std::str::from_utf8(&bytes[meta.clone()]).unwrap().to_string();
    let key = format!("\"{TABLE}\":");
    let at = text.find(&key).expect("the table's entry");
    let end = at + text[at..].find('}').unwrap() + 1;
    let entry = &text[at..end];
    let set = |entry: &str, field: &str, from: u64, to: u64| {
        let name = format!("\"{field}\":");
        let after = entry.find(&name).unwrap() + name.len();
        let digits = after + entry[after..].find(|c: char| c.is_ascii_digit()).unwrap();
        assert!(entry[digits..].starts_with(&from.to_string()), "{field} of {entry}");
        format!("{}{to}{}", &entry[..digits], &entry[digits + from.to_string().len()..])
    };
    let new = set(&set(entry, "type_id", 43, want["type_id"].as_u64().unwrap()), "bytes", table.bytes, data.len() as u64);
    assert!(new != entry && new.len() == entry.len(), "{entry} -> {new}");
    bytes[meta.start + at..meta.start + end].copy_from_slice(new.as_bytes());
    std::fs::write(&described, bytes).unwrap();
    path
}

pub fn open(test: &str, pack: &str) -> (Unpacked, Pack) {
    let dir = Unpacked::new(test, pack);
    let opened = Pack::open(&dir.file(pack, 0)).unwrap();
    (dir, opened)
}
