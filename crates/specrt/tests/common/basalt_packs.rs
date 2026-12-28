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

pub fn open(test: &str, pack: &str) -> (Unpacked, Pack) {
    let dir = Unpacked::new(test, pack);
    let opened = Pack::open(&dir.file(pack, 0)).unwrap();
    (dir, opened)
}
