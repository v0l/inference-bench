use std::io;
use std::path::{Path, PathBuf};

pub fn jit_cache_dir(config: &toml::Table, home: &Path) -> PathBuf {
    config
        .get("runtime")
        .and_then(|r| r.get("cache_dir"))
        .and_then(|d| d.as_str())
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".cache/specrt"))
}

#[derive(Debug, Default, PartialEq)]
pub struct Seeded {
    pub copied: usize,
    pub present: usize,
    pub bytes: u64,
}

pub fn seed(from: &Path, to: &Path) -> io::Result<Seeded> {
    let mut names: Vec<_> = std::fs::read_dir(from)?
        .flatten()
        .map(|e| e.file_name())
        .filter(|n| Path::new(n).extension().is_some_and(|e| e == "cubin"))
        .collect();
    names.sort();
    std::fs::create_dir_all(to)?;
    let mut done = Seeded::default();
    for name in names {
        let src = from.join(&name);
        let dest = to.join(&name);
        let len = std::fs::metadata(&src)?.len();
        if std::fs::metadata(&dest).is_ok_and(|m| m.len() == len) {
            done.present += 1;
            continue;
        }
        let tmp = dest.with_extension("seed");
        std::fs::copy(&src, &tmp)?;
        std::fs::rename(&tmp, &dest)?;
        done.copied += 1;
        done.bytes += len;
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_jit_cache_is_the_runtime_cache_dir_else_under_home() {
        let home = Path::new("/var/lib/inference-bench");
        assert_eq!(jit_cache_dir(&toml::Table::new(), home), home.join(".cache/specrt"));
        let set: toml::Table = "[runtime]\ncache_dir = '/data/.cache/specrt'".parse().unwrap();
        assert_eq!(jit_cache_dir(&set, home), PathBuf::from("/data/.cache/specrt"));
        let other: toml::Table = "[runtime]\ngraphs = false".parse().unwrap();
        assert_eq!(jit_cache_dir(&other, home), home.join(".cache/specrt"));
    }

    #[test]
    fn cubins_are_copied_once_and_other_files_left_behind() {
        let dir = std::env::temp_dir().join(format!("appliance-kernels-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (from, to) = (dir.join("image"), dir.join("cache"));
        std::fs::create_dir_all(&from).unwrap();
        std::fs::write(from.join("a.cubin"), b"\x7fELFa").unwrap();
        std::fs::write(from.join("b.cubin"), b"\x7fELFbb").unwrap();
        std::fs::write(from.join("notes.txt"), b"x").unwrap();
        assert_eq!(seed(&from, &to).unwrap(), Seeded { copied: 2, present: 0, bytes: 11 });
        assert_eq!(std::fs::read(to.join("b.cubin")).unwrap(), b"\x7fELFbb");
        assert!(!to.join("notes.txt").exists());
        std::fs::write(to.join("a.cubin"), b"x").unwrap();
        assert_eq!(seed(&from, &to).unwrap(), Seeded { copied: 1, present: 1, bytes: 5 });
        assert_eq!(std::fs::read(to.join("a.cubin")).unwrap(), b"\x7fELFa");
        assert!(seed(&dir.join("none"), &to).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
