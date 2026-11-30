use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::elf::{self, EM_AARCH64, EM_X86_64, Elf};

pub struct Resolver {
    pub root: PathBuf,
    pub cache_dirs: Vec<PathBuf>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    pub interp: Option<PathBuf>,
    pub libs: BTreeMap<String, PathBuf>,
}

pub fn multiarch(machine: u16) -> Option<&'static str> {
    match machine {
        EM_X86_64 => Some("x86_64-linux-gnu"),
        EM_AARCH64 => Some("aarch64-linux-gnu"),
        _ => None,
    }
}

fn default_dirs(machine: u16) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(t) = multiarch(machine) {
        dirs.push(PathBuf::from(format!("/lib/{t}")));
        dirs.push(PathBuf::from(format!("/usr/lib/{t}")));
    }
    dirs.extend(["/lib64", "/usr/lib64", "/lib", "/usr/lib"].map(PathBuf::from));
    dirs
}

fn expand(entry: &str, origin: &Path) -> PathBuf {
    let o = origin.display().to_string();
    PathBuf::from(entry.replace("${ORIGIN}", &o).replace("$ORIGIN", &o))
}

pub fn read_ld_so_conf(root: &Path, file: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 8 {
        return;
    }
    let Ok(text) = std::fs::read_to_string(root.join(file.strip_prefix("/").unwrap_or(file)))
    else {
        return;
    };
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() || line.starts_with("hwcap ") {
            continue;
        }
        if let Some(pattern) = line.strip_prefix("include ") {
            let pattern = pattern.trim();
            let pattern = if pattern.starts_with('/') {
                PathBuf::from(pattern)
            } else {
                file.parent().unwrap_or(Path::new("/")).join(pattern)
            };
            let (dir, name) = (
                pattern.parent().unwrap_or(Path::new("/")),
                pattern.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            );
            let (prefix, suffix) = name.split_once('*').unwrap_or((&name, ""));
            let mut hits: Vec<PathBuf> =
                std::fs::read_dir(root.join(dir.strip_prefix("/").unwrap_or(dir)))
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .filter(|n| {
                        if name.contains('*') {
                            n.starts_with(prefix) && n.ends_with(suffix)
                        } else {
                            *n == name
                        }
                    })
                    .map(|n| dir.join(n))
                    .collect();
            hits.sort();
            for h in hits {
                read_ld_so_conf(root, &h, out, depth + 1);
            }
        } else {
            out.push(PathBuf::from(line));
        }
    }
}

impl Resolver {
    pub fn host() -> Self {
        let mut cache_dirs = Vec::new();
        read_ld_so_conf(Path::new("/"), Path::new("/etc/ld.so.conf"), &mut cache_dirs, 0);
        Self { root: PathBuf::from("/"), cache_dirs }
    }

    fn on_host(&self, p: &Path) -> PathBuf {
        self.root.join(p.strip_prefix("/").unwrap_or(p))
    }

    fn matches(&self, p: &Path, machine: u16) -> bool {
        std::fs::read(self.on_host(p))
            .ok()
            .and_then(|b| elf::parse(&b).ok())
            .is_some_and(|e| e.machine == machine)
    }

    fn find(
        &self,
        name: &str,
        from: &Path,
        from_elf: &Elf,
        exe: &Elf,
        machine: u16,
    ) -> Option<PathBuf> {
        if name.contains('/') {
            return Some(PathBuf::from(name));
        }
        let origin = from.parent().unwrap_or(Path::new("/"));
        let mut dirs: Vec<PathBuf> = Vec::new();
        if from_elf.runpath.is_empty() {
            dirs.extend(from_elf.rpath.iter().map(|r| expand(r, origin)));
            if exe.runpath.is_empty() {
                dirs.extend(exe.rpath.iter().map(|r| expand(r, origin)));
            }
        }
        dirs.extend(from_elf.runpath.iter().map(|r| expand(r, origin)));
        dirs.extend(self.cache_dirs.iter().cloned());
        dirs.extend(default_dirs(machine));
        dirs.into_iter()
            .map(|d| d.join(name))
            .find(|p| self.on_host(p).is_file() && self.matches(p, machine))
    }

    pub fn resolve(&self, binary: &Path) -> Result<Resolved> {
        let bytes =
            std::fs::read(self.on_host(binary)).with_context(|| binary.display().to_string())?;
        let exe = elf::parse(&bytes).with_context(|| binary.display().to_string())?;
        let mut out =
            Resolved { interp: exe.interp.as_ref().map(PathBuf::from), libs: BTreeMap::new() };
        let mut queue: VecDeque<(PathBuf, Elf)> =
            VecDeque::from([(binary.to_path_buf(), exe.clone())]);
        while let Some((path, e)) = queue.pop_front() {
            for name in &e.needed {
                if out.libs.contains_key(name) {
                    continue;
                }
                let Some(found) = self.find(name, &path, &e, &exe, exe.machine) else {
                    bail!(
                        "{}: needs {name}, which is not found by the loader's search rules",
                        path.display()
                    );
                };
                let lib = elf::parse(&std::fs::read(self.on_host(&found))?)
                    .with_context(|| found.display().to_string())?;
                out.libs.insert(name.clone(), found.clone());
                queue.push_back((found, lib));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf::fake;

    fn put(root: &Path, at: &str, bytes: &[u8]) {
        let p = root.join(at.trim_start_matches('/'));
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    }

    fn tmp(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("appliance-resolve-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn rpath_then_runpath_then_cache_then_default_dirs_and_wrong_machine_is_skipped() {
        let root = tmp("order");
        let x = EM_X86_64;
        put(
            &root,
            "/opt/app/bin/server",
            &fake::build(
                x,
                Some("/lib64/ld-linux-x86-64.so.2"),
                &["liba.so", "libb.so", "libc.so.6"],
                &[],
                &["$ORIGIN/../lib"],
            ),
        );
        put(&root, "/opt/app/lib/liba.so", &fake::build(x, None, &["libdeep.so"], &[], &[]));
        put(&root, "/usr/lib/x86_64-linux-gnu/liba.so", &fake::build(x, None, &[], &[], &[]));
        put(&root, "/usr/local/cuda/lib/libb.so", &fake::build(EM_AARCH64, None, &[], &[], &[]));
        put(&root, "/usr/lib/x86_64-linux-gnu/libb.so", &fake::build(x, None, &[], &[], &[]));
        put(&root, "/usr/local/cuda/lib/libdeep.so", &fake::build(x, None, &[], &[], &[]));
        put(&root, "/usr/lib/x86_64-linux-gnu/libc.so.6", &fake::build(x, None, &[], &[], &[]));
        put(&root, "/etc/ld.so.conf", b"include /etc/ld.so.conf.d/*.conf\n");
        put(&root, "/etc/ld.so.conf.d/cuda.conf", b"# cuda\n/usr/local/cuda/lib\n");
        let mut cache = Vec::new();
        read_ld_so_conf(&root, Path::new("/etc/ld.so.conf"), &mut cache, 0);
        assert_eq!(cache, [PathBuf::from("/usr/local/cuda/lib")]);
        let r = Resolver { root: root.clone(), cache_dirs: cache };
        let got = r.resolve(Path::new("/opt/app/bin/server")).unwrap();
        assert_eq!(got.interp, Some(PathBuf::from("/lib64/ld-linux-x86-64.so.2")));
        assert_eq!(got.libs["liba.so"], PathBuf::from("/opt/app/bin/../lib/liba.so"));
        assert_eq!(got.libs["libb.so"], PathBuf::from("/usr/lib/x86_64-linux-gnu/libb.so"));
        assert_eq!(got.libs["libdeep.so"], PathBuf::from("/usr/local/cuda/lib/libdeep.so"));
        assert_eq!(got.libs.len(), 4);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_missing_library_names_who_needs_it() {
        let root = tmp("missing");
        put(&root, "/bin/x", &fake::build(EM_X86_64, None, &["libnope.so"], &[], &[]));
        let err = Resolver { root: root.clone(), cache_dirs: vec![] }
            .resolve(Path::new("/bin/x"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("/bin/x: needs libnope.so"), "{err}");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_host_resolves_this_test_binary_to_libc() {
        let r = Resolver::host().resolve(&std::env::current_exe().unwrap()).unwrap();
        assert!(r.libs.keys().any(|k| k.starts_with("libc.so")), "{r:?}");
    }
}
