use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

#[derive(Debug, Default)]
pub struct ModuleIndex {
    pub deps: BTreeMap<String, Vec<String>>,
    pub softdeps: BTreeMap<String, Vec<String>>,
    pub aliases: BTreeMap<String, String>,
    pub builtin: BTreeSet<String>,
    pub alias_of: BTreeMap<String, Vec<String>>,
}

pub fn name_of(path: &str) -> String {
    let file = path.rsplit('/').next().unwrap_or(path);
    file.split('.').next().unwrap_or(file).replace('-', "_")
}

impl ModuleIndex {
    pub fn parse(dep: &str, softdep: &str, builtin: &str) -> Self {
        Self::parse_with_aliases(dep, softdep, builtin, "")
    }

    pub fn parse_with_aliases(dep: &str, softdep: &str, builtin: &str, alias: &str) -> Self {
        let mut idx = Self::default();
        for line in alias.lines() {
            let mut w = line.split_whitespace();
            if let (Some("alias"), Some(a), Some(m)) = (w.next(), w.next(), w.next())
                && !a.contains(['*', '?', '['])
            {
                idx.alias_of.entry(a.replace('-', "_")).or_default().push(m.replace('-', "_"));
            }
        }
        for line in dep.lines() {
            let Some((m, rest)) = line.split_once(':') else { continue };
            let name = name_of(m);
            idx.aliases.insert(name.clone(), m.to_string());
            idx.deps.insert(m.to_string(), rest.split_whitespace().map(str::to_string).collect());
        }
        for line in softdep.lines() {
            let mut words = line.split_whitespace();
            if words.next() != Some("softdep") {
                continue;
            }
            let Some(m) = words.next() else { continue };
            let mut pre = Vec::new();
            let mut in_pre = false;
            for w in words {
                match w {
                    "pre:" => in_pre = true,
                    "post:" => in_pre = false,
                    w if in_pre => pre.push(w.replace('-', "_")),
                    _ => {}
                }
            }
            idx.softdeps.insert(m.replace('-', "_"), pre);
        }
        idx.builtin = builtin.lines().map(name_of).collect();
        idx
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let read = |f: &str| std::fs::read_to_string(dir.join(f));
        let dep = read("modules.dep").with_context(|| format!("{}/modules.dep", dir.display()))?;
        Ok(Self::parse_with_aliases(
            &dep,
            &read("modules.softdep").unwrap_or_default(),
            &read("modules.builtin").unwrap_or_default(),
            &read("modules.alias").unwrap_or_default(),
        ))
    }

    fn visit(
        &self,
        name: &str,
        out: &mut Vec<String>,
        seen: &mut BTreeSet<String>,
        soft: bool,
    ) -> Result<()> {
        let name = name.replace('-', "_");
        if !seen.insert(name.clone()) || self.builtin.contains(&name) {
            return Ok(());
        }
        for pre in self.softdeps.get(&name).into_iter().flatten() {
            let targets = self.alias_of.get(pre).cloned().unwrap_or_else(|| vec![pre.clone()]);
            for t in targets {
                if self.aliases.contains_key(&t) {
                    self.visit(&t, out, seen, true)?;
                }
            }
        }
        let Some(path) = self.aliases.get(&name) else {
            if soft {
                return Ok(());
            }
            bail!("kernel module {name} is not in modules.dep and not built in");
        };
        for d in self.deps[path].iter().rev() {
            self.visit(&name_of(d), out, seen, false)?;
        }
        out.push(path.clone());
        Ok(())
    }

    pub fn closure(&self, wanted: &[String]) -> Result<Vec<String>> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        for w in wanted {
            self.visit(w, &mut out, &mut seen, false)?;
        }
        Ok(out)
    }
}

pub fn host_release() -> Result<String> {
    Ok(std::fs::read_to_string("/proc/sys/kernel/osrelease")?.trim().to_string())
}

pub fn host_kernel(release: &str) -> PathBuf {
    PathBuf::from(format!("/boot/vmlinuz-{release}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEP: &str = "kernel/fs/ext4/ext4.ko.xz: kernel/lib/crc16.ko.xz kernel/fs/mbcache.ko.xz kernel/fs/jbd2/jbd2.ko.xz
kernel/fs/jbd2/jbd2.ko.xz:
kernel/fs/mbcache.ko.xz:
kernel/lib/crc16.ko.xz:
kernel/crypto/crc32c_generic.ko.xz:
kernel/arch/x86/crypto/crc32c-intel.ko.xz:
kernel/drivers/net/virtio_net.ko.xz: kernel/drivers/net/net_failover.ko.xz kernel/net/core/failover.ko.xz
kernel/drivers/net/net_failover.ko.xz: kernel/net/core/failover.ko.xz
kernel/net/core/failover.ko.xz:
";
    const SOFT: &str = "# comment\nsoftdep ext4 pre: crypto-crc32c\nsoftdep jbd2 pre: crypto-crc32c\nsoftdep crc32c pre: crc32c_intel\n";

    #[test]
    fn dependencies_load_first_and_each_module_once() {
        let idx = ModuleIndex::parse(DEP, SOFT, "kernel/drivers/virtio/virtio_pci.ko\n");
        let got = idx.closure(&["virtio_net".into(), "ext4".into(), "virtio_pci".into()]).unwrap();
        assert_eq!(
            got,
            [
                "kernel/net/core/failover.ko.xz",
                "kernel/drivers/net/net_failover.ko.xz",
                "kernel/drivers/net/virtio_net.ko.xz",
                "kernel/fs/jbd2/jbd2.ko.xz",
                "kernel/fs/mbcache.ko.xz",
                "kernel/lib/crc16.ko.xz",
                "kernel/fs/ext4/ext4.ko.xz",
            ]
        );
        assert!(idx.closure(&["nope".into()]).unwrap_err().to_string().contains("nope"));
    }

    #[test]
    fn a_softdep_on_an_alias_pulls_in_every_module_behind_it_first() {
        let alias = "alias crypto-crc32c crc32c_intel\nalias crypto-crc32c crc32c_generic\nalias pci:v00001AF4d* virtio_net\n";
        let idx = ModuleIndex::parse_with_aliases(DEP, SOFT, "", alias);
        let got = idx.closure(&["jbd2".into()]).unwrap();
        assert_eq!(
            got,
            [
                "kernel/arch/x86/crypto/crc32c-intel.ko.xz",
                "kernel/crypto/crc32c_generic.ko.xz",
                "kernel/fs/jbd2/jbd2.ko.xz"
            ]
        );
    }

    #[test]
    fn the_host_module_index_reads() {
        let Ok(release) = host_release() else { return };
        let dir = PathBuf::from("/lib/modules").join(release);
        if dir.join("modules.dep").exists() {
            let idx = ModuleIndex::load(&dir).unwrap();
            assert!(!idx.deps.is_empty());
        }
    }
}
