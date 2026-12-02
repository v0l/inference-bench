use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};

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

    pub fn closure_after(
        &self,
        wanted: &[String],
        soft: &[String],
        loaded: &[String],
    ) -> Result<Vec<String>> {
        let mut out = Vec::new();
        let mut seen: BTreeSet<String> = loaded.iter().map(|p| name_of(p)).collect();
        for s in soft {
            let targets = self.alias_of.get(s).cloned().unwrap_or_else(|| vec![s.clone()]);
            for t in targets {
                if self.aliases.contains_key(&t) {
                    self.visit(&t, &mut out, &mut seen, true)?;
                }
            }
        }
        for w in wanted {
            self.visit(w, &mut out, &mut seen, false)?;
        }
        Ok(out)
    }
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct ModInfo {
    pub name: String,
    pub depends: Vec<String>,
    pub softdep_pre: Vec<String>,
    pub vermagic: String,
    pub firmware: Vec<String>,
}

impl ModInfo {
    pub fn parse(modinfo: &[u8]) -> Self {
        let mut info = Self::default();
        for field in modinfo.split(|b| *b == 0).filter(|f| !f.is_empty()) {
            let text = String::from_utf8_lossy(field);
            let Some((key, value)) = text.split_once('=') else { continue };
            let list = || value.split(',').filter(|v| !v.is_empty()).map(|v| v.replace('-', "_"));
            match key {
                "name" => info.name = value.replace('-', "_"),
                "depends" => info.depends.extend(list()),
                "vermagic" => info.vermagic = value.trim().to_string(),
                "firmware" => info.firmware.push(value.to_string()),
                "softdep" => {
                    let mut pre = false;
                    for w in value.split([' ', ',']).filter(|w| !w.is_empty()) {
                        match w {
                            "pre:" => pre = true,
                            "post:" => pre = false,
                            w if pre => info.softdep_pre.push(w.replace('-', "_")),
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        info
    }

    pub fn read(ko: &[u8]) -> Result<Self> {
        let Some(section) = crate::elf::section(ko, ".modinfo")? else {
            bail!("no .modinfo section, not a kernel module")
        };
        let info = Self::parse(section);
        ensure!(!info.name.is_empty(), "the module has no name in .modinfo");
        Ok(info)
    }

    pub fn check_release(&self, release: &str) -> Result<()> {
        let built_for = self.vermagic.split_whitespace().next().unwrap_or_default();
        ensure!(
            built_for == release,
            "module {} was built for kernel {built_for}, the image runs {release}",
            self.name
        );
        Ok(())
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
    fn modinfo_gives_name_dependencies_softdeps_and_the_kernel_it_was_built_for() {
        let raw = b"import_ns=DMA_BUF\0firmware=nvidia/595.112.07/gsp_tu10x.bin\0firmware=nvidia/595.112.07/gsp_ga10x.bin\0softdep=pre: ecdh_generic,ecdsa_generic\0depends=drm\0name=nvidia\0vermagic=6.12.115+deb13.1-amd64 SMP preempt mod_unload modversions \0";
        let info = ModInfo::parse(raw);
        assert_eq!(info.name, "nvidia");
        assert_eq!(info.depends, ["drm"]);
        assert_eq!(info.softdep_pre, ["ecdh_generic", "ecdsa_generic"]);
        assert_eq!(info.firmware.len(), 2);
        info.check_release("6.12.115+deb13.1-amd64").unwrap();
        let wrong = info.check_release("6.12.74+deb13+1-amd64").unwrap_err().to_string();
        assert!(wrong.contains("built for kernel 6.12.115+deb13.1-amd64"), "{wrong}");
        let uvm = ModInfo::parse(b"depends=nvidia\0name=nvidia_uvm\0vermagic=6.12.115+deb13.1-amd64 SMP\0");
        assert_eq!(uvm.depends, ["nvidia"]);
        assert!(uvm.softdep_pre.is_empty());
        let ko = crate::elf::fake::relocatable(&[(".modinfo", raw)]);
        assert_eq!(ModInfo::read(&ko).unwrap(), info);
        assert!(ModInfo::read(&crate::elf::fake::relocatable(&[(".text", b"x")])).is_err());
    }

    #[test]
    fn an_extra_module_pulls_in_its_tree_dependencies_and_skips_ones_already_loaded() {
        let dep = "kernel/drivers/gpu/drm/drm.ko.xz:\nkernel/crypto/ecdh_generic.ko.xz:\nkernel/lib/crc16.ko.xz:\n";
        let idx = ModuleIndex::parse(dep, "", "kernel/crypto/ecdsa_generic.ko\n");
        let got = idx
            .closure_after(
                &["drm".into()],
                &["ecdh_generic".into(), "ecdsa_generic".into(), "nope".into()],
                &["kernel/lib/crc16.ko.xz".into()],
            )
            .unwrap();
        assert_eq!(got, ["kernel/crypto/ecdh_generic.ko.xz", "kernel/drivers/gpu/drm/drm.ko.xz"]);
        let again = idx
            .closure_after(&["drm".into()], &[], &["kernel/drivers/gpu/drm/drm.ko.xz".into()])
            .unwrap();
        assert!(again.is_empty());
    }

    #[test]
    fn a_built_in_dependency_is_not_a_module_to_load() {
        let dep = "extra/nvidia.ko: kernel/drivers/gpu/drm/drm.ko\n";
        let idx = ModuleIndex::parse(dep, "", "kernel/drivers/gpu/drm/drm.ko\n");
        let got = idx.closure(&["drm".into(), "nvidia".into()]).unwrap();
        assert_eq!(got, ["extra/nvidia.ko"]);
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
