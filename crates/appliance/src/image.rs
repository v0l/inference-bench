use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};

use crate::cpio::{Node, Tree, clean};
use crate::manifest::{Manifest, relative_to};
use crate::modules::{ModInfo, ModuleIndex, host_kernel, host_release};
use crate::resolve::{Resolver, multiarch};
use crate::{elf, pe};

pub const SETTINGS_IN_IMAGE: &str = "etc/inference-bench/appliance.toml";

pub struct Built {
    pub tree: Tree,
    pub kernel: Vec<u8>,
    pub kernel_path: PathBuf,
    pub cmdline: String,
    pub release: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub kernel: PathBuf,
    pub files: usize,
    pub unpacked: u64,
    pub initramfs: u64,
    pub uki: Option<u64>,
    pub libs: Vec<String>,
    pub modules: Vec<String>,
}

fn mode_of(p: &Path) -> u32 {
    std::fs::metadata(p).map(|m| m.permissions().mode() & 0o7777).unwrap_or(0o644)
}

struct Adder<'a> {
    tree: &'a mut Tree,
    resolver: &'a Resolver,
    libs: BTreeMap<String, PathBuf>,
}

impl Adder<'_> {
    fn add_file(&mut self, src: &Path, dest: &str, mode: Option<u32>, libs: bool) -> Result<()> {
        let data = std::fs::read(src).with_context(|| src.display().to_string())?;
        if libs && elf::is_elf(&data) {
            self.add_libs(src)?;
        }
        self.tree.insert(dest, Node::File { mode: mode.unwrap_or_else(|| mode_of(src)), data });
        Ok(())
    }

    fn add_libs(&mut self, binary: &Path) -> Result<()> {
        let bytes = std::fs::read(binary)?;
        let e = elf::parse(&bytes).with_context(|| binary.display().to_string())?;
        if e.interp.is_none() && e.needed.is_empty() {
            return Ok(());
        }
        let found = self.resolver.resolve(binary)?;
        let dir = multiarch(e.machine)
            .map(|t| format!("usr/lib/{t}"))
            .unwrap_or_else(|| "usr/lib".into());
        if let Some(interp) = &found.interp {
            let host = self.resolver.root.join(interp.strip_prefix("/").unwrap_or(interp));
            let data = std::fs::read(&host).with_context(|| interp.display().to_string())?;
            self.tree.insert(&interp.to_string_lossy(), Node::File { data, mode: 0o755 });
        }
        for (name, path) in found.libs {
            if self.libs.contains_key(&name) {
                continue;
            }
            let host = self.resolver.root.join(path.strip_prefix("/").unwrap_or(&path));
            let data = std::fs::read(&host).with_context(|| path.display().to_string())?;
            self.tree.insert(&format!("{dir}/{name}"), Node::File { data, mode: 0o755 });
            self.libs.insert(name, path);
        }
        Ok(())
    }

    fn add_tree(&mut self, src: &Path, dest: &str, mode: Option<u32>, libs: bool) -> Result<()> {
        let meta = std::fs::metadata(src).with_context(|| src.display().to_string())?;
        if meta.is_dir() {
            self.tree.dir(dest);
            let mut entries: Vec<_> =
                std::fs::read_dir(src)?.flatten().map(|e| e.file_name()).collect();
            entries.sort();
            for name in entries {
                let child_dest = format!("{dest}/{}", name.to_string_lossy());
                if let Some(target) = sibling_link(&src.join(&name)) {
                    self.tree.insert(&child_dest, Node::Symlink(target));
                    continue;
                }
                self.add_tree(&src.join(&name), &child_dest, mode, libs)?;
            }
            Ok(())
        } else {
            self.add_file(src, dest, mode, libs)
        }
    }
}

fn sibling_link(p: &Path) -> Option<String> {
    let target = std::fs::read_link(p).ok()?;
    let target = target.to_str()?;
    (!target.contains('/') && p.parent()?.join(target).is_file()).then(|| target.to_string())
}

fn add_extra_modules(
    m: &Manifest,
    base: &Path,
    release: &str,
    index: Option<&ModuleIndex>,
    in_tree: &[String],
) -> Result<Vec<(String, Vec<u8>)>> {
    let mut out: Vec<(String, Vec<u8>)> = Vec::new();
    let mut extra_names: Vec<String> = Vec::new();
    for path in &m.kernel.extra_modules {
        let src = relative_to(base, path);
        let data = std::fs::read(&src).with_context(|| format!("module {}", src.display()))?;
        let info = ModInfo::read(&data).with_context(|| src.display().to_string())?;
        info.check_release(release)?;
        let missing: Vec<String> =
            info.depends.iter().filter(|d| !extra_names.contains(d)).cloned().collect();
        let soft: Vec<String> =
            info.softdep_pre.iter().filter(|d| !extra_names.contains(d)).cloned().collect();
        if !missing.is_empty() || !soft.is_empty() {
            let Some(index) = index else {
                bail!("module {} needs {missing:?}, but the kernel has no modules.dep", info.name)
            };
            let loaded: Vec<String> =
                in_tree.iter().cloned().chain(out.iter().map(|(p, _)| p.clone())).collect();
            for rel in index.closure_after(&missing, &soft, &loaded)? {
                let dir = modules_dir(m, base, release);
                let bytes = std::fs::read(dir.join(&rel)).with_context(|| format!("module {rel}"))?;
                out.push((rel, bytes));
            }
        }
        out.push((format!("extra/{}.ko", info.name), data));
        extra_names.push(info.name);
    }
    Ok(out)
}

fn modules_dir(m: &Manifest, base: &Path, release: &str) -> PathBuf {
    m.kernel
        .modules_dir
        .as_ref()
        .map(|d| relative_to(base, d))
        .unwrap_or_else(|| PathBuf::from("/lib/modules").join(release))
}

pub fn assemble(
    m: &Manifest,
    base: &Path,
    resolver: &Resolver,
) -> Result<(Built, Vec<String>, Vec<String>)> {
    let release =
        if m.kernel.release == "host" { host_release()? } else { m.kernel.release.clone() };
    let kernel_path = if m.kernel.image == "host" {
        host_kernel(&release)
    } else {
        relative_to(base, &m.kernel.image)
    };
    let kernel =
        std::fs::read(&kernel_path).with_context(|| format!("kernel {}", kernel_path.display()))?;
    let mut tree = Tree::default();
    for d in [
        "dev",
        "proc",
        "sys",
        "run",
        "tmp",
        "etc/inference-bench",
        "var/lib/inference-bench",
        "usr/bin",
    ] {
        tree.dir(d);
    }
    tree.insert("dev/console", Node::CharDev { major: 5, minor: 1, mode: 0o600 });
    tree.insert("dev/null", Node::CharDev { major: 1, minor: 3, mode: 0o666 });
    let mut adder = Adder { tree: &mut tree, resolver, libs: BTreeMap::new() };
    adder.add_file(&relative_to(base, &m.init.path), "init", Some(0o755), true)?;
    for f in &m.files {
        adder.add_tree(&relative_to(base, &f.src), &clean(&f.dest), f.mode, f.libs)?;
    }
    let libs: Vec<String> = adder.libs.values().map(|p| p.display().to_string()).collect();
    let mut settings = m.init.settings.clone();
    let mut module_list = Vec::new();
    let dir = modules_dir(m, base, &release);
    let index = if !m.kernel.modules.is_empty() {
        Some(ModuleIndex::load(&dir)?)
    } else if !m.kernel.extra_modules.is_empty() {
        ModuleIndex::load(&dir).ok()
    } else {
        None
    };
    if let Some(index) = index.as_ref().filter(|_| !m.kernel.modules.is_empty()) {
        for rel in index.closure(&m.kernel.modules)? {
            let data = std::fs::read(dir.join(&rel)).with_context(|| format!("module {rel}"))?;
            module_list.push((rel, data));
        }
    }
    let in_tree: Vec<String> = module_list.iter().map(|(r, _)| r.clone()).collect();
    module_list.extend(add_extra_modules(m, base, &release, index.as_ref(), &in_tree)?);
    let module_list: Vec<String> = module_list
        .into_iter()
        .map(|(rel, data)| {
            let dest = format!("lib/modules/{release}/{rel}");
            tree.insert(&dest, Node::File { data, mode: 0o644 });
            settings.modules.push(PathBuf::from(format!("/{dest}")));
            rel
        })
        .collect();
    let text = toml::to_string(&settings)?;
    tree.insert(SETTINGS_IN_IMAGE, Node::File { data: text.into_bytes(), mode: 0o644 });
    if let Some(os) = &m.output.os_release {
        tree.insert("etc/os-release", Node::File { data: os.clone().into_bytes(), mode: 0o644 });
    }
    ensure!(
        tree.nodes.contains_key(&clean(&settings.server.to_string_lossy())),
        "the image has no server at {} (add it under [[files]])",
        settings.server.display()
    );
    Ok((
        Built { tree, kernel, kernel_path, cmdline: m.kernel.cmdline.clone(), release },
        libs,
        module_list,
    ))
}

pub fn compress(cpio: &[u8], level: i32) -> Result<Vec<u8>> {
    let mut enc = zstd::stream::Encoder::new(Vec::new(), level)?;
    enc.include_checksum(true)?;
    let threads = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1).min(8);
    enc.multithread(threads)?;
    std::io::Write::write_all(&mut enc, cpio)?;
    Ok(enc.finish()?)
}

pub fn kernel_image_size(kernel: &[u8]) -> Option<u32> {
    let at = u32::from_le_bytes(kernel.get(0x3c..0x40)?.try_into().ok()?) as usize;
    (kernel.get(at..at + 4)? == b"PE\0\0").then_some(())?;
    Some(u32::from_le_bytes(kernel.get(at + 24 + 56..at + 24 + 60)?.try_into().ok()?))
}

pub fn uki(
    stub: &[u8],
    kernel: &[u8],
    initrd: &[u8],
    cmdline: &str,
    os_release: &str,
) -> Result<Vec<u8>> {
    ensure!(
        kernel_image_size(kernel).is_some(),
        "the kernel is not an EFI stub image (CONFIG_EFI_STUB)"
    );
    let mut cmd = cmdline.as_bytes().to_vec();
    cmd.push(0);
    pe::add_sections(
        stub,
        &[
            (".osrel", os_release.as_bytes()),
            (".cmdline", &cmd),
            (".initrd", initrd),
            (".linux", kernel),
        ],
    )
}

pub fn write(path: &Path, data: &[u8]) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("partial");
    std::fs::write(&tmp, data).with_context(|| tmp.display().to_string())?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn build(m: &Manifest, base: &Path, resolver: &Resolver) -> Result<Report> {
    let (built, libs, modules) = assemble(m, base, resolver)?;
    let cpio = crate::cpio::newc(&built.tree);
    let initramfs = compress(&cpio, m.output.zstd_level)?;
    write(&relative_to(base, &m.output.initramfs), &initramfs)?;
    let mut report = Report {
        kernel: built.kernel_path.clone(),
        files: built.tree.nodes.len(),
        unpacked: built.tree.file_bytes(),
        initramfs: initramfs.len() as u64,
        uki: None,
        libs,
        modules,
    };
    if let Some(out) = &m.output.uki {
        let stub_path = relative_to(base, &m.output.stub);
        let stub = std::fs::read(&stub_path)
            .with_context(|| format!("UKI stub {} (from systemd-boot-efi)", stub_path.display()))?;
        let os = m.output.os_release.clone().unwrap_or_else(|| {
            format!(
                "NAME=inference-bench\nID=inference-bench\nVERSION_ID={}\n",
                env!("CARGO_PKG_VERSION")
            )
        });
        let image = uki(&stub, &built.kernel, &initramfs, &built.cmdline, &os)?;
        write(&relative_to(base, out), &image)?;
        report.uki = Some(image.len() as u64);
    }
    if report.files == 0 {
        bail!("empty image");
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf::fake;

    fn module(name: &str, release: &str, extra: &str) -> Vec<u8> {
        let info = format!("{extra}name={name}\0vermagic={release} SMP mod_unload\0");
        fake::relocatable(&[(".modinfo", info.as_bytes())])
    }

    fn manifest(extra: &[&str]) -> Manifest {
        let list = extra.iter().map(|e| format!("'{e}'")).collect::<Vec<_>>().join(", ");
        Manifest::parse(
            &format!(
                "[kernel]\nimage = 'vmlinuz'\nrelease = '6.1.0-t'\nmodules_dir = 'mods'\nextra_modules = [{list}]\n[init]\npath = 'init'\n[[files]]\nsrc = 'server'\ndest = '/usr/bin/inference-bench-server'\n[[files]]\nsrc = 'payload/lib'\ndest = '/usr/lib/x86_64-linux-gnu'\nlibs = false\n[output]\ninitramfs = 'out/i.zst'\n"
            ),
            &BTreeMap::new(),
        )
        .unwrap()
    }

    fn put(dir: &Path, at: &str, bytes: &[u8]) {
        let p = dir.join(at);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    }

    fn base(d: &Path) {
        let static_elf = fake::build(crate::elf::EM_X86_64, None, &[], &[], &[]);
        put(d, "vmlinuz", b"kernel");
        put(d, "init", &static_elf);
        put(d, "server", &static_elf);
        put(d, "payload/lib/libcuda.so.595.1", b"cuda");
    }

    #[test]
    fn extra_modules_come_after_their_tree_dependencies_and_library_links_stay_links() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        base(d);
        put(
            d,
            "mods/modules.dep",
            b"kernel/drivers/gpu/drm/drm.ko.xz:\nkernel/crypto/ecdh_generic.ko.xz:\n",
        );
        put(d, "mods/kernel/drivers/gpu/drm/drm.ko.xz", b"drm");
        put(d, "mods/kernel/crypto/ecdh_generic.ko.xz", b"ecdh");
        put(
            d,
            "payload/nvidia.ko",
            &module("nvidia", "6.1.0-t", "softdep=pre: ecdh_generic,ecdsa_generic\0depends=drm\0"),
        );
        put(d, "payload/nvidia-uvm.ko", &module("nvidia_uvm", "6.1.0-t", "depends=nvidia\0"));
        std::os::unix::fs::symlink("libcuda.so.595.1", d.join("payload/lib/libcuda.so.1"))
            .unwrap();
        std::os::unix::fs::symlink("../../vmlinuz", d.join("payload/lib/outside")).unwrap();
        let m = manifest(&["payload/nvidia.ko", "payload/nvidia-uvm.ko"]);
        let (built, _, modules) = assemble(&m, d, &Resolver::host()).unwrap();
        assert_eq!(
            modules,
            [
                "kernel/crypto/ecdh_generic.ko.xz",
                "kernel/drivers/gpu/drm/drm.ko.xz",
                "extra/nvidia.ko",
                "extra/nvidia_uvm.ko"
            ]
        );
        assert!(matches!(
            built.tree.nodes.get("usr/lib/x86_64-linux-gnu/libcuda.so.1"),
            Some(Node::Symlink(t)) if t == "libcuda.so.595.1"
        ));
        assert!(matches!(
            built.tree.nodes.get("usr/lib/x86_64-linux-gnu/outside"),
            Some(Node::File { data, .. }) if data == b"kernel"
        ));
        let Node::File { data, .. } = &built.tree.nodes[SETTINGS_IN_IMAGE] else { unreachable!() };
        let settings = String::from_utf8_lossy(data);
        assert!(settings.contains("/lib/modules/6.1.0-t/extra/nvidia_uvm.ko"), "{settings}");
    }

    #[test]
    fn an_extra_module_for_another_kernel_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        base(d);
        put(d, "payload/nvidia.ko", &module("nvidia", "6.12.0-other", ""));
        let err = format!("{:#}", assemble(&manifest(&["payload/nvidia.ko"]), d, &Resolver::host()).err().unwrap());
        assert!(err.contains("built for kernel 6.12.0-other, the image runs 6.1.0-t"), "{err}");
    }
}
