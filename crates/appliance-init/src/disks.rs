use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::gpt::{self, Guid};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Filesystem {
    pub kind: &'static str,
    pub label: String,
}

fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim_end().to_string()
}

pub fn probe(head: &[u8]) -> Option<Filesystem> {
    if head.len() >= 1160 && head[1080..1082] == [0x53, 0xEF] {
        return Some(Filesystem { kind: "ext4", label: text(&head[1144..1160]) });
    }
    if head.len() >= 120 && &head[..4] == b"XFSB" {
        return Some(Filesystem { kind: "xfs", label: text(&head[108..120]) });
    }
    if head.len() >= 512 && head[510..512] == [0x55, 0xAA] {
        if &head[82..87] == b"FAT32" {
            return Some(Filesystem { kind: "vfat", label: text(&head[71..82]) });
        }
        if &head[54..57] == b"FAT" {
            return Some(Filesystem { kind: "vfat", label: text(&head[43..54]) });
        }
    }
    None
}

pub fn read_head(device: &Path) -> io::Result<Vec<u8>> {
    let mut head = Vec::with_capacity(4096);
    File::open(device)?.take(4096).read_to_end(&mut head)?;
    Ok(head)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub name: String,
    pub disk: String,
    pub partition: Option<u32>,
}

impl Block {
    pub fn device(&self) -> PathBuf {
        Path::new("/dev").join(&self.name)
    }
}

pub fn blocks_in(sys: &Path) -> Vec<Block> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(sys).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with("loop") || name.starts_with("ram") {
            continue;
        }
        let real = std::fs::canonicalize(e.path()).unwrap_or_else(|_| e.path());
        let partition = std::fs::read_to_string(real.join("partition"))
            .ok()
            .and_then(|p| p.trim().parse().ok());
        let disk = match partition {
            Some(_) => real
                .parent()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| name.clone()),
            None => name.clone(),
        };
        out.push(Block { name, disk, partition });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub fn blocks() -> Vec<Block> {
    blocks_in(Path::new("/sys/class/block"))
}

pub fn find_label(label: &str) -> Option<(PathBuf, Filesystem)> {
    blocks().into_iter().find_map(|b| {
        let fs = probe(&read_head(&b.device()).ok()?)?;
        (fs.label == label).then(|| (b.device(), fs))
    })
}

pub fn wait_for_label(label: &str, wait: Duration) -> Option<(PathBuf, Filesystem)> {
    let until = Instant::now() + wait;
    loop {
        if let Some(hit) = find_label(label) {
            return Some(hit);
        }
        if Instant::now() >= until {
            return None;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn sector_size(disk: &str) -> u64 {
    std::fs::read_to_string(format!("/sys/block/{disk}/queue/logical_block_size"))
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(512)
}

pub fn find_partuuid(wanted: Guid) -> Option<PathBuf> {
    let all = blocks();
    let mut disks: Vec<&str> =
        all.iter().filter(|b| b.partition.is_none()).map(|b| b.name.as_str()).collect();
    disks.dedup();
    for disk in disks {
        let Ok(mut f) = File::open(Path::new("/dev").join(disk)) else { continue };
        let Ok(parts) = gpt::read(&mut f, sector_size(disk)) else { continue };
        let Some(p) = parts.iter().find(|p| p.unique == wanted) else { continue };
        if let Some(b) = all.iter().find(|b| b.disk == disk && b.partition == Some(p.number)) {
            return Some(b.device());
        }
    }
    None
}

pub fn wait_for_partuuid(wanted: Guid, wait: Duration) -> Option<PathBuf> {
    let until = Instant::now() + wait;
    loop {
        if let Some(hit) = find_partuuid(wanted) {
            return Some(hit);
        }
        if Instant::now() >= until {
            return None;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sbin(name: &str) -> PathBuf {
        ["/usr/sbin", "/sbin", "/usr/bin"]
            .iter()
            .map(|d| Path::new(d).join(name))
            .find(|p| p.exists())
            .unwrap_or_else(|| panic!("{name} is missing (package e2fsprogs)"))
    }

    #[test]
    fn a_real_ext4_label_is_found() {
        let img = std::env::temp_dir().join(format!("ib-probe-{}.img", std::process::id()));
        File::create(&img).unwrap().set_len(8 << 20).unwrap();
        let ok = std::process::Command::new(sbin("mkfs.ext4"))
            .args(["-q", "-F", "-L", "ib-data"])
            .arg(&img)
            .status()
            .unwrap();
        assert!(ok.success());
        let fs = probe(&read_head(&img).unwrap());
        std::fs::remove_file(&img).unwrap();
        assert_eq!(fs, Some(Filesystem { kind: "ext4", label: "ib-data".into() }));
    }

    #[test]
    fn xfs_and_fat_labels_come_from_their_superblocks() {
        let mut xfs = vec![0u8; 4096];
        xfs[..4].copy_from_slice(b"XFSB");
        xfs[108..115].copy_from_slice(b"ib-data");
        assert_eq!(probe(&xfs), Some(Filesystem { kind: "xfs", label: "ib-data".into() }));
        let mut fat32 = vec![0u8; 4096];
        fat32[510..512].copy_from_slice(&[0x55, 0xAA]);
        fat32[71..82].copy_from_slice(b"ESP        ");
        fat32[82..90].copy_from_slice(b"FAT32   ");
        assert_eq!(probe(&fat32), Some(Filesystem { kind: "vfat", label: "ESP".into() }));
        let mut fat16 = vec![0u8; 4096];
        fat16[510..512].copy_from_slice(&[0x55, 0xAA]);
        fat16[43..54].copy_from_slice(b"BOOT       ");
        fat16[54..62].copy_from_slice(b"FAT16   ");
        assert_eq!(probe(&fat16), Some(Filesystem { kind: "vfat", label: "BOOT".into() }));
        assert_eq!(probe(&vec![0u8; 4096]), None);
    }

    #[test]
    fn partitions_name_their_disk() {
        let root = std::env::temp_dir().join(format!("ib-sysblock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let devices = root.join("devices/virtio1/block/vda");
        std::fs::create_dir_all(devices.join("vda2")).unwrap();
        std::fs::write(devices.join("vda2/partition"), "2\n").unwrap();
        let class = root.join("class");
        std::fs::create_dir_all(&class).unwrap();
        std::os::unix::fs::symlink(&devices, class.join("vda")).unwrap();
        std::os::unix::fs::symlink(devices.join("vda2"), class.join("vda2")).unwrap();
        std::os::unix::fs::symlink(&devices, class.join("loop0")).unwrap();
        let found = blocks_in(&class);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(
            found,
            vec![
                Block { name: "vda".into(), disk: "vda".into(), partition: None },
                Block { name: "vda2".into(), disk: "vda".into(), partition: Some(2) },
            ]
        );
    }
}
