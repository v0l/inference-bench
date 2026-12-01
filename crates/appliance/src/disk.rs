use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};

use crate::pe;

pub const SECTOR: u64 = 512;
pub const ESP_START_LBA: u64 = 2048;
pub const ESP_TYPE: [u8; 16] = [
    0x28, 0x73, 0x2a, 0xc1, 0x1f, 0xf8, 0xd2, 0x11, 0xba, 0x4b, 0x00, 0xa0, 0xc9, 0x3e, 0xc9, 0x3b,
];
const ENTRIES: u64 = 128;
const ENTRY_SIZE: u64 = 128;
const ENTRY_SECTORS: u64 = ENTRIES * ENTRY_SIZE / SECTOR;
const MIB: u64 = 1 << 20;

pub fn boot_file_name(uki: &[u8]) -> Result<&'static str> {
    match pe::machine(uki)? {
        0x8664 => Ok("BOOTX64.EFI"),
        0xaa64 => Ok("BOOTAA64.EFI"),
        m => anyhow::bail!("the UKI is for PE machine {m:#x}, not x86_64 or arm64"),
    }
}

pub fn esp_bytes(uki_len: u64) -> u64 {
    ((uki_len + uki_len / 8 + 8 * MIB).next_multiple_of(MIB)).max(64 * MIB)
}

fn guid(seed: &[u8], salt: &str) -> [u8; 16] {
    let mut h = Sha256::new();
    h.update(salt.as_bytes());
    h.update(seed);
    let mut g: [u8; 16] = h.finalize()[..16].try_into().unwrap();
    g[7] = (g[7] & 0x0f) | 0x40;
    g[8] = (g[8] & 0x3f) | 0x80;
    g
}

fn put(b: &mut [u8], at: usize, v: &[u8]) {
    b[at..at + v.len()].copy_from_slice(v);
}

fn header(
    disk_guid: &[u8; 16],
    my_lba: u64,
    alt_lba: u64,
    entries_lba: u64,
    last_usable: u64,
    entries_crc: u32,
) -> [u8; 92] {
    let mut h = [0u8; 92];
    put(&mut h, 0, b"EFI PART");
    put(&mut h, 8, &0x0001_0000u32.to_le_bytes());
    put(&mut h, 12, &92u32.to_le_bytes());
    put(&mut h, 24, &my_lba.to_le_bytes());
    put(&mut h, 32, &alt_lba.to_le_bytes());
    put(&mut h, 40, &(2 + ENTRY_SECTORS).to_le_bytes());
    put(&mut h, 48, &last_usable.to_le_bytes());
    put(&mut h, 56, disk_guid);
    put(&mut h, 72, &entries_lba.to_le_bytes());
    put(&mut h, 80, &(ENTRIES as u32).to_le_bytes());
    put(&mut h, 84, &(ENTRY_SIZE as u32).to_le_bytes());
    put(&mut h, 88, &entries_crc.to_le_bytes());
    let crc = crc32fast::hash(&h);
    put(&mut h, 16, &crc.to_le_bytes());
    h
}

pub fn gpt(
    total_sectors: u64,
    first: u64,
    last: u64,
    seed: &[u8],
    name: &str,
) -> (Vec<u8>, Vec<u8>) {
    let mut entries = vec![0u8; (ENTRIES * ENTRY_SIZE) as usize];
    put(&mut entries, 0, &ESP_TYPE);
    put(&mut entries, 16, &guid(seed, "esp"));
    put(&mut entries, 32, &first.to_le_bytes());
    put(&mut entries, 40, &last.to_le_bytes());
    for (i, u) in name.encode_utf16().take(36).enumerate() {
        put(&mut entries, 56 + i * 2, &u.to_le_bytes());
    }
    let crc = crc32fast::hash(&entries);
    let disk = guid(seed, "disk");
    let last_lba = total_sectors - 1;
    let last_usable = last_lba - 1 - ENTRY_SECTORS;
    let mut head = vec![0u8; ((2 + ENTRY_SECTORS) * SECTOR) as usize];
    head[446 + 1..446 + 4].copy_from_slice(&[0x00, 0x02, 0x00]);
    head[446 + 4] = 0xee;
    head[446 + 5..446 + 8].copy_from_slice(&[0xff, 0xff, 0xff]);
    put(&mut head, 446 + 8, &1u32.to_le_bytes());
    put(&mut head, 446 + 12, &(last_lba.min(u32::MAX as u64) as u32).to_le_bytes());
    head[510] = 0x55;
    head[511] = 0xaa;
    put(&mut head, SECTOR as usize, &header(&disk, 1, last_lba, 2, last_usable, crc));
    put(&mut head, (2 * SECTOR) as usize, &entries);
    let mut tail = entries;
    tail.resize(((ENTRY_SECTORS + 1) * SECTOR) as usize, 0);
    let backup = header(&disk, last_lba, 1, last_lba - ENTRY_SECTORS, last_usable, crc);
    put(&mut tail, (ENTRY_SECTORS * SECTOR) as usize, &backup);
    (head, tail)
}

const FAT_RESERVED: u64 = 32;
const FAT_DATE: u16 = ((2026 - 1980) << 9) | (1 << 5) | 1;

fn short_name(name: &str) -> Result<[u8; 11]> {
    let (base, ext) = name.split_once('.').unwrap_or((name, ""));
    ensure!(
        (1..=8).contains(&base.len())
            && ext.len() <= 3
            && !ext.contains('.')
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-~!#$%&".contains(&b)),
        "ESP name {name} is not an 8.3 name"
    );
    let mut out = [b' '; 11];
    for (d, s) in out.iter_mut().zip(base.bytes()) {
        *d = s.to_ascii_uppercase();
    }
    for (d, s) in out[8..].iter_mut().zip(ext.bytes()) {
        *d = s.to_ascii_uppercase();
    }
    Ok(out)
}

fn dir_entry(name: &[u8; 11], attr: u8, cluster: u32, size: u32) -> [u8; 32] {
    let mut e = [0u8; 32];
    e[..11].copy_from_slice(name);
    e[11] = attr;
    for at in [16, 18, 24] {
        put(&mut e, at, &FAT_DATE.to_le_bytes());
    }
    put(&mut e, 20, &((cluster >> 16) as u16).to_le_bytes());
    put(&mut e, 26, &(cluster as u16).to_le_bytes());
    put(&mut e, 28, &size.to_le_bytes());
    e
}

enum FatNode<'a> {
    Dir(Vec<(String, FatNode<'a>)>),
    File(&'a [u8]),
}

fn insert<'a>(dir: &mut Vec<(String, FatNode<'a>)>, path: &[&str], data: &'a [u8]) -> Result<()> {
    let (first, rest) = path.split_first().context("empty ESP path")?;
    let name = first.to_ascii_uppercase();
    if rest.is_empty() {
        ensure!(!dir.iter().any(|(n, _)| *n == name), "ESP path {name} given twice");
        dir.push((name, FatNode::File(data)));
        return Ok(());
    }
    if !dir.iter().any(|(n, _)| *n == name) {
        dir.push((name.clone(), FatNode::Dir(Vec::new())));
    }
    match dir.iter_mut().find(|(n, _)| *n == name) {
        Some((_, FatNode::Dir(children))) => insert(children, rest, data),
        _ => anyhow::bail!("ESP path {name} is a file and a folder"),
    }
}

struct FatWriter<'a> {
    img: &'a mut [u8],
    cluster_bytes: usize,
    data_at: usize,
    fat_at: usize,
    fat_bytes: usize,
    next: u32,
    clusters: u32,
}

impl FatWriter<'_> {
    fn alloc(&mut self, bytes: usize) -> Result<u32> {
        let n = bytes.div_ceil(self.cluster_bytes).max(1) as u32;
        let first = self.next;
        ensure!(first + n <= self.clusters + 2, "the ESP is too small");
        for c in first..first + n {
            let v = if c + 1 == first + n { 0x0fff_ffff } else { c + 1 };
            for copy in 0..2 {
                let at = self.fat_at + copy * self.fat_bytes + c as usize * 4;
                self.img[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        self.next += n;
        Ok(first)
    }

    fn at(&self, cluster: u32) -> usize {
        self.data_at + (cluster as usize - 2) * self.cluster_bytes
    }

    fn write_dir(
        &mut self,
        own: u32,
        parent: u32,
        children: &[(String, FatNode)],
        root_label: Option<&[u8; 11]>,
    ) -> Result<()> {
        let mut entries: Vec<[u8; 32]> = Vec::new();
        match root_label {
            Some(label) => entries.push(dir_entry(label, 0x08, 0, 0)),
            None => {
                entries.push(dir_entry(b".          ", 0x10, own, 0));
                entries.push(dir_entry(b"..         ", 0x10, parent, 0));
            }
        }
        let mut subdirs = Vec::new();
        for (name, node) in children {
            let sn = short_name(name)?;
            match node {
                FatNode::File(data) => {
                    let c = self.alloc(data.len())?;
                    let at = self.at(c);
                    self.img[at..at + data.len()].copy_from_slice(data);
                    let size = u32::try_from(data.len()).context("ESP file over 4 GiB")?;
                    entries.push(dir_entry(&sn, 0x20, if data.is_empty() { 0 } else { c }, size));
                }
                FatNode::Dir(grand) => {
                    let c = self.alloc((grand.len() + 3) * 32)?;
                    entries.push(dir_entry(&sn, 0x10, c, 0));
                    subdirs.push((c, grand));
                }
            }
        }
        let at = self.at(own);
        for (i, e) in entries.iter().enumerate() {
            self.img[at + i * 32..at + i * 32 + 32].copy_from_slice(e);
        }
        for (c, grand) in subdirs {
            self.write_dir(c, if root_label.is_some() { 0 } else { own }, grand, None)?;
        }
        Ok(())
    }
}

pub fn fat(size: u64, files: &[(&str, &[u8])], label: &str, hidden: u32) -> Result<Vec<u8>> {
    let total = size / SECTOR;
    let spc = [64u64, 32, 16, 8, 4, 2, 1].into_iter().find(|&s| total / s >= 70_000).unwrap_or(1);
    let mut fat_sectors = 1;
    let clusters = loop {
        let clusters = (total - FAT_RESERVED - 2 * fat_sectors) / spc;
        let need = ((clusters + 2) * 4).div_ceil(SECTOR);
        if need <= fat_sectors {
            break clusters;
        }
        fat_sectors = need;
    };
    ensure!(clusters >= 65_525, "the ESP is too small for FAT32 ({clusters} clusters)");
    let mut img = vec![0u8; size as usize];
    let mut vol = [b' '; 11];
    for (d, s) in vol.iter_mut().zip(label.bytes()) {
        *d = s.to_ascii_uppercase();
    }
    let vol_id = u32::from_le_bytes(guid(label.as_bytes(), "fat")[..4].try_into().unwrap());
    let mut boot = [0u8; 512];
    boot[..3].copy_from_slice(&[0xeb, 0x58, 0x90]);
    put(&mut boot, 3, b"MSWIN4.1");
    put(&mut boot, 11, &(SECTOR as u16).to_le_bytes());
    boot[13] = spc as u8;
    put(&mut boot, 14, &(FAT_RESERVED as u16).to_le_bytes());
    boot[16] = 2;
    boot[21] = 0xf8;
    put(&mut boot, 24, &32u16.to_le_bytes());
    put(&mut boot, 26, &64u16.to_le_bytes());
    put(&mut boot, 28, &hidden.to_le_bytes());
    put(&mut boot, 32, &u32::try_from(total)?.to_le_bytes());
    put(&mut boot, 36, &(fat_sectors as u32).to_le_bytes());
    put(&mut boot, 44, &2u32.to_le_bytes());
    put(&mut boot, 48, &1u16.to_le_bytes());
    put(&mut boot, 50, &6u16.to_le_bytes());
    boot[64] = 0x80;
    boot[66] = 0x29;
    put(&mut boot, 67, &vol_id.to_le_bytes());
    put(&mut boot, 71, &vol);
    put(&mut boot, 82, b"FAT32   ");
    boot[510] = 0x55;
    boot[511] = 0xaa;
    let fat_at = (FAT_RESERVED * SECTOR) as usize;
    let fat_bytes = (fat_sectors * SECTOR) as usize;
    for copy in 0..2 {
        let at = fat_at + copy * fat_bytes;
        img[at..at + 4].copy_from_slice(&0x0fff_fff8u32.to_le_bytes());
        img[at + 4..at + 8].copy_from_slice(&0x0fff_ffffu32.to_le_bytes());
    }
    let mut tree = Vec::new();
    for (path, data) in files {
        let parts: Vec<&str> = path.trim_matches('/').split('/').collect();
        insert(&mut tree, &parts, data)?;
    }
    let mut w = FatWriter {
        img: &mut img,
        cluster_bytes: (spc * SECTOR) as usize,
        data_at: fat_at + 2 * fat_bytes,
        fat_at,
        fat_bytes,
        next: 2,
        clusters: clusters as u32,
    };
    let root = w.alloc((tree.len() + 1) * 32)?;
    w.write_dir(root, 0, &tree, Some(&vol))?;
    let used = w.next - 2;
    let mut info = [0u8; 512];
    put(&mut info, 0, &0x4161_5252u32.to_le_bytes());
    put(&mut info, 484, &0x6141_7272u32.to_le_bytes());
    put(&mut info, 488, &(clusters as u32 - used).to_le_bytes());
    put(&mut info, 492, &(used + 2).to_le_bytes());
    put(&mut info, 508, &0xaa55_0000u32.to_le_bytes());
    for (sector, data) in [(0, &boot), (1, &info), (6, &boot), (7, &info)] {
        img[sector * 512..sector * 512 + 512].copy_from_slice(data);
    }
    Ok(img)
}

pub fn raw(uki: &[u8]) -> Result<Vec<u8>> {
    let boot = format!("EFI/BOOT/{}", boot_file_name(uki)?);
    let esp_size = esp_bytes(uki.len() as u64);
    let esp = fat(esp_size, &[(&boot, uki)], "IB-BOOT", ESP_START_LBA as u32)?;
    let first = ESP_START_LBA;
    let last = first + esp_size / SECTOR - 1;
    let total = (last + 1 + ENTRY_SECTORS + 1).next_multiple_of(MIB / SECTOR);
    let seed = Sha256::digest(uki);
    let (head, tail) = gpt(total, first, last, &seed, "inference-bench");
    let mut disk = vec![0u8; (total * SECTOR) as usize];
    disk[..head.len()].copy_from_slice(&head);
    disk[(first * SECTOR) as usize..((last + 1) * SECTOR) as usize].copy_from_slice(&esp);
    let at = disk.len() - tail.len();
    disk[at..].copy_from_slice(&tail);
    ensure!((disk.len() as u64).is_multiple_of(MIB), "disk size is not MiB aligned");
    Ok(disk)
}

pub const QCOW_CLUSTER_BITS: u32 = 16;

pub fn qcow2(raw: &[u8]) -> Vec<u8> {
    let cs = 1usize << QCOW_CLUSTER_BITS;
    let per_table = cs / 8;
    let per_block = cs / 2;
    let guest_clusters = raw.len().div_ceil(cs);
    let used: Vec<usize> = (0..guest_clusters)
        .filter(|&i| raw[i * cs..((i + 1) * cs).min(raw.len())].iter().any(|&b| b != 0))
        .collect();
    let l1_size = guest_clusters.div_ceil(per_table).max(1);
    let l1_clusters = (l1_size * 8).div_ceil(cs);
    let mut l2_index: Vec<usize> = used.iter().map(|&g| g / per_table).collect();
    l2_index.dedup();
    let fixed = 1 + l1_clusters + l2_index.len() + used.len();
    let (mut rt_clusters, mut rb_clusters) = (1, 1);
    loop {
        let total = fixed + rt_clusters + rb_clusters;
        let rb = total.div_ceil(per_block);
        let rt = (rb * 8).div_ceil(cs);
        if rb == rb_clusters && rt == rt_clusters {
            break;
        }
        rb_clusters = rb;
        rt_clusters = rt;
    }
    let l1_at = 1;
    let rt_at = l1_at + l1_clusters;
    let rb_at = rt_at + rt_clusters;
    let l2_at = rb_at + rb_clusters;
    let data_at = l2_at + l2_index.len();
    let host_clusters = data_at + used.len();
    let mut out = vec![0u8; host_clusters * cs];
    let be64 = |b: &mut [u8], at: usize, v: u64| b[at..at + 8].copy_from_slice(&v.to_be_bytes());
    let be32 = |b: &mut [u8], at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_be_bytes());
    out[0..4].copy_from_slice(b"QFI\xfb");
    be32(&mut out, 4, 3);
    be32(&mut out, 20, QCOW_CLUSTER_BITS);
    be64(&mut out, 24, raw.len() as u64);
    be32(&mut out, 36, l1_size as u32);
    be64(&mut out, 40, (l1_at * cs) as u64);
    be64(&mut out, 48, (rt_at * cs) as u64);
    be32(&mut out, 56, rt_clusters as u32);
    be32(&mut out, 96, 4);
    be32(&mut out, 100, 104);
    const COPIED: u64 = 1 << 63;
    for (n, &l1) in l2_index.iter().enumerate() {
        be64(&mut out, l1_at * cs + l1 * 8, ((l2_at + n) * cs) as u64 | COPIED);
    }
    for (n, &g) in used.iter().enumerate() {
        let host = data_at + n;
        let table = l2_index.iter().position(|&l| l == g / per_table).unwrap();
        be64(&mut out, (l2_at + table) * cs + (g % per_table) * 8, (host * cs) as u64 | COPIED);
        let src = &raw[g * cs..((g + 1) * cs).min(raw.len())];
        out[host * cs..host * cs + src.len()].copy_from_slice(src);
    }
    for b in 0..rb_clusters {
        be64(&mut out, rt_at * cs + b * 8, ((rb_at + b) * cs) as u64);
    }
    for c in 0..host_clusters {
        let at = rb_at * cs + c * 2;
        out[at..at + 2].copy_from_slice(&1u16.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn read_guest(q: &[u8], off: usize, len: usize) -> Vec<u8> {
        let be64 = |at: usize| u64::from_be_bytes(q[at..at + 8].try_into().unwrap());
        let cs = 1usize << u32::from_be_bytes(q[20..24].try_into().unwrap());
        let l1 = be64(40) as usize;
        (off..off + len)
            .map(|o| {
                let (c, within) = (o / cs, o % cs);
                let l2 = be64(l1 + (c / (cs / 8)) * 8) & !(1 << 63);
                if l2 == 0 {
                    return 0;
                }
                let d = be64(l2 as usize + (c % (cs / 8)) * 8) & !(1 << 63);
                if d == 0 { 0 } else { q[d as usize + within] }
            })
            .collect()
    }

    #[test]
    fn qcow2_reads_back_the_raw_image_and_skips_zero_clusters() {
        let mut raw = vec![0u8; 5 << 20];
        raw[3] = 1;
        raw[(2 << 20) + 70_000] = 9;
        raw[(5 << 20) - 1] = 7;
        let q = qcow2(&raw);
        assert_eq!(&q[..4], b"QFI\xfb");
        assert_eq!(q.len(), 8 * 65536);
        for (off, len) in [(0, 8), ((2 << 20) + 69_990, 20), ((5 << 20) - 4, 4), (1 << 20, 4)] {
            assert_eq!(read_guest(&q, off, len), raw[off..off + len], "at {off}");
        }
    }

    #[test]
    fn gpt_headers_carry_valid_crcs_and_point_at_each_other() {
        let total = 4096;
        let (head, tail) = gpt(total, 2048, 4000, b"seed", "inference-bench");
        let h = &head[512..604];
        let mut z = h.to_vec();
        z[16..20].fill(0);
        assert_eq!(crc32fast::hash(&z), u32::from_le_bytes(h[16..20].try_into().unwrap()));
        assert_eq!(&head[510..512], &[0x55, 0xaa]);
        assert_eq!(head[446 + 4], 0xee);
        let backup = &tail[tail.len() - 512..tail.len() - 512 + 92];
        assert_eq!(&backup[..8], b"EFI PART");
        assert_eq!(u64::from_le_bytes(backup[24..32].try_into().unwrap()), total - 1);
        assert_eq!(u64::from_le_bytes(h[32..40].try_into().unwrap()), total - 1);
        assert_eq!(&head[1024..1040], &ESP_TYPE);
        assert_eq!(&tail[..128], &head[1024..1152]);
    }

    #[test]
    fn the_esp_is_fat32_and_holds_the_boot_file() {
        let data: Vec<u8> = (0..3u32 << 20).map(|i| (i % 251) as u8).collect();
        let img = fat(64 << 20, &[("EFI/BOOT/BOOTX64.EFI", &data)], "ib-boot", 2048).unwrap();
        let fs = fatfs::FileSystem::new(Cursor::new(img), fatfs::FsOptions::new()).unwrap();
        assert_eq!(fs.fat_type(), fatfs::FatType::Fat32);
        assert_eq!(fs.volume_label(), "IB-BOOT");
        let mut f = fs.root_dir().open_file("EFI/BOOT/BOOTX64.EFI").unwrap();
        let mut back = Vec::new();
        std::io::Read::read_to_end(&mut f, &mut back).unwrap();
        assert_eq!(back, data);
    }

    #[test]
    fn long_names_are_refused_on_the_esp() {
        assert!(fat(64 << 20, &[("EFI/BOOT/inference-bench.efi", b"x")], "x", 0).is_err());
        assert_eq!(&short_name("bootx64.efi").unwrap(), b"BOOTX64 EFI");
    }

    #[test]
    fn the_esp_grows_with_the_uki() {
        assert_eq!(esp_bytes(31 << 20), 64 << 20);
        assert_eq!(esp_bytes(240 << 20), 278 << 20);
    }
}
