use std::io::{self, Read, Seek, SeekFrom, Write};

pub const ESP_TYPE: Guid =
    Guid::from_fields(0xC12A7328, 0xF81F, 0x11D2, [0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E, 0xC9, 0x3B]);
pub const LINUX_DATA: Guid =
    Guid::from_fields(0x0FC63DAF, 0x8483, 0x4772, [0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47, 0x7D, 0xE4]);

const SIGNATURE: &[u8; 8] = b"EFI PART";
const ENTRIES: u32 = 128;
const ENTRY_SIZE: u32 = 128;
const HEADER_SIZE: u32 = 92;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Guid(pub [u8; 16]);

impl Guid {
    pub const fn from_fields(a: u32, b: u16, c: u16, d: [u8; 8]) -> Self {
        let a = a.to_le_bytes();
        let b = b.to_le_bytes();
        let c = c.to_le_bytes();
        Guid([
            a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5],
            d[6], d[7],
        ])
    }

    pub fn parse(text: &str) -> Option<Self> {
        let hex: String = text.trim().chars().filter(|c| *c != '-').collect();
        if hex.len() != 32 || text.trim().len() != 36 {
            return None;
        }
        let byte = |i: usize| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok();
        let mut raw = [0u8; 16];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = byte(i)?;
        }
        let a = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let b = u16::from_be_bytes([raw[4], raw[5]]);
        let c = u16::from_be_bytes([raw[6], raw[7]]);
        let mut d = [0u8; 8];
        d.copy_from_slice(&raw[8..]);
        Some(Self::from_fields(a, b, c, d))
    }

    pub fn random() -> io::Result<Self> {
        let mut g = [0u8; 16];
        std::fs::File::open("/dev/urandom")?.read_exact(&mut g)?;
        g[7] = (g[7] & 0x0f) | 0x40;
        g[8] = (g[8] & 0x3f) | 0x80;
        Ok(Guid(g))
    }

    pub fn is_zero(&self) -> bool {
        self.0 == [0; 16]
    }
}

impl std::fmt::Display for Guid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let g = &self.0;
        write!(
            f,
            "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            u32::from_le_bytes([g[0], g[1], g[2], g[3]]),
            u16::from_le_bytes([g[4], g[5]]),
            u16::from_le_bytes([g[6], g[7]]),
            g[8],
            g[9],
            g[10],
            g[11],
            g[12],
            g[13],
            g[14],
            g[15]
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Partition {
    pub number: u32,
    pub kind: Guid,
    pub unique: Guid,
    pub first: u64,
    pub last: u64,
    pub name: String,
}

impl Partition {
    pub fn offset(&self, sector: u64) -> u64 {
        self.first * sector
    }

    pub fn len(&self, sector: u64) -> u64 {
        (self.last + 1 - self.first) * sector
    }

    pub fn is_empty(&self) -> bool {
        self.last < self.first
    }
}

pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

pub fn read<D: Read + Seek>(disk: &mut D, sector: u64) -> io::Result<Vec<Partition>> {
    let mut header = vec![0u8; sector as usize];
    disk.seek(SeekFrom::Start(sector))?;
    disk.read_exact(&mut header)?;
    if &header[..8] != SIGNATURE {
        return Err(bad("no GPT header"));
    }
    let size = u32_at(&header, 12) as usize;
    if !(HEADER_SIZE as usize..=sector as usize).contains(&size) {
        return Err(bad(format!("GPT header size {size}")));
    }
    let mut check = header[..size].to_vec();
    check[16..20].fill(0);
    if crc32(&check) != u32_at(&header, 16) {
        return Err(bad("GPT header checksum mismatch"));
    }
    let (lba, count, entry) = (u64_at(&header, 72), u32_at(&header, 80), u32_at(&header, 84));
    if !(128..=4096).contains(&entry) || count > 4096 {
        return Err(bad(format!("GPT entry layout {count} x {entry}")));
    }
    let mut table = vec![0u8; (count * entry) as usize];
    disk.seek(SeekFrom::Start(lba * sector))?;
    disk.read_exact(&mut table)?;
    if crc32(&table) != u32_at(&header, 88) {
        return Err(bad("GPT partition table checksum mismatch"));
    }
    Ok(table
        .chunks(entry as usize)
        .enumerate()
        .filter_map(|(i, e)| {
            let kind = Guid(e[..16].try_into().unwrap());
            if kind.is_zero() {
                return None;
            }
            let units: Vec<u16> = e[56..128]
                .chunks(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .take_while(|u| *u != 0)
                .collect();
            Some(Partition {
                number: i as u32 + 1,
                kind,
                unique: Guid(e[16..32].try_into().unwrap()),
                first: u64_at(e, 32),
                last: u64_at(e, 40),
                name: String::from_utf16_lossy(&units),
            })
        })
        .collect())
}

fn entries(parts: &[Partition]) -> Vec<u8> {
    let mut table = vec![0u8; (ENTRIES * ENTRY_SIZE) as usize];
    for p in parts {
        let at = (p.number as usize - 1) * ENTRY_SIZE as usize;
        let e = &mut table[at..at + ENTRY_SIZE as usize];
        e[..16].copy_from_slice(&p.kind.0);
        e[16..32].copy_from_slice(&p.unique.0);
        e[32..40].copy_from_slice(&p.first.to_le_bytes());
        e[40..48].copy_from_slice(&p.last.to_le_bytes());
        for (i, u) in p.name.encode_utf16().take(36).enumerate() {
            e[56 + i * 2..58 + i * 2].copy_from_slice(&u.to_le_bytes());
        }
    }
    table
}

fn header(
    sector: u64,
    mine: u64,
    other: u64,
    total: u64,
    disk: Guid,
    table_lba: u64,
    table_crc: u32,
) -> Vec<u8> {
    let table_sectors = (ENTRIES * ENTRY_SIZE) as u64 / sector;
    let mut h = vec![0u8; sector as usize];
    h[..8].copy_from_slice(SIGNATURE);
    h[8..12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
    h[12..16].copy_from_slice(&HEADER_SIZE.to_le_bytes());
    h[24..32].copy_from_slice(&mine.to_le_bytes());
    h[32..40].copy_from_slice(&other.to_le_bytes());
    h[40..48].copy_from_slice(&(2 + table_sectors).to_le_bytes());
    h[48..56].copy_from_slice(&(total - 2 - table_sectors).to_le_bytes());
    h[56..72].copy_from_slice(&disk.0);
    h[72..80].copy_from_slice(&table_lba.to_le_bytes());
    h[80..84].copy_from_slice(&ENTRIES.to_le_bytes());
    h[84..88].copy_from_slice(&ENTRY_SIZE.to_le_bytes());
    h[88..92].copy_from_slice(&table_crc.to_le_bytes());
    let crc = crc32(&h[..HEADER_SIZE as usize]);
    h[16..20].copy_from_slice(&crc.to_le_bytes());
    h
}

pub fn first_usable(sector: u64) -> u64 {
    2 + (ENTRIES * ENTRY_SIZE) as u64 / sector
}

pub fn last_usable(total: u64, sector: u64) -> u64 {
    total - 2 - (ENTRIES * ENTRY_SIZE) as u64 / sector
}

pub fn write<D: Write + Seek>(
    disk: &mut D,
    total: u64,
    sector: u64,
    guid: Guid,
    parts: &[Partition],
) -> io::Result<()> {
    for p in parts {
        if p.number == 0
            || p.number > ENTRIES
            || p.first < first_usable(sector)
            || p.last > last_usable(total, sector)
            || p.is_empty()
        {
            return Err(bad(format!("partition {} does not fit the disk", p.number)));
        }
    }
    let mut mbr = vec![0u8; sector as usize];
    mbr[446 + 4] = 0xEE;
    mbr[446 + 2] = 0x02;
    mbr[446 + 5..446 + 8].fill(0xFF);
    mbr[446 + 8..446 + 12].copy_from_slice(&1u32.to_le_bytes());
    mbr[446 + 12..446 + 16]
        .copy_from_slice(&((total - 1).min(u32::MAX as u64) as u32).to_le_bytes());
    mbr[510] = 0x55;
    mbr[511] = 0xAA;
    let table = entries(parts);
    let crc = crc32(&table);
    let table_sectors = table.len() as u64 / sector;
    let backup_table = total - 1 - table_sectors;
    let writes = [
        (0, mbr),
        (sector, header(sector, 1, total - 1, total, guid, 2, crc)),
        (2 * sector, table.clone()),
        (backup_table * sector, table),
        ((total - 1) * sector, header(sector, total - 1, 1, total, guid, backup_table, crc)),
    ];
    for (at, bytes) in writes {
        disk.seek(SeekFrom::Start(at))?;
        disk.write_all(&bytes)?;
    }
    disk.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn crc32_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn guids_print_and_parse_in_mixed_endian_form() {
        assert_eq!(ESP_TYPE.to_string(), "c12a7328-f81f-11d2-ba4b-00a0c93ec93b");
        assert_eq!(Guid::parse("C12A7328-F81F-11D2-BA4B-00A0C93EC93B"), Some(ESP_TYPE));
        assert_eq!(ESP_TYPE.0[..4], [0x28, 0x73, 0x2A, 0xC1]);
        assert_eq!(Guid::parse("c12a7328f81f11d2ba4b00a0c93ec93b"), None);
    }

    #[test]
    fn a_written_table_reads_back_and_a_damaged_one_is_refused() {
        let total = 8192u64;
        let mut disk = Cursor::new(vec![0u8; (total * 512) as usize]);
        let parts = vec![
            Partition {
                number: 1,
                kind: ESP_TYPE,
                unique: Guid([1; 16]),
                first: 2048,
                last: 4095,
                name: "ESP".into(),
            },
            Partition {
                number: 2,
                kind: LINUX_DATA,
                unique: Guid([2; 16]),
                first: 4096,
                last: last_usable(total, 512),
                name: "ib-data".into(),
            },
        ];
        write(&mut disk, total, 512, Guid([9; 16]), &parts).unwrap();
        assert_eq!(read(&mut disk, 512).unwrap(), parts);
        let bytes = disk.get_ref();
        assert_eq!(&bytes[510..512], &[0x55, 0xAA]);
        assert_eq!(&bytes[((total - 1) * 512) as usize..][..8], SIGNATURE);
        disk.get_mut()[1024 + 56] ^= 1;
        assert!(read(&mut disk, 512).unwrap_err().to_string().contains("table checksum"));
    }

    #[test]
    fn a_partition_past_the_usable_area_is_refused() {
        let mut disk = Cursor::new(vec![0u8; 4096 * 512]);
        let p = Partition {
            number: 1,
            kind: ESP_TYPE,
            unique: Guid([1; 16]),
            first: 2048,
            last: 4095,
            name: String::new(),
        };
        assert!(write(&mut disk, 4096, 512, Guid::default(), &[p]).is_err());
    }
}
