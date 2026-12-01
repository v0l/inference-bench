use anyhow::{Result, ensure};

pub const SCN_DATA_READ: u32 = 0x4000_0040;

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

#[derive(Debug, Clone, PartialEq)]
pub struct Section {
    pub name: String,
    pub vaddr: u32,
    pub vsize: u32,
    pub raw_off: u32,
    pub raw_size: u32,
}

struct Layout {
    sections_at: usize,
    count: usize,
    headers_size: usize,
    section_align: u32,
    file_align: u32,
    size_of_image_at: usize,
}

fn layout(pe: &[u8]) -> Result<Layout> {
    ensure!(pe.len() > 0x40 && &pe[..2] == b"MZ", "the UKI stub is not a PE file");
    let at = u32_at(pe, 0x3c) as usize;
    ensure!(pe.len() > at + 24 && &pe[at..at + 4] == b"PE\0\0", "the UKI stub has no PE header");
    let count = u16_at(pe, at + 6) as usize;
    let opt_size = u16_at(pe, at + 20) as usize;
    let opt = at + 24;
    ensure!(u16_at(pe, opt) == 0x20b, "the UKI stub is not PE32+");
    Ok(Layout {
        sections_at: opt + opt_size,
        count,
        headers_size: u32_at(pe, opt + 60) as usize,
        section_align: u32_at(pe, opt + 32),
        file_align: u32_at(pe, opt + 36),
        size_of_image_at: opt + 56,
    })
}

pub fn machine(pe: &[u8]) -> Result<u16> {
    layout(pe)?;
    Ok(u16_at(pe, u32_at(pe, 0x3c) as usize + 4))
}

pub fn sections(pe: &[u8]) -> Result<Vec<Section>> {
    let l = layout(pe)?;
    Ok((0..l.count)
        .map(|i| {
            let s = l.sections_at + i * 40;
            let name = String::from_utf8_lossy(&pe[s..s + 8]).trim_end_matches('\0').to_string();
            Section {
                name,
                vaddr: u32_at(pe, s + 12),
                vsize: u32_at(pe, s + 8),
                raw_off: u32_at(pe, s + 20),
                raw_size: u32_at(pe, s + 16),
            }
        })
        .collect())
}

pub fn section_data<'a>(pe: &'a [u8], name: &str) -> Option<&'a [u8]> {
    let s = sections(pe).ok()?.into_iter().find(|s| s.name == name)?;
    pe.get(s.raw_off as usize..(s.raw_off + s.vsize.min(s.raw_size)) as usize)
}

pub fn add_sections(stub: &[u8], add: &[(&str, &[u8])]) -> Result<Vec<u8>> {
    let l = layout(stub)?;
    let end_of_table = l.sections_at + (l.count + add.len()) * 40;
    ensure!(
        end_of_table <= l.headers_size,
        "the UKI stub has no room for {} more section headers",
        add.len()
    );
    let existing = sections(stub)?;
    for (name, _) in add {
        ensure!(name.len() <= 8, "section name {name} is longer than 8 bytes");
        ensure!(
            !existing.iter().any(|s| s.name == *name),
            "the UKI stub already has a {name} section"
        );
    }
    let mut out = stub.to_vec();
    let mut vaddr = existing
        .iter()
        .map(|s| s.vaddr + s.vsize.max(s.raw_size))
        .max()
        .unwrap_or(0)
        .next_multiple_of(l.section_align);
    let mut raw = existing
        .iter()
        .map(|s| s.raw_off + s.raw_size)
        .max()
        .unwrap_or(0)
        .max(stub.len() as u32)
        .next_multiple_of(l.file_align);
    out.resize(raw as usize, 0);
    for (i, (name, data)) in add.iter().enumerate() {
        let size = u32::try_from(data.len())?;
        let raw_size = size.next_multiple_of(l.file_align);
        let h = l.sections_at + (l.count + i) * 40;
        out[h..h + 40].fill(0);
        out[h..h + name.len()].copy_from_slice(name.as_bytes());
        put32(&mut out, h + 8, size);
        put32(&mut out, h + 12, vaddr);
        put32(&mut out, h + 16, raw_size);
        put32(&mut out, h + 20, raw);
        put32(&mut out, h + 36, SCN_DATA_READ);
        out.extend_from_slice(data);
        out.resize((raw + raw_size) as usize, 0);
        vaddr = (vaddr + size).next_multiple_of(l.section_align);
        raw += raw_size;
    }
    let pe_at = u32_at(stub, 0x3c) as usize;
    let n = (l.count + add.len()) as u16;
    out[pe_at + 6..pe_at + 8].copy_from_slice(&n.to_le_bytes());
    put32(&mut out, l.size_of_image_at, vaddr);
    put32(&mut out, pe_at + 24 + 64, 0);
    Ok(out)
}

#[cfg(test)]
pub mod fake {
    pub fn stub() -> Vec<u8> {
        let mut b = vec![0u8; 0x600];
        b[..2].copy_from_slice(b"MZ");
        b[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        b[0x40..0x44].copy_from_slice(b"PE\0\0");
        b[0x46..0x48].copy_from_slice(&1u16.to_le_bytes());
        b[0x54..0x56].copy_from_slice(&240u16.to_le_bytes());
        let opt = 0x58;
        b[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        b[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        b[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
        b[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes());
        b[opt + 60..opt + 64].copy_from_slice(&0x600u32.to_le_bytes());
        let s = opt + 240;
        b[s..s + 5].copy_from_slice(b".text");
        b[s + 8..s + 12].copy_from_slice(&0x10u32.to_le_bytes());
        b[s + 12..s + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        b[s + 16..s + 20].copy_from_slice(&0x200u32.to_le_bytes());
        b[s + 20..s + 24].copy_from_slice(&0x400u32.to_le_bytes());
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn added_sections_follow_the_stub_aligned_and_read_back() {
        let kernel = vec![7u8; 0x1234];
        let pe = add_sections(
            &fake::stub(),
            &[(".cmdline", b"console=ttyS0\0"), (".linux", &kernel), (".initrd", b"cpio")],
        )
        .unwrap();
        let s = sections(&pe).unwrap();
        assert_eq!(
            s.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
            [".text", ".cmdline", ".linux", ".initrd"]
        );
        for w in s.windows(2) {
            assert!(w[1].vaddr >= w[0].vaddr + w[0].vsize && w[1].vaddr % 0x1000 == 0);
            assert!(w[1].raw_off >= w[0].raw_off + w[0].raw_size && w[1].raw_off % 0x200 == 0);
        }
        assert_eq!(section_data(&pe, ".linux").unwrap(), kernel.as_slice());
        assert_eq!(section_data(&pe, ".cmdline").unwrap(), b"console=ttyS0\0");
        let last = s.last().unwrap();
        let opt = 0x58;
        assert_eq!(u32_at(&pe, opt + 56), (last.vaddr + last.vsize).next_multiple_of(0x1000));
        assert_eq!(pe.len() as u32, last.raw_off + last.raw_size);
    }

    #[test]
    fn a_duplicate_section_or_a_non_pe_stub_is_refused() {
        assert!(add_sections(&fake::stub(), &[(".text", b"x")]).is_err());
        assert!(
            add_sections(
                b"not a pe at all, not a pe at all, not a pe at all, not a pe at all",
                &[]
            )
            .is_err()
        );
    }
}
