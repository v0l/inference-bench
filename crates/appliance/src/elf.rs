use anyhow::{Result, bail, ensure};

pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;
const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_INTERP: u32 = 3;
const DT_NEEDED: u64 = 1;
const DT_STRTAB: u64 = 5;
const DT_RPATH: u64 = 15;
const DT_RUNPATH: u64 = 29;

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Elf {
    pub machine: u16,
    pub interp: Option<String>,
    pub needed: Vec<String>,
    pub rpath: Vec<String>,
    pub runpath: Vec<String>,
}

pub fn is_elf(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x7fELF")
}

fn u16_at(b: &[u8], at: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(
        b.get(at..at + 2).ok_or_else(|| anyhow::anyhow!("ELF truncated"))?.try_into()?,
    ))
}

fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        b.get(at..at + 4).ok_or_else(|| anyhow::anyhow!("ELF truncated"))?.try_into()?,
    ))
}

fn u64_at(b: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(
        b.get(at..at + 8).ok_or_else(|| anyhow::anyhow!("ELF truncated"))?.try_into()?,
    ))
}

fn c_str(b: &[u8], at: usize) -> Result<String> {
    let tail = b.get(at..).ok_or_else(|| anyhow::anyhow!("ELF string out of range"))?;
    let end = tail.iter().position(|c| *c == 0).unwrap_or(tail.len());
    Ok(String::from_utf8_lossy(&tail[..end]).into_owned())
}

struct Segment {
    kind: u32,
    offset: u64,
    vaddr: u64,
    filesz: u64,
}

pub fn parse(b: &[u8]) -> Result<Elf> {
    ensure!(is_elf(b), "not an ELF file");
    ensure!(
        b.get(4) == Some(&2) && b.get(5) == Some(&1),
        "only 64-bit little endian ELF is supported"
    );
    let machine = u16_at(b, 18)?;
    let phoff = u64_at(b, 32)? as usize;
    let phentsize = u16_at(b, 54)? as usize;
    let phnum = u16_at(b, 56)? as usize;
    let mut segs = Vec::with_capacity(phnum);
    for i in 0..phnum {
        let at = phoff + i * phentsize;
        segs.push(Segment {
            kind: u32_at(b, at)?,
            offset: u64_at(b, at + 8)?,
            vaddr: u64_at(b, at + 16)?,
            filesz: u64_at(b, at + 32)?,
        });
    }
    let mut elf = Elf { machine, ..Elf::default() };
    if let Some(s) = segs.iter().find(|s| s.kind == PT_INTERP) {
        elf.interp = Some(c_str(b, s.offset as usize)?);
    }
    let Some(dynamic) = segs.iter().find(|s| s.kind == PT_DYNAMIC) else { return Ok(elf) };
    let mut entries = Vec::new();
    let mut at = dynamic.offset as usize;
    while at + 16 <= (dynamic.offset + dynamic.filesz) as usize {
        let (tag, val) = (u64_at(b, at)?, u64_at(b, at + 8)?);
        if tag == 0 {
            break;
        }
        entries.push((tag, val));
        at += 16;
    }
    let Some(strtab) = entries.iter().find(|(t, _)| *t == DT_STRTAB).map(|(_, v)| *v) else {
        bail!("ELF dynamic section has no string table")
    };
    let strtab_off = segs
        .iter()
        .find(|s| s.kind == PT_LOAD && strtab >= s.vaddr && strtab < s.vaddr + s.filesz)
        .map(|s| strtab - s.vaddr + s.offset)
        .ok_or_else(|| anyhow::anyhow!("ELF string table is not in a loaded segment"))?;
    for (tag, val) in entries {
        let s = || c_str(b, (strtab_off + val) as usize);
        let split = |s: String| {
            s.split(':').filter(|p| !p.is_empty()).map(str::to_string).collect::<Vec<_>>()
        };
        match tag {
            DT_NEEDED => elf.needed.push(s()?),
            DT_RPATH => elf.rpath.extend(split(s()?)),
            DT_RUNPATH => elf.runpath.extend(split(s()?)),
            _ => {}
        }
    }
    Ok(elf)
}

pub fn section<'a>(b: &'a [u8], name: &str) -> Result<Option<&'a [u8]>> {
    ensure!(is_elf(b), "not an ELF file");
    ensure!(
        b.get(4) == Some(&2) && b.get(5) == Some(&1),
        "only 64-bit little endian ELF is supported"
    );
    let shoff = u64_at(b, 40)? as usize;
    let shentsize = u16_at(b, 58)? as usize;
    let shnum = u16_at(b, 60)? as usize;
    let shstrndx = u16_at(b, 62)? as usize;
    let header = |i: usize| -> Result<(u32, usize, usize)> {
        let at = shoff + i * shentsize;
        Ok((u32_at(b, at)?, u64_at(b, at + 24)? as usize, u64_at(b, at + 32)? as usize))
    };
    ensure!(shstrndx < shnum, "ELF section name table index out of range");
    let (_, names_off, _) = header(shstrndx)?;
    for i in 0..shnum {
        let (name_at, off, size) = header(i)?;
        if c_str(b, names_off + name_at as usize)? == name {
            return Ok(Some(
                b.get(off..off + size).ok_or_else(|| anyhow::anyhow!("ELF section {name} truncated"))?,
            ));
        }
    }
    Ok(None)
}

#[cfg(test)]
pub mod fake {
    use super::*;

    pub fn build(
        machine: u16,
        interp: Option<&str>,
        needed: &[&str],
        rpath: &[&str],
        runpath: &[&str],
    ) -> Vec<u8> {
        let mut strtab = vec![0u8];
        let mut add = |s: &str| {
            let at = strtab.len() as u64;
            strtab.extend(s.as_bytes());
            strtab.push(0);
            at
        };
        let mut dyns: Vec<(u64, u64)> = needed.iter().map(|n| (DT_NEEDED, add(n))).collect();
        if !rpath.is_empty() {
            dyns.push((DT_RPATH, add(&rpath.join(":"))));
        }
        if !runpath.is_empty() {
            dyns.push((DT_RUNPATH, add(&runpath.join(":"))));
        }
        let interp_off = 64 + 56 * 3;
        let interp_bytes: Vec<u8> =
            interp.map(|i| [i.as_bytes(), &[0]].concat()).unwrap_or_default();
        let strtab_off = interp_off + interp_bytes.len();
        let dyn_off = (strtab_off + strtab.len()).next_multiple_of(8);
        dyns.push((DT_STRTAB, 0x1000 + strtab_off as u64));
        dyns.push((0, 0));
        let total = dyn_off + dyns.len() * 16;
        let mut b = vec![0u8; total];
        b[..4].copy_from_slice(b"\x7fELF");
        b[4] = 2;
        b[5] = 1;
        b[6] = 1;
        b[16..18].copy_from_slice(&3u16.to_le_bytes());
        b[18..20].copy_from_slice(&machine.to_le_bytes());
        b[32..40].copy_from_slice(&64u64.to_le_bytes());
        b[54..56].copy_from_slice(&56u16.to_le_bytes());
        b[56..58].copy_from_slice(&3u16.to_le_bytes());
        let mut ph = |i: usize, kind: u32, off: usize, vaddr: u64, size: usize| {
            let at = 64 + i * 56;
            b[at..at + 4].copy_from_slice(&kind.to_le_bytes());
            b[at + 8..at + 16].copy_from_slice(&(off as u64).to_le_bytes());
            b[at + 16..at + 24].copy_from_slice(&vaddr.to_le_bytes());
            b[at + 32..at + 40].copy_from_slice(&(size as u64).to_le_bytes());
        };
        ph(0, PT_LOAD, 0, 0x1000, total);
        ph(1, PT_DYNAMIC, dyn_off, 0x1000 + dyn_off as u64, dyns.len() * 16);
        ph(2, if interp.is_some() { PT_INTERP } else { 0 }, interp_off, 0, interp_bytes.len());
        b[interp_off..interp_off + interp_bytes.len()].copy_from_slice(&interp_bytes);
        b[strtab_off..strtab_off + strtab.len()].copy_from_slice(&strtab);
        for (i, (t, v)) in dyns.iter().enumerate() {
            let at = dyn_off + i * 16;
            b[at..at + 8].copy_from_slice(&t.to_le_bytes());
            b[at + 8..at + 16].copy_from_slice(&v.to_le_bytes());
        }
        b
    }

    pub fn relocatable(sections: &[(&str, &[u8])]) -> Vec<u8> {
        let mut names = vec![0u8];
        let mut name_at = Vec::new();
        for n in sections.iter().map(|s| s.0).chain([".shstrtab"]) {
            name_at.push(names.len() as u32);
            names.extend(n.as_bytes());
            names.push(0);
        }
        let mut b = vec![0u8; 64];
        let mut placed = vec![(0u32, 0usize, 0usize)];
        for (i, (_, data)) in sections.iter().enumerate() {
            placed.push((name_at[i], b.len(), data.len()));
            b.extend(*data);
        }
        placed.push((name_at[sections.len()], b.len(), names.len()));
        b.extend(&names);
        let shoff = b.len().next_multiple_of(8);
        b.resize(shoff, 0);
        for (name, off, size) in &placed {
            let mut h = [0u8; 64];
            h[0..4].copy_from_slice(&name.to_le_bytes());
            h[24..32].copy_from_slice(&(*off as u64).to_le_bytes());
            h[32..40].copy_from_slice(&(*size as u64).to_le_bytes());
            b.extend(h);
        }
        b[..4].copy_from_slice(b"\x7fELF");
        b[4] = 2;
        b[5] = 1;
        b[6] = 1;
        b[16..18].copy_from_slice(&1u16.to_le_bytes());
        b[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
        b[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
        b[58..60].copy_from_slice(&64u16.to_le_bytes());
        b[60..62].copy_from_slice(&(placed.len() as u16).to_le_bytes());
        b[62..64].copy_from_slice(&((placed.len() - 1) as u16).to_le_bytes());
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpreter_needed_rpath_and_runpath_are_read() {
        let b = fake::build(
            EM_X86_64,
            Some("/lib64/ld-linux-x86-64.so.2"),
            &["libz.so.1", "libc.so.6"],
            &["/opt/a:/opt/b"],
            &["$ORIGIN/../lib"],
        );
        let e = parse(&b).unwrap();
        assert_eq!(e.machine, EM_X86_64);
        assert_eq!(e.interp.as_deref(), Some("/lib64/ld-linux-x86-64.so.2"));
        assert_eq!(e.needed, ["libz.so.1", "libc.so.6"]);
        assert_eq!(e.rpath, ["/opt/a", "/opt/b"]);
        assert_eq!(e.runpath, ["$ORIGIN/../lib"]);
    }

    #[test]
    fn this_test_binary_parses_like_the_host_loader_sees_it() {
        let me = std::fs::read(std::env::current_exe().unwrap()).unwrap();
        let e = parse(&me).unwrap();
        assert!(e.needed.iter().any(|n| n.starts_with("libc.so")), "{e:?}");
        assert!(e.interp.is_some());
        assert!(parse(b"#!/bin/sh\n").is_err());
    }

    #[test]
    fn a_named_section_is_found_in_a_relocatable_object() {
        let b = fake::relocatable(&[(".text", b"\x90\x90"), (".modinfo", b"name=x\0")]);
        assert_eq!(section(&b, ".modinfo").unwrap(), Some(&b"name=x\0"[..]));
        assert_eq!(section(&b, ".text").unwrap(), Some(&b"\x90\x90"[..]));
        assert_eq!(section(&b, ".data").unwrap(), None);
    }
}
