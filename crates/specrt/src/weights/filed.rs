use super::{Stacked, padded_mxfp4};
use crate::basalt::Pack;
use crate::diskio::{BLOCK, IoPool, ReadAt, round_up};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FiledKind {
    Trellis,
    Block,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Form {
    Padded,
    Packed { cols: usize },
    Scales { cols: usize },
}

#[derive(Clone)]
pub enum Page {
    Held(Vec<u8>),
    Stored { part: usize, offset: u64, len: usize, form: Form },
}

#[derive(Clone)]
pub struct Component {
    pub per: usize,
    pub row: usize,
    pub pages: Vec<Page>,
}

pub struct FiledStack {
    pub pack: Arc<Pack>,
    pub kind: FiledKind,
    pub components: Vec<Component>,
}

#[derive(Default, Debug)]
pub struct PagesRead {
    pub at: Vec<usize>,
    pub reads: u64,
    pub bytes: u64,
    pub wait_nanos: u64,
}

impl Page {
    pub(super) fn stored(pack: &Pack, bytes: &[u8], form: Form) -> Result<Page> {
        let (part, offset) = pack.locate(bytes).context("expert bytes outside the pack")?;
        Ok(Page::Stored { part, offset, len: bytes.len(), form })
    }

    fn shape(&self, raw: &[u8], out: &mut [u8]) -> Result<()> {
        let form = match self {
            Page::Held(_) => Form::Padded,
            Page::Stored { form, .. } => *form,
        };
        let made;
        let bytes = match form {
            Form::Padded => raw,
            Form::Packed { cols } => {
                made = padded_mxfp4(raw, cols)?.0;
                &made
            }
            Form::Scales { cols } => {
                made = padded_mxfp4(raw, cols)?.1;
                &made
            }
        };
        ensure!(bytes.len() <= out.len(), "an expert page of {} bytes does not fit its {} byte slot", bytes.len(), out.len());
        out[..bytes.len()].copy_from_slice(bytes);
        out[bytes.len()..].fill(0);
        Ok(())
    }

    pub fn write(&self, pack: &Pack, out: &mut [u8]) -> Result<()> {
        match self {
            Page::Held(b) => self.shape(b, out),
            Page::Stored { part, offset, len, .. } => self.shape(pack.bytes_at(*part, *offset, *len)?, out),
        }
    }

    pub fn staged_len(&self, per: usize) -> usize {
        match self {
            Page::Held(_) => round_up(per),
            Page::Stored { offset, len, form, .. } => {
                let head = (*offset % BLOCK as u64) as usize;
                match form {
                    Form::Padded => round_up(head + per.max(*len)),
                    _ => round_up(head + len) + round_up(per),
                }
            }
        }
    }
}

impl Component {
    pub fn len(&self) -> usize {
        self.per * self.pages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn write(&self, pack: &Pack, out: &mut [u8]) -> Result<()> {
        ensure!(out.len() == self.len(), "{} bytes offered for a component of {}", out.len(), self.len());
        for (page, out) in self.pages.iter().zip(out.chunks_mut(self.per.max(1))) {
            page.write(pack, out)?;
        }
        Ok(())
    }

    fn collect(&self, pack: &Pack) -> Result<Vec<u8>> {
        let mut out = vec![0; self.len()];
        self.write(pack, &mut out)?;
        Ok(out)
    }
}

fn halves(b: Vec<u8>) -> Vec<u16> {
    b.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect()
}

pub(super) fn materialize(pack: &Pack, kind: FiledKind, components: &[Component]) -> Result<Stacked> {
    let mut made = components.iter().map(|c| c.collect(pack));
    let mut next = || made.next().context("a stack is missing a component")?;
    Ok(match kind {
        FiledKind::Trellis => Stacked::Trellis { tiles: next()?, slots: halves(next()?), shared: halves(next()?) },
        FiledKind::Block => Stacked::Block { packed: next()?, scales: next()? },
    })
}

impl FiledStack {
    pub fn materialize(&self) -> Result<Stacked> {
        materialize(&self.pack, self.kind, &self.components)
    }
}

pub fn read_pages(pool: &IoPool, files: &[Arc<dyn ReadAt>], pack: &Pack, pages: &[(&Page, usize)], buf: &mut [u8]) -> Result<PagesRead> {
    let need: usize = pages.iter().map(|(p, per)| p.staged_len(*per)).sum();
    ensure!(need <= buf.len(), "{} expert pages need {need} bytes of staging, {} offered", pages.len(), buf.len());
    for &(page, _) in pages {
        if let Page::Stored { part, offset, len, .. } = page {
            pack.bytes_at(*part, *offset, *len)?;
            ensure!(*part < files.len(), "pack part {part} is not open");
        }
    }
    let base = buf.as_mut_ptr();
    let mut read = PagesRead::default();
    let mut spans: HashMap<(usize, u64), usize> = HashMap::new();
    let mut plan = Vec::with_capacity(pages.len());
    let mut tickets = Vec::new();
    let mut at = 0;
    for &(page, per) in pages {
        let staged = page.staged_len(per);
        match page {
            Page::Held(_) => plan.push((at, at, per)),
            Page::Stored { part, offset, len, form } => {
                let head = (*offset % BLOCK as u64) as usize;
                let shared = *form != Form::Padded;
                let raw = match spans.get(&(*part, *offset)) {
                    Some(&raw) if shared => raw,
                    _ => {
                        let from = *offset - head as u64;
                        let take = (round_up(head + len) as u64).min(pack.part_bytes(*part).unwrap_or(0) - from) as usize;
                        tickets.push(unsafe { pool.read(&files[*part], from, base.add(at), take) });
                        read.reads += 1;
                        read.bytes += take as u64;
                        spans.insert((*part, *offset), at + head);
                        at + head
                    }
                };
                let out = if shared { at + round_up(head + len) } else { raw };
                plan.push((raw, out, per));
            }
        }
        at += staged;
    }
    let started = std::time::Instant::now();
    let mut first = Ok(());
    for t in tickets {
        let done = t.wait();
        if first.is_ok() {
            first = done;
        }
    }
    read.wait_nanos = started.elapsed().as_nanos() as u64;
    first?;
    let mut rest = buf;
    let mut used = 0;
    let mut raws: HashMap<usize, &[u8]> = HashMap::new();
    let mut jobs: Vec<(&Page, &[u8], &mut [u8])> = Vec::with_capacity(pages.len());
    for (&(page, _), (raw, out, per)) in pages.iter().zip(plan) {
        let (chunk, tail) = std::mem::take(&mut rest).split_at_mut(page.staged_len(per));
        rest = tail;
        let start = used;
        used += chunk.len();
        read.at.push(out);
        match page {
            Page::Held(b) => jobs.push((page, b, &mut chunk[..per])),
            Page::Stored { len, form: Form::Padded, .. } => chunk[out - start + len..out - start + per].fill(0),
            Page::Stored { len, .. } => {
                let (front, back) = chunk.split_at_mut(out - start);
                let front: &[u8] = front;
                if raw >= start {
                    raws.insert(raw, &front[raw - start..raw - start + len]);
                }
                let source = *raws.get(&raw).context("an expert page was not read")?;
                jobs.push((page, source, &mut back[..per]));
            }
        }
    }
    jobs.into_par_iter().try_for_each(|(page, source, out)| page.shape(source, out))?;
    Ok(read)
}
