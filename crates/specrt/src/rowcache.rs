use anyhow::{Context, Result};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub trait RowSource: Send + Sync + 'static {
    fn rows(&self) -> usize;
    fn row_bytes(&self) -> usize;
    fn read_row(&self, id: usize, out: &mut [u8]) -> Result<()>;
}

impl RowSource for Box<dyn RowSource> {
    fn rows(&self) -> usize {
        (**self).rows()
    }
    fn row_bytes(&self) -> usize {
        (**self).row_bytes()
    }
    fn read_row(&self, id: usize, out: &mut [u8]) -> Result<()> {
        (**self).read_row(id, out)
    }
}

pub struct FileRows {
    map: memmap2::Mmap,
    rows: usize,
    row_bytes: usize,
}

impl FileRows {
    pub fn open(path: &std::path::Path, rows: usize, row_bytes: usize) -> Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let map = unsafe { memmap2::Mmap::map(&file)? };
        anyhow::ensure!(map.len() == rows * row_bytes, "{} holds {} bytes, expected {rows} rows of {row_bytes}", path.display(), map.len());
        Ok(FileRows { map, rows, row_bytes })
    }
}

impl RowSource for FileRows {
    fn rows(&self) -> usize {
        self.rows
    }
    fn row_bytes(&self) -> usize {
        self.row_bytes
    }
    fn read_row(&self, id: usize, out: &mut [u8]) -> Result<()> {
        out.copy_from_slice(&self.map[id * self.row_bytes..(id + 1) * self.row_bytes]);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RowCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub prefetched: u64,
    pub read_bytes: u64,
}

impl RowCacheStats {
    pub fn plus(&self, o: &RowCacheStats) -> RowCacheStats {
        RowCacheStats { hits: self.hits + o.hits, misses: self.misses + o.misses, prefetched: self.prefetched + o.prefetched, read_bytes: self.read_bytes + o.read_bytes }
    }

    pub fn ratio(&self) -> f64 {
        let t = self.hits + self.misses;
        if t == 0 { 1.0 } else { self.hits as f64 / t as f64 }
    }
}

#[derive(Default)]
struct Inner {
    rows: HashMap<usize, (Box<[u8]>, u64)>,
    order: BTreeMap<u64, usize>,
    counts: HashMap<usize, u64>,
    pinned: HashSet<usize>,
    tick: u64,
}

impl Inner {
    fn touch(&mut self, id: usize) {
        self.tick += 1;
        let tick = self.tick;
        if let Some((_, t)) = self.rows.get_mut(&id) {
            self.order.remove(t);
            *t = tick;
            self.order.insert(tick, id);
        }
    }

    fn insert(&mut self, id: usize, data: Box<[u8]>, cap: usize) {
        if cap == 0 || self.rows.contains_key(&id) {
            return;
        }
        while self.rows.len() >= cap {
            let Some((&t, &victim)) = self.order.iter().find(|(_, id)| !self.pinned.contains(id)) else { return };
            self.order.remove(&t);
            self.rows.remove(&victim);
        }
        self.tick += 1;
        self.order.insert(self.tick, id);
        self.rows.insert(id, (data, self.tick));
    }
}

pub struct RowCache<S: RowSource> {
    src: S,
    cap: usize,
    inner: Mutex<Inner>,
    hits: AtomicU64,
    misses: AtomicU64,
    prefetched: AtomicU64,
    read_bytes: AtomicU64,
}

impl<S: RowSource> RowCache<S> {
    pub fn new(src: S, cache_bytes: u64) -> Self {
        let cap = (cache_bytes / src.row_bytes().max(1) as u64) as usize;
        RowCache { src, cap, inner: Mutex::new(Inner::default()), hits: 0.into(), misses: 0.into(), prefetched: 0.into(), read_bytes: 0.into() }
    }

    pub fn capacity_rows(&self) -> usize {
        self.cap
    }

    pub fn stats(&self) -> RowCacheStats {
        RowCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            prefetched: self.prefetched.load(Ordering::Relaxed),
            read_bytes: self.read_bytes.load(Ordering::Relaxed),
        }
    }

    fn clamp(&self, id: i32) -> usize {
        usize::try_from(id).ok().filter(|r| *r < self.src.rows()).unwrap_or(0)
    }

    pub fn gather(&self, ids: &[i32], out: &mut Vec<u8>) -> Result<()> {
        let rb = self.src.row_bytes();
        out.clear();
        out.resize(ids.len() * rb, 0);
        let mut missing: Vec<(usize, usize)> = Vec::new();
        {
            let mut g = self.inner.lock().expect("row cache lock");
            for (i, &raw) in ids.iter().enumerate() {
                let id = self.clamp(raw);
                *g.counts.entry(id).or_default() += 1;
                if let Some((data, _)) = g.rows.get(&id) {
                    out[i * rb..(i + 1) * rb].copy_from_slice(data);
                    g.touch(id);
                    self.hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    missing.push((i, id));
                }
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let mut seen: HashMap<usize, usize> = HashMap::new();
        let mut first: Vec<usize> = Vec::new();
        for &(i, id) in &missing {
            seen.entry(id).or_insert_with(|| {
                first.push(id);
                i
            });
        }
        self.misses.fetch_add(missing.len() as u64, Ordering::Relaxed);
        let read = |&id: &usize| -> Result<Box<[u8]>> {
            let mut row = vec![0u8; rb];
            self.src.read_row(id, &mut row)?;
            Ok(row.into())
        };
        let rows: Vec<Box<[u8]>> = first.par_iter().with_max_len(1).map(read).collect::<Result<_>>()?;
        self.read_bytes.fetch_add((rows.len() * rb) as u64, Ordering::Relaxed);
        let mut g = self.inner.lock().expect("row cache lock");
        for (id, row) in first.iter().zip(rows) {
            let i = seen[id];
            out[i * rb..(i + 1) * rb].copy_from_slice(&row);
            g.insert(*id, row, self.cap);
        }
        for (i, id) in missing {
            let from = seen[&id];
            if from != i {
                out.copy_within(from * rb..(from + 1) * rb, i * rb);
            }
        }
        Ok(())
    }

    pub fn load(&self, ids: &[usize]) -> Result<()> {
        let rb = self.src.row_bytes();
        for &id in ids {
            let id = id.min(self.src.rows().saturating_sub(1));
            if self.inner.lock().expect("row cache lock").rows.contains_key(&id) {
                continue;
            }
            let mut buf = vec![0u8; rb];
            self.src.read_row(id, &mut buf)?;
            self.read_bytes.fetch_add(rb as u64, Ordering::Relaxed);
            self.prefetched.fetch_add(1, Ordering::Relaxed);
            self.inner.lock().expect("row cache lock").insert(id, buf.into(), self.cap);
        }
        Ok(())
    }

    pub fn prefetch(self: &Arc<Self>, ids: Vec<usize>) -> std::thread::JoinHandle<()> {
        let me = self.clone();
        std::thread::spawn(move || {
            let _ = me.load(&ids);
        })
    }

    pub fn hot_rows(&self, k: usize) -> Vec<usize> {
        let g = self.inner.lock().expect("row cache lock");
        let mut ids: Vec<(u64, usize)> = g.counts.iter().map(|(&id, &n)| (n, id)).collect();
        ids.sort_by_key(|&(n, id)| (std::cmp::Reverse(n), id));
        ids.into_iter().take(k).map(|(_, id)| id).collect()
    }

    pub fn pin_hot(&self, k: usize) -> Result<()> {
        let hot = self.hot_rows(k.min(self.cap / 2));
        self.load(&hot)?;
        self.inner.lock().expect("row cache lock").pinned = hot.into_iter().collect();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    struct Slow {
        delay: Duration,
        reads: Arc<AtomicU64>,
    }

    impl RowSource for Slow {
        fn rows(&self) -> usize {
            1000
        }
        fn row_bytes(&self) -> usize {
            4
        }
        fn read_row(&self, id: usize, out: &mut [u8]) -> Result<()> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(self.delay);
            out.copy_from_slice(&(id as u32).to_le_bytes());
            Ok(())
        }
    }

    #[test]
    fn missing_rows_are_read_at_the_same_time_and_land_in_order() {
        let (c, reads) = cache(30, 100);
        let ids: Vec<i32> = (0..8).chain([3, 3, 0]).collect();
        let mut out = Vec::new();
        let started = Instant::now();
        c.gather(&ids, &mut out).unwrap();
        assert!(started.elapsed() < Duration::from_millis(8 * 30));
        assert_eq!(decode(&out), ids.iter().map(|&i| i as u32).collect::<Vec<_>>());
        assert_eq!((reads.load(Ordering::SeqCst), c.stats().misses), (8, 11));
    }

    fn cache(delay_ms: u64, rows: u64) -> (Arc<RowCache<Slow>>, Arc<AtomicU64>) {
        let reads = Arc::new(AtomicU64::new(0));
        (Arc::new(RowCache::new(Slow { delay: Duration::from_millis(delay_ms), reads: reads.clone() }, rows * 4)), reads)
    }

    fn decode(out: &[u8]) -> Vec<u32> {
        out.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    #[test]
    fn a_table_file_serves_rows_and_refuses_a_wrong_size() {
        let dir = std::env::temp_dir().join(format!("rowfile-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t");
        let bytes: Vec<u8> = (0..10u32).flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&path, &bytes).unwrap();
        let c = RowCache::new(FileRows::open(&path, 10, 4).unwrap(), 0);
        let mut out = Vec::new();
        c.gather(&[7, 2, 99], &mut out).unwrap();
        assert_eq!(decode(&out), vec![7, 2, 0]);
        assert!(FileRows::open(&path, 11, 4).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_repeated_gather_reads_the_source_once() {
        let (c, reads) = cache(0, 16);
        let mut out = Vec::new();
        c.gather(&[3, 7, 3, 9], &mut out).unwrap();
        assert_eq!(decode(&out), vec![3, 7, 3, 9]);
        assert_eq!(reads.load(Ordering::SeqCst), 3);
        c.gather(&[9, 7], &mut out).unwrap();
        assert_eq!(decode(&out), vec![9, 7]);
        assert_eq!(reads.load(Ordering::SeqCst), 3);
        assert_eq!(c.stats().hits, 2);
        assert_eq!(c.stats().read_bytes, 12);
    }

    #[test]
    fn out_of_range_ids_read_row_zero() {
        let (c, _) = cache(0, 4);
        let mut out = Vec::new();
        c.gather(&[-1, 5000], &mut out).unwrap();
        assert_eq!(decode(&out), vec![0, 0]);
    }

    #[test]
    fn the_least_recent_row_leaves_first() {
        let (c, reads) = cache(0, 2);
        let mut out = Vec::new();
        c.gather(&[1], &mut out).unwrap();
        c.gather(&[2], &mut out).unwrap();
        c.gather(&[1], &mut out).unwrap();
        c.gather(&[3], &mut out).unwrap();
        c.gather(&[1], &mut out).unwrap();
        assert_eq!(reads.load(Ordering::SeqCst), 3);
        c.gather(&[2], &mut out).unwrap();
        assert_eq!(reads.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn pinned_hot_rows_survive_a_scan() {
        let (c, reads) = cache(0, 4);
        let mut out = Vec::new();
        for _ in 0..5 {
            c.gather(&[10, 11], &mut out).unwrap();
        }
        c.pin_hot(2).unwrap();
        for id in 100..120 {
            c.gather(&[id], &mut out).unwrap();
        }
        let before = reads.load(Ordering::SeqCst);
        c.gather(&[10, 11], &mut out).unwrap();
        assert_eq!(reads.load(Ordering::SeqCst), before);
    }

    #[test]
    fn a_prefetch_hides_a_slow_source() {
        let (c, reads) = cache(20, 64);
        let ids: Vec<usize> = (0..8).collect();
        c.prefetch(ids.clone()).join().unwrap();
        assert_eq!(reads.load(Ordering::SeqCst), 8);
        let mut out = Vec::new();
        let t = Instant::now();
        let want: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
        c.gather(&want, &mut out).unwrap();
        assert!(t.elapsed() < Duration::from_millis(60), "{:?}", t.elapsed());
        assert_eq!(reads.load(Ordering::SeqCst), 8);
        assert_eq!(c.stats().prefetched, 8);
        assert_eq!(c.stats().misses, 0);
    }

    #[test]
    fn a_zero_capacity_cache_still_returns_rows() {
        let (c, reads) = cache(0, 0);
        let mut out = Vec::new();
        c.gather(&[5, 5], &mut out).unwrap();
        assert_eq!(decode(&out), vec![5, 5]);
        assert_eq!(reads.load(Ordering::SeqCst), 1);
    }
}
