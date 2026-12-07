use anyhow::{Context, Result};
use cudarc::driver::CudaContext;
use specrt::diskio::{DirectFile, ReadAt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const GIB: usize = 1 << 30;

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn list(name: &str, default: &[usize]) -> Vec<usize> {
    match arg(name) {
        Some(v) => v.split(',').map(|x| x.trim().parse().expect("number")).collect(),
        None => default.to_vec(),
    }
}

fn copies(ordinal: usize, sizes: &[usize], runs: usize, found: &mut specrt::storage::MachineProfile) -> Result<()> {
    let ctx = CudaContext::new(ordinal)?;
    let stream = ctx.new_stream()?;
    let total = 2 * GIB;
    let mut pinned = unsafe { ctx.alloc_pinned_with_flags::<u8>(total, 0) }?;
    pinned.as_mut_slice()?.fill(1);
    let mut pageable = vec![1u8; total];
    pageable.iter_mut().step_by(4096).for_each(|b| *b = 2);
    let dev = stream.alloc_zeros::<u8>(total)?;
    let (ptr, _sync) = {
        use cudarc::driver::DevicePtr;
        dev.device_ptr(&stream)
    };
    for &size in sizes {
        let n = total / size;
        for (label, pin) in [("pinned", true), ("pageable", false)] {
            let mut rates = Vec::new();
            for run in 0..=runs {
                let started = Instant::now();
                for i in 0..n {
                    let at = i * size;
                    let src: &[u8] = if pin { &pinned.as_slice()?[at..at + size] } else { &pageable[at..at + size] };
                    unsafe { cudarc::driver::result::memcpy_htod_async(ptr + at as u64, src, stream.cu_stream()) }?;
                    if !pin {
                        stream.synchronize()?;
                    }
                }
                stream.synchronize()?;
                if run > 0 {
                    rates.push((n * size) as f64 / started.elapsed().as_secs_f64() / 1e9);
                }
            }
            let mean = rates.iter().sum::<f64>() / rates.len() as f64;
            let lo = rates.iter().cloned().fold(f64::MAX, f64::min);
            let hi = rates.iter().cloned().fold(0.0, f64::max);
            println!("h2d {label} copy_bytes={size} gpu={ordinal} GB/s mean={mean:.2} min={lo:.2} max={hi:.2}");
            if size >= 16 << 20 {
                let slot = if pin { &mut found.pinned_h2d_gbs } else { &mut found.pageable_h2d_gbs };
                *slot = Some(slot.map_or(mean, |old: f64| old.max(mean)));
            }
        }
    }
    Ok(())
}

fn reads(path: &Path, sizes: &[usize], depths: &[usize], bytes_each: usize, found: &mut specrt::storage::MachineProfile) -> Result<()> {
    let file = Arc::new(DirectFile::open(path)?);
    let len = file.len()? as usize;
    println!("file {} len={} direct={}", path.display(), len, file.is_direct());
    for &size in sizes {
        for &depth in depths {
            let reads = (bytes_each / size).max(depth);
            let next = Arc::new(AtomicUsize::new(0));
            let started = Instant::now();
            let handles: Vec<_> = (0..depth)
                .map(|t| {
                    let file = file.clone();
                    let next = next.clone();
                    std::thread::spawn(move || -> Result<Vec<f64>> {
                        let mut raw = vec![0u8; size + 4096];
                        let skew = raw.as_ptr() as usize % 4096;
                        let start = if skew == 0 { 0 } else { 4096 - skew };
                        let mut lat = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= reads {
                                break;
                            }
                            let mix = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((t as u64) << 7);
                            let slots = (len - size) / 4096;
                            let offset = (mix % slots as u64) * 4096;
                            let s = Instant::now();
                            file.read_at(&mut raw[start..start + size], offset)?;
                            lat.push(s.elapsed().as_secs_f64() * 1e3);
                        }
                        Ok(lat)
                    })
                })
                .collect();
            let mut lat = Vec::new();
            for h in handles {
                lat.extend(h.join().expect("thread")?);
            }
            let secs = started.elapsed().as_secs_f64();
            lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p50 = lat[lat.len() / 2];
            let p99 = lat[lat.len() * 99 / 100];
            let gbs = (lat.len() * size) as f64 / secs / 1e9;
            if size >= 16 << 20 {
                let best = found.disks.iter_mut().find(|d| d.path == path.display().to_string());
                match best {
                    Some(d) if d.read_gbs >= gbs => {}
                    Some(d) => {
                        d.read_gbs = gbs;
                        d.latency_ms = p50;
                    }
                    None => found.disks.push(specrt::storage::tier::DiskProfile { path: path.display().to_string(), read_gbs: gbs, latency_ms: p50 }),
                }
            }
            if size >= 16 << 20 && !std::env::args().any(|a| a == "--not-nvme-tier") && found.nvme_read_gbs.is_none_or(|old| gbs > old) {
                found.nvme_read_gbs = Some(gbs);
                found.nvme_latency_ms = Some(p50);
                found.nvme_path = Some(path.display().to_string());
            }
            println!("nvme direct read_bytes={size} qd={depth} reads={} GB/s={gbs:.2} p50_ms={p50:.2} p99_ms={p99:.2}", lat.len());
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let ordinal: usize = arg("--gpu").map(|v| v.parse()).transpose()?.unwrap_or(1);
    let runs: usize = arg("--runs").map(|v| v.parse()).transpose()?.unwrap_or(5);
    let mut found = specrt::storage::MachineProfile::default();
    if arg("--copies").is_some() {
        copies(ordinal, &list("--copies", &[]), runs, &mut found)?;
    }
    if let Some(p) = arg("--file") {
        let sizes = list("--read-sizes", &[1 << 20, 4 << 20, 18_874_368]);
        let depths = list("--depths", &[1, 2, 4, 8, 16, 32]);
        let mb: usize = arg("--read-mb").map(|v| v.parse()).transpose()?.unwrap_or(4096);
        reads(&PathBuf::from(&p), &sizes, &depths, mb << 20, &mut found).with_context(|| format!("reading {p}"))?;
    }
    if std::env::args().any(|a| a == "--profile") || arg("--profile-path").is_some() {
        let path = arg("--profile-path").map(PathBuf::from).unwrap_or_else(specrt::storage::MachineProfile::default_path);
        let mut stored = specrt::storage::MachineProfile::load(&path)?.unwrap_or_default();
        found.host = std::env::var("HOSTNAME").unwrap_or_default();
        stored.merge(&found);
        stored.save(&path)?;
        println!("profile written to {}", path.display());
    }
    Ok(())
}
