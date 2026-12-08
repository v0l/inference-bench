use anyhow::{Context, Result, bail};
use cudarc::driver::CudaContext;
use specrt::diskio::{DirectFile, ReadAt};
use specrt::storage::{DiskReading, MachineProfile, NamedPath};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const GIB: usize = 1 << 30;
const COPY_SIZES: [usize; 3] = [1 << 20, 18_874_368, 64 << 20];
const READ_SIZE: usize = 18_874_368;
const READ_DEPTHS: [usize; 3] = [1, 4, 16];
const BIG: usize = 16 << 20;

fn all(name: &str) -> Vec<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().enumerate().filter(|(_, a)| *a == name).filter_map(|(i, _)| args.get(i + 1).cloned()).collect()
}

fn arg(name: &str) -> Option<String> {
    all(name).into_iter().next()
}

fn flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}

fn list(name: &str, default: &[usize]) -> Vec<usize> {
    match arg(name) {
        Some(v) => v.split(',').map(|x| x.trim().parse().expect("number")).collect(),
        None => default.to_vec(),
    }
}

fn copies(ordinal: usize, sizes: &[usize], runs: usize, found: &mut MachineProfile) -> Result<()> {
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
            if size >= BIG {
                let slot = if pin { &mut found.pinned_h2d_gbs } else { &mut found.pageable_h2d_gbs };
                *slot = Some(slot.map_or(mean, |old: f64| old.max(mean)));
            }
        }
    }
    Ok(())
}

fn device_copy(ordinal: usize, runs: usize, found: &mut MachineProfile) -> Result<()> {
    let ctx = CudaContext::new(ordinal)?;
    let stream = ctx.new_stream()?;
    let half = GIB;
    let src = stream.alloc_zeros::<u8>(half)?;
    let mut dst = stream.alloc_zeros::<u8>(half)?;
    let mut best = 0.0f64;
    for run in 0..=runs {
        let started = Instant::now();
        for _ in 0..8 {
            stream.memcpy_dtod(&src, &mut dst)?;
        }
        stream.synchronize()?;
        if run > 0 {
            let moved = 2.0 * 8.0 * half as f64;
            best = best.max(moved / started.elapsed().as_secs_f64() / 1e9);
        }
    }
    println!("d2d on card copy_bytes={half} gpu={ordinal} read+write GB/s best={best:.1}");
    found.vram_gbs = Some(best);
    Ok(())
}

fn read_file(file: &Arc<DirectFile>, size: usize, depth: usize, bytes_each: usize) -> Result<(f64, f64, f64)> {
    let len = file.len()? as usize;
    anyhow::ensure!(len > 2 * size, "{len} bytes is too small to read {size} byte blocks");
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
    Ok(((lat.len() * size) as f64 / secs / 1e9, p50, p99))
}

fn probe_dir(dir: &Path, mb: usize) -> Result<DiskReading> {
    let file = specrt::storage::largest_file(dir, 4).with_context(|| format!("no file under {}", dir.display()))?;
    let handle = Arc::new(DirectFile::open(&file)?);
    println!("file {} len={} direct={}", file.display(), handle.len()?, handle.is_direct());
    let mut best = (0.0, 0.0);
    for depth in READ_DEPTHS {
        let (gbs, p50, p99) = read_file(&handle, READ_SIZE, depth, mb << 20)?;
        println!("direct read {} read_bytes={READ_SIZE} qd={depth} GB/s={gbs:.2} p50_ms={p50:.2} p99_ms={p99:.2}", dir.display());
        if gbs > best.0 {
            best = (gbs, p50);
        }
    }
    Ok(DiskReading { file, gbs: best.0, latency_ms: best.1 })
}

fn context_overhead(fixture: &Path, found: &mut MachineProfile) -> Result<()> {
    let json = std::fs::read_to_string(fixture.join("config.json")).with_context(|| fixture.display().to_string())?;
    let mut spec = specrt::spec::Spec::from_hf_config(&json)?;
    spec.name = "hostbench-overhead".into();
    spec.repo = fixture.display().to_string();
    let max_ctx = 64;
    let rt = specrt::runtime::Runtime::load(&spec, max_ctx)?;
    let pages = max_ctx.div_ceil(specrt::codegen::PAGE);
    let kv = ((pages + 1) * specrt::runtime::kv_block_bytes(&spec, 2) / 2) as u64;
    let activations = specrt::storage::prefill_activation_bytes(&spec, max_ctx);
    let overhead = rt.device_bytes.saturating_sub(rt.weight_bytes + kv + activations);
    println!("engine fixed overhead on card: device_bytes={} weights={} kv={kv} activations={activations} overhead={overhead}", rt.device_bytes, rt.weight_bytes);
    found.tiny_fixture_overhead_bytes.insert(0, overhead);
    Ok(())
}

fn run_gpu_phase(ordinal: usize, runs: usize, profile: &Path) -> Result<()> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
    anyhow::ensure!(visible == ordinal.to_string(), "the GPU phase runs under gpu-run {ordinal} only, CUDA_VISIBLE_DEVICES is {visible:?}");
    let ordinal = 0;
    let mut found = MachineProfile::default();
    copies(ordinal, &COPY_SIZES, runs, &mut found)?;
    device_copy(ordinal, runs, &mut found)?;
    if let Some(f) = arg("--fixture") {
        context_overhead(Path::new(&f), &mut found)?;
    }
    let mut stored = MachineProfile::load(profile)?.unwrap_or_default();
    stored.merge(&found);
    stored.save(profile)
}

fn locked_gpu_phase(ordinal: usize, runs: usize, profile: &Path) -> Result<()> {
    let helper = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default().join(".agents/bin/gpu-run");
    let me = std::env::current_exe()?;
    let status = std::process::Command::new(helper)
        .args([ordinal.to_string().as_str(), "--min-free", "2000", "--"])
        .arg(me)
        .args(["--gpu-phase", &ordinal.to_string(), "--runs", &runs.to_string(), "--profile-path"])
        .arg(profile)
        .args(arg("--fixture").map(|f| vec!["--fixture".to_string(), f]).unwrap_or_default())
        .status()
        .context("starting gpu-run")?;
    anyhow::ensure!(status.success(), "the GPU phase failed: {status}");
    Ok(())
}

fn main() -> Result<()> {
    let runs: usize = arg("--runs").map(|v| v.parse()).transpose()?.unwrap_or(3);
    let profile_path = arg("--profile-path").map(PathBuf::from).unwrap_or_else(MachineProfile::default_path);
    if let Some(g) = arg("--gpu-phase") {
        let ordinal: usize = g.parse()?;
        anyhow::ensure!(ordinal != 0, "GPU 0 is the display card, never measured");
        return run_gpu_phase(ordinal, runs, &profile_path);
    }
    if flag("--profile") {
        let mut found = MachineProfile { host: std::env::var("HOSTNAME").unwrap_or_default(), ..Default::default() };
        let paths = all("--path").iter().map(|p| NamedPath::parse(p)).collect::<Result<Vec<_>>>()?;
        let mb: usize = arg("--read-mb").map(|v| v.parse()).transpose()?.unwrap_or(1024);
        let disks = specrt::storage::measure_disks(&paths, arg("--nvme-tier").as_deref(), &|d| probe_dir(d, mb), &specrt::sessions::available_bytes)?;
        found.merge(&disks);
        let mut stored = MachineProfile::load(&profile_path)?.unwrap_or_default();
        stored.merge(&found);
        stored.save(&profile_path)?;
        if let Some(g) = arg("--gpu") {
            let ordinal: usize = g.parse()?;
            if ordinal == 0 {
                bail!("GPU 0 is the display card, never measured");
            }
            locked_gpu_phase(ordinal, runs, &profile_path)?;
        }
        println!("profile written to {}", profile_path.display());
        return Ok(());
    }
    let ordinal: usize = arg("--gpu").map(|v| v.parse()).transpose()?.unwrap_or(1);
    let mut found = MachineProfile::default();
    if arg("--copies").is_some() {
        copies(ordinal, &list("--copies", &[]), runs, &mut found)?;
    }
    if let Some(p) = arg("--file") {
        let file = Arc::new(DirectFile::open(Path::new(&p))?);
        let sizes = list("--read-sizes", &[1 << 20, 4 << 20, 18_874_368]);
        let depths = list("--depths", &[1, 2, 4, 8, 16, 32]);
        let mb: usize = arg("--read-mb").map(|v| v.parse()).transpose()?.unwrap_or(4096);
        println!("file {p} len={} direct={}", file.len()?, file.is_direct());
        for &size in &sizes {
            for &depth in &depths {
                let (gbs, p50, p99) = read_file(&file, size, depth, mb << 20)?;
                println!("nvme direct read_bytes={size} qd={depth} GB/s={gbs:.2} p50_ms={p50:.2} p99_ms={p99:.2}");
            }
        }
    }
    Ok(())
}
