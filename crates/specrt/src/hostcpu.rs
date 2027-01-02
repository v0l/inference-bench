use anyhow::{Context, Result};
use rayon::prelude::*;

pub fn free_threads(cpus: usize, running: usize) -> usize {
    cpus.saturating_sub(running.saturating_sub(1)).max(1)
}

pub fn running_tasks() -> Option<usize> {
    let stat = std::fs::read_to_string("/proc/stat").ok()?;
    stat.lines().find_map(|l| l.strip_prefix("procs_running ")?.trim().parse().ok())
}

pub fn pool() -> Result<rayon::ThreadPool> {
    let cpus = physical_cores().unwrap_or_else(|_| std::thread::available_parallelism().map_or(1, |n| n.get()));
    tracing::info!(cpus, "host kernel threads");
    pool_with(cpus)
}

pub fn physical_cores() -> Result<usize> {
    let stat = std::fs::read_to_string("/proc/cpuinfo").context("reading /proc/cpuinfo")?;
    let cores = stat.lines().filter_map(|l| l.strip_prefix("cpu cores").map(|v| v.trim().trim_start_matches(':').trim())).filter_map(|v| v.parse::<usize>().ok()).next();
    let sockets = stat.lines().filter_map(|l| l.strip_prefix("physical id").map(|v| v.trim().trim_start_matches(':').trim())).filter_map(|v| v.parse::<usize>().ok()).map(|id| id + 1).max();
    match (cores, sockets) {
        (Some(c), Some(s)) => Ok(c * s),
        (Some(c), None) => Ok(c),
        _ => Ok(std::thread::available_parallelism().context("how many CPUs this process may use")?.get()),
    }
}

pub fn pool_with(cpus: usize) -> Result<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new().num_threads(cpus).thread_name(|i| format!("host-kernel-{i}")).build().context("starting the host kernel threads")
}

pub fn fill(y: &mut [f32], value: impl Fn(usize) -> f32 + Sync) {
    if rayon::current_thread_index().is_none() {
        return y.iter_mut().enumerate().for_each(|(i, v)| *v = value(i));
    }
    y.par_iter_mut().enumerate().for_each(|(i, v)| *v = value(i));
}

pub fn gemm(x: &[f32], rows: usize, cin: usize, w: &[f32], cout: usize, y: &mut [f32]) {
    unsafe {
        matrixmultiply::sgemm(rows, cin, cout, 1.0, x.as_ptr(), cin as isize, 1, w.as_ptr(), cin as isize, 1, 0.0, y.as_mut_ptr(), cout as isize, 1);
    }
}

pub fn gemm_t(x: &[f32], rows: usize, cin: usize, w: &[f32], cout: usize, y: &mut [f32]) {
    unsafe {
        matrixmultiply::sgemm(rows, cin, cout, 1.0, x.as_ptr(), cin as isize, 1, w.as_ptr(), 1, cin as isize, 0.0, y.as_mut_ptr(), cout as isize, 1);
    }
}
