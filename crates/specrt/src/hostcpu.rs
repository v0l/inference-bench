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
    let cpus = std::thread::available_parallelism().context("how many CPUs this process may use")?.get();
    let running = running_tasks();
    let threads = free_threads(cpus, running.unwrap_or(0));
    tracing::info!(cpus, running, threads, "host kernel threads");
    rayon::ThreadPoolBuilder::new().num_threads(threads).thread_name(|i| format!("host-kernel-{i}")).build().context("starting the host kernel threads")
}

pub fn fill(y: &mut [f32], value: impl Fn(usize) -> f32 + Sync) {
    if rayon::current_thread_index().is_none() {
        return y.iter_mut().enumerate().for_each(|(i, v)| *v = value(i));
    }
    y.par_iter_mut().enumerate().for_each(|(i, v)| *v = value(i));
}

pub fn gemm(x: &[f32], rows: usize, cin: usize, w: &[f32], cout: usize, y: &mut [f32]) {
    unsafe {
        matrixmultiply::sgemm(rows, cin, cout, 1.0, x.as_ptr(), cin as isize, 1, w.as_ptr(), 1, cin as isize, 0.0, y.as_mut_ptr(), cout as isize, 1);
    }
}
