pub fn smi_used_bytes() -> Option<u64> {
    inference_bench_core::gpu::memory().first().map(|g| g.used_bytes)
}

#[cfg(feature = "cuda-probe")]
pub fn driver_used_bytes() -> Option<u64> {
    use std::sync::OnceLock;
    if !unsafe { cudarc::driver::sys::is_culib_present() } {
        return None;
    }
    static CTX: OnceLock<Option<std::sync::Arc<cudarc::driver::CudaContext>>> = OnceLock::new();
    let ctx = CTX.get_or_init(|| cudarc::driver::CudaContext::new(0).ok()).as_ref()?;
    ctx.bind_to_thread().ok()?;
    let (free, total) = cudarc::driver::result::mem_get_info().ok()?;
    Some(total.saturating_sub(free) as u64)
}

#[cfg(not(feature = "cuda-probe"))]
pub fn driver_used_bytes() -> Option<u64> {
    None
}

pub fn used_bytes() -> Option<u64> {
    smi_used_bytes().or_else(driver_used_bytes)
}

pub fn smi_total_bytes() -> Option<u64> {
    inference_bench_core::gpu::memory().first().map(|g| g.total_bytes)
}
