use specrt::spec::WaitMode;
use std::time::{Duration, Instant};

const HOLD: Duration = Duration::from_millis(400);

unsafe extern "C" fn hold(_: *mut std::ffi::c_void) {
    std::thread::sleep(HOLD);
}

fn thread_cpu() -> Duration {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) }, 0);
    Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
}

fn cpu_share_while_waiting(wait: WaitMode) -> f64 {
    let ctx = specrt::hardware::cuda_context(0).unwrap();
    specrt::hardware::set_wait(&ctx, wait).unwrap();
    let stream = ctx.new_stream().unwrap();
    let busy = ctx.new_stream().unwrap();
    unsafe { cudarc::driver::sys::cuLaunchHostFunc(busy.cu_stream(), Some(hold), std::ptr::null_mut()).result().unwrap() };
    let done = busy.record_event(None).unwrap();
    stream.wait(&done).unwrap();
    let cpu = thread_cpu();
    let wall = Instant::now();
    stream.synchronize().unwrap();
    let waited = wall.elapsed();
    let used = thread_cpu() - cpu;
    assert!(waited >= Duration::from_millis(300), "the wait finished early: {waited:?}");
    used.as_secs_f64() / waited.as_secs_f64()
}

#[test]
fn blocking_wait_sleeps_while_the_gpu_works() {
    if !specrt::hardware::cuda_present() || specrt::hardware::cuda_context(0).is_err() {
        return;
    }
    let spin = cpu_share_while_waiting(WaitMode::Spin);
    let block = cpu_share_while_waiting(WaitMode::Block);
    eprintln!("cpu share while waiting: spin {spin:.3} block {block:.3}");
    assert!(spin > 0.8, "a spinning wait should hold the core, used {spin:.3}");
    assert!(block < 0.1, "a blocking wait should sleep, used {block:.3}");
}
