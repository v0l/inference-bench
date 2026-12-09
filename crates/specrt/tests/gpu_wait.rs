use cudarc::driver::{LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use specrt::spec::WaitMode;
use std::time::{Duration, Instant};

const BUSY_NS: u64 = 400_000_000;

const KERNEL: &str = r#"
extern "C" __global__ void busy(unsigned long long ns) {
    unsigned long long start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - start < ns);
}
"#;

fn thread_cpu() -> Duration {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) }, 0);
    Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
}

fn cpu_share_while_waiting(wait: WaitMode) -> f64 {
    let ctx = specrt::hardware::cuda_context(0).unwrap();
    specrt::hardware::set_wait(&ctx, wait).unwrap();
    let stream = ctx.new_stream().unwrap();
    let module = ctx.load_module(compile_ptx(KERNEL).unwrap()).unwrap();
    let busy = module.load_function("busy").unwrap();
    let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1, 1, 1), shared_mem_bytes: 0 };
    let ns = BUSY_NS;
    unsafe { stream.launch_builder(&busy).arg(&ns).launch(cfg) }.unwrap();
    let cpu = thread_cpu();
    let wall = Instant::now();
    stream.synchronize().unwrap();
    let waited = wall.elapsed();
    let used = thread_cpu() - cpu;
    assert!(waited >= Duration::from_millis(300), "the kernel finished early: {waited:?}");
    used.as_secs_f64() / waited.as_secs_f64()
}

#[test]
fn blocking_wait_sleeps_while_the_gpu_works() {
    if !specrt::hardware::cuda_present() || specrt::hardware::skip_without_nvrtc() || specrt::hardware::cuda_context(0).is_err() {
        return;
    }
    let spin = cpu_share_while_waiting(WaitMode::Spin);
    let block = cpu_share_while_waiting(WaitMode::Block);
    eprintln!("cpu share while waiting: spin {spin:.3} block {block:.3}");
    assert!(spin > 0.8, "a spinning wait should hold the core, used {spin:.3}");
    assert!(block < 0.1, "a blocking wait should sleep, used {block:.3}");
}
