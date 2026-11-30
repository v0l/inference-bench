use crate::cli::ServeArgs;
use inference_bench_appliance_init::boot::{self, Prepared};
use inference_bench_appliance_init::run::{STOP, next_signal};
use inference_bench_appliance_init::{say, system};
use inference_bench_core::logging::{LogArgs, init};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

const CRASH_REBOOT_DELAY: Duration = Duration::from_secs(3);

pub fn crash(why: &str) -> ! {
    say!("driver host crashed: {why}; rebooting in {} s", CRASH_REBOOT_DELAY.as_secs());
    std::thread::sleep(CRASH_REBOOT_DELAY);
    say!("reboot");
    system::reboot()
}

fn install_crash_policy() {
    let logged = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        logged(info);
        let thread = std::thread::current().name().unwrap_or("unnamed").to_string();
        let message = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "panic".into());
        let at = info.location().map(|l| l.to_string()).unwrap_or_default();
        crash(&format!("panic in thread {thread} at {at}: {message}"))
    }));
}

fn stop_signal() -> tokio::sync::oneshot::Receiver<libc::c_int> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::Builder::new()
        .name("driver-host-signals".into())
        .spawn(move || {
            loop {
                if let Some(s) = next_signal(Duration::from_secs(1)) {
                    if STOP.contains(&s) {
                        let _ = tx.send(s);
                        return;
                    }
                    if s == libc::SIGUSR1 {
                        say!("SIGUSR1 ignored: the driver host has no server process to restart");
                    }
                }
            }
        })
        .expect("signal thread");
    rx
}

fn log_processes() {
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(2));
        let procs = system::user_processes(std::path::Path::new("/proc"));
        let list: Vec<String> = procs.iter().map(|(pid, argv0)| format!("{pid} {argv0}")).collect();
        say!("user processes: {} ({})", procs.len(), list.join(", "));
    });
}

pub fn run() -> ! {
    let Prepared { settings, config, mut table, port, decode_cpu, gpus } = boot::prepare();
    if table.get("engine_process").and_then(toml::Value::as_bool) == Some(true) {
        say!("engine_process = true ignored: the driver host runs the engine in pid 1");
        table.insert("engine_process".into(), toml::Value::Boolean(false));
        if let Err(e) = std::fs::write(&config, table.to_string()) {
            crash(&format!("{}: {e}", config.display()));
        }
    }
    say!("driver host: serving in pid {}, decode cpu {decode_cpu:?}", std::process::id());
    let log = LogArgs::default();
    let _guard = match init(&log.config()) {
        Ok(g) => Some(g),
        Err(e) => {
            say!("logging: {e}");
            None
        }
    };
    install_crash_policy();
    unsafe {
        std::env::set_var("HOME", &settings.home);
        std::env::set_var("PATH", "/usr/bin:/bin");
    }
    let _ = std::env::set_current_dir(&settings.home);
    let live = Arc::new(AtomicBool::new(true));
    boot::watch_ready(port, inference_bench_appliance_init::log::uptime(), live);
    log_processes();
    let signals = stop_signal();
    let args = ServeArgs { config: Some(config), ..ServeArgs::default() };
    let result = args.run_until(&log, async move {
        let s = signals.await.unwrap_or(libc::SIGTERM);
        say!("signal {s}: stopping");
        Ok(())
    });
    drop(gpus);
    match result {
        Ok(()) => boot::finish(&settings),
        Err(e) => crash(&format!("server returned: {e:#}")),
    }
}
