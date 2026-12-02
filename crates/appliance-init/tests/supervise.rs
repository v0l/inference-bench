#[cfg(target_os = "linux")]
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
use inference_bench_appliance_init::run::{self, Event, block_signals};
#[cfg(target_os = "linux")]
use inference_bench_appliance_init::supervise::{Backoff, Launch};

#[cfg(target_os = "linux")]
fn a_crashing_server_is_restarted_with_backoff_and_stops_on_sigterm() {
    block_signals();
    let dir = std::env::temp_dir().join(format!("appliance-init-run-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let script = "n=$(cat runs 2>/dev/null || echo 0); echo $((n + 1)) > runs; [ $n -ge 2 ] || exit 3; trap 'echo stopped > stopped; exit 0' TERM; echo ready > ready.tmp; mv ready.tmp ready; while :; do sleep 0.05; done";
    let launch = Launch {
        program: "/bin/sh".into(),
        args: vec!["-c".into(), script.into()],
        home: dir.clone(),
    };
    let mut backoff = Backoff::new(
        Duration::from_millis(100),
        Duration::from_millis(150),
        Duration::from_secs(60),
    );
    let mut events = Vec::new();
    let started = Instant::now();
    let me = unsafe { libc::getpid() };
    let survivor = run::run(&launch, &mut backoff, |e| {
        events.push(e.clone());
        if matches!(e, Event::Started { .. })
            && events.iter().filter(|e| matches!(e, Event::Started { .. })).count() == 3
        {
            let ready = dir.join("ready");
            std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(60);
                while !ready.exists() && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                }
                unsafe { libc::kill(me, libc::SIGTERM) };
            });
        }
        started.elapsed() < Duration::from_secs(60)
    });
    let exits: Vec<_> = events
        .iter()
        .filter_map(|e| {
            if let Event::Exited { status, restart_in, .. } = e {
                Some((libc::WEXITSTATUS(*status), *restart_in))
            } else {
                None
            }
        })
        .collect();
    assert_eq!(
        exits,
        vec![(3, Duration::from_millis(100)), (3, Duration::from_millis(150))],
        "{events:?}"
    );
    let pid = survivor.expect("the third start is still running when SIGTERM arrives");
    assert!(run::stop(pid, Duration::from_secs(30)), "the server ignored SIGTERM");
    assert_eq!(std::fs::read_to_string(dir.join("stopped")).unwrap().trim(), "stopped");
    assert_eq!(std::fs::read_to_string(dir.join("runs")).unwrap().trim(), "3");
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_os = "linux")]
fn main() {
    const NAME: &str = "a_crashing_server_is_restarted_with_backoff_and_stops_on_sigterm";
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--list") {
        if !args.iter().any(|a| a == "--ignored") {
            println!("{NAME}: test");
        }
        return;
    }
    a_crashing_server_is_restarted_with_backoff_and_stops_on_sigterm();
    println!("test result: ok. 1 passed ({NAME})");
}

#[cfg(not(target_os = "linux"))]
fn main() {}
