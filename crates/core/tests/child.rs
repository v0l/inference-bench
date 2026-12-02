use inference_bench_core::chat::{ChatRequest, Message, Role, Sampling};
use inference_bench_core::child::{ChildConfig, ChildTarget, TargetWire};
use inference_bench_core::result::ErrorKind;
use inference_bench_core::target::Target;
use specrt::serve::ServeOptions;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

fn child(heartbeat_timeout: Duration) -> ChildTarget {
    child_on(heartbeat_timeout, TargetWire::Serving(inference_bench_core::child::ServeWire::from_options(&ServeOptions::default())), None)
}

fn child_on(heartbeat_timeout: Duration, wire: TargetWire, watchdog: Option<Duration>) -> ChildTarget {
    let exe = std::env::var_os("NEXTEST_BIN_EXE_fake-engine-child").unwrap_or_else(|| env!("CARGO_BIN_EXE_fake-engine-child").into());
    let mut cfg = ChildConfig::new(exe.into(), Vec::new());
    cfg.heartbeat = Duration::from_millis(50);
    cfg.heartbeat_timeout = heartbeat_timeout;
    cfg.restart_wait = Duration::from_secs(20);
    cfg.watchdog = watchdog;
    ChildTarget::new(cfg, wire)
}

fn ready(timeout: Duration) -> ChildTarget {
    let mut t = child(timeout);
    t.load("m").unwrap();
    t
}

fn chat(prompt: &str, n: usize) -> ChatRequest {
    ChatRequest::new(vec![Message::new(Role::User, prompt)], Sampling { max_tokens: n, ..Sampling::default() })
}

#[test]
fn a_chat_streams_through_the_child() {
    let mut t = ready(Duration::from_secs(10));
    let mut pieces = Vec::new();
    let g = t.chat(&chat("hi", 3), &mut |p| pieces.push(p.to_string())).unwrap();
    assert_eq!(pieces, ["t0 ", "t1 ", "t2 "]);
    assert_eq!(g.completion_tokens, 3);
    assert!(t.capabilities().batched);
    assert_eq!(t.restarts(), 0);
}

#[test]
fn a_load_failure_comes_back_as_the_engine_error() {
    let mut t = child(Duration::from_secs(10));
    let e = t.load("missing").unwrap_err();
    assert_eq!(e.kind, ErrorKind::ModelNotFound);
    assert!(t.chat(&chat("hi", 1), &mut |_| {}).is_err());
}

#[test]
fn a_hung_engine_is_killed_and_replaced_and_the_next_request_succeeds() {
    let mut t = ready(Duration::from_secs(10));
    let first = t.pid().unwrap();
    let mut shared = t.share().unwrap();
    let mut other = t.share().unwrap();
    let hung = std::thread::spawn(move || {
        let mut seen = String::new();
        let r = shared.chat(&chat("hang", 1), &mut |p| seen.push_str(p));
        (seen, r)
    });
    let bystander = std::thread::spawn(move || other.chat(&chat("slow", 100000), &mut |_| {}));
    let started = Instant::now();
    let (seen, r) = hung.join().unwrap();
    assert_eq!(seen, "partial ");
    let e = r.unwrap_err();
    assert_eq!(e.kind, ErrorKind::Unavailable, "{e}");
    assert!(e.message.contains(specrt::serve::HUNG_MARKER), "{e}");
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!(bystander.join().unwrap().unwrap_err().kind, ErrorKind::Unavailable);
    let g = t.chat(&chat("hi", 2), &mut |_| {}).unwrap();
    assert_eq!(g.completion_tokens, 2);
    assert_eq!(t.restarts(), 1);
    assert_ne!(t.pid().unwrap(), first);
}

#[test]
fn a_stuck_single_sequence_engine_is_killed_and_replaced_and_the_next_request_succeeds() {
    let mut t = child_on(Duration::from_secs(30), TargetWire::Native { max_ctx: None, runtime: None }, Some(Duration::from_millis(500)));
    t.load("m").unwrap();
    let first = t.pid().unwrap();
    let mut shared = t.share().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut seen = String::new();
        let r = shared.chat(&chat("stuck", 1), &mut |p| seen.push_str(p));
        let _ = tx.send((seen, r));
    });
    let (seen, r) = rx.recv_timeout(Duration::from_secs(10)).expect("a stuck single-sequence request must come back");
    assert_eq!(seen, "partial ");
    let e = r.unwrap_err();
    assert_eq!(e.kind, ErrorKind::Unavailable, "{e}");
    assert!(e.message.contains(specrt::serve::HUNG_MARKER), "{e}");
    assert_eq!(t.chat(&chat("hi", 2), &mut |_| {}).unwrap().completion_tokens, 2);
    assert_eq!(t.restarts(), 1);
    assert!(t.metrics().unwrap().contains("inference_engine_restarts_total 1"));
    assert_ne!(t.pid().unwrap(), first);
}

#[test]
fn a_slow_single_sequence_engine_that_keeps_streaming_is_left_alone() {
    let mut t = child_on(Duration::from_secs(30), TargetWire::Native { max_ctx: None, runtime: None }, Some(Duration::from_millis(300)));
    t.load("m").unwrap();
    assert_eq!(t.chat(&chat("slow", 200), &mut |_| {}).unwrap().completion_tokens, 200);
    assert_eq!(t.restarts(), 0);
}

#[test]
fn a_crashed_engine_is_replaced() {
    let mut t = ready(Duration::from_secs(10));
    let e = t.chat(&chat("crash", 1), &mut |_| {}).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Unavailable, "{e}");
    assert_eq!(t.chat(&chat("hi", 1), &mut |_| {}).unwrap().completion_tokens, 1);
    assert_eq!(t.restarts(), 1);
}

#[test]
fn a_frozen_engine_is_killed_when_its_heartbeat_stops() {
    let mut t = ready(Duration::from_millis(600));
    let e = t.chat(&chat("freeze", 1), &mut |_| {}).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Unavailable, "{e}");
    assert!(e.message.contains("no sign of life"), "{e}");
    assert_eq!(t.chat(&chat("hi", 1), &mut |_| {}).unwrap().completion_tokens, 1);
    assert_eq!(t.restarts(), 1);
}

#[test]
fn cancelling_stops_a_stream_in_the_child() {
    let mut t = ready(Duration::from_secs(10));
    let cancel = Arc::new(AtomicBool::new(false));
    let mut r = chat("slow", 100_000);
    r.cancel = Some(cancel.clone());
    let mut n = 0;
    let g = t
        .chat(&r, &mut |_| {
            n += 1;
            if n == 3 {
                cancel.store(true, Ordering::Relaxed);
            }
        })
        .unwrap();
    assert!(g.completion_tokens < 1000, "{}", g.completion_tokens);
}

#[test]
fn a_fresh_engine_has_no_restarts() {
    let t = ready(Duration::from_secs(10));
    assert_eq!(t.restarts(), 0);
}

#[test]
#[ignore = "timing measurement, run with --ignored --nocapture"]
fn ipc_cost_per_token_at_batch_1_and_8() {
    let t = ready(Duration::from_secs(10));
    for batch in [1usize, 8] {
        let tokens = 2000;
        let started = Instant::now();
        let runs: Vec<_> = (0..batch)
            .map(|_| {
                let mut s = t.share().unwrap();
                std::thread::spawn(move || s.chat(&chat("hi", tokens), &mut |_| {}).unwrap())
            })
            .collect();
        for r in runs {
            r.join().unwrap();
        }
        let per_token = started.elapsed().as_secs_f64() / tokens as f64;
        let step = 0.020;
        println!("batch {batch}: {:.1} us per token step, {:.3}% of a {:.0} ms decode step", per_token * 1e6, per_token / step * 100.0, step * 1e3);
    }
}
