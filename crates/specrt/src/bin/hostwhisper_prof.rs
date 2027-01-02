use anyhow::{Context, Result, ensure};
use specrt::speech::decode::Options;
use specrt::speech::transcribe::{Engine, HostTranscriber, log_mel_clip};
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(args.len() == 2, "hostwhisper_prof <model dir> <wav>");
    let (dir, wav) = (PathBuf::from(&args[0]), &args[1]);
    let threads = std::env::var("HOSTWHISPER_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let pool = specrt::hostcpu::pool_with(threads)?;
    let t = pool.install(|| HostTranscriber::open(&dir, false).unwrap_or_else(|e| panic!("open: {e:#}")));
    let (pcm, _rate) = specrt::duplex::wav::read_wav(&std::fs::read(wav)?)?;
    let o = Options { language: Some("en".to_string()), task: Some("transcribe".to_string()), ..Options::greedy() };
    let mut total: std::collections::BTreeMap<&'static str, f64> = std::collections::BTreeMap::new();
    for _ in 0..3 {
        let mut mark = |name: &'static str, t0: std::time::Instant| {
            *total.entry(name).or_insert(0.0) += t0.elapsed().as_secs_f64();
        };
        let c = std::time::Instant::now();
        let mel = pool.install(|| log_mel_clip(&t.plan, &pcm).unwrap_or_else(|e| panic!("mel: {e:#}")));
        mark("mel", c);
        let c = std::time::Instant::now();
        let stem = pool.install(|| t.engine.speech.stem(&mel).unwrap_or_else(|e| panic!("stem: {e:#}")));
        mark("stem", c);
        let c = std::time::Instant::now();
        let states = pool.install(|| t.engine.encoder.encode(&stem).unwrap_or_else(|e| panic!("encode: {e:#}")));
        mark("encoder", c);
        let c = std::time::Instant::now();
        let mut seq = pool.install(|| t.engine.start(&states).unwrap_or_else(|e| panic!("start: {e:#}")));
        mark("window", c);
        let c = std::time::Instant::now();
        let _ = pool.install(|| t.engine.prefill(&mut seq, &[50258, 50259, 50359]).unwrap_or_else(|e| panic!("prefill: {e:#}")));
        mark("prefill", c);
        let mut tokens = 0usize;
        let c = std::time::Instant::now();
        while tokens < 30 {
            let _ = pool.install(|| t.engine.step(&mut seq, 258).unwrap_or_else(|e| panic!("step: {e:#}")));
            tokens += 1;
        }
        mark("steps(30)", c);
    }
    for (name, secs) in total {
        println!("{name}: {secs:.2}s over 3 runs, {:.3}s each", secs / 3.0);
    }
    Ok(())
}
