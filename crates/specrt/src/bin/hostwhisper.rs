use anyhow::{Context, Result, ensure};
use specrt::speech::service::{Request, Service};
use std::io::Write;
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(args.len() == 3, "hostwhisper <model dir> <manifest.jsonl> <out.jsonl>");
    let (dir, manifest, out) = (PathBuf::from(&args[0]), &args[1], &args[2]);
    let start = std::time::Instant::now();
    let svc = Service::load_on_host(&dir)?;
    eprintln!("{} loaded in {:.1}s", dir.display(), start.elapsed().as_secs_f64());
    let mut f = std::fs::File::create(out)?;
    let (mut audio, mut spent) = (0f64, 0f64);
    for line in std::fs::read_to_string(manifest)?.lines() {
        let row: serde_json::Value = serde_json::from_str(line)?;
        let id = row["id"].as_str().context("a manifest row has no id")?;
        let language = row["language"].as_str().context("a manifest row has no language")?;
        let (pcm, rate) = specrt::duplex::wav::read_wav(&std::fs::read(row["wav"].as_str().context("a manifest row has no wav")?)?)?;
        let secs_audio = pcm.len() as f64 / rate as f64;
        let clock = std::time::Instant::now();
        let got = svc.transcribe(pcm, rate, Request { language: Some(language.to_string()), ..Default::default() })?;
        let secs = clock.elapsed().as_secs_f64();
        audio += secs_audio;
        spent += secs;
        writeln!(f, "{}", serde_json::json!({ "id": id, "language": language, "text": got.text, "tokens": got.tokens, "seconds": secs, "audio_s": secs_audio }))?;
        eprintln!("{id} {secs:.2}s {secs_audio:.2}s audio {}", got.text);
    }
    eprintln!("{audio:.1}s of audio in {spent:.1}s, rtf {:.4}", spent / audio.max(1e-9));
    Ok(())
}
