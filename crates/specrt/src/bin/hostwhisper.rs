use anyhow::Result;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(args.len() == 2, "hostwhisper <whisper model dir> <seconds>");
    let (dir, secs) = (PathBuf::from(&args[0]), args[1].parse::<usize>()?);
    let samples = secs * 16000;
    let pcm: Vec<f32> = (0..samples).map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16000.0).sin() * 0.3 + (i as f32 % 997.0) * 1e-4).collect();
    let start = Instant::now();
    let t = specrt::speech::transcribe::HostTranscriber::open(&dir, false)?;
    eprintln!("loaded in {:.2}s", start.elapsed().as_secs_f64());
    let plan = t.plan.clone();
    let pool = specrt::hostcpu::pool()?;
    let (_mel, _wall, token_count) = pool.install(|| -> Result<(Vec<f32>, f64, usize)> {
        let mel_start = Instant::now();
        let mel = specrt::speech::host::log_mel_with(&t.engine.speech.dft, &t.engine.speech.bank, &plan, &pcm)?;
        eprintln!("log_mel {:.2}s for {secs} s audio", mel_start.elapsed().as_secs_f64());
        let _ = &mel;
        let enc_start = Instant::now();
        let states = t.encode(&mel, 0, plan.mel.frames.min(mel.len() / plan.mel.bins))?;
        eprintln!("encode {:.2}s for one window", enc_start.elapsed().as_secs_f64());
        let frames = plan.mel.frames.min(mel.len() / plan.mel.bins);
        let mut window = vec![0f32; plan.mel.frames * plan.mel.bins];
        window[..frames * plan.mel.bins].copy_from_slice(&mel[..frames * plan.mel.bins]);
        let stem_start = Instant::now();
        let stem = t.engine.speech.stem(&window)?;
        eprintln!("stem {:.2}s, {} values", stem_start.elapsed().as_secs_f64(), stem.len());
        let _ = &states;
        let o = specrt::speech::decode::Options::greedy();
        let clock = Instant::now();
        let got = t.transcribe(&pcm, &o)?;
        let wall = clock.elapsed().as_secs_f64();
        eprintln!("transcribe {wall:.2}s for {secs} s audio, RTF {:.3}, {} tokens", wall / secs as f64, got.sequence.len());
        Ok((mel, wall, got.sequence.len()))
    })?;
    println!("{token_count}");
    Ok(())
}
