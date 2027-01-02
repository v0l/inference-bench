use anyhow::Result;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(args.len() >= 2, "hostwhisper <whisper model dir> <seconds> [pcm file]");
    let (dir, secs) = (PathBuf::from(&args[0]), args[1].parse::<usize>()?);
    let samples = secs * 16000;
    let pcm: Vec<f32> = if args.len() > 2 {
        let data = std::fs::read(&args[2])?;
        let mut frames = data.as_slice();
        let mut pcm = Vec::new();
        while frames.len() >= 2 {
            pcm.push(i16::from_le_bytes([frames[0], frames[1]]) as f32 / 32768.0);
            frames = &frames[2..];
        }
        let _ = &samples;
        pcm
    } else {
        (0..samples).map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16000.0).sin() * 0.3 + (i as f32 % 997.0) * 1e-4).collect()
    };
    let secs = pcm.len() / 16000;
    let start = Instant::now();
    let t = specrt::speech::transcribe::HostTranscriber::open(&dir, false)?;
    eprintln!("loaded in {:.2}s", start.elapsed().as_secs_f64());
    let plan = t.plan.clone();
    let pool = specrt::hostcpu::pool_with(48)?;
    let (_mel, _wall, token_count) = pool.install(|| -> Result<(Vec<f32>, f64, usize)> {
        let mel_start = Instant::now();
        let mel = specrt::speech::host::log_mel_with(&t.engine.speech.dft, &t.engine.speech.bank, &plan, &pcm)?;
        eprintln!("log_mel {:.2}s for {secs} s audio", mel_start.elapsed().as_secs_f64());
        let _ = &mel;
        let enc_start = Instant::now();
        let states = t.encode(&mel, 0, plan.mel.frames.min(mel.len() / plan.mel.bins))?;
        eprintln!("encode {:.2}s for one window", enc_start.elapsed().as_secs_f64());
        let win_start = Instant::now();
        let mut seq = t.engine.decoder.new_sequence();
        t.engine.decoder.window(&mut seq, &states)?;
        eprintln!("decoder window {:.2}s", win_start.elapsed().as_secs_f64());
        let pre_start = Instant::now();
        let _logits = t.engine.decoder.prefill(&mut seq, &[50258, 50363])?;
        eprintln!("decoder prefill {:.2}s", pre_start.elapsed().as_secs_f64());
        let step_start = Instant::now();
        for _ in 0..4 {
            t.engine.decoder.step(&mut [&mut seq], &[50363])?;
        }
        eprintln!("decoder 4 steps {:.2}s", step_start.elapsed().as_secs_f64());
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
