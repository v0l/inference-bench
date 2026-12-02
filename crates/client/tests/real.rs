use inference_bench_client::{Client, SpeakOptions, TranscribeOptions};
use inference_bench_core::native::{Native, SpeakerLoader, SpeechLoader};
use inference_bench_core::result::BackendError;
use inference_bench_core::specrt_speech::service::Service as Reader;
use inference_bench_core::specrt_speech::tts::service::Service as Speaker;
use inference_bench_core::target::Target;
use inference_bench_server::{Server, ServerConfig};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../specrt/tests/fixtures/speech")
}

fn safetensors_names(bytes: &[u8]) -> Vec<String> {
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, Value> = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    header.keys().filter(|k| *k != "__metadata__").cloned().collect()
}

fn tiny_phonon_folder() -> PathBuf {
    let d = std::env::temp_dir().join(format!("ib-client-phonon-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("voices")).unwrap();
    let (flow, mimi) = (fixtures().join("tiny-phonon"), fixtures().join("tiny-mimi"));
    for f in ["config.json", "tokenizer.json"] {
        std::fs::copy(flow.join(f), d.join(f)).unwrap();
    }
    std::fs::copy(flow.join("model.safetensors"), d.join("flow.safetensors")).unwrap();
    std::fs::copy(mimi.join("model.safetensors"), d.join("mimi.safetensors")).unwrap();
    std::fs::copy(flow.join("voice.safetensors"), d.join("voices/tiny.safetensors")).unwrap();
    let mut map = serde_json::Map::new();
    for f in ["flow.safetensors", "mimi.safetensors"] {
        for n in safetensors_names(&std::fs::read(d.join(f)).unwrap()) {
            map.insert(n, Value::from(f));
        }
    }
    std::fs::write(d.join("model.safetensors.index.json"), json!({"weight_map": map}).to_string()).unwrap();
    std::fs::write(
        d.join("voices.jsonl"),
        "{\"filename\": \"voices/tiny.safetensors\", \"name\": \"Hadley\", \"voice_id\": \"tiny\", \"language\": \"en\", \"locale\": \"en-us\", \"gender\": \"female\"}\n",
    )
    .unwrap();
    d
}

fn wav(samples: &[f32], rate: u32) -> Vec<u8> {
    inference_bench_core::specrt_duplex::wav::wav_bytes(samples, rate)
}

#[test]
fn the_client_speaks_and_transcribes_against_the_real_server_on_the_host_engine() {
    let phonon = tiny_phonon_folder();
    let whisper = fixtures().join("tiny-whisper");
    let data = std::env::temp_dir().join(format!("ib-client-specs-{}", std::process::id()));
    let config = ServerConfig::parse(&format!(
        "bind = \"127.0.0.1:0\"\n[specs]\nauto_update = false\ndata_dir = {:?}\n[[models]]\nid = 'tiny-phonon'\nmodel = {:?}\n[[models]]\nid = 'tiny-whisper'\nmodel = {:?}\n",
        data.display().to_string(),
        phonon.display().to_string(),
        whisper.display().to_string()
    ))
    .unwrap();
    let factory = |max_ctx: Option<usize>| -> Result<Box<dyn Target>, BackendError> {
        let speaker: SpeakerLoader = Arc::new(|dir: &Path, _| Speaker::load_on_host(dir));
        let reader: SpeechLoader = Arc::new(|dir: &Path, _| Reader::load_on_host(dir));
        Ok(Box::new(Native::new(max_ctx).with_speaker_loader(speaker).with_speech_loader(reader)))
    };
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build().unwrap();
    let handle = rt.block_on(Server::new(config).with_factory(factory).with_gpu_probe(Arc::new(|| Some(1_000_000))).start()).unwrap();
    let client = Client::new(handle.url());
    assert_eq!(client.wait_ready(Duration::from_secs(30)).unwrap().status, "unloaded");

    let wav_bytes = client.speak("Hello there, how are you?", &SpeakOptions { seed: Some(9), ..Default::default() }).unwrap();
    assert_eq!(&wav_bytes[..4], b"RIFF");
    assert!(wav_bytes.len() > 44 + 2 * 1920);
    let again = client.speak("Hello there, how are you?", &SpeakOptions { seed: Some(9), ..Default::default() }).unwrap();
    assert_eq!(wav_bytes, again, "the seed fixes the audio");

    let mut stream = client.speak_stream("Hello there, how are you?", &SpeakOptions { seed: Some(9), ..Default::default() }).unwrap();
    assert_eq!(stream.sample_rate, 24_000);
    let mut pcm = Vec::new();
    while let Some(frame) = stream.next_frame(1920).unwrap() {
        pcm.extend(frame);
    }
    assert_eq!(pcm.len() * 2, wav_bytes.len() - 44, "the stream carries the same samples as the WAV");

    let voices = client.voices().unwrap();
    assert_eq!(voices[0].id, "Hadley");
    let models = client.models().unwrap();
    assert!(models.iter().any(|m| m.id == "tiny-whisper"), "{models:?}");
    let status = client.status().unwrap();
    assert_eq!(status.speaking_on.as_deref(), Some("CPU"));

    let heard = client.transcribe(&wav(&vec![0.0; 16_000], 16_000), &TranscribeOptions { model: Some("tiny-whisper".into()), ..Default::default() });
    let heard = heard.unwrap_or_else(|e| panic!("{e}"));
    assert!((heard.duration - 1.0).abs() < 0.01, "{heard:?}");
    assert_eq!(client.status().unwrap().reading_on.as_deref(), Some("CPU"));

    let e = client.transcribe(b"not audio", &TranscribeOptions::default()).unwrap_err();
    assert!(e.to_string().contains("WAV"), "{e}");
    rt.block_on(handle.stop()).unwrap();
    let _ = std::fs::remove_dir_all(&phonon);
}
