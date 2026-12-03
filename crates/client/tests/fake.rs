use inference_bench_client::{Client, Error, Managed, ManagedOptions, SpeakOptions, TranscribeOptions};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Seen = Arc<Mutex<Vec<(String, String, Vec<u8>)>>>;

fn read_request(s: &mut TcpStream) -> (String, String, Vec<u8>) {
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    while !buf.ends_with(b"\r\n\r\n") {
        if s.read(&mut byte).unwrap_or(0) == 0 {
            break;
        }
        buf.push(byte[0]);
    }
    let head = String::from_utf8_lossy(&buf).to_string();
    let first = head.lines().next().unwrap_or_default().to_string();
    let length = head.lines().find_map(|l| l.to_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap())).unwrap_or(0);
    let mut body = vec![0u8; length];
    s.read_exact(&mut body).unwrap();
    let mut parts = first.split(' ');
    (parts.next().unwrap_or_default().to_string(), parts.next().unwrap_or_default().to_string(), [head.into_bytes(), body].concat())
}

fn reply(s: &mut TcpStream, code: u16, content_type: &str, extra: &str, body: &[u8]) {
    let _ = write!(s, "HTTP/1.1 {code} X\r\nContent-Type: {content_type}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len());
    let _ = s.write_all(body);
}

fn fake() -> (String, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let seen: Seen = Default::default();
    let log = seen.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut s) = stream else { break };
            let (method, path, raw) = read_request(&mut s);
            log.lock().unwrap().push((method.clone(), path.clone(), raw.clone()));
            match (method.as_str(), path.as_str()) {
                ("GET", "/health") => reply(&mut s, 200, "application/json", "", br#"{"status":"ok","uptime_secs":3,"loaded_models":["whisper"]}"#),
                ("GET", "/v1/audio/models") => reply(
                    &mut s,
                    200,
                    "application/json",
                    "",
                    br#"{"object":"list","data":[{"id":"whisper-large-v3-turbo","size_mb":3100,"installed":true,"default":true,"loaded":true,"future_field":1}]}"#,
                ),
                ("GET", "/v1/audio/voices") => reply(&mut s, 200, "application/json", "", br#"{"voices":[{"id":"Hadley","label":"Hadley, American","installed":true}]}"#),
                ("GET", "/v1/audio/status") => reply(&mut s, 200, "application/json", "", br#"{"device":"CPU","reading_on":"GPU","speaking_on":null}"#),
                ("POST", "/v1/audio/transcriptions") => reply(
                    &mut s,
                    200,
                    "application/json",
                    "",
                    br#"{"task":"transcribe","language":"en","duration":1.5,"text":"hello radio","segments":[{"start":0.0,"end":1.5,"text":"hello radio"}]}"#,
                ),
                ("POST", "/v1/audio/speech") => {
                    let body = String::from_utf8_lossy(&raw).to_string();
                    if body.contains("\"pcm\"") {
                        reply(&mut s, 200, "audio/L16", "x-sample-rate: 24000\r\n", &[1, 0, 2, 0, 3, 0, 4, 0, 5, 0]);
                    } else if body.contains("refuse me") {
                        reply(&mut s, 404, "application/json", "", br#"{"error":{"message":"no text to speech model is configured"}}"#);
                    } else {
                        reply(&mut s, 200, "audio/wav", "", b"RIFFfakewav");
                    }
                }
                _ => reply(&mut s, 404, "text/plain", "", b"nope"),
            }
        }
    });
    (base, seen)
}

#[test]
fn health_models_voices_and_device_are_read_and_unknown_fields_are_ignored() {
    let (base, _) = fake();
    let c = Client::new(format!("{base}/"));
    assert_eq!(c.health().unwrap().loaded_models, vec!["whisper".to_string()]);
    assert_eq!(c.wait_ready(Duration::from_secs(2)).unwrap().status, "ok");
    let m = c.models().unwrap();
    assert_eq!((m[0].id.as_str(), m[0].size_mb, m[0].default, m[0].loaded), ("whisper-large-v3-turbo", 3100, true, true));
    assert_eq!(c.voices().unwrap()[0].id, "Hadley");
    let st = c.status().unwrap();
    assert_eq!((st.device.as_str(), st.reading_on.as_deref(), st.speaking_on), ("CPU", Some("GPU"), None));
}

#[test]
fn a_transcription_sends_the_file_and_every_option_as_a_form_with_the_key() {
    let (base, seen) = fake();
    let c = Client::new(base).with_key("sk-x");
    let options = TranscribeOptions { model: Some("m".into()), language: Some("en".into()), prompt: Some("p".into()), temperature: Some(0.2) };
    let t = c.transcribe(b"RIFFdata", &options).unwrap();
    assert_eq!((t.text.as_str(), t.language.as_deref(), t.duration, t.segments.len()), ("hello radio", Some("en"), 1.5, 1));
    let raw = String::from_utf8_lossy(&seen.lock().unwrap().last().unwrap().2).to_string();
    assert!(raw.to_lowercase().contains("authorization: bearer sk-x"), "{raw}");
    for needle in [
        "name=\"model\"\r\n\r\nm",
        "name=\"language\"\r\n\r\nen",
        "name=\"prompt\"\r\n\r\np",
        "name=\"temperature\"\r\n\r\n0.2",
        "name=\"response_format\"\r\n\r\nverbose_json",
        "filename=\"speech.wav\"",
        "RIFFdata",
    ] {
        assert!(raw.contains(needle), "{needle} in {raw}");
    }
}

#[test]
fn speech_comes_back_as_a_wav_and_as_a_stream_with_its_rate() {
    let (base, _) = fake();
    let c = Client::new(base);
    assert_eq!(c.speak("hi", &SpeakOptions::default()).unwrap(), b"RIFFfakewav");
    let path = std::env::temp_dir().join(format!("ib-client-{}.wav", std::process::id()));
    c.speak_to_file("hi", &SpeakOptions { voice: Some("Hadley".into()), seed: Some(3), ..Default::default() }, &path).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"RIFFfakewav");
    let _ = std::fs::remove_file(&path);
    let mut stream = c.speak_stream("hi", &SpeakOptions::default()).unwrap();
    assert_eq!(stream.sample_rate, 24_000);
    assert_eq!(stream.next_frame(2).unwrap(), Some(vec![1, 2]));
    assert_eq!(stream.next_frame(2).unwrap(), Some(vec![3, 4]));
    assert_eq!(stream.next_frame(2).unwrap(), Some(vec![5]));
    assert_eq!(stream.next_frame(2).unwrap(), None);
}

#[test]
fn errors_say_what_is_wrong() {
    let (base, _) = fake();
    let c = Client::new(base);
    let e = c.speak("refuse me", &SpeakOptions::default()).unwrap_err();
    assert!(e.no_speech_model(), "{e}");
    assert!(e.to_string().contains("no text to speech model is configured"), "{e}");
    let dead = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", dead.local_addr().unwrap());
    drop(dead);
    let e = Client::new(url.clone()).health().unwrap_err();
    assert!(matches!(e, Error::Unreachable { .. }) && e.to_string().contains(&url), "{e}");
    let e = Client::new(url).wait_ready(Duration::from_millis(300)).unwrap_err();
    assert!(matches!(e, Error::Unreachable { .. }), "{e}");
    let e = c.transcribe_file(std::path::Path::new("/nonexistent/a.wav"), &TranscribeOptions::default()).unwrap_err();
    assert!(matches!(e, Error::File { .. }), "{e}");
}

#[test]
fn a_missing_tool_gives_the_install_message_and_a_tool_that_dies_reports_its_log() {
    let e = Managed::start(&ManagedOptions { tool: Some("/nonexistent/inference-bench".into()), ..Default::default() }).err().unwrap();
    assert!(matches!(e, Error::NotInstalled { .. }), "{e}");
    assert!(e.to_string().contains("Bench Suite launcher"), "{e}");
    let log = std::env::temp_dir().join(format!("ib-client-managed-{}.log", std::process::id()));
    let e = Managed::start(&ManagedOptions { tool: Some("/bin/false".into()), log: Some(log.clone()), ready_timeout: Some(Duration::from_secs(10)), ..Default::default() }).err().unwrap();
    assert!(matches!(e, Error::Exited { .. }), "{e}");
    assert!(e.to_string().contains(&log.display().to_string()), "{e}");
    let _ = std::fs::remove_file(log);
}
