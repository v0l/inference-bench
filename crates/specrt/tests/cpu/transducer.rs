use safetensors::tensor::{Dtype, TensorView};
use serde_json::Value;
use specrt::speech::service::{Request, Service, facts, is_speech_config};
use specrt::speech::transducer::{Recognizer, Transducer, Word, plan};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/speech").join(name)
}

fn config(name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture(name).join("config.json")).unwrap()).unwrap()
}

fn clip(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    let at = bytes.windows(4).position(|w| w == b"data").unwrap() + 8;
    bytes[at..].as_chunks::<2>().0.iter().map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0).collect()
}

fn speech() -> Vec<f32> {
    clip(&fixture("zipformer-en-ru-uk").join("clip.wav"))
}

fn floats(name: &str) -> Vec<f32> {
    std::fs::read(fixture("tiny-zipformer").join(name)).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn close(what: &str, got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len(), "{what}");
    let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(worst <= tolerance, "{what}: {worst} away from tinyasr");
}

fn random(name: &str, n: usize, low: f64, high: f64) -> Vec<u8> {
    let seed = name.bytes().fold(0xCBF2_9CE4_8422_2325u64, |s, b| (s ^ u64::from(b)).wrapping_mul(0x100_0000_01B3));
    (1..=n as u64)
        .flat_map(|i| {
            let z = seed.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((low + (high - low) * (((z ^ (z >> 31)) >> 40) as f64 / f64::from(1 << 24))) as f32).to_le_bytes()
        })
        .collect()
}

static TINY: LazyLock<PathBuf> = LazyLock::new(|| {
    let recipe: Vec<(String, Vec<usize>, f64, f64)> = serde_json::from_str(&std::fs::read_to_string(fixture("tiny-zipformer").join("weights.json")).unwrap()).unwrap();
    let tensors: Vec<(String, Vec<usize>, Vec<u8>)> = recipe.into_iter().map(|(name, shape, low, high)| (name.clone(), shape.clone(), random(&name, shape.iter().product(), low, high))).collect();
    let views = tensors.iter().map(|(n, s, v)| (n.as_str(), TensorView::new(Dtype::F32, s.clone(), v).unwrap()));
    let dir = std::env::temp_dir().join(format!("specrt-tiny-zipformer-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
    for file in ["config.json", "tokens.json"] {
        std::fs::copy(fixture("tiny-zipformer").join(file), dir.join(file)).unwrap();
    }
    dir
});

#[test]
fn an_imported_kernel_file_is_part_of_the_cache_key() {
    use specrt::nest_program::{KERNEL_FILES, Program};
    let key = |edit: &str| {
        let read = |p: &str| match p.strip_prefix("specs/") {
            Some(name) => specrt::spec::EMBEDDED.iter().find(|f| f.0 == name).map(|f| f.1.to_string()),
            None => KERNEL_FILES.iter().find(|f| f.0 == p).map(|f| if p == "kernels/linear.kir" { format!("{}{edit}", f.1) } else { f.1.to_string() }),
        };
        let m = specrt::nest_cuda::module(&Program::link("specs/family-zipformer.kir", &read).unwrap()).unwrap();
        specrt::jit::prebuilt_key(&m.source, "sm_120", &m.kir_hash)
    };
    assert_eq!(key(""), key(""));
    assert_ne!(key(""), key("\n// changed\n"));
}

#[test]
fn a_zipformer_config_is_a_speech_model_without_a_model_type() {
    for name in ["tiny-zipformer", "zipformer-en-ru-uk"] {
        assert!(is_speech_config(&config(name).to_string()), "{name}");
        let f = facts(&fixture(name)).unwrap();
        assert_eq!((f.name.as_str(), f.sample_rate, f.multilingual), ("zipformer", 16_000, true));
        assert_eq!(f.languages, ["en", "ru", "uk"]);
    }
}

#[test]
fn a_tzf_pack_round_trips_header_text_pieces_and_quantized_weights() {
    fn u16v(bytes: &mut Vec<u8>, v: u16) {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn u32v(bytes: &mut Vec<u8>, v: u32) {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn strv(bytes: &mut Vec<u8>, s: &str) {
        u16v(bytes, s.len() as u16);
        bytes.extend_from_slice(s.as_bytes());
    }
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"TZF3");
    u32v(&mut bytes, 2);
    strv(&mut bytes, "shared");
    bytes.extend_from_slice(&32i32.to_le_bytes());
    strv(&mut bytes, "vocab");
    bytes.extend_from_slice(&4i32.to_le_bytes());
    u32v(&mut bytes, 1);
    strv(&mut bytes, "lang.0");
    strv(&mut bytes, "en");
    u32v(&mut bytes, 2);
    strv(&mut bytes, "bias");
    bytes.push(0);
    bytes.push(1);
    u32v(&mut bytes, 2);
    bytes.extend_from_slice(&[0u8; 1]);
    bytes.extend_from_slice(&[0.5f32, -0.25].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    strv(&mut bytes, "weight");
    bytes.push(1);
    bytes.push(2);
    u32v(&mut bytes, 2);
    u32v(&mut bytes, 4);
    bytes.push(4);
    u32v(&mut bytes, 4);
    bytes.push(1);
    bytes.extend_from_slice(&[0x21, 0x43, 0x65, 0x87]);
    bytes.extend_from_slice(&0x3c00u16.to_le_bytes());
    bytes.extend_from_slice(&0x4000u16.to_le_bytes());
    u32v(&mut bytes, 4);
    strv(&mut bytes, "<blk>");
    strv(&mut bytes, "<unk>");
    strv(&mut bytes, "▁");
    strv(&mut bytes, "hello");
    let pack = specrt::speech::transducer::pack::parse(&bytes).unwrap();
    assert_eq!(pack.config["runtime_config"]["vocab"], 4);
    assert_eq!(pack.pieces, ["<blk>", "<unk>", "▁", "hello"]);
    assert_eq!(pack.tensors[0].1, [2]);
    assert_eq!(pack.tensors[0].2, [0.5, -0.25]);
    assert_eq!(pack.tensors[1].1, [2, 4]);
    assert_eq!(pack.tensors[1].2, [-7.0, -6.0, -5.0, -4.0, -6.0, -4.0, -2.0, 0.0]);
}

#[test]
fn a_config_the_transducer_cannot_run_says_which_part() {
    let refused = |edit: &dyn Fn(&mut Value)| {
        let mut c = config("zipformer-en-ru-uk");
        edit(&mut c);
        assert!(!is_speech_config(&c.to_string()));
        format!("{:#}", plan(&c).unwrap_err())
    };
    assert!(refused(&|c| c["architecture"] = "zapformer".into()).contains("zapformer"));
    assert!(refused(&|c| c["format"] = "TZF6".into()).contains("TZF6"));
    assert!(refused(&|c| c["runtime_config"]["lang.1.syllables"] = 1.into()).contains("without spaces"));
    assert!(refused(&|c| c["runtime_config"]["n_langs"] = 4.into()).contains("lang.3"));
    assert!(refused(&|c| c["runtime_config"]["vocab"] = 2000.into()).contains("2000"));
}

#[test]
fn the_tiny_zipformer_matches_tinyasr_at_every_stage() {
    let m = Transducer::open(&TINY).unwrap();
    let features = m.features(&speech()).unwrap();
    let some: Vec<f32> = features.v.chunks(80).step_by(8).flatten().copied().collect();
    close("fbank", &some, &floats("fbank.f32"), 2e-3);
    for (language, code) in [(0, "en"), (2, "uk")] {
        let encoded = m.encoded(features.clone(), language).unwrap();
        close(code, &encoded["encoded"].v, &floats(&format!("{code}.encoder.f32")), 1e-3);
        let listed = std::fs::read_to_string(fixture("tiny-zipformer").join(format!("{code}.tokens.txt"))).unwrap();
        let want: Vec<(u32, usize, f32)> = listed
            .lines()
            .filter(|l| !l.contains(':'))
            .map(|l| {
                let mut f = l.split(' ');
                let mut next = || f.next().unwrap();
                (next().parse().unwrap(), next().parse().unwrap(), next().parse().unwrap())
            })
            .collect();
        let got = m.recognize(&speech(), language).unwrap();
        assert!(want.len() > 10);
        assert_eq!(got.iter().map(|t| (t.id, t.frame)).collect::<Vec<_>>(), want.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>(), "{code}");
        close("log probabilities", &got.iter().map(|t| t.logprob).collect::<Vec<_>>(), &want.iter().map(|t| t.2).collect::<Vec<_>>(), 2e-3);
    }
}

#[test]
fn a_language_never_writes_the_letters_another_one_owns() {
    let m = Transducer::open(&TINY).unwrap();
    for (language, may) in [(0, false), (1, false), (2, true)] {
        let wrote = m.recognize(&speech(), language).unwrap().iter().any(|t| m.pieces[t.id as usize].contains('ґ'));
        assert_eq!(wrote, may, "language {language}");
    }
}

#[test]
fn a_checkpoint_without_its_speech_detector_says_what_is_missing() {
    let dir = std::env::temp_dir().join(format!("specrt-tiny-zipformer-missing-vad-{}", std::process::id())).join("a").join("b").join("c").join("d").join("nested");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["model.safetensors", "config.json", "tokens.json"] {
        std::fs::copy(TINY.join(f), dir.join(f)).unwrap();
    }
    let e = Recognizer::open(&dir).err().expect("a checkpoint without a detector must refuse");
    assert!(format!("{e:#}").contains("silero_vad.onnx"), "{e:#}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_gpu_runs_the_zipformer_programs_to_the_same_numbers() {
    let m = Transducer::open(&TINY).unwrap();
    let (ctx, none) = (cudarc::driver::CudaContext::new(0).unwrap(), specrt::nest_program::Tables::new());
    let jit = specrt::jit::Jit::new(ctx.clone(), std::env::temp_dir().join("specrt-nest-jit")).unwrap();
    let gpu = specrt::nest_cuda::CudaProgram::load(&ctx.default_stream(), &jit, &m.program, &m.weights).unwrap();
    let pcm = specrt::nest_program::tensor(&[speech().len()], speech()).unwrap();
    let made = gpu.run(&m.program, "front", &[("pcm".to_string(), pcm)].into(), &m.plan.numbers, &none).unwrap();
    let features = std::sync::Arc::new(gpu.read(&made["fbank"]).unwrap());
    close("gpu fbank", &features.v, &m.features(&speech()).unwrap().v, 2e-3);
    for language in [0, 2] {
        let (inputs, symbols) = m.encoder_inputs(features.clone(), language);
        let made = gpu.run(&m.program, "encode", &inputs, &symbols, &m.plan.tables).unwrap();
        let got = gpu.read(&made["encoded"]).unwrap();
        close("gpu encoder", &got.v, &m.encoded(features.clone(), language).unwrap()["encoded"].v, 1e-3);
    }
}

fn real() -> PathBuf {
    PathBuf::from(std::env::var("TINYASR_DIR").expect("TINYASR_DIR: checkpoints/float32/en-ru-uk of TelegramMessenger/TinyASR, with silero_vad.onnx"))
}

fn same_words(name: &str, got: &[Word], want: &[Word]) {
    let text = |w: &[Word]| w.iter().map(|w| w.text.clone()).collect::<Vec<_>>();
    assert_eq!(text(got), text(want), "{name}");
    for (g, w) in got.iter().zip(want) {
        assert!((g.start - w.start).abs() < 0.006 && (g.end - w.end).abs() < 0.006, "{name}: {g:?}, tinyasr has {w:?}");
    }
}

#[test]
fn a_config_read_of_a_pack_stops_before_the_tensor_payload() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"TZF3");
    fn u16v(bytes: &mut Vec<u8>, v: u16) {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn u32v(bytes: &mut Vec<u8>, v: u32) {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn strv(bytes: &mut Vec<u8>, s: &str) {
        u16v(bytes, s.len() as u16);
        bytes.extend_from_slice(s.as_bytes());
    }
    u32v(&mut bytes, 2);
    strv(&mut bytes, "shared");
    bytes.extend_from_slice(&32i32.to_le_bytes());
    strv(&mut bytes, "vocab");
    bytes.extend_from_slice(&4i32.to_le_bytes());
    u32v(&mut bytes, 1);
    strv(&mut bytes, "lang.0");
    strv(&mut bytes, "en");
    u32v(&mut bytes, 1);
    strv(&mut bytes, "bias");
    bytes.push(0);
    bytes.push(1);
    u32v(&mut bytes, 2);
    bytes.extend_from_slice(&[0u8; 3]);
    bytes.extend_from_slice(&[0.5f32, -0.25].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    bytes.truncate(bytes.len());
    let dir = std::env::temp_dir().join(format!("specrt-pack-header-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pack = dir.join("en.tzf");
    std::fs::write(&pack, &bytes).unwrap();
    let config = specrt::speech::transducer::pack::config_of(&pack).unwrap();
    assert_eq!(config["runtime_config"]["vocab"], 4);
    assert_eq!(config["text_config"]["lang.0"], "en");
    assert_eq!(config["format"], "TZF3");
}

#[test]
fn a_second_materialize_of_a_current_cache_does_not_decode_the_pack() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"TZF3");
    fn u16v(bytes: &mut Vec<u8>, v: u16) {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn u32v(bytes: &mut Vec<u8>, v: u32) {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn strv(bytes: &mut Vec<u8>, s: &str) {
        u16v(bytes, s.len() as u16);
        bytes.extend_from_slice(s.as_bytes());
    }
    u32v(&mut bytes, 2);
    strv(&mut bytes, "shared");
    bytes.extend_from_slice(&32i32.to_le_bytes());
    strv(&mut bytes, "vocab");
    bytes.extend_from_slice(&4i32.to_le_bytes());
    u32v(&mut bytes, 1);
    strv(&mut bytes, "lang.0");
    strv(&mut bytes, "en");
    u32v(&mut bytes, 1);
    strv(&mut bytes, "bias");
    bytes.push(0);
    bytes.push(1);
    u32v(&mut bytes, 2);
    bytes.extend_from_slice(&[0u8; 1]);
    bytes.extend_from_slice(&[0.5f32, -0.25].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    u32v(&mut bytes, 4);
    strv(&mut bytes, "<blk>");
    strv(&mut bytes, "<unk>");
    strv(&mut bytes, "▁");
    strv(&mut bytes, "hello");
    let dir = std::env::temp_dir().join(format!("specrt-pack-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pack = dir.join("en.tzf");
    std::fs::write(&pack, &bytes).unwrap();
    let first = specrt::speech::transducer::pack::materialize(&pack).unwrap();
    assert!(first.join("model.safetensors").is_file());
    assert!(first.starts_with(specrt::jit::default_cache_dir()));
    let before = std::fs::metadata(&first.join("model.safetensors")).unwrap().modified().unwrap();
    let second = specrt::speech::transducer::pack::materialize(&pack).unwrap();
    assert_eq!(first, second);
    assert_eq!(before, std::fs::metadata(&second.join("model.safetensors")).unwrap().modified().unwrap());
    assert!(second.join("model.safetensors").is_file());
}

#[test]
#[ignore = "needs TINYASR_PACK (models/en-ru-uk.tzf.gz of TelegramMessenger/TinyASR, with silero_vad.onnx.gz beside it)"]
fn a_downloaded_tzf_pack_loads_and_serves_the_clip() {
    let pack = PathBuf::from(std::env::var("TINYASR_PACK").expect("TINYASR_PACK: models/en-ru-uk.tzf.gz"));
    let parsed = specrt::speech::transducer::pack::load(&pack).unwrap();
    assert_eq!(parsed.pieces.len(), parsed.config["runtime_config"]["vocab"].as_u64().unwrap() as usize);
    assert_eq!(parsed.config["text_config"]["lang.0"], "en");
    let dir = specrt::speech::transducer::pack::materialize(&pack).unwrap();
    assert!(dir.join("model.safetensors").is_file());
    let m = Transducer::open(&pack).unwrap();
    assert_eq!(m.plan.languages.len(), 3);
    let features = m.features(&speech()).unwrap();
    assert!(!features.v.is_empty());
    let recognizer = Recognizer::open(&pack).unwrap();
    let words: Vec<Word> = recognizer.transcribe(&speech(), 0).unwrap().into_iter().flat_map(|p| p.words).collect();
    let want: Vec<Word> = std::fs::read_to_string(fixture("zipformer-en-ru-uk").join("reference.json")).unwrap().lines().flat_map(|l| serde_json::from_str::<Vec<Word>>(l).unwrap()).collect();
    assert_eq!(words.iter().map(|w| w.text.trim_end_matches('.')).collect::<Vec<_>>(), want.iter().map(|w| w.text.trim_end_matches('.')).collect::<Vec<_>>(), "en-ru-uk pack words");
    for (g, w) in words.iter().zip(want.iter()) {
        assert!((g.start - w.start).abs() < 0.2 && (g.end - w.end).abs() < 0.2, "en-ru-uk pack: {g:?}, float32 has {w:?}");
    }
}

#[test]
#[ignore = "needs TINYASR_DIR (265 MB of float32 weights)"]
fn the_real_zipformer_writes_the_words_and_times_of_tinyasr() {
    let mut cases = vec![(fixture("zipformer-en-ru-uk").join("clip.wav"), fixture("zipformer-en-ru-uk").join("reference.json"))];
    if let Some(more) = std::env::var_os("TINYASR_CLIPS") {
        let wavs = std::fs::read_dir(more).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "wav"));
        cases.extend(wavs.map(|p| (p.clone(), p.with_extension("json"))));
    }
    let r = Recognizer::open(&real()).unwrap();
    let (started, mut seconds) = (std::time::Instant::now(), 0.0);
    for (wav, reference) in &cases {
        let want: Vec<Word> = std::fs::read_to_string(reference).unwrap().lines().flat_map(|l| serde_json::from_str::<Vec<Word>>(l).unwrap()).collect();
        let pcm = clip(wav);
        seconds += pcm.len() as f64 / 16_000.0;
        let got: Vec<Word> = r.transcribe(&pcm, 0).unwrap().into_iter().flat_map(|p| p.words).collect();
        same_words(&wav.display().to_string(), &got, &want);
    }
    println!("{} clips match, {seconds:.1} s of audio in {:.1} s", cases.len(), started.elapsed().as_secs_f64());
}

#[test]
#[ignore = "needs TINYASR_DIR (265 MB of float32 weights)"]
fn the_speech_service_serves_the_real_zipformer() {
    let s = Service::load(&real(), 0).unwrap();
    assert_eq!(s.info.device, "CPU");
    let heard = s.transcribe(speech(), 16_000, Request { language: Some("en".into()), ..Request::default() }).unwrap();
    assert_eq!(heard.text, "Mr Quilter is the apostle.");
    assert_eq!(heard.language.as_deref(), Some("en"));
    assert!(s.transcribe(speech(), 16_000, Request { language: Some("fr".into()), ..Request::default() }).is_err());
    assert!(s.transcribe(vec![0.0; 16_000], 16_000, Request::default()).unwrap().text.is_empty());
}
