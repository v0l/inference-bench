use crate::tests::{harness_at, pump_until, shots_dir, with_gpu};
use crate::*;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use inference_bench_core::fake::{tiny_haru, tiny_pipeline, tiny_video_pipeline};
use inference_bench_core::library::{LocalModel, local_model_at};
use specrt::media::ModelKind;
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../specrt/tests/fixtures/speech")
}

fn shows(h: &Harness<'static, App>, text: &str) -> bool {
    h.query_all(egui_kittest::kittest::by().predicate(move |n| n.value().is_some_and(|v| v.contains(text)) || n.label().is_some_and(|l| l.contains(text)))).next().is_some()
}

fn whisper() -> LocalModel {
    local_model_at(&fixtures().join("tiny-whisper")).expect("the tiny Whisper fixture scans as a model")
}

fn tensor_names(file: &Path) -> Vec<String> {
    let bytes = std::fs::read(file).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    head.as_object().unwrap().keys().filter(|k| *k != "__metadata__").cloned().collect()
}

fn speaker_dir() -> PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!("ib-ui-speaker-{}-{}", std::process::id(), NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("voices")).unwrap();
    let (phonon, mimi) = (fixtures().join("tiny-phonon"), fixtures().join("tiny-mimi"));
    for f in ["config.json", "tokenizer.json"] {
        std::fs::copy(phonon.join(f), d.join(f)).unwrap();
    }
    std::fs::copy(phonon.join("model.safetensors"), d.join("flow.safetensors")).unwrap();
    std::fs::copy(mimi.join("model.safetensors"), d.join("mimi.safetensors")).unwrap();
    let mut map = serde_json::Map::new();
    for f in ["flow.safetensors", "mimi.safetensors"] {
        for n in tensor_names(&d.join(f)) {
            map.insert(n, serde_json::Value::from(f));
        }
    }
    std::fs::write(d.join("model.safetensors.index.json"), serde_json::json!({"weight_map": map}).to_string()).unwrap();
    for v in ["a", "b"] {
        std::fs::copy(phonon.join("voice.safetensors"), d.join(format!("voices/{v}.safetensors"))).unwrap();
    }
    std::fs::write(d.join("voices.jsonl"), "{\"filename\": \"voices/a.safetensors\", \"name\": \"Hadley\", \"language\": \"en\", \"locale\": \"en-us\"}\n{\"filename\": \"voices/b.safetensors\", \"name\": \"Alfie\", \"language\": \"en\", \"locale\": \"en-gb\", \"gender\": \"male\"}\n").unwrap();
    d
}

fn speaker() -> LocalModel {
    local_model_at(&speaker_dir()).expect("the tiny speaker scans as a model")
}

fn scanned(path: &Path) -> LocalModel {
    local_model_at(path).unwrap()
}

fn text_model() -> LocalModel {
    harness_at("kinds-text-probe", Tab::Models, egui::vec2(400.0, 300.0)).state().library[0].clone()
}

fn every_kind() -> Vec<LocalModel> {
    vec![whisper(), speaker(), scanned(&tiny_pipeline()), scanned(&tiny_video_pipeline()), scanned(&tiny_haru())]
}

fn kinds_app(name: &str, size: egui::Vec2) -> Harness<'static, App> {
    let mut h = harness_at(name, Tab::Models, size);
    h.state_mut().library.extend(every_kind());
    h
}

fn opened(app: &App) -> &'static str {
    match (&app.load, &app.image_load, &app.duplex_load, &app.speech_load) {
        (Some(_), None, None, None) => "text",
        (None, Some(_), None, None) => "image",
        (None, None, Some(_), None) => "duplex",
        (None, None, None, Some(s)) if s.kind == ModelKind::Transcription => "speech to text",
        (None, None, None, Some(_)) => "text to speech",
        _ => "more than one",
    }
}

#[test]
fn the_scan_reads_each_fixture_as_its_own_kind() {
    let kinds: Vec<ModelKind> = every_kind().iter().map(|m| m.kind).collect();
    assert_eq!(kinds, [ModelKind::Transcription, ModelKind::Speech, ModelKind::Image, ModelKind::Video, ModelKind::Duplex]);
    assert_eq!(text_model().kind, ModelKind::Text);
    assert!(every_kind().iter().all(crate::models::runs_here));
}

#[test]
fn opening_each_kind_routes_to_its_own_load_page_with_its_kind_badge() {
    let mut h = kinds_app("kinds-route", egui::vec2(1280.0, 800.0));
    let mut models = every_kind();
    models.push(text_model());
    for (m, want) in models.iter().zip(["speech to text", "text to speech", "image", "image", "duplex", "text"]) {
        h.state_mut().open_load_dialog(m);
        h.run();
        assert_eq!(opened(h.state()), want, "{}", m.name);
        if want != "text" {
            h.get_by_label(&format!("kind {}", crate::kinds::label(m.kind)));
        }
    }
}

#[test]
fn the_speech_to_text_page_has_its_own_options_and_no_context_or_kv() {
    let mut h = kinds_app("kinds-stt", egui::vec2(1280.0, 800.0));
    h.state_mut().open_load_dialog(&whisper());
    h.run();
    for label in ["LANGUAGE", "TASK", "SERVED NAMES", "speech language", "speech task", "kind speech to text", "in system memory"] {
        assert!(shows(&h, label), "{label}");
    }
    for label in ["CONTEXT", "KV CACHE", "PARALLEL", "SPECULATIVE", "GPU OFFLOAD"] {
        assert!(!shows(&h, label), "{label} is a text model setting");
    }
    let d = h.state().speech_load.as_ref().unwrap();
    assert_eq!((d.language.as_str(), d.task.as_str(), d.served_names.as_str()), ("auto", "transcribe", "whisper-1"));
    assert_eq!(d.device, crate::loadpage::Device::Cpu, "no gpu reading, so the cpu");
    let crate::speech::About::Listen(Ok(f)) = &d.facts else { panic!("no facts") };
    assert_eq!((f.languages.len(), f.tasks.len()), (4, 2));
    assert_eq!(crate::speech::serves(d.kind), "/v1/audio/transcriptions");
}

#[test]
fn the_text_to_speech_page_lists_the_voices_the_model_ships() {
    let mut h = kinds_app("kinds-tts", egui::vec2(1280.0, 800.0));
    h.state_mut().open_load_dialog(&speaker());
    h.run();
    for label in ["DEFAULT VOICE", "speech voice", "SERVED NAMES", "kind text to speech"] {
        assert!(shows(&h, label), "{label}");
    }
    for label in ["CONTEXT", "KV CACHE", "LANGUAGE"] {
        assert!(!shows(&h, label), "{label}");
    }
    let d = h.state().speech_load.as_ref().unwrap();
    assert_eq!((d.voice.as_str(), d.served_names.as_str()), ("Hadley", "tts-1"));
    let crate::speech::About::Speak(Ok(f)) = &d.facts else { panic!("no facts") };
    assert_eq!((f.sample_rate, f.voices.len()), (24_000, 2));
    assert_eq!(crate::speech::serves(d.kind), "/v1/audio/speech");
}

#[test]
fn the_text_load_page_is_still_the_llm_page() {
    let mut h = kinds_app("kinds-llm", egui::vec2(1280.0, 800.0));
    h.state_mut().open_load_dialog(&text_model());
    h.run();
    h.get_by_label(&format!("LOAD {}", text_model().name.to_uppercase()));
    for label in ["CONTEXT LENGTH", "PARALLEL REQUESTS"] {
        h.get_by_label_contains(label);
    }
    assert!(!shows(&h, "TRANSCRIPTION DEFAULTS"));
}

#[test]
fn a_whisper_model_loads_on_the_cpu_with_its_defaults_and_transcribes() {
    let mut h = kinds_app("kinds-stt-load", egui::vec2(1280.0, 800.0));
    h.state_mut().open_load_dialog(&whisper());
    h.run();
    {
        let d = h.state_mut().speech_load.as_mut().unwrap();
        d.language = "de".into();
        d.task = "translate".into();
        d.served_names = "whisper-1, tiny".into();
    }
    h.get_by_label("load model").click();
    h.run();
    pump_until(&mut h, 60, "whisper load", |a| a.loaded().is_some());
    h.run();
    let l = h.state().loaded().unwrap();
    assert_eq!(l.kind, ModelKind::Transcription);
    assert_eq!(l.served_names, ["whisper-1", "tiny"]);
    assert_eq!(l.engine.overrides.get(specrt::media::DEVICE_KEY), Some(&serde_json::json!("cpu")));
    let s = h.state().engine.handle().transcriber_of(None).expect("the transcriber is reachable");
    assert_eq!(s.info.device, "CPU");
    assert_eq!(s.defaults(), specrt::speech::service::Defaults { language: Some("de".into()), task: Some("translate".into()) });
    let pcm = vec![0.0f32; 9600];
    let heard = s.transcribe(pcm, 16_000, Default::default()).unwrap();
    assert_eq!((heard.language.as_deref(), heard.task.as_str()), (Some("de"), "translate"));
    assert_eq!(h.state().tab, Tab::Chat);
    for label in ["kind speech to text", "language de, translate", "/v1/audio/transcriptions", "start it on the Server tab"] {
        assert!(shows(&h, label), "{label}");
    }
    let saved = inference_bench_core::settings::Settings::load(&h.state().dir);
    assert_eq!(saved.engine_for(&l.display).overrides.get(specrt::speech::service::TASK_KEY), Some(&serde_json::json!("translate")));
    h.state_mut().open_load_dialog(&whisper());
    let d = h.state().speech_load.as_ref().unwrap();
    assert_eq!((d.language.as_str(), d.task.as_str(), d.served_names.as_str()), ("de", "translate", "whisper-1, tiny"), "the page reopens with what was loaded");
}

#[test]
fn a_speaker_loads_on_the_cpu_with_the_picked_default_voice() {
    let mut h = kinds_app("kinds-tts-load", egui::vec2(1280.0, 800.0));
    let m = speaker();
    h.state_mut().open_load_dialog(&m);
    h.run();
    h.state_mut().speech_load.as_mut().unwrap().voice = "Alfie".into();
    h.get_by_label("load model").click();
    h.run();
    pump_until(&mut h, 60, "speaker load", |a| a.loaded().is_some());
    h.run();
    let l = h.state().loaded().unwrap();
    assert_eq!((l.kind, l.served_names.clone()), (ModelKind::Speech, vec!["tts-1".to_string()]));
    let s = h.state().engine.handle().speaker_of(None).unwrap();
    assert_eq!((s.info.device.as_str(), s.default_voice().as_str()), ("CPU", "Alfie"));
    assert_eq!(s.pick("alloy").unwrap().unwrap().0.name, "Alfie");
    assert!(shows(&h, "kind text to speech") && shows(&h, "voice Alfie"));
}

#[test]
fn the_speech_pages_offer_the_gpu_and_the_cpu_and_pick_the_freest_gpu() {
    let mut h = kinds_app("kinds-device", egui::vec2(1280.0, 800.0));
    with_gpu(&mut h, 0, 96 << 30);
    let mk = |i: usize, used: u64| inference_bench_core::gpu::GpuStats {
        name: format!("card{i}"),
        used_bytes: used,
        total_bytes: 96 << 30,
        util_percent: None,
        uuid: format!("GPU-{i}"),
        own_bytes: 0,
        display: false,
        index: Some(i as u32),
        others: Vec::new(),
    };
    h.state_mut().gpu = vec![mk(0, 90 << 30), mk(1, 1 << 30)];
    h.state_mut().open_load_dialog(&whisper());
    h.run();
    assert_eq!(h.state().speech_load.as_ref().unwrap().device, crate::loadpage::Device::Gpu(1));
    let o = h.state().speech_load.as_ref().unwrap().overrides();
    assert_eq!(o.get(specrt::media::DEVICE_KEY), Some(&serde_json::json!(1)));
    assert!(!o.contains_key(specrt::speech::service::LANGUAGE_KEY), "auto writes no language");
}

fn chip_counts(h: &Harness<'static, App>) -> Vec<String> {
    crate::kinds::ALL
        .iter()
        .filter_map(|k| {
            let name = match k {
                ModelKind::Duplex => "duplex",
                k => crate::kinds::label(*k),
            };
            h.query_all(
                egui_kittest::kittest::by()
                    .predicate(move |n| n.role() == egui::accesskit::Role::Button && n.label().is_some_and(|l| l.starts_with(name) && l[name.len()..].trim().parse::<usize>().is_ok())),
            )
            .next()
            .and_then(|n| n.accesskit_node().label().map(|l| l.to_string()))
        })
        .collect()
}

fn cards(h: &Harness<'static, App>) -> Vec<String> {
    h.state().library.iter().filter(|m| h.query_by_label(&m.name).is_some()).map(|m| m.name.clone()).collect()
}

#[test]
fn each_kind_chip_shows_only_that_kind_with_the_right_counts_and_works_with_search_and_unusable() {
    let mut h = kinds_app("kinds-filter", egui::vec2(1280.0, 1600.0));
    h.run();
    assert_eq!(chip_counts(&h), ["text 1", "speech to text 1", "text to speech 1", "image 1", "video 1", "duplex 1"]);
    h.get_by_label("all 6");
    for chip in ["speech to text 1", "text to speech 1"] {
        h.get_by_label(chip).click();
        h.run();
        let shown = cards(&h);
        let want: Vec<String> = h.state().library.iter().filter(|m| h.state().settings.library_kinds.contains(&m.kind) && crate::models::runs_here(m)).map(|m| m.name.clone()).collect();
        assert_eq!(shown, want, "{chip}");
    }
    assert_eq!(h.state().settings.library_kinds, [ModelKind::Transcription, ModelKind::Speech].into());
    assert_eq!(cards(&h).len(), 2);
    h.get_by_label("text to speech 1").click();
    h.run();
    assert_eq!(cards(&h), [whisper().name]);
    h.state_mut().models.library_query = text_model().name;
    h.run();
    assert!(cards(&h).is_empty(), "the search and the kind both apply");
    assert!(shows(&h, "no model matches"));
    h.state_mut().models.library_query.clear();
    h.run();
    h.get_by_label("all 6").click();
    h.run();
    assert!(h.state().settings.library_kinds.is_empty());
    assert_eq!(cards(&h).len(), 6);
    h.get_by_label("text 1").click();
    h.run();
    assert_eq!(cards(&h), [text_model().name]);
    h.state_mut().models.show_all = true;
    h.run();
    assert_eq!(chip_counts(&h)[0], "text 2", "show unusable counts the unsupported text model too");
    assert_eq!(cards(&h), [text_model().name, "Weird-7B".to_string()]);
}

fn harness_in(dir: PathBuf, size: egui::Vec2) -> Harness<'static, App> {
    Harness::builder().with_size(size).with_max_steps(100).with_accessibility_check(false).allow_missing_glyphs().build_eframe(move |cc| {
        egui_bench::install(&cc.egui_ctx);
        let mut app = App::bare(dir, wake_for(&cc.egui_ctx), &cc.egui_ctx);
        app.tab = Tab::Models;
        app.library = every_kind();
        app
    })
}

#[test]
fn the_kind_filters_survive_a_restart() {
    let mut h = kinds_app("kinds-persist", egui::vec2(1280.0, 1200.0));
    h.run();
    h.get_by_label("speech to text 1").click();
    h.run();
    h.state_mut().models.pane = crate::models::Pane::Discover;
    h.run();
    h.get_by_label("text to speech").click();
    h.run();
    let dir = h.state().dir.clone();
    drop(h);
    let mut again = harness_in(dir, egui::vec2(1280.0, 1200.0));
    again.run();
    assert_eq!(again.state().settings.library_kinds, [ModelKind::Transcription].into());
    assert_eq!(again.state().settings.discover_kinds, [ModelKind::Speech].into());
    assert_eq!(cards(&again), [whisper().name]);
}

#[test]
fn the_discover_chips_ask_the_hub_for_the_picked_tasks() {
    use crate::models::hub_tasks;
    assert_eq!(hub_tasks(&Default::default()), ["text-generation", "automatic-speech-recognition", "text-to-speech", "text-to-image"]);
    assert_eq!(hub_tasks(&[ModelKind::Transcription].into()), ["automatic-speech-recognition"]);
    assert_eq!(hub_tasks(&[ModelKind::Speech, ModelKind::Text].into()), ["text-generation", "text-to-speech"]);
    let mut h = harness_at("kinds-discover", Tab::Models, egui::vec2(1280.0, 800.0));
    h.state_mut().models.pane = crate::models::Pane::Discover;
    h.run();
    for chip in ["all", "text", "speech to text", "text to speech", "image"] {
        h.get_by_label(chip);
    }
    assert!(h.query_by_label("video").is_none() && h.query_by_label("duplex").is_none(), "the hub has no task tag the engine can serve for these");
}

fn pages() -> Vec<(&'static str, LocalModel)> {
    let mut all: Vec<(&'static str, LocalModel)> = ["stt", "tts", "image", "video", "duplex"].into_iter().zip(every_kind()).collect();
    all.push(("text", text_model()));
    all
}

#[test]
fn every_load_page_fits_the_desktop_and_a_phone_without_spilling_sideways() {
    for size in [egui::vec2(1280.0, 800.0), egui::vec2(390.0, 844.0)] {
        for (name, m) in pages() {
            let mut h = kinds_app(&format!("kinds-fit-{name}-{}", size.x), size);
            with_gpu(&mut h, 0, 96 << 30);
            h.state_mut().open_load_dialog(&m);
            h.run();
            for label in ["load model", "cancel"] {
                let r = h.get_all_by_label(label).last().unwrap().rect();
                assert!(r.left() >= 0.0 && r.right() <= size.x + 0.5 && r.bottom() <= size.y + 0.5, "{name} {label} at {r:?} in {size:?}");
            }
        }
        let mut h = kinds_app(&format!("kinds-fit-list-{}", size.x), size);
        h.run();
        for chip in chip_counts(&h) {
            let r = h.get_by_label(&chip).rect();
            assert!(r.left() >= 0.0 && r.right() <= size.x + 0.5, "{chip} at {r:?} in {size:?}");
        }
    }
}

#[test]
#[ignore = "renders with wgpu; run with SHOTS=dir"]
fn screenshots_of_every_load_page_and_the_filtered_list_at_desktop_and_phone_width() {
    let out = shots_dir();
    std::fs::create_dir_all(&out).unwrap();
    for (size_name, size) in [("desktop-1280x800", egui::vec2(1280.0, 800.0)), ("phone-390x844", egui::vec2(390.0, 844.0))] {
        for (name, m) in pages() {
            let mut h = kinds_app(&format!("kinds-shot-{name}-{size_name}"), size);
            with_gpu(&mut h, 0, 96 << 30);
            h.state_mut().open_load_dialog(&m);
            h.run();
            h.render().unwrap().save(out.join(format!("load-{name}-{size_name}.png"))).unwrap();
        }
        let mut h = kinds_app(&format!("kinds-shot-list-{size_name}"), size);
        h.run();
        h.render().unwrap().save(out.join(format!("models-all-{size_name}.png"))).unwrap();
        h.get_by_label("speech to text 1").click();
        h.run();
        h.render().unwrap().save(out.join(format!("models-speech-to-text-{size_name}.png"))).unwrap();
        let mut h = kinds_app(&format!("kinds-shot-served-{size_name}"), size);
        h.state_mut().open_load_dialog(&whisper());
        h.run();
        h.get_by_label("load model").click();
        h.run();
        pump_until(&mut h, 60, "whisper load", |a| a.loaded().is_some());
        h.run();
        h.render().unwrap().save(out.join(format!("served-stt-{size_name}.png"))).unwrap();
        h.state_mut().settings.server.port = 0;
        let handle = h.state().engine.handle();
        h.state_mut().server.start(handle, 0, "", false, false);
        h.run();
        h.render().unwrap().save(out.join(format!("served-stt-on-{size_name}.png"))).unwrap();
        h.state_mut().server.stop();
    }
}
