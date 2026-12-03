#![cfg(all(feature = "metal", target_os = "macos"))]

use specrt::backends::Backend;
use specrt::backends::metal::{Metal, MetalOptions};
use specrt::spec::Spec;
use specrt::weights::{Checkpoint, Matrix, Mixer};
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

fn gguf() -> std::path::PathBuf {
    dirs::home_dir().unwrap().join(".cache/specrt-gguf/Qwen3-0.6B-Q4_K_M.gguf")
}

fn weights(options: MetalOptions) -> (Vec<Vec<u8>>, u64) {
    let spec = Spec::from_gguf_file(&gguf()).unwrap();
    let ck = Checkpoint::for_repo(gguf().to_str().unwrap()).unwrap();
    let be = Metal::with_options(None, options).unwrap();
    let mut out = Vec::new();
    let mut each = |m: &Matrix| {
        let Matrix::Ggml(rows) = m else { return };
        let parts: Vec<&[u8]> = rows.parts.iter().map(|p| p.as_ref()).collect();
        let mapped = matches!(rows.parts.as_slice(), [std::borrow::Cow::Borrowed(_)]);
        let b = be.alloc_weights(&parts, mapped).unwrap();
        out.push(be.download(&b, 0, rows.len_bytes() as u64).unwrap());
    };
    for i in 0..spec.layers.count {
        let l = ck.layer_at(&spec, i, i).unwrap();
        let Mixer::Attention(at) = &l.mixer else { panic!("attention layer") };
        for m in [&at.qkv, &at.o, &l.gate_up, &l.down] {
            each(m);
        }
    }
    (out, be.no_copy_buffers())
}

#[test]
fn memory_admission_refuses_before_allocating_with_a_lowered_limit() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let m = Metal::with_options(None, MetalOptions { working_set_limit: Some(1 << 20), ..MetalOptions::default() }).unwrap();
    let kept = m.alloc(600 << 10).unwrap();
    let before = m.resident_bytes();
    let err = m.alloc(600 << 10).err().expect("the second buffer passes the limit");
    let named = err.downcast_ref::<specrt::backends::admission::WorkingSetExceeded>().expect("a named error");
    assert_eq!(named.limit, 1 << 20);
    assert_eq!(m.resident_bytes(), before);
    drop(kept);
    assert_eq!(m.resident_bytes(), 0);
    m.alloc(600 << 10).unwrap();
}

#[test]
fn keep_warm_ticks_while_idle_and_zero_turns_it_off() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let off = Metal::with_options(None, MetalOptions { keep_warm_s: 0, ..MetalOptions::default() }).unwrap();
    let on = Metal::with_options(None, MetalOptions { keep_warm_s: 1, ..MetalOptions::default() }).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(3500));
    assert_eq!(off.keep_warm_ticks(), 0);
    assert!(on.keep_warm_ticks() >= 2, "{} ticks", on.keep_warm_ticks());
}

#[test]
#[ignore = "load measurement, MODEL=<gguf> MODE=copy|nocopy, run under /usr/bin/time -l"]
fn load_weights_only() {
    let path = std::env::var("MODEL").unwrap();
    let nocopy = std::env::var("MODE").unwrap() == "nocopy";
    let started = std::time::Instant::now();
    let spec = Spec::from_gguf_file(std::path::Path::new(&path)).unwrap();
    let ck = Checkpoint::for_repo(&path).unwrap();
    let be = Metal::with_options(None, MetalOptions { nocopy_weights: nocopy, ..MetalOptions::default() }).unwrap();
    let mut kept = Vec::new();
    for i in 0..spec.layers.count {
        let l = ck.layer_at(&spec, i, i).unwrap();
        let Mixer::Attention(at) = &l.mixer else { panic!("attention layer") };
        for m in [&at.qkv, &at.o, &l.gate_up, &l.down] {
            let Matrix::Ggml(rows) = m else { continue };
            let parts: Vec<&[u8]> = rows.parts.iter().map(|p| p.as_ref()).collect();
            let mapped = matches!(rows.parts.as_slice(), [std::borrow::Cow::Borrowed(_)]);
            kept.push(be.alloc_weights(&parts, mapped).unwrap());
        }
    }
    println!("LOAD mode={} secs={:.2} resident_mib={} nocopy_buffers={}", if nocopy { "nocopy" } else { "copy" }, started.elapsed().as_secs_f64(), be.resident_bytes() >> 20, be.no_copy_buffers());
}

#[test]
#[ignore = "idle latency measurement, IDLE_S=<seconds> KEEP_WARM=<seconds>"]
fn first_dispatch_after_idle() {
    let idle: u64 = std::env::var("IDLE_S").unwrap().parse().unwrap();
    let warm: u32 = std::env::var("KEEP_WARM").unwrap().parse().unwrap();
    let spec = Spec::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("specs/qwen3-0.6b.kir")).unwrap();
    let mut m = Metal::with_options(None, MetalOptions { keep_warm_s: warm, ..MetalOptions::default() }).unwrap();
    m.compile(&specrt::wgsl::generate_msl(&spec, 64, &m.target()).unwrap()).unwrap();
    let width = spec.dims.hidden;
    let rows = 64usize;
    let x = m.alloc((rows * width * 4) as u64).unwrap();
    let w = m.alloc((width * 4) as u64).unwrap();
    let o = m.alloc((rows * width * 4) as u64).unwrap();
    let resident: Vec<_> = (0..24).map(|_| m.alloc(128 << 20).unwrap()).collect();
    let mut run = |m: &mut Metal| {
        let started = std::time::Instant::now();
        m.dispatch("rmsnorm", &[&x, &w, &o], [0; 8], [rows as u32, 1, 1]).unwrap();
        m.submit().unwrap();
        started.elapsed().as_secs_f64() * 1e3
    };
    let hot = (0..5).map(|_| run(&mut m)).fold(f64::MAX, f64::min);
    std::thread::sleep(std::time::Duration::from_secs(idle));
    let after = run(&mut m);
    println!("IDLE idle_s={idle} keep_warm_s={warm} hot_ms={hot:.3} first_ms={after:.3} ticks={} resident={}", m.keep_warm_ticks(), resident.len());
}

#[test]
fn the_default_limit_is_the_shared_budget() {
    let m = Metal::new(None).unwrap();
    assert_eq!(Some(m.working_set_limit()), specrt::backends::metal::working_set_budget());
}

#[test]
fn nocopy_weights_read_back_identical_to_copied_weights() {
    if !gguf().exists() {
        eprintln!("skipped: {} is missing", gguf().display());
        return;
    }
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let (copied, none) = weights(MetalOptions { nocopy_weights: false, ..MetalOptions::default() });
    let (mapped, some) = weights(MetalOptions::default());
    assert_eq!(none, 0);
    assert!(some > 0, "no weight was mapped without a copy");
    assert_eq!(copied.len(), mapped.len());
    assert!(copied == mapped);
}

fn at_qkv<'a>(l: &'a specrt::weights::Layer<'a>) -> &'a Matrix {
    let Mixer::Attention(at) = &l.mixer else { panic!("attention") };
    &at.qkv
}

fn at_o<'a>(l: &'a specrt::weights::Layer<'a>) -> &'a Matrix {
    let Mixer::Attention(at) = &l.mixer else { panic!("attention") };
    &at.o
}

#[test]
fn a_nocopy_weight_gives_the_same_msl_gemv_output_as_a_copied_one() {
    if !gguf().exists() {
        return;
    }
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let ck = Checkpoint::for_repo(gguf().to_str().unwrap()).unwrap();
    let spec = Spec::from_gguf_file(&gguf()).unwrap();
    let mut be = Metal::new(None).unwrap();
    let mut mapped_seen = 0;
    let mut bad = Vec::new();
    let mut held = Vec::new();
    for layer in 0..spec.layers.count {
        let l = ck.layer_at(&spec, layer, layer).unwrap();
        for m in [at_qkv(&l), at_o(&l), &l.gate_up, &l.down] {
            if let Matrix::Ggml(rows) = m
                && matches!(rows.parts.as_slice(), [std::borrow::Cow::Borrowed(_)])
            {
                held.push(be.alloc_weights(&[rows.parts[0].as_ref()], true).unwrap());
            }
        }
    }
    for layer in 0..spec.layers.count {
        let l = ck.layer_at(&spec, layer, layer).unwrap();
        for (what, m) in [("qkv", at_qkv(&l)), ("o", at_o(&l)), ("gate_up", &l.gate_up), ("down", &l.down)] {
            let Matrix::Ggml(rows) = m else { continue };
            if !matches!(rows.parts.as_slice(), [std::borrow::Cow::Borrowed(_)]) {
                continue;
            }
            mapped_seen += 1;
            let parts: Vec<&[u8]> = rows.parts.iter().map(|p| p.as_ref()).collect();
            let (n, k) = (rows.rows.len(), rows.cols);
            let key = specrt::wgsl::GemvKey { bf16: false, n, k, residual: what == "o" || what == "down", bias: false, format: specrt::wgsl::packed_gemv_format(&rows.rows) };
            let (kernel, launch) = specrt::wgsl::msl_gemv(&be.target(), key).unwrap();
            be.compile(&[kernel]).unwrap();
            let table = be.alloc(n as u64 * 4).unwrap();
            be.upload(&table, 0, &rows.rows.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
            let x = be.alloc(k as u64 * 4).unwrap();
            be.upload(&x, 0, &(0..k).flat_map(|i| (((i * 7) % 13) as f32 / 13.0 - 0.5).to_le_bytes()).collect::<Vec<u8>>());
            let mut outputs = Vec::new();
            for mapped in [false, true] {
                let w = if mapped { &held[mapped_seen - 1] } else { &be.alloc_weights(&parts, false).unwrap() };
                let out = be.alloc(n as u64 * 4).unwrap();
                be.dispatch(launch.name, &[w, &table, &x, &out], [0; 8], [(n as u32).div_ceil(launch.rows_per_group), 1, 1]).unwrap();
                be.submit().unwrap();
                outputs.push(be.download(&out, 0, n as u64 * 4).unwrap());
            }
            let floats = |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>();
            let (copied, mapped) = (floats(&outputs[0]), floats(&outputs[1]));
            assert!(copied.iter().all(|v| v.is_finite()), "the copied output is not finite");
            if copied != mapped {
                bad.push(format!("layer {layer} {what} ({} bytes at page offset {}) first {:?} vs {:?}", rows.len_bytes(), parts[0].as_ptr() as usize % 16384, &mapped[..2], &copied[..2]));
            }
        }
    }
    assert!(mapped_seen > 0 && be.no_copy_buffers() > 0, "no weight was mapped without a copy");
    assert!(bad.is_empty(), "NoCopy output differs from the copied output for {} of {mapped_seen} matrices: {:#?}", bad.len(), &bad[..bad.len().min(6)]);
}

#[test]
fn a_dense_model_with_nocopy_weights_gives_the_same_logits_as_with_copied_weights() {
    if !gguf().exists() {
        return;
    }
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let spec = Spec::from_gguf_file(&gguf()).unwrap();
    let prompt = [785u32, 6722, 315, 9625, 374, 12095, 13];
    let mut logits = Vec::new();
    for nocopy_weights in [false, true] {
        let be = Metal::with_options(None, MetalOptions { nocopy_weights, ..MetalOptions::default() }).unwrap();
        let mut dense = specrt::backends::dense::Dense::load(be, &spec, 64).unwrap();
        logits.push(dense.prompt_logits(&prompt).unwrap());
    }
    assert!(logits[0].iter().all(|v| v.is_finite()), "copied logits are not finite");
    assert!(logits[1].iter().all(|v| v.is_finite()), "NoCopy logits are not finite");
    assert!(logits[0] == logits[1], "NoCopy logits differ from copied logits");
}

#[test]
fn a_weight_load_past_the_limit_is_refused_by_name() {
    if !gguf().exists() {
        return;
    }
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let ck = Checkpoint::for_repo(gguf().to_str().unwrap()).unwrap();
    let spec = Spec::from_gguf_file(&gguf()).unwrap();
    let be = Metal::with_options(None, MetalOptions { working_set_limit: Some(1 << 20), ..MetalOptions::default() }).unwrap();
    let l = ck.layer_at(&spec, 0, 0).unwrap();
    let Matrix::Ggml(rows) = &l.gate_up else { panic!("a ggml matrix") };
    let parts: Vec<&[u8]> = rows.parts.iter().map(|p| p.as_ref()).collect();
    let err = be.alloc_weights(&parts, true).err().expect("1 MiB cannot hold a layer");
    assert!(format!("{err:#}").contains("would pass its GPU working set"), "{err:#}");
    assert_eq!(be.resident_bytes(), 0);
}

#[test]
fn icb_replay_and_pipelined_steps_give_the_same_logits_and_tokens_as_the_plain_path() {
    if !gguf().exists() {
        return;
    }
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let spec = Spec::from_gguf_file(&gguf()).unwrap();
    let prompt = [785u32, 6722, 315, 9625, 374, 12095, 13];
    let mut runs = Vec::new();
    for (graphs, pipeline_depth) in [(false, 0), (false, 2), (true, 0), (true, 2)] {
        let be = Metal::with_options(None, MetalOptions { graphs, pipeline_depth, ..MetalOptions::default() }).unwrap();
        let mut dense = specrt::backends::dense::Dense::load(be, &spec, 128).unwrap();
        let logits = dense.prompt_logits(&prompt).unwrap();
        let first = dense.generate(&prompt, 40, specrt::runtime::Sampling::GREEDY).unwrap().tokens;
        let second = dense.generate(&prompt, 40, specrt::runtime::Sampling::GREEDY).unwrap().tokens;
        assert_eq!(first, second, "graphs={graphs} depth={pipeline_depth}: a second generate differs");
        runs.push((logits, first));
    }
    for (i, run) in runs.iter().enumerate().skip(1) {
        assert!(run.0 == runs[0].0, "run {i}: logits differ from the plain path");
        assert_eq!(run.1, runs[0].1, "run {i}: greedy tokens differ from the plain path");
    }
}

fn engine_models() -> Vec<std::path::PathBuf> {
    let home = dirs::home_dir().unwrap();
    [".cache/specrt-gguf/Qwen3-0.6B-Q4_K_M.gguf", "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf"].iter().map(|p| home.join(p)).filter(|p| p.exists()).collect()
}

fn runtime(nocopy_weights: bool, keep_warm_s: u32) -> specrt::spec::RuntimeOptions {
    specrt::spec::RuntimeOptions { backend: specrt::spec::BackendChoice::Metal, nocopy_weights, keep_warm_s, ..specrt::spec::RuntimeOptions::default() }
}

#[test]
fn greedy_text_is_identical_with_and_without_nocopy_weights() {
    let models = engine_models();
    if models.is_empty() {
        eprintln!("skipped: no gguf model is present");
        return;
    }
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let prompts = ["The capital of France is", "def fibonacci(n):", "Water boils at a temperature of"];
    for model in models {
        let mut texts = Vec::new();
        for nocopy in [false, true] {
            let mut engine = specrt::engine::Engine::load_with(model.to_str().unwrap(), Some(256), Some(&runtime(nocopy, 0))).unwrap();
            let replies: Vec<String> = prompts.iter().map(|p| engine.generate(p, 24, specrt::runtime::Sampling::GREEDY).unwrap().text).collect();
            assert!(replies.iter().all(|t| !t.is_empty()), "{}: empty reply", model.display());
            texts.push(replies);
        }
        assert_eq!(texts[0], texts[1], "{}: NoCopy greedy text differs", model.display());
    }
}

#[test]
#[ignore = "TTFT after idle, MODEL=<gguf> IDLE_S=<seconds> KEEP_WARM=<seconds>, run after sudo purge"]
fn time_to_first_token_after_idle() {
    let model = std::env::var("MODEL").unwrap();
    let idle: u64 = std::env::var("IDLE_S").unwrap().parse().unwrap();
    let warm: u32 = std::env::var("KEEP_WARM").unwrap().parse().unwrap();
    let mut engine = specrt::engine::Engine::load_with(&model, Some(256), Some(&runtime(true, warm))).unwrap();
    let prompt = "The capital of France is";
    let first = |e: &mut specrt::engine::Engine| {
        let started = std::time::Instant::now();
        e.generate(prompt, 1, specrt::runtime::Sampling::GREEDY).unwrap();
        started.elapsed().as_secs_f64() * 1e3
    };
    let hot = (0..3).map(|_| first(&mut engine)).fold(f64::MAX, f64::min);
    std::thread::sleep(std::time::Duration::from_secs(idle));
    let after = first(&mut engine);
    println!("TTFT idle_s={idle} keep_warm_s={warm} hot_ms={hot:.1} first_ms={after:.1}");
}
