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
fn keep_warm_ticks_while_idle_and_is_off_by_default() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let off = Metal::new(None).unwrap();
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
