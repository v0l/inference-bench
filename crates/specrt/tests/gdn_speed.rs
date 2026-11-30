use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use specrt::codegen::Module;
use specrt::jit::Jit;
use specrt::spec::Spec;
use std::path::Path;

fn data(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    (0..len).map(|i| (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) & 0xffff) as f32 / 65535.0 * scale - scale / 2.0).collect()
}

fn time_ms(ctx: &std::sync::Arc<CudaContext>, stream: &std::sync::Arc<cudarc::driver::CudaStream>, f: &dyn Fn()) -> f32 {
    f();
    f();
    let mut times = Vec::new();
    for _ in 0..10 {
        let e0 = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        e0.record(stream).unwrap();
        f();
        let e1 = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        e1.record(stream).unwrap();
        stream.synchronize().unwrap();
        times.push(e0.elapsed_ms(&e1).unwrap());
    }
    times.sort_by(f32::total_cmp);
    times[5]
}

fn state_data(len: usize, seed: u32, scale: f32, dtype: specrt::spec::SsmDtype) -> Vec<f32> {
    let v = data(len, seed, scale);
    let half = |x: f32| match dtype {
        specrt::spec::SsmDtype::F16 => half_bits(x),
        _ => (x.to_bits() >> 16) as u16,
    };
    if dtype.is_f32() {
        return v;
    }
    v.chunks(2).map(|p| f32::from_bits(half(p[0]) as u32 | (half(p[1]) as u32) << 16)).collect()
}

fn half_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if e <= 0 {
        return sign;
    }
    sign | ((e as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

fn check_against_baseline(tokens: usize, name: &str, host: &[f32]) -> String {
    let hash = host.iter().fold(0xcbf29ce484222325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3));
    let Ok(dir) = std::env::var("SPECRT_GDN_BASELINE") else { return format!("{hash:016x}") };
    let path = Path::new(&dir).join(format!("{name}-{tokens}.bin"));
    let Ok(bytes) = std::fs::read(&path) else {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        return format!("{hash:016x} saved");
    };
    let base: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let scale = base.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let diff = base.iter().zip(host).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    let same = base.iter().zip(host).all(|(a, b)| a.to_bits() == b.to_bits());
    format!("{hash:016x} {} max_abs_diff {diff:.3e} of {scale:.3e}", if same { "bit-identical" } else { "differs" })
}

#[test]
#[ignore = "needs a CUDA GPU with NVRTC"]
fn gdn_recurrent_state_kernels_speed_on_27b_shaped_layers() {
    let dtypes: Vec<specrt::spec::SsmDtype> = std::env::var("SPECRT_GDN_STATE").unwrap_or("f32,bf16".into()).split(',').map(|v| serde_json::from_value(serde_json::json!(v)).unwrap()).collect();
    for dtype in dtypes {
        gdn_state_speed(dtype);
    }
}

fn gdn_state_speed(dtype: specrt::spec::SsmDtype) {
    let mut spec = Spec::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.8-27b.toml")).unwrap();
    spec.runtime.ssm_dtype = dtype;
    let la = spec.linear_attention.clone().unwrap();
    let (vh, d) = (la.value_heads, la.key_head_dim);
    let layers = spec.linear_layers();
    let ctx = CudaContext::new(0).unwrap();
    let wall = specrt::bandwidth::probe(&ctx).unwrap();
    let jit = Jit::new(ctx.clone(), std::env::temp_dir().join(format!("specrt-gdn-state-{}", std::process::id()))).unwrap();
    let stream = ctx.default_stream();
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    let module = Module::generate_kv(&spec, 4096, 1, &target).unwrap();
    let loaded = jit.load(&module).unwrap();
    let verify = loaded.function("gdn_verify").unwrap();
    let commit = loaded.function("gdn_commit").unwrap();
    let step = loaded.function("gdn_step").unwrap();
    let threads = (d * kir::linear::LinearTuning::for_target(&target).ksplit) as u32;
    let k1 = spec.speculative().map_or(3, |m| m.draft_tokens + 1);
    let state_seq = layers * vh * d * d;
    let unit = |v: Vec<f32>| stream.clone_htod(&v).unwrap();
    let neg_a = unit(data(vh, 6, 1.0).iter().map(|v| -0.5 - v.abs()).collect());
    let dt_bias = unit(data(vh, 7, 0.2));
    let norm_w = unit(data(d, 8, 0.4).iter().map(|v| v + 1.0).collect());
    eprintln!("state {dtype:?}: probe read {:.0} GB/s copy {:.0} GB/s, {layers} layers, k+1 = {k1}", wall.read_gbs, wall.copy_gbs);
    for (name, f) in [("gdn_verify", &verify), ("gdn_commit", &commit), ("gdn_step", &step)] {
        let blocks = f.occupancy_max_active_blocks_per_multiprocessor(threads, 0, None).unwrap();
        let local = f.get_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
        eprintln!("  {name}: {} registers, {local} B local, {blocks} blocks of {threads} threads per SM", f.num_regs().unwrap());
    }
    let seqs: Vec<usize> = std::env::var("SPECRT_GDN_SEQS").unwrap_or("1,8,16,32".into()).split(',').map(|v| v.parse().unwrap()).collect();
    for nseq in seqs {
        let rows = nseq * k1;
        let state = unit(state_data(nseq * state_seq, 9, 0.02, dtype));
        let mix = unit(data(rows * la.conv_dim(), 3, 1.0));
        let lin = unit(data(rows * la.in_proj_rows(), 10, 1.0));
        let ba = unit(data(rows * la.ba_rows(), 11, 1.0));
        let out = stream.alloc_zeros::<f32>(rows * la.value_dim()).unwrap();
        let logged = nseq * layers * k1;
        let klog = stream.alloc_zeros::<f32>(logged * la.value_dim()).unwrap();
        let dlog = stream.alloc_zeros::<f32>(logged * la.value_dim()).unwrap();
        let glog = stream.alloc_zeros::<f32>(logged * vh).unwrap();
        let vslots = stream.clone_htod(&(0..rows as i32).map(|r| r / k1 as i32).collect::<Vec<i32>>()).unwrap();
        let sslots = stream.clone_htod(&(0..nseq as i32).collect::<Vec<i32>>()).unwrap();
        let none = stream.alloc_zeros::<i32>(nseq).unwrap();
        let pend = stream.clone_htod(&(0..nseq).map(|s| [2, 3, 2, 3, 1][s % 5]).collect::<Vec<i32>>()).unwrap();
        let (seq_slots, k1_i, log_rows) = (layers as i32, k1 as i32, k1 as i32);
        let run_verify = |pend: &cudarc::driver::CudaSlice<i32>| {
            for l in 0..layers {
                let slot = l as i32;
                let mut b = stream.launch_builder(&verify);
                b.arg(&mix).arg(&lin).arg(&ba).arg(&neg_a).arg(&dt_bias).arg(&norm_w).arg(&state).arg(&out).arg(&klog).arg(&dlog).arg(&glog).arg(pend).arg(&slot).arg(&seq_slots).arg(&vslots).arg(&k1_i).arg(&log_rows);
                unsafe { b.launch(LaunchConfig { grid_dim: (vh as u32, nseq as u32, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            }
        };
        let run_commit = || {
            let mut b = stream.launch_builder(&commit);
            b.arg(&state).arg(&klog).arg(&dlog).arg(&glog).arg(&pend).arg(&seq_slots).arg(&vslots).arg(&k1_i).arg(&log_rows);
            unsafe { b.launch(LaunchConfig { grid_dim: (vh as u32, nseq as u32, layers as u32), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        };
        let run_step = || {
            for l in 0..layers {
                let slot = l as i32;
                let mut b = stream.launch_builder(&step);
                b.arg(&mix).arg(&lin).arg(&ba).arg(&neg_a).arg(&dt_bias).arg(&norm_w).arg(&state).arg(&out).arg(&slot).arg(&seq_slots).arg(&sslots);
                unsafe { b.launch(LaunchConfig { grid_dim: (vh as u32, nseq as u32, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            }
        };
        let bytes = (nseq * state_seq * dtype.bytes()) as f64;
        let v = time_ms(&ctx, &stream, &|| run_verify(&none));
        let f = time_ms(&ctx, &stream, &|| run_verify(&pend));
        let c = time_ms(&ctx, &stream, &run_commit);
        let s = time_ms(&ctx, &stream, &run_step);
        let gbs = |b: f64, ms: f32| b / ms as f64 / 1e6;
        eprintln!(
            "seqs={nseq}: round (verify with replay and store) {f:.3} ms ({:.0} GB/s, {:.0}% of copy); verify alone {v:.3} ms ({:.0} GB/s read, {:.0}% of probe); flush commit {c:.3} ms ({:.0} GB/s); step {s:.3} ms ({:.0} GB/s, {:.0}% of copy)",
            gbs(2.0 * bytes, f),
            100.0 * gbs(2.0 * bytes, f) / wall.copy_gbs,
            gbs(bytes, v),
            100.0 * gbs(bytes, v) / wall.read_gbs,
            gbs(2.0 * bytes, c),
            gbs(2.0 * bytes, s),
            100.0 * gbs(2.0 * bytes, s) / wall.copy_gbs,
        );
    }
}

#[test]
#[ignore = "needs a CUDA GPU with NVRTC"]
fn gdn_scan_launched_before_a_delayed_prep_waits_and_matches_in_order() {
    let spec = Spec::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.8-27b.toml")).unwrap();
    let la = spec.linear_attention.clone().unwrap();
    let (kh, vh, d) = (la.key_heads, la.value_heads, la.key_head_dim);
    let ctx = CudaContext::new(0).unwrap();
    let jit = Jit::new(ctx.clone(), std::env::temp_dir().join(format!("specrt-gdn-order-{}", std::process::id()))).unwrap();
    let stream = ctx.new_stream().unwrap();
    let (_, top) = cudarc::driver::result::stream::get_priority_range().unwrap();
    let side = ctx.new_stream_with_priority(top).unwrap();
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    let tuning = kir::linear::LinearTuning::for_target(&target);
    let module = Module::generate_kv(&spec, 4096, 1, &target).unwrap();
    let loaded = jit.load(&module).unwrap();
    let prep = loaded.function("gdn_chunk_prep").unwrap();
    let scan = loaded.function("gdn_chunk_scan").unwrap();
    let smem = module.smem["gdn_chunk_prep"];
    specrt::jit::set_smem(&prep, smem).unwrap();
    let tokens = 1000usize;
    let chunks = tokens.div_ceil(tuning.chunk);
    let unit = |v: Vec<f32>| stream.clone_htod(&v).unwrap();
    let qn = unit(data(tokens * kh * d, 1, 0.2));
    let kn = unit(data(tokens * kh * d, 2, 0.2));
    let mix = unit(data(tokens * la.conv_dim(), 3, 1.0));
    let g = unit(data(tokens * vh, 4, -0.1).iter().map(|v| v - 0.05).collect());
    let beta = unit(data(tokens * vh, 5, 1.0).iter().map(|v| v + 0.5).collect());
    let padded = chunks * tuning.chunk;
    let zeros = |n: usize| stream.alloc_zeros::<f32>(n).unwrap();
    let (w, u, qe, kt) = (zeros(padded * vh * d), zeros(padded * vh * d), zeros(padded * vh * d), zeros(padded * vh * d));
    let (aqk, gc) = (zeros(chunks * vh * tuning.chunk * tuning.chunk), zeros(chunks * vh * tuning.chunk));
    let ready = stream.alloc_zeros::<u32>(chunks * vh).unwrap();
    let ntok = tokens as i32;
    let slot = 0i32;
    let prep_on = |s: &std::sync::Arc<cudarc::driver::CudaStream>, e: u32| {
        let mut b = s.launch_builder(&prep);
        b.arg(&qn).arg(&kn).arg(&mix).arg(&g).arg(&beta).arg(&w).arg(&u).arg(&aqk).arg(&gc).arg(&qe).arg(&kt).arg(&ntok).arg(&ready).arg(&e);
        unsafe { b.launch(LaunchConfig { grid_dim: (vh as u32, chunks as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem }) }.unwrap();
    };
    let scan_on = |s: &std::sync::Arc<cudarc::driver::CudaStream>, state: &cudarc::driver::CudaSlice<f32>, o: &cudarc::driver::CudaSlice<f32>, e: u32| {
        let mut b = s.launch_builder(&scan);
        b.arg(&w).arg(&qe).arg(&kt).arg(&u).arg(&aqk).arg(&gc).arg(state).arg(o).arg(&slot).arg(&ntok).arg(&ready).arg(&e);
        unsafe { b.launch(LaunchConfig { grid_dim: (vh as u32, (d / tuning.cols) as u32, 1), block_dim: (tuning.chunk_threads(), 1, 1), shared_mem_bytes: 0 }) }.unwrap();
    };
    let init = data(vh * d * d, 9, 0.02);
    let (s_order, o_order) = (unit(init.clone()), zeros(tokens * vh * d));
    prep_on(&stream, 1);
    scan_on(&stream, &s_order, &o_order, 1);
    stream.synchronize().unwrap();
    let (s_early, o_early) = (unit(init), zeros(tokens * vh * d));
    stream.synchronize().unwrap();
    scan_on(&side, &s_early, &o_early, 2);
    let spinning = side.record_event(None).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(300));
    assert!(!spinning.is_complete(), "the scan must still be waiting on epoch 2 before prep runs");
    prep_on(&stream, 2);
    let started = std::time::Instant::now();
    while !spinning.is_complete() {
        assert!(started.elapsed() < std::time::Duration::from_secs(20), "the scan never saw prep's flags");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    stream.synchronize().unwrap();
    for (name, a, b) in [("o", &o_order, &o_early), ("state", &s_order, &s_early)] {
        let (a, b) = (stream.clone_dtoh(a).unwrap(), stream.clone_dtoh(b).unwrap());
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "{name} differs between in order and scan first");
    }
}

#[test]
#[ignore = "needs a CUDA GPU with NVRTC"]
fn gdn_chunk_kernels_speed_on_a_27b_shaped_layer() {
    let exact = Spec::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.8-27b.toml")).unwrap();
    let mut act = exact.clone();
    act.linear_attention.as_mut().unwrap().numerics = specrt::spec::Numerics::Act;
    let mut classes: Vec<(String, Spec)> = vec![("exact".into(), exact.clone()), ("act".into(), act.clone())];
    if let Ok(sets) = std::env::var("SPECRT_GDN_PRODUCTS") {
        let named = |s: &str| -> Vec<specrt::spec::ChunkProduct> { toml::Value::try_from(s.split('+').collect::<Vec<_>>()).unwrap().try_into().unwrap() };
        let sets: Vec<String> = if sets == "each" { specrt::spec::ChunkProduct::ALL.iter().map(|p| format!("{p:?}").to_lowercase()).collect() } else { sets.split(',').map(str::to_string).collect() };
        let sets = sets.into_iter().map(|s| if s == "all" { "kk+qk+wy+ws+qs+av+kv".to_string() } else { s });
        for set in sets {
            let mut one = act.clone();
            one.linear_attention.as_mut().unwrap().act_products = named(&set);
            classes.push((format!("act-{set}"), one));
        }
    }
    let la = exact.linear_attention.clone().unwrap();
    let (kh, vh, d) = (la.key_heads, la.value_heads, la.key_head_dim);
    let ctx = CudaContext::new(0).unwrap();
    let jit = Jit::new(ctx.clone(), std::env::temp_dir().join(format!("specrt-gdn-speed-{}", std::process::id()))).unwrap();
    let jit = match std::env::var("SPECRT_GDN_JOBS") {
        Ok(j) => jit.with_limits(u64::MAX, j.parse().unwrap()),
        Err(_) => jit,
    };
    let stream = ctx.default_stream();
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    let tuning = kir::linear::LinearTuning::for_target(&target);
    let c = tuning.chunk;
    let cols = tuning.cols;
    let conv_dim = la.conv_dim();
    let lens: Vec<usize> = std::env::var("SPECRT_GDN_TOKENS").unwrap_or("1024,4096".into()).split(',').map(|v| v.parse().unwrap()).collect();
    for tokens in lens {
        let chunks = tokens.div_ceil(c);
        let unit = |v: Vec<f32>| stream.clone_htod(&v).unwrap();
        let qn = unit(data(tokens * kh * d, 1, 0.2));
        let kn = unit(data(tokens * kh * d, 2, 0.2));
        let mix = unit(data(tokens * conv_dim, 3, 1.0));
        let g = unit(data(tokens * vh, 4, -0.1).iter().map(|v| v - 0.05).collect());
        let beta = unit(data(tokens * vh, 5, 1.0).iter().map(|v| v + 0.5).collect());
        let mut exact_out: Vec<Vec<f32>> = Vec::new();
        for (class, spec) in classes.iter().map(|(c, s)| (c.as_str(), s)) {
            let module = Module::generate_kv(spec, 4096, 1, &target).unwrap();
            let loaded = jit.load(&module).unwrap();
            let prep = loaded.function("gdn_chunk_prep").unwrap();
            let scan = loaded.function("gdn_chunk_scan").unwrap();
            let smem = module.smem["gdn_chunk_prep"];
            use cudarc::driver::sys::CUfunction_attribute as A;
            prep.set_attribute(A::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32).unwrap();
            for (name, f, threads, dynamic) in [("prep", &prep, 256, smem), ("scan", &scan, tuning.chunk_threads(), 0)] {
                let blocks = f.occupancy_max_active_blocks_per_multiprocessor(threads, dynamic as usize, None).unwrap();
                let local = f.get_attribute(A::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
                let shared = f.get_attribute(A::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES).unwrap() + dynamic as i32;
                eprintln!("gdn {class} {name}: {} registers, {local} B local, {shared} B shared, {blocks} blocks of {threads} threads per SM", f.num_regs().unwrap());
            }
            let w = stream.alloc_zeros::<f32>(tokens * vh * d).unwrap();
            let u = stream.alloc_zeros::<f32>(tokens * vh * d).unwrap();
            let o = stream.alloc_zeros::<f32>(tokens * vh * d).unwrap();
            let aqk = stream.alloc_zeros::<f32>(chunks * vh * c * c).unwrap();
            let qe = stream.alloc_zeros::<f32>(tokens * vh * d).unwrap();
            let kt = stream.alloc_zeros::<f32>(tokens * vh * d).unwrap();
            let gc = stream.alloc_zeros::<f32>(chunks * vh * c).unwrap();
            let state = stream.alloc_zeros::<f32>(vh * d * d).unwrap();
            let ntok = tokens as i32;
            let slot = 0i32;
            let time = |f: &dyn Fn()| {
                f();
                f();
                let mut times = Vec::new();
                for _ in 0..10 {
                    let e0 = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
                    e0.record(&stream).unwrap();
                    f();
                    let e1 = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
                    e1.record(&stream).unwrap();
                    stream.synchronize().unwrap();
                    times.push(e0.elapsed_ms(&e1).unwrap());
                }
                times.sort_by(f32::total_cmp);
                (times[0], times[5])
            };
            let ready = stream.alloc_zeros::<u32>(chunks * vh).unwrap();
            let epoch = std::cell::Cell::new(0u32);
            let (_, top) = cudarc::driver::result::stream::get_priority_range().unwrap();
            let side = ctx.new_stream_with_priority(top).unwrap();
            let run_prep = || {
                epoch.set(epoch.get() + 1);
                let e = epoch.get();
                let mut b = stream.launch_builder(&prep);
                b.arg(&qn).arg(&kn).arg(&mix).arg(&g).arg(&beta).arg(&w).arg(&u).arg(&aqk).arg(&gc).arg(&qe).arg(&kt).arg(&ntok).arg(&ready).arg(&e);
                let cfg = LaunchConfig { grid_dim: (vh as u32, chunks as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
                unsafe { b.launch(cfg) }.unwrap();
            };
            let scan_on = |s: &std::sync::Arc<cudarc::driver::CudaStream>| {
                let e = epoch.get();
                let mut b = s.launch_builder(&scan);
                b.arg(&w).arg(&qe).arg(&kt).arg(&u).arg(&aqk).arg(&gc).arg(&state).arg(&o).arg(&slot).arg(&ntok).arg(&ready).arg(&e);
                let cfg = LaunchConfig { grid_dim: (vh as u32, (d / cols) as u32, 1), block_dim: (tuning.chunk_threads(), 1, 1), shared_mem_bytes: 0 };
                unsafe { b.launch(cfg) }.unwrap();
            };
            let run_scan = || scan_on(&stream);
            let run_both = || {
                let before = stream.record_event(None).unwrap();
                side.wait(&before).unwrap();
                run_prep();
                scan_on(&side);
                let after = side.record_event(None).unwrap();
                stream.wait(&after).unwrap();
            };
            run_prep();
            run_scan();
            stream.synchronize().unwrap();
            let mut line = String::new();
            for (i, (name, buf)) in [("o", &o), ("state", &state)].into_iter().enumerate() {
                let host = stream.clone_dtoh(buf).unwrap();
                line += &format!(" {name}={}", check_against_baseline(tokens, &format!("{class}-{name}"), &host));
                if class == "exact" {
                    exact_out.push(host);
                } else {
                    let base = &exact_out[i];
                    let scale = base.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let diff = base.iter().zip(&host).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                    line += &format!(" (against exact {diff:.3e} of {scale:.3e})");
                }
            }
            eprintln!("gdn tokens={tokens} {class}: outputs{line}");
            let p = time(&run_prep);
            if let Ok(big) = std::env::var("SPECRT_GDN_PREP_ONE") {
                let big: u32 = big.parse().unwrap();
                prep.set_attribute(A::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, big as i32).unwrap();
                let one = time(&|| {
                    epoch.set(epoch.get() + 1);
                    let e = epoch.get();
                    let mut b = stream.launch_builder(&prep);
                    b.arg(&qn).arg(&kn).arg(&mix).arg(&g).arg(&beta).arg(&w).arg(&u).arg(&aqk).arg(&gc).arg(&qe).arg(&kt).arg(&ntok).arg(&ready).arg(&e);
                    unsafe { b.launch(LaunchConfig { grid_dim: (vh as u32, chunks as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: big }) }.unwrap();
                });
                eprintln!("gdn tokens={tokens} {class}: prep with {big} B shared, {} blocks per SM: min {:.3} median {:.3} ms", prep.occupancy_max_active_blocks_per_multiprocessor(256, big as usize, None).unwrap(), one.0, one.1);
            }
            let s = time(&run_scan);
            eprintln!("gdn tokens={tokens} {class}: prep min {:.3} ms median {:.3} ms; scan min {:.3} ms median {:.3} ms", p.0, p.1, s.0, s.1);
            let serial = time(&|| {
                run_prep();
                run_scan();
            });
            let both = time(&run_both);
            {
                use cudarc::driver::DevicePtr;
                let (ptr, _g) = state.device_ptr(&stream);
                unsafe { cudarc::driver::result::memset_d8_async(ptr, 0, vh * d * d * 4, stream.cu_stream()) }.unwrap();
            }
            run_both();
            stream.synchronize().unwrap();
            let mut line = String::new();
            for (name, buf) in [("o", &o), ("state", &state)] {
                let host = stream.clone_dtoh(buf).unwrap();
                line += &format!(" {name}={}", check_against_baseline(tokens, &format!("{class}-{name}"), &host));
            }
            eprintln!("gdn tokens={tokens} {class}: prep then scan min {:.3} ms median {:.3} ms; overlapped min {:.3} ms median {:.3} ms; overlapped outputs{line}", serial.0, serial.1, both.0, both.1);
            let heads: Vec<usize> = std::env::var("SPECRT_GDN_HEAD").unwrap_or_default().split(',').filter(|v| !v.is_empty()).map(|v| v.parse().unwrap()).collect();
            for lead in heads.into_iter().filter(|&x| x > 0 && x < chunks) {
                let prep_part = |from: usize, n: usize, e: u32| {
                    let t0 = from * c;
                    let rest = (tokens - t0) as i32;
                    let rows = t0 * vh * d;
                    let mut b = stream.launch_builder(&prep);
                    let (qn_, kn_, mix_, g_, beta_) = (qn.slice(t0 * kh * d..), kn.slice(t0 * kh * d..), mix.slice(t0 * conv_dim..), g.slice(t0 * vh..), beta.slice(t0 * vh..));
                    let (w_, u_, aqk_, gc_, qe_, kt_, ready_) = (w.slice(rows..), u.slice(rows..), aqk.slice(from * vh * c * c..), gc.slice(from * vh * c..), qe.slice(rows..), kt.slice(rows..), ready.slice(from * vh..));
                    b.arg(&qn_).arg(&kn_).arg(&mix_).arg(&g_).arg(&beta_).arg(&w_).arg(&u_).arg(&aqk_).arg(&gc_).arg(&qe_).arg(&kt_).arg(&rest).arg(&ready_).arg(&e);
                    let cfg = LaunchConfig { grid_dim: (vh as u32, n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
                    unsafe { b.launch(cfg) }.unwrap();
                };
                let run_lead = || {
                    epoch.set(epoch.get() + 1);
                    let e = epoch.get();
                    prep_part(0, lead, e);
                    let before = stream.record_event(None).unwrap();
                    side.wait(&before).unwrap();
                    prep_part(lead, chunks - lead, e);
                    scan_on(&side);
                    let after = side.record_event(None).unwrap();
                    stream.wait(&after).unwrap();
                };
                let t = time(&run_lead);
                {
                    use cudarc::driver::DevicePtr;
                    let (ptr, _g) = state.device_ptr(&stream);
                    unsafe { cudarc::driver::result::memset_d8_async(ptr, 0, vh * d * d * 4, stream.cu_stream()) }.unwrap();
                }
                run_lead();
                stream.synchronize().unwrap();
                let mut line = String::new();
                for (name, buf) in [("o", &o), ("state", &state)] {
                    let host = stream.clone_dtoh(buf).unwrap();
                    line += &format!(" {name}={}", check_against_baseline(tokens, &format!("{class}-{name}"), &host));
                }
                eprintln!("gdn tokens={tokens} {class}: lead {lead} of {chunks} chunks min {:.3} ms median {:.3} ms; outputs{line}", t.0, t.1);
            }
        }
    }
}
