use cudarc::driver::{CudaContext, CudaFunction, LaunchConfig, PushKernelArg};
use specrt::codegen::{FP8_BLOCK, Module, Tile};
use specrt::jit::Jit;
use specrt::spec::Spec;
use specrt::weights::fp8_scales;
use std::path::Path;

fn spec(name: &str) -> Spec {
    Spec::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.toml"))).unwrap()
}

fn list(var: &str, default: &str) -> Vec<String> {
    std::env::var(var).unwrap_or_else(|_| default.into()).split(',').map(String::from).collect()
}

fn bytes(len: usize, seed: u32) -> Vec<u8> {
    (0..len).map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 13) as u8 & 0x77).collect()
}

fn variants(module: &Module) -> Vec<(String, Module)> {
    let base = "constexpr int RASTER_GROUP = 32;";
    assert!(module.source.contains(base));
    list("SPECRT_RASTER", "32")
        .into_iter()
        .map(|g| {
            let mut m = module.clone();
            m.source = kir::KirSource::test_text(m.source.replace(base, &format!("constexpr int RASTER_GROUP = {g};")));
            (format!("group {g}"), m)
        })
        .collect()
}

fn fp4_variants(spec: &Spec) -> Vec<(String, Spec, Option<String>)> {
    list("SPECRT_F4A_VARIANTS", "cur")
        .into_iter()
        .map(|v| {
            let mut parts = v.split(':');
            let src = parts.next().unwrap();
            let mut s = spec.clone();
            if let Some(tile) = parts.next().filter(|t| !t.is_empty()) {
                let t: Vec<usize> = tile.split('x').map(|x| x.parse().unwrap()).collect();
                s.runtime.fp4_tile = Some([t[0], t[1], t[2], t[3]]);
            }
            if let Some(st) = parts.next() {
                s.runtime.fp4_stages = Some(st.parse().unwrap());
            }
            let template = (src != "cur").then(|| std::fs::read_to_string(src).unwrap());
            (v.clone(), s, template)
        })
        .collect()
}

fn time_fp4(spec_name: &str) {
    let base = spec(spec_name);
    let ctx = CudaContext::new(0).unwrap();
    let dir = std::env::temp_dir().join(format!("specrt-gemm-speed-{}", std::process::id()));
    let jit = Jit::new(ctx.clone(), dir).unwrap();
    let stream = ctx.default_stream();
    let built: Vec<_> = fp4_variants(&base)
        .into_iter()
        .map(|(name, s, template)| {
            let mut module = Module::generate(&s, 256).unwrap();
            if let Some(t) = template {
                let act = kir::cuda::fp4_act_source();
                assert!(module.source.contains(&act));
                module.source = kir::KirSource::test_text(module.source.replace(&act, &t));
            }
            let loaded = jit.load(&module).unwrap();
            (name, s, module, loaded)
        })
        .collect();
    for linear in ["gate_up", "down"] {
        let (n, k, _, _) = specrt::codegen::linear_dims(&base, linear);
        let kernel = format!("{linear}_f4a_big");
        let fs: Vec<(CudaFunction, Tile, u32)> = built
            .iter()
            .map(|(_, s, module, l)| {
                let smem = module.smem[kernel.as_str()];
                let f = l.function(&kernel).unwrap();
                use cudarc::driver::sys::CUfunction_attribute as A;
                f.set_attribute(A::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32).unwrap();
                (f, specrt::gemm::variant_tile(s, "_f4a_big"), smem)
            })
            .collect();
        for m in list("SPECRT_GEMM_TOKENS", "1024,4096").iter().map(|t| t.parse::<usize>().unwrap()) {
            let w = stream.clone_htod(&bytes(n * k / 2, 1)).unwrap();
            let xq = stream.clone_htod(&bytes(m * k / 2, 2)).unwrap();
            let out = stream.alloc_zeros::<f32>(m * n).unwrap();
            let planes = stream.alloc_zeros::<u16>(m * n / 2).unwrap();
            let planes2 = stream.alloc_zeros::<u16>(m * n / 2).unwrap();
            let mut s = vec![0u8; 16];
            s[..4].copy_from_slice(&1.0f32.to_le_bytes());
            s[4..8].copy_from_slice(&1.0f32.to_le_bytes());
            s.extend(std::iter::repeat_n(0x38u8, n * k / 16));
            let ws = stream.clone_htod(&s).unwrap();
            let xs = stream.clone_htod(&vec![0x38u8; m * k / 16]).unwrap();
            let tokens_i = m as i32;
            let ev = || {
                let e = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
                e.record(&stream).unwrap();
                e
            };
            let launch = |(f, tile, smem): &(CudaFunction, Tile, u32)| {
                let mut b = stream.launch_builder(f);
                b.arg(&w).arg(&ws).arg(&xq).arg(&xs).arg(&out).arg(&planes).arg(&planes2).arg(&tokens_i);
                let config = LaunchConfig {
                    grid_dim: (n.div_ceil(tile.bn) as u32, m.div_ceil(tile.bm) as u32, 1),
                    block_dim: (tile.threads(), 1, 1),
                    shared_mem_bytes: *smem,
                };
                unsafe { b.launch(config) }.unwrap();
            };
            let mut first = None;
            for (v, f) in fs.iter().enumerate() {
                if linear != "gate_up" {
                    break;
                }
                launch(f);
                stream.synchronize().unwrap();
                let got: Vec<u16> = stream.clone_dtoh(&planes).unwrap();
                match &first {
                    None => first = Some(got),
                    Some(r) => assert!(r == &got, "variant {} differs from the first", built[v].0),
                }
            }
            let mut times = vec![Vec::new(); fs.len()];
            for _ in 0..list("SPECRT_GEMM_REPS", "20")[0].parse::<usize>().unwrap() {
                for (v, f) in fs.iter().enumerate() {
                    let a = ev();
                    launch(f);
                    let b = ev();
                    stream.synchronize().unwrap();
                    times[v].push(a.elapsed_ms(&b).unwrap());
                }
            }
            for (v, mut t) in times.into_iter().enumerate() {
                t.sort_by(f32::total_cmp);
                let ms = t[t.len() / 2];
                let best = t[0];
                let tflops = 2.0 * (m * n * k) as f64 / ms as f64 / 1e9;
                eprintln!("{kernel} [{}] m={m}: median {ms:.3} ms, min {best:.3} ms, {tflops:.0} TFLOP/s", built[v].0);
            }
        }
    }
}

fn time(spec_name: &str, kernel_of: &dyn Fn(&str) -> (String, Tile), fp4: bool) {
    let mut spec = spec(spec_name);
    let f8_tile = std::env::var("SPECRT_F8_TILE").ok().map(|t| {
        let v: Vec<usize> = t.split('x').map(|x| x.parse().unwrap()).collect();
        [v[0], v[1], v[2], v[3]]
    });
    spec.runtime.fp8_tile = f8_tile;
    let ctx = CudaContext::new(0).unwrap();
    let dir = std::env::temp_dir().join(format!("specrt-gemm-speed-{}", std::process::id()));
    let jit = Jit::new(ctx.clone(), dir).unwrap();
    let module = Module::generate(&spec, 256).unwrap();
    let loaded: Vec<_> = variants(&module).into_iter().map(|(name, m)| (name, jit.load(&m).unwrap())).collect();
    let stream = ctx.default_stream();
    let per_token = spec.quant == specrt::spec::Quant::Fp8Channel;
    let linears: &[&str] = if fp4 { &["gate_up", "down"] } else { &["gate_up", "down", "lin_in"] };
    for &linear in linears {
        let (n, k, _, _) = specrt::codegen::linear_dims(&spec, linear);
        let (kernel, mut tile) = kernel_of(linear);
        if let Some(t) = f8_tile.filter(|_| kernel.ends_with("_huge")) {
            tile = Tile::from_array(t);
        }
        let smem = module.smem[kernel.as_str()];
        let fs: Vec<CudaFunction> = loaded
            .iter()
            .map(|(_, l)| {
                let f = l.function(&kernel).unwrap();
                use cudarc::driver::sys::CUfunction_attribute as A;
                f.set_attribute(A::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32).unwrap();
                f
            })
            .collect();
        for m in list("SPECRT_GEMM_TOKENS", "2048,16384").iter().map(|t| t.parse::<usize>().unwrap()) {
            let w = stream.clone_htod(&bytes(if fp4 { n * k / 2 } else { n * k }, 1)).unwrap();
            let xq = stream.clone_htod(&bytes(if fp4 { m * k / 2 } else { m * k }, 2)).unwrap();
            let out = stream.alloc_zeros::<f32>(m * n).unwrap();
            let planes = stream.alloc_zeros::<u16>(m * n / 2).unwrap();
            let planes2 = stream.alloc_zeros::<u16>(m * n / 2).unwrap();
            let bias = stream.alloc_zeros::<f32>(n).unwrap();
            let tokens_i = m as i32;
            let kb = k / FP8_BLOCK;
            let (ws_f, xs_f, ws_b, xs_b) = if fp4 {
                let mut s = vec![0u8; 16];
                s[..4].copy_from_slice(&1.0f32.to_le_bytes());
                s[4..8].copy_from_slice(&1.0f32.to_le_bytes());
                s.extend(std::iter::repeat_n(0x38u8, n * k / 16));
                (None, None, Some(stream.clone_htod(&s).unwrap()), Some(stream.clone_htod(&vec![0x38u8; m * k / 16]).unwrap()))
            } else {
                let rb = n.div_ceil(FP8_BLOCK);
                let (grid, map): (Vec<f32>, Vec<u32>) = if per_token {
                    (vec![0.01; n * kb], (0..n).map(|r| (r * kb) as u32).collect())
                } else {
                    (vec![0.01; rb * kb], (0..n).map(|r| (r / FP8_BLOCK * kb) as u32).collect())
                };
                (
                    Some(stream.clone_htod(&fp8_scales(&grid, &map)).unwrap()),
                    Some(stream.clone_htod(&vec![0.01f32; m * kb]).unwrap()),
                    None,
                    None,
                )
            };
            let ev = || {
                let e = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
                e.record(&stream).unwrap();
                e
            };
            let launch = |f: &CudaFunction| {
                let mut b = stream.launch_builder(f);
                b.arg(&w);
                if fp4 {
                    b.arg(ws_b.as_ref().unwrap()).arg(&xq).arg(xs_b.as_ref().unwrap());
                } else {
                    b.arg(ws_f.as_ref().unwrap()).arg(&bias).arg(&xq).arg(xs_f.as_ref().unwrap());
                }
                b.arg(&out).arg(&planes).arg(&planes2).arg(&tokens_i);
                let config = LaunchConfig {
                    grid_dim: (n.div_ceil(tile.bn) as u32, m.div_ceil(tile.bm) as u32, 1),
                    block_dim: (tile.threads(), 1, 1),
                    shared_mem_bytes: smem,
                };
                unsafe { b.launch(config) }.unwrap();
            };
            for f in &fs {
                launch(f);
                launch(f);
            }
            let mut times = vec![Vec::new(); fs.len()];
            for _ in 0..10 {
                for (v, f) in fs.iter().enumerate() {
                    let a = ev();
                    launch(f);
                    let b = ev();
                    stream.synchronize().unwrap();
                    times[v].push(a.elapsed_ms(&b).unwrap());
                }
            }
            for (v, mut t) in times.into_iter().enumerate() {
                t.sort_by(f32::total_cmp);
                let ms = t[t.len() / 2];
                let tflops = 2.0 * (m * n * k) as f64 / ms as f64 / 1e9;
                eprintln!("{spec_name} {kernel} {} m={m} n={n} k={k}: {ms:.3} ms, {tflops:.0} TFLOP/s", loaded[v].0);
            }
        }
    }
}

fn noise(len: usize, seed: u64, mask: u8, or: u8) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9e3779b97f4a7c15) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8 & mask | or
        })
        .collect()
}

fn normal(len: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e3779b97f4a7c15) | 1;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ((x >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    };
    (0..len.div_ceil(2))
        .flat_map(|_| {
            let (u, v) = (next(), next());
            let r = (-2.0 * u.ln()).sqrt();
            let t = std::f32::consts::TAU * v;
            [r * t.cos(), r * t.sin()]
        })
        .take(len)
        .collect()
}

fn fp4_probe(linear: &str) {
    let s = spec("qwen3.8-27b-nvfp4");
    let ctx = CudaContext::new(0).unwrap();
    let dir = std::env::temp_dir().join(format!("specrt-gemm-probe-{}", std::process::id()));
    let jit = Jit::new(ctx.clone(), dir).unwrap();
    let stream = ctx.default_stream();
    let module = Module::generate(&s, 256).unwrap();
    let loaded = jit.load(&module).unwrap();
    let suffix = std::env::var("SPECRT_GEMM_SUFFIX").unwrap_or("_big".into());
    let kernel = format!("{linear}_f4a{suffix}");
    let smem = module.smem[kernel.as_str()];
    let f = loaded.function(&kernel).unwrap();
    use cudarc::driver::sys::CUfunction_attribute as A;
    f.set_attribute(A::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32).unwrap();
    let tile = specrt::gemm::variant_tile(&s, &if suffix == "_big" { "_f4a_big".to_string() } else { suffix.clone() });
    let (n, k, _, _) = specrt::codegen::linear_dims(&s, linear);
    let copies = 4usize;
    let mut flush = stream.alloc_zeros::<u8>(512 << 20).unwrap();
    let ev = || {
        let e = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        e.record(&stream).unwrap();
        e
    };
    for m in list("SPECRT_GEMM_TOKENS", "2048,4096").iter().map(|t| t.parse::<usize>().unwrap()) {
        let flops = 2.0 * (m * n * k) as f64;
        for data in ["masked", "entropy", "gaussian"] {
            let gaussian = |len: usize, seed: u64| {
                let g = 448.0 * 6.0 / 5.5;
                let (q, s) = specrt::nvfp4::quantize(&normal(len, seed), k, g);
                (q, s, g)
            };
            let (wq, wsc, wg) = match data {
                "masked" => (bytes(n * k / 2, 1), vec![0x38u8; n * k / 16], 1.0),
                "entropy" => (noise(n * k / 2, 11, 0xff, 0), noise(n * k / 16, 21, 0x0f, 0x30), 1.0),
                _ => gaussian(n * k, 11),
            };
            let (xq_h, xs_h, xg) = match data {
                "masked" => (bytes(m * k / 2, 2), vec![0x38u8; m * k / 16], 1.0),
                "entropy" => (noise(m * k / 2, 3, 0xff, 0), noise(m * k / 16, 4, 0x0f, 0x30), 1.0),
                _ => gaussian(m * k, 3),
            };
            let weights: Vec<_> = (0..copies)
                .map(|_| {
                    let mut hdr = vec![0u8; 16];
                    hdr[..4].copy_from_slice(&(1.0f32 / wg).to_le_bytes());
                    hdr[4..8].copy_from_slice(&xg.to_le_bytes());
                    hdr.extend(&wsc);
                    (stream.clone_htod(&wq).unwrap(), stream.clone_htod(&hdr).unwrap())
                })
                .collect();
            let xq = stream.clone_htod(&xq_h).unwrap();
            let xs = stream.clone_htod(&xs_h).unwrap();
            let out = stream.alloc_zeros::<f32>(m * n).unwrap();
            let planes = stream.alloc_zeros::<u16>(m * n).unwrap();
            let planes2 = stream.alloc_zeros::<u16>(m * n).unwrap();
            let tokens_i = m as i32;
            let launch = |c: usize| {
                let (w, ws) = &weights[c % copies];
                let mut b = stream.launch_builder(&f);
                b.arg(w).arg(ws).arg(&xq).arg(&xs).arg(&out).arg(&planes).arg(&planes2).arg(&tokens_i);
                let config = LaunchConfig {
                    grid_dim: (n.div_ceil(tile.bn) as u32, m.div_ceil(tile.bm) as u32, 1),
                    block_dim: (tile.threads(), 1, 1),
                    shared_mem_bytes: smem,
                };
                unsafe { b.launch(config) }.unwrap();
            };
            launch(0);
            stream.synchronize().unwrap();
            let reps = 20;
            let mut runs: Vec<(&str, Vec<f32>)> = Vec::new();
            let mut warm = Vec::new();
            for _ in 0..reps {
                let a = ev();
                launch(0);
                let b = ev();
                stream.synchronize().unwrap();
                warm.push(a.elapsed_ms(&b).unwrap());
            }
            runs.push(("warm L2, idle between", warm));
            let mut cold = Vec::new();
            for r in 0..reps {
                stream.memset_zeros(&mut flush).unwrap();
                let a = ev();
                launch(r);
                let b = ev();
                stream.synchronize().unwrap();
                cold.push(a.elapsed_ms(&b).unwrap());
            }
            runs.push(("cold L2, idle between", cold));
            for chain in ["warm chain", "rotating chain"] {
                let mut t = Vec::new();
                for _ in 0..3 {
                    let a = ev();
                    for r in 0..64 {
                        launch(if chain == "warm chain" { 0 } else { r });
                    }
                    let b = ev();
                    stream.synchronize().unwrap();
                    t.push(a.elapsed_ms(&b).unwrap() / 64.0);
                }
                runs.push((chain, t));
            }
            for (name, mut t) in runs {
                t.sort_by(f32::total_cmp);
                let ms = t[t.len() / 2];
                eprintln!(
                    "{kernel} m={m} {data:7} {name:22}: median {ms:.3} ms, min {:.3} ms, {:.1} TFLOP/s, {:.0} GB/s weights",
                    t[0],
                    flops / ms as f64 / 1e9,
                    (n * k / 2 + n * k / 16) as f64 / ms as f64 / 1e6
                );
            }
        }
    }
}

struct HeadProbe {
    name: String,
    grid: (u32, u32),
    threads: u32,
    smem: u32,
    batch: Option<u32>,
}

fn head_tile_probe(t: &kir::Target, n: usize, k: usize, tokens: usize, spec: &str) -> (HeadProbe, String) {
    let v: Vec<usize> = spec.split('x').map(|x| x.parse().unwrap()).collect();
    let tile = Tile { bm: v[0], bn: v[1], wm: v[2], wn: v[3] };
    let m = kir::gemm::MmaShape { tile, bk: v[4], stages: v[5], split: v.get(6).is_some_and(|&s| s == 1), wf: kir::gemm::WeightFormat::Bf16 };
    let name = format!("probe_tc_{}", spec.replace('x', "_"));
    let shape = kir::gemm::GemmShape::new(n, k, kir::gemm::Epilogue::Store, false);
    let kind = kir::gemm::Kind::Tile { shape, wf: kir::gemm::WeightFormat::Bf16, main: kir::gemm::Mainloop::Mma(m), token_major: false };
    let inst = kir::gemm::KernelInstance { name: name.clone(), target: *t, kind, threads: tile.threads(), smem_bytes: m.smem_bytes() };
    let src = kir::cuda::emit_gemm(&inst).unwrap();
    (HeadProbe { name, grid: (n.div_ceil(tile.bn) as u32, tokens.div_ceil(tile.bm) as u32), threads: tile.threads(), smem: m.smem_bytes(), batch: None }, src)
}

fn head_batch_probe(t: &kir::Target, n: usize, k: usize, spec: &str) -> (HeadProbe, String) {
    let v: Vec<usize> = spec.split('x').map(|x| x.parse().unwrap()).collect();
    let batch = kir::gemm::BatchShape { tokens: v[0], warps: v[1], stages: v[2], mj: v[3] };
    let splits = v.get(5).copied().unwrap_or_else(|| batch.splits(t, n, k));
    let name = format!("probe_f4b_{}", spec.replace('x', "_"));
    let shape = kir::gemm::GemmShape::new(n, k, kir::gemm::Epilogue::Store, false);
    let kind = kir::gemm::Kind::Batch { shape, wf: kir::gemm::WeightFormat::Fp4, batch, blocks_per_sm: v[4], split: v.get(6).is_none_or(|&s| s == 1), ahead: v.get(7).copied().unwrap_or(0) };
    let inst = kir::gemm::KernelInstance { name: name.clone(), target: *t, kind, threads: batch.threads(), smem_bytes: batch.smem() };
    let src = kir::cuda::emit_gemm(&inst).unwrap();
    (HeadProbe { name, grid: (n.div_ceil(batch.rows()) as u32, splits as u32), threads: batch.threads(), smem: batch.smem(), batch: Some(splits as u32) }, src)
}

struct HeadRow {
    rows: usize,
    label: String,
    differ: Option<usize>,
}

fn head_sweep(rows_list: &[usize], tiles: &[String], batches: &[String], rewrite: &str, timed: bool) -> Vec<HeadRow> {
    let mut s = spec("qwen3.8-27b-nvfp4");
    if let Ok(v) = std::env::var("SPECRT_HEAD_SPLIT") {
        s.runtime.split_activations = Some(v == "1");
    }
    let ctx = CudaContext::new(0).unwrap();
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    let shape = specrt::gemm::linear_shape(&s, "lm_head");
    let (n, k) = (shape.n, shape.k);
    let mut module = Module::generate_kv(&s, 256, 2, &target).unwrap();
    for l in module.source.as_str().lines().filter(|l| l.contains("gemm_tc<") && l.contains(&format!("<{n}, {k},"))) {
        eprintln!("{}", l.trim());
    }
    let mut extra = String::new();
    #[allow(clippy::type_complexity)]
    let mut probes: Vec<(String, Box<dyn Fn(usize) -> Option<HeadProbe>>)> = Vec::new();
    for t in tiles.iter().filter(|t| !t.is_empty()) {
        let (p, src) = head_tile_probe(&target, n, k, 1, t);
        if p.smem > target.smem_limit {
            eprintln!("tile {t}: {} bytes of shared memory, skipped", p.smem);
            continue;
        }
        extra.push_str(&src);
        let (t, tg) = (t.clone(), target);
        probes.push((format!("tile {t}"), Box::new(move |m| Some(head_tile_probe(&tg, n, k, m, &t).0))));
    }
    for b in batches.iter().filter(|b| !b.is_empty()) {
        let (_, src) = head_batch_probe(&target, n, k, b);
        extra.push_str(&src);
        let (b, t) = (b.clone(), target);
        let most: usize = b.split('x').next().unwrap().parse().unwrap();
        probes.push((format!("f4b {b}"), Box::new(move |m| (m <= most).then(|| head_batch_probe(&t, n, k, &b).0))));
    }
    let mut text = format!("{}\n{extra}", module.source.as_str());
    for rule in rewrite.split(";;").filter(|r| !r.is_empty()) {
        let (from, to) = rule.split_once("=>").unwrap();
        assert!(text.contains(from), "{from} is not in the source");
        text = text.replace(from, to);
    }
    module.source = kir::KirSource::test_text(text);
    let jit = Jit::new(ctx.clone(), std::env::temp_dir().join("specrt-head-speed")).unwrap();
    let loaded = jit.load(&module).unwrap();
    let stream = ctx.default_stream();
    let most = *rows_list.iter().max().unwrap();
    let wb: Vec<u16> = (0..n * k).map(|i| specrt::weights::f32_to_bf16((((i as u32).wrapping_mul(2654435761) >> 20) as f32 - 2048.0) / 8192.0)).collect();
    let w16 = stream.clone_htod(&wb).unwrap();
    drop(wb);
    let packed = stream.clone_htod(&noise(n * k / 2, 5, 0xff, 0)).unwrap();
    let mut sc = (1.0f32 / 3000.0).to_le_bytes().to_vec();
    sc.extend(1.0f32.to_le_bytes());
    sc.resize(specrt::nvfp4::SCALE_HEADER, 0);
    sc.extend(noise(n * k / 16, 7, 0x0f, 0x30));
    let scales = stream.clone_htod(&sc).unwrap();
    let xh: Vec<u16> = (0..most * k).map(|i| specrt::weights::f32_to_bf16(((i * 7919 % 4093) as f32 - 2046.0) / 1024.0)).collect();
    let xh = stream.clone_htod(&xh).unwrap();
    let xl = stream.alloc_zeros::<u16>(most * k).unwrap();
    let out = stream.alloc_zeros::<f32>(most * n).unwrap();
    let dummy = stream.alloc_zeros::<f32>(1).unwrap();
    let d16 = stream.alloc_zeros::<u16>(1).unwrap();
    let part_len = (1..=8).map(|s| s * n * most).max().unwrap();
    let part = stream.alloc_zeros::<f32>(part_len).unwrap();
    let ev = || {
        let e = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        e.record(&stream).unwrap();
        e
    };
    let func = |name: &str, smem: u32| {
        let f = loaded.function(name).unwrap();
        specrt::jit::set_smem(&f, smem).unwrap();
        f
    };
    let reduce = func("mtp_head_f4b_reduce", 0);
    let run = |p: &HeadProbe, m: usize| {
        let f = func(&p.name, p.smem);
        let tokens_i = m as i32;
        let s_i = p.batch.unwrap_or(1) as i32;
        let mut b = stream.launch_builder(&f);
        match p.batch {
            None => {
                b.arg(&w16).arg(&dummy).arg(&dummy).arg(&xh).arg(&xl).arg(&out).arg(&d16).arg(&d16).arg(&tokens_i);
            }
            Some(0) => {
                b.arg(&packed).arg(&scales).arg(&dummy).arg(&xh).arg(&xl).arg(&out).arg(&d16).arg(&d16).arg(&tokens_i);
            }
            Some(_) => {
                b.arg(&packed).arg(&scales).arg(&xh).arg(&xl).arg(&out).arg(&d16).arg(&d16).arg(&part).arg(&tokens_i).arg(&s_i);
            }
        }
        let config = LaunchConfig { grid_dim: (p.grid.0, p.grid.1, 1), block_dim: (p.threads, 1, 1), shared_mem_bytes: p.smem };
        unsafe { b.launch(config) }.unwrap();
        if let Some(splits) = p.batch.filter(|&s| s > 1) {
            let (tokens_i, s_i) = (m as i32, splits as i32);
            let mut b = stream.launch_builder(&reduce);
            b.arg(&part).arg(&out).arg(&d16).arg(&d16).arg(&tokens_i).arg(&s_i);
            let blocks = (m * n).div_ceil(specrt::codegen::BATCH_REDUCE_BLOCK) as u32;
            unsafe { b.launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (specrt::codegen::BATCH_REDUCE_BLOCK as u32, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        }
    };
    let bf16_bytes = (n * k * 2) as f64;
    let fp4_bytes = (n * k / 2 + n * k / 16) as f64;
    let warm_ms: u128 = list("SPECRT_HEAD_WARM_MS", "400")[0].parse().unwrap();
    let flush_mb: usize = list("SPECRT_HEAD_DIRTY_MB", "0")[0].parse().unwrap();
    let mut flush = (flush_mb > 0).then(|| stream.alloc_zeros::<u8>(flush_mb << 20).unwrap());
    let mut table = Vec::new();
    for &m in rows_list {
        let mut cands: Vec<(String, HeadProbe)> = Vec::new();
        for (label, p) in &probes {
            if let Some(p) = p(m) {
                cands.push((label.clone(), p));
            }
        }
        for v in kir::gemm::Variant::MMA {
            let name = format!("lm_head_mma{}", v.suffix());
            let Some(&smem) = module.smem.get(name.as_str()) else { continue };
            let tile = specrt::gemm::select(&s, &target, "lm_head", if v == kir::gemm::Variant::Tiny { 1 } else { m }, specrt::gemm::WeightKind::Bf16).ok().filter(|c| c.name == name).map(|c| c.tile).unwrap_or_else(|| kir::gemm::Tuning::default().mma_tile(&target, v, kir::gemm::WeightFormat::Bf16, n));
            cands.push((name.clone(), HeadProbe { name, grid: (n.div_ceil(tile.bn) as u32, m.div_ceil(tile.bm) as u32), threads: tile.threads(), smem, batch: None }));
            let name = format!("mtp_head_f4w{}", v.suffix());
            let Some(&smem) = module.smem.get(name.as_str()) else { continue };
            let tile = kir::gemm::Tuning::default().tile(v);
            cands.push((name.clone(), HeadProbe { name, grid: (n.div_ceil(tile.bn) as u32, m.div_ceil(tile.bm) as u32), threads: tile.threads(), smem, batch: Some(0) }));
        }
        for tokens in kir::gemm::BATCH_VARIANTS.into_iter().filter(|&t| t >= m) {
            let name = format!("mtp_head_f4b{tokens}");
            let shape = specrt::codegen::select(&s, &target, "mtp_head", tokens, specrt::gemm::WeightKind::Fp4).unwrap().kernel.and_then(|k| k.batch_shape()).filter(|b| b.tokens == tokens).unwrap_or_else(|| kir::gemm::BatchShape::for_tokens(tokens));
            let splits = shape.splits(&target, n, k);
            cands.push((format!("{name} splits={splits}"), HeadProbe { name, grid: (n.div_ceil(shape.rows()) as u32, splits as u32), threads: shape.threads(), smem: shape.smem(), batch: Some(splits as u32) }));
        }
        let mut reference: [Option<Vec<f32>>; 3] = [None, None, None];
        for (label, p) in &cands {
            run(p, m);
            stream.synchronize().unwrap();
            let got: Vec<f32> = stream.clone_dtoh(&out).unwrap()[..m * n].to_vec();
            let slot = &mut reference[if p.batch == Some(0) { 2 } else { p.batch.is_some() as usize }];
            let differ = match slot {
                None => {
                    *slot = Some(got);
                    None
                }
                Some(r) => Some(r.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count()),
            };
            let same = match differ {
                None => "first".to_string(),
                Some(0) => "bit identical".to_string(),
                Some(d) => format!("{d} values differ"),
            };
            if !timed {
                eprintln!("head m={m:3} {label:40} {same}");
                table.push(HeadRow { rows: m, label: label.clone(), differ });
                continue;
            }
            let warm = std::time::Instant::now();
            while warm.elapsed().as_millis() < warm_ms {
                for _ in 0..4 {
                    run(p, m);
                }
                stream.synchronize().unwrap();
            }
            let mut t: Vec<f32> = match flush.as_mut() {
                Some(f) => (0..24)
                    .map(|_| {
                        stream.memset_zeros(f).unwrap();
                        let a = ev();
                        run(p, m);
                        let b = ev();
                        stream.synchronize().unwrap();
                        a.elapsed_ms(&b).unwrap() * 1e3
                    })
                    .collect(),
                None => (0..9)
                    .map(|_| {
                        let a = ev();
                        for _ in 0..4 {
                            run(p, m);
                        }
                        let b = ev();
                        stream.synchronize().unwrap();
                        a.elapsed_ms(&b).unwrap() * 1e3 / 4.0
                    })
                    .collect(),
            };
            t.sort_by(f32::total_cmp);
            let us = t[t.len() / 2] as f64;
            let bytes = if p.batch.is_some() { fp4_bytes } else { bf16_bytes };
            eprintln!("head m={m:3} {label:40} {us:8.1} us {:6.0} GB/s {}x{} grid, {same}", bytes / us / 1e3, p.grid.0, p.grid.1);
            table.push(HeadRow { rows: m, label: label.clone(), differ });
        }
    }
    table
}

#[test]
#[ignore = "needs an sm_120 GPU; timing only"]
fn head_gemm_speed() {
    let rows: Vec<usize> = list("SPECRT_GEMM_TOKENS", "1,3,12,24,48,60,96").iter().map(|t| t.parse().unwrap()).collect();
    let rewrite = std::env::var("SPECRT_HEAD_REWRITE").unwrap_or_default();
    head_sweep(&rows, &list("SPECRT_HEAD_TILES", ""), &list("SPECRT_HEAD_BATCH", ""), &rewrite, true);
}

#[test]
#[ignore = "needs an sm_120 GPU"]
fn head_kernels_match_the_previous_tile_and_row_shapes_bit_for_bit() {
    let rows = [1, 3, 8, 16, 24, 48, 60, 64, 96];
    let old_tile = vec!["64x32x2x2x32x2x1".to_string()];
    let old_rows: Vec<String> = ["8x4x3x2x4x1", "16x4x3x2x4x1", "32x8x3x1x2x1", "64x8x2x1x1x1"].iter().map(|s| s.to_string()).collect();
    let table = head_sweep(&rows, &old_tile, &old_rows, "", false);
    let first: Vec<&HeadRow> = table.iter().filter(|r| r.differ.is_none()).collect();
    assert!(first.iter().any(|r| r.label.starts_with("tile ")) && first.iter().any(|r| r.label.starts_with("f4b ")), "the old shapes are the references");
    let checked: Vec<&HeadRow> = table.iter().filter(|r| r.label.starts_with("lm_head_mma_narrow") || r.label.starts_with("mtp_head_f4b")).collect();
    assert!(checked.len() >= rows.len() * 2, "{}", checked.len());
    let bad: Vec<String> = checked.iter().filter(|r| r.differ != Some(0)).map(|r| format!("{} at {} rows: {:?}", r.label, r.rows, r.differ)).collect();
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
#[ignore = "needs an sm_120 GPU; timing only"]
fn prefill_gemm_fp4_in_model_probe() {
    fp4_probe("gate_up");
    fp4_probe("down");
}

#[test]
#[ignore = "needs an sm_120 GPU; timing only"]
fn prefill_gemm_speed_fp8_block() {
    time("qwen3.8-27b", &|l| (format!("{l}_f8_huge"), Tile::FP8_HUGE), false);
}

#[test]
#[ignore = "needs an sm_120 GPU; timing only"]
fn prefill_gemm_speed_fp8_channel_and_fp4() {
    let s = spec("qwen3.8-27b-nvfp4");
    time("qwen3.8-27b-nvfp4", &|l| (format!("{l}_f8_huge"), Tile::FP8_HUGE), false);
    time("qwen3.8-27b-nvfp4", &|l| (format!("{l}_f4a_big"), specrt::gemm::variant_tile(&s, "_f4a_big")), true);
}

#[test]
#[ignore = "needs an sm_120 GPU; timing only"]
fn prefill_gemm_speed_fp4() {
    time_fp4("qwen3.8-27b-nvfp4");
}
