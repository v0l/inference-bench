#[path = "common/rope_cases.rs"]
mod rope_cases;

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use rope_cases::{Case, HEADS, KV_HEADS, LAYERS, QKV_ROW};
use std::path::PathBuf;

const PAGES: usize = 4;
const PAGE: usize = 16;
const ROWS: usize = 5;
const MM_STRIDE: i32 = 64;

fn noise(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

fn old_source(c: &Case) -> String {
    let dir = PathBuf::from(std::env::var("ROPE_SOURCES").expect("ROPE_SOURCES, the old module texts"));
    std::fs::read_to_string(dir.join(format!("{}.cu", c.name))).unwrap()
}

fn new_source(c: &Case) -> String {
    let shape = rope_cases::attention_shape(c);
    let t = kir::Target::cuda(12, 0, 188, 99 * 1024);
    let sym = |s: &kir::attention::AttentionShape| {
        let r = &s.rope;
        let mut v = kir::desc::Shape::new()
            .num("heads", s.heads as f64)
            .num("kv_heads", s.kv_heads as f64)
            .num("head_dim", s.head_dim as f64)
            .num("qkv_row", s.qkv_row as f64)
            .num("norm_eps", s.eps)
            .num("rotary_dim", r.rotary_dim as f64)
            .num("rope_theta", r.theta)
            .num("rope_kind", r.kind as f64)
            .num("rope_factor", r.factor)
            .num("rope_low", r.low)
            .num("rope_high", r.high)
            .num("rope_original", r.original)
            .num("rope_mscale", r.mscale)
            .nums("rope_freq_factors", &r.freq_factors)
            .num("kv_layers", s.kv_layers as f64)
            .num("kv_planes", s.kv_planes as f64)
            .num("kv_f16_layers", s.kv_f16_layers as f64)
            .num("local_theta", s.local_theta)
            .flag("qk_norm", s.qk_norm)
            .flag("qk_norm_unit", s.qk_norm_unit)
            .flag("rope_interleaved", r.interleaved)
            .flag("kv_fp8", s.kv_fp8)
            .flags("nope", &s.nope)
            .flags("local_rope", &s.local_rope);
        if let Some(m) = &r.mrope {
            v = v.nums("mrope_section", &m.section.iter().map(|x| *x as f64).collect::<Vec<_>>()).flag("mrope_interleaved", m.interleaved);
        }
        v
    };
    let registry = specrt::kir_kernel::Registry::embedded();
    let symbols = sym(&shape);
    let kernels: Vec<kir::Kernel> = specrt::codegen::ROPE_KERNELS.iter().map(|n| registry.get(n).unwrap().build(&t, &symbols).unwrap()).collect();
    let ops = kir::cuda::emit_ops(&rope_cases::ops_shape()).unwrap();
    let lib = kir::cuda::emit_attention_library(&shape, &t).unwrap();
    let body = kir::cuda::emit_module(&kernels).unwrap();
    format!("{}\n{}\n{}", ops.as_str(), lib.as_str(), body.as_str())
}

struct Out {
    qkv: Vec<f32>,
    k: Vec<u8>,
    v: Vec<u8>,
}

fn layer_bytes(c: &Case, quant: bool) -> usize {
    let rows = KV_HEADS * PAGE;
    if quant { rows * rope_cases::HEAD_DIM } else { rows * rope_cases::HEAD_DIM * 2 * c.planes }
}

fn cache_bytes(c: &Case) -> usize {
    let f16 = if c.fp8 { c.f16_layers.min(LAYERS) } else { LAYERS };
    let raw = layer_bytes(c, false);
    let q = KV_HEADS * PAGE * (rope_cases::HEAD_DIM + 4);
    PAGES * (f16 * raw + (LAYERS - f16) * q)
}

fn run(c: &Case, src: &str, kernel: &str, layer: i32, seed: u64) -> Out {
    let ctx = CudaContext::new(0).expect("a CUDA device");
    let (maj, min) = (
        ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrap(),
        ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrap(),
    );
    let arch: &'static str = Box::leak(format!("compute_{maj}{min}").into_boxed_str());
    let opts = cudarc::nvrtc::CompileOptions { arch: Some(arch), options: vec!["--std=c++17".into()], ..Default::default() };
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(src, opts).unwrap_or_else(|e| panic!("{} {kernel}: {e:?}", c.name));
    let m = ctx.load_module(ptx).unwrap();
    let f = m.load_function(kernel).unwrap();
    let stream = ctx.default_stream();
    let qkv0 = noise(ROWS * QKV_ROW, seed, 4.0);
    let qn = noise(rope_cases::HEAD_DIM, seed + 1, 2.0).iter().map(|x| x.abs() + 0.5).collect::<Vec<f32>>();
    let kn = noise(rope_cases::HEAD_DIM, seed + 2, 2.0).iter().map(|x| x.abs() + 0.5).collect::<Vec<f32>>();
    let qkv = stream.clone_htod(&qkv0).unwrap();
    let qn = stream.clone_htod(&qn).unwrap();
    let kn = stream.clone_htod(&kn).unwrap();
    let bytes = cache_bytes(c);
    let k_cache = stream.alloc_zeros::<u8>(bytes).unwrap();
    let v_cache = stream.alloc_zeros::<u8>(bytes).unwrap();
    let table: Vec<i32> = (0..2 * PAGES).map(|i| (i % PAGES) as i32).collect();
    let table = stream.clone_htod(&table).unwrap();
    let pos = stream.clone_htod(&[3i32, 20, 7, 35, 12]).unwrap();
    let slots = stream.clone_htod(&[0i32, 1, 0, 1, 0]).unwrap();
    let meta = stream.clone_htod(&[40i32, 5, 40, 9]).unwrap();
    let mm: Vec<i32> = (0..2 * MM_STRIDE as usize * 3).map(|i| ((i * 5 + 1) % 23) as i32).collect();
    let mm = stream.clone_htod(&mm).unwrap();
    let (per_row, pages, stride, base) = (1i32, PAGES as i32, MM_STRIDE, 0i32);
    if kernel == "qk_norm_rope" {
        let cfg = LaunchConfig { grid_dim: ((HEADS + 2 * KV_HEADS) as u32, ROWS as u32, 1), block_dim: (rope_cases::HEAD_DIM as u32, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(&f);
        b.arg(&qkv).arg(&qn).arg(&kn).arg(&k_cache).arg(&v_cache).arg(&table).arg(&pos).arg(&slots).arg(&layer).arg(&per_row).arg(&pages).arg(&stride).arg(&meta).arg(&mm).arg(&base);
        unsafe { b.launch(cfg) }.unwrap();
    } else {
        let cfg = LaunchConfig { grid_dim: ((2 * KV_HEADS) as u32, ROWS as u32, 1), block_dim: (rope_cases::HEAD_DIM as u32, 1, 1), shared_mem_bytes: 0 };
        let pos_ptr = stream.clone_htod(&[9i32]).unwrap();
        let one_table = stream.clone_htod(&(0..PAGES as i32).collect::<Vec<_>>()).unwrap();
        let slot = 1i32;
        let mut b = stream.launch_builder(&f);
        b.arg(&qkv).arg(&qn).arg(&kn).arg(&k_cache).arg(&v_cache).arg(&one_table).arg(&pos_ptr).arg(&layer).arg(&meta).arg(&mm).arg(&stride).arg(&slot);
        unsafe { b.launch(cfg) }.unwrap();
    }
    Out { qkv: stream.clone_dtoh(&qkv).unwrap(), k: stream.clone_dtoh(&k_cache).unwrap(), v: stream.clone_dtoh(&v_cache).unwrap() }
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn differing(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

#[test]
#[ignore = "needs a CUDA GPU and ROPE_SOURCES from the old tree"]
fn the_statement_kernels_match_the_old_cuda_kernel_on_random_inputs() {
    let mut worst_q = 0f32;
    let mut worst_q_old = 0f32;
    let mut bytes = (0usize, 0usize, 0usize, 0usize);
    for c in rope_cases::cases() {
        let old = old_source(&c);
        let new = new_source(&c);
        for kernel in ["qk_norm_rope", "kv_norm_rope"] {
            let (mut q_old, mut q_new, mut ko, mut kn, mut vo, mut vn, mut total) = (0f32, 0f32, 0, 0, 0, 0, 0);
            for layer in 0..LAYERS as i32 {
                let a = run(&c, &old, kernel, layer, 77 + layer as u64);
                let a2 = run(&c, &old, kernel, layer, 77 + layer as u64);
                let b = run(&c, &new, kernel, layer, 77 + layer as u64);
                q_old = q_old.max(max_abs(&a.qkv, &a2.qkv));
                let written = |x: &[u8]| x.iter().filter(|b| **b != 0).count();
                assert!(written(&a.k) > 200 && written(&a.v) > 200 && written(&b.k) > 200 && written(&b.v) > 200, "{} {kernel} layer {layer}: a cache was left almost empty", c.name);
                let input = noise(ROWS * QKV_ROW, 77 + layer as u64, 4.0);
                if kernel == "qk_norm_rope" && !(c.unit_norm && c.nope[layer as usize]) {
                    assert!(max_abs(&input, &b.qkv) > 1e-3, "{} layer {layer}: q was not rewritten", c.name);
                }
                q_new = q_new.max(max_abs(&a.qkv, &b.qkv));
                ko += differing(&a.k, &a2.k);
                kn += differing(&a.k, &b.k);
                vo += differing(&a.v, &a2.v);
                vn += differing(&a.v, &b.v);
                total += a.k.len();
            }
            println!(
                "{:<22} {:<13} q max_abs old/old {q_old:e} old/new {q_new:e} | k bytes differing old/old {ko} old/new {kn} | v bytes differing old/old {vo} old/new {vn} | of {total} bytes per cache over {LAYERS} layers",
                c.name, kernel
            );
            worst_q = worst_q.max(q_new);
            worst_q_old = worst_q_old.max(q_old);
            bytes.0 += ko;
            bytes.1 += kn;
            bytes.2 += vo;
            bytes.3 += vn;
        }
    }
    println!("worst q max_abs old/old {worst_q_old:e} old/new {worst_q:e}; differing bytes k old/old {} old/new {}, v old/old {} old/new {}", bytes.0, bytes.1, bytes.2, bytes.3);
    assert!(worst_q <= worst_q_old, "q differs more than the old kernel differs from itself");
    assert!(bytes.1 <= bytes.0 && bytes.3 <= bytes.2, "cache bytes differ more than the old kernel differs from itself");
}
