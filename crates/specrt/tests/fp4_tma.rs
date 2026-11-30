use cudarc::driver::{CudaContext, CudaSlice, DevicePtr, LaunchConfig, PushKernelArg};
use specrt::codegen::Module;
use specrt::launch::Launch;
use specrt::nvfp4::{GROUP, SCALE_HEADER};
use specrt::spec::Spec;
use specrt::tma::{Fp4Operands, fp4_act_maps};
use std::path::Path;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

fn spec() -> Spec {
    Spec::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.8-27b-nvfp4.toml")).unwrap()
}

#[test]
fn the_tma_mainloop_is_registered_for_the_27b_prefill_shapes() {
    let s = spec();
    let set = specrt::gemm::gemm_kernels(&s, &kir::Target::sm_120()).unwrap();
    for name in ["gate_up_f4a_tma", "gate_up_f4a_tma_mid", "down_f4a_tma", "down_f4a_tma_mid"] {
        let k = set.kernels.iter().find(|k| k.name == name).unwrap_or_else(|| panic!("{name} missing"));
        assert_eq!(k.fp4_pipe(), Some(kir::gemm::Fp4Pipe::Tma));
    }
    let picked = |tokens: usize| specrt::gemm::select(&s, &kir::Target::sm_120(), "gate_up", tokens, specrt::gemm::WeightKind::Fp4).unwrap().name;
    assert_eq!((picked(4096).as_str(), picked(128).as_str()), ("gate_up_f4a_tma", "gate_up_f4a_tma_mid"));
    let mut off = s.clone();
    off.runtime.fp4_tma = false;
    let set = specrt::gemm::gemm_kernels(&off, &kir::Target::sm_120()).unwrap();
    assert!(set.kernels.iter().all(|k| k.fp4_pipe() != Some(kir::gemm::Fp4Pipe::Tma)));
    let none = specrt::gemm::gemm_kernels(&s, &kir::Target::sm_120().without_feature(kir::Feature::Tma)).unwrap();
    assert!(none.kernels.iter().all(|k| k.fp4_pipe() != Some(kir::gemm::Fp4Pipe::Tma)));
}

#[test]
#[ignore = "needs an sm_120 GPU"]
fn tma_fp4_prefill_matches_the_cp_async_tile_bit_for_bit_and_writes_only_live_rows() {
    compare(false);
}

#[test]
#[ignore = "needs an sm_120 GPU; timing only"]
fn tma_fp4_prefill_speed_against_the_cp_async_tile() {
    compare(true);
}

#[test]
#[ignore = "needs an sm_120 GPU"]
fn the_reciprocal_silu_matches_the_ieee_divide_for_every_float() {
    let s = spec();
    let ctx = CudaContext::new(0).unwrap();
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    let module = Module::generate_kv(&s, 256, 2, &target).unwrap();
    let sweep = r#"
extern "C" __global__ void silu_sweep(unsigned long long* bad, unsigned* first) {
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < (1ull << 32); i += stride) {
        float g = __uint_as_float((unsigned)i);
        if (isnan(g)) continue;
        float d = 1.0f + expf(-g);
        if (__float_as_uint(silu_of(g)) != __float_as_uint(g / d) && atomicAdd(bad, 1ull) == 0) *first = (unsigned)i;
    }
}
"#;
    let arch = if module.arch_features { "compute_120a" } else { "compute_120" };
    let opts = cudarc::nvrtc::CompileOptions { arch: Some(arch), options: vec!["--std=c++17".into()], ..Default::default() };
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(format!("{}\n{sweep}", module.source.as_str()), opts).unwrap();
    let f = ctx.load_module(ptx).unwrap().load_function("silu_sweep").unwrap();
    let stream = ctx.default_stream();
    let bad: CudaSlice<u64> = stream.alloc_zeros(1).unwrap();
    let first: CudaSlice<u32> = stream.alloc_zeros(1).unwrap();
    let mut b = stream.launch_builder(&f);
    b.arg(&bad).arg(&first);
    unsafe { b.launch(LaunchConfig { grid_dim: (4096, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
    let (bad, first) = (stream.clone_dtoh(&bad).unwrap()[0], stream.clone_dtoh(&first).unwrap()[0]);
    assert_eq!(bad, 0, "{bad} inputs differ, first {:e}", f32::from_bits(first));
}

fn compare(timing: bool) {
    let s = spec();
    let ctx = CudaContext::new(0).unwrap();
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    let module = Module::generate_kv(&s, 256, 2, &target).unwrap();
    let jit = specrt::jit::Jit::new(ctx.clone(), specrt::jit::default_cache_dir()).unwrap();
    let loaded = jit.load(&module).unwrap();
    let stream = ctx.default_stream();
    let set = specrt::gemm::gemm_kernels(&s, &target).unwrap();
    let most = if timing { 8192 } else { 2304 };
    let mut checked = 0;
    for linear in ["gate_up", "down"] {
        let shape = specrt::gemm::linear_shape(&s, linear);
        let (n, k) = (shape.n, shape.k);
        let mut rng = Lcg(0x1162 ^ n as u64);
        let mut ws = (1.0f32 / 3000.0).to_le_bytes().to_vec();
        ws.extend(0.75f32.to_le_bytes());
        ws.resize(SCALE_HEADER, 0);
        ws.extend((0..n * k / GROUP).map(|_| 0x28 + (rng.next() % 0x40) as u8));
        let w: CudaSlice<u8> = stream.clone_htod(&(0..n * k / 2).map(|_| rng.next() as u8).collect::<Vec<_>>()).unwrap();
        let ws: CudaSlice<u8> = stream.clone_htod(&ws).unwrap();
        let xq: CudaSlice<u8> = stream.clone_htod(&(0..most * k / 2).map(|_| rng.next() as u8).collect::<Vec<_>>()).unwrap();
        let xs: CudaSlice<u8> = stream.clone_htod(&(0..most * k / GROUP).map(|_| 0x30 + (rng.next() % 0x30) as u8).collect::<Vec<_>>()).unwrap();
        let planes = matches!(shape.epi, kir::gemm::Epilogue::Act | kir::gemm::Epilogue::Map);
        let width = if planes { n / 2 } else { n };
        let start: Vec<f32> = (0..most * n).map(|i| (i % 97) as f32 * 0.25).collect();
        let mut flush: CudaSlice<u8> = stream.alloc_zeros(512 << 20).unwrap();
        let launch = |name: &str, tokens: usize, out: &CudaSlice<f32>, hi: &CudaSlice<u16>, lo: &CudaSlice<u16>| {
            let kernel = set.kernels.iter().find(|x| x.name == name).unwrap();
            let f = loaded.function(name).unwrap();
            let smem = module.smem[name];
            specrt::jit::set_smem(&f, smem).unwrap();
            let tokens_i = tokens as i32;
            let mut b = Launch::new(&stream, &f, false, 0);
            let maps;
            if kernel.fp4_pipe() == Some(kir::gemm::Fp4Pipe::Tma) {
                let ptr = |x: &CudaSlice<u8>| x.device_ptr(&stream).0;
                let tile = kernel.tile().unwrap();
                maps = fp4_act_maps(&Fp4Operands { xq: ptr(&xq), xs: ptr(&xs), w: ptr(&w), ws: ptr(&ws) }, tokens, n, k, tile.bm, tile.bn).unwrap();
                b.arg(&maps[0]).arg(&maps[1]).arg(&maps[2]).arg(&maps[3]).arg(&ws);
            } else {
                b.arg(&w).arg(&ws).arg(&xq).arg(&xs);
            }
            b.arg(out).arg(hi).arg(lo).arg(&tokens_i);
            unsafe { b.launch(LaunchConfig { grid_dim: kernel.grid(n, tokens), block_dim: (kernel.threads, 1, 1), shared_mem_bytes: smem }) }.unwrap();
        };
        if timing {
            let out: CudaSlice<f32> = stream.alloc_zeros(most * n).unwrap();
            let hi: CudaSlice<u16> = stream.alloc_zeros(most * n).unwrap();
            let lo: CudaSlice<u16> = stream.alloc_zeros(most * n).unwrap();
            for tokens in [128, 256, 512, 1024, 2048, 4096, 8192] {
                let names = [format!("{linear}_f4a_big"), format!("{linear}_f4a_tma"), format!("{linear}_f4a_tma_mid")];
                let mut times = vec![Vec::new(); names.len()];
                for _ in 0..20 {
                    for (i, name) in names.iter().enumerate() {
                        stream.memset_zeros(&mut flush).unwrap();
                        let a = stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
                        launch(name, tokens, &out, &hi, &lo);
                        let b = stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
                        b.synchronize().unwrap();
                        times[i].push(a.elapsed_ms(&b).unwrap());
                    }
                }
                for (name, mut t) in names.iter().zip(times) {
                    t.sort_by(f32::total_cmp);
                    let ms = t[t.len() / 2];
                    eprintln!("{name} m={tokens}: cold median {ms:.3} ms, {:.0} TFLOP/s", 2.0 * (tokens * n * k) as f64 / ms as f64 / 1e9);
                }
            }
            continue;
        }
        let run = |name: &str, tokens: usize| -> Vec<u32> {
            let out: CudaSlice<f32> = stream.clone_htod(&start).unwrap();
            let hi: CudaSlice<u16> = stream.alloc_zeros(most * n).unwrap();
            let lo: CudaSlice<u16> = stream.alloc_zeros(most * n).unwrap();
            launch(name, tokens, &out, &hi, &lo);
            stream.synchronize().unwrap();
            if planes {
                let (h, l) = (stream.clone_dtoh(&hi).unwrap(), stream.clone_dtoh(&lo).unwrap());
                h.iter().zip(&l).map(|(&a, &b)| (a as u32) << 16 | b as u32).collect()
            } else {
                stream.clone_dtoh(&out).unwrap().iter().map(|v| v.to_bits()).collect()
            }
        };
        for tokens in [97, 300, 1000, 2049] {
            let want = run(&format!("{linear}_f4a_big"), tokens);
            assert!(want[..tokens * width].iter().any(|&v| v != 0));
            for name in [format!("{linear}_f4a_tma"), format!("{linear}_f4a_tma_mid")] {
                let got = run(&name, tokens);
                let diff = (0..most * width).find(|&i| got[i] != want[i]);
                assert!(diff.is_none(), "{name} at {tokens} rows differs from {linear}_f4a_big at element {diff:?}");
                checked += 1;
            }
        }
    }
    assert!(timing || checked == 16, "{checked}");
}
