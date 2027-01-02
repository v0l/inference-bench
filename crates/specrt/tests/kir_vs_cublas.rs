use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use half::bf16;
use kir::KirSource;
use kir::gemm::{Epilogue, GemmShape, KernelInstance, Tuning, Variant, WeightFormat};
use kir::ops::OpsShape;
use specrt::codegen::Module;
use specrt::jit::Jit;
use std::collections::BTreeMap;
use std::sync::Arc;

fn ops() -> OpsShape {
    OpsShape {
        hidden: 128,
        inter: 128,
        vocab: 128,
        heads: 1,
        kv_heads: 1,
        head_dim: 128,
        qkv_row: 384,
        q_dim: 128,
        output_gate: false,
        qkv_bias: false,
        o_bias: false,
        eps: 1e-6,
        embed_scale: 1.0,
        gated_gelu: false,
        q8_group: 32,
        fp8_block: 128,
        weight_decoder: String::new(),
        head_decoder: String::new(),
        gated: None,
        mapped: None,
        expert_gated: None,
    }
}

fn split_lo(hi: &[bf16]) -> Vec<bf16> {
    hi.iter().map(|v| bf16::from_f32(v.to_f32() - bf16::from_f32(v.to_f32()).to_f32())).collect()
}

fn bf16_data(seed: u32, len: usize) -> Vec<bf16> {
    (0..len as u32).map(|i| bf16::from_f32(((i.wrapping_mul(2654435761).wrapping_add(seed) >> 13) % 2000) as f32 / 1000.0 - 1.0)).collect()
}

fn timed<F: FnMut()>(stream: &cudarc::driver::CudaStream, ctx: &Arc<CudaContext>, reps: usize, mut run: F) -> f32 {
    let mut times = Vec::new();
    for _ in 0..reps {
        let a = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        a.record(stream).unwrap();
        run();
        let b = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        b.record(stream).unwrap();
        stream.synchronize().unwrap();
        times.push(a.elapsed_ms(&b).unwrap());
    }
    times.sort_by(f32::total_cmp);
    times[times.len() / 2]
}

#[test]
#[ignore = "needs a CUDA GPU with NVRTC and cuBLAS"]
fn bf16_gemm_matches_cublas_and_reports_ratio() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    let tuning = Tuning::default();
    let tile = tuning.tile(Variant::Big);
    let cases: [(&str, usize, usize); 3] = [("qkv", 14336, 5120), ("gate_up", 34816, 5120), ("down", 5120, 17408)];
    let cache = std::env::temp_dir().join(format!("kir-vs-cublas-{}", std::process::id()));
    let jit = Jit::new(ctx.clone(), cache).unwrap();
    let blas = CudaBlas::new(stream.clone()).unwrap();
    unsafe { cudarc::cublas::sys::cublasSetMathMode(*blas.handle(), cudarc::cublas::sys::cublasMath_t::CUBLAS_TENSOR_OP_MATH) };
    for (split, (name, n, k)) in [true, false].into_iter().flat_map(|s| cases.map(|c| (s, c))) {
        let shape = GemmShape::new(n, k, Epilogue::Store, true);
        let kernel = KernelInstance::gemm(&target, "bench_bf16", shape, WeightFormat::Bf16, tile, split, false).unwrap();
        let source = KirSource::join([&kir::cuda::emit_ops(&ops()).unwrap(), &kir::cuda::emit_gemms(std::slice::from_ref(&kernel)).unwrap()], "\n");
        let module = Module { source, kernels: vec!["bench_bf16"], smem: BTreeMap::new(), arch_features: false, kir_hash: kir::gemm::instances_hash(std::slice::from_ref(&kernel)) };
        let loaded = jit.load(&module).unwrap();
        let f = loaded.function("bench_bf16").unwrap();
        use cudarc::driver::sys::CUfunction_attribute as A;
        f.set_attribute(A::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kernel.smem_bytes as i32).unwrap();
        let wdata = bf16_data(7, n * k);
        let w = stream.clone_htod(&wdata).unwrap();
        let bias = stream.alloc_zeros::<f32>(n).unwrap();
        let dummy = stream.clone_htod(&vec![0.0f32; n * k]).unwrap();
        let reps = 10usize;
        for tokens in [256usize, 1024, 4096] {
            let xdata = bf16_data(3, tokens * k);
            let x = stream.clone_htod(&xdata).unwrap();
            let mut w_transposed = Vec::with_capacity(n * k);
            for col in 0..k {
                for r in 0..n {
                    w_transposed.push(wdata[r * k + col]);
                }
            }
            let w_t = stream.clone_htod(&w_transposed).unwrap();
            let x_lo = stream.clone_htod(&split_lo(&bf16_data(3, tokens * k))).unwrap();
            let mut kir_out = stream.alloc_zeros::<f32>(tokens * n).unwrap();
            let oh = stream.alloc_zeros::<bf16>(tokens * n).unwrap();
            let ol = stream.alloc_zeros::<bf16>(tokens * n).unwrap();
            let tokens_i = tokens as i32;
            let grid = (n.div_ceil(tile.bn) as u32, tokens.div_ceil(tile.bm) as u32, 1);
            let launch = |out: &mut cudarc::driver::CudaSlice<f32>| {
                let mut b = stream.launch_builder(&f);
                b.arg(&w).arg(&dummy).arg(&bias).arg(&x).arg(&x_lo).arg(out).arg(&oh).arg(&ol).arg(&tokens_i);
                unsafe { b.launch(LaunchConfig { grid_dim: grid, block_dim: (tile.threads(), 1, 1), shared_mem_bytes: kernel.smem_bytes }) }.unwrap();
            };
            launch(&mut kir_out);
            stream.synchronize().unwrap();
            let mut c = stream.alloc_zeros::<f32>(tokens * n).unwrap();
            let run_cublas = |c: &mut cudarc::driver::CudaSlice<f32>| {
                let (b_ptr, _) = cudarc::driver::DevicePtr::device_ptr(&w_t, &stream);
                let (a_ptr, _) = cudarc::driver::DevicePtr::device_ptr(&x, &stream);
                let (c_ptr, _) = cudarc::driver::DevicePtrMut::device_ptr_mut(c, &stream);
                let alpha = 1.0f32;
                let beta = 0.0f32;
                let status = unsafe {
                    cudarc::cublas::sys::cublasGemmEx(
                        *blas.handle(),
                        cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                        cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                        n as i32,
                        tokens as i32,
                        k as i32,
                        &alpha as *const f32 as *const _,
                        b_ptr as *const _,
                        cudarc::cublas::sys::cudaDataType::CUDA_R_16BF,
                        n as i32,
                        a_ptr as *const _,
                        cudarc::cublas::sys::cudaDataType::CUDA_R_16BF,
                        k as i32,
                        &beta as *const f32 as *const _,
                        c_ptr as *mut _,
                        cudarc::cublas::sys::cudaDataType::CUDA_R_32F,
                        n as i32,
                        cudarc::cublas::sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_16BF,
                        cudarc::cublas::sys::cublasGemmAlgo_t::CUBLAS_GEMM_DFALT_TENSOR_OP,
                    )
                };
                assert_eq!(status, cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS);
            };
            run_cublas(&mut c);
            stream.synchronize().unwrap();
            let got = stream.clone_dtoh(&kir_out).unwrap();
            let want = stream.clone_dtoh(&c).unwrap();
            let mut worst = 0.0f32;
            for m in 0..tokens {
                for col in 0..n {
                    worst = worst.max((got[m * n + col] - want[m * n + col]).abs());
                }
            }
            assert!(worst < 2.0, "{name} tokens={tokens} kir vs cuBLAS max abs diff {worst} (first rows {got:?} vs {want:?})");
            for _ in 0..5 {
                launch(&mut kir_out);
            }
            stream.synchronize().unwrap();
            let kir_ms = timed(&stream, &ctx, reps, || launch(&mut kir_out));
            for _ in 0..5 {
                run_cublas(&mut c);
            }
            stream.synchronize().unwrap();
            let cublas_ms = timed(&stream, &ctx, reps, || run_cublas(&mut c));
            let flops = 2.0 * tokens as f64 * n as f64 * k as f64;
            let bytes = 2.0 * (n as f64 * k as f64 + tokens as f64 * k as f64 + tokens as f64 * n as f64);
            eprintln!(
                "{name} split={split} tokens={tokens} kir {kir_ms:.3} ms ({:.0} TFLOP/s, {:.1} GB/s) cublas {cublas_ms:.3} ms ({:.0} TFLOP/s, {:.1} GB/s) ratio kir/cublas {:.2}x",
                flops / kir_ms as f64 / 1e9,
                bytes / kir_ms as f64 / 1e6,
                flops / cublas_ms as f64 / 1e9,
                bytes / cublas_ms as f64 / 1e6,
                kir_ms / cublas_ms
            );
        }
    }
}
