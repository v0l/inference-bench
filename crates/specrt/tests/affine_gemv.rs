use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use kir::dequant::{Affine, Pack};
use kir::gemv::{Gemv, GemvKernel};
use kir::ops::OpsShape;
use kir::{KirSource, Scalar};
use specrt::codegen::{Module, cuda_target};
use specrt::jit::Jit;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../kir/tests/fixtures/mlx_tiny")
}

fn read(dir: &Path, name: &str) -> Vec<u8> {
    std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{}: {e}", dir.join(name).display()))
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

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

#[test]
fn mlx_quantised_tiny_matrices_run_on_the_gemv_and_match_the_dequantised_reference() {
    let Ok(ctx) = CudaContext::new(0) else {
        eprintln!("no CUDA device, skipped");
        return;
    };
    let stream = ctx.default_stream();
    let target = cuda_target(&ctx).unwrap();
    let dir = fixture();
    let meta: serde_json::Value = serde_json::from_slice(&read(&dir, "meta.json")).unwrap();
    let (n, k) = (meta["n"].as_u64().unwrap() as usize, meta["k"].as_u64().unwrap() as usize);
    let cases: Vec<(u8, u16, String)> =
        meta["cases"].as_array().unwrap().iter().map(|c| (c["bits"].as_u64().unwrap() as u8, c["group"].as_u64().unwrap() as u16, c["tag"].as_str().unwrap().to_string())).collect();
    let mut kernels = Vec::new();
    for (bits, group, tag) in &cases {
        let a = Affine::mlx(*bits, *group, Scalar::F16);
        kernels.push(GemvKernel::new(&target, &format!("affine_{tag}"), Gemv::Linear { decoder: a.name(), n, k, bias: false, residual: false }).unwrap());
    }
    let source = KirSource::join([&kir::cuda::emit_ops(&ops()).unwrap(), &kir::gemv::emit_gemvs(&kernels).unwrap()], "\n");
    let names: Vec<&'static str> = kernels.iter().map(|k| &*Box::leak(k.name.clone().into_boxed_str())).collect();
    let module = Module { source, kernels: names, smem: BTreeMap::new(), arch_features: false, kir_hash: kir::gemv::gemv_hash(&kernels) };
    let cache = std::env::temp_dir().join(format!("specrt-affine-{}", std::process::id()));
    std::fs::create_dir_all(&cache).unwrap();
    let loaded = Jit::new(ctx.clone(), cache).unwrap().load(&module).unwrap();
    let x = floats(&read(&dir, "x.f32"));
    let dx = stream.clone_htod(&x).unwrap();
    let dummy = stream.clone_htod(&[0.0f32]).unwrap();
    for ((bits, group, tag), kernel) in cases.iter().zip(&kernels) {
        let case = dir.join(tag);
        let dw = stream.clone_htod(&read(&case, "weight.bin")).unwrap();
        let mut params = read(&case, "scales.bin");
        let per_row = k / *group as usize * 2;
        let biases = read(&case, "biases.bin");
        let mut interleaved = Vec::new();
        for r in 0..n {
            interleaved.extend_from_slice(&params[r * per_row..(r + 1) * per_row]);
            interleaved.extend_from_slice(&biases[r * per_row..(r + 1) * per_row]);
        }
        params = interleaved;
        let ds = stream.clone_htod(&params).unwrap();
        let f = loaded.function(&kernel.name).unwrap();
        let rows_per_block = 8;
        let cfg = LaunchConfig { grid_dim: (n.div_ceil(rows_per_block) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let run = |input: &cudarc::driver::CudaSlice<f32>| -> Vec<f32> {
            let out = stream.alloc_zeros::<f32>(n).unwrap();
            let mut b = stream.launch_builder(&f);
            b.arg(&dw).arg(&ds).arg(&dummy).arg(input).arg(&out);
            unsafe { b.launch(cfg) }.unwrap();
            stream.clone_dtoh(&out).unwrap()
        };
        let want = floats(&read(&case, "y.f32"));
        let got = run(&dx);
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs() / scale).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "{tag}: gemv differs from the dequantised reference by {worst}");
        let dequant = floats(&read(&case, "dequant.f32"));
        for col in 0..k {
            let mut e = vec![0.0f32; k];
            e[col] = 1.0;
            let got = run(&stream.clone_htod(&e).unwrap());
            for r in 0..n {
                let w = dequant[r * k + col];
                assert!((got[r] - w).abs() <= 1e-6 * (1.0 + w.abs()), "{tag}: row {r} col {col} is {} not {w}", got[r]);
            }
        }
        eprintln!("{tag}: gemv worst relative error {worst:e} ({bits} bits, group {group})");
    }
}

#[test]
fn the_awq_order_decodes_through_the_same_kernel() {
    let a = Affine { order: Pack::Awq, ..Affine::mlx(4, 32, Scalar::F16) };
    assert_eq!(Affine::from_name(&a.name()), Some(a));
}
