use cudarc::driver::sys::CUfunction_attribute;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use specrt::codegen::{GemmPath, Module, WeightKind, cuda_target, linear_shape, packed_node_weights, select};
use specrt::gguf::{GgmlType, dequantize, split_blocks};
use specrt::graph::Bind;
use specrt::jit::{Jit, Loaded};
use specrt::quant_map::TensorQuant;
use specrt::spec::{Quant, Spec};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const BLOCKS: GgmlType = GgmlType::Other(46);
const REPEATS: usize = 20;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn unit(&mut self) -> f32 {
        self.next() as f32 / (1u64 << 31) as f32 * 2.0 - 1.0
    }

    fn blocks(&mut self, values: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(values / 128 * 132);
        for _ in 0..values / 128 {
            out.extend((0..4).map(|_| 112 + (self.next() % 6) as u8));
            out.extend((0..128).map(|_| (self.next() % 0x7f) as u8 | ((self.next() % 2) as u8) << 7));
        }
        out
    }
}

fn bf16(v: f32) -> u16 {
    specrt::weights::f32_to_bf16(v)
}

fn wide(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn specs() -> (Spec, Spec) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/popular/deepseek-ai__DeepSeek-V4.1-Flash/config.json");
    let mut plain = Spec::from_hf_config_serving(&std::fs::read_to_string(path).unwrap()).unwrap();
    plain.mtp = None;
    plain.quant = Quant::Bf16;
    plain.act_quant = Default::default();
    plain.attention.quant = None;
    plain.quant_map = Default::default();
    let mut packed = plain.clone();
    for layer in 0..plain.layers.count {
        let tensors = ["q_a_proj", "kv_proj", "o_b_proj", "q_b_proj", "o_a_proj"];
        packed.quant_map.0.extend(tensors.map(|t| (format!("model.layers.{layer}.self_attn.{t}"), TensorQuant::Mxfp8)));
    }
    packed.attention.quant = Some(Quant::Mxfp8);
    (packed, plain)
}

struct Side {
    spec: Spec,
    module: Module,
    loaded: Loaded,
}

struct Gpu {
    stream: Arc<CudaStream>,
    target: kir::Target,
    packed: Side,
    plain: Side,
}

fn gpu() -> Gpu {
    let ctx = CudaContext::new(0).unwrap();
    let target = cuda_target(&ctx).unwrap();
    let jit = Jit::new(ctx.clone(), std::env::temp_dir().join(format!("specrt-mxfp8-dense-{}", std::process::id()))).unwrap();
    let side = |spec: Spec| {
        let module = Module::generate_kv(&spec, 256, 2, &target).unwrap_or_else(|e| panic!("{e:#}"));
        let loaded = jit.load(&module).unwrap_or_else(|e| panic!("{e:#}"));
        Side { spec, module, loaded }
    };
    let (packed, plain) = specs();
    Gpu { stream: ctx.default_stream(), target, packed: side(packed), plain: side(plain) }
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(scale > 0.0 && got.iter().all(|v| v.is_finite()));
    got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
}

fn timed(stream: &Arc<CudaStream>, mut launch: impl FnMut()) -> f64 {
    launch();
    stream.synchronize().unwrap();
    let started = Instant::now();
    (0..REPEATS).for_each(|_| launch());
    stream.synchronize().unwrap();
    started.elapsed().as_secs_f64() * 1e6 / REPEATS as f64
}

fn tile(g: &Gpu, side: &Side, linear: &str, kind: WeightKind, (w, s_buf): (&CudaSlice<u8>, &CudaSlice<u8>), x: (&CudaSlice<u16>, &CudaSlice<u16>), tokens: usize) -> (Vec<f32>, f64, String) {
    let shape = linear_shape(&side.spec, linear);
    let choice = select(&side.spec, &g.target, linear, tokens, kind).unwrap();
    let kernel = side.loaded.function(&choice.name).unwrap();
    let smem = side.module.smem[choice.name.as_str()];
    kernel.set_attribute(CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32).unwrap();
    let (none, none16) = (g.stream.alloc_zeros::<f32>(1).unwrap(), g.stream.alloc_zeros::<u16>(8).unwrap());
    let mut out = g.stream.alloc_zeros::<f32>(tokens * shape.n).unwrap();
    let n = tokens as i32;
    if choice.path == GemmPath::F8b {
        let rows = choice.kernel.as_ref().and_then(|k| k.batch_shape()).unwrap();
        let splits = rows.splits(&g.target, shape.n, shape.k);
        let part = g.stream.alloc_zeros::<f32>(kir::gemm::batch_part_len(&g.target, shape.n, shape.k)).unwrap();
        let reduce = side.loaded.function(choice.reduce.as_deref().unwrap()).unwrap();
        let s = splits as i32;
        let us = timed(&g.stream, || {
            let mut b = g.stream.launch_builder(&kernel);
            b.arg(w).arg(s_buf).arg(&none).arg(x.0).arg(x.1).arg(&mut out).arg(&none16).arg(&none16).arg(&part).arg(&n).arg(&s);
            unsafe { b.launch(LaunchConfig { grid_dim: (shape.n.div_ceil(rows.rows()) as u32, s as u32, 1), block_dim: (rows.threads(), 1, 1), shared_mem_bytes: rows.smem() }) }.unwrap();
            if splits > 1 {
                let block = kir::gemm::BATCH_REDUCE_BLOCK;
                let mut b = g.stream.launch_builder(&reduce);
                b.arg(&part).arg(&none).arg(&mut out).arg(&none16).arg(&none16).arg(&n).arg(&s);
                unsafe { b.launch(LaunchConfig { grid_dim: ((tokens * shape.n).div_ceil(block) as u32, 1, 1), block_dim: (block as u32, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            }
        });
        return (g.stream.clone_dtoh(&out).unwrap(), us, format!("{} in {splits}", choice.name));
    }
    let grid_dim = (shape.n.div_ceil(choice.tile.bn) as u32, tokens.div_ceil(choice.tile.bm) as u32, 1);
    let us = timed(&g.stream, || {
        let mut b = g.stream.launch_builder(&kernel);
        b.arg(w).arg(s_buf).arg(&none).arg(x.0).arg(x.1).arg(&mut out).arg(&none16).arg(&none16).arg(&n);
        unsafe { b.launch(LaunchConfig { grid_dim, block_dim: (choice.tile.threads(), 1, 1), shared_mem_bytes: smem }) }.unwrap();
    });
    (g.stream.clone_dtoh(&out).unwrap(), us, choice.name)
}

fn bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|b| b.to_le_bytes()).collect()
}

#[test]
#[ignore = "needs an sm_120 GPU"]
fn packed_mxfp8_tiles_match_the_bf16_tiles_at_v41_shapes() {
    let g = gpu();
    let mut r = Lcg(7);
    for linear in ["qkv", "o"] {
        let shape = linear_shape(&g.packed.spec, linear);
        let blocks = r.blocks(shape.n * shape.k);
        let (_, codes, scales) = split_blocks(BLOCKS, &blocks).unwrap().unwrap();
        let mut values = vec![0f32; shape.n * shape.k];
        dequantize(BLOCKS, &blocks, &mut values).unwrap();
        let half: Vec<u16> = values.iter().map(|&v| bf16(v)).collect();
        assert!(half.iter().zip(&values).all(|(&h, &v)| wide(h) == v), "an e4m3 code times a power of two is a bf16 value");
        let (w, s, h) = (g.stream.clone_htod(&codes).unwrap(), g.stream.clone_htod(&scales).unwrap(), g.stream.clone_htod(&bytes(&half)).unwrap());
        for tokens in [1, 8, 17, 64, 65, 512] {
            let x: Vec<f32> = (0..tokens * shape.k).map(|_| r.unit()).collect();
            let hi: Vec<u16> = x.iter().map(|&v| bf16(v)).collect();
            let lo: Vec<u16> = x.iter().zip(&hi).map(|(&v, &h)| bf16(v - wide(h))).collect();
            let (hi, lo) = (g.stream.clone_htod(&hi).unwrap(), g.stream.clone_htod(&lo).unwrap());
            let (got, packed_us, name) = tile(&g, &g.packed, linear, WeightKind::Mxfp8, (&w, &s), (&hi, &lo), tokens);
            let (want, plain_us, plain) = tile(&g, &g.plain, linear, WeightKind::Bf16, (&h, &s), (&hi, &lo), tokens);
            let e = worst(&got, &want);
            eprintln!("{linear} {}x{} tokens {tokens}: {name} {packed_us:.1} us, {plain} {plain_us:.1} us, worst {e:.2e}", shape.n, shape.k);
            assert!(e < 5e-5, "{linear} tokens {tokens}: {e}");
        }
    }
}

#[test]
#[ignore = "needs an sm_120 GPU"]
fn node_matvecs_over_mxfp8_blocks_equal_the_f32_ones_at_v41_shapes() {
    let g = gpu();
    let mut r = Lcg(11);
    let spec = &g.packed.spec;
    let names = packed_node_weights(spec);
    assert_eq!(names.iter().map(String::as_str).collect::<Vec<_>>(), ["o_a_proj.weight", "q_b_proj.weight"]);
    for weight in &names {
        let bound = |b: &Bind| matches!(b, Bind::Weight { weight: w, .. } if w == weight);
        let node = spec.attention.node.iter().find(|n| n.bind.values().any(bound)).unwrap();
        let Some(Bind::Weight { len, .. }) = node.bind.values().find(|b| bound(b)) else { unreachable!() };
        let kernel = node.kernel.as_deref().unwrap();
        let len = spec.weight_len(len).unwrap();
        let blocks = r.blocks(len);
        let mut values = vec![0f32; len];
        dequantize(BLOCKS, &blocks, &mut values).unwrap();
        let plain: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (packed, plain) = (g.stream.clone_htod(&blocks).unwrap(), g.stream.clone_htod(&plain).unwrap());
        assert_eq!(packed.num_bytes() * 128, plain.num_bytes() * 33);
        for rows in [1usize, 32] {
            let dims: Vec<u32> = node.grid.iter().map(|d| if d == "rows" { rows as u32 } else { specrt::state::dim(spec, d).unwrap() as u32 }).collect();
            let width = spec.qkv_rows().max(spec.attention.heads * spec.attention.head_dim);
            let x: Vec<f32> = (0..rows * width).map(|_| r.unit()).collect();
            let x = g.stream.clone_htod(&x).unwrap();
            let run = |side: &Side, w: &CudaSlice<u8>| {
                let f = side.loaded.function(kernel).unwrap();
                let (a, b) = (g.stream.alloc_zeros::<f32>(rows * width).unwrap(), g.stream.alloc_zeros::<f32>(rows * width).unwrap());
                let us = timed(&g.stream, || {
                    let mut launch = g.stream.launch_builder(&f);
                    launch.arg(&x).arg(w).arg(&a);
                    if kernel == "v4_o_group" {
                        launch.arg(&b);
                    }
                    unsafe { launch.launch(LaunchConfig { grid_dim: (dims[0], dims[1], dims[2]), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
                });
                (g.stream.clone_dtoh(&a).unwrap(), g.stream.clone_dtoh(&b).unwrap(), us)
            };
            let (got, want) = (run(&g.packed, &packed), run(&g.plain, &plain));
            eprintln!("{kernel} {weight} {len} values, rows {rows}: packed {:.1} us, f32 {:.1} us", got.2, want.2);
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert!(want.0.iter().any(|v| *v != 0.0));
            assert!(bits(&got.0) == bits(&want.0) && bits(&got.1) == bits(&want.1), "{kernel} rows {rows}");
        }
    }
}
