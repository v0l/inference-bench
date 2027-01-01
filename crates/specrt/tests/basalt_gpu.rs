#![allow(dead_code)]

#[path = "common/basalt_packs.rs"]
mod packs;

use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use kir::trellis::{HADAMARD_BLOCK, f16_to_f64};
use specrt::basalt::Pair1Linear;
use specrt::codegen::{Module, cuda_target};
use specrt::family::Registry as Families;
use specrt::jit::Jit;
use specrt::spec::Spec;
use specrt::weights::{Stacked, pair1_stacks};
use std::path::Path;

fn spec(hidden: usize, experts: usize, inter: usize, trellis: kir::trellis::Trellis) -> Spec {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-glm4-moe");
    let json = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let mut s = Spec::from_hf_config_serving_in(Families::embedded(), &json).unwrap();
    s.dims.hidden = hidden;
    let m = s.moe.as_mut().unwrap();
    m.experts = experts;
    m.expert_intermediate = inter;
    m.expert_trellis = Some(trellis);
    s.runtime.offload.pointer_table = true;
    s.runtime.offload.vram_budget = 1;
    s
}

fn reference(l: &Pair1Linear, x: &[f32]) -> Vec<f32> {
    let wide = |v: &[u16]| v.iter().map(|&h| f16_to_f64(h) as f32).collect::<Vec<_>>();
    l.trellis.apply(&l.inner(), &wide(&l.suh), &wide(&l.svh), x, l.shape)
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn close(what: &str, got: &[f32], want: &[f32]) {
    let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    assert!(scale > 0.0, "{what}: a zero reference proves nothing");
    let worst = got.iter().zip(want).fold(0f32, |a, (g, w)| a.max((g - w).abs()));
    assert!(worst <= 1e-4 * scale, "{what}: worst error {worst:.3e} of output scale {scale:.3e}");
}

struct Uploaded {
    tiles: CudaSlice<u8>,
    slots: CudaSlice<u16>,
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn mixed_rate_pair1_experts_in_one_batch_match_the_cpu_reference() {
    let (_dir, pack) = packs::open("pair1-gpu", packs::PACKS[1]);
    let layout = pack.expert_layout().unwrap().unwrap();
    let experts = &layout.experts[..layout.experts_per_layer];
    let decoded: Vec<_> = experts.iter().map(|e| pack.pair1_expert(e).unwrap()).collect();
    let (hidden, inter, count) = (decoded[0].gate.shape.k(), decoded[0].gate.shape.n(), experts.len());
    let spec = spec(hidden, count, inter, decoded[0].gate.trellis);
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let target = cuda_target(&ctx).unwrap();
    let module = Module::generate_kv(&spec, 256, 1, &target).unwrap();
    assert!(module.source.as_str().contains(&format!("constexpr int MOE_WIDTH = {hidden};")), "the kernels must be as wide as the pack's experts");
    let loaded = Jit::new(ctx.clone(), specrt::jit::default_cache_dir()).unwrap().load(&module).unwrap();
    let [gate, up, down] = pair1_stacks(&pack, experts).unwrap().map(|s| {
        let Stacked::Trellis { tiles, slots, .. } = s else { panic!("a trellis stack") };
        Uploaded { tiles: stream.clone_htod(&tiles).unwrap(), slots: stream.clone_htod(&slots).unwrap() }
    });
    let width = spec.moe.as_ref().unwrap().pairs();
    let pairs = 20 * count;
    let tokens = pairs.div_ceil(width);
    let x: Vec<f32> = (0..tokens * hidden).map(|i| ((i as f32) * 0.37).sin()).collect();
    let route: Vec<i32> = (0..pairs).map(|p| ((p * 3 + 1) % count) as i32).collect();
    let dx = stream.clone_htod(&x).unwrap();
    let idx = stream.clone_htod(&route).unwrap();
    let none = stream.clone_htod(&[0u16]).unwrap();
    let no_bias = stream.clone_htod(&[0f32]).unwrap();
    let table: Vec<i32> = (1..=count as i32).collect();
    let table = stream.clone_htod(&table).unwrap();
    let want_act: Vec<f32> = route
        .iter()
        .enumerate()
        .flat_map(|(p, &e)| {
            let e = &decoded[e as usize];
            let x = &x[p / width * hidden..][..hidden];
            reference(&e.gate, x).into_iter().zip(reference(&e.up, x)).map(|(g, u)| silu(g) * u).collect::<Vec<_>>()
        })
        .collect();
    let want_out: Vec<f32> = route.iter().enumerate().flat_map(|(p, &e)| reference(&decoded[e as usize].down, &want_act[p * inter..][..inter])).collect();
    let (sfrom, soff) = (count as i32, 0i32);
    for (suffix, halves) in [("", 0i32), ("_t", 0), ("", 1), ("_t", 1)] {
        let mut act: CudaSlice<f32> = stream.alloc_zeros(2 * pairs * inter).unwrap();
        let mut out: CudaSlice<f32> = stream.alloc_zeros(pairs * hidden).unwrap();
        let (up_name, down_name) = (format!("moe_up{suffix}_tr"), format!("moe_down{suffix}_tr"));
        let function = loaded.function(&up_name).unwrap();
        let mut b = stream.launch_builder(&function);
        b.arg(&gate.tiles).arg(&gate.slots).arg(&none).arg(&up.tiles).arg(&up.slots).arg(&none).arg(&no_bias).arg(&dx).arg(&idx).arg(&mut act);
        if suffix.is_empty() {
            b.arg(&sfrom).arg(&soff);
        } else {
            b.arg(&table).arg(&soff);
        }
        let config = |columns: usize, parts: i32, smem: u32| LaunchConfig {
            grid_dim: (pairs as u32, (columns / HADAMARD_BLOCK) as u32, 1 + parts as u32),
            block_dim: (kir::moe::trellis_threads(&specrt::codegen::cuda_target(&ctx).unwrap()), 1, 1),
            shared_mem_bytes: smem,
        };
        unsafe { b.launch(config(inter, halves, module.smem["moe_up_tr"])) }.unwrap();
        let function = loaded.function(&down_name).unwrap();
        let mut b = stream.launch_builder(&function);
        b.arg(&down.tiles).arg(&down.slots).arg(&none).arg(&no_bias).arg(&act).arg(&idx).arg(&mut out);
        if suffix.is_empty() {
            b.arg(&sfrom).arg(&soff);
        } else {
            b.arg(&table).arg(&soff);
        }
        b.arg(&halves);
        unsafe { b.launch(config(hidden, 0, module.smem["moe_down_tr"])) }.unwrap();
        stream.synchronize().unwrap();
        let act = stream.clone_dtoh(&act).unwrap();
        let act: Vec<f32> = match halves {
            0 => act[..pairs * inter].to_vec(),
            _ => act[..pairs * inter].iter().zip(&act[pairs * inter..]).map(|(g, u)| silu(*g) * u).collect(),
        };
        close(&up_name, &act, &want_act);
        close(&down_name, &stream.clone_dtoh(&out).unwrap(), &want_out);
    }
    let rows = kir::trellis::row_groups(&route);
    assert!(rows.tiles.iter().any(|t| t[2] as usize == kir::trellis::GROUP_ROWS) && rows.tiles.iter().any(|t| (t[2] as usize) < kir::trellis::GROUP_ROWS));
    let sorted = stream.clone_htod(&rows.sorted).unwrap();
    let tiles = stream.clone_htod(rows.tiles.as_flattened()).unwrap();
    let mut act: CudaSlice<f32> = stream.alloc_zeros(pairs * inter).unwrap();
    let mut out: CudaSlice<f32> = stream.alloc_zeros(pairs * hidden).unwrap();
    let config = |columns: usize, name: &str| LaunchConfig {
        grid_dim: ((columns / HADAMARD_BLOCK) as u32, rows.tiles.len() as u32, 1),
        block_dim: (kir::moe::trellis_threads(&target), 1, 1),
        shared_mem_bytes: module.smem[name],
    };
    let allow = |f: &cudarc::driver::CudaFunction, name: &str| {
        f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, module.smem[name] as i32).unwrap();
    };
    let function = loaded.function("moe_up_g_tr").unwrap();
    allow(&function, "moe_up_g_tr");
    let mut b = stream.launch_builder(&function);
    b.arg(&gate.tiles).arg(&gate.slots).arg(&none).arg(&up.tiles).arg(&up.slots).arg(&none).arg(&no_bias).arg(&dx);
    b.arg(&sorted).arg(&tiles).arg(&mut act).arg(&sfrom).arg(&soff);
    unsafe { b.launch(config(inter, "moe_up_g_tr")) }.unwrap();
    let function = loaded.function("moe_down_g_tr").unwrap();
    allow(&function, "moe_down_g_tr");
    let mut b = stream.launch_builder(&function);
    b.arg(&down.tiles).arg(&down.slots).arg(&none).arg(&no_bias).arg(&act).arg(&sorted).arg(&tiles).arg(&mut out).arg(&sfrom).arg(&soff);
    unsafe { b.launch(config(hidden, "moe_down_g_tr")) }.unwrap();
    stream.synchronize().unwrap();
    close("moe_up_g_tr", &stream.clone_dtoh(&act).unwrap(), &want_act);
    close("moe_down_g_tr", &stream.clone_dtoh(&out).unwrap(), &want_out);
}

#[test]
#[ignore = "needs NVRTC"]
fn nvrtc_compiles_the_pair1_expert_module_for_sm120() {
    let cubin = specrt::jit::cubin_for(&sm120_module().source, "sm_120", 1).unwrap();
    assert!(!cubin.is_empty());
}

fn sm120_module() -> Module {
    let trellis = kir::trellis::Trellis { words: kir::pair1::LOWEST_WORDS, codebook: kir::trellis::Codebook::Pair1 };
    Module::generate_kv(&spec(128, 4, 128, trellis), 256, 1, &kir::Target::sm_120()).unwrap()
}

#[test]
fn the_pair1_expert_module_defines_its_four_kernels() {
    let module = sm120_module();
    for name in ["moe_up_tr", "moe_down_tr", "moe_up_t_tr", "moe_down_t_tr"] {
        assert!(module.kernels.contains(&name) && module.source.as_str().contains(&format!("{name}(")), "{name}");
    }
}
