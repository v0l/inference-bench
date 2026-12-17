use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use specrt::codegen::Module;
use specrt::family::Registry as Families;
use specrt::jit::Jit;
use specrt::spec::Spec;
use std::path::Path;

const HEADS: usize = 8;
const DIM: usize = 64;
const TOPK: usize = 8;
const KEYS: usize = 96;
const PAGE: usize = 16;

fn spec() -> Spec {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-glm-dsa");
    Spec::from_hf_config_serving_in(Families::embedded(), &std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()
}

struct Lcg(u64);

impl Lcg {
    fn float(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % 2000) as f32 / 1000.0 - 1.0
    }
}

impl Lcg {
    fn half_bits(&mut self) -> u16 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let r = (self.0 >> 33) as u16;
        ((r & 1) << 15) | (0x3000 + (r >> 1) % 0xc00)
    }
}

fn reference(q: &[f32], w: &[f32], keys: &[f32], n: usize, scale: f32, w_scale: f32) -> Vec<i32> {
    let mut scores: Vec<(f32, usize)> =
        (0..n).map(|t| (0..HEADS).map(|h| w[h] * w_scale * ((0..DIM).map(|j| q[h * DIM + j] * keys[t * DIM + j]).sum::<f32>() * scale).max(0.0)).sum::<f32>()).zip(0..n).collect();
    scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut out: Vec<i32> = scores.iter().take(TOPK).map(|s| s.1 as i32).collect();
    out.resize(TOPK, -1);
    out
}

#[test]
fn the_index_description_builds_and_emits_cuda_without_a_gpu() {
    let module = Module::generate_kv(&spec(), 256, 1, &kir::Target::sm_120()).unwrap();
    assert!(module.kernels.contains(&"dsa_index_topk"));
    assert!(module.source.contains("dsa_index_topk(") && module.source.contains("constexpr int TOPK = 8;") && module.source.contains("fmaxf(d * scale, 0.0f)"));
    assert!(module.source.contains("attn_float(kr[j])"), "the keys are read from the paged bf16 state");
}

#[test]
#[ignore = "needs a CUDA GPU with NVRTC"]
fn the_indexer_selects_the_reference_top_k_per_row_from_the_paged_key_cache() {
    let ctx = CudaContext::new(0).unwrap();
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    let spec = spec();
    let module = Module::generate_kv(&spec, 256, 1, &target).unwrap();
    let jit = Jit::new(ctx.clone(), std::env::temp_dir().join(format!("specrt-index-{}", std::process::id()))).unwrap();
    let loaded = jit.load(&module).unwrap();
    let stream = ctx.default_stream();
    let mut rng = Lcg(809);
    let rows = 3usize;
    let positions = [40i32, 5, 95];
    let (scale, w_scale) = (0.125f32, 0.5f32);
    let q_row = HEADS * DIM;
    let (w_row, w_offset) = (264usize, 256usize);
    let q: Vec<f32> = (0..rows * q_row).map(|_| rng.float()).collect();
    let w: Vec<f32> = (0..rows * w_row).map(|_| rng.float().abs()).collect();
    let weights = |r: usize| w[r * w_row + w_offset..r * w_row + w_offset + HEADS].to_vec();
    let key_bits: Vec<u16> = (0..KEYS * DIM).map(|_| rng.half_bits()).collect();
    let keys: Vec<f32> = key_bits.iter().map(|b| specrt::weights::f16_to_f32(*b)).collect();
    let pages = 256 / PAGE;
    let layers = 2usize;
    let layer = 1usize;
    let table: Vec<i32> = (0..pages as i32).rev().collect();
    let mut cache = vec![0u16; pages * layers * PAGE * DIM];
    for t in 0..KEYS {
        let block = table[t / PAGE] as usize;
        let at = ((block * layers + layer) * PAGE + t % PAGE) * DIM;
        for j in 0..DIM {
            cache[at + j] = key_bits[t * DIM + j];
        }
    }
    let (qd, wd, kd, pd) = (stream.clone_htod(&q).unwrap(), stream.clone_htod(&w).unwrap(), stream.clone_htod(&cache).unwrap(), stream.clone_htod(&positions).unwrap());
    let (td, sd) = (stream.clone_htod(&table).unwrap(), stream.clone_htod(&[0i32; 3]).unwrap());
    let mut idx: CudaSlice<i32> = stream.alloc_zeros(rows * TOPK).unwrap();
    let (layer_arg, pos_step, row_step, pages_arg) = (layer as i32, 1i32, 0i32, pages as i32);
    let f = loaded.function("dsa_index_topk").unwrap();
    let mut b = stream.launch_builder(&f);
    b.arg(&qd).arg(&wd).arg(&kd).arg(&mut idx).arg(&pd).arg(&layer_arg).arg(&pos_step).arg(&row_step).arg(&td).arg(&sd).arg(&pages_arg).arg(&scale).arg(&w_scale);
    unsafe { b.launch(LaunchConfig { grid_dim: (1, rows as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
    stream.synchronize().unwrap();
    let got = stream.clone_dtoh(&idx).unwrap();
    for r in 0..rows {
        let n = positions[r] as usize + 1;
        let want = reference(&q[r * q_row..(r + 1) * q_row], &weights(r), &keys, n, scale, w_scale);
        let mut a = got[r * TOPK..(r + 1) * TOPK].to_vec();
        let mut e = want.clone();
        a.sort();
        e.sort();
        assert_eq!(a, e, "row {r}");
        assert_eq!(got[r * TOPK..(r + 1) * TOPK], want[..], "row {r} keeps score order");
    }
    assert!(got[TOPK..2 * TOPK].iter().filter(|v| **v == -1).count() == 2, "a row with 6 live keys leaves 2 slots empty");
}

struct Topk {
    heads: usize,
    dim: usize,
    topk: usize,
    cand: usize,
    block: usize,
}

fn topk_body(s: &Topk, max_keys: usize) -> kir::rows::RowBody {
    kir::rows::RowBody::IndexTopk {
        heads: s.heads as u32,
        dim: s.dim as u32,
        topk: s.topk as u32,
        max_keys: max_keys.max(s.topk) as u32,
        q_row: (s.heads * s.dim) as u32,
        q_offset: 0,
        w_row: s.heads as u32,
        w_offset: 0,
        out_row: s.topk as u32,
        layers: 1,
        expand: 0,
        candidates: s.cand as u32,
        block: s.block as u32,
    }
}

fn topk_params() -> Vec<kir::Param> {
    use kir::{Access::*, Param, Role::*, Scalar::*};
    let p = |name, ty, role, access| Param { name, ty, role, access };
    vec![
        p("q", F32, Activation, Read),
        p("w", F32, Activation, Read),
        p("keys", Bf16, Activation, Read),
        p("idx", I32, Activation, Write),
        p("pos", I32, Activation, Read),
        p("layer", I32, Value, Read),
        p("pos_step", I32, Value, Read),
        p("row_step", I32, Value, Read),
        p("block_table", I32, Activation, Read),
        p("slots", I32, Activation, Read),
        p("pages", I32, Value, Read),
        p("scale", F32, Value, Read),
        p("w_scale", F32, Value, Read),
        p("cand", I32, Activation, Write),
        p("cand_mode", I32, Value, Read),
        p("scores", F32, Activation, Write),
    ]
}

struct TopkModule {
    src: kir::KirSource,
    split: Option<kir::rows::SplitLaunch>,
}

fn topk_module(t: &kir::Target, s: &Topk, max_keys: usize) -> TopkModule {
    let k = kir::Kernel::rows(t, "topk_alone", 256, topk_params(), topk_body(s, max_keys)).unwrap();
    let split = k.split_launch();
    let s = spec();
    let shape = kir::attention::AttentionShape { kv_planes: 1, ..specrt::codegen::attention_shape(&s, 1, 256) };
    let ops = kir::cuda::emit_ops(&specrt::codegen::ops_shape(&s)).unwrap();
    let lib = kir::cuda::emit_attention_library(&shape, t).unwrap();
    TopkModule { src: kir::KirSource::join([&ops, &lib, &kir::cuda::emit_module(&[k]).unwrap()], "\n"), split }
}

fn reference_scores(s: &Topk, q: &[f32], w: &[f32], keys: &[f32], n: usize) -> Vec<f32> {
    (0..n).map(|t| (0..s.heads).fold(0.0f32, |acc, h| w[h].mul_add((0..s.dim).fold(0.0f32, |d, j| q[h * s.dim + j].mul_add(keys[t * s.dim + j], d)).max(0.0), acc))).collect()
}

fn ranked(scores: &[(f32, usize)], k: usize) -> Vec<usize> {
    let mut v = scores.to_vec();
    v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    v.into_iter().take(k).map(|x| x.1).collect()
}

fn reference_writer(s: &Topk, scores: &[f32]) -> (Vec<i32>, Vec<i32>) {
    let n = scores.len();
    let blocks = n.div_ceil(s.block);
    let bscore: Vec<(f32, usize)> =
        (0..blocks).map(|b| (if b == blocks - 1 { 3.0e38 } else { scores[b * s.block..((b + 1) * s.block).min(n)].iter().copied().fold(-3.0e30f32, f32::max) }, b)).collect();
    let cand: Vec<i32> = if blocks > s.cand { ranked(&bscore, s.cand).into_iter().map(|b| b as i32).collect() } else { (0..s.cand).map(|c| if c < blocks { c as i32 } else { -1 }).collect() };
    let mut idx: Vec<i32> = ranked(&scores.iter().copied().zip(0..n).collect::<Vec<_>>(), s.topk).into_iter().map(|i| i as i32).collect();
    idx.resize(s.topk, -1);
    (idx, cand)
}

fn ranked_gap(got: &[i32], want: &[i32], score: impl Fn(i32) -> f32) -> f32 {
    let sorted = |ids: &[i32]| {
        let mut v: Vec<f32> = ids.iter().map(|&i| if i < 0 { f32::NEG_INFINITY } else { score(i) }).collect();
        v.sort_by(|a, b| b.total_cmp(a));
        v
    };
    let mut seen = std::collections::HashSet::new();
    assert!(got.iter().filter(|&&i| i >= 0).all(|&i| seen.insert(i)), "no index is picked twice");
    sorted(got).iter().zip(sorted(want)).map(|(a, b)| if *a == b { 0.0 } else { (a - b).abs() / b.abs().max(1.0) }).fold(0.0, f32::max)
}

fn block_score(s: &Topk, scores: &[f32], b: i32) -> f32 {
    let n = scores.len();
    let b = b as usize;
    if b == n.div_ceil(s.block) - 1 { 3.0e38 } else { scores[b * s.block..((b + 1) * s.block).min(n)].iter().copied().fold(-3.0e30f32, f32::max) }
}

const TILE_REL_GAP: f32 = 1e-5;

fn tiled(t: &kir::Target, s: &Topk) -> bool {
    kir::rows::index_topk_tile(t, s.heads as u32, s.dim as u32, 256, s.topk as u32, s.cand as u32, s.block as u32)
}

fn reference_reader(s: &Topk, scores: &[f32], cand: &[i32]) -> Vec<i32> {
    let n = scores.len();
    let keep: Vec<(f32, usize)> = cand.iter().filter(|b| **b >= 0).flat_map(|&b| (b as usize * s.block..((b as usize + 1) * s.block).min(n)).map(|t| (scores[t], t))).collect();
    let mut idx: Vec<i32> = ranked(&keep, s.topk).into_iter().map(|i| i as i32).collect();
    idx.resize(s.topk, -1);
    idx
}

struct TopkRun {
    idx: Vec<i32>,
    cand: Vec<i32>,
    ms: f64,
}

struct Keys<'a> {
    q: &'a [f32],
    w: &'a [f32],
    bits: &'a [u16],
    n: usize,
}

fn run_topk(ctx: &std::sync::Arc<CudaContext>, m: &TopkModule, s: &Topk, k: &Keys, mode: i32, cand_in: &[i32], reps: usize) -> TopkRun {
    let Keys { q, w, bits, n } = *k;
    let module = specrt::jit::load_uncached(ctx, &m.src).unwrap();
    let f = module.load_function("topk_alone").unwrap();
    let stream = ctx.default_stream();
    let pages = n.div_ceil(PAGE);
    let table: Vec<i32> = (0..pages as i32).collect();
    let (qd, wd, kd) = (stream.clone_htod(q).unwrap(), stream.clone_htod(w).unwrap(), stream.clone_htod(bits).unwrap());
    let (pd, td, sd) = (stream.clone_htod(&[n as i32 - 1]).unwrap(), stream.clone_htod(&table).unwrap(), stream.clone_htod(&[0i32]).unwrap());
    let mut idx: CudaSlice<i32> = stream.alloc_zeros(s.topk).unwrap();
    let mut cand: CudaSlice<i32> = stream.clone_htod(&if cand_in.is_empty() { vec![-1; s.cand] } else { cand_in.to_vec() }).unwrap();
    let (layer, pos_step, row_step, pages_arg, scale, w_scale) = (0i32, 0i32, 0i32, pages as i32, 1.0f32, 1.0f32);
    let splits = m.split.as_ref().map_or(1, |s| s.splits);
    let scratch: CudaSlice<f32> = stream.alloc_zeros(m.split.as_ref().map_or(1, |s| s.row_floats)).unwrap();
    let merge = m.split.as_ref().map(|s| module.load_function(&s.merge).unwrap());
    let launch = |idx: &mut CudaSlice<i32>, cand: &mut CudaSlice<i32>, scratch: &CudaSlice<f32>, merge: Option<&cudarc::driver::CudaFunction>| {
        let mut b = stream.launch_builder(&f);
        b.arg(&qd)
            .arg(&wd)
            .arg(&kd)
            .arg(&mut *idx)
            .arg(&pd)
            .arg(&layer)
            .arg(&pos_step)
            .arg(&row_step)
            .arg(&td)
            .arg(&sd)
            .arg(&pages_arg)
            .arg(&scale)
            .arg(&w_scale)
            .arg(&mut *cand)
            .arg(&mode)
            .arg(scratch);
        let grid = if merge.is_some() { splits } else { 1 };
        unsafe { b.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        if let Some(mf) = merge {
            let mut mb = stream.launch_builder(mf);
            mb.arg(&qd)
                .arg(&wd)
                .arg(&kd)
                .arg(&mut *idx)
                .arg(&pd)
                .arg(&layer)
                .arg(&pos_step)
                .arg(&row_step)
                .arg(&td)
                .arg(&sd)
                .arg(&pages_arg)
                .arg(&scale)
                .arg(&w_scale)
                .arg(&mut *cand)
                .arg(&mode)
                .arg(scratch);
            unsafe { mb.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        }
    };
    launch(&mut idx, &mut cand, &scratch, merge.as_ref());
    stream.synchronize().unwrap();
    let (got, got_cand) = (stream.clone_dtoh(&idx).unwrap(), stream.clone_dtoh(&cand).unwrap());
    let started = std::time::Instant::now();
    for _ in 0..reps {
        let mut c = stream.clone_htod(&got_cand).unwrap();
        launch(&mut idx, &mut c, &scratch, merge.as_ref());
    }
    stream.synchronize().unwrap();
    TopkRun { idx: got, cand: got_cand, ms: started.elapsed().as_secs_f64() * 1e3 / reps.max(1) as f64 }
}

fn keys_for(rng: &mut Lcg, s: &Topk, n: usize) -> (Vec<f32>, Vec<f32>, Vec<u16>, Vec<f32>) {
    let q: Vec<f32> = (0..s.heads * s.dim).map(|_| rng.float()).collect();
    let w: Vec<f32> = (0..s.heads).map(|_| rng.float().abs()).collect();
    let bits: Vec<u16> = (0..n * s.dim).map(|_| rng.half_bits()).collect();
    let keys: Vec<f32> = bits.iter().map(|b| specrt::weights::f16_to_f32(*b)).collect();
    (q, w, bits, keys)
}

#[test]
#[ignore = "needs a CUDA GPU with NVRTC"]
fn the_streamed_index_topk_matches_the_shared_path_and_the_reference_bit_for_bit() {
    let ctx = CudaContext::new(0).unwrap();
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    let s = Topk { heads: 4, dim: 32, topk: 64, cand: 24, block: 8 };
    let tight = kir::Target { smem_static: 6144, ..target };
    let mut rng = Lcg(2702);
    for n in [40usize, 2000, 9000] {
        let (q, w, mut bits, _) = keys_for(&mut rng, &s, n);
        for t in (0..n).step_by(7) {
            let src = (t / 7 % 3) * s.dim;
            for j in 0..s.dim {
                bits[t * s.dim + j] = bits[src + j];
            }
        }
        let keys: Vec<f32> = bits.iter().map(|b| specrt::weights::f16_to_f32(*b)).collect();
        let scores = reference_scores(&s, &q, &w, &keys, n);
        let (want_idx, want_cand) = reference_writer(&s, &scores);
        let shared = topk_module(&target, &s, n);
        let streamed = topk_module(&tight, &s, n);
        assert_eq!(kir::rows::index_topk_streams(&tight, n as u32, s.cand as u32, s.block as u32), n >= 2000, "{n}: the tight target streams");
        assert!(!kir::rows::index_topk_streams(&target, n as u32, s.cand as u32, s.block as u32), "{n}: the device keeps it in shared memory");
        assert_eq!(streamed.split.is_some(), n >= 2000, "{n}: the streamed form splits the key range over blocks");
        for (name, src) in [("shared", &shared), ("streamed", &streamed)] {
            let w1 = run_topk(&ctx, src, &s, &Keys { q: &q, w: &w, bits: &bits, n }, 1, &[], 0);
            assert_eq!(w1.idx, want_idx, "{name} {n}: writer indices");
            assert_eq!(w1.cand, want_cand, "{name} {n}: candidate blocks");
            let r = run_topk(&ctx, src, &s, &Keys { q: &q, w: &w, bits: &bits, n }, 2, &want_cand, 0);
            assert_eq!(r.idx, reference_reader(&s, &scores, &want_cand), "{name} {n}: reader indices");
            let plain = run_topk(&ctx, src, &s, &Keys { q: &q, w: &w, bits: &bits, n }, 0, &[], 0);
            assert_eq!(plain.idx, want_idx, "{name} {n}: no candidates");
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU with NVRTC"]
fn the_tensor_core_index_topk_dot_picks_the_reference_top_k_on_paged_keys() {
    let ctx = CudaContext::new(0).unwrap();
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    let s = Topk { heads: 16, dim: 32, topk: 64, cand: 32, block: 8 };
    let tight = kir::Target { smem_static: 8192, ..target };
    assert!(tiled(&tight, &s), "16 heads of 32 dims on 256 threads take the tile");
    let mut rng = Lcg(2876);
    for n in [3000usize, 9001] {
        let (q, w, bits, keys) = keys_for(&mut rng, &s, n);
        let scores = reference_scores(&s, &q, &w, &keys, n);
        let (want_idx, want_cand) = reference_writer(&s, &scores);
        let m = topk_module(&tight, &s, n);
        assert!(m.split.is_some(), "{n}: streamed and split");
        let w1 = run_topk(&ctx, &m, &s, &Keys { q: &q, w: &w, bits: &bits, n }, 1, &[], 0);
        let r = run_topk(&ctx, &m, &s, &Keys { q: &q, w: &w, bits: &bits, n }, 2, &want_cand, 0);
        let plain = run_topk(&ctx, &m, &s, &Keys { q: &q, w: &w, bits: &bits, n }, 0, &[], 0);
        let gaps = [
            ranked_gap(&w1.idx, &want_idx, |i| scores[i as usize]),
            ranked_gap(&w1.cand, &want_cand, |b| block_score(&s, &scores, b)),
            ranked_gap(&r.idx, &reference_reader(&s, &scores, &want_cand), |i| scores[i as usize]),
            ranked_gap(&plain.idx, &want_idx, |i| scores[i as usize]),
        ];
        assert!(gaps.iter().all(|g| *g <= TILE_REL_GAP), "{n}: writer, blocks, reader and plain gaps {gaps:?}");
    }
}

#[test]
#[ignore = "needs a CUDA GPU with NVRTC; times the real V4.1 index shape"]
fn v41_index_topk_alone_at_16k_128k_and_1m_keys() {
    let ctx = CudaContext::new(0).unwrap();
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    eprintln!("{}", target.describe());
    eprintln!("smem_static {} smem_optin {} reserved {} regs/sm {} source {}", target.smem_static, target.smem_limit, target.smem_reserved, target.regs_per_sm, target.source);
    assert_eq!(specrt::codegen::device_target(0).unwrap(), target, "the planner's device query and the engine's context query agree");
    let s = Topk { heads: 32, dim: 128, topk: 512, cand: 2048, block: 8 };
    assert!(tiled(&target, &s), "the V4.1 index shape takes the tensor core dot on this device");
    let scalar = target.without_feature(kir::Feature::Mma16816);
    for target in [target, scalar] {
        eprintln!("tile {}", tiled(&target, &s));
        let mut rng = Lcg(1017);
        for n in [8192usize, 16_384, 131_072, 1_048_576] {
            let (q, w, bits, keys) = keys_for(&mut rng, &s, n);
            let scores = reference_scores(&s, &q, &w, &keys, n);
            let (want_idx, want_cand) = reference_writer(&s, &scores);
            let src = topk_module(&target, &s, n + 1);
            let streams = kir::rows::index_topk_streams(&target, n as u32 + 1, s.cand as u32, s.block as u32);
            let reps = if n > 200_000 { 3 } else { 10 };
            let w1 = run_topk(&ctx, &src, &s, &Keys { q: &q, w: &w, bits: &bits, n }, 1, &[], reps);
            let r = run_topk(&ctx, &src, &s, &Keys { q: &q, w: &w, bits: &bits, n }, 2, &want_cand, reps);
            let gs = |a: &[i32], b: &[i32]| a.iter().zip(b).filter(|(x, y)| x == y).count();
            eprintln!(
                "keys {n}: streamed {streams}; writer {:.3} ms/call, {}/{} indices and {}/{} blocks equal; reader {:.3} ms/call",
                w1.ms,
                gs(&w1.idx, &want_idx),
                s.topk,
                gs(&w1.cand, &want_cand),
                s.cand,
                r.ms
            );
            if tiled(&target, &s) {
                let wg = ranked_gap(&w1.idx, &want_idx, |i| scores[i as usize]);
                let cg = ranked_gap(&w1.cand, &want_cand, |b| block_score(&s, &scores, b));
                let rg = ranked_gap(&r.idx, &reference_reader(&s, &scores, &want_cand), |i| scores[i as usize]);
                eprintln!("keys {n}: tile relative gaps writer {wg:e} blocks {cg:e} reader {rg:e}");
                assert!(wg <= TILE_REL_GAP && cg <= TILE_REL_GAP && rg <= TILE_REL_GAP, "{n}: the tensor core scores pick the reference top k up to rounding ties");
                continue;
            }
            assert_eq!(w1.cand, want_cand, "{n}: candidate blocks");
            assert_eq!(r.idx, reference_reader(&s, &scores, &want_cand), "{n}: reader indices");
        }
    }
}
