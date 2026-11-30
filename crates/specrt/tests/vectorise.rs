use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use kir::{Activation, Kernel, Target};
use specrt::codegen::Module;
use specrt::jit::Jit;
use std::collections::BTreeMap;
use std::sync::Arc;

const EPS: f32 = 1e-6;
const ROWS: usize = 6;
const THREADS: usize = 1024;

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6.0
        })
        .collect()
}

fn block_sum(per_thread: &[f32]) -> f32 {
    let warps: Vec<f32> = per_thread
        .chunks(32)
        .map(|w| {
            let mut v = w.to_vec();
            for o in [16, 8, 4, 2, 1] {
                v = (0..32).map(|l| v[l] + v[l ^ o]).collect();
            }
            v[0]
        })
        .collect();
    warps.iter().fold(0.0f32, |r, w| r + w)
}

fn scalar_order(x: &[f32]) -> f32 {
    let mut ss = vec![0.0f32; THREADS];
    for (i, v) in x.iter().enumerate() {
        ss[i % THREADS] += v * v;
    }
    block_sum(&ss)
}

fn lane_order(x: &[f32], lanes: usize) -> f32 {
    let mut ss = vec![0.0f32; THREADS];
    for (j, chunk) in x.chunks(lanes).enumerate() {
        for v in chunk {
            ss[j % THREADS] += v * v;
        }
    }
    block_sum(&ss)
}

fn ulps(a: f32, b: f32) -> u32 {
    (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs() as u32
}

#[test]
fn the_four_lane_reduction_moves_the_sum_of_squares_by_a_few_ulp() {
    let mut worst = Vec::new();
    for width in [1024usize, 2560, 4096, 5120] {
        let mut most = 0;
        let mut moved = 0;
        for seed in 0..64u64 {
            let x = values(width, 0x9e37 + seed * 7919);
            let (old, new) = (scalar_order(&x), lane_order(&x, 4));
            let exact: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
            assert!(((new as f64 - exact) / exact).abs() < 1e-5 && ((old as f64 - exact) / exact).abs() < 1e-5, "{width}: a sum left the f32 envelope");
            most = most.max(ulps(old, new));
            moved += usize::from(old != new);
        }
        eprintln!("width {width}: {moved} of 64 rows change their sum of squares, at most {most} ulp");
        worst.push(most);
    }
    assert_eq!(lane_order(&values(1024, 3), 1), scalar_order(&values(1024, 3)), "one lane is the scalar order");
    assert!(worst.iter().all(|u| *u <= 8), "the reorder moved a sum by {worst:?} ulp");
}

fn module(source: kir::KirSource) -> Module {
    Module { source, kernels: vec![], smem: BTreeMap::new(), arch_features: false, kir_hash: String::new() }
}

struct Gpu {
    stream: Arc<CudaStream>,
}

impl Gpu {
    fn up(&self, v: &[f32], shift: usize) -> CudaSlice<f32> {
        let mut padded = vec![0.0f32; shift];
        padded.extend_from_slice(v);
        self.stream.clone_htod(&padded).unwrap()
    }

    fn zeros(&self, n: usize) -> CudaSlice<f32> {
        self.stream.alloc_zeros(n).unwrap()
    }

    fn down(&self, v: &CudaSlice<f32>, shift: usize) -> Vec<f32> {
        self.stream.clone_dtoh(v).unwrap()[shift..].to_vec()
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

fn worst_rel(got: &[f32], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(f64::MIN_POSITIVE);
    got.iter().zip(want).map(|(g, w)| (*g as f64 - w).abs() / scale).fold(0.0, f64::max)
}

fn host_norm(x: &[f32], w: &[f32], width: usize) -> Vec<f64> {
    x.chunks(width)
        .flat_map(|row| {
            let inv = 1.0 / (row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / width as f64 + EPS as f64).sqrt();
            row.iter().zip(w).map(move |(v, w)| *w as f64 * *v as f64 * inv).collect::<Vec<_>>()
        })
        .collect()
}

#[test]
#[ignore = "needs a CUDA GPU with NVRTC"]
fn the_float4_path_equals_its_scalar_fallback_bit_for_bit() {
    let ctx = CudaContext::new(0).unwrap();
    let target: Target = specrt::codegen::cuda_target(&ctx).unwrap();
    let jit = Jit::new(ctx.clone(), std::env::temp_dir().join(format!("specrt-vectorise-{}", std::process::id()))).unwrap();
    let gpu = Gpu { stream: ctx.default_stream() };
    let widths = [1024u32, 2560, 5120, 1026];
    let acts = [3072u32, 17408];
    let mut kernels = Vec::new();
    for w in widths {
        kernels.push(Kernel::rmsnorm(&target, w, EPS, 1024).unwrap().renamed(&format!("rmsnorm_{w}")));
        kernels.push(Kernel::add_rmsnorm(&target, w, EPS, 0.0, 1024).unwrap().renamed(&format!("add_rmsnorm_{w}")));
        kernels.push(Kernel::norm_add(&target, w, EPS, 0.0, 1024).unwrap().renamed(&format!("norm_add_{w}")));
    }
    for w in acts {
        kernels.push(Kernel::gated_activation(&target, "swiglu", w, Activation::Silu, 256).unwrap().renamed(&format!("swiglu_{w}")));
    }
    let source = kir::cuda::emit_module(&kernels).unwrap();
    assert!(source.as_str().matches("const bool aligned").count() == kernels.len(), "every kernel here is vectorised");
    let loaded = jit.load(&module(source)).unwrap();
    let f = |n: &str| -> CudaFunction { loaded.function(n).unwrap() };
    let rows = |threads: u32| LaunchConfig { grid_dim: (ROWS as u32, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
    for w in widths {
        let width = w as usize;
        let n = ROWS * width;
        let (x, d, wt) = (values(n, 7 + w as u64), values(n, 11 + w as u64), values(width, 13));
        let norm = |shift: usize| {
            let (dx, dw, o) = (gpu.up(&x, shift), gpu.up(&wt, shift), gpu.zeros(n + shift));
            let (vx, vw, vo) = (dx.slice(shift..), dw.slice(shift..), o.slice(shift..));
            let k = f(&format!("rmsnorm_{w}"));
            let mut b = gpu.stream.launch_builder(&k);
            b.arg(&vx).arg(&vw).arg(&vo);
            unsafe { b.launch(rows(1024)) }.unwrap();
            gpu.down(&o, shift)
        };
        let add = |shift: usize| {
            let (dx, dd, dw, s, o) = (gpu.up(&x, shift), gpu.up(&d, shift), gpu.up(&wt, shift), gpu.zeros(n + shift), gpu.zeros(n + shift));
            let (vx, vd, vw, vs, vo) = (dx.slice(shift..), dd.slice(shift..), dw.slice(shift..), s.slice(shift..), o.slice(shift..));
            let k = f(&format!("add_rmsnorm_{w}"));
            let mut b = gpu.stream.launch_builder(&k);
            b.arg(&vx).arg(&vd).arg(&vw).arg(&vs).arg(&vo);
            unsafe { b.launch(rows(1024)) }.unwrap();
            (gpu.down(&s, shift), gpu.down(&o, shift))
        };
        let norm_add = |shift: usize| {
            let (dd, dw, dr, o) = (gpu.up(&d, shift), gpu.up(&wt, shift), gpu.up(&x, shift), gpu.zeros(n + shift));
            let (vd, vw, vr, vo) = (dd.slice(shift..), dw.slice(shift..), dr.slice(shift..), o.slice(shift..));
            let k = f(&format!("norm_add_{w}"));
            let mut b = gpu.stream.launch_builder(&k);
            b.arg(&vd).arg(&vw).arg(&vr).arg(&vo);
            unsafe { b.launch(rows(1024)) }.unwrap();
            gpu.down(&o, shift)
        };
        let (vector, scalar) = (norm(0), norm(1));
        assert_eq!(bits(&vector), bits(&scalar), "rmsnorm {w}: the float4 path and the scalar fallback differ");
        let r = worst_rel(&vector, &host_norm(&x, &wt, width));
        assert!(r < 1e-5, "rmsnorm {w}: {r:.2e} from the f64 reference");
        let ((vs, vo), (ss, so)) = (add(0), add(1));
        assert_eq!((bits(&vs), bits(&vo)), (bits(&ss), bits(&so)), "add_rmsnorm {w}: the float4 path and the scalar fallback differ");
        assert!(vs.iter().zip(x.iter().zip(&d)).all(|(s, (a, b))| s.to_bits() == (a + b).to_bits()), "add_rmsnorm {w}: the residual sum is not exact");
        let r2 = worst_rel(&vo, &host_norm(&vs, &wt, width));
        assert!(r2 < 1e-5, "add_rmsnorm {w}: {r2:.2e} from the f64 reference");
        let (vector, scalar) = (norm_add(0), norm_add(1));
        assert_eq!(bits(&vector), bits(&scalar), "norm_add {w}: the float4 path and the scalar fallback differ");
        let want: Vec<f64> = host_norm(&d, &wt, width).iter().zip(&x).map(|(y, r)| y + *r as f64).collect();
        let r3 = worst_rel(&vector, &want);
        assert!(r3 < 1e-5, "norm_add {w}: {r3:.2e} from the f64 reference");
        eprintln!("width {w}: rmsnorm {r:.2e}, add_rmsnorm {r2:.2e}, norm_add {r3:.2e} from f64; float4 and scalar paths bit identical");
    }
    for w in acts {
        let width = w as usize;
        let n = ROWS * width;
        let gu = values(2 * n, 17 + w as u64);
        let act = |shift: usize| {
            let (dg, o) = (gpu.up(&gu, shift), gpu.zeros(n + shift));
            let (vg, vo) = (dg.slice(shift..), o.slice(shift..));
            let k = f(&format!("swiglu_{w}"));
            let mut b = gpu.stream.launch_builder(&k);
            b.arg(&vg).arg(&vo);
            unsafe { b.launch(LaunchConfig { grid_dim: (width.div_ceil(256) as u32, ROWS as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            gpu.down(&o, shift)
        };
        let (vector, scalar) = (act(0), act(1));
        assert_eq!(bits(&vector), bits(&scalar), "swiglu {w}: the paired path and the scalar fallback differ");
        let want: Vec<f64> = gu.chunks(2).map(|p| (p[0] as f64 / (1.0 + (-(p[0] as f64)).exp())) * p[1] as f64).collect();
        let r = worst_rel(&vector, &want);
        assert!(r < 1e-5, "swiglu {w}: {r:.2e} from the f64 reference");
        eprintln!("swiglu {w}: {r:.2e} from f64; paired and scalar paths bit identical");
    }
}

#[test]
#[ignore = "needs a CUDA GPU with NVRTC; timing"]
fn time_the_norm_kernels_warm() {
    let ctx = CudaContext::new(0).unwrap();
    let target: Target = specrt::codegen::cuda_target(&ctx).unwrap();
    let jit = Jit::new(ctx.clone(), std::env::temp_dir().join(format!("specrt-vectorise-time-{}", std::process::id()))).unwrap();
    let gpu = Gpu { stream: ctx.default_stream() };
    let cases = [(1usize, 5120u32), (64, 5120), (512, 5120), (512, 2560)];
    let mut kernels = Vec::new();
    for w in [5120u32, 2560] {
        kernels.push(Kernel::add_rmsnorm(&target, w, EPS, 0.0, 1024).unwrap().renamed(&format!("add_rmsnorm_{w}")));
        kernels.push(Kernel::norm_add(&target, w, EPS, 0.0, 1024).unwrap().renamed(&format!("norm_add_{w}")));
    }
    let loaded = jit.load(&module(kir::cuda::emit_module(&kernels).unwrap())).unwrap();
    for (rows, w) in cases {
        let width = w as usize;
        let n = rows * width;
        let (x, d, wt) = (gpu.up(&values(n, 1), 0), gpu.up(&values(n, 2), 0), gpu.up(&values(width, 3), 0));
        let (s, o) = (gpu.zeros(n), gpu.zeros(n));
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
        for name in ["add_rmsnorm", "norm_add"] {
            let k = loaded.function(&format!("{name}_{w}")).unwrap();
            let run = |iters: usize| {
                for _ in 0..iters {
                    let mut b = gpu.stream.launch_builder(&k);
                    if name == "add_rmsnorm" {
                        b.arg(&x).arg(&d).arg(&wt).arg(&s).arg(&o);
                    } else {
                        b.arg(&d).arg(&wt).arg(&x).arg(&o);
                    }
                    unsafe { b.launch(cfg) }.unwrap();
                }
                gpu.stream.synchronize().unwrap();
            };
            run(50);
            let t = std::time::Instant::now();
            run(2000);
            eprintln!("{name} rows={rows} width={w}: {:.2} us", t.elapsed().as_secs_f64() * 1e6 / 2000.0);
        }
    }
}
