use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PinnedHostSlice, PushKernelArg, result, sys};
use kir::residency::{LoadPath, Residency};
use specrt::codegen::{FP8_BLOCK, Module};
use specrt::gemm::WeightKind;
use specrt::jit::Jit;
use specrt::nvfp4::{GROUP as FP4_GROUP, SCALE_HEADER};
use specrt::spec::Spec;
use specrt::weights::fp8_scales;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

const HOST_BYTES: usize = 1536 << 20;
const CHAIN: usize = 32;
const ROUNDS: usize = 21;
const BAR: f64 = 0.05;

struct Rng(u64);

impl Rng {
    fn byte(&mut self) -> u8 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 24) as u8
    }
}

fn weight_bytes(fp4: bool, n: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    if fp4 {
        let mut s = (1.0f32 / 3000.0).to_le_bytes().to_vec();
        s.extend(1.0f32.to_le_bytes());
        s.resize(SCALE_HEADER, 0);
        let mut r = Rng(seed + 7);
        s.extend((0..n * k / FP4_GROUP).map(|_| 0x28 + r.byte() % 0x50));
        let mut r = Rng(seed | 1);
        ((0..n * k / 2).map(|_| r.byte()).collect(), s)
    } else {
        let kb = k / FP8_BLOCK;
        let grid = vec![1.0f32 / 2000.0; n * kb];
        let map: Vec<u32> = (0..n).map(|r| (r * kb) as u32).collect();
        let mut r = Rng(seed | 1);
        let values = (0..n * k).map(|_| r.byte() & 0xf7).collect();
        (values, fp8_scales(&grid, &map).iter().flat_map(|f| f.to_le_bytes()).collect())
    }
}

struct HostWeights {
    values: PinnedHostSlice<u8>,
    scales: PinnedHostSlice<u8>,
}

impl HostWeights {
    fn new(ctx: &Arc<CudaContext>, fp4: bool, n: usize, k: usize, seed: u64) -> HostWeights {
        let (v, s) = weight_bytes(fp4, n, k, seed);
        let mut values = unsafe { ctx.alloc_pinned_with_flags::<u8>(v.len(), sys::CU_MEMHOSTALLOC_DEVICEMAP) }.unwrap();
        let mut scales = unsafe { ctx.alloc_pinned_with_flags::<u8>(s.len(), sys::CU_MEMHOSTALLOC_DEVICEMAP) }.unwrap();
        values.as_mut_slice().unwrap().copy_from_slice(&v);
        scales.as_mut_slice().unwrap().copy_from_slice(&s);
        HostWeights { values, scales }
    }

    fn mapped(slice: &PinnedHostSlice<u8>) -> u64 {
        let mut dev: sys::CUdeviceptr = 0;
        unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, slice.as_ptr().unwrap() as *mut _, 0).result().unwrap() };
        dev
    }

    fn pointers(&self) -> (u64, u64) {
        (Self::mapped(&self.values), Self::mapped(&self.scales))
    }

    fn bytes(&self) -> usize {
        self.values.len() + self.scales.len()
    }
}

struct Ring {
    slots: [(CudaSlice<u8>, CudaSlice<u8>); 2],
    done: [Option<CudaEvent>; 2],
}

struct Rig {
    ctx: Arc<CudaContext>,
    compute: Arc<CudaStream>,
    copy: Arc<CudaStream>,
    func: cudarc::driver::CudaFunction,
    launch: specrt::gemm::GemvLaunch,
    x: CudaSlice<f32>,
    dummy: CudaSlice<f32>,
    out: CudaSlice<f32>,
    sms: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Route {
    Staged,
    Mapped,
}

impl Rig {
    fn gemv(&self, w: u64, s: u64) {
        let mut b = self.compute.launch_builder(&self.func);
        b.arg(&w).arg(&s);
        if self.launch.bias {
            b.arg(&self.dummy);
        }
        b.arg(&self.x).arg(&self.out);
        let cfg = LaunchConfig { grid_dim: (self.launch.grid(self.sms), 1, 1), block_dim: (self.launch.threads, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg) }.unwrap();
    }

    fn stage(&self, ring: &mut Ring, hw: &HostWeights, i: usize) -> (u64, u64) {
        let slot = i % 2;
        if let Some(done) = ring.done[slot].take() {
            self.copy.wait(&done).unwrap();
        }
        let (v, _g1) = ring.slots[slot].0.device_ptr(&self.copy);
        let (s, _g2) = ring.slots[slot].1.device_ptr(&self.copy);
        unsafe {
            result::memcpy_htod_async(v, hw.values.as_slice().unwrap(), self.copy.cu_stream()).unwrap();
            result::memcpy_htod_async(s, hw.scales.as_slice().unwrap(), self.copy.cu_stream()).unwrap();
        }
        let copied = self.copy.record_event(None).unwrap();
        self.compute.wait(&copied).unwrap();
        (v, s)
    }

    fn timed_event(&self, stream: &Arc<CudaStream>) -> CudaEvent {
        let e = self.ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        e.record(stream).unwrap();
        e
    }

    fn chain(&self, path: Route, ring: &mut Ring, hws: &[HostWeights]) -> f64 {
        let start = self.timed_event(&self.compute);
        self.copy.wait(&start).unwrap();
        for i in 0..CHAIN {
            let hw = &hws[i % hws.len()];
            match path {
                Route::Staged => {
                    let (v, s) = self.stage(ring, hw, i);
                    self.gemv(v, s);
                    ring.done[i % 2] = Some(self.compute.record_event(None).unwrap());
                }
                Route::Mapped => {
                    let (v, s) = hw.pointers();
                    self.gemv(v, s);
                }
            }
        }
        let end = self.timed_event(&self.compute);
        self.compute.synchronize().unwrap();
        self.copy.synchronize().unwrap();
        ring.done = [None, None];
        start.elapsed_ms(&end).unwrap() as f64 * 1e3 / CHAIN as f64
    }

    fn output(&mut self, path: Route, ring: &mut Ring, hw: &HostWeights) -> Vec<u32> {
        let compute = self.compute.clone();
        compute.memset_zeros(&mut self.out).unwrap();
        match path {
            Route::Staged => {
                let (v, s) = self.stage(ring, hw, 0);
                self.gemv(v, s);
            }
            Route::Mapped => {
                let (v, s) = hw.pointers();
                self.gemv(v, s);
            }
        }
        self.compute.synchronize().unwrap();
        ring.done = [None, None];
        self.compute.clone_dtoh(&self.out).unwrap().iter().map(|f| f.to_bits()).collect()
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

struct Paired {
    ratios: Vec<f64>,
}

impl Paired {
    fn median(&self) -> f64 {
        median(&mut self.ratios.clone())
    }

    fn spread(&self) -> f64 {
        let lo = self.ratios.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = self.ratios.iter().copied().fold(0.0, f64::max);
        (hi - lo) / self.median()
    }

    fn spread_p10_p90(&self) -> f64 {
        let mut v = self.ratios.clone();
        v.sort_by(f64::total_cmp);
        (v[v.len() * 9 / 10] - v[v.len() / 10]) / self.median()
    }
}

fn paired(rig: &Rig, ring: &mut Ring, hws: &[HostWeights], first: Route, second: Route) -> (Paired, f64, f64) {
    let (mut a_t, mut b_t, mut ratios) = (Vec::new(), Vec::new(), Vec::new());
    for round in 0..ROUNDS {
        let (a, b) = if round % 2 == 0 {
            let a = rig.chain(first, ring, hws);
            (a, rig.chain(second, ring, hws))
        } else {
            let b = rig.chain(second, ring, hws);
            (rig.chain(first, ring, hws), b)
        };
        a_t.push(a);
        b_t.push(b);
        ratios.push(b / a);
    }
    (Paired { ratios }, median(&mut a_t), median(&mut b_t))
}

fn linear_cases(spec: &Spec) -> Vec<(&'static str, WeightKind)> {
    let mut out = vec![("qkv", WeightKind::Fp8)];
    if spec.mlp.quant == Some(specrt::spec::Quant::Nvfp4G16) {
        out.insert(0, ("down", WeightKind::Fp4));
    }
    out
}

#[test]
#[ignore = "needs an sm_120 GPU with 2 GB free; timing only"]
fn host_pinned_gemv_against_the_staging_ring() {
    assert_eq!(Residency::HostPinned.load_path(false), LoadPath::ZeroCopy);
    assert_eq!(Residency::HostPinned.load_path(true), LoadPath::StagingRing);
    let ctx = CudaContext::new(0).unwrap();
    unsafe { ctx.disable_event_tracking() };
    let spec = Spec::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.8-27b-nvfp4.toml")).unwrap();
    let target = specrt::codegen::cuda_target(&ctx).unwrap();
    for (linear, kind) in linear_cases(&spec) {
        let err = specrt::gemm::select_resident(&spec, &target, linear, 1, kind, Residency::HostPinned).unwrap_err().to_string();
        assert!(err.contains("residency"), "{err}");
    }
    let module = Module::generate_kv(&spec, 256, 2, &target).unwrap();
    let jit = Jit::new(ctx.clone(), specrt::jit::default_cache_dir()).unwrap();
    let loaded = jit.load(&module).unwrap();
    let compute = ctx.new_stream().unwrap();
    let copy = ctx.new_stream().unwrap();
    let mut report = String::new();
    let _ = writeln!(report, "gpu {} sms {}", ctx.name().unwrap(), target.sm_count);
    for (linear, kind) in linear_cases(&spec) {
        let fp4 = kind == WeightKind::Fp4;
        let shape = specrt::gemm::linear_shape(&spec, linear);
        let (n, k) = (shape.n, shape.k);
        let (normed, launch) = [false, true].into_iter().find_map(|normed| specrt::gemm::gemv(&spec, linear, kind, normed).map(|l| (normed, l))).unwrap();
        assert!(!normed);
        let one = HostWeights::new(&ctx, fp4, n, k, 11);
        let copies = (HOST_BYTES / one.bytes()).clamp(2, 40);
        let mut hws = vec![one];
        hws.extend((1..copies).map(|c| HostWeights::new(&ctx, fp4, n, k, 11 + c as u64)));
        let bytes = hws[0].bytes();
        let mut rig = Rig {
            ctx: ctx.clone(),
            compute: compute.clone(),
            copy: copy.clone(),
            func: loaded.function(launch.name).unwrap(),
            launch: launch.clone(),
            x: compute.clone_htod(&vec![0.01f32; k]).unwrap(),
            dummy: compute.alloc_zeros(1).unwrap(),
            out: compute.alloc_zeros(n).unwrap(),
            sms: target.sm_count,
        };
        let mut ring = Ring {
            slots: [
                (compute.alloc_zeros(hws[0].values.len()).unwrap(), compute.alloc_zeros(hws[0].scales.len()).unwrap()),
                (compute.alloc_zeros(hws[0].values.len()).unwrap(), compute.alloc_zeros(hws[0].scales.len()).unwrap()),
            ],
            done: [None, None],
        };
        compute.synchronize().unwrap();
        for (c, hw) in hws.iter().enumerate().take(4) {
            let staged = rig.output(Route::Staged, &mut ring, hw);
            let mapped = rig.output(Route::Mapped, &mut ring, hw);
            assert!(staged == mapped, "{linear} copy {c} output differs in {} of {} words", staged.iter().zip(&mapped).filter(|(a, b)| a != b).count(), staged.len());
            assert!(staged.iter().any(|b| *b != 0), "{linear} output is all zero");
        }
        for p in [Route::Staged, Route::Mapped] {
            rig.chain(p, &mut ring, &hws);
        }
        let (aa_s, ..) = paired(&rig, &mut ring, &hws, Route::Staged, Route::Staged);
        let (aa_m, ..) = paired(&rig, &mut ring, &hws, Route::Mapped, Route::Mapped);
        let (ab, staged_us, mapped_us) = paired(&rig, &mut ring, &hws, Route::Staged, Route::Mapped);
        let gbs = |us: f64| bytes as f64 / us / 1e3;
        let aa_spread = aa_s.spread().max(aa_m.spread());
        let _ = writeln!(report, "\n{linear} {} n={n} k={k} bytes={bytes} copies={copies} rounds={ROUNDS} chain={CHAIN}", if fp4 { "nvfp4" } else { "fp8" });
        let _ = writeln!(report, "A/A staged/staged   median ratio {:.4}  spread (max-min)/median {:.4}  p10-p90 {:.4}", aa_s.median(), aa_s.spread(), aa_s.spread_p10_p90());
        let _ = writeln!(report, "A/A mapped/mapped   median ratio {:.4}  spread (max-min)/median {:.4}  p10-p90 {:.4}", aa_m.median(), aa_m.spread(), aa_m.spread_p10_p90());
        let _ = writeln!(report, "A/B mapped/staged   median ratio {:.4}  spread (max-min)/median {:.4}  p10-p90 {:.4}", ab.median(), ab.spread(), ab.spread_p10_p90());
        let _ = writeln!(report, "staged median {staged_us:.1} us ({:.1} GB/s)  mapped median {mapped_us:.1} us ({:.1} GB/s)", gbs(staged_us), gbs(mapped_us));
        let _ = writeln!(
            report,
            "bar max(A/A spread {aa_spread:.4}, {BAR}) = {:.4}; mapped is faster by {:.2} percent; clears: {}",
            aa_spread.max(BAR),
            (1.0 - ab.median()) * 100.0,
            1.0 - ab.median() > aa_spread.max(BAR)
        );
    }
    eprintln!("{report}");
    if let Ok(path) = std::env::var("SPECRT_HOST_PINNED_OUT") {
        std::fs::write(path, &report).unwrap();
    }
}
