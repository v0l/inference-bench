use cudarc::driver::{CudaContext, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use kir::{Activation, Kernel, Target};
use specrt::codegen::Module;
use specrt::jit::Jit;
use std::collections::BTreeMap;
use std::sync::Arc;

const EPS: f32 = 1e-6;
const ROWS: usize = 6;

const SCALAR: &str = "
__device__ __forceinline__ float kir_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ float kir_block_sum(float v, float* scratch) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps = (blockDim.x + 31) >> 5;
    v = kir_warp_sum(v);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < warps; i++) r += scratch[i];
    return r;
}
template <int WIDTH>
__device__ void scalar_rmsnorm(const float* x, const float* weight, float* out) {
    __shared__ float scratch[32];
    x += (size_t)blockIdx.x * WIDTH;
    out += (size_t)blockIdx.x * WIDTH;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) ss += x[i] * x[i];
    float inv = rsqrtf(kir_block_sum(ss, scratch) / WIDTH + 1e-6f);
    for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) out[i] = weight[i] * (x[i] * inv);
}
template <int WIDTH>
__device__ void scalar_add_rmsnorm(const float* x, const float* delta, const float* weight, float* sum, float* out) {
    __shared__ float scratch[32];
    size_t base = (size_t)blockIdx.x * WIDTH;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) {
        float v = x[base + i] + delta[base + i];
        sum[base + i] = v;
        ss += v * v;
    }
    float inv = rsqrtf(kir_block_sum(ss, scratch) / WIDTH + 1e-6f);
    for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) out[base + i] = weight[i] * (sum[base + i] * inv);
}
template <int WIDTH>
__device__ void scalar_swiglu(const float* gate_up, float* out) {
    gate_up += (size_t)blockIdx.y * 2 * WIDTH;
    out += (size_t)blockIdx.y * WIDTH;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < WIDTH; i += gridDim.x * blockDim.x) {
        float g = gate_up[i * 2];
        float a = g / (1.0f + expf(-g));
        out[i] = a * gate_up[i * 2 + 1];
    }
}
";

fn scalar_entries(widths: &[u32], acts: &[u32]) -> String {
    let mut s = String::from(SCALAR);
    for w in widths {
        s.push_str(&format!("extern \"C\" __global__ void old_rmsnorm_{w}(const float* x, const float* w, float* o) {{ scalar_rmsnorm<{w}>(x, w, o); }}\n"));
        s.push_str(&format!("extern \"C\" __global__ void old_add_rmsnorm_{w}(const float* x, const float* d, const float* w, float* s, float* o) {{ scalar_add_rmsnorm<{w}>(x, d, w, s, o); }}\n"));
    }
    for w in acts {
        s.push_str(&format!("extern \"C\" __global__ void old_swiglu_{w}(const float* gu, float* o) {{ scalar_swiglu<{w}>(gu, o); }}\n"));
    }
    s
}

fn module(source: kir::KirSource) -> Module {
    Module { source, kernels: vec![], smem: BTreeMap::new(), arch_features: false, kir_hash: String::new() }
}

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

    fn down(&self, v: &CudaSlice<f32>, shift: usize) -> Vec<u32> {
        self.stream.clone_dtoh(v).unwrap()[shift..].iter().map(|f| f.to_bits()).collect()
    }
}

fn differ(a: &[u32], b: &[u32]) -> (usize, f32) {
    let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
    let rel = a.iter().zip(b).map(|(x, y)| {
        let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
        (x - y).abs() / x.abs().max(y.abs()).max(f32::MIN_POSITIVE)
    });
    (n, rel.fold(0.0, f32::max))
}

#[test]
#[ignore = "needs a CUDA GPU with NVRTC"]
fn vector_and_scalar_paths_agree_bit_for_bit_and_the_old_scalar_kernel_within_an_ulp() {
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
    }
    for w in acts {
        kernels.push(Kernel::gated_activation(&target, "swiglu", w, Activation::Silu, 256).unwrap().renamed(&format!("swiglu_{w}")));
    }
    let new = jit.load(&module(kir::cuda::emit_module(&kernels).unwrap())).unwrap();
    let old = jit.load(&module(kir::KirSource::test_text(&scalar_entries(&widths, &acts)))).unwrap();
    let block = |rows: usize, threads: u32| LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
    let mut report = Vec::new();
    for w in widths {
        let n = ROWS * w as usize;
        let (x, d, wt) = (values(n, 7 + w as u64), values(n, 11 + w as u64), values(w as usize, 13));
        let norm = |f: &cudarc::driver::CudaFunction, shift: usize| {
            let (dx, dw, o) = (gpu.up(&x, shift), gpu.up(&wt, shift), gpu.zeros(n + shift));
            let (vx, vw, vo) = (dx.slice(shift..), dw.slice(shift..), o.slice(shift..));
            let mut b = gpu.stream.launch_builder(f);
            b.arg(&vx).arg(&vw).arg(&vo);
            unsafe { b.launch(block(ROWS, 1024)) }.unwrap();
            gpu.down(&o, shift)
        };
        let add = |f: &cudarc::driver::CudaFunction, shift: usize| {
            let (dx, dd, dw, s, o) = (gpu.up(&x, shift), gpu.up(&d, shift), gpu.up(&wt, shift), gpu.zeros(n + shift), gpu.zeros(n + shift));
            let (vx, vd, vw, vs, vo) = (dx.slice(shift..), dd.slice(shift..), dw.slice(shift..), s.slice(shift..), o.slice(shift..));
            let mut b = gpu.stream.launch_builder(f);
            b.arg(&vx).arg(&vd).arg(&vw).arg(&vs).arg(&vo);
            unsafe { b.launch(block(ROWS, 1024)) }.unwrap();
            [gpu.down(&s, shift), gpu.down(&o, shift)].concat()
        };
        let (vf, of) = (new.function(&format!("rmsnorm_{w}")).unwrap(), old.function(&format!("old_rmsnorm_{w}")).unwrap());
        let (aligned, unaligned, scalar) = (norm(&vf, 0), norm(&vf, 1), norm(&of, 0));
        assert_eq!(aligned, unaligned, "rmsnorm {w}: the float4 path and the scalar fallback differ");
        report.push((format!("rmsnorm {w}"), differ(&aligned, &scalar)));
        let (vf, of) = (new.function(&format!("add_rmsnorm_{w}")).unwrap(), old.function(&format!("old_add_rmsnorm_{w}")).unwrap());
        let (aligned, unaligned, scalar) = (add(&vf, 0), add(&vf, 1), add(&of, 0));
        assert_eq!(aligned, unaligned, "add_rmsnorm {w}: the float4 path and the scalar fallback differ");
        assert_eq!(aligned[..n], scalar[..n], "add_rmsnorm {w}: the residual sum must be bit identical to the old kernel");
        report.push((format!("add_rmsnorm {w}"), differ(&aligned[n..], &scalar[n..])));
    }
    for w in acts {
        let n = ROWS * w as usize;
        let gu = values(2 * n, 17 + w as u64);
        let act = |f: &cudarc::driver::CudaFunction, shift: usize| {
            let (dg, o) = (gpu.up(&gu, shift), gpu.zeros(n + shift));
            let (vg, vo) = (dg.slice(shift..), o.slice(shift..));
            let mut b = gpu.stream.launch_builder(f);
            b.arg(&vg).arg(&vo);
            unsafe { b.launch(LaunchConfig { grid_dim: ((w as usize).div_ceil(256) as u32, ROWS as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            gpu.down(&o, shift)
        };
        let (vf, of) = (new.function(&format!("swiglu_{w}")).unwrap(), old.function(&format!("old_swiglu_{w}")).unwrap());
        let (aligned, unaligned, scalar) = (act(&vf, 0), act(&vf, 1), act(&of, 0));
        assert_eq!(aligned, unaligned, "swiglu {w}: the paired path and the scalar fallback differ");
        assert_eq!(aligned, scalar, "swiglu {w}: elementwise output must be bit identical to the old kernel");
        report.push((format!("swiglu {w}"), (0, 0.0)));
    }
    for (name, (n, rel)) in &report {
        eprintln!("{name}: {n} values differ from the old scalar kernel, max rel {rel:.2e}");
    }
    assert!(report.iter().all(|(_, (_, rel))| *rel <= 4.0 * f32::EPSILON), "a norm moved more than the reduction reorder allows");
}
