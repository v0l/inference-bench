use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::path::PathBuf;

type HipError = c_int;

struct Hip {
    _rt: libloading::Library,
    _rtc: libloading::Library,
    malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError,
    memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipError,
    free: unsafe extern "C" fn(*mut c_void) -> HipError,
    sync: unsafe extern "C" fn() -> HipError,
    load: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> HipError,
    function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> HipError,
    launch: unsafe extern "C" fn(*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> HipError,
    create: unsafe extern "C" fn(*mut *mut c_void, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int,
    compile: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int,
    log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    code_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    code: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
}

fn library(names: &[&str]) -> libloading::Library {
    let dirs: Vec<PathBuf> = std::env::var_os("HIP_PATH").map(|p| vec![PathBuf::from(&p).join("bin"), PathBuf::from(&p).join("lib")]).unwrap_or_default();
    for n in names {
        for d in &dirs {
            if let Ok(l) = unsafe { libloading::Library::new(d.join(n)) } {
                return l;
            }
        }
        if let Ok(l) = unsafe { libloading::Library::new(n) } {
            return l;
        }
    }
    panic!("none of {names:?} found; set HIP_PATH to the ROCm install");
}

macro_rules! sym {
    ($lib:expr, $name:literal) => {
        *unsafe { $lib.get(concat!($name, "\0").as_bytes()) }.unwrap_or_else(|e| panic!("{}: {e}", $name))
    };
}

impl Hip {
    fn open() -> Hip {
        let rt = library(&["amdhip64_7.dll", "libamdhip64.so.7"]);
        let rtc = library(&["hiprtc0714.dll", "hiprtc0702.dll", "libhiprtc.so.7"]);
        let init: unsafe extern "C" fn(c_uint) -> HipError = sym!(rt, "hipInit");
        assert_eq!(unsafe { init(0) }, 0, "hipInit");
        Hip {
            malloc: sym!(rt, "hipMalloc"),
            memcpy: sym!(rt, "hipMemcpy"),
            free: sym!(rt, "hipFree"),
            sync: sym!(rt, "hipDeviceSynchronize"),
            load: sym!(rt, "hipModuleLoadData"),
            function: sym!(rt, "hipModuleGetFunction"),
            launch: sym!(rt, "hipModuleLaunchKernel"),
            create: sym!(rtc, "hiprtcCreateProgram"),
            compile: sym!(rtc, "hiprtcCompileProgram"),
            log_size: sym!(rtc, "hiprtcGetProgramLogSize"),
            log: sym!(rtc, "hiprtcGetProgramLog"),
            code_size: sym!(rtc, "hiprtcGetCodeSize"),
            code: sym!(rtc, "hiprtcGetCode"),
            _rt: rt,
            _rtc: rtc,
        }
    }

    fn compile(&self, source: &str, arch: &str) -> Vec<u8> {
        let src = CString::new(source).unwrap();
        let name = CString::new("kir.hip").unwrap();
        let mut prog = std::ptr::null_mut();
        assert_eq!(unsafe { (self.create)(&mut prog, src.as_ptr(), name.as_ptr(), 0, std::ptr::null(), std::ptr::null()) }, 0);
        let opts: Vec<CString> = [format!("--gpu-architecture={arch}"), "-O3".into()].into_iter().map(|o| CString::new(o).unwrap()).collect();
        let ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
        let rc = unsafe { (self.compile)(prog, ptrs.len() as c_int, ptrs.as_ptr()) };
        let mut n = 0;
        unsafe { (self.log_size)(prog, &mut n) };
        let mut log = vec![0u8; n.max(1)];
        unsafe { (self.log)(prog, log.as_mut_ptr() as *mut c_char) };
        assert_eq!(rc, 0, "hiprtc for {arch}: {}", String::from_utf8_lossy(&log));
        let mut size = 0;
        assert_eq!(unsafe { (self.code_size)(prog, &mut size) }, 0);
        let mut code = vec![0u8; size];
        assert_eq!(unsafe { (self.code)(prog, code.as_mut_ptr() as *mut c_char) }, 0);
        code
    }

    fn upload(&self, data: &[f32]) -> *mut c_void {
        let mut p = std::ptr::null_mut();
        assert_eq!(unsafe { (self.malloc)(&mut p, data.len() * 4) }, 0);
        assert_eq!(unsafe { (self.memcpy)(p, data.as_ptr() as *const c_void, data.len() * 4, 1) }, 0);
        p
    }

    fn download(&self, p: *mut c_void, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        assert_eq!(unsafe { (self.memcpy)(out.as_mut_ptr() as *mut c_void, p, n * 4, 2) }, 0);
        out
    }

    fn run(&self, code: &[u8], kernel: &str, args: &[*mut c_void], grid: [u32; 3], block: u32) {
        let mut module = std::ptr::null_mut();
        assert_eq!(unsafe { (self.load)(&mut module, code.as_ptr() as *const c_void) }, 0, "hipModuleLoadData");
        let mut f = std::ptr::null_mut();
        let name = CString::new(kernel).unwrap();
        assert_eq!(unsafe { (self.function)(&mut f, module, name.as_ptr()) }, 0, "hipModuleGetFunction {kernel}");
        let mut slots: Vec<*mut c_void> = args.to_vec();
        let mut params: Vec<*mut c_void> = slots.iter_mut().map(|s| s as *mut *mut c_void as *mut c_void).collect();
        let rc = unsafe { (self.launch)(f, grid[0], grid[1], grid[2], block, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut()) };
        assert_eq!(rc, 0, "hipModuleLaunchKernel {kernel}");
        assert_eq!(unsafe { (self.sync)() }, 0);
    }
}

struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn arch() -> String {
    std::env::var("SPECRT_HIP_ARCH").unwrap_or_else(|_| "gfx1152".into())
}

fn target() -> kir::Target {
    kir::Target::named(&arch()).unwrap_or_else(|| panic!("no kir target named {}", arch()))
}

fn max_rel(got: &[f32], want: &[f64]) -> f64 {
    got.iter().zip(want).map(|(g, w)| (*g as f64 - w).abs() / w.abs().max(1.0)).fold(0.0, f64::max)
}

#[test]
#[ignore = "needs ROCm (HIP_PATH) and an AMD GPU"]
fn kir_rmsnorm_runs_on_hip_and_matches_the_cpu() {
    let hip = Hip::open();
    let (width, rows) = (1024usize, 8usize);
    let k = kir::Kernel::rmsnorm(&target(), width as u32, 1e-6, 1024).unwrap();
    let source = kir::hip::emit_module(std::slice::from_ref(&k)).unwrap().into_string();
    let code = hip.compile(&source, &arch());
    let mut rng = Lcg(3);
    let x: Vec<f32> = (0..rows * width).map(|_| rng.unit() * 4.0).collect();
    let w: Vec<f32> = (0..width).map(|_| rng.unit() + 1.0).collect();
    let (xb, wb, ob) = (hip.upload(&x), hip.upload(&w), hip.upload(&vec![0.0; rows * width]));
    hip.run(&code, k.name, &[xb, wb, ob], [rows as u32, 1, 1], k.threads);
    let got = hip.download(ob, rows * width);
    let mut want = vec![0f64; rows * width];
    for r in 0..rows {
        let row = &x[r * width..(r + 1) * width];
        let inv = 1.0 / (row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / width as f64 + 1e-6).sqrt();
        for i in 0..width {
            want[r * width + i] = w[i] as f64 * row[i] as f64 * inv;
        }
    }
    let err = max_rel(&got, &want);
    eprintln!("HIP rmsnorm {} code object {} bytes, max rel err {err:.2e}", arch(), code.len());
    assert!(err < 1e-5, "max rel err {err}");
    for p in [xb, wb, ob] {
        unsafe { (hip.free)(p) };
    }
}

#[test]
#[ignore = "needs ROCm (HIP_PATH) and an AMD GPU"]
fn kir_swiglu_runs_on_hip_and_matches_the_cpu() {
    let hip = Hip::open();
    let (width, rows) = (3072usize, 5usize);
    let k = kir::Kernel::gated_activation(&target(), "swiglu", width as u32, kir::Activation::Silu, 256).unwrap();
    let source = kir::hip::emit_module(std::slice::from_ref(&k)).unwrap().into_string();
    let code = hip.compile(&source, &arch());
    let mut rng = Lcg(9);
    let gu: Vec<f32> = (0..rows * 2 * width).map(|_| rng.unit() * 5.0).collect();
    let (gb, ob) = (hip.upload(&gu), hip.upload(&vec![0.0; rows * width]));
    hip.run(&code, k.name, &[gb, ob], [(width as u32).div_ceil(k.threads), rows as u32, 1], k.threads);
    let got = hip.download(ob, rows * width);
    let mut want = vec![0f64; rows * width];
    for t in 0..rows {
        for i in 0..width {
            let g = gu[t * 2 * width + 2 * i] as f64;
            want[t * width + i] = g / (1.0 + (-g).exp()) * gu[t * 2 * width + 2 * i + 1] as f64;
        }
    }
    let err = max_rel(&got, &want);
    eprintln!("HIP swiglu {} code object {} bytes, max rel err {err:.2e}", arch(), code.len());
    assert!(err < 1e-5, "max rel err {err}");
    for p in [gb, ob] {
        unsafe { (hip.free)(p) };
    }
}
