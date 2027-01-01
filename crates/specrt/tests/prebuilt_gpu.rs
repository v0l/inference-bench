use specrt::prebuild::Gpu;
use specrt::runtime::{Layout, Runtime, load_modules};
use specrt::spec::Spec;
use std::path::{Path, PathBuf};
use std::process::Command;

const CHILD: &str = "SPECRT_PREBUILT_CHILD";
const PROMPT: [u32; 12] = [1, 17, 230, 5, 88, 412, 9, 77, 3, 640, 21, 1000];

fn fixture(dir: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(dir)
}

fn spec_with_cache(cache: &Path) -> Spec {
    let json = std::fs::read_to_string(fixture("tiny-qwen3.5").join("config.json")).unwrap();
    let mut spec = Spec::from_hf_config(&json).unwrap();
    spec.name = "tiny-qwen3.5".into();
    spec.repo = fixture("tiny-qwen3.5").display().to_string();
    spec.runtime.cache_dir = Some(cache.to_path_buf());
    spec
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn nvrtc_files() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = ["/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/lib/x86_64-linux-gnu", "/usr/local/cuda/lib64"].iter().map(PathBuf::from).collect();
    if let Ok(rd) = std::fs::read_dir("/etc/ld.so.conf.d") {
        for e in rd.flatten() {
            let text = std::fs::read_to_string(e.path()).unwrap_or_default();
            dirs.extend(text.lines().map(str::trim).filter(|l| l.starts_with('/')).map(PathBuf::from));
        }
    }
    dirs.extend(std::env::var_os("LD_LIBRARY_PATH").map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).unwrap_or_default());
    let mut files: Vec<PathBuf> = dirs
        .iter()
        .filter_map(|d| std::fs::read_dir(d).ok())
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("libnvrtc"))
        .filter_map(|e| std::fs::canonicalize(e.path()).ok())
        .collect();
    files.sort();
    files.dedup();
    files
}

fn child(cache: &Path, out: &Path) {
    assert!(!specrt::hardware::nvrtc_present(), "NVRTC is still loadable in the child");
    let mut rt = Runtime::load(&spec_with_cache(cache), 512).unwrap();
    assert!(rt.cache_hit);
    std::fs::write(out.join("key"), &rt.jit_key).unwrap();
    std::fs::write(out.join("logits"), bytes(&rt.prompt_logits(&PROMPT).unwrap())).unwrap();
}

#[test]
#[ignore = "needs a CUDA GPU with NVRTC and bwrap"]
fn a_prebuilt_set_loads_without_nvrtc_and_gives_the_same_logits() {
    if let Some(dir) = std::env::var_os(CHILD) {
        let dir = PathBuf::from(dir);
        child(&dir.join("prebuilt"), &dir);
        return;
    }
    let work = std::env::temp_dir().join(format!("specrt-prebuilt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    let (jit_cache, prebuilt) = (work.join("jit"), work.join("prebuilt"));
    let mut rt = Runtime::load(&spec_with_cache(&jit_cache), 512).unwrap();
    assert!(!rt.cache_hit);
    let want = bytes(&rt.prompt_logits(&PROMPT).unwrap());
    drop(rt);
    let target = specrt::codegen::cuda_target(&cudarc::driver::CudaContext::new(0).unwrap()).unwrap();
    let gpu = specrt::prebuild::GPUS.iter().find(|g| g.target() == target).copied().unwrap_or(Gpu {
        name: "this",
        compute_capability: target.compute_capability,
        sms: target.sm_count,
        smem: target.smem_limit,
    });
    eprintln!("building for {} ({:?}, {} SMs, {} bytes)", gpu.name, gpu.compute_capability, gpu.sms, gpu.smem);
    let modules = load_modules(&spec_with_cache(&prebuilt), Layout::contiguous(512, 1), &gpu.target()).unwrap();
    let written = match std::env::var_os("SPECRT_PREBUILT_DIR") {
        Some(from) => {
            std::fs::create_dir_all(&prebuilt).unwrap();
            specrt::prebuild::keys(&modules, &gpu)
                .iter()
                .map(|k| {
                    let path = prebuilt.join(format!("{k}.cubin"));
                    std::fs::copy(Path::new(&from).join(format!("{k}.cubin")), &path).unwrap_or_else(|e| panic!("{k}.cubin in SPECRT_PREBUILT_DIR: {e}"));
                    path
                })
                .collect()
        }
        None => specrt::prebuild::write(&modules, &gpu, &prebuilt).unwrap(),
    };
    assert_eq!(written.len(), 1);
    let hidden = nvrtc_files();
    assert!(!hidden.is_empty(), "no libnvrtc found to hide");
    let mut cmd = Command::new("bwrap");
    cmd.args(["--bind", "/", "/", "--dev-bind", "/dev", "/dev", "--proc", "/proc", "--die-with-parent"]);
    for f in &hidden {
        cmd.arg("--ro-bind").arg("/dev/null").arg(f);
    }
    cmd.arg(std::env::current_exe().unwrap()).args(["--exact", "prebuilt_gpu::a_prebuilt_set_loads_without_nvrtc_and_gives_the_same_logits", "--include-ignored", "--nocapture"]).env(CHILD, &work);
    let status = cmd.status().unwrap();
    assert!(status.success(), "the load without NVRTC failed");
    let key = std::fs::read_to_string(work.join("key")).unwrap();
    assert_eq!(written[0], prebuilt.join(format!("{key}.cubin")));
    let got = std::fs::read(work.join("logits")).unwrap();
    assert_eq!(got.len(), want.len());
    assert!(got == want, "logits differ between the NVRTC load and the prebuilt load");
    eprintln!("{} logits identical, {} libnvrtc files hidden, key {key}", want.len() / 4, hidden.len());
    std::fs::remove_dir_all(&work).unwrap();
}
