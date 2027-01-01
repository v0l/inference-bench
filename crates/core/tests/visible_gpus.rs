use std::path::{Path, PathBuf};

const CHILD: &str = "VISIBLE_GPUS_CHILD";

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let path = e.path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|x| x == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn only_the_core_reading_lists_gpus_through_nvidia_smi() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut files = Vec::new();
    for e in std::fs::read_dir(crates).unwrap().flatten() {
        let src = e.path().join("src");
        if src.is_dir() {
            rust_files(&src, &mut files);
        }
    }
    let listing: Vec<String> =
        files.iter().filter(|f| std::fs::read_to_string(f).unwrap().contains("--query-gpu")).map(|f| f.strip_prefix(crates).unwrap().to_string_lossy().replace('\\', "/")).collect();
    assert_eq!(listing, ["core/src/gpu.rs"], "nvidia-smi lists every card in the machine, so its reading goes through the one that keeps the visible cards");
}

#[test]
#[ignore = "needs an NVIDIA driver; allocates nothing on the cards"]
fn the_sampled_gpus_are_the_ones_cuda_opens_by_the_same_ordinal() {
    if std::env::var_os(CHILD).is_some() {
        let cuda: Vec<(Option<u32>, String)> = specrt::hardware::probe_idle_cuda().map(|m| m.gpus.into_iter().map(|g| (Some(g.ordinal as u32), g.uuid)).collect()).unwrap_or_default();
        let sampled: Vec<(Option<u32>, String)> = inference_bench_core::gpu::sample().into_iter().map(|g| (g.index, g.uuid)).collect();
        println!("cuda {cuda:?}\nsampled {sampled:?}");
        assert_eq!(sampled, cuda);
        return;
    }
    let out = std::process::Command::new("nvidia-smi").args(["--query-gpu=uuid", "--format=csv,noheader"]).output().unwrap();
    let uuids: Vec<String> = String::from_utf8_lossy(&out.stdout).lines().map(|l| l.trim().to_string()).collect();
    assert!(!uuids.is_empty());
    let count = uuids.len();
    let mut masks: Vec<String> = (0..count).map(|i| i.to_string()).collect();
    masks.push((0..count).rev().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
    masks.extend(uuids);
    masks.push(String::new());
    let failed: Vec<String> = masks
        .into_iter()
        .filter(|mask| {
            let run = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "--exact", "--nocapture", "visible_gpus::the_sampled_gpus_are_the_ones_cuda_opens_by_the_same_ordinal"])
                .env(CHILD, "1")
                .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
                .env("CUDA_VISIBLE_DEVICES", mask)
                .output()
                .unwrap();
            println!("CUDA_VISIBLE_DEVICES={mask:?}\n{}", String::from_utf8_lossy(&run.stdout));
            !run.status.success()
        })
        .collect();
    assert!(failed.is_empty(), "wrong GPUs listed for CUDA_VISIBLE_DEVICES {failed:?}");
}
