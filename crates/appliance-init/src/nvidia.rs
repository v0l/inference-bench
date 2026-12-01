use std::ffi::CString;
use std::fs::File;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const CONTROL_MINOR: u32 = 255;

#[derive(Debug, Clone, PartialEq)]
pub struct Majors {
    pub nvidia: Option<u32>,
    pub uvm: Option<u32>,
}

pub fn majors(proc_devices: &str) -> Majors {
    let mut m = Majors { nvidia: None, uvm: None };
    let mut chars = false;
    for line in proc_devices.lines() {
        match line.trim() {
            "Character devices:" => chars = true,
            "Block devices:" => chars = false,
            l if chars => {
                let mut w = l.split_whitespace();
                let (Some(num), Some(name)) = (w.next(), w.next()) else { continue };
                let Ok(num) = num.parse() else { continue };
                match name {
                    "nvidia" | "nvidia-frontend" => m.nvidia = m.nvidia.or(Some(num)),
                    "nvidia-uvm" => m.uvm = Some(num),
                    _ => {}
                }
            }
            _ => {}
        }
    }
    m
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gpu {
    pub bus: String,
    pub minor: u32,
    pub model: String,
}

pub fn parse_information(bus: &str, text: &str) -> Option<Gpu> {
    let field = |key: &str| {
        text.lines()
            .find_map(|l| l.split_once(':').filter(|(k, _)| k.trim() == key))
            .map(|(_, v)| v.trim().to_string())
    };
    Some(Gpu {
        bus: bus.to_string(),
        minor: field("Device Minor")?.parse().ok()?,
        model: field("Model").unwrap_or_default(),
    })
}

pub fn gpus(proc_dir: &Path) -> Vec<Gpu> {
    let mut out: Vec<Gpu> = std::fs::read_dir(proc_dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let bus = e.file_name().to_string_lossy().into_owned();
            let text = std::fs::read_to_string(e.path().join("information")).ok()?;
            parse_information(&bus, &text)
        })
        .collect();
    out.sort_by_key(|g| g.minor);
    out
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeviceNode {
    pub path: PathBuf,
    pub major: u32,
    pub minor: u32,
}

pub fn nodes(dev: &Path, majors: &Majors, gpus: &[Gpu]) -> Vec<DeviceNode> {
    let mut out = Vec::new();
    let node = |name: String, major: u32, minor: u32| DeviceNode { path: dev.join(name), major, minor };
    if let Some(major) = majors.nvidia {
        out.push(node("nvidiactl".into(), major, CONTROL_MINOR));
        out.extend(gpus.iter().map(|g| node(format!("nvidia{}", g.minor), major, g.minor)));
    }
    if let Some(major) = majors.uvm {
        out.push(node("nvidia-uvm".into(), major, 0));
        out.push(node("nvidia-uvm-tools".into(), major, 1));
    }
    out
}

pub fn make_node(n: &DeviceNode) -> io::Result<()> {
    let path = CString::new(n.path.as_os_str().as_bytes()).unwrap_or_default();
    let dev = libc::makedev(n.major, n.minor);
    let r = unsafe { libc::mknod(path.as_ptr(), libc::S_IFCHR | 0o666, dev) };
    if r == 0 {
        unsafe { libc::chmod(path.as_ptr(), 0o666) };
        return Ok(());
    }
    let e = io::Error::last_os_error();
    if e.raw_os_error() == Some(libc::EEXIST) { Ok(()) } else { Err(e) }
}

pub struct Opened {
    pub gpu: Gpu,
    pub took: Duration,
    pub file: io::Result<File>,
}

pub fn open_all(dev: &Path, gpus: &[Gpu]) -> Vec<Opened> {
    let handles: Vec<_> = gpus
        .iter()
        .cloned()
        .map(|gpu| {
            let path = dev.join(format!("nvidia{}", gpu.minor));
            std::thread::spawn(move || {
                let started = Instant::now();
                let file = std::fs::OpenOptions::new().read(true).write(true).open(&path);
                Opened { gpu, took: started.elapsed(), file }
            })
        })
        .collect();
    handles.into_iter().filter_map(|h| h.join().ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEVICES: &str = "Character devices:
  1 mem
195 nvidia-frontend
195 nvidia
195 nvidiactl
234 nvidia-uvm
235 nvidia-nvswitch
254 gpiochip

Block devices:
234 nvidia-uvm-fake
259 blkext
";

    const INFO: &str = "Model: \t\t NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
IRQ:   \t\t 164
GPU UUID: \t GPU-e8d7b1ee-d837-9288-f3cb-72d43b208876
Bus Location: \t 0000:21:00.0
Device Minor: \t 1
GPU Firmware: \t 595.112.07
";

    #[test]
    fn majors_come_from_the_character_devices_only() {
        assert_eq!(majors(DEVICES), Majors { nvidia: Some(195), uvm: Some(234) });
        assert_eq!(majors("Character devices:\n  1 mem\n"), Majors { nvidia: None, uvm: None });
    }

    #[test]
    fn the_device_minor_and_model_come_from_proc_information() {
        let g = parse_information("0000:21:00.0", INFO).unwrap();
        assert_eq!(g.minor, 1);
        assert_eq!(g.model, "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition");
        assert!(parse_information("x", "Model: a\n").is_none());
    }

    #[test]
    fn nodes_are_the_control_device_one_per_gpu_and_uvm() {
        let gpus = [
            Gpu { bus: "0000:01:00.0".into(), minor: 0, model: String::new() },
            Gpu { bus: "0000:21:00.0".into(), minor: 1, model: String::new() },
        ];
        let got: Vec<(String, u32, u32)> = nodes(Path::new("/dev"), &majors(DEVICES), &gpus)
            .into_iter()
            .map(|n| (n.path.display().to_string(), n.major, n.minor))
            .collect();
        assert_eq!(
            got,
            [
                ("/dev/nvidiactl".to_string(), 195, 255),
                ("/dev/nvidia0".to_string(), 195, 0),
                ("/dev/nvidia1".to_string(), 195, 1),
                ("/dev/nvidia-uvm".to_string(), 234, 0),
                ("/dev/nvidia-uvm-tools".to_string(), 234, 1),
            ]
        );
        assert!(nodes(Path::new("/dev"), &majors(""), &gpus).is_empty());
    }

    #[test]
    fn gpus_are_read_from_each_bus_folder_in_minor_order() {
        let dir = std::env::temp_dir().join(format!("nvidia-gpus-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (bus, minor) in [("0000:21:00.0", 1), ("0000:01:00.0", 0)] {
            std::fs::create_dir_all(dir.join(bus)).unwrap();
            std::fs::write(
                dir.join(bus).join("information"),
                INFO.replace("Device Minor: \t 1", &format!("Device Minor: \t {minor}")),
            )
            .unwrap();
        }
        std::fs::create_dir_all(dir.join("broken")).unwrap();
        let got: Vec<(String, u32)> = gpus(&dir).into_iter().map(|g| (g.bus, g.minor)).collect();
        assert_eq!(got, [("0000:01:00.0".to_string(), 0), ("0000:21:00.0".to_string(), 1)]);
        assert!(gpus(&dir.join("none")).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
