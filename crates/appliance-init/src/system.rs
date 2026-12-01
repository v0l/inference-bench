use std::ffi::CString;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn cstr(p: &Path) -> CString {
    CString::new(p.as_os_str().as_bytes()).unwrap_or_default()
}

pub fn mount(
    source: &str,
    target: &Path,
    fstype: &str,
    flags: libc::c_ulong,
    data: &str,
) -> io::Result<()> {
    std::fs::create_dir_all(target)?;
    let (s, t, f, d) = (
        CString::new(source).unwrap_or_default(),
        cstr(target),
        CString::new(fstype).unwrap_or_default(),
        CString::new(data).unwrap_or_default(),
    );
    let r = unsafe { libc::mount(s.as_ptr(), t.as_ptr(), f.as_ptr(), flags, d.as_ptr().cast()) };
    if r == 0 {
        return Ok(());
    }
    let e = io::Error::last_os_error();
    if e.raw_os_error() == Some(libc::EBUSY) { Ok(()) } else { Err(e) }
}

pub fn base_mounts() -> Vec<(&'static str, &'static str, &'static str, libc::c_ulong, &'static str)>
{
    let quiet = libc::MS_NOSUID | libc::MS_NODEV | libc::MS_NOEXEC;
    vec![
        ("proc", "/proc", "proc", quiet, ""),
        ("sysfs", "/sys", "sysfs", quiet, ""),
        ("devtmpfs", "/dev", "devtmpfs", libc::MS_NOSUID, "mode=0755"),
        (
            "devpts",
            "/dev/pts",
            "devpts",
            libc::MS_NOSUID | libc::MS_NOEXEC,
            "mode=0620,ptmxmode=0666",
        ),
        ("tmpfs", "/dev/shm", "tmpfs", libc::MS_NOSUID | libc::MS_NODEV, "mode=1777"),
        ("tmpfs", "/run", "tmpfs", libc::MS_NOSUID | libc::MS_NODEV, "mode=0755"),
        ("tmpfs", "/tmp", "tmpfs", libc::MS_NOSUID | libc::MS_NODEV, "mode=1777"),
    ]
}

pub fn mount_base() -> Vec<String> {
    base_mounts()
        .into_iter()
        .filter_map(|(s, t, f, fl, d)| {
            mount(s, Path::new(t), f, fl, d).err().map(|e| format!("{t}: {e}"))
        })
        .collect()
}

pub fn mount_points(mounts: &str) -> Vec<PathBuf> {
    mounts
        .lines()
        .filter_map(|l| l.split_whitespace().nth(1))
        .map(|p| PathBuf::from(p.replace("\\040", " ")))
        .collect()
}

pub fn is_mount_point(p: &Path) -> bool {
    mount_points(&std::fs::read_to_string("/proc/self/mounts").unwrap_or_default())
        .iter()
        .any(|m| m == p)
}

pub fn remount_root_read_only() -> io::Result<()> {
    let (s, t, f) = (
        CString::new("rootfs").unwrap_or_default(),
        CString::new("/").unwrap_or_default(),
        CString::new("").unwrap_or_default(),
    );
    let flags = libc::MS_REMOUNT | libc::MS_RDONLY;
    let r = unsafe { libc::mount(s.as_ptr(), t.as_ptr(), f.as_ptr(), flags, std::ptr::null()) };
    if r == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

pub fn set_hostname(name: &str) -> io::Result<()> {
    let r = unsafe { libc::sethostname(name.as_ptr().cast(), name.len()) };
    if r == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

pub fn wait_for_path(p: &Path, wait: Duration) -> bool {
    let until = Instant::now() + wait;
    while !p.exists() {
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    true
}

pub fn unmount(p: &Path) {
    let t = cstr(p);
    unsafe { libc::umount2(t.as_ptr(), 0) };
}

pub fn disable_ctrl_alt_del() {
    unsafe { libc::reboot(libc::LINUX_REBOOT_CMD_CAD_OFF) };
}

pub fn power_off() -> ! {
    halt(libc::RB_POWER_OFF)
}

pub fn reboot() -> ! {
    halt(libc::RB_AUTOBOOT)
}

fn halt(how: libc::c_int) -> ! {
    unsafe {
        libc::sync();
        libc::reboot(how);
    }
    loop {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

pub fn fsck_status(code: i32) -> Result<&'static str, String> {
    match code {
        0 => Ok("clean"),
        1 | 2 => Ok("errors fixed"),
        c => Err(format!("e2fsck exit code {c}, errors left")),
    }
}

pub fn ensure_dirs(dirs: &[&Path]) -> Vec<String> {
    dirs.iter()
        .filter_map(|d| std::fs::create_dir_all(d).err().map(|e| format!("{}: {e}", d.display())))
        .collect()
}

pub fn user_processes(proc_dir: &Path) -> Vec<(u32, String)> {
    let mut out: Vec<(u32, String)> = std::fs::read_dir(proc_dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let pid: u32 = e.file_name().to_str()?.parse().ok()?;
            let cmdline = std::fs::read(e.path().join("cmdline")).ok()?;
            let argv0 = cmdline.split(|b| *b == 0).next().filter(|a| !a.is_empty())?;
            Some((pid, String::from_utf8_lossy(argv0).into_owned()))
        })
        .collect();
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_threads_with_an_empty_cmdline_are_not_user_processes() {
        let dir = std::env::temp_dir().join(format!("ib-procs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (pid, cmdline) in [("1", &b"/init\0"[..]), ("2", b""), ("57", b"/usr/bin/x\0-a\0")] {
            std::fs::create_dir_all(dir.join(pid)).unwrap();
            std::fs::write(dir.join(pid).join("cmdline"), cmdline).unwrap();
        }
        std::fs::create_dir_all(dir.join("self")).unwrap();
        assert_eq!(
            user_processes(&dir),
            vec![(1, "/init".to_string()), (57, "/usr/bin/x".to_string())]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn e2fsck_codes_above_two_leave_errors() {
        assert_eq!(fsck_status(0), Ok("clean"));
        assert_eq!(fsck_status(1), Ok("errors fixed"));
        assert!(fsck_status(4).unwrap_err().contains("errors left"));
        assert!(fsck_status(8).is_err());
    }

    #[test]
    fn mount_points_come_from_the_second_field() {
        let m = "rootfs / rootfs ro 0 0\n/dev/vdb /var/lib/inference-bench ext4 rw 0 0\n";
        assert_eq!(
            mount_points(m),
            vec![PathBuf::from("/"), PathBuf::from("/var/lib/inference-bench")]
        );
    }
}
