use std::ffi::CString;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

const MODULE_INIT_COMPRESSED_FILE: libc::c_uint = 4;

pub fn is_compressed(path: &Path) -> bool {
    matches!(path.extension().and_then(|e| e.to_str()), Some("xz" | "zst" | "gz"))
}

pub fn load(path: &Path) -> io::Result<bool> {
    let file = std::fs::File::open(path)?;
    let params = CString::new("").unwrap();
    let flags = if is_compressed(path) { MODULE_INIT_COMPRESSED_FILE } else { 0 };
    let fd = std::os::fd::AsRawFd::as_raw_fd(&file);
    let r = unsafe { libc::syscall(libc::SYS_finit_module, fd, params.as_ptr(), flags) };
    if r == 0 {
        return Ok(true);
    }
    let e = io::Error::last_os_error();
    if e.raw_os_error() == Some(libc::EEXIST) { Ok(false) } else { Err(e) }
}

pub fn name(path: &Path) -> String {
    let file = path.file_name().map(|f| f.as_bytes()).unwrap_or_default();
    let stem = file.split(|b| *b == b'.').next().unwrap_or_default();
    String::from_utf8_lossy(stem).replace('-', "_")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn module_names_and_compression_come_from_the_file_name() {
        let p = Path::new("/lib/modules/6.12/kernel/drivers/net/virtio_net.ko.xz");
        assert_eq!(name(p), "virtio_net");
        assert!(is_compressed(p));
        assert_eq!(name(Path::new("crc32c-intel.ko")), "crc32c_intel");
        assert!(!is_compressed(Path::new("crc32c-intel.ko")));
    }
}
