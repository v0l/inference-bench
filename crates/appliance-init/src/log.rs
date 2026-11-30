use std::io::Write;

pub fn uptime() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_BOOTTIME, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 / 1e9
}

pub fn line(msg: std::fmt::Arguments) {
    let text = format!("appliance-init [{:>9.3}] {msg}\n", uptime());
    let _ = std::io::stderr().write_all(text.as_bytes());
}

#[macro_export]
macro_rules! say {
    ($($t:tt)*) => { $crate::log::line(format_args!($($t)*)) };
}
