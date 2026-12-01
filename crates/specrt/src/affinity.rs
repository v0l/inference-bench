pub fn parse_cpu_list(text: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (range, stride) = part.split_once(':').map_or((part, 1), |(r, s)| (r, s.parse().unwrap_or(1).max(1)));
        match range.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    cpus.extend((a..=b).step_by(stride));
                }
            }
            None => cpus.extend(range.parse::<usize>().ok()),
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    cpus
}

pub fn isolated_cpus() -> Vec<usize> {
    std::fs::read_to_string("/sys/devices/system/cpu/isolated").map(|t| parse_cpu_list(&t)).unwrap_or_default()
}

#[cfg(target_os = "linux")]
pub fn pin_current_thread(cpu: usize) -> std::io::Result<()> {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread(_cpu: usize) -> std::io::Result<()> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "thread pinning needs Linux"))
}

#[cfg(target_os = "linux")]
pub fn current_thread_cpus() -> Vec<usize> {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Vec::new();
        }
        (0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect()
    }
}

#[cfg(not(target_os = "linux"))]
pub fn current_thread_cpus() -> Vec<usize> {
    Vec::new()
}

pub fn pin_decode_thread(cpu: Option<usize>) {
    let Some(cpu) = cpu else { return };
    match pin_current_thread(cpu) {
        Ok(()) => tracing::info!(cpu, isolated = isolated_cpus().contains(&cpu), "decode thread pinned"),
        Err(e) => tracing::warn!(cpu, error = %e, "decode thread not pinned"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_lists_parse_like_the_kernel_writes_them() {
        assert_eq!(parse_cpu_list("2-3,5\n"), vec![2, 3, 5]);
        assert_eq!(parse_cpu_list("\n"), Vec::<usize>::new());
        assert_eq!(parse_cpu_list("0-6:3"), vec![0, 3, 6]);
        assert_eq!(parse_cpu_list("7,1,1"), vec![1, 7]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_pinned_thread_runs_only_on_its_cpu() {
        let cpu = *current_thread_cpus().last().unwrap();
        let seen = std::thread::spawn(move || {
            pin_current_thread(cpu).unwrap();
            current_thread_cpus()
        })
        .join()
        .unwrap();
        assert_eq!(seen, vec![cpu]);
    }
}
