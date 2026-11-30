use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Duration;

const EV_KEY: u16 = 1;
const KEY_POWER: u16 = 116;
const EVENT_SIZE: usize = 24;

pub fn is_power_press(event: &[u8]) -> bool {
    event.len() >= EVENT_SIZE
        && u16::from_ne_bytes([event[16], event[17]]) == EV_KEY
        && u16::from_ne_bytes([event[18], event[19]]) == KEY_POWER
        && i32::from_ne_bytes([event[20], event[21], event[22], event[23]]) == 1
}

fn has_power_key(name: &str) -> bool {
    let caps = std::fs::read_to_string(format!("/sys/class/input/{name}/device/capabilities/key"))
        .unwrap_or_default();
    let words: Vec<u64> =
        caps.split_whitespace().rev().filter_map(|w| u64::from_str_radix(w, 16).ok()).collect();
    words.get(KEY_POWER as usize / 64).is_some_and(|w| w & (1 << (KEY_POWER % 64)) != 0)
}

fn watch(path: &Path) {
    let Ok(mut f) = File::open(path) else { return };
    let mut buf = [0u8; EVENT_SIZE];
    while f.read_exact(&mut buf).is_ok() {
        if is_power_press(&buf) {
            unsafe { libc::kill(1, libc::SIGPWR) };
        }
    }
}

pub fn spawn_watchers() {
    std::thread::spawn(|| {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..50 {
            for e in std::fs::read_dir("/sys/class/input").into_iter().flatten().flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.starts_with("event") && has_power_key(&name) && seen.insert(name.clone()) {
                    crate::say!("power button on /dev/input/{name}");
                    std::thread::spawn(move || watch(&Path::new("/dev/input").join(name)));
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(kind: u16, code: u16, value: i32) -> Vec<u8> {
        let mut e = vec![0u8; 16];
        e.extend(kind.to_ne_bytes());
        e.extend(code.to_ne_bytes());
        e.extend(value.to_ne_bytes());
        e
    }

    #[test]
    fn only_a_power_key_press_counts() {
        assert!(is_power_press(&event(EV_KEY, KEY_POWER, 1)));
        assert!(!is_power_press(&event(EV_KEY, KEY_POWER, 0)));
        assert!(!is_power_press(&event(EV_KEY, 30, 1)));
        assert!(!is_power_press(&event(0, KEY_POWER, 1)));
    }
}
