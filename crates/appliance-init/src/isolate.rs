use toml::{Table, Value};

pub fn parse_cpu_list(text: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (range, stride) = part
            .split_once(':')
            .map_or((part, 1), |(r, s)| (r, s.parse().unwrap_or(1).max(1)));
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

pub fn isolated() -> Vec<usize> {
    std::fs::read_to_string("/sys/devices/system/cpu/isolated")
        .map(|t| parse_cpu_list(&t))
        .unwrap_or_default()
}

pub fn nohz_full() -> Vec<usize> {
    std::fs::read_to_string("/sys/devices/system/cpu/nohz_full")
        .map(|t| parse_cpu_list(&t))
        .unwrap_or_default()
}

pub fn decode_cpu(isolated: &[usize]) -> Option<usize> {
    isolated.first().copied()
}

pub fn place(table: &mut Table, cpu: usize) -> Option<i64> {
    match table.get("decode_cpu").and_then(Value::as_integer) {
        Some(set) => Some(set),
        None => {
            table.insert("decode_cpu".into(), Value::Integer(cpu as i64));
            None
        }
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
    }

    #[test]
    fn the_first_isolated_cpu_runs_decode_unless_the_config_names_one() {
        assert_eq!(decode_cpu(&parse_cpu_list("3-5")), Some(3));
        assert_eq!(decode_cpu(&[]), None);
        let mut t: Table = "bind = 'x'".parse().unwrap();
        assert_eq!(place(&mut t, 3), None);
        assert_eq!(t["decode_cpu"].as_integer(), Some(3));
        let mut set: Table = "decode_cpu = 7".parse().unwrap();
        assert_eq!(place(&mut set, 3), Some(7));
        assert_eq!(set["decode_cpu"].as_integer(), Some(7));
    }
}
