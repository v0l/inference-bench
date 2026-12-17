use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Seen {
    pub count: usize,
    pub first: String,
    pub summarised: usize,
}

fn table() -> &'static Mutex<BTreeMap<String, Seen>> {
    static SEEN: OnceLock<Mutex<BTreeMap<String, Seen>>> = OnceLock::new();
    SEEN.get_or_init(Default::default)
}

pub fn first(key: &str, example: &str) -> bool {
    let mut t = table().lock().unwrap();
    let s = t.entry(key.to_string()).or_default();
    s.count += 1;
    if s.count == 1 {
        s.first = example.to_string();
    }
    s.count == 1
}

pub fn count(key: &str) -> usize {
    table().lock().unwrap().get(key).map_or(0, |s| s.count)
}

pub fn summarise() {
    let mut t = table().lock().unwrap();
    for (key, s) in t.iter_mut().filter(|(_, s)| s.count > 1 && s.count > s.summarised) {
        tracing::info!(note = %key, count = s.count, first = %s.first, "repeated note, logged once above");
        s.summarised = s.count;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_note_is_first_once_and_counted_every_time() {
        assert!(first("notes-test", "a.toml"));
        assert!(!first("notes-test", "b.toml"));
        assert!(!first("notes-test", "c.toml"));
        assert_eq!(count("notes-test"), 3);
        assert_eq!(table().lock().unwrap()["notes-test"].first, "a.toml");
        summarise();
        assert_eq!(table().lock().unwrap()["notes-test"].summarised, 3);
    }
}
