use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::efivar;
use crate::slots::Entry;

pub fn required_models(config: &toml::Table) -> Vec<String> {
    if config.get("lazy_load").and_then(toml::Value::as_bool) == Some(true) {
        return Vec::new();
    }
    config
        .get("models")
        .and_then(toml::Value::as_array)
        .into_iter()
        .flatten()
        .filter(|m| m.get("preload").and_then(toml::Value::as_bool) == Some(true))
        .filter_map(|m| m.get("id").and_then(toml::Value::as_str).map(String::from))
        .collect()
}

pub fn healthy(body: &str, required: &[String]) -> bool {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(body) else { return false };
    let loaded: Vec<&str> =
        v["loaded_models"].as_array().into_iter().flatten().filter_map(|m| m.as_str()).collect();
    v["status"] == "ok" && required.iter().all(|r| loaded.contains(&r.as_str()))
}

#[derive(Debug, Clone, PartialEq)]
pub struct Trial {
    pub loader_path: String,
    pub entry: Entry,
}

pub fn current_in(efivars: &Path) -> Option<Trial> {
    let loader_path = efivar::read_in(efivars, "LoaderBootCountPath")?;
    let entry = Entry::parse(&loader_path)?;
    entry.tries_left.is_some().then_some(Trial { loader_path, entry })
}

pub fn bless(esp: &Path, trial: &Trial) -> io::Result<PathBuf> {
    let from = esp.join(efivar::esp_relative(&trial.loader_path));
    let dir = from
        .parent()
        .ok_or_else(|| io::Error::other("the boot entry has no folder"))?
        .to_path_buf();
    let to = dir.join(trial.entry.blessed());
    std::fs::rename(&from, &to)?;
    std::fs::File::open(&dir)?.sync_all()?;
    Ok(to)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Verdict {
    Good,
    Failed,
}

pub fn watch(
    addr: SocketAddr,
    path: &str,
    required: &[String],
    deadline: Duration,
    live: impl Fn() -> bool,
) -> Verdict {
    let until = Instant::now() + deadline;
    while Instant::now() < until && live() {
        if let Some((200, body)) = crate::supervise::get(addr, path)
            && healthy(&body, required)
        {
            return Verdict::Good;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    Verdict::Failed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preloaded_models_are_required_unless_loading_is_lazy() {
        let t: toml::Table =
            "[[models]]\nid = 'a'\npreload = true\n[[models]]\nid = 'b'\n".parse().unwrap();
        assert_eq!(required_models(&t), vec!["a".to_string()]);
        let lazy: toml::Table =
            "lazy_load = true\n[[models]]\nid = 'a'\npreload = true\n".parse().unwrap();
        assert!(required_models(&lazy).is_empty());
    }

    #[test]
    fn health_is_good_only_with_every_required_model_loaded() {
        let req = vec!["tiny-whisper".to_string()];
        assert!(healthy(r#"{"status":"ok","loaded_models":["tiny-whisper"]}"#, &req));
        assert!(!healthy(r#"{"status":"loading","loaded_models":[]}"#, &req));
        assert!(!healthy(r#"{"status":"ok","loaded_models":[]}"#, &req));
        assert!(healthy(r#"{"status":"ok","loaded_models":[]}"#, &[]));
        assert!(!healthy("not json", &[]));
    }

    fn encode(text: &str) -> Vec<u8> {
        let mut raw = 7u32.to_le_bytes().to_vec();
        for u in text.encode_utf16().chain([0]) {
            raw.extend(u.to_le_bytes());
        }
        raw
    }

    #[test]
    fn a_counted_entry_is_a_trial_and_blessing_drops_its_counter() {
        let root = std::env::temp_dir().join(format!("ib-trial-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let vars = root.join("efivars");
        let esp = root.join("esp");
        std::fs::create_dir_all(&vars).unwrap();
        std::fs::create_dir_all(esp.join("EFI/Linux")).unwrap();
        assert_eq!(current_in(&vars), None);
        std::fs::write(
            efivar::path(&vars, "LoaderBootCountPath"),
            encode("\\EFI\\Linux\\ib-2+0-1.efi"),
        )
        .unwrap();
        std::fs::write(esp.join("EFI/Linux/ib-2+0-1.efi"), b"uki").unwrap();
        let trial = current_in(&vars).unwrap();
        assert_eq!(trial.entry.stem, "ib-2");
        let to = bless(&esp, &trial).unwrap();
        let listed: Vec<String> = std::fs::read_dir(esp.join("EFI/Linux"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(to.file_name().unwrap(), "ib-2.efi");
        assert_eq!(listed, vec!["ib-2.efi".to_string()]);
    }

    #[test]
    fn a_server_that_never_turns_healthy_fails_at_the_deadline() {
        let addr: SocketAddr = "127.0.0.1:1".parse().unwrap();
        let started = Instant::now();
        assert_eq!(
            watch(addr, "/health", &[], Duration::from_millis(500), || true),
            Verdict::Failed
        );
        assert!(started.elapsed() >= Duration::from_millis(500));
    }
}
