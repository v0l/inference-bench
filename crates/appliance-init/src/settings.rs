use std::path::PathBuf;

use serde::{Deserialize, Serialize};

pub const SETTINGS_PATH: &str = "/etc/inference-bench/appliance.toml";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    pub modules: Vec<PathBuf>,
    pub server: PathBuf,
    pub server_args: Vec<String>,
    pub server_config: PathBuf,
    pub run_config: PathBuf,
    pub home: PathBuf,
    pub hostname: String,
    pub data: Option<DataDisk>,
    pub restart_min_secs: u64,
    pub restart_max_secs: u64,
    pub healthy_after_secs: u64,
    pub stop_grace_secs: u64,
    pub link_wait_secs: u64,
    pub dhcp_secs: u64,
    pub config_pins: Vec<String>,
    pub config_fetch_secs: u64,
    pub fetched_config: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct DataDisk {
    pub device: PathBuf,
    pub fstype: String,
    pub mount: PathBuf,
    pub config: PathBuf,
    pub wait_secs: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            modules: Vec::new(),
            server: "/usr/bin/inference-bench-server".into(),
            server_args: Vec::new(),
            server_config: "/etc/inference-bench/server.toml".into(),
            run_config: "/run/inference-bench/server.toml".into(),
            home: "/var/lib/inference-bench".into(),
            hostname: "inference-bench".into(),
            data: None,
            restart_min_secs: 1,
            restart_max_secs: 30,
            healthy_after_secs: 60,
            stop_grace_secs: 10,
            link_wait_secs: 5,
            dhcp_secs: 30,
            config_pins: Vec::new(),
            config_fetch_secs: 60,
            fetched_config: "/run/inference-bench/boot-server.toml".into(),
        }
    }
}

impl Default for DataDisk {
    fn default() -> Self {
        Self {
            device: "/dev/vda".into(),
            fstype: "ext4".into(),
            mount: "/var/lib/inference-bench".into(),
            config: "server.toml".into(),
            wait_secs: 3,
        }
    }
}

impl Settings {
    pub fn parse(text: &str) -> Result<Self, String> {
        toml::from_str(text).map_err(|e| e.to_string())
    }

    pub fn data_config(&self) -> Option<PathBuf> {
        self.data.as_ref().map(|d| d.mount.join(&d.config))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_file_gives_the_defaults_and_unknown_keys_are_refused() {
        assert_eq!(Settings::parse("").unwrap(), Settings::default());
        assert!(Settings::parse("modul = []").is_err());
    }

    #[test]
    fn the_data_disk_config_sits_under_its_mount() {
        let s =
            Settings::parse("modules = ['/lib/modules/a.ko.xz']\n[data]\ndevice = '/dev/vdb'\n")
                .unwrap();
        assert_eq!(s.modules, vec![PathBuf::from("/lib/modules/a.ko.xz")]);
        assert_eq!(s.data_config(), Some(PathBuf::from("/var/lib/inference-bench/server.toml")));
        assert_eq!(s.data.unwrap().device, PathBuf::from("/dev/vdb"));
    }
}
