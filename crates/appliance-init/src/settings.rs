use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};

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
    pub slots: Option<Slots>,
    pub restart_min_secs: u64,
    pub restart_max_secs: u64,
    pub healthy_after_secs: u64,
    pub stop_grace_secs: u64,
    pub link_wait_secs: u64,
    pub dhcp_secs: u64,
    pub config_pins: Vec<String>,
    pub config_fetch_secs: u64,
    pub fetched_config: PathBuf,
    pub kernels: Option<PathBuf>,
    pub rdma: Option<Rdma>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Rdma {
    pub soft_roce: Vec<String>,
    pub addresses: Vec<String>,
    pub wait_secs: u64,
    pub memlock_bytes: Option<u64>,
}

impl Default for Rdma {
    fn default() -> Self {
        Self { soft_roce: Vec::new(), addresses: Vec::new(), wait_secs: 5, memlock_bytes: None }
    }
}

impl Rdma {
    pub fn soft_roce_links(&self) -> Vec<(String, String)> {
        self.soft_roce.iter().enumerate().map(|(i, n)| (format!("rxe{i}"), n.clone())).collect()
    }

    pub fn parsed_addresses(
        &self,
        extra: &[String],
    ) -> Result<Vec<(String, Ipv4Addr, Ipv4Addr)>, String> {
        self.addresses.iter().chain(extra).map(|a| parse_address(a)).collect()
    }
}

pub fn parse_address(a: &str) -> Result<(String, Ipv4Addr, Ipv4Addr), String> {
    let bad = || format!("rdma address {a:?} is not <device>=<ipv4>/<prefix>");
    let (dev, cidr) = a.split_once('=').ok_or_else(bad)?;
    let (ip, prefix) = cidr.split_once('/').ok_or_else(bad)?;
    let ip: Ipv4Addr = ip.parse().map_err(|_| bad())?;
    let prefix: u32 = prefix.parse().ok().filter(|p| *p <= 32).ok_or_else(bad)?;
    let mask = if prefix == 0 { 0 } else { u32::MAX << (32 - prefix) };
    Ok((dev.to_string(), ip, Ipv4Addr::from(mask)))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct DataDisk {
    pub label: Option<String>,
    pub device: Option<PathBuf>,
    pub fstype: String,
    pub mount: PathBuf,
    pub config: PathBuf,
    pub wait_secs: u64,
    pub e2fsck: PathBuf,
    pub layout: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Slots {
    pub esp_label: Option<String>,
    pub esp_mount: PathBuf,
    pub health_path: String,
    pub trial_secs: u64,
    pub reboot_on_failure: bool,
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
            slots: None,
            restart_min_secs: 1,
            restart_max_secs: 30,
            healthy_after_secs: 60,
            stop_grace_secs: 10,
            link_wait_secs: 5,
            dhcp_secs: 30,
            config_pins: Vec::new(),
            config_fetch_secs: 60,
            fetched_config: "/run/inference-bench/boot-server.toml".into(),
            kernels: None,
            rdma: None,
        }
    }
}

impl Default for DataDisk {
    fn default() -> Self {
        Self {
            label: Some("ib-data".into()),
            device: None,
            fstype: "auto".into(),
            mount: "/var/lib/inference-bench".into(),
            config: "server.toml".into(),
            wait_secs: 3,
            e2fsck: "/usr/sbin/e2fsck".into(),
            layout: true,
        }
    }
}

impl Default for Slots {
    fn default() -> Self {
        Self {
            esp_label: None,
            esp_mount: "/run/inference-bench/esp".into(),
            health_path: "/health".into(),
            trial_secs: 600,
            reboot_on_failure: true,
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

pub struct DataPaths {
    pub models: PathBuf,
    pub specs: PathBuf,
    pub sessions: PathBuf,
    pub duplex: PathBuf,
    pub jit_cache: PathBuf,
}

impl DataPaths {
    pub fn under(root: &Path) -> Self {
        Self {
            models: root.join("models"),
            specs: root.to_path_buf(),
            sessions: root.join("sessions"),
            duplex: root.join("duplex"),
            jit_cache: root.join(".cache/specrt"),
        }
    }

    pub fn dirs(&self) -> Vec<&Path> {
        vec![&self.models, &self.sessions, &self.duplex, &self.jit_cache]
    }

    pub fn layer(&self) -> toml::Table {
        let s = |p: &Path| toml::Value::String(p.display().to_string());
        let mut specs = toml::Table::new();
        specs.insert("data_dir".into(), s(&self.specs));
        let mut sessions = toml::Table::new();
        sessions.insert("dir".into(), s(&self.sessions));
        let mut duplex = toml::Table::new();
        duplex.insert("snapshot_dir".into(), s(&self.duplex));
        let mut t = toml::Table::new();
        t.insert("models_dir".into(), s(&self.models));
        t.insert("specs".into(), toml::Value::Table(specs));
        t.insert("sessions".into(), toml::Value::Table(sessions));
        t.insert("duplex".into(), toml::Value::Table(duplex));
        t
    }

    pub fn place_jit_cache(&self, config: &mut toml::Table) {
        if let Some(toml::Value::Table(runtime)) = config.get_mut("runtime")
            && !runtime.contains_key("cache_dir")
        {
            runtime.insert(
                "cache_dir".into(),
                toml::Value::String(self.jit_cache.display().to_string()),
            );
        }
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
    fn the_data_disk_is_found_by_label_unless_a_device_is_named() {
        let s = Settings::parse("modules = ['/lib/modules/a.ko.xz']\n[data]\n").unwrap();
        assert_eq!(s.modules, vec![PathBuf::from("/lib/modules/a.ko.xz")]);
        assert_eq!(s.data_config(), Some(PathBuf::from("/var/lib/inference-bench/server.toml")));
        let d = s.data.unwrap();
        assert_eq!(
            (d.label.as_deref(), d.device, d.fstype.as_str()),
            (Some("ib-data"), None, "auto")
        );
        let s = Settings::parse("[data]\ndevice = '/dev/vdb'\nfstype = 'xfs'\n").unwrap();
        assert_eq!(s.data.unwrap().device, Some(PathBuf::from("/dev/vdb")));
    }

    #[test]
    fn slots_default_to_a_ten_minute_trial_on_health() {
        let s = Settings::parse("[slots]\ntrial_secs = 30\n").unwrap().slots.unwrap();
        assert_eq!(
            (s.trial_secs, s.health_path.as_str(), s.reboot_on_failure),
            (30, "/health", true)
        );
    }

    #[test]
    fn rdma_names_soft_roce_links_and_reads_static_addresses() {
        let r = Settings::parse(
            "[rdma]\nsoft_roce = ['eth0', 'eth1']\naddresses = ['eth1=10.100.60.2/24']\n",
        )
        .unwrap()
        .rdma
        .unwrap();
        assert_eq!(
            r.soft_roce_links(),
            vec![("rxe0".into(), "eth0".into()), ("rxe1".into(), "eth1".into())]
        );
        assert_eq!(
            r.parsed_addresses(&["eth0=10.100.60.1/24".into()]).unwrap(),
            vec![
                ("eth1".into(), Ipv4Addr::new(10, 100, 60, 2), Ipv4Addr::new(255, 255, 255, 0)),
                ("eth0".into(), Ipv4Addr::new(10, 100, 60, 1), Ipv4Addr::new(255, 255, 255, 0))
            ]
        );
        assert_eq!((r.wait_secs, r.memlock_bytes), (5, None));
        let bad = Rdma { addresses: vec!["eth1=10.0.0.1".into()], ..Rdma::default() };
        assert!(bad.parsed_addresses(&[]).unwrap_err().contains("eth1=10.0.0.1"));
        assert!(parse_address("eth1=10.0.0.1/33").is_err());
        assert_eq!(parse_address("e=1.2.3.4/0").unwrap().2, Ipv4Addr::UNSPECIFIED);
    }

    #[test]
    fn the_data_layer_points_every_store_under_the_mount() {
        let t = DataPaths::under(Path::new("/var/lib/inference-bench")).layer();
        assert_eq!(t["models_dir"].as_str(), Some("/var/lib/inference-bench/models"));
        assert_eq!(t["specs"]["data_dir"].as_str(), Some("/var/lib/inference-bench"));
        assert_eq!(t["sessions"]["dir"].as_str(), Some("/var/lib/inference-bench/sessions"));
        assert_eq!(t["duplex"]["snapshot_dir"].as_str(), Some("/var/lib/inference-bench/duplex"));
        assert!(!t.contains_key("runtime"));
    }

    #[test]
    fn the_jit_cache_joins_a_runtime_table_without_creating_one() {
        let paths = DataPaths::under(Path::new("/data"));
        let mut plain: toml::Table = "bind = 'x'".parse().unwrap();
        paths.place_jit_cache(&mut plain);
        assert!(!plain.contains_key("runtime"));
        let mut tuned: toml::Table = "[runtime]\ngraphs = false".parse().unwrap();
        paths.place_jit_cache(&mut tuned);
        assert_eq!(tuned["runtime"]["cache_dir"].as_str(), Some("/data/.cache/specrt"));
        let mut own: toml::Table = "[runtime]\ncache_dir = '/elsewhere'".parse().unwrap();
        paths.place_jit_cache(&mut own);
        assert_eq!(own["runtime"]["cache_dir"].as_str(), Some("/elsewhere"));
    }
}
