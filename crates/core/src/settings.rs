use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerSettings {
    pub port: u16,
    pub api_key: String,
    pub lan: bool,
    #[serde(default)]
    pub any_model_name: bool,
    #[serde(default = "default_max_loaded")]
    pub max_loaded_models: usize,
}

fn default_max_loaded() -> usize {
    1
}

impl Default for ServerSettings {
    fn default() -> Self {
        Self { port: 1234, api_key: String::new(), lan: false, any_model_name: false, max_loaded_models: 1 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    #[serde(default)]
    pub model_folders: Vec<PathBuf>,
    #[serde(default)]
    pub server: ServerSettings,
    #[serde(default = "default_ctx", alias = "specrt_ctx")]
    pub default_ctx: usize,
    #[serde(default)]
    pub model_ctx: BTreeMap<String, usize>,
    #[serde(default = "default_seqs")]
    pub default_seqs: usize,
    #[serde(default)]
    pub model_seqs: BTreeMap<String, usize>,
    #[serde(default)]
    pub default_profile: specrt::options::Profile,
    #[serde(default)]
    pub model_engine: BTreeMap<String, specrt::options::EngineChoice>,
    #[serde(default)]
    pub model_kv_gb: BTreeMap<String, f64>,
    #[serde(default)]
    pub model_served_names: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub hf_token: String,
    #[serde(default)]
    pub github_token: String,
    #[serde(default)]
    pub spec_folders: Vec<PathBuf>,
    #[serde(default = "yes")]
    pub specs_auto_update: bool,
    #[serde(default = "default_specs_repo")]
    pub specs_repo: String,
    #[serde(default = "default_specs_branch")]
    pub specs_branch: String,
    #[serde(default)]
    pub specs_tag: String,
    #[serde(default = "default_specs_hours")]
    pub specs_update_hours: u64,
    #[serde(default)]
    pub cluster: ClusterSettings,
    #[serde(default)]
    pub model_image: BTreeMap<String, ImageDefaults>,
    #[serde(default)]
    pub library_kinds: std::collections::BTreeSet<specrt::media::ModelKind>,
    #[serde(default)]
    pub discover_kinds: std::collections::BTreeSet<specrt::media::ModelKind>,
    #[serde(default = "default_log_keep_days")]
    pub log_keep_days: usize,
}

fn default_log_keep_days() -> usize {
    crate::logging::keep_days_default()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ImageDefaults {
    pub size: String,
    pub steps: usize,
    pub guidance: f32,
    pub offload_text_encoder: bool,
}

impl ImageDefaults {
    pub fn from_info(info: &specrt::media::MediaInfo) -> Self {
        Self { size: info.default_size.clone(), steps: info.default_steps, guidance: info.default_guidance, offload_text_encoder: true }
    }
}

impl Default for ImageDefaults {
    fn default() -> Self {
        Self { size: "1024x1024".into(), steps: 4, guidance: 1.0, offload_text_encoder: true }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClusterSettings {
    pub share: bool,
    pub name: String,
    pub interface: String,
    pub paired: std::collections::BTreeSet<String>,
    pub mdns_port: u16,
    pub link_latency_ms: f64,
    pub link_bandwidth_gbs: f64,
    pub objective: specrt::placement::Objective,
    pub disabled_gpus: std::collections::BTreeSet<String>,
    pub peers_in_use: std::collections::BTreeSet<String>,
}

impl Default for ClusterSettings {
    fn default() -> Self {
        Self {
            share: false,
            name: String::new(),
            interface: String::new(),
            paired: Default::default(),
            mdns_port: 5353,
            link_latency_ms: 0.3,
            link_bandwidth_gbs: 1.1,
            objective: specrt::placement::Objective::Latency,
            disabled_gpus: Default::default(),
            peers_in_use: Default::default(),
        }
    }
}

impl ClusterSettings {
    pub fn interface(&self) -> Option<&str> {
        Some(self.interface.trim()).filter(|i| !i.is_empty())
    }

    pub fn own_name(&self) -> String {
        Some(self.name.trim()).filter(|n| !n.is_empty()).map_or_else(specrt::hardware::host_name, str::to_string)
    }

    pub fn network_link(&self) -> specrt::placement::LinkConfig {
        specrt::placement::LinkConfig { latency_ms: self.link_latency_ms, bandwidth_gbs: self.link_bandwidth_gbs }
    }
}

fn yes() -> bool {
    true
}

fn default_specs_repo() -> String {
    crate::specs::DEFAULT_REPO.into()
}

fn default_specs_branch() -> String {
    crate::specs::DEFAULT_BRANCH.into()
}

fn default_specs_hours() -> u64 {
    crate::specs::DEFAULT_HOURS
}

fn default_ctx() -> usize {
    8192
}

fn default_seqs() -> usize {
    specrt::options::DEFAULT_MAX_NUM_SEQS
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model_folders: Vec::new(),
            server: ServerSettings::default(),
            default_ctx: default_ctx(),
            model_ctx: BTreeMap::new(),
            default_seqs: default_seqs(),
            model_seqs: BTreeMap::new(),
            default_profile: specrt::options::Profile::default(),
            model_engine: BTreeMap::new(),
            model_kv_gb: BTreeMap::new(),
            model_served_names: BTreeMap::new(),
            hf_token: String::new(),
            github_token: String::new(),
            spec_folders: Vec::new(),
            specs_auto_update: true,
            specs_repo: default_specs_repo(),
            specs_branch: default_specs_branch(),
            specs_tag: String::new(),
            specs_update_hours: default_specs_hours(),
            cluster: ClusterSettings::default(),
            model_image: BTreeMap::new(),
            library_kinds: Default::default(),
            discover_kinds: Default::default(),
            log_keep_days: default_log_keep_days(),
        }
    }
}

impl Settings {
    pub fn path(dir: &Path) -> PathBuf {
        dir.join("settings.json")
    }

    pub fn load(dir: &Path) -> Self {
        let Ok(text) = std::fs::read_to_string(Self::path(dir)) else { return Self::default() };
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Self {
        serde_json::from_str::<Self>(text).unwrap_or_default()
    }

    pub fn ctx_for(&self, model: &str) -> usize {
        self.model_ctx.get(model).copied().unwrap_or(self.default_ctx)
    }

    pub fn seqs_for(&self, model: &str) -> usize {
        self.model_seqs.get(model).copied().unwrap_or(self.default_seqs).max(1)
    }

    pub fn engine_for(&self, model: &str) -> specrt::options::EngineChoice {
        self.model_engine.get(model).cloned().unwrap_or_else(|| specrt::options::EngineChoice { profile: self.default_profile, overrides: Default::default(), solved: None })
    }

    pub fn kv_gb_for(&self, model: &str) -> Option<f64> {
        self.model_kv_gb.get(model).copied().filter(|g| *g > 0.0)
    }

    pub fn served_names_for(&self, model: &str) -> Vec<String> {
        self.model_served_names.get(model).cloned().unwrap_or_default()
    }

    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let path = Self::path(dir);
        std::fs::write(&path, serde_json::to_string_pretty(self)?)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(())
    }

    pub fn specs(&self) -> crate::specs::SpecsConfig {
        crate::specs::SpecsConfig {
            auto_update: self.specs_auto_update,
            repo: self.specs_repo.clone(),
            branch: self.specs_branch.clone(),
            tag: self.specs_tag.clone(),
            update_hours: self.specs_update_hours,
            token: self.github_token.clone(),
            ..crate::specs::SpecsConfig::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ib-settings-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn settings_round_trip_and_keys_are_private() {
        let dir = temp("a");
        let s = Settings { hf_token: "hf_secret".into(), ..Settings::default() };
        s.save(&dir).unwrap();
        assert_eq!(Settings::load(&dir), s);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(Settings::path(&dir)).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }

    #[test]
    fn a_missing_or_broken_file_gives_defaults() {
        let dir = temp("b");
        assert_eq!(Settings::load(&dir), Settings::default());
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(Settings::path(&dir), "{nope").unwrap();
        assert_eq!(Settings::load(&dir), Settings::default());
    }

    #[test]
    fn an_old_settings_file_with_tree_view_still_loads() {
        let s = Settings::parse(r#"{"tree_view": true, "default_ctx": 4096}"#);
        assert_eq!(s.default_ctx, 4096);
    }

    #[test]
    fn an_old_settings_file_with_a_global_context_and_bandwidth_still_loads() {
        let old = r#"{
            "endpoints": [{"label": "vllm", "backend": "vllm", "url": "http://127.0.0.1:8000", "api_key": "k"}],
            "model_folders": ["/models"],
            "server": {"port": 9000, "api_key": "", "lan": true},
            "specrt_worker": "/opt/inference-bench-specrt",
            "python": "/usr/bin/python3",
            "specrt_ctx": 4096,
            "gpu_bandwidth_gbs": 1792,
            "placement": {"context": 2048, "devices": [], "stages": []},
            "hf_token": "hf_x"
        }"#;
        let s = Settings::parse(old);
        assert_eq!((s.default_ctx, s.server.port, s.hf_token.as_str()), (4096, 9000, "hf_x"));
        assert_eq!(s.model_folders, vec![PathBuf::from("/models")]);
        assert_eq!(s.ctx_for("anything"), 4096);
        let specs = s.specs();
        assert!(specs.auto_update);
        assert_eq!((specs.repo.as_str(), specs.branch.as_str(), specs.update_hours), ("v0l/inference-bench", "master", 24));
        assert!(s.spec_folders.is_empty());
        let saved = serde_json::to_string(&s).unwrap();
        assert!(!saved.contains("specrt_ctx") && !saved.contains("gpu_bandwidth") && !saved.contains("endpoints"));
    }

    #[test]
    fn a_remembered_context_wins_over_the_default() {
        let mut s = Settings::default();
        s.model_ctx.insert("Qwen3-0.6B".into(), 32768);
        assert_eq!((s.ctx_for("Qwen3-0.6B"), s.ctx_for("other")), (32768, 8192));
        let dir = temp("c");
        s.save(&dir).unwrap();
        assert_eq!(Settings::load(&dir).ctx_for("Qwen3-0.6B"), 32768);
    }

    #[test]
    fn sharing_is_off_by_default_and_an_old_file_keeps_it_off() {
        assert!(!Settings::default().cluster.share);
        let s = Settings::parse(r#"{"default_ctx": 4096}"#);
        assert!(!s.cluster.share);
        assert_eq!(s.cluster.interface(), None);
        let on = Settings::parse(r#"{"cluster": {"share": true, "interface": "eth0"}}"#);
        assert!(on.cluster.share);
        assert_eq!((on.cluster.interface(), on.cluster.mdns_port), (Some("eth0"), 5353));
    }

    #[test]
    fn spec_update_settings_round_trip() {
        let s = Settings::parse(r#"{"specs_auto_update": false, "specs_tag": "v0.2.0", "specs_update_hours": 0, "spec_folders": ["/mine"]}"#);
        let c = s.specs();
        assert!(!c.auto_update);
        assert_eq!(c.source(), "v0l/inference-bench@v0.2.0");
        assert_eq!(c.interval(), None);
        assert_eq!(s.spec_folders, vec![PathBuf::from("/mine")]);
    }
}
