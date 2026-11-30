use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use inference_bench_appliance_init::settings::Settings;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub kernel: Kernel,
    pub init: Init,
    #[serde(default)]
    pub files: Vec<FileEntry>,
    pub output: Output,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Kernel {
    #[serde(default = "host")]
    pub image: String,
    #[serde(default = "host")]
    pub release: String,
    #[serde(default)]
    pub modules_dir: Option<String>,
    #[serde(default)]
    pub modules: Vec<String>,
    #[serde(default)]
    pub extra_modules: Vec<String>,
    #[serde(default)]
    pub cmdline: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Init {
    pub path: String,
    #[serde(default)]
    pub settings: Settings,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileEntry {
    pub src: String,
    pub dest: String,
    #[serde(default)]
    pub mode: Option<u32>,
    #[serde(default = "yes")]
    pub libs: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub initramfs: String,
    #[serde(default)]
    pub uki: Option<String>,
    #[serde(default = "default_stub")]
    pub stub: String,
    #[serde(default = "default_level")]
    pub zstd_level: i32,
    #[serde(default)]
    pub os_release: Option<String>,
}

fn host() -> String {
    "host".into()
}

fn yes() -> bool {
    true
}

fn default_stub() -> String {
    "/usr/lib/systemd/boot/efi/linuxx64.efi.stub".into()
}

fn default_level() -> i32 {
    19
}

pub fn substitute(text: &str, vars: &BTreeMap<String, String>) -> Result<String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("{{") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find("}}") else { bail!("unclosed {{{{ in the manifest") };
        let key = after[..end].trim();
        let Some(v) = vars.get(key) else {
            bail!("the manifest uses {{{{{key}}}}} but no --var {key}=... was given")
        };
        out.push_str(v);
        rest = &after[end + 2..];
    }
    out.push_str(rest);
    Ok(out)
}

impl Manifest {
    pub fn parse(text: &str, vars: &BTreeMap<String, String>) -> Result<Self> {
        let text = substitute(text, vars)?;
        toml::from_str(&text).context("manifest")
    }

    pub fn load(path: &Path, vars: &BTreeMap<String, String>) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
        Self::parse(&text, vars).with_context(|| path.display().to_string())
    }
}

pub fn relative_to(base: &Path, p: &str) -> PathBuf {
    let p = Path::new(p);
    if p.is_absolute() { p.to_path_buf() } else { base.join(p) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vars_are_filled_and_a_missing_one_is_named() {
        let vars = BTreeMap::from([("target".to_string(), "/t".to_string())]);
        assert_eq!(
            substitute("{{target}}/release/x and {{ target }}", &vars).unwrap(),
            "/t/release/x and /t"
        );
        assert!(substitute("{{nope}}", &vars).unwrap_err().to_string().contains("--var nope="));
    }

    #[test]
    fn a_manifest_reads_with_defaults() {
        let m = Manifest::parse(
            "[kernel]\nmodules = ['virtio_net']\ncmdline = 'console=ttyS0'\n[init]\npath = 'init'\n[init.settings]\nrestart_max_secs = 5\n[[files]]\nsrc = 'a'\ndest = '/usr/bin/a'\n[output]\ninitramfs = 'out/i.zst'\nuki = 'out/a.efi'\n",
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(m.kernel.image, "host");
        assert_eq!(m.init.settings.restart_max_secs, 5);
        assert_eq!(m.init.settings.server, Settings::default().server);
        assert!(m.files[0].libs);
        assert_eq!(m.output.zstd_level, 19);
        assert!(
            Manifest::parse(
                "[kernel]\n[init]\npath='i'\n[output]\ninitramfs='x'\nbogus=1\n",
                &BTreeMap::new()
            )
            .is_err()
        );
    }
}
