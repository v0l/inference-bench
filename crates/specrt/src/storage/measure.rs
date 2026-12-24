use super::tier::{DiskProfile, MachineProfile};
use anyhow::{Result, bail};
use std::path::{Path, PathBuf};

pub struct NamedPath {
    pub name: String,
    pub dir: PathBuf,
}

impl NamedPath {
    pub fn parse(text: &str) -> Result<Self> {
        match text.split_once('=') {
            Some((name, dir)) if !name.is_empty() && !dir.is_empty() => Ok(NamedPath { name: name.to_string(), dir: PathBuf::from(dir) }),
            _ => bail!("--path wants name=directory, got {text:?}"),
        }
    }
}

pub struct DiskReading {
    pub file: PathBuf,
    pub gbs: f64,
    pub latency_ms: f64,
}

pub fn measure_disks(paths: &[NamedPath], nvme_tier: Option<&str>, probe: &dyn Fn(&Path) -> Result<DiskReading>, free: &dyn Fn(&Path) -> u64) -> Result<MachineProfile> {
    if let Some(name) = nvme_tier
        && !paths.iter().any(|p| p.name == name)
    {
        bail!("--nvme-tier {name} names no --path");
    }
    let mut profile = MachineProfile::default();
    for p in paths {
        let r = probe(&p.dir)?;
        profile.disks.push(DiskProfile {
            name: p.name.clone(),
            path: p.dir.display().to_string(),
            file: r.file.display().to_string(),
            read_gbs: r.gbs,
            latency_ms: r.latency_ms,
            free_bytes: free(&p.dir),
        });
        if nvme_tier == Some(p.name.as_str()) {
            profile.nvme_read_gbs = Some(r.gbs);
            profile.nvme_latency_ms = Some(r.latency_ms);
            profile.nvme_path = Some(p.dir.display().to_string());
        }
    }
    Ok(profile)
}

pub fn largest_file(dir: &Path, depth: usize) -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    let mut stack = vec![(dir.to_path_buf(), 0usize)];
    while let Some((d, level)) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else { continue };
        for e in entries.flatten() {
            let Ok(meta) = std::fs::metadata(e.path()) else { continue };
            if meta.is_dir() && level < depth {
                stack.push((e.path(), level + 1));
            } else if meta.is_file() && best.as_ref().is_none_or(|(len, _)| meta.len() > *len) {
                best = Some((meta.len(), e.path()));
            }
        }
    }
    best.map(|(_, p)| p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake(dir: &Path) -> Result<DiskReading> {
        let gbs = if dir.starts_with("/fast") { 12.0 } else { 0.4 };
        Ok(DiskReading { file: dir.join("blob"), gbs, latency_ms: 2.0 })
    }

    #[test]
    fn named_paths_are_measured_and_only_the_named_one_is_the_nvme_tier() {
        let paths = vec![NamedPath::parse("nvme=/fast/models").unwrap(), NamedPath::parse("core=/slow/hub").unwrap()];
        let p = measure_disks(&paths, Some("nvme"), &fake, &|d| if d.starts_with("/fast") { 600 } else { 2300 }).unwrap();
        assert_eq!(p.nvme_read_gbs, Some(12.0));
        assert_eq!(p.nvme_path.as_deref(), Some("/fast/models"));
        assert_eq!(p.disks.len(), 2);
        let core = p.disks.iter().find(|d| d.name == "core").unwrap();
        assert_eq!((core.read_gbs, core.free_bytes), (0.4, 2300));
        assert_eq!(p.nvme_free(), Some(600));
    }

    #[test]
    fn a_path_without_a_name_or_an_unknown_nvme_tier_is_refused() {
        assert!(NamedPath::parse("/just/a/dir").is_err());
        assert!(measure_disks(&[], Some("nvme"), &fake, &|_| 0).is_err());
    }

    #[test]
    fn no_nvme_tier_named_leaves_the_tier_unmeasured() {
        let p = measure_disks(&[NamedPath::parse("core=/slow/hub").unwrap()], None, &fake, &|_| 1).unwrap();
        assert_eq!((p.nvme_read_gbs, p.nvme_path), (None, None));
    }

    #[test]
    fn the_largest_file_of_a_folder_is_the_one_read() {
        let dir = std::env::temp_dir().join(format!("measure-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("small"), vec![0u8; 10]).unwrap();
        std::fs::write(dir.join("sub").join("big"), vec![0u8; 100]).unwrap();
        assert_eq!(largest_file(&dir, 2).unwrap(), dir.join("sub").join("big"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
