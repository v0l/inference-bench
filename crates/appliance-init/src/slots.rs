use std::cmp::Ordering;

pub const DIR: &str = "EFI/Linux";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub file: String,
    pub stem: String,
    pub tries_left: Option<u32>,
    pub tries_done: u32,
}

impl Entry {
    pub fn parse(file: &str) -> Option<Self> {
        let base = file.rsplit(['/', '\\']).next()?;
        let name = base.strip_suffix(".efi").or_else(|| base.strip_suffix(".EFI"))?;
        if name.is_empty() {
            return None;
        }
        let plain = Entry {
            file: base.to_string(),
            stem: name.to_string(),
            tries_left: None,
            tries_done: 0,
        };
        let Some((stem, counter)) = name.rsplit_once('+') else { return Some(plain) };
        let (left, done) = counter.split_once('-').unwrap_or((counter, "0"));
        match (left.parse::<u32>(), done.parse::<u32>()) {
            (Ok(l), Ok(d)) if !stem.is_empty() => Some(Entry {
                file: base.to_string(),
                stem: stem.to_string(),
                tries_left: Some(l),
                tries_done: d,
            }),
            _ => Some(plain),
        }
    }

    pub fn good(&self) -> bool {
        self.tries_left.is_none()
    }

    pub fn failed(&self) -> bool {
        self.tries_left == Some(0)
    }

    pub fn blessed(&self) -> String {
        format!("{}.efi", self.stem)
    }

    pub fn version(&self) -> &str {
        self.stem.rsplit_once('-').map(|(_, v)| v).unwrap_or(&self.stem)
    }
}

pub fn file_name(id: &str, version: &str, tries: Option<u32>) -> String {
    match tries {
        Some(t) => format!("{id}-{version}+{t}.efi"),
        None => format!("{id}-{version}.efi"),
    }
}

fn runs(s: &str) -> Vec<(bool, &str)> {
    let mut out = Vec::new();
    let mut start = 0;
    let b = s.as_bytes();
    for i in 1..=b.len() {
        if i == b.len() || b[i].is_ascii_digit() != b[start].is_ascii_digit() {
            out.push((b[start].is_ascii_digit(), &s[start..i]));
            start = i;
        }
    }
    out
}

pub fn compare_versions(a: &str, b: &str) -> Ordering {
    let (ra, rb) = (runs(a), runs(b));
    for (x, y) in ra.iter().zip(rb.iter()) {
        let o = match (x, y) {
            ((true, x), (true, y)) => {
                let (x, y) = (x.trim_start_matches('0'), y.trim_start_matches('0'));
                x.len().cmp(&y.len()).then_with(|| x.cmp(y))
            }
            ((_, x), (_, y)) => x.cmp(y),
        };
        if o != Ordering::Equal {
            return o;
        }
    }
    ra.len().cmp(&rb.len())
}

pub fn current(entries: &[Entry]) -> Option<&Entry> {
    entries
        .iter()
        .filter(|e| e.good())
        .max_by(|a, b| compare_versions(a.version(), b.version()).then_with(|| a.stem.cmp(&b.stem)))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub keep: Option<String>,
    pub remove: Vec<String>,
    pub write: String,
}

pub fn plan_install(existing: &[String], new_file: &str) -> Result<Plan, String> {
    let new = Entry::parse(new_file).ok_or_else(|| format!("{new_file} is not a UKI file name"))?;
    let entries: Vec<Entry> = existing.iter().filter_map(|f| Entry::parse(f)).collect();
    let others: Vec<Entry> = entries.iter().filter(|e| e.stem != new.stem).cloned().collect();
    let keep = current(&others).cloned();
    if let Some(k) = &keep
        && new.tries_left.is_some()
        && compare_versions(new.version(), k.version()) != Ordering::Greater
    {
        return Err(format!(
            "{} is not newer than the good slot {}, the boot loader would not try it",
            new.version(),
            k.file
        ));
    }
    let remove = entries
        .iter()
        .filter(|e| keep.as_ref().is_none_or(|k| k.file != e.file))
        .map(|e| e.file.clone())
        .collect();
    Ok(Plan { keep: keep.map(|k| k.file), remove, write: new.file })
}

pub fn os_release_value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.lines().find_map(|l| {
        let (k, v) = l.split_once('=')?;
        (k.trim() == key)
            .then(|| v.trim().trim_matches('"').trim_matches('\''))
            .filter(|v| !v.is_empty())
    })
}

pub fn image_identity(os_release: &str) -> Option<(String, String)> {
    let id =
        os_release_value(os_release, "IMAGE_ID").or_else(|| os_release_value(os_release, "ID"))?;
    let version = os_release_value(os_release, "IMAGE_VERSION")
        .or_else(|| os_release_value(os_release, "VERSION_ID"))?;
    Some((id.to_string(), version.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_follow_the_boot_loader_names() {
        let e = Entry::parse("inference-bench-2+1.efi").unwrap();
        assert_eq!(
            (e.stem.as_str(), e.tries_left, e.tries_done),
            ("inference-bench-2", Some(1), 0)
        );
        let e = Entry::parse("\\EFI\\Linux\\inference-bench-2+0-1.efi").unwrap();
        assert_eq!(
            (e.file.as_str(), e.tries_left, e.tries_done),
            ("inference-bench-2+0-1.efi", Some(0), 1)
        );
        assert!(e.failed());
        assert_eq!(e.blessed(), "inference-bench-2.efi");
        assert_eq!(e.version(), "2");
        let good = Entry::parse("inference-bench-1.efi").unwrap();
        assert!(good.good() && !good.failed());
        assert!(Entry::parse("x+a.efi").unwrap().good());
        assert_eq!(Entry::parse("readme.txt"), None);
    }

    #[test]
    fn versions_compare_by_number_runs() {
        assert_eq!(compare_versions("10", "9"), Ordering::Greater);
        assert_eq!(compare_versions("1.2.10", "1.2.9"), Ordering::Greater);
        assert_eq!(compare_versions("0.3.0", "0.3.0"), Ordering::Equal);
        assert_eq!(compare_versions("2", "2a"), Ordering::Less);
    }

    #[test]
    fn an_install_keeps_the_good_slot_and_drops_the_rest() {
        let existing: Vec<String> =
            ["ib-1.efi", "ib-2+0-1.efi", "ib-0.efi"].iter().map(|s| s.to_string()).collect();
        let p = plan_install(&existing, "ib-3+1.efi").unwrap();
        assert_eq!(p.keep.as_deref(), Some("ib-1.efi"));
        assert_eq!(p.remove, vec!["ib-2+0-1.efi".to_string(), "ib-0.efi".to_string()]);
        assert_eq!(p.write, "ib-3+1.efi");
    }

    #[test]
    fn a_trial_must_be_newer_than_the_good_slot() {
        let existing = vec!["ib-4.efi".to_string()];
        assert!(plan_install(&existing, "ib-3+1.efi").unwrap_err().contains("not newer"));
        assert!(plan_install(&existing, "ib-3.efi").is_ok());
        let again = plan_install(&existing, "ib-4+1.efi").unwrap();
        assert_eq!((again.keep, again.remove), (None, vec!["ib-4.efi".to_string()]));
    }

    #[test]
    fn identity_comes_from_the_image_fields_first() {
        let os = "NAME=inference-bench\nID=inference-bench\nVERSION_ID=0.3.0\nIMAGE_ID=ib\nIMAGE_VERSION=\"7\"\n";
        assert_eq!(image_identity(os), Some(("ib".into(), "7".into())));
        assert_eq!(image_identity("ID=x\nVERSION_ID=1\n"), Some(("x".into(), "1".into())));
        assert_eq!(image_identity("ID=x\n"), None);
    }
}
