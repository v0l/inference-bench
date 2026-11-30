use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use inference_bench_appliance_init::gpt::{self, ESP_TYPE, Guid, Partition};
use inference_bench_appliance_init::slots::{self, DIR, Entry, Plan};

const SECTOR: u64 = 512;
const START: u64 = 2048;
pub const LOADER: &str = "EFI/BOOT/BOOTX64.EFI";
pub const LOADER_CONF: &str = "loader/loader.conf";

pub struct Slice<D> {
    disk: D,
    start: u64,
    len: u64,
    at: u64,
}

impl<D: Seek> Slice<D> {
    pub fn new(mut disk: D, start: u64, len: u64) -> io::Result<Self> {
        disk.seek(SeekFrom::Start(start))?;
        Ok(Self { disk, start, len, at: 0 })
    }
}

impl<D: Read + Seek> Read for Slice<D> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = buf.len().min(self.len.saturating_sub(self.at) as usize);
        let got = self.disk.read(&mut buf[..n])?;
        self.at += got as u64;
        Ok(got)
    }
}

impl<D: Write + Seek> Write for Slice<D> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = buf.len().min(self.len.saturating_sub(self.at) as usize);
        if n == 0 && !buf.is_empty() {
            return Err(io::Error::new(io::ErrorKind::WriteZero, "past the end of the partition"));
        }
        let put = self.disk.write(&buf[..n])?;
        self.at += put as u64;
        Ok(put)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.disk.flush()
    }
}

impl<D: Seek> Seek for Slice<D> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let to = match pos {
            SeekFrom::Start(o) => o as i64,
            SeekFrom::Current(o) => self.at as i64 + o,
            SeekFrom::End(o) => self.len as i64 + o,
        };
        if to < 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "seek before the partition"));
        }
        self.at = to as u64;
        self.disk.seek(SeekFrom::Start(self.start + self.at))?;
        Ok(self.at)
    }
}

type Fs = fatfs::FileSystem<Slice<File>>;

#[derive(Debug)]
struct Clock;

pub fn civil(unix_secs: u64) -> (u16, u16, u16, u16, u16, u16) {
    let days = (unix_secs / 86400) as i64;
    let rem = unix_secs % 86400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (
        year as u16,
        month as u16,
        day as u16,
        (rem / 3600) as u16,
        (rem / 60 % 60) as u16,
        (rem % 60) as u16,
    )
}

fn now() -> fatfs::DateTime {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (year, month, day, hour, min, sec) = civil(secs.max(315_532_800));
    fatfs::DateTime {
        date: fatfs::Date { year, month, day },
        time: fatfs::Time { hour, min, sec, millis: 0 },
    }
}

impl fatfs::TimeProvider for Clock {
    fn get_current_date(&self) -> fatfs::Date {
        now().date
    }

    fn get_current_date_time(&self) -> fatfs::DateTime {
        now()
    }
}

static CLOCK: Clock = Clock;

fn esp_partition(disk: &mut File) -> Result<Partition> {
    let parts = gpt::read(disk, SECTOR)?;
    parts.into_iter().find(|p| p.kind == ESP_TYPE).context("the disk has no EFI system partition")
}

fn open_fs(path: &Path) -> Result<Fs> {
    let mut disk = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .with_context(|| path.display().to_string())?;
    let p = esp_partition(&mut disk)?;
    let slice = Slice::new(disk, p.offset(SECTOR), p.len(SECTOR))?;
    Ok(fatfs::FileSystem::new(slice, fatfs::FsOptions::new().time_provider(&CLOCK))?)
}

pub fn create(path: &Path, size_mb: u64, label: &str) -> Result<Guid> {
    let total = size_mb * (1 << 20) / SECTOR;
    if total < 64 * (1 << 20) / SECTOR {
        bail!("a boot disk needs at least 64 MB");
    }
    let mut disk =
        OpenOptions::new().read(true).write(true).create(true).truncate(true).open(path)?;
    disk.set_len(total * SECTOR)?;
    let unique = Guid::random()?;
    let esp = Partition {
        number: 1,
        kind: ESP_TYPE,
        unique,
        first: START,
        last: gpt::last_usable(total, SECTOR),
        name: "EFI system partition".into(),
    };
    gpt::write(&mut disk, total, SECTOR, Guid::random()?, std::slice::from_ref(&esp))?;
    let mut name = [b' '; 11];
    for (d, s) in name.iter_mut().zip(label.to_ascii_uppercase().bytes()) {
        *d = s;
    }
    let slice = Slice::new(disk, esp.offset(SECTOR), esp.len(SECTOR))?;
    fatfs::format_volume(
        slice,
        fatfs::FormatVolumeOptions::new().fat_type(fatfs::FatType::Fat32).volume_label(name),
    )?;
    Ok(unique)
}

fn make_dirs(fs: &Fs, path: &str) -> io::Result<()> {
    let mut dir = fs.root_dir();
    for part in path.split('/').filter(|p| !p.is_empty()) {
        dir = match dir.open_dir(part) {
            Ok(d) => d,
            Err(_) => dir.create_dir(part)?,
        };
    }
    Ok(())
}

fn put(fs: &Fs, path: &str, data: &[u8]) -> io::Result<()> {
    if let Some((dir, _)) = path.rsplit_once('/') {
        make_dirs(fs, dir)?;
    }
    let mut f = fs.root_dir().create_file(path)?;
    f.truncate()?;
    f.write_all(data)?;
    f.flush()
}

pub fn read(path: &Path, file: &str) -> Result<Vec<u8>> {
    let fs = open_fs(path)?;
    let mut out = Vec::new();
    fs.root_dir().open_file(file)?.read_to_end(&mut out)?;
    Ok(out)
}

fn names(fs: &Fs) -> Vec<String> {
    let Ok(dir) = fs.root_dir().open_dir(DIR) else { return Vec::new() };
    let mut out: Vec<String> = dir
        .iter()
        .flatten()
        .filter(|e| !e.is_dir())
        .map(|e| e.file_name())
        .filter(|n| Entry::parse(n).is_some())
        .collect();
    out.sort();
    out
}

pub fn list(path: &Path) -> Result<Vec<String>> {
    Ok(names(&open_fs(path)?))
}

pub fn uki_name(uki: &[u8], tries: Option<u32>) -> Result<String> {
    let osrel = crate::pe::section_data(uki, ".osrel").context("the UKI has no .osrel section")?;
    let text = String::from_utf8_lossy(osrel);
    let (id, version) = slots::image_identity(&text)
        .context("the UKI os-release names no IMAGE_ID or ID with IMAGE_VERSION or VERSION_ID")?;
    Ok(slots::file_name(&id, &version, tries))
}

pub fn install(path: &Path, uki: &[u8], tries: Option<u32>, loader: Option<&[u8]>) -> Result<Plan> {
    let name = uki_name(uki, tries)?;
    let fs = open_fs(path)?;
    let plan = slots::plan_install(&names(&fs), &name).map_err(anyhow::Error::msg)?;
    if let Some(l) = loader {
        put(&fs, LOADER, l)?;
        put(&fs, LOADER_CONF, b"timeout 0\neditor no\n")?;
    }
    make_dirs(&fs, DIR)?;
    for old in &plan.remove {
        fs.root_dir().remove(&format!("{DIR}/{old}"))?;
    }
    put(&fs, &format!("{DIR}/{}", plan.write), uki)?;
    fs.unmount()?;
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uki(version: &str) -> Vec<u8> {
        let os = format!("ID=inference-bench\nIMAGE_ID=ib\nIMAGE_VERSION={version}\n");
        crate::pe::add_sections(&crate::pe::fake::stub(), &[(".osrel", os.as_bytes())]).unwrap()
    }

    #[test]
    fn slots_install_on_a_fresh_disk_and_an_update_keeps_the_good_one() {
        let path = std::env::temp_dir().join(format!("ib-esp-{}.img", std::process::id()));
        let unique = create(&path, 64, "ib-boot").unwrap();
        let mut f = File::open(&path).unwrap();
        let parts = gpt::read(&mut f, SECTOR).unwrap();
        assert_eq!((parts.len(), parts[0].unique, parts[0].first), (1, unique, START));
        f.seek(SeekFrom::Start(START * SECTOR)).unwrap();
        let mut head = vec![0u8; 4096];
        f.read_exact(&mut head).unwrap();
        let probed = inference_bench_appliance_init::disks::probe(&head).unwrap();
        assert_eq!((probed.kind, probed.label.as_str()), ("vfat", "IB-BOOT"));

        install(&path, &uki("1"), None, Some(b"loader")).unwrap();
        let plan = install(&path, &uki("2"), Some(1), None).unwrap();
        assert_eq!((plan.keep.as_deref(), plan.write.as_str()), (Some("ib-1.efi"), "ib-2+1.efi"));
        assert_eq!(list(&path).unwrap(), vec!["ib-1.efi".to_string(), "ib-2+1.efi".to_string()]);
        assert!(
            install(&path, &uki("0"), Some(1), None).unwrap_err().to_string().contains("not newer")
        );
        let plan = install(&path, &uki("3"), Some(1), None).unwrap();
        assert_eq!(plan.remove, vec!["ib-2+1.efi".to_string()]);
        assert_eq!(list(&path).unwrap(), vec!["ib-1.efi".to_string(), "ib-3+1.efi".to_string()]);
        assert_eq!(read(&path, LOADER).unwrap(), b"loader");
        assert_eq!(read(&path, &format!("{DIR}/ib-3+1.efi")).unwrap(), uki("3"));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn civil_dates_match_known_days() {
        assert_eq!(civil(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(civil(951_782_400), (2000, 2, 29, 0, 0, 0));
        assert_eq!(civil(1_796_051_045), (2026, 11, 30, 15, 4, 5));
    }

    #[test]
    fn written_entries_carry_a_valid_timestamp() {
        let path = std::env::temp_dir().join(format!("ib-esp-time-{}.img", std::process::id()));
        create(&path, 64, "ib-boot").unwrap();
        install(&path, &uki("1"), Some(1), None).unwrap();
        let fs = open_fs(&path).unwrap();
        let e = fs
            .root_dir()
            .open_dir(DIR)
            .unwrap()
            .iter()
            .flatten()
            .find(|e| e.file_name() == "ib-1+1.efi")
            .unwrap();
        let (created, modified) = (e.created(), e.modified());
        drop(fs);
        std::fs::remove_file(&path).unwrap();
        for d in [created.date, modified.date] {
            assert!(
                d.year >= 2024 && (1..=12).contains(&d.month) && (1..=31).contains(&d.day),
                "{d:?}"
            );
        }
    }

    #[test]
    fn a_uki_without_a_version_cannot_name_a_slot() {
        let bare =
            crate::pe::add_sections(&crate::pe::fake::stub(), &[(".osrel", b"ID=x\n")]).unwrap();
        assert!(uki_name(&bare, None).is_err());
        assert_eq!(uki_name(&uki("7"), Some(2)).unwrap(), "ib-7+2.efi");
    }
}
