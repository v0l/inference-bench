use std::path::{Path, PathBuf};

pub const LOADER_GUID: &str = "4a67b082-0a4c-41cf-b6c7-440b29bb8c4f";
pub const EFIVARS: &str = "/sys/firmware/efi/efivars";

pub fn decode(raw: &[u8]) -> Option<String> {
    let body = raw.get(4..)?;
    let units: Vec<u16> = body
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .take_while(|u| *u != 0)
        .collect();
    let text = String::from_utf16(&units).ok()?;
    (!text.is_empty()).then_some(text)
}

pub fn path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}-{LOADER_GUID}"))
}

pub fn read_in(dir: &Path, name: &str) -> Option<String> {
    decode(&std::fs::read(path(dir, name)).ok()?)
}

pub fn read(name: &str) -> Option<String> {
    read_in(Path::new(EFIVARS), name)
}

pub fn esp_relative(loader_path: &str) -> PathBuf {
    loader_path.split(['\\', '/']).filter(|p| !p.is_empty()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(text: &str) -> Vec<u8> {
        let mut raw = 7u32.to_le_bytes().to_vec();
        for u in text.encode_utf16().chain([0]) {
            raw.extend(u.to_le_bytes());
        }
        raw
    }

    #[test]
    fn loader_variables_are_utf16_after_the_attributes() {
        assert_eq!(
            decode(&encode("\\EFI\\Linux\\ib-2+0-1.efi")).as_deref(),
            Some("\\EFI\\Linux\\ib-2+0-1.efi")
        );
        assert_eq!(decode(&encode("")), None);
        assert_eq!(decode(&[7, 0, 0]), None);
    }

    #[test]
    fn variables_are_read_by_name_and_loader_guid() {
        let dir = std::env::temp_dir().join(format!("ib-efivars-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            path(&dir, "LoaderDevicePartUUID"),
            encode("6A1F3C1E-0000-4000-8000-000000000001"),
        )
        .unwrap();
        let got = read_in(&dir, "LoaderDevicePartUUID");
        let missing = read_in(&dir, "LoaderBootCountPath");
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(got.as_deref(), Some("6A1F3C1E-0000-4000-8000-000000000001"));
        assert_eq!(missing, None);
    }

    #[test]
    fn a_loader_path_becomes_a_path_under_the_esp() {
        assert_eq!(
            esp_relative("\\EFI\\Linux\\ib-2+0-1.efi"),
            PathBuf::from("EFI/Linux/ib-2+0-1.efi")
        );
    }
}
