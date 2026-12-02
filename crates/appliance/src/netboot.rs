use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};

use crate::pe;

pub fn uki_cmdline(uki: &[u8]) -> Result<String> {
    let raw = pe::section_data(uki, ".cmdline").context("the UKI has no .cmdline section")?;
    let text = std::str::from_utf8(raw).context("the UKI .cmdline is not UTF-8")?;
    Ok(text.trim_end_matches('\0').trim().to_string())
}

pub fn joined_cmdline(base: &str, extra: &[String]) -> String {
    let keys: Vec<&str> =
        extra.iter().map(|e| e.split_once('=').map_or(e.as_str(), |(k, _)| k)).collect();
    let mut words: Vec<&str> = base
        .split_whitespace()
        .filter(|w| !keys.contains(&w.split_once('=').map_or(*w, |(k, _)| k)))
        .collect();
    words.extend(extra.iter().map(String::as_str));
    words.join(" ")
}

pub fn ipxe_script(uki_url: &str, cmdline: &str) -> Result<String> {
    ensure!(!uki_url.contains(char::is_whitespace), "the UKI URL has a space: {uki_url}");
    ensure!(!cmdline.contains('\n'), "the command line has a newline");
    Ok(format!(
        "#!ipxe\nisset ${{ip}} || dhcp || goto retry\nchain --autofree {uki_url} {cmdline} || goto retry\n:retry\necho boot failed, retrying in 5 s\nsleep 5\nreboot\n"
    ))
}

pub fn self_signed(names: &[String]) -> Result<(String, String, String)> {
    let key = rcgen::KeyPair::generate()?;
    let mut params = rcgen::CertificateParams::new(names.to_vec())?;
    params.not_after = rcgen::date_time_ymd(2099, 12, 31);
    params.distinguished_name.push(rcgen::DnType::CommonName, "inference-bench boot server");
    let cert = params.self_signed(&key)?;
    let pin = inference_bench_appliance_init::fetch::pin_of_cert(cert.der())
        .map_err(anyhow::Error::msg)?;
    Ok((cert.pem(), key.serialize_pem(), pin))
}

pub fn pin_of_pem(pem: &[u8]) -> Result<String> {
    let cert = CertificateDer::from_pem_slice(pem).context("no certificate in the PEM")?;
    inference_bench_appliance_init::fetch::pin_of_cert(&cert).map_err(anyhow::Error::msg)
}

pub fn tls_config(cert_pem: &Path, key_pem: &Path) -> Result<Arc<rustls::ServerConfig>> {
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(cert_pem)
        .with_context(|| cert_pem.display().to_string())?
        .collect::<Result<_, _>>()
        .with_context(|| cert_pem.display().to_string())?;
    let key =
        PrivateKeyDer::from_pem_file(key_pem).with_context(|| key_pem.display().to_string())?;
    let cfg = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()?
    .with_no_client_auth()
    .with_single_cert(certs, key)?;
    Ok(Arc::new(cfg))
}

pub fn resolve(root: &Path, target: &str) -> Option<PathBuf> {
    let path = target.split(['?', '#']).next()?;
    let rel = Path::new(path.trim_start_matches('/'));
    if rel.components().any(|c| !matches!(c, Component::Normal(_))) {
        return None;
    }
    let full = root.join(rel);
    full.is_file().then_some(full)
}

fn status(code: u16, text: &str, len: u64, kind: &str) -> String {
    format!(
        "HTTP/1.1 {code} {text}\r\nContent-Length: {len}\r\nContent-Type: {kind}\r\nConnection: close\r\n\r\n"
    )
}

fn content_type(p: &Path) -> &'static str {
    match p.extension().and_then(|e| e.to_str()) {
        Some("ipxe") => "text/plain",
        Some("toml") => "application/toml",
        _ => "application/octet-stream",
    }
}

pub fn answer<S: Read + Write>(stream: &mut S, root: &Path) -> Result<String> {
    let mut reader = BufReader::new(&mut *stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let request = line.trim_end().to_string();
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
    }
    drop(reader);
    let mut parts = request.split_whitespace();
    let (method, target) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let code = match (method, resolve(root, target)) {
        ("GET" | "HEAD", Some(file)) => {
            let len = std::fs::metadata(&file)?.len();
            stream.write_all(status(200, "OK", len, content_type(&file)).as_bytes())?;
            if method == "GET" {
                std::io::copy(&mut std::fs::File::open(&file)?, stream)?;
            }
            200
        }
        ("GET" | "HEAD", None) => {
            stream.write_all(status(404, "Not Found", 0, "text/plain").as_bytes())?;
            404
        }
        _ => {
            stream.write_all(status(405, "Method Not Allowed", 0, "text/plain").as_bytes())?;
            405
        }
    };
    stream.flush()?;
    Ok(format!("{request} {code}"))
}

fn handle(tcp: TcpStream, root: &Path, tls: Option<Arc<rustls::ServerConfig>>) -> Result<String> {
    tcp.set_read_timeout(Some(Duration::from_secs(30)))?;
    match tls {
        None => {
            let mut tcp = tcp;
            answer(&mut tcp, root)
        }
        Some(cfg) => {
            let mut s = rustls::StreamOwned::new(rustls::ServerConnection::new(cfg)?, tcp);
            let line = answer(&mut s, root)?;
            s.conn.send_close_notify();
            let _ = s.flush();
            Ok(line)
        }
    }
}

pub fn serve(listener: TcpListener, root: PathBuf, tls: Option<Arc<rustls::ServerConfig>>) -> ! {
    let root = Arc::new(root);
    for stream in listener.incoming() {
        let Ok(tcp) = stream else { continue };
        let (root, tls) = (root.clone(), tls.clone());
        std::thread::spawn(move || {
            let peer = tcp.peer_addr().map(|a| a.to_string()).unwrap_or_default();
            match handle(tcp, &root, tls) {
                Ok(line) => eprintln!("{peer} {line}"),
                Err(e) => eprintln!("{peer} error: {e}"),
            }
        });
    }
    unreachable!("TcpListener::incoming never ends")
}

pub fn check_root(root: &Path) -> Result<()> {
    if !root.is_dir() {
        bail!("{} is not a directory", root.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_keys_replace_the_baked_ones_and_keep_the_rest() {
        let base = "console=ttyS0 quiet ip=dhcp ib.bind=0.0.0.0:8080";
        let extra = vec!["ib.config=https://b/{mac}.toml".to_string(), "ip=dhcp".to_string()];
        assert_eq!(
            joined_cmdline(base, &extra),
            "console=ttyS0 quiet ib.bind=0.0.0.0:8080 ib.config=https://b/{mac}.toml ip=dhcp"
        );
    }

    #[test]
    fn the_ipxe_script_chains_the_uki_with_its_command_line() {
        let s = ipxe_script("http://10.0.2.2:8000/inference-bench.efi", "console=ttyS0 ip=dhcp")
            .unwrap();
        assert!(s.starts_with("#!ipxe\n"));
        assert!(s.contains(
            "chain --autofree http://10.0.2.2:8000/inference-bench.efi console=ttyS0 ip=dhcp ||"
        ));
        assert!(ipxe_script("http://a b", "x").is_err());
    }

    #[test]
    fn the_uki_command_line_reads_back() {
        let uki = pe::add_sections(&pe::fake::stub(), &[(".cmdline", b"console=ttyS0 ip=dhcp\0")])
            .unwrap();
        assert_eq!(uki_cmdline(&uki).unwrap(), "console=ttyS0 ip=dhcp");
    }

    #[test]
    fn paths_outside_the_root_are_not_served() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.efi"), b"x").unwrap();
        assert!(resolve(dir.path(), "/a.efi?x=1").is_some());
        assert!(resolve(dir.path(), "/../a.efi").is_none());
        assert!(resolve(dir.path(), "/missing").is_none());
        assert!(resolve(dir.path(), "/").is_none());
    }

    #[test]
    fn a_generated_cert_pins_to_the_same_key_from_its_pem() {
        let (cert, key, pin) = self_signed(&["10.0.2.2".to_string()]).unwrap();
        assert!(key.contains("PRIVATE KEY"));
        assert_eq!(pin_of_pem(cert.as_bytes()).unwrap(), pin);
    }

    #[test]
    fn get_and_head_answer_with_the_file_length() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("boot.ipxe"), b"#!ipxe\n").unwrap();
        let mut io = Duplex {
            input: b"HEAD /boot.ipxe HTTP/1.1\r\nHost: x\r\n\r\n".to_vec(),
            ..Default::default()
        };
        assert_eq!(answer(&mut io, dir.path()).unwrap(), "HEAD /boot.ipxe HTTP/1.1 200");
        let out = String::from_utf8(io.output).unwrap();
        assert!(out.contains("Content-Length: 7\r\n") && out.ends_with("\r\n\r\n"), "{out}");
        let mut io =
            Duplex { input: b"GET /boot.ipxe HTTP/1.1\r\n\r\n".to_vec(), ..Default::default() };
        answer(&mut io, dir.path()).unwrap();
        assert!(io.output.ends_with(b"\r\n\r\n#!ipxe\n"));
        let mut io =
            Duplex { input: b"POST /boot.ipxe HTTP/1.1\r\n\r\n".to_vec(), ..Default::default() };
        assert!(answer(&mut io, dir.path()).unwrap().ends_with("405"));
    }

    #[derive(Default)]
    struct Duplex {
        input: Vec<u8>,
        at: usize,
        output: Vec<u8>,
    }

    impl Read for Duplex {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = buf.len().min(self.input.len() - self.at);
            buf[..n].copy_from_slice(&self.input[self.at..self.at + n]);
            self.at += n;
            Ok(n)
        }
    }

    impl Write for Duplex {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.output.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
}
