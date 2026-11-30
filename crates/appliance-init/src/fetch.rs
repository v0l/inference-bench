use std::io::{Read, Write};
use std::net::{IpAddr, TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{WebPkiSupportedAlgorithms, verify_tls12_signature, verify_tls13_signature};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::server::ParsedCertificate;
use rustls::{CertificateError, DigitallySignedStruct, SignatureScheme};
use sha2::{Digest, Sha256};

pub const PIN_PREFIX: &str = "sha256//";

#[derive(Debug, Clone, PartialEq)]
pub struct Url {
    pub tls: bool,
    pub host: String,
    pub port: u16,
    pub path: String,
}

impl Url {
    pub fn parse(text: &str) -> Result<Self, String> {
        let (tls, rest) = if let Some(r) = text.strip_prefix("https://") {
            (true, r)
        } else if let Some(r) = text.strip_prefix("http://") {
            (false, r)
        } else {
            return Err(format!("{text}: not an http or https URL"));
        };
        let (authority, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, "/"),
        };
        let default = if tls { 443 } else { 80 };
        let (host, port) = if let Some(v6) = authority.strip_prefix('[') {
            let (h, after) = v6.split_once(']').ok_or_else(|| format!("{text}: bad IPv6 host"))?;
            let port = match after.strip_prefix(':') {
                Some(p) => p.parse().map_err(|_| format!("{text}: bad port"))?,
                None => default,
            };
            (h.to_string(), port)
        } else {
            match authority.rsplit_once(':') {
                Some((h, p)) => {
                    (h.to_string(), p.parse().map_err(|_| format!("{text}: bad port"))?)
                }
                None => (authority.to_string(), default),
            }
        };
        if host.is_empty() {
            return Err(format!("{text}: no host"));
        }
        Ok(Self { tls, host, port, path: path.to_string() })
    }

    pub fn is_url(text: &str) -> bool {
        text.starts_with("http://") || text.starts_with("https://")
    }
}

pub fn parse_pins(text: &str) -> Result<Vec<[u8; 32]>, String> {
    text.split(';')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| {
            let b64 = p
                .strip_prefix(PIN_PREFIX)
                .ok_or_else(|| format!("pin {p}: expected {PIN_PREFIX}<base64 sha256>"))?;
            let raw = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .map_err(|e| format!("pin {p}: {e}"))?;
            raw.try_into().map_err(|_| format!("pin {p}: not 32 bytes"))
        })
        .collect()
}

pub fn pin_of_spki(spki_der: &[u8]) -> String {
    let digest = Sha256::digest(spki_der);
    format!("{PIN_PREFIX}{}", base64::engine::general_purpose::STANDARD.encode(digest))
}

pub fn pin_of_cert(cert_der: &[u8]) -> Result<String, String> {
    let der = CertificateDer::from(cert_der);
    let cert = ParsedCertificate::try_from(&der).map_err(|e| e.to_string())?;
    Ok(pin_of_spki(cert.subject_public_key_info().as_ref()))
}

#[derive(Debug)]
struct PinnedKey {
    pins: Vec<[u8; 32]>,
    algs: WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for PinnedKey {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        let cert = ParsedCertificate::try_from(end_entity)?;
        let digest: [u8; 32] = Sha256::digest(cert.subject_public_key_info().as_ref()).into();
        if self.pins.contains(&digest) {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(rustls::Error::InvalidCertificate(CertificateError::ApplicationVerificationFailure))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls12_signature(message, cert, dss, &self.algs)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(message, cert, dss, &self.algs)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algs.supported_schemes()
    }
}

fn client_config(pins: Vec<[u8; 32]>) -> Result<rustls::ClientConfig, String> {
    let provider = rustls::crypto::ring::default_provider();
    let algs = provider.signature_verification_algorithms;
    let config = rustls::ClientConfig::builder_with_provider(Arc::new(provider))
        .with_safe_default_protocol_versions()
        .map_err(|e| e.to_string())?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(PinnedKey { pins, algs }))
        .with_no_client_auth();
    Ok(config)
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn dechunk(mut body: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let end = find(body, b"\r\n").ok_or("truncated chunk header")?;
        let line = std::str::from_utf8(&body[..end]).map_err(|_| "bad chunk header")?;
        let size = usize::from_str_radix(line.split(';').next().unwrap_or("").trim(), 16)
            .map_err(|_| format!("bad chunk size {line}"))?;
        body = &body[end + 2..];
        if size == 0 {
            return Ok(out);
        }
        out.extend_from_slice(body.get(..size).ok_or("truncated chunk")?);
        body = body.get(size + 2..).ok_or("truncated chunk")?;
    }
}

pub fn parse_response(raw: &[u8]) -> Result<Vec<u8>, String> {
    let split = find(raw, b"\r\n\r\n").ok_or("no HTTP header end")?;
    let head = std::str::from_utf8(&raw[..split]).map_err(|_| "header is not UTF-8")?;
    let body = &raw[split + 4..];
    let mut lines = head.split("\r\n");
    let status = lines.next().unwrap_or("");
    let code = status.split_whitespace().nth(1).unwrap_or("");
    if !status.starts_with("HTTP/1.") || code != "200" {
        return Err(format!("answered {status}"));
    }
    let mut chunked = false;
    let mut length = None;
    for l in lines {
        let Some((k, v)) = l.split_once(':') else { continue };
        let v = v.trim();
        if k.eq_ignore_ascii_case("transfer-encoding") && v.eq_ignore_ascii_case("chunked") {
            chunked = true;
        } else if k.eq_ignore_ascii_case("content-length") {
            length = v.parse::<usize>().ok();
        }
    }
    if chunked {
        return dechunk(body);
    }
    match length {
        Some(n) if body.len() < n => Err(format!("body cut at {} of {n} bytes", body.len())),
        Some(n) => Ok(body[..n].to_vec()),
        None => Ok(body.to_vec()),
    }
}

fn exchange<S: Read + Write>(stream: &mut S, url: &Url) -> Result<Vec<u8>, String> {
    let host = if url.host.contains(':') { format!("[{}]", url.host) } else { url.host.clone() };
    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {host}:{}\r\nUser-Agent: appliance-init\r\nAccept: */*\r\nConnection: close\r\n\r\n",
        url.path, url.port
    );
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    let mut raw = Vec::new();
    match stream.read_to_end(&mut raw) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof && !raw.is_empty() => {}
        Err(e) => return Err(e.to_string()),
    }
    parse_response(&raw)
}

pub fn get(url: &Url, pins: &[[u8; 32]], timeout: Duration) -> Result<Vec<u8>, String> {
    if url.tls && pins.is_empty() {
        return Err("https needs a pinned key (ib.config_pin= or config_pins)".into());
    }
    let addr = (url.host.as_str(), url.port)
        .to_socket_addrs()
        .map_err(|e| format!("{}: {e}", url.host))?
        .next()
        .ok_or_else(|| format!("{}: no address", url.host))?;
    let tcp = TcpStream::connect_timeout(&addr, timeout).map_err(|e| format!("{addr}: {e}"))?;
    let _ = tcp.set_read_timeout(Some(timeout));
    let _ = tcp.set_write_timeout(Some(timeout));
    if !url.tls {
        let mut tcp = tcp;
        return exchange(&mut tcp, url);
    }
    let name = match url.host.parse::<IpAddr>() {
        Ok(ip) => ServerName::IpAddress(ip.into()),
        Err(_) => ServerName::try_from(url.host.clone()).map_err(|e| e.to_string())?,
    };
    let conn = rustls::ClientConnection::new(Arc::new(client_config(pins.to_vec())?), name)
        .map_err(|e| e.to_string())?;
    let mut tls = rustls::StreamOwned::new(conn, tcp);
    exchange(&mut tls, url)
}

pub fn expand(template: &str, mac: Option<&str>) -> String {
    template.replace("{mac}", mac.unwrap_or("00-00-00-00-00-00"))
}

pub fn mac_hyphens(sys_address: &str) -> String {
    sys_address.trim().to_ascii_lowercase().replace(':', "-")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_split_into_scheme_host_port_and_path() {
        assert_eq!(
            Url::parse("https://10.0.2.2:8443/hosts/a.toml").unwrap(),
            Url { tls: true, host: "10.0.2.2".into(), port: 8443, path: "/hosts/a.toml".into() }
        );
        assert_eq!(
            Url::parse("http://boot.lan").unwrap(),
            Url { tls: false, host: "boot.lan".into(), port: 80, path: "/".into() }
        );
        assert_eq!(Url::parse("https://[fd00::1]/x").unwrap().port, 443);
        assert!(Url::parse("ftp://x/").is_err());
        assert!(Url::parse("http://:80/").is_err());
    }

    #[test]
    fn pins_use_the_curl_form_and_bad_ones_are_named() {
        let pin = pin_of_spki(b"key");
        assert!(pin.starts_with(PIN_PREFIX));
        let two = parse_pins(&format!("{pin};{}", pin_of_spki(b"other"))).unwrap();
        assert_eq!(two.len(), 2);
        assert_eq!(two[0], <[u8; 32]>::from(Sha256::digest(b"key")));
        assert!(parse_pins("sha1//abc").unwrap_err().contains("sha1//abc"));
        assert!(parse_pins("sha256//AAAA").unwrap_err().contains("not 32 bytes"));
    }

    #[test]
    fn responses_honour_length_and_chunks_and_refuse_errors() {
        assert_eq!(
            parse_response(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nabcdef").unwrap(),
            b"abc"
        );
        assert_eq!(
            parse_response(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2;x\r\nde\r\n0\r\n\r\n"
            )
            .unwrap(),
            b"abcde"
        );
        assert!(parse_response(b"HTTP/1.0 404 Not Found\r\n\r\n").unwrap_err().contains("404"));
        assert!(parse_response(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nab").is_err());
    }

    #[test]
    fn the_mac_fills_the_url_template() {
        assert_eq!(
            expand("https://b/hosts/{mac}.toml", Some(&mac_hyphens("52:54:00:AB:cd:01\n"))),
            "https://b/hosts/52-54-00-ab-cd-01.toml"
        );
    }
}
