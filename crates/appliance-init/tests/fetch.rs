#![cfg(target_os = "linux")]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::time::Duration;

use inference_bench_appliance_init::fetch::{Url, get, parse_pins, pin_of_cert, pin_of_spki};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};

const BODY: &str = "bind = \"0.0.0.0:8080\"\napi_keys = [\"sk-from-boot-server\"]\n";

fn serve(tls: Option<Arc<rustls::ServerConfig>>, requests: usize) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming().take(requests) {
            let Ok(tcp) = stream else { continue };
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/toml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{BODY}",
                BODY.len()
            );
            let answer = |s: &mut dyn ReadWrite| {
                let mut buf = [0u8; 1024];
                let mut seen = Vec::new();
                while !seen.windows(4).any(|w| w == b"\r\n\r\n") {
                    match s.read(&mut buf) {
                        Ok(0) | Err(_) => return,
                        Ok(n) => seen.extend_from_slice(&buf[..n]),
                    }
                }
                let _ = s.write_all(reply.as_bytes());
                let _ = s.flush();
            };
            match &tls {
                Some(cfg) => {
                    let conn = rustls::ServerConnection::new(cfg.clone()).unwrap();
                    let mut s = rustls::StreamOwned::new(conn, tcp);
                    answer(&mut s);
                    s.conn.send_close_notify();
                    let _ = s.flush();
                }
                None => {
                    let mut tcp = tcp;
                    answer(&mut tcp);
                }
            }
        }
    });
    port
}

trait ReadWrite: Read + Write {}
impl<T: Read + Write> ReadWrite for T {}

fn tls_server() -> (Arc<rustls::ServerConfig>, String) {
    let key = rcgen::KeyPair::generate().unwrap();
    let cert = rcgen::CertificateParams::new(vec!["127.0.0.1".to_string()])
        .unwrap()
        .self_signed(&key)
        .unwrap();
    let pin = pin_of_cert(cert.der()).unwrap();
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![CertificateDer::from(cert.der().to_vec())],
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key.serialize_der())),
        )
        .unwrap();
    (Arc::new(cfg), pin)
}

#[test]
fn https_config_is_fetched_only_from_the_pinned_key() {
    let (cfg, pin) = tls_server();
    let port = serve(Some(cfg), 3);
    let url =
        Url::parse(&format!("https://127.0.0.1:{port}/hosts/52-54-00-12-34-56.toml")).unwrap();
    let t = Duration::from_secs(5);
    let body = get(&url, &parse_pins(&pin).unwrap(), t).unwrap();
    assert_eq!(String::from_utf8(body).unwrap(), BODY);
    let other = pin_of_spki(b"some other key");
    let err = get(&url, &parse_pins(&other).unwrap(), t).unwrap_err();
    assert!(err.contains("ApplicationVerificationFailure"), "{err}");
    let both = parse_pins(&format!("{other};{pin}")).unwrap();
    assert_eq!(get(&url, &both, t).unwrap(), BODY.as_bytes());
}

#[test]
fn https_without_a_pin_is_refused_before_connecting() {
    let url = Url::parse("https://127.0.0.1:9/x.toml").unwrap();
    let err = get(&url, &[], Duration::from_secs(1)).unwrap_err();
    assert!(err.contains("pinned key"), "{err}");
}

#[test]
fn plain_http_config_is_fetched() {
    let port = serve(None, 1);
    let url = Url::parse(&format!("http://127.0.0.1:{port}/x.toml")).unwrap();
    assert_eq!(get(&url, &[], Duration::from_secs(5)).unwrap(), BODY.as_bytes());
}
