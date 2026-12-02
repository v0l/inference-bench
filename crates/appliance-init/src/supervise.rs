use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Backoff {
    pub min: Duration,
    pub max: Duration,
    pub healthy_after: Duration,
    pub next: Duration,
}

impl Backoff {
    pub fn new(min: Duration, max: Duration, healthy_after: Duration) -> Self {
        Self { min, max, healthy_after, next: min }
    }

    pub fn after_exit(&mut self, ran: Duration) -> Duration {
        if ran >= self.healthy_after {
            self.next = self.min;
        }
        let wait = self.next;
        self.next = (self.next * 2).min(self.max).max(self.min);
        wait
    }
}

pub struct Launch {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub home: PathBuf,
}

impl Launch {
    pub fn command(&self) -> std::process::Command {
        let mut cmd = std::process::Command::new(&self.program);
        cmd.args(&self.args)
            .env_clear()
            .env("HOME", &self.home)
            .env("PATH", "/usr/bin:/bin")
            .current_dir(&self.home);
        unsafe {
            std::os::unix::process::CommandExt::pre_exec(&mut cmd, || {
                let mut all: libc::sigset_t = std::mem::zeroed();
                libc::sigfillset(&mut all);
                libc::pthread_sigmask(libc::SIG_UNBLOCK, &all, std::ptr::null_mut());
                Ok(())
            });
        }
        cmd
    }

    pub fn spawn(&self) -> std::io::Result<libc::pid_t> {
        std::fs::create_dir_all(&self.home)?;
        Ok(self.command().spawn()?.id() as libc::pid_t)
    }
}

pub fn get(addr: SocketAddr, path: &str) -> Option<(u16, String)> {
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_millis(200)).ok()?;
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    let mut raw = Vec::new();
    s.take(1 << 20).read_to_end(&mut raw).ok()?;
    let text = String::from_utf8_lossy(&raw);
    let (head, body) = text.split_once("\r\n\r\n")?;
    let status = head.strip_prefix("HTTP/1.1 ")?.get(..3)?.parse().ok()?;
    Some((status, body.to_string()))
}

pub fn answers(addr: SocketAddr, path: &str) -> bool {
    let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_millis(200)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    if s.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut head = [0u8; 12];
    s.read_exact(&mut head).is_ok()
        && head.starts_with(b"HTTP/1.1 ")
        && head[9..12] != *b"404"
        && head[9] != b'5'
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_crashes_back_off_to_the_cap_and_a_long_run_resets() {
        let s = Duration::from_secs;
        let mut b = Backoff::new(s(1), s(8), s(60));
        let waits: Vec<_> = (0..5).map(|_| b.after_exit(s(2))).collect();
        assert_eq!(waits, vec![s(1), s(2), s(4), s(8), s(8)]);
        assert_eq!(b.after_exit(s(61)), s(1));
        assert_eq!(b.after_exit(s(0)), s(2));
    }

    #[test]
    fn the_server_starts_with_no_blocked_signals_even_when_init_blocks_them() {
        let mut set: libc::sigset_t = unsafe { std::mem::zeroed() };
        let mut old: libc::sigset_t = unsafe { std::mem::zeroed() };
        unsafe {
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, libc::SIGTERM);
            libc::pthread_sigmask(libc::SIG_BLOCK, &set, &mut old);
        }
        let launch = Launch {
            program: "/usr/bin/grep".into(),
            args: vec!["^SigBlk".into(), "/proc/self/status".into()],
            home: std::env::temp_dir(),
        };
        let out = launch.command().output().unwrap();
        unsafe { libc::pthread_sigmask(libc::SIG_SETMASK, &old, std::ptr::null_mut()) };
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "SigBlk:\t0000000000000000");
    }

    #[test]
    fn get_returns_the_status_and_body() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut c, _) = listener.accept().unwrap();
            let mut buf = [0u8; 256];
            let _ = c.read(&mut buf).unwrap();
            c.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 15\r\n\r\n{\"status\":\"ok\"}")
                .unwrap();
        });
        assert_eq!(get(addr, "/health"), Some((200, "{\"status\":\"ok\"}".to_string())));
        server.join().unwrap();
        assert_eq!(get("127.0.0.1:1".parse().unwrap(), "/health"), None);
    }

    #[test]
    fn readiness_is_a_non_error_http_answer() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        assert!(!answers("127.0.0.1:1".parse().unwrap(), "/v1/models"));
        let server = std::thread::spawn(move || {
            for reply in
                ["HTTP/1.1 503 Service Unavailable\r\n\r\n", "HTTP/1.1 401 Unauthorized\r\n\r\n"]
            {
                let (mut c, _) = listener.accept().unwrap();
                let mut buf = [0u8; 256];
                let _ = c.read(&mut buf).unwrap();
                c.write_all(reply.as_bytes()).unwrap();
            }
        });
        assert!(!answers(addr, "/v1/models"));
        assert!(answers(addr, "/v1/models"));
        server.join().unwrap();
    }
}
