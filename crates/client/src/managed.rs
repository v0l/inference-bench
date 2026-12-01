use crate::{Client, Error, Result};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub const TOOL_ENV: &str = "INFERENCE_BENCH_BIN";

fn tool_name() -> &'static str {
    if cfg!(windows) { "inference-bench.exe" } else { "inference-bench" }
}

fn candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(p) = std::env::var_os(TOOL_ENV) {
        out.push(PathBuf::from(p));
    }
    if let Some(path) = std::env::var_os("PATH") {
        out.extend(std::env::split_paths(&path).map(|d| d.join(tool_name())));
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from) {
        out.push(home.join(".local").join("bin").join(tool_name()));
        out.push(home.join(".cargo").join("bin").join(tool_name()));
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        out.push(local.join("Programs").join("inference-bench").join(tool_name()));
    }
    out
}

pub fn locate_tool() -> Result<PathBuf> {
    let all = candidates();
    all.iter().find(|p| p.is_file()).cloned().ok_or_else(|| Error::NotInstalled { looked: all.iter().map(|p| p.display().to_string()).collect() })
}

#[derive(Debug, Clone, Default)]
pub struct ManagedOptions {
    pub tool: Option<PathBuf>,
    pub config: Option<PathBuf>,
    pub models: Vec<String>,
    pub port: Option<u16>,
    pub log: Option<PathBuf>,
    pub ready_timeout: Option<Duration>,
    pub extra_args: Vec<String>,
}

pub struct Managed {
    child: Child,
    client: Client,
    log: PathBuf,
}

fn free_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| Error::Spawn(format!("no free port: {e}")))?;
    listener.local_addr().map(|a| a.port()).map_err(|e| Error::Spawn(e.to_string()))
}

impl Managed {
    pub fn start(options: &ManagedOptions) -> Result<Managed> {
        let tool = match &options.tool {
            Some(t) => t.clone(),
            None => locate_tool()?,
        };
        let port = match options.port {
            Some(p) => p,
            None => free_port()?,
        };
        let log = options.log.clone().unwrap_or_else(|| std::env::temp_dir().join(format!("inference-bench-managed-{port}.log")));
        let file = std::fs::File::create(&log).map_err(|e| Error::Spawn(format!("{}: {e}", log.display())))?;
        let mut cmd = Command::new(&tool);
        cmd.arg("serve").arg("--bind").arg(format!("127.0.0.1:{port}"));
        if let Some(c) = &options.config {
            cmd.arg("--config").arg(c);
        }
        for m in &options.models {
            cmd.arg("--model").arg(m);
        }
        cmd.args(&options.extra_args).stdin(Stdio::null()).stdout(file.try_clone().map_err(|e| Error::Spawn(e.to_string()))?).stderr(file);
        let child = cmd.spawn().map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => Error::NotInstalled { looked: vec![tool.display().to_string()] },
            _ => Error::Spawn(format!("{}: {e}", tool.display())),
        })?;
        let mut managed = Managed { child, client: Client::new(format!("http://127.0.0.1:{port}")), log };
        managed.wait(options.ready_timeout.unwrap_or(Duration::from_secs(120)))?;
        Ok(managed)
    }

    fn wait(&mut self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = self.child.try_wait().map_err(|e| Error::Spawn(e.to_string()))? {
                return Err(Error::Exited { status: status.to_string(), log: self.log.display().to_string() });
            }
            match self.client.health() {
                Ok(h) if h.status == "ok" || h.status == "unloaded" => return Ok(()),
                Ok(_) => {}
                Err(Error::Unreachable { .. }) => {}
                Err(e) => return Err(e),
            }
            if Instant::now() >= deadline {
                return Err(Error::NotReady { status: "starting".into() });
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    pub fn log(&self) -> &Path {
        &self.log
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    pub fn stop(mut self) {
        self.kill();
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Managed {
    fn drop(&mut self) {
        self.kill();
    }
}
