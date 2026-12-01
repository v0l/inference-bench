use anyhow::{Context, Result};
use serde::Deserialize;
use specrt::linkcheck::{Drive, Fixture, serve};
use specrt::rdma::{LinkOptions, Transport};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

#[derive(Deserialize)]
struct File {
    linkcheck: Check,
}

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Role {
    Serve,
    Drive,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Check {
    role: Role,
    fixture: PathBuf,
    key: String,
    #[serde(default)]
    transport: Transport,
    #[serde(default)]
    ip: Option<String>,
    #[serde(default = "default_ports")]
    ports: [u16; 2],
    #[serde(default)]
    stages: Vec<String>,
    #[serde(default)]
    peer: Option<String>,
    #[serde(default = "default_wait")]
    connect_wait_secs: u64,
    #[serde(default = "default_prompt")]
    prompt_len: usize,
    #[serde(default = "default_tokens")]
    new_tokens: usize,
    #[serde(default = "default_pings")]
    pings: usize,
}

fn default_ports() -> [u16; 2] {
    [7101, 7102]
}

fn default_wait() -> u64 {
    120
}

fn default_prompt() -> usize {
    12
}

fn default_tokens() -> usize {
    16
}

fn default_pings() -> usize {
    200
}

fn usage() -> &'static str {
    "usage: rdmacheck --config <file.toml>"
}

fn park() -> ! {
    loop {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into())).with_ansi(false).init();
    let mut args = std::env::args().skip(1);
    anyhow::ensure!(args.next().as_deref() == Some("--config"), usage());
    let path = PathBuf::from(args.next().context(usage())?);
    let text = std::fs::read_to_string(&path).with_context(|| path.display().to_string())?;
    let check = toml::from_str::<File>(&text).with_context(|| path.display().to_string())?.linkcheck;
    let fixture = Arc::new(Fixture::load(&check.fixture)?);
    match check.role {
        Role::Serve => {
            let ip = check.ip.as_deref().unwrap_or("0.0.0.0");
            let link = LinkOptions { transport: check.transport, library: None, gpu_direct: false };
            let stages = serve(fixture, ip, check.ports, check.key.as_bytes(), &link)?;
            println!("rdmacheck: serving embed on {} and head on {} ({:?})", stages.embed.addr(), stages.head.addr(), check.transport);
            park()
        }
        Role::Drive => {
            let mut list = check.stages.clone();
            if list.is_empty()
                && let Some(peer) = &check.peer
            {
                list = check.ports.iter().map(|p| format!("{peer}:{p}")).collect();
            }
            let stages: [String; 2] = list.try_into().map_err(|s: Vec<String>| anyhow::anyhow!("drive needs two stages or a peer, got {s:?}"))?;
            let drive = Drive {
                fixture: &fixture,
                stages,
                key: check.key.as_bytes(),
                transport: check.transport,
                connect_wait: Duration::from_secs(check.connect_wait_secs),
                prompt_len: check.prompt_len,
                new_tokens: check.new_tokens,
                pings: check.pings,
            };
            match drive.run() {
                Ok(report) => {
                    for line in report.lines {
                        println!("rdmacheck: {line}");
                    }
                    println!("rdmacheck: PASS");
                }
                Err(e) => println!("rdmacheck: FAIL {e:#}"),
            }
            park()
        }
    }
}
