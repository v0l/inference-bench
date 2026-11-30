use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use inference_bench_appliance_init::cmdline::{CONFIG_KEY, Cmdline, PIN_KEY};
use inference_bench_appliance_init::net::{IpArg, Lease};
use inference_bench_appliance_init::run::{
    Event, STOP, block_signals, describe, next_signal, reap,
};
use inference_bench_appliance_init::settings::{SETTINGS_PATH, Settings};
use inference_bench_appliance_init::supervise::{Backoff, Launch, answers};
use inference_bench_appliance_init::{dhcp, fetch, layers, modules, net, power, run, say, system};

fn load_settings() -> Settings {
    match std::fs::read_to_string(SETTINGS_PATH) {
        Ok(text) => Settings::parse(&text).unwrap_or_else(|e| {
            say!("{SETTINGS_PATH}: {e}, using defaults");
            Settings::default()
        }),
        Err(_) => Settings::default(),
    }
}

fn load_modules(settings: &Settings) {
    for m in &settings.modules {
        let started = Instant::now();
        match modules::load(m) {
            Ok(true) => {
                say!("module {} loaded in {} ms", modules::name(m), started.elapsed().as_millis())
            }
            Ok(false) => {}
            Err(e) => say!("module {}: {e}", m.display()),
        }
    }
}

fn apply_lease(device: &str, lease: &Lease, how: &str) {
    match net::configure(device, lease) {
        Ok(()) => {
            let addr = lease.address.unwrap_or(Ipv4Addr::UNSPECIFIED);
            let gw = lease.gateway.map(|g| format!(" via {g}")).unwrap_or_default();
            say!("network {device} {addr}{gw} ({how})");
            if !lease.dns.is_empty() {
                let _ = std::fs::write("/etc/resolv.conf", net::resolv_conf(&lease.dns));
            }
        }
        Err(e) => say!("network {device}: {e}"),
    }
}

fn bring_up_network(settings: &Settings, cmdline: &Cmdline) -> Option<String> {
    let lo = Lease {
        address: Some(Ipv4Addr::LOCALHOST),
        netmask: Some(Ipv4Addr::new(255, 0, 0, 0)),
        ..Lease::default()
    };
    if let Err(e) = net::configure("lo", &lo) {
        say!("loopback: {e}");
    }
    let arg = match IpArg::parse(cmdline.get("ip")) {
        Ok(a) => a,
        Err(e) => {
            say!("{e}");
            return None;
        }
    };
    let wanted = match &arg {
        IpArg::Off => {
            say!("network off (ip=off)");
            return None;
        }
        IpArg::Dhcp { device } => device.clone(),
        IpArg::Static(l) => l.device.clone(),
    };
    let Some(device) =
        net::wait_for_interface(wanted.as_deref(), Duration::from_secs(settings.link_wait_secs))
    else {
        say!("no network interface{}", wanted.map(|w| format!(" {w}")).unwrap_or_default());
        return None;
    };
    match arg {
        IpArg::Static(lease) => apply_lease(&device, &lease, "ip="),
        _ => {
            if let Err(e) = net::link_up(&device) {
                say!("network {device}: {e}");
                return Some(device);
            }
            match dhcp::lease(&device, Duration::from_secs(settings.dhcp_secs)) {
                Ok(lease) => apply_lease(&device, &lease, "dhcp"),
                Err(e) => say!("dhcp on {device}: {e}"),
            }
        }
    }
    Some(device)
}

fn fetch_config(settings: &Settings, url: &str, device: Option<&str>) -> Result<PathBuf, String> {
    let mac = device
        .and_then(|d| std::fs::read_to_string(format!("/sys/class/net/{d}/address")).ok())
        .map(|a| fetch::mac_hyphens(&a));
    let url = fetch::expand(url, mac.as_deref());
    let parsed = fetch::Url::parse(&url)?;
    let mut pins = Vec::new();
    for p in &settings.config_pins {
        pins.extend(fetch::parse_pins(p)?);
    }
    let until = Instant::now() + Duration::from_secs(settings.config_fetch_secs);
    let started = Instant::now();
    let body = loop {
        match fetch::get(&parsed, &pins, Duration::from_secs(5)) {
            Ok(b) => break b,
            Err(e) if Instant::now() < until => {
                say!("config {url}: {e}, retrying");
                std::thread::sleep(Duration::from_secs(1));
            }
            Err(e) => return Err(format!("{url}: {e}")),
        }
    };
    let out = &settings.fetched_config;
    if let Some(dir) = out.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    std::fs::write(out, &body).map_err(|e| format!("{}: {e}", out.display()))?;
    say!(
        "config {url} fetched ({} bytes, {} in {} ms)",
        body.len(),
        if parsed.tls { "pinned key" } else { "plain http" },
        started.elapsed().as_millis()
    );
    Ok(out.clone())
}

fn mount_data(settings: &Settings) {
    let Some(data) = &settings.data else { return };
    if !system::wait_for_path(&data.device, Duration::from_secs(data.wait_secs)) {
        say!("data disk {} not found, running from the image only", data.device.display());
        return;
    }
    let source = data.device.to_string_lossy();
    match system::mount(&source, &data.mount, &data.fstype, libc::MS_NOSUID | libc::MS_NODEV, "") {
        Ok(()) => say!("data disk {} mounted on {}", source, data.mount.display()),
        Err(e) => say!("data disk {source}: {e}"),
    }
}

fn write_config(
    settings: &Settings,
    cmdline: &Cmdline,
    device: Option<&str>,
) -> Option<(PathBuf, u16)> {
    let mut sources: Vec<PathBuf> = vec![settings.server_config.clone()];
    sources.extend(settings.data_config());
    let mut settings = settings.clone();
    if let Some(pin) = cmdline.get(PIN_KEY).filter(|p| !p.is_empty()) {
        settings.config_pins.push(pin.to_string());
    }
    let settings = &settings;
    match cmdline.get(CONFIG_KEY).filter(|p| !p.is_empty()) {
        Some(url) if fetch::Url::is_url(url) => match fetch_config(settings, url, device) {
            Ok(p) => sources.push(p),
            Err(e) => {
                say!("config {e}");
                return None;
            }
        },
        Some(extra) => sources.push(PathBuf::from(extra)),
        None => {}
    }
    let mut files = Vec::new();
    for p in sources {
        match std::fs::read_to_string(&p) {
            Ok(text) => files.push((p.display().to_string(), text)),
            Err(e)
                if p == settings.server_config
                    || cmdline.get(CONFIG_KEY) == Some(p.to_string_lossy().as_ref()) =>
            {
                say!("config {}: {e}", p.display())
            }
            Err(_) => {}
        }
    }
    let keys = cmdline.server_keys();
    let table = match layers::layered(&files, &keys) {
        Ok(t) => t,
        Err(e) => {
            say!("config: {e}");
            return None;
        }
    };
    let names: Vec<&str> = files.iter().map(|(n, _)| n.as_str()).collect();
    say!("config from {} with {} command line keys", names.join(", "), keys.len());
    let out = &settings.run_config;
    if let Some(dir) = out.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Err(e) = std::fs::write(out, table.to_string()) {
        say!("config {}: {e}", out.display());
        return None;
    }
    Some((out.clone(), layers::bind_port(&table)))
}

fn watch_ready(port: u16, started: f64, live: Arc<AtomicBool>) {
    std::thread::spawn(move || {
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
        while live.load(Ordering::SeqCst) {
            if answers(addr, "/v1/models") {
                let now = inference_bench_appliance_init::log::uptime();
                say!(
                    "serving on port {port} at {now:.3} s after kernel start ({:.3} s after launch)",
                    now - started
                );
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    });
}

fn shut_down(server: Option<libc::pid_t>, settings: &Settings) -> ! {
    if let Some(pid) = server {
        say!("stopping server (pid {pid})");
        let started = Instant::now();
        if run::stop(pid, Duration::from_secs(settings.stop_grace_secs)) {
            say!("server stopped in {} ms", started.elapsed().as_millis());
        } else {
            say!("server killed after {} s", settings.stop_grace_secs);
        }
    }
    if let Some(d) = &settings.data {
        system::unmount(&d.mount);
    }
    say!("power off");
    system::power_off()
}

pub fn main() {
    block_signals();
    for e in system::mount_base() {
        say!("mount {e}");
    }
    say!("started as pid {}", std::process::id());
    let settings = load_settings();
    let cmdline = Cmdline::read();
    if std::process::id() == 1 {
        system::disable_ctrl_alt_del();
    }
    power::spawn_watchers();
    load_modules(&settings);
    let _ = system::set_hostname(&settings.hostname);
    let device = bring_up_network(&settings, &cmdline);
    mount_data(&settings);
    let Some((config, port)) = write_config(&settings, &cmdline, device.as_deref()) else {
        say!("no usable config, waiting for power off");
        loop {
            if next_signal(Duration::from_secs(3600)).is_some_and(|s| STOP.contains(&s)) {
                shut_down(None, &settings);
            }
            reap();
        }
    };
    let mut args = vec!["--config".to_string(), config.display().to_string()];
    args.extend(settings.server_args.clone());
    let launch = Launch { program: settings.server.clone(), args, home: settings.home.clone() };
    let mut backoff = Backoff::new(
        Duration::from_secs(settings.restart_min_secs),
        Duration::from_secs(settings.restart_max_secs),
        Duration::from_secs(settings.healthy_after_secs),
    );
    let mut live: Option<Arc<AtomicBool>> = None;
    let mut launched_at = 0.0;
    let server = run::run(&launch, &mut backoff, |event| {
        match event {
            Event::Started { pid } => {
                say!("started {} (pid {pid})", launch.program.display());
                let flag = Arc::new(AtomicBool::new(true));
                launched_at = inference_bench_appliance_init::log::uptime();
                watch_ready(port, launched_at, flag.clone());
                live = Some(flag);
            }
            Event::StartFailed { error, retry_in } => say!(
                "start {}: {error}, retry in {} s",
                launch.program.display(),
                retry_in.as_secs()
            ),
            Event::Exited { status, ran, restart_in, .. } => {
                if let Some(flag) = live.take() {
                    flag.store(false, Ordering::SeqCst);
                }
                say!(
                    "server exited ({}) after {:.1} s, restart in {} s",
                    describe(*status),
                    ran.as_secs_f64(),
                    restart_in.as_secs()
                );
            }
            Event::RestartRequested { pid } => say!("restart requested for pid {pid}"),
        }
        true
    });
    shut_down(server, &settings)
}
