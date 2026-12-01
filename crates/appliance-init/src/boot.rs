use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::cmdline::{CONFIG_KEY, Cmdline, PIN_KEY, RDMA_ADDR_KEY};
use crate::gpt::Guid;
use crate::net::{IpArg, Lease};
use crate::run::{Event, STOP, block_signals, describe, next_signal, reap};
use crate::settings::{DataPaths, SETTINGS_PATH, Settings, Slots};
use crate::supervise::{Backoff, Launch, answers};
use crate::{
    dhcp, disks, efivar, fetch, isolate, kernels, layers, modules, net, nvidia, power, rdma, run,
    say, system, trial,
};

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

fn bring_up_gpus(settings: &Settings) -> Vec<std::fs::File> {
    if !settings.modules.iter().any(|m| modules::name(m) == "nvidia") {
        return Vec::new();
    }
    let gpus = nvidia::gpus(Path::new("/proc/driver/nvidia/gpus"));
    if gpus.is_empty() {
        say!("nvidia: no GPU");
        return Vec::new();
    }
    let majors = nvidia::majors(&std::fs::read_to_string("/proc/devices").unwrap_or_default());
    for n in nvidia::nodes(Path::new("/dev"), &majors, &gpus) {
        if let Err(e) = nvidia::make_node(&n) {
            say!("nvidia: {}: {e}", n.path.display());
        }
    }
    let started = Instant::now();
    let mut held = Vec::new();
    for o in nvidia::open_all(Path::new("/dev"), &gpus) {
        match o.file {
            Ok(f) => {
                say!(
                    "gpu {} {} (minor {}) up in {} ms (GSP boot)",
                    o.gpu.bus,
                    o.gpu.model,
                    o.gpu.minor,
                    o.took.as_millis()
                );
                held.push(f);
            }
            Err(e) => say!("gpu {} {}: {e}", o.gpu.bus, o.gpu.model),
        }
    }
    say!("{} of {} GPUs up in {} ms", held.len(), gpus.len(), started.elapsed().as_millis());
    held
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

fn bring_up_rdma(settings: &Settings, cmdline: &Cmdline) {
    let Some(r) = &settings.rdma else { return };
    if let Err(e) = rdma::raise_memlock(r.memlock_bytes) {
        say!("rdma: memlock limit: {e}");
    }
    let wait = Duration::from_secs(r.wait_secs);
    match r.parsed_addresses(&cmdline.all(RDMA_ADDR_KEY)) {
        Ok(list) => {
            for (dev, address, netmask) in list {
                if net::wait_for_interface(Some(&dev), wait).is_none() {
                    say!("rdma: no interface {dev}");
                    continue;
                }
                let lease =
                    Lease { address: Some(address), netmask: Some(netmask), ..Lease::default() };
                apply_lease(&dev, &lease, "rdma");
            }
        }
        Err(e) => say!("{e}"),
    }
    let mut wanted = Vec::new();
    for (name, dev) in r.soft_roce_links() {
        if net::wait_for_interface(Some(&dev), wait).is_none() {
            say!("rdma: no interface {dev} for {name}");
            continue;
        }
        let _ = net::link_up(&dev);
        match rdma::add_link(&name, &dev, "rxe") {
            Ok(()) => say!("rdma: soft RoCE {name} on {dev}"),
            Err(e) if e.raw_os_error() == Some(libc::EEXIST) => {}
            Err(e) => {
                say!("rdma: soft RoCE {name} on {dev}: {e}");
                continue;
            }
        }
        wanted.push(name);
    }
    let class = Path::new("/sys/class/infiniband");
    let ports = rdma::wait_active(class, &wanted, wait);
    for p in &ports {
        say!("rdma: {}", rdma::describe(p));
    }
    let active = ports.iter().filter(|p| p.active() && !p.ipv4_gids.is_empty()).count();
    say!("rdma: {active} of {} ports active with an IPv4 GID", ports.len());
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

fn mount_data(settings: &Settings) -> Option<PathBuf> {
    let data = settings.data.as_ref()?;
    let wait = Duration::from_secs(data.wait_secs);
    let found = match (&data.device, &data.label) {
        (Some(dev), _) => system::wait_for_path(dev, wait).then(|| {
            let kind = disks::read_head(dev)
                .ok()
                .and_then(|h| disks::probe(&h))
                .map(|f| f.kind)
                .unwrap_or("ext4");
            (dev.clone(), kind)
        }),
        (None, Some(label)) => disks::wait_for_label(label, wait).map(|(dev, fs)| (dev, fs.kind)),
        (None, None) => None,
    };
    let Some((device, probed)) = found else {
        let what = data
            .device
            .as_ref()
            .map(|d| d.display().to_string())
            .or(data.label.as_ref().map(|l| format!("labelled {l}")))
            .unwrap_or_default();
        say!("data disk {what} not found, running from the image only");
        return None;
    };
    let fstype = if data.fstype == "auto" { probed.to_string() } else { data.fstype.clone() };
    if fstype.starts_with("ext") {
        let started = Instant::now();
        match std::process::Command::new(&data.e2fsck).arg("-p").arg(&device).status() {
            Ok(s) => match system::fsck_status(s.code().unwrap_or(8)) {
                Ok(how) => say!(
                    "data disk {} checked: {how} in {} ms",
                    device.display(),
                    started.elapsed().as_millis()
                ),
                Err(e) => {
                    say!("data disk {}: {e}, not mounting it", device.display());
                    return None;
                }
            },
            Err(e) => say!(
                "data disk {}: {} {e}, mounting unchecked",
                device.display(),
                data.e2fsck.display()
            ),
        }
    }
    let source = device.to_string_lossy();
    match system::mount(&source, &data.mount, &fstype, libc::MS_NOSUID | libc::MS_NODEV, "") {
        Ok(()) => {
            say!("data disk {source} ({fstype}) mounted on {}", data.mount.display());
            if !data.layout {
                return None;
            }
            let paths = DataPaths::under(&data.mount);
            for e in system::ensure_dirs(&paths.dirs()) {
                say!("data disk: {e}");
            }
            Some(data.mount.clone())
        }
        Err(e) => {
            say!("data disk {source}: {e}");
            None
        }
    }
}

fn write_config(
    settings: &Settings,
    cmdline: &Cmdline,
    data: Option<&Path>,
    device: Option<&str>,
    decode_cpu: Option<usize>,
) -> Option<(PathBuf, toml::Table)> {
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
    let paths = data.map(DataPaths::under);
    let mut table = paths.as_ref().map(DataPaths::layer).unwrap_or_default();
    match layers::layered(&files, &keys) {
        Ok(t) => layers::merge(&mut table, t),
        Err(e) => {
            say!("config: {e}");
            return None;
        }
    };
    if let Some(p) = &paths {
        p.place_jit_cache(&mut table);
    }
    if let Some(cpu) = decode_cpu {
        match isolate::place(&mut table, cpu) {
            None => say!(
                "decode thread on cpu {cpu} (isolated {:?}, nohz_full {:?})",
                isolate::isolated(),
                isolate::nohz_full()
            ),
            Some(set) => say!("decode thread on cpu {set} from the config"),
        }
    }
    let mut names: Vec<&str> = files.iter().map(|(n, _)| n.as_str()).collect();
    if paths.is_some() {
        names.insert(0, "data disk paths");
    }
    say!("config from {} with {} command line keys", names.join(", "), keys.len());
    let out = &settings.run_config;
    if let Some(dir) = out.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Err(e) = std::fs::write(out, table.to_string()) {
        say!("config {}: {e}", out.display());
        return None;
    }
    Some((out.clone(), table))
}

pub fn watch_ready(port: u16, started: f64, live: Arc<AtomicBool>) {
    std::thread::spawn(move || {
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
        while live.load(Ordering::SeqCst) {
            if answers(addr, "/v1/models") {
                let now = crate::log::uptime();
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

pub fn shut_down(server: Option<libc::pid_t>, settings: &Settings) -> ! {
    stop_server(server, settings);
    finish(settings)
}

pub fn stop_server(server: Option<libc::pid_t>, settings: &Settings) {
    if let Some(pid) = server {
        say!("stopping server (pid {pid})");
        let started = Instant::now();
        if run::stop(pid, Duration::from_secs(settings.stop_grace_secs)) {
            say!("server stopped in {} ms", started.elapsed().as_millis());
        } else {
            say!("server killed after {} s", settings.stop_grace_secs);
        }
    }
}

pub fn finish(settings: &Settings) -> ! {
    if let Some(d) = &settings.data {
        system::unmount(&d.mount);
    }
    if REBOOT.load(Ordering::SeqCst) {
        say!("reboot");
        system::reboot()
    }
    say!("power off");
    system::power_off()
}

pub static REBOOT: AtomicBool = AtomicBool::new(false);

fn mount_esp(slots: &Slots) -> Option<PathBuf> {
    let wait = Duration::from_secs(slots.wait_secs);
    let by_uuid = efivar::read("LoaderDevicePartUUID")
        .and_then(|u| Guid::parse(&u))
        .and_then(|g| disks::wait_for_partuuid(g, wait));
    let device = by_uuid.or_else(|| {
        slots.esp_label.as_ref().and_then(|l| disks::wait_for_label(l, wait)).map(|(d, _)| d)
    });
    let Some(device) = device else {
        say!("slots: the boot partition was not found");
        return None;
    };
    let flags = libc::MS_NOSUID | libc::MS_NODEV | libc::MS_NOEXEC;
    match system::mount(&device.to_string_lossy(), &slots.esp_mount, "vfat", flags, "") {
        Ok(()) => Some(slots.esp_mount.clone()),
        Err(e) => {
            say!("slots: mount {}: {e}", device.display());
            None
        }
    }
}

fn mark_good(slots: &Slots, t: &trial::Trial) {
    let Some(esp) = mount_esp(slots) else { return };
    match trial::bless(&esp, t) {
        Ok(to) => say!(
            "slot {} marked good as {}",
            t.entry.file,
            to.strip_prefix(&esp).unwrap_or(&to).display()
        ),
        Err(e) => say!("slot {}: marking good failed: {e}", t.entry.file),
    }
    system::unmount(&esp);
}

fn start_trial(slots: &Slots, config: &toml::Table, port: u16) {
    let flags = libc::MS_NOSUID | libc::MS_NODEV | libc::MS_NOEXEC;
    if let Err(e) = system::mount("efivarfs", Path::new(efivar::EFIVARS), "efivarfs", flags, "") {
        say!("slots: efivarfs: {e}");
    }
    let selected = efivar::read("LoaderEntrySelected").unwrap_or_else(|| "unknown".into());
    let Some(t) = trial::current_in(Path::new(efivar::EFIVARS)) else {
        say!("slot {selected} is the good slot");
        return;
    };
    let required = trial::required_models(config);
    say!(
        "slot {} on trial ({} tries left): good once {} reports {:?} loaded within {} s",
        t.entry.file,
        t.entry.tries_left.unwrap_or(0),
        slots.health_path,
        required,
        slots.trial_secs
    );
    let slots = slots.clone();
    std::thread::spawn(move || {
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
        let started = Instant::now();
        match trial::watch(
            addr,
            &slots.health_path,
            &required,
            Duration::from_secs(slots.trial_secs),
            || true,
        ) {
            trial::Verdict::Good => {
                say!(
                    "slot {} healthy after {:.1} s",
                    t.entry.file,
                    started.elapsed().as_secs_f64()
                );
                mark_good(&slots, &t);
            }
            trial::Verdict::Failed => {
                say!(
                    "slot {} not healthy within {} s, leaving it unmarked",
                    t.entry.file,
                    slots.trial_secs
                );
                if slots.reboot_on_failure {
                    REBOOT.store(true, Ordering::SeqCst);
                    unsafe { libc::kill(libc::getpid(), libc::SIGTERM) };
                }
            }
        }
    });
}

pub struct Prepared {
    pub settings: Settings,
    pub config: PathBuf,
    pub table: toml::Table,
    pub port: u16,
    pub decode_cpu: Option<usize>,
    pub gpus: Vec<std::fs::File>,
}

pub fn prepare() -> Prepared {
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
    let gpus = bring_up_gpus(&settings);
    let _ = system::set_hostname(&settings.hostname);
    let device = bring_up_network(&settings, &cmdline);
    bring_up_rdma(&settings, &cmdline);
    let data = mount_data(&settings);
    if !system::is_mount_point(&settings.home) {
        match system::mount(
            "tmpfs",
            &settings.home,
            "tmpfs",
            libc::MS_NOSUID | libc::MS_NODEV,
            "mode=0755",
        ) {
            Ok(()) => say!(
                "{} is a tmpfs, nothing written there survives a reboot",
                settings.home.display()
            ),
            Err(e) => say!("{}: {e}", settings.home.display()),
        }
    }
    let decode_cpu = isolate::decode_cpu(&isolate::isolated());
    let Some((config, table)) =
        write_config(&settings, &cmdline, data.as_deref(), device.as_deref(), decode_cpu)
    else {
        say!("no usable config, waiting for power off");
        loop {
            if next_signal(Duration::from_secs(3600)).is_some_and(|s| STOP.contains(&s)) {
                shut_down(None, &settings);
            }
            reap();
        }
    };
    let port = layers::bind_port(&table);
    if let Some(from) = &settings.kernels {
        let to = kernels::jit_cache_dir(&table, &settings.home);
        let started = Instant::now();
        match kernels::seed(from, &to) {
            Ok(s) => say!(
                "prebuilt kernels: {} copied ({} bytes), {} already in {} ({} ms)",
                s.copied,
                s.bytes,
                s.present,
                to.display(),
                started.elapsed().as_millis()
            ),
            Err(e) => say!("prebuilt kernels {} to {}: {e}", from.display(), to.display()),
        }
    }
    match system::remount_root_read_only() {
        Ok(()) => say!("root is read only"),
        Err(e) => say!("root stays writable: {e}"),
    }
    if let Some(slots) = &settings.slots {
        start_trial(slots, &table, port);
    }
    Prepared { settings, config, table, port, decode_cpu, gpus }
}

pub fn supervise(p: Prepared) -> ! {
    let Prepared { settings, config, port, .. } = p;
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
                launched_at = crate::log::uptime();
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
