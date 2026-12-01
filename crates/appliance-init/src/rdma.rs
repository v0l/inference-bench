use std::io;
use std::net::Ipv4Addr;
use std::path::Path;
use std::time::{Duration, Instant};

const NETLINK_RDMA: libc::c_int = 20;
const RDMA_NL_NLDEV: u16 = 5;
const RDMA_NLDEV_CMD_NEWLINK: u16 = 3;
const RDMA_NLDEV_ATTR_DEV_NAME: u16 = 2;
const RDMA_NLDEV_ATTR_NDEV_NAME: u16 = 51;
const RDMA_NLDEV_ATTR_LINK_TYPE: u16 = 65;
const NLM_F_REQUEST: u16 = 1;
const NLM_F_ACK: u16 = 4;
const NLMSG_ERROR: u16 = 2;

pub fn newlink_type() -> u16 {
    (RDMA_NL_NLDEV << 10) + RDMA_NLDEV_CMD_NEWLINK
}

fn attr(out: &mut Vec<u8>, kind: u16, value: &str) {
    let len = 4 + value.len() + 1;
    out.extend_from_slice(&(len as u16).to_ne_bytes());
    out.extend_from_slice(&kind.to_ne_bytes());
    out.extend_from_slice(value.as_bytes());
    out.push(0);
    out.resize(out.len().next_multiple_of(4), 0);
}

pub fn newlink_message(name: &str, netdev: &str, link_type: &str, seq: u32) -> Vec<u8> {
    let mut body = Vec::new();
    attr(&mut body, RDMA_NLDEV_ATTR_DEV_NAME, name);
    attr(&mut body, RDMA_NLDEV_ATTR_NDEV_NAME, netdev);
    attr(&mut body, RDMA_NLDEV_ATTR_LINK_TYPE, link_type);
    let mut out = Vec::with_capacity(16 + body.len());
    out.extend_from_slice(&((16 + body.len()) as u32).to_ne_bytes());
    out.extend_from_slice(&newlink_type().to_ne_bytes());
    out.extend_from_slice(&(NLM_F_REQUEST | NLM_F_ACK).to_ne_bytes());
    out.extend_from_slice(&seq.to_ne_bytes());
    out.extend_from_slice(&0u32.to_ne_bytes());
    out.extend_from_slice(&body);
    out
}

pub fn ack_error(reply: &[u8], seq: u32) -> Result<(), io::Error> {
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "short netlink reply");
    let head = reply.get(..20).ok_or_else(bad)?;
    let kind = u16::from_ne_bytes([head[4], head[5]]);
    let got = u32::from_ne_bytes(head[8..12].try_into().unwrap());
    if kind != NLMSG_ERROR || got != seq {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("netlink reply type {kind} seq {got}"),
        ));
    }
    match i32::from_ne_bytes(head[16..20].try_into().unwrap()) {
        0 => Ok(()),
        e => Err(io::Error::from_raw_os_error(-e)),
    }
}

struct Socket(libc::c_int);

impl Drop for Socket {
    fn drop(&mut self) {
        unsafe { libc::close(self.0) };
    }
}

pub fn add_link(name: &str, netdev: &str, link_type: &str) -> io::Result<()> {
    let fd = unsafe {
        libc::socket(libc::AF_NETLINK, libc::SOCK_RAW | libc::SOCK_CLOEXEC, NETLINK_RDMA)
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let sock = Socket(fd);
    let tv = libc::timeval { tv_sec: 5, tv_usec: 0 };
    unsafe {
        libc::setsockopt(
            sock.0,
            libc::SOL_SOCKET,
            libc::SO_RCVTIMEO,
            &tv as *const _ as *const libc::c_void,
            std::mem::size_of::<libc::timeval>() as libc::socklen_t,
        )
    };
    let seq = 1;
    let msg = newlink_message(name, netdev, link_type, seq);
    let mut to: libc::sockaddr_nl = unsafe { std::mem::zeroed() };
    to.nl_family = libc::AF_NETLINK as libc::sa_family_t;
    let sent = unsafe {
        libc::sendto(
            sock.0,
            msg.as_ptr() as *const libc::c_void,
            msg.len(),
            0,
            &to as *const _ as *const libc::sockaddr,
            std::mem::size_of::<libc::sockaddr_nl>() as libc::socklen_t,
        )
    };
    if sent < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut buf = [0u8; 8192];
    let n = unsafe { libc::recv(sock.0, buf.as_mut_ptr() as *mut libc::c_void, buf.len(), 0) };
    if n < 0 {
        return Err(io::Error::last_os_error());
    }
    ack_error(&buf[..n as usize], seq)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Port {
    pub device: String,
    pub port: u32,
    pub state: String,
    pub link_layer: String,
    pub netdev: Option<String>,
    pub ipv4_gids: Vec<Ipv4Addr>,
}

impl Port {
    pub fn active(&self) -> bool {
        self.state.trim().ends_with("ACTIVE")
    }
}

pub fn ipv4_of_gid(gid: &str) -> Option<Ipv4Addr> {
    let hex: String = gid.trim().chars().filter(|c| *c != ':').collect();
    if hex.len() != 32 || !hex.starts_with("00000000000000000000ffff") {
        return None;
    }
    let v = u32::from_str_radix(&hex[24..], 16).ok()?;
    Some(Ipv4Addr::from(v))
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).map(|s| s.trim().to_string()).unwrap_or_default()
}

pub fn ports(class: &Path) -> Vec<Port> {
    let mut out = Vec::new();
    let Ok(devices) = std::fs::read_dir(class) else { return out };
    let mut devices: Vec<String> =
        devices.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    devices.sort();
    for device in devices {
        let dir = class.join(&device).join("ports");
        let Ok(list) = std::fs::read_dir(&dir) else { continue };
        let mut numbers: Vec<u32> =
            list.flatten().filter_map(|e| e.file_name().to_str()?.parse().ok()).collect();
        numbers.sort();
        for port in numbers {
            let p = dir.join(port.to_string());
            let mut gids = Vec::new();
            if let Ok(g) = std::fs::read_dir(p.join("gids")) {
                let mut idx: Vec<u32> =
                    g.flatten().filter_map(|e| e.file_name().to_str()?.parse().ok()).collect();
                idx.sort();
                for i in idx {
                    if let Some(a) = ipv4_of_gid(&read(&p.join("gids").join(i.to_string())))
                        && !gids.contains(&a)
                    {
                        gids.push(a);
                    }
                }
            }
            let netdev = std::fs::read_dir(p.join("gid_attrs/ndevs"))
                .ok()
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| read(&e.path()))
                .find(|n| !n.is_empty());
            out.push(Port {
                device: device.clone(),
                port,
                state: read(&p.join("state")),
                link_layer: read(&p.join("link_layer")),
                netdev,
                ipv4_gids: gids,
            });
        }
    }
    out
}

pub fn wait_active(class: &Path, wanted: &[String], wait: Duration) -> Vec<Port> {
    let until = Instant::now() + wait;
    loop {
        let found = ports(class);
        let ready = wanted
            .iter()
            .all(|w| found.iter().any(|p| &p.device == w && p.active() && !p.ipv4_gids.is_empty()));
        if ready || Instant::now() >= until {
            return found;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

pub fn raise_memlock(bytes: Option<u64>) -> io::Result<()> {
    let v = bytes.unwrap_or(libc::RLIM_INFINITY);
    let lim = libc::rlimit { rlim_cur: v, rlim_max: v };
    if unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &lim) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub fn describe(p: &Port) -> String {
    let gids: Vec<String> = p.ipv4_gids.iter().map(|a| a.to_string()).collect();
    format!(
        "{}/{} {} {} on {} gids [{}]",
        p.device,
        p.port,
        p.state.rsplit(' ').next().unwrap_or(&p.state),
        if p.link_layer.is_empty() { "?" } else { &p.link_layer },
        p.netdev.as_deref().unwrap_or("?"),
        gids.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_newlink_request_matches_what_rdma_link_add_sends() {
        let m = newlink_message("rxe0", "eth0", "rxe", 7);
        assert_eq!(newlink_type(), 5123);
        assert_eq!(m.len(), 16 + 12 + 12 + 8);
        assert_eq!(u32::from_ne_bytes(m[0..4].try_into().unwrap()) as usize, m.len());
        assert_eq!(u16::from_ne_bytes([m[4], m[5]]), 5123);
        assert_eq!(u16::from_ne_bytes([m[6], m[7]]), 5);
        assert_eq!(u32::from_ne_bytes(m[8..12].try_into().unwrap()), 7);
        assert_eq!(&m[16..28], &[9, 0, 2, 0, b'r', b'x', b'e', b'0', 0, 0, 0, 0]);
        assert_eq!(&m[28..40], &[9, 0, 51, 0, b'e', b't', b'h', b'0', 0, 0, 0, 0]);
        assert_eq!(&m[40..48], &[8, 0, 65, 0, b'r', b'x', b'e', 0]);
    }

    #[test]
    fn the_ack_carries_the_errno() {
        let mut ok = vec![0u8; 36];
        ok[4..6].copy_from_slice(&NLMSG_ERROR.to_ne_bytes());
        ok[8..12].copy_from_slice(&3u32.to_ne_bytes());
        assert!(ack_error(&ok, 3).is_ok());
        assert!(ack_error(&ok, 4).is_err());
        let mut exists = ok.clone();
        exists[16..20].copy_from_slice(&(-libc::EEXIST).to_ne_bytes());
        assert_eq!(ack_error(&exists, 3).unwrap_err().raw_os_error(), Some(libc::EEXIST));
        assert!(ack_error(&ok[..10], 3).is_err());
    }

    #[test]
    fn ports_are_read_from_sysfs_with_their_ipv4_gids() {
        let d = std::env::temp_dir().join(format!("ib-rdma-ports-{}", std::process::id()));
        let p = d.join("rxe0/ports/1");
        std::fs::create_dir_all(p.join("gids")).unwrap();
        std::fs::create_dir_all(p.join("gid_attrs/ndevs")).unwrap();
        std::fs::write(p.join("state"), "4: ACTIVE\n").unwrap();
        std::fs::write(p.join("link_layer"), "Ethernet\n").unwrap();
        std::fs::write(p.join("gids/0"), "fe80:0000:0000:0000:5054:00ff:fe12:3456\n").unwrap();
        std::fs::write(p.join("gids/1"), "0000:0000:0000:0000:0000:ffff:0a64:3c01\n").unwrap();
        std::fs::write(p.join("gids/2"), "0000:0000:0000:0000:0000:ffff:0a64:3c01\n").unwrap();
        std::fs::write(p.join("gid_attrs/ndevs/0"), "eth0\n").unwrap();
        let found = ports(&d);
        std::fs::remove_dir_all(&d).unwrap();
        assert_eq!(found.len(), 1);
        assert!(found[0].active());
        assert_eq!(found[0].ipv4_gids, vec![Ipv4Addr::new(10, 100, 60, 1)]);
        assert_eq!(describe(&found[0]), "rxe0/1 ACTIVE Ethernet on eth0 gids [10.100.60.1]");
        assert_eq!(
            ipv4_of_gid("0000:0000:0000:0000:0000:ffff:7f00:0001"),
            Some(Ipv4Addr::LOCALHOST)
        );
        assert_eq!(ipv4_of_gid("fe80:0000:0000:0000:5054:00ff:fe12:3456"), None);
    }
}
