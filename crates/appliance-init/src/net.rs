use std::ffi::CString;
use std::io;
use std::net::Ipv4Addr;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq)]
pub enum IpArg {
    Off,
    Dhcp { device: Option<String> },
    Static(Lease),
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Lease {
    pub device: Option<String>,
    pub address: Option<Ipv4Addr>,
    pub netmask: Option<Ipv4Addr>,
    pub gateway: Option<Ipv4Addr>,
    pub dns: Vec<Ipv4Addr>,
    pub hostname: Option<String>,
    pub server: Option<Ipv4Addr>,
    pub lease_secs: Option<u32>,
}

fn field(parts: &[&str], i: usize) -> Option<String> {
    parts.get(i).filter(|s| !s.is_empty()).map(|s| s.to_string())
}

fn addr(parts: &[&str], i: usize) -> Result<Option<Ipv4Addr>, String> {
    field(parts, i)
        .map(|s| s.parse().map_err(|_| format!("ip=: {s} is not an IPv4 address")))
        .transpose()
}

impl IpArg {
    pub fn parse(arg: Option<&str>) -> Result<Self, String> {
        let Some(arg) = arg else { return Ok(IpArg::Dhcp { device: None }) };
        match arg {
            "off" | "none" => return Ok(IpArg::Off),
            "" | "dhcp" | "on" | "any" | "both" | "bootp" | "rarp" => {
                return Ok(IpArg::Dhcp { device: None });
            }
            _ => {}
        }
        let parts: Vec<&str> = arg.split(':').collect();
        let device = field(&parts, 5);
        let auto = field(&parts, 6).unwrap_or_else(|| "off".into());
        let address = addr(&parts, 0)?;
        if address.is_none() || !matches!(auto.as_str(), "off" | "none") {
            return Ok(IpArg::Dhcp { device });
        }
        let dns = [addr(&parts, 7)?, addr(&parts, 8)?].into_iter().flatten().collect();
        Ok(IpArg::Static(Lease {
            device,
            address,
            netmask: addr(&parts, 3)?,
            gateway: addr(&parts, 2)?,
            dns,
            hostname: field(&parts, 4),
            server: addr(&parts, 1)?,
            lease_secs: None,
        }))
    }
}

pub fn default_mask(a: Ipv4Addr) -> Ipv4Addr {
    match a.octets()[0] {
        0..=127 => Ipv4Addr::new(255, 0, 0, 0),
        128..=191 => Ipv4Addr::new(255, 255, 0, 0),
        _ => Ipv4Addr::new(255, 255, 255, 0),
    }
}

pub fn resolv_conf(dns: &[Ipv4Addr]) -> String {
    dns.iter().map(|d| format!("nameserver {d}\n")).collect()
}

pub fn interfaces() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir("/sys/class/net")
        .map(|d| d.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect())
        .unwrap_or_default();
    names.retain(|n| n != "lo");
    names.sort();
    names
}

pub fn wait_for_interface(wanted: Option<&str>, wait: Duration) -> Option<String> {
    let until = Instant::now() + wait;
    loop {
        let names = interfaces();
        let hit = match wanted {
            Some(w) => names.into_iter().find(|n| n == w),
            None => names.into_iter().next(),
        };
        if hit.is_some() || Instant::now() >= until {
            return hit;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn ifreq(name: &str) -> io::Result<libc::ifreq> {
    let mut req: libc::ifreq = unsafe { std::mem::zeroed() };
    let bytes = name.as_bytes();
    if bytes.len() >= req.ifr_name.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "interface name too long"));
    }
    for (d, s) in req.ifr_name.iter_mut().zip(bytes) {
        *d = *s as libc::c_char;
    }
    Ok(req)
}

fn sockaddr(a: Ipv4Addr) -> libc::sockaddr {
    let sin = libc::sockaddr_in {
        sin_family: libc::AF_INET as libc::sa_family_t,
        sin_port: 0,
        sin_addr: libc::in_addr { s_addr: u32::from(a).to_be() },
        sin_zero: [0; 8],
    };
    unsafe { std::mem::transmute::<libc::sockaddr_in, libc::sockaddr>(sin) }
}

struct Ctl(libc::c_int);

impl Ctl {
    fn open() -> io::Result<Self> {
        let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM | libc::SOCK_CLOEXEC, 0) };
        if fd < 0 { Err(io::Error::last_os_error()) } else { Ok(Ctl(fd)) }
    }

    fn ioctl<T>(&self, req: libc::c_ulong, arg: &mut T) -> io::Result<()> {
        let r = unsafe { libc::ioctl(self.0, req as _, arg as *mut T) };
        if r < 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
    }
}

impl Drop for Ctl {
    fn drop(&mut self) {
        unsafe { libc::close(self.0) };
    }
}

pub fn link_up(name: &str) -> io::Result<()> {
    let ctl = Ctl::open()?;
    let mut req = ifreq(name)?;
    ctl.ioctl(libc::SIOCGIFFLAGS, &mut req)?;
    unsafe { req.ifr_ifru.ifru_flags |= (libc::IFF_UP | libc::IFF_RUNNING) as libc::c_short };
    ctl.ioctl(libc::SIOCSIFFLAGS, &mut req)
}

pub fn configure(name: &str, lease: &Lease) -> io::Result<()> {
    let ctl = Ctl::open()?;
    let address =
        lease.address.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "no address"))?;
    let mut req = ifreq(name)?;
    req.ifr_ifru.ifru_addr = sockaddr(address);
    ctl.ioctl(libc::SIOCSIFADDR, &mut req)?;
    let mut req = ifreq(name)?;
    req.ifr_ifru.ifru_netmask = sockaddr(lease.netmask.unwrap_or_else(|| default_mask(address)));
    ctl.ioctl(libc::SIOCSIFNETMASK, &mut req)?;
    link_up(name)?;
    if let Some(gw) = lease.gateway {
        let dev = CString::new(name)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "bad name"))?;
        let mut rt: libc::rtentry = unsafe { std::mem::zeroed() };
        rt.rt_dst = sockaddr(Ipv4Addr::UNSPECIFIED);
        rt.rt_genmask = sockaddr(Ipv4Addr::UNSPECIFIED);
        rt.rt_gateway = sockaddr(gw);
        rt.rt_flags = libc::RTF_UP | libc::RTF_GATEWAY;
        rt.rt_dev = dev.as_ptr() as *mut libc::c_char;
        match ctl.ioctl(libc::SIOCADDRT, &mut rt) {
            Err(e) if e.raw_os_error() != Some(libc::EEXIST) => return Err(e),
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_ip_argument_forms() {
        assert_eq!(IpArg::parse(None), Ok(IpArg::Dhcp { device: None }));
        assert_eq!(IpArg::parse(Some("off")), Ok(IpArg::Off));
        assert_eq!(IpArg::parse(Some("dhcp")), Ok(IpArg::Dhcp { device: None }));
        assert_eq!(
            IpArg::parse(Some(":::::eth1:dhcp")),
            Ok(IpArg::Dhcp { device: Some("eth1".into()) })
        );
        let s =
            IpArg::parse(Some("10.0.2.15::10.0.2.2:255.255.255.0:box:eth0:off:10.0.2.3")).unwrap();
        assert_eq!(
            s,
            IpArg::Static(Lease {
                device: Some("eth0".into()),
                address: Some(Ipv4Addr::new(10, 0, 2, 15)),
                netmask: Some(Ipv4Addr::new(255, 255, 255, 0)),
                gateway: Some(Ipv4Addr::new(10, 0, 2, 2)),
                dns: vec![Ipv4Addr::new(10, 0, 2, 3)],
                hostname: Some("box".into()),
                server: None,
                lease_secs: None,
            })
        );
        assert!(IpArg::parse(Some("10.0.2.x::::::off")).is_err());
    }

    #[test]
    fn a_missing_netmask_falls_back_to_the_class_mask() {
        assert_eq!(default_mask(Ipv4Addr::new(10, 0, 2, 15)), Ipv4Addr::new(255, 0, 0, 0));
        assert_eq!(default_mask(Ipv4Addr::new(192, 168, 1, 2)), Ipv4Addr::new(255, 255, 255, 0));
        assert_eq!(resolv_conf(&[Ipv4Addr::new(1, 1, 1, 1)]), "nameserver 1.1.1.1\n");
    }
}
