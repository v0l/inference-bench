use std::io;
use std::net::{Ipv4Addr, SocketAddrV4, UdpSocket};
use std::os::fd::AsRawFd;
use std::time::{Duration, Instant};

use crate::net::Lease;

const MAGIC: [u8; 4] = [99, 130, 83, 99];
pub const DISCOVER: u8 = 1;
pub const OFFER: u8 = 2;
pub const REQUEST: u8 = 3;
pub const ACK: u8 = 5;
pub const NAK: u8 = 6;

pub fn packet(
    kind: u8,
    xid: u32,
    mac: [u8; 6],
    requested: Option<(Ipv4Addr, Ipv4Addr)>,
) -> Vec<u8> {
    let mut p = vec![0u8; 240];
    p[0] = 1;
    p[1] = 1;
    p[2] = 6;
    p[4..8].copy_from_slice(&xid.to_be_bytes());
    p[10] = 0x80;
    p[28..34].copy_from_slice(&mac);
    p[236..240].copy_from_slice(&MAGIC);
    p.extend([53, 1, kind]);
    p.extend([61, 7, 1]);
    p.extend(mac);
    if let Some((addr, server)) = requested {
        p.extend([50, 4]);
        p.extend(addr.octets());
        p.extend([54, 4]);
        p.extend(server.octets());
    }
    p.extend([55, 5, 1, 3, 6, 12, 51]);
    p.push(255);
    p
}

pub fn parse(reply: &[u8], xid: u32) -> Option<(u8, Lease)> {
    if reply.len() < 240
        || reply[0] != 2
        || reply[4..8] != xid.to_be_bytes()
        || reply[236..240] != MAGIC
    {
        return None;
    }
    let ip = |b: &[u8]| (b.len() >= 4).then(|| Ipv4Addr::new(b[0], b[1], b[2], b[3]));
    let mut lease = Lease { address: ip(&reply[16..20]), ..Lease::default() };
    let mut kind = 0;
    let mut i = 240;
    while i < reply.len() {
        let code = reply[i];
        if code == 255 {
            break;
        }
        if code == 0 {
            i += 1;
            continue;
        }
        let len = *reply.get(i + 1)? as usize;
        let v = reply.get(i + 2..i + 2 + len)?;
        match code {
            53 => kind = *v.first()?,
            1 => lease.netmask = ip(v),
            3 => lease.gateway = ip(v),
            6 => lease.dns = v.as_chunks::<4>().0.iter().filter_map(|c| ip(c)).collect(),
            12 => lease.hostname = Some(String::from_utf8_lossy(v).into_owned()),
            51 => {
                lease.lease_secs = (len == 4).then(|| u32::from_be_bytes([v[0], v[1], v[2], v[3]]))
            }
            54 => lease.server = ip(v),
            _ => {}
        }
        i += 2 + len;
    }
    (kind != 0).then_some((kind, lease))
}

pub fn mac(device: &str) -> io::Result<[u8; 6]> {
    let text = std::fs::read_to_string(format!("/sys/class/net/{device}/address"))?;
    let mut out = [0u8; 6];
    let bytes: Vec<u8> =
        text.trim().split(':').filter_map(|h| u8::from_str_radix(h, 16).ok()).collect();
    if bytes.len() != 6 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("bad MAC {text:?}")));
    }
    out.copy_from_slice(&bytes);
    Ok(out)
}

fn xid() -> u32 {
    let mut b = [0u8; 4];
    if std::fs::File::open("/dev/urandom")
        .and_then(|mut f| io::Read::read_exact(&mut f, &mut b))
        .is_err()
    {
        b = (crate::log::uptime().to_bits() as u32).to_le_bytes();
    }
    u32::from_le_bytes(b)
}

fn socket(device: &str) -> io::Result<UdpSocket> {
    let sock = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 68))?;
    sock.set_broadcast(true)?;
    let name = device.as_bytes();
    let r = unsafe {
        libc::setsockopt(
            sock.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_BINDTODEVICE,
            name.as_ptr().cast(),
            name.len() as libc::socklen_t,
        )
    };
    if r < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(sock)
}

fn exchange(
    sock: &UdpSocket,
    out: &[u8],
    xid: u32,
    want: &[u8],
    until: Instant,
) -> io::Result<Option<(u8, Lease)>> {
    let to = SocketAddrV4::new(Ipv4Addr::BROADCAST, 67);
    let mut buf = [0u8; 1500];
    let mut wait = Duration::from_millis(250);
    while Instant::now() < until {
        sock.send_to(out, to)?;
        let resend = Instant::now() + wait;
        while Instant::now() < resend.min(until) {
            sock.set_read_timeout(Some(
                resend
                    .min(until)
                    .saturating_duration_since(Instant::now())
                    .max(Duration::from_millis(1)),
            ))?;
            match sock.recv_from(&mut buf) {
                Ok((n, _)) => {
                    if let Some((kind, lease)) = parse(&buf[..n], xid)
                        && want.contains(&kind)
                    {
                        return Ok(Some((kind, lease)));
                    }
                }
                Err(e)
                    if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) =>
                {
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        wait = (wait * 2).min(Duration::from_secs(4));
    }
    Ok(None)
}

pub fn lease(device: &str, timeout: Duration) -> io::Result<Lease> {
    let mac = mac(device)?;
    let sock = socket(device)?;
    let until = Instant::now() + timeout;
    let xid = xid();
    let timed_out = || io::Error::new(io::ErrorKind::TimedOut, "no DHCP answer");
    let (_, offer) = exchange(&sock, &packet(DISCOVER, xid, mac, None), xid, &[OFFER], until)?
        .ok_or_else(timed_out)?;
    let addr = offer
        .address
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "offer without an address"))?;
    let server = offer.server.unwrap_or(Ipv4Addr::BROADCAST);
    let (kind, mut ack) =
        exchange(&sock, &packet(REQUEST, xid, mac, Some((addr, server))), xid, &[ACK, NAK], until)?
            .ok_or_else(timed_out)?;
    if kind == NAK {
        return Err(io::Error::other("DHCP server refused the request"));
    }
    ack.device = Some(device.to_string());
    Ok(ack)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(kind: u8, xid: u32) -> Vec<u8> {
        let mut p = packet(kind, xid, [0x52, 0x54, 0, 0x12, 0x34, 0x56], None);
        p[0] = 2;
        p[16..20].copy_from_slice(&[10, 0, 2, 15]);
        p.truncate(240);
        p.extend([
            53, 1, kind, 0, 1, 4, 255, 255, 255, 0, 3, 4, 10, 0, 2, 2, 6, 8, 10, 0, 2, 3, 1, 1, 1,
            1, 51, 4, 0, 0, 0x0e, 0x10, 54, 4, 10, 0, 2, 2, 255,
        ]);
        p
    }

    #[test]
    fn a_discover_asks_for_a_broadcast_reply_with_the_client_mac() {
        let mac = [0x52, 0x54, 0, 0x12, 0x34, 0x56];
        let p = packet(DISCOVER, 0xdeadbeef, mac, None);
        assert_eq!(&p[..4], &[1, 1, 6, 0]);
        assert_eq!(&p[4..8], &0xdeadbeefu32.to_be_bytes());
        assert_eq!(p[10], 0x80);
        assert_eq!(&p[28..34], &mac);
        assert_eq!(&p[240..243], &[53, 1, DISCOVER]);
        assert_eq!(*p.last().unwrap(), 255);
        let r = packet(
            REQUEST,
            1,
            mac,
            Some((Ipv4Addr::new(10, 0, 2, 15), Ipv4Addr::new(10, 0, 2, 2))),
        );
        assert!(r.windows(6).any(|w| w == [50, 4, 10, 0, 2, 15]));
        assert!(r.windows(6).any(|w| w == [54, 4, 10, 0, 2, 2]));
    }

    #[test]
    fn an_ack_gives_address_mask_gateway_dns_and_lease_time() {
        let (kind, l) = parse(&reply(ACK, 7), 7).unwrap();
        assert_eq!(kind, ACK);
        assert_eq!(l.address, Some(Ipv4Addr::new(10, 0, 2, 15)));
        assert_eq!(l.netmask, Some(Ipv4Addr::new(255, 255, 255, 0)));
        assert_eq!(l.gateway, Some(Ipv4Addr::new(10, 0, 2, 2)));
        assert_eq!(l.dns, vec![Ipv4Addr::new(10, 0, 2, 3), Ipv4Addr::new(1, 1, 1, 1)]);
        assert_eq!(l.lease_secs, Some(3600));
        assert_eq!(l.server, Some(Ipv4Addr::new(10, 0, 2, 2)));
    }

    #[test]
    fn replies_for_another_transaction_or_truncated_are_ignored() {
        assert!(parse(&reply(OFFER, 7), 8).is_none());
        let mut cut = reply(OFFER, 7);
        cut.truncate(248);
        assert!(parse(&cut, 7).is_none());
        assert!(parse(&[0u8; 100], 7).is_none());
    }
}
