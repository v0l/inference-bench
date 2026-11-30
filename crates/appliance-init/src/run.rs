use std::time::{Duration, Instant};

use crate::supervise::{Backoff, Launch};

pub const STOP: [libc::c_int; 3] = [libc::SIGTERM, libc::SIGINT, libc::SIGPWR];
const HANDLED: [libc::c_int; 5] =
    [libc::SIGCHLD, libc::SIGTERM, libc::SIGINT, libc::SIGPWR, libc::SIGUSR1];

fn signal_set() -> libc::sigset_t {
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        for s in HANDLED {
            libc::sigaddset(&mut set, s);
        }
        set
    }
}

pub fn block_signals() {
    let set = signal_set();
    unsafe { libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut()) };
}

pub fn next_signal(wait: Duration) -> Option<libc::c_int> {
    let set = signal_set();
    let ts = libc::timespec {
        tv_sec: wait.as_secs() as libc::time_t,
        tv_nsec: wait.subsec_nanos() as libc::c_long,
    };
    let s = unsafe { libc::sigtimedwait(&set, std::ptr::null_mut(), &ts) };
    (s > 0).then_some(s)
}

pub fn reap() -> Vec<(libc::pid_t, libc::c_int)> {
    let mut out = Vec::new();
    loop {
        let mut status = 0;
        let pid = unsafe { libc::waitpid(-1, &mut status, libc::WNOHANG) };
        if pid <= 0 {
            return out;
        }
        out.push((pid, status));
    }
}

pub fn describe(status: libc::c_int) -> String {
    if libc::WIFEXITED(status) {
        format!("exit code {}", libc::WEXITSTATUS(status))
    } else if libc::WIFSIGNALED(status) {
        format!("signal {}", libc::WTERMSIG(status))
    } else {
        format!("status {status}")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Started { pid: libc::pid_t },
    StartFailed { error: String, retry_in: Duration },
    Exited { pid: libc::pid_t, status: libc::c_int, ran: Duration, restart_in: Duration },
    RestartRequested { pid: libc::pid_t },
}

pub fn run(
    launch: &Launch,
    backoff: &mut Backoff,
    mut on: impl FnMut(&Event) -> bool,
) -> Option<libc::pid_t> {
    let mut server: Option<(libc::pid_t, Instant)> = None;
    let mut restart_at = Some(Instant::now());
    loop {
        if let Some(at) = restart_at
            && Instant::now() >= at
        {
            restart_at = None;
            let event = match launch.spawn() {
                Ok(pid) => {
                    server = Some((pid, Instant::now()));
                    Event::Started { pid }
                }
                Err(e) => {
                    let retry_in = backoff.after_exit(Duration::ZERO);
                    restart_at = Some(Instant::now() + retry_in);
                    Event::StartFailed { error: e.to_string(), retry_in }
                }
            };
            if !on(&event) {
                return server.map(|s| s.0);
            }
        }
        let wait = restart_at
            .map(|at| at.saturating_duration_since(Instant::now()))
            .unwrap_or(Duration::from_secs(3600));
        match next_signal(wait) {
            Some(s) if STOP.contains(&s) => return server.map(|s| s.0),
            Some(libc::SIGUSR1) => {
                if let Some((pid, _)) = server {
                    unsafe { libc::kill(pid, libc::SIGTERM) };
                    if !on(&Event::RestartRequested { pid }) {
                        return Some(pid);
                    }
                }
            }
            _ => {}
        }
        for (pid, status) in reap() {
            let Some((spid, since)) = server else { continue };
            if spid != pid {
                continue;
            }
            let ran = since.elapsed();
            let restart_in = backoff.after_exit(ran);
            server = None;
            restart_at = Some(Instant::now() + restart_in);
            if !on(&Event::Exited { pid, status, ran, restart_in }) {
                return None;
            }
        }
    }
}

pub fn stop(pid: libc::pid_t, grace: Duration) -> bool {
    unsafe { libc::kill(pid, libc::SIGTERM) };
    let until = Instant::now() + grace;
    while Instant::now() < until {
        if reap().iter().any(|(p, _)| *p == pid) {
            return true;
        }
        next_signal(Duration::from_millis(20));
    }
    unsafe { libc::kill(pid, libc::SIGKILL) };
    let mut status = 0;
    unsafe { libc::waitpid(pid, &mut status, 0) };
    false
}
