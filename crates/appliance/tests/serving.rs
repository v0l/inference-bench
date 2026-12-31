#![cfg(target_os = "linux")]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const LINE: &str = "appliance-init [ 7.1] serving on port 8080 at 7.123 s after kernel start (1.000 s after launch)";

fn scripts() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts")
}

fn serving_seconds(setup: &str, timeout: u32) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let script = format!("set -euo pipefail\nsource \"$1\"\nlog=$2\nline='{LINE}'\n{setup}\nserving=$(serving_seconds \"$log\" {timeout}) || {{ echo missing; exit 3; }}\necho \"$serving\"\n");
    Command::new("bash").args(["-c", &script, "bash"]).arg(scripts().join("qemu-serving.sh")).arg(dir.path().join("console.log")).output().unwrap()
}

#[test]
fn a_serving_line_logged_after_the_host_probe_is_waited_for() {
    let out = serving_seconds("sleep 20 >/dev/null & qemu_pid=$!\ntrap 'kill $qemu_pid' EXIT\n: >\"$log\"\n(sleep 0.5; echo \"$line\" >>\"$log\") >/dev/null &", 10);
    assert_eq!(String::from_utf8_lossy(&out.stdout), "7.123\n", "{out:?}");
    assert!(out.status.success());
}

#[test]
fn a_serving_line_is_read_after_qemu_has_exited() {
    let out = serving_seconds("qemu_pid=\necho \"$line\" >\"$log\"", 10);
    assert_eq!(String::from_utf8_lossy(&out.stdout), "7.123\n", "{out:?}");
}

#[test]
fn a_missing_serving_line_reaches_the_failure_message() {
    for setup in ["qemu_pid=\n: >\"$log\"", "sleep 20 >/dev/null & qemu_pid=$!\ntrap 'kill $qemu_pid' EXIT\n: >\"$log\""] {
        let out = serving_seconds(setup, 1);
        assert_eq!(String::from_utf8_lossy(&out.stdout), "missing\n", "{out:?}");
        assert_eq!(out.status.code(), Some(3));
    }
}

#[test]
fn every_script_reads_the_serving_line_through_the_shared_wait() {
    let own: Vec<_> = std::fs::read_dir(scripts())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| std::fs::read_to_string(p).unwrap().contains("serving on port"))
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(own, ["qemu-serving.sh"]);
}
