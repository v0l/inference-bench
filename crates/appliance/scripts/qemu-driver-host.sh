#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/qemu-lib.sh"
port=${IB_QEMU_PORT:-18084}
boot_timeout=${IB_QEMU_TIMEOUT:-120}

echo "== build"
(cd "$repo" && cargo build --release -p inference-bench-appliance &&
    cargo build --release -p inference-bench-server --features driver-host)
(cd "$repo" && "$target/release/appliance" build crates/appliance/qemu/driver-host.toml \
    --var kernel="$kernel" --var release="$release" --var e2fsck="$e2fsck" \
    --var server="$target/release/inference-bench-server" \
    --var config="$repo/crates/appliance/qemu/server.toml" \
    --var fixture="$fixture" --var stub="$stub" --var version=1 \
    --var libdir="${IB_VERBS_LIBDIR:-/usr/lib/x86_64-linux-gnu}" --var driver_dir="${IB_VERBS_DRIVERS:-/etc/libibverbs.d}" \
    --var out="$work/out") | tee "$work/build.txt"

mkdir -p "$work/esp/EFI/BOOT" "$work/data"
cp "$work/out/inference-bench.efi" "$work/esp/EFI/BOOT/BOOTX64.EFI"
cp "$repo/crates/appliance/qemu/data-server.toml" "$work/data/server.toml"
key=$(sed -n 's/^api_keys = \["\(.*\)"\]/\1/p' "$work/data/server.toml")
truncate -s 64M "$work/data.img"
"$mkfs_ext4" -q -F -L ib-data -d "$work/data" "$work/data.img" || die "mkfs.ext4 failed"

boot() {
    cp "$ovmf_vars" "$work/vars.fd"
    : >"$work/console.log"
    "$qemu" -enable-kvm -cpu host -smp 2 -m 2048 -machine q35 \
        -display none -vga none -serial "file:$work/console.log" -monitor "unix:$work/mon,server,nowait" \
        -drive "if=pflash,format=raw,readonly=on,file=$ovmf_code" \
        -drive "if=pflash,format=raw,file=$work/vars.fd" \
        -drive "file=$work/data.img,format=raw,if=virtio" \
        -drive "file=fat:$work/esp,format=raw,if=virtio,readonly=on" \
        -netdev "user,id=n0,hostfwd=tcp:127.0.0.1:$port-:8080" -device virtio-net-pci,netdev=n0 \
        -no-reboot &
    qemu_pid=$!
}
console() { grep -a "$@" "$work/console.log"; }

echo "== boot: the server is pid 1"
start=$(date +%s.%N)
boot
wait_models "$port" "$key" "$boot_timeout" 1
ready=$(date +%s.%N)
transcribe_check "$port" "$key"
for _ in $(seq 50); do console -q "user processes:" && break; sleep 0.1; done
console "started as pid\|user processes:\|decode thread on cpu\|driver host:" | tee "$work/pid1.txt"
console -q "appliance-init .* started as pid 1\b" || die "the server did not start as pid 1"
console -q "user processes: 1 (1 /init)" || die "a process other than pid 1 runs: $(console 'user processes:')"
console -q "decode thread on cpu 1 (isolated \[1\], nohz_full \[1\])" || die "isolcpus=1 did not reach decode_cpu"
console -q "driver host: serving in pid 1, decode cpu Some(1)" || die "the driver host did not take the isolated cpu"
console "rdma: " | tee -a "$work/pid1.txt"
console -q "appliance-init .* rdma: rxe0/1 ACTIVE Ethernet on eth0 gids \[10.0.2.15\]" || die "the driver host did not bring up soft RoCE: $(console 'rdma')"
serving=$(console -o 'serving on port [0-9]* at [0-9.]* s' | head -1 | awk '{print $6}')
[ -n "$serving" ] || die "no serving line"

echo "== power off"
power_off
console -q "appliance-init .* signal 15: stopping\|appliance-init .* signal 30: stopping" || die "pid 1 did not stop on the ACPI power button"
console -q "appliance-init .* power off" || die "pid 1 did not power off"

echo "== crash: a config the server refuses reboots the box"
printf 'max_concurrent = 0\n' >>"$work/data/server.toml"
"$mkfs_ext4" -q -F -L ib-data -d "$work/data" "$work/data.img" || die "mkfs.ext4 failed"
boot
for _ in $(seq $((boot_timeout * 10))); do kill -0 "$qemu_pid" 2>/dev/null || break; sleep 0.1; done
kill -0 "$qemu_pid" 2>/dev/null && die "the guest did not reboot after the crash"
wait "$qemu_pid" || true
qemu_pid=
console "driver host crashed\|appliance-init \[ *[0-9.]*\] reboot" | tee "$work/crash.txt"
console -q "driver host crashed: server returned: .*max_concurrent must be at least 1; rebooting in 3 s" || die "the crash was not logged to the console"
console -q "appliance-init \[ *[0-9.]*\] reboot" || die "pid 1 did not reboot"

echo "== result"
grep "^initramfs_bytes\|^uki_bytes\|^unpacked_bytes" "$work/build.txt"
echo "kernel_start_to_serving_s $serving"
awk -v a="$start" -v b="$ready" 'BEGIN { printf "host_qemu_start_to_models_s %.3f\n", b - a }'
echo PASS
