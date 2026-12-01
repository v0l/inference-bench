#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/qemu-lib.sh"
port=${IB_QEMU_PORT:-18082}
boot_timeout=${IB_QEMU_TIMEOUT:-120}
mkfs_xfs=${IB_MKFS_XFS:-$(tool mkfs.xfs xfsprogs)}

build_binaries
(cd "$repo" && "$target/release/appliance" build crates/appliance/qemu/tiny-whisper.toml \
    --var kernel="$kernel" \
    --var release="$release" \
    --var init="$target/release/appliance-init" \
    --var e2fsck="$e2fsck" \
    --var server="$target/release/inference-bench-server" \
    --var config="$repo/crates/appliance/qemu/server.toml" \
    --var fixture="$fixture" \
    --var stub="$stub" \
    --var version=1 \
    --var server_args='[]' \
    --var trial_secs=60 \
    --var out="$work/out") >"$work/build.txt"

mkdir -p "$work/esp/EFI/BOOT" "$work/data"
cp "$work/out/inference-bench.efi" "$work/esp/EFI/BOOT/BOOTX64.EFI"
cp "$ovmf_vars" "$work/vars.fd"
cp "$repo/crates/appliance/qemu/data-server.toml" "$work/data/server.toml"
key=$(sed -n 's/^api_keys = \["\(.*\)"\]/\1/p' "$work/data/server.toml")
printf '/dev/null\n0 0\nd--755 0 0\nserver.toml ---644 0 0 %s\n$\n' "$work/data/server.toml" >"$work/data.proto"
truncate -s 320M "$work/data.img"
"$mkfs_xfs" -q -f -L ib-data -p "$work/data.proto" "$work/data.img" || die "mkfs.xfs failed"

echo "== boot on an xfs data disk"
"$qemu" -enable-kvm -cpu host -smp 2 -m 2048 -machine q35 \
    -display none -vga none -serial "file:$work/console.log" -monitor "unix:$work/mon,server,nowait" \
    -drive "if=pflash,format=raw,readonly=on,file=$ovmf_code" \
    -drive "if=pflash,format=raw,file=$work/vars.fd" \
    -drive "file=$work/data.img,format=raw,if=virtio" \
    -drive "file=fat:$work/esp,format=raw,if=virtio,readonly=on" \
    -netdev "user,id=n0,hostfwd=tcp:127.0.0.1:$port-:8080" -device virtio-net-pci,netdev=n0 \
    -no-reboot &
qemu_pid=$!
wait_models "$port" "$key" "$boot_timeout" 1
[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/v1/models")" = 401 ] || die "the api key on the xfs data disk was not applied"
transcribe_check "$port" "$key"
power_off
grep -aq "appliance-init .* data disk /dev/vd[a-z] (xfs) mounted on /var/lib/inference-bench" "$work/console.log" || die "the xfs data disk was not mounted by its label"
echo PASS
