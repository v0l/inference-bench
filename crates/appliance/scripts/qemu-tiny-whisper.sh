#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/qemu-lib.sh"
port=${IB_QEMU_PORT:-18080}
boot_timeout=${IB_QEMU_TIMEOUT:-120}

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
    --var out="$work/out") | tee "$work/build.txt"

mkdir -p "$work/esp/EFI/BOOT" "$work/data"
cp "$work/out/inference-bench.efi" "$work/esp/EFI/BOOT/BOOTX64.EFI"
cp "$ovmf_vars" "$work/vars.fd"
cp "$repo/crates/appliance/qemu/data-server.toml" "$work/data/server.toml"
key=$(sed -n 's/^api_keys = \["\(.*\)"\]/\1/p' "$work/data/server.toml")
truncate -s 64M "$work/data.img"
"$mkfs_ext4" -q -F -L ib-data -d "$work/data" "$work/data.img" || die "mkfs.ext4 failed"

echo "== boot"
start=$(date +%s.%N)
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
ready=$(date +%s.%N)
[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/v1/models")" = 401 ] || die "the data disk api key was not applied"
jq -e '.data[] | select(.id == "tiny-whisper")' "$work/models.json" >/dev/null || die "tiny-whisper is not listed: $(cat "$work/models.json")"

echo "== transcribe"
transcribe_check "$port" "$key"

echo "== power off"
power_off
grep -q "appliance-init .* power off" "$work/console.log" || die "init did not log the power off"
grep -q "appliance-init .* server stopped in" "$work/console.log" || die "the server did not stop on SIGTERM"
grep -q "appliance-init .* config from data disk paths, /etc/inference-bench/server.toml, /var/lib/inference-bench/server.toml with 1 command line keys" "$work/console.log" || die "init did not layer the image, data disk and command line config"

serving=$(grep -o 'serving on port [0-9]* at [0-9.]* s' "$work/console.log" | head -1 | awk '{print $6}')
[ -n "$serving" ] || die "init did not log when the server started answering"
echo "== result"
grep "^initramfs_bytes\|^uki_bytes\|^unpacked_bytes" "$work/build.txt"
echo "kernel_start_to_serving_s $serving"
awk -v a="$start" -v b="$ready" 'BEGIN { printf "host_qemu_start_to_models_s %.3f\n", b - a }'
echo PASS
