#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
target=${CARGO_TARGET_DIR:-$repo/target}
port=${IB_QEMU_PORT:-18080}
boot_timeout=${IB_QEMU_TIMEOUT:-120}
fixture=$repo/crates/specrt/tests/fixtures/speech/tiny-whisper
work=$(mktemp -d /tmp/ib-appliance.XXXX)
qemu_pid=
cleanup() {
    [ -n "$qemu_pid" ] && kill "$qemu_pid" 2>/dev/null || true
    [ -n "${KEEP:-}" ] || rm -rf "$work"
}
trap cleanup EXIT

die() {
    echo "FAIL: $*" >&2
    [ -f "$work/console.log" ] && tail -40 "$work/console.log" >&2
    exit 1
}

[ -r /dev/kvm ] && [ -w /dev/kvm ] || die "/dev/kvm is not usable by $(id -un)"

tool() {
    local name=$1 package=$2 found
    found=$(command -v "$name" 2>/dev/null) || found=
    for d in /usr/sbin /sbin; do
        [ -z "$found" ] && [ -x "$d/$name" ] && found=$d/$name
    done
    [ -n "$found" ] || die "$name is missing (package $package)"
    echo "$found"
}
qemu=$(tool qemu-system-x86_64 qemu-system-x86)
tool jq jq >/dev/null
tool socat socat >/dev/null
tool curl curl >/dev/null
mkfs_ext4=$(tool mkfs.ext4 e2fsprogs)

ovmf_code=${IB_OVMF_CODE:-}
ovmf_vars=${IB_OVMF_VARS:-}
for d in /usr/share/OVMF /usr/share/edk2/x64 /usr/share/qemu; do
    [ -z "$ovmf_code" ] && [ -f "$d/OVMF_CODE_4M.fd" ] && ovmf_code=$d/OVMF_CODE_4M.fd && ovmf_vars=$d/OVMF_VARS_4M.fd
    [ -z "$ovmf_code" ] && [ -f "$d/OVMF_CODE.fd" ] && ovmf_code=$d/OVMF_CODE.fd && ovmf_vars=$d/OVMF_VARS.fd
done
[ -n "$ovmf_code" ] || die "no OVMF firmware found, set IB_OVMF_CODE and IB_OVMF_VARS"

stub=${IB_UKI_STUB:-/usr/lib/systemd/boot/efi/linuxx64.efi.stub}
release=${IB_KERNEL_RELEASE:-$(uname -r)}
kernel=${IB_KERNEL:-/boot/vmlinuz-$release}
[ -r "$kernel" ] || die "cannot read the kernel $kernel, set IB_KERNEL to a readable copy"
if [ ! -f "$stub" ]; then
    tool apt-get apt >/dev/null
    tool dpkg-deb dpkg >/dev/null
    (cd "$work" && apt-get download systemd-boot-efi >/dev/null 2>&1) || die "no UKI stub at $stub and apt-get download systemd-boot-efi failed"
    dpkg-deb -x "$work"/systemd-boot-efi_*.deb "$work/stub"
    stub=$work/stub/usr/lib/systemd/boot/efi/linuxx64.efi.stub
fi

echo "== build"
(cd "$repo" && cargo build --release -p inference-bench-server -p inference-bench-appliance-init -p inference-bench-appliance)
(cd "$repo" && "$target/release/appliance" build crates/appliance/qemu/tiny-whisper.toml \
    --var kernel="$kernel" \
    --var release="$release" \
    --var init="$target/release/appliance-init" \
    --var server="$target/release/inference-bench-server" \
    --var config="$repo/crates/appliance/qemu/server.toml" \
    --var fixture="$fixture" \
    --var stub="$stub" \
    --var out="$work/out") | tee "$work/build.txt"

mkdir -p "$work/esp/EFI/BOOT" "$work/data"
cp "$work/out/inference-bench.efi" "$work/esp/EFI/BOOT/BOOTX64.EFI"
cp "$ovmf_vars" "$work/vars.fd"
cp "$repo/crates/appliance/qemu/data-server.toml" "$work/data/server.toml"
key=$(sed -n 's/^api_keys = \["\(.*\)"\]/\1/p' "$work/data/server.toml")
truncate -s 64M "$work/data.img"
"$mkfs_ext4" -q -F -d "$work/data" "$work/data.img" || die "mkfs.ext4 failed"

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

ready=
for _ in $(seq $((boot_timeout * 10))); do
    kill -0 "$qemu_pid" 2>/dev/null || die "QEMU exited before serving"
    if curl -sf -m 1 -H "Authorization: Bearer $key" "http://127.0.0.1:$port/v1/models" -o "$work/models.json"; then
        ready=$(date +%s.%N)
        break
    fi
    sleep 0.1
done
[ -n "$ready" ] || die "no /v1/models within $boot_timeout s"
[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/v1/models")" = 401 ] || die "the data disk api key was not applied"
jq -e '.data[] | select(.id == "tiny-whisper")' "$work/models.json" >/dev/null || die "tiny-whisper is not listed: $(cat "$work/models.json")"

le32() { printf "\\x$(printf %02x $(($1 & 255)))\\x$(printf %02x $((($1 >> 8) & 255)))\\x$(printf %02x $((($1 >> 16) & 255)))\\x$(printf %02x $((($1 >> 24) & 255)))"; }
le16() { printf "\\x$(printf %02x $(($1 & 255)))\\x$(printf %02x $((($1 >> 8) & 255)))"; }
pcm=$fixture/reference/audio.full.bin
bytes=$(stat -c %s "$pcm")
{
    printf RIFF; le32 $((36 + bytes)); printf WAVEfmt\ ; le32 16
    le16 3; le16 1; le32 16000; le32 64000; le16 4; le16 32
    printf data; le32 "$bytes"; cat "$pcm"
} >"$work/audio.wav"

echo "== transcribe"
code=$(curl -s -m 120 -o "$work/heard.json" -w '%{http_code}' -H "Authorization: Bearer $key" "http://127.0.0.1:$port/v1/audio/transcriptions" \
    -F "file=@$work/audio.wav;type=audio/wav" -F model=whisper-1 -F language=en -F response_format=verbose_json)
[ "$code" = 200 ] || die "transcription answered $code: $(cat "$work/heard.json")"
greedy=$(jq -c '.greedy' "$fixture/reference.json")
served=$(jq -c --argjson n "$(jq '.greedy | length' "$fixture/reference.json")" '[.segments[].tokens[]] | .[:$n]' "$work/heard.json")
[ "$served" = "$greedy" ] || die "served tokens $served, fixture greedy $greedy"
[ "$(jq -r '.language' "$work/heard.json")" = en ] || die "language $(jq -r .language "$work/heard.json")"
echo "tokens match the fixture greedy: $served"

echo "== power off"
echo system_powerdown | socat - "unix-connect:$work/mon" >/dev/null
for _ in $(seq 300); do
    kill -0 "$qemu_pid" 2>/dev/null || break
    sleep 0.1
done
kill -0 "$qemu_pid" 2>/dev/null && die "the guest did not power off within 30 s"
wait "$qemu_pid" || true
qemu_pid=
grep -q "appliance-init .* power off" "$work/console.log" || die "init did not log the power off"
grep -q "appliance-init .* server stopped in" "$work/console.log" || die "the server did not stop on SIGTERM"
grep -q "appliance-init .* config from /etc/inference-bench/server.toml, /var/lib/inference-bench/server.toml with 1 command line keys" "$work/console.log" || die "init did not layer the image, data disk and command line config"

serving=$(grep -o 'serving on port [0-9]* at [0-9.]* s' "$work/console.log" | head -1 | awk '{print $6}')
[ -n "$serving" ] || die "init did not log when the server started answering"
echo "== result"
grep "^initramfs_bytes\|^uki_bytes\|^unpacked_bytes" "$work/build.txt"
echo "kernel_start_to_serving_s $serving"
awk -v a="$start" -v b="$ready" 'BEGIN { printf "host_qemu_start_to_models_s %.3f\n", b - a }'
echo PASS
