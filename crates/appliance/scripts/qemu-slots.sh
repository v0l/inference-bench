#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/qemu-lib.sh"
port=${IB_QEMU_PORT:-18081}
specs_port=${IB_SPECS_PORT:-18999}
boot_timeout=${IB_QEMU_TIMEOUT:-120}
busybox=$(tool busybox busybox)
debugfs=$(tool debugfs e2fsprogs)
[ -f "$boot_loader" ] || die "no systemd-boot at $boot_loader (package systemd-boot-efi)"

build_binaries
image() {
    local version=$1 args=$2 trial=$3
    (cd "$repo" && "$target/release/appliance" build crates/appliance/qemu/tiny-whisper.toml \
        --var kernel="$kernel" \
        --var release="$release" \
        --var init="$target/release/appliance-init" \
        --var e2fsck="$e2fsck" \
        --var server="$target/release/inference-bench-server" \
        --var config="$repo/crates/appliance/qemu/server.toml" \
        --var fixture="$fixture" \
        --var stub="$stub" \
        --var version="$version" \
        --var server_args="$args" \
        --var trial_secs="$trial" \
        --var out="$work/v$version") >"$work/build-$version.txt"
    echo "image $version: $(grep ^uki_bytes "$work/build-$version.txt")"
}
image 1 '[]' 60
image 2 '["--refuse-to-start"]' 15
image 3 '[]' 60

appliance=$target/release/appliance
"$appliance" boot-disk "$work/boot.img" --size-mb 256 --label ib-boot
"$appliance" install "$work/boot.img" "$work/v1/inference-bench.efi" --loader "$boot_loader"

mkdir -p "$work/data/models/data-whisper"
sed "s|{{specs_url}}|http://10.0.2.2:$specs_port|" "$repo/crates/appliance/qemu/data-slots.toml" >"$work/data/server.toml"
cp "$fixture"/*.json "$fixture/model.safetensors" "$work/data/models/data-whisper/"
rm "$work/data/models/data-whisper/reference.json"
key=$(sed -n 's/^api_keys = \["\(.*\)"\]/\1/p' "$work/data/server.toml")
truncate -s 128M "$work/data.img"
"$mkfs_ext4" -q -F -L ib-data -d "$work/data" "$work/data.img" || die "mkfs.ext4 failed"
cp "$ovmf_vars" "$work/vars.fd"

spec=slot-check.toml
www=$work/www
mkdir -p "$www/repos/ib/specs/commits/refs/heads" "$www/repos/ib/specs/contents/crates/specrt/specs"
sed 's/^name = "qwen3-0.6b"/name = "slot-check"/' "$repo/crates/specrt/specs/qwen3-0.6b.toml" >"$www/repos/ib/specs/contents/crates/specrt/specs/$spec"
echo 5107c0ffee >"$www/repos/ib/specs/commits/refs/heads/main"
printf '[{"name":"%s","type":"file","size":%d}]' "$spec" "$(stat -c %s "$www/repos/ib/specs/contents/crates/specrt/specs/$spec")" \
    >"$www/repos/ib/specs/contents/crates/specrt/specs/index.html"
httpd_pid=
stop_httpd() { [ -n "$httpd_pid" ] && kill "$httpd_pid" 2>/dev/null; httpd_pid=; }
cleanup_hooks+=(stop_httpd)

boots=0
boot() {
    boots=$((boots + 1))
    echo "== boot $boots: $*"
    "$qemu" -enable-kvm -cpu host -smp 2 -m 2048 -machine q35 \
        -display none -vga none -serial "file:$work/console-$boots.log" -monitor "unix:$work/mon,server,nowait" \
        -drive "if=pflash,format=raw,readonly=on,file=$ovmf_code" \
        -drive "if=pflash,format=raw,file=$work/vars.fd" \
        -drive "file=$work/boot.img,format=raw,if=virtio" \
        -drive "file=$work/data.img,format=raw,if=virtio" \
        -netdev "user,id=n0,hostfwd=tcp:127.0.0.1:$port-:8080" -device virtio-net-pci,netdev=n0 \
        -no-reboot &
    qemu_pid=$!
    ln -sf "console-$boots.log" "$work/console.log"
}
saw() { grep -q "appliance-init .* $1" "$work/console-$boots.log"; }
slots() { "$appliance" slots "$work/boot.img" | tr '\n' ' ' | sed 's/ $//'; }
specs_json() { curl -sf -m 5 -H "Authorization: Bearer $key" "http://127.0.0.1:$port/admin/specs"; }
data_file() { "$debugfs" -R "stat $1" "$work/data.img" 2>/dev/null | grep -q "^Inode:"; }

"$busybox" httpd -f -p "127.0.0.1:$specs_port" -h "$www" &
httpd_pid=$!

boot "image 1, the only slot, with the spec server up"
wait_models "$port" "$key" "$boot_timeout" 1
jq -e '.data[] | select(.id == "data-whisper")' "$work/models.json" >/dev/null || die "the model on the data disk is not served: $(cat "$work/models.json")"
transcribe_check "$port" "$key"
for _ in $(seq 100); do
    [ "$(specs_json | jq -r '.generation.commit // empty')" = 5107c0ffee ] && break
    sleep 0.1
done
[ "$(specs_json | jq -r '.generation.commit // empty')" = 5107c0ffee ] || die "the spec update did not land: $(specs_json)"
saw "slot inference-bench-1.efi is the good slot" || die "image 1 was not reported as the good slot"
saw "data disk /dev/vd[a-z] (ext4) mounted on /var/lib/inference-bench" || die "the data disk was not found by its label"
saw "data disk /dev/vd[a-z] checked: clean" || die "the data disk was not checked before mounting"
saw "root is read only" || die "the root was not made read only"
power_off
"$e2fsck" -n -f "$work/data.img" >/dev/null 2>&1 || die "the data disk is not clean after power off"
for f in "/specs/current/$spec" /specs/state.json /sessions /duplex /.cache/specrt /models/data-whisper/model.safetensors; do
    data_file "$f" || die "$f is missing from the data disk"
done
echo "data disk holds specs/current/$spec, specs/state.json, sessions, duplex, .cache/specrt and the model"

stop_httpd
boot "image 1 again, spec server gone"
wait_models "$port" "$key" "$boot_timeout" 1
jq -e '.data[] | select(.id == "data-whisper")' "$work/models.json" >/dev/null || die "the model did not survive the reboot"
specs_json >"$work/specs-2.json"
[ "$(jq -r '.generation.commit' "$work/specs-2.json")" = 5107c0ffee ] || die "the spec generation did not survive the reboot: $(cat "$work/specs-2.json")"
jq -e '.specs[] | select(.name == "slot-check" and .origin == "github")' "$work/specs-2.json" >/dev/null || die "the updated spec is not listed after the reboot"
transcribe_check "$port" "$key"
power_off
echo "models and spec updates survived the reboot"

"$appliance" install "$work/boot.img" "$work/v2/inference-bench.efi" --tries 1
[ "$(slots)" = "inference-bench-1.efi inference-bench-2+1.efi" ] || die "slots after installing image 2: $(slots)"
boot "image 2 on trial, its server exits at start"
for _ in $(seq $((boot_timeout * 10))); do
    kill -0 "$qemu_pid" 2>/dev/null || break
    sleep 0.1
done
kill -0 "$qemu_pid" 2>/dev/null && die "the broken image did not reboot within $boot_timeout s"
wait "$qemu_pid" || true
qemu_pid=
saw "slot inference-bench-2+0-1.efi on trial" || die "image 2 did not boot on trial"
saw "server exited (exit code 2)" || die "the broken server did not exit at start"
saw "slot inference-bench-2+0-1.efi not healthy within 15 s" || die "the trial did not time out"
saw "reboot" || die "init did not reboot after the failed trial"
[ "$(slots)" = "inference-bench-1.efi inference-bench-2+0-1.efi" ] || die "slots after the failed trial: $(slots)"

boot "fallback after the failed trial"
wait_models "$port" "$key" "$boot_timeout" 1
saw "slot inference-bench-1.efi is the good slot" || die "the boot loader did not fall back to image 1"
transcribe_check "$port" "$key"
power_off
echo "the broken image fell back to image 1"

"$appliance" install "$work/boot.img" "$work/v3/inference-bench.efi" --tries 1
[ "$(slots)" = "inference-bench-1.efi inference-bench-3+1.efi" ] || die "slots after installing image 3: $(slots)"
boot "image 3 on trial, healthy"
wait_models "$port" "$key" "$boot_timeout" 1
for _ in $(seq 300); do
    saw "slot inference-bench-3+0-1.efi marked good" && break
    sleep 0.1
done
saw "slot inference-bench-3+0-1.efi marked good as EFI/Linux/inference-bench-3.efi" || die "image 3 was not marked good"
power_off
[ "$(slots)" = "inference-bench-1.efi inference-bench-3.efi" ] || die "slots after the good trial: $(slots)"

boot "image 3 as the good slot"
wait_models "$port" "$key" "$boot_timeout" 1
saw "slot inference-bench-3.efi is the good slot" || die "image 3 is not the default after it was marked good"
power_off

echo "== result"
grep -h "^initramfs_bytes\|^uki_bytes" "$work/build-1.txt"
grep -h "healthy after" "$work"/console-*.log | sed 's/.*appliance-init \[ *\([0-9.]*\)\] /kernel_s \1 /'
echo PASS
