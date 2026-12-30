#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
target=${CARGO_TARGET_DIR:-$repo/target}
port=${IB_QEMU_PORT:-18090}
http_port=$((port + 1))
https_port=$((port + 2))
boot_timeout=${IB_QEMU_TIMEOUT:-120}
only=${IB_NETBOOT_ONLY:-pxe http qcow2 usb}
fixture=$repo/crates/specrt/tests/fixtures/speech/tiny-whisper
mac=52:54:00:12:34:56
host_key=sk-from-boot-server
work=$(mktemp -d /tmp/ib-netboot.XXXX)
pids=()
qemu_pid=
cleanup() {
    [ -n "$qemu_pid" ] && kill "$qemu_pid" 2>/dev/null || true
    for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
    [ -n "${KEEP:-}" ] || rm -rf "$work"
}
trap cleanup EXIT

die() {
    echo "FAIL: $*" >&2
    for f in "$work"/console-*.log; do
        [ -f "$f" ] && echo "== $f" >&2 && tr -d '\033' <"$f" | grep -av Downloading | tail -30 >&2
    done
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
qemu_img=$(tool qemu-img qemu-utils)
tool jq jq >/dev/null
tool curl curl >/dev/null
mkfs_ext4=$(tool mkfs.ext4 e2fsprogs)
e2fsck=$(tool e2fsck e2fsprogs)

ovmf_code=${IB_OVMF_CODE:-}
ovmf_vars=${IB_OVMF_VARS:-}
for d in /usr/share/OVMF /usr/share/edk2/x64 /usr/share/qemu; do
    [ -z "$ovmf_code" ] && [ -f "$d/OVMF_CODE_4M.fd" ] && ovmf_code=$d/OVMF_CODE_4M.fd && ovmf_vars=$d/OVMF_VARS_4M.fd
    [ -z "$ovmf_code" ] && [ -f "$d/OVMF_CODE.fd" ] && ovmf_code=$d/OVMF_CODE.fd && ovmf_vars=$d/OVMF_VARS.fd
done
[ -n "$ovmf_code" ] || die "no OVMF firmware found, set IB_OVMF_CODE and IB_OVMF_VARS"

fetch_deb() {
    local package=$1 file=$2
    tool apt-get apt >/dev/null
    tool dpkg-deb dpkg >/dev/null
    mkdir -p "$work/deb"
    (cd "$work/deb" && apt-get download "$package" >/dev/null 2>&1) || die "no $file and apt-get download $package failed"
    dpkg-deb -x "$work"/deb/"${package}"_*.deb "$work/deb/root"
    echo "$work/deb/root$file"
}

stub=${IB_UKI_STUB:-/usr/lib/systemd/boot/efi/linuxx64.efi.stub}
[ -f "$stub" ] || stub=$(fetch_deb systemd-boot-efi /usr/lib/systemd/boot/efi/linuxx64.efi.stub)
ipxe=${IB_IPXE_EFI:-/usr/lib/ipxe/ipxe.efi}
case " $only " in *" pxe "*) [ -f "$ipxe" ] || ipxe=$(fetch_deb ipxe /usr/lib/ipxe/ipxe-amd64.efi) ;; esac
release=${IB_KERNEL_RELEASE:-$(uname -r)}
kernel=${IB_KERNEL:-/boot/vmlinuz-$release}
[ -r "$kernel" ] || die "cannot read the kernel $kernel, set IB_KERNEL to a readable copy"

echo "== build"
(cd "$repo" && cargo build --release -p inference-bench-server -p inference-bench-appliance-init -p inference-bench-appliance)
appliance=$target/release/appliance
(cd "$repo" && "$appliance" build crates/appliance/qemu/tiny-whisper.toml \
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
uki=$work/out/inference-bench.efi

echo "== boot server"
pin=$("$appliance" cert --name 10.0.2.2 --name 127.0.0.1 --out "$work/tls")
[ "$("$appliance" pin "$work/tls/cert.pem")" = "$pin" ] || die "appliance pin disagrees with appliance cert"
mkdir -p "$work/config/hosts"
printf 'api_keys = ["%s"]\nmax_concurrent = 2\n' "$host_key" >"$work/config/hosts/${mac//:/-}.toml"
"$appliance" netboot "$uki" --out "$work/www" --base-url "http://10.0.2.2:$http_port" \
    --arg "ib.config=https://10.0.2.2:$https_port/hosts/{mac}.toml" \
    --arg "ib.config_pin=$pin" | tee "$work/netboot.txt"
"$appliance" serve --root "$work/www" --bind "127.0.0.1:$http_port" 2>"$work/http.log" &
pids+=($!)
"$appliance" serve --root "$work/config" --bind "127.0.0.1:$https_port" \
    --tls-cert "$work/tls/cert.pem" --tls-key "$work/tls/key.pem" 2>"$work/https.log" &
pids+=($!)
for _ in $(seq 50); do
    curl -sf -o /dev/null "http://127.0.0.1:$http_port/boot.ipxe" && break
    sleep 0.1
done
curl -sf --pinnedpubkey "$pin" -k "https://127.0.0.1:$https_port/hosts/${mac//:/-}.toml" >/dev/null ||
    die "the HTTPS boot server does not answer with the pinned key"
[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$http_port/../build.txt")" = 404 ] ||
    die "the boot server served a path outside its root"
mkdir -p "$work/tftp"
cp "$ipxe" "$work/tftp/ipxe.efi"
printf '#!ipxe\ndhcp\nchain http://10.0.2.2:%s/boot.ipxe\n' "$http_port" >"$work/chain.ipxe"

echo "== disks"
"$appliance" disk "$uki" --out "$work/inference-bench.qcow2" | tee "$work/qcow2.txt"
"$appliance" disk "$uki" --out "$work/inference-bench.raw" >/dev/null
"$qemu_img" check -q "$work/inference-bench.qcow2" || die "qemu-img check failed on the qcow2"
"$qemu_img" compare -q "$work/inference-bench.qcow2" "$work/inference-bench.raw" || die "the qcow2 and raw disks differ"
mkdir -p "$work/data"
cp "$repo/crates/appliance/qemu/data-server.toml" "$work/data/server.toml"
data_key=$(sed -n 's/^api_keys = \["\(.*\)"\]/\1/p' "$work/data/server.toml")
truncate -s 64M "$work/data.img"
"$mkfs_ext4" -q -F -L ib-data -d "$work/data" "$work/data.img" || die "mkfs.ext4 failed"

results=()
boot() {
    local name=$1 key=$2
    shift 2
    local log=$work/console-$name.log
    cp "$ovmf_vars" "$work/vars-$name.fd"
    local start ready=
    start=$(date +%s.%N)
    "$qemu" -enable-kvm -cpu host -smp 2 -m 2048 -machine q35 \
        -display none -vga none -serial "file:$log" \
        -drive "if=pflash,format=raw,readonly=on,file=$ovmf_code" \
        -drive "if=pflash,format=raw,file=$work/vars-$name.fd" \
        "$@" -no-reboot &
    qemu_pid=$!
    local deadline=$((SECONDS + boot_timeout))
    while [ "$SECONDS" -lt "$deadline" ]; do
        kill -0 "$qemu_pid" 2>/dev/null || die "$name: QEMU exited before serving"
        if curl -sf -m 1 -H "Authorization: Bearer $key" "http://127.0.0.1:$port/v1/models" -o "$work/models-$name.json"; then
            ready=$(date +%s.%N)
            break
        fi
        sleep 0.1
    done
    [ -n "$ready" ] || die "$name: no /v1/models within $boot_timeout s"
    jq -e '.data[] | select(.id == "tiny-whisper")' "$work/models-$name.json" >/dev/null || die "$name: tiny-whisper is not listed"
    if [ -n "$key" ]; then
        [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/v1/models")" = 401 ] || die "$name: the api key was not applied"
    fi
    kill "$qemu_pid"
    wait "$qemu_pid" 2>/dev/null || true
    qemu_pid=
    local serving
    serving=$(grep -ao 'serving on port [0-9]* at [0-9.]* s' "$log" | head -1 | awk '{print $6}')
    [ -n "$serving" ] || die "$name: init did not log when the server started answering"
    results+=("$(awk -v n="$name" -v k="$serving" -v a="$start" -v b="$ready" 'BEGIN { printf "%-6s kernel_start_to_serving_s %s host_qemu_start_to_models_s %.3f", n, k, b - a }')")
    echo "$name: /v1/models answered"
}

nic="-device virtio-net-pci,netdev=n0,mac=$mac"
fwd="hostfwd=tcp:127.0.0.1:$port-:8080"
no_pxe="-fw_cfg name=opt/org.tianocore/IPv4PXESupport,string=no -fw_cfg name=opt/org.tianocore/IPv6PXESupport,string=no"

for check in $only; do
    echo "== $check"
    case $check in
    pxe)
        {
            until grep -aq "NBP file downloaded" "$work/console-pxe.log" 2>/dev/null; do sleep 0.05; done
            mv "$work/chain.ipxe" "$work/tftp/ipxe.efi"
        } &
        pids+=($!)
        boot pxe "$host_key" -netdev "user,id=n0,ipv6=off,tftp=$work/tftp,bootfile=ipxe.efi,$fwd" $nic,bootindex=1
        log=$work/console-pxe.log
        grep -aq "appliance-init .* config https://10.0.2.2:$https_port/hosts/${mac//:/-}.toml fetched ([0-9]* bytes, pinned key" "$log" ||
            die "pxe: init did not fetch the host config over pinned TLS"
        grep -aq "appliance-init .* config from /etc/inference-bench/server.toml, /run/inference-bench/boot-server.toml with 1 command line keys" "$log" ||
            die "pxe: the boot server config was not layered over the image"
        grep -q "GET /boot.ipxe HTTP/1.1 200" "$work/http.log" || die "pxe: iPXE did not fetch boot.ipxe"
        grep -q "GET /inference-bench.efi HTTP/1.1 200" "$work/http.log" || die "pxe: iPXE did not fetch the UKI"
        grep -q "GET /hosts/${mac//:/-}.toml HTTP/1.1 200" "$work/https.log" || die "pxe: the host config was not served over HTTPS"
        ;;
    http)
        boot http "" -netdev "user,id=n0,ipv6=off,bootfile=http://10.0.2.2:$http_port/inference-bench.efi,$fwd" $nic,romfile=,bootindex=1 $no_pxe
        ;;
    qcow2)
        boot qcow2 "$data_key" -drive "file=$work/data.img,format=raw,if=virtio" \
            -drive "file=$work/inference-bench.qcow2,format=qcow2,if=virtio" \
            -netdev "user,id=n0,$fwd" $nic,romfile= $no_pxe
        ;;
    usb)
        boot usb "$data_key" -drive "file=$work/data.img,format=raw,if=virtio" \
            -device qemu-xhci -drive "if=none,id=stick,file=$work/inference-bench.raw,format=raw" -device usb-storage,drive=stick \
            -netdev "user,id=n0,$fwd" $nic,romfile= $no_pxe
        ;;
    *) die "unknown check $check (pxe, http, qcow2, usb)" ;;
    esac
done

echo "== result"
grep "^uki_bytes" "$work/build.txt"
grep "^disk_" "$work/qcow2.txt"
printf '%s\n' "${results[@]}"
echo PASS
