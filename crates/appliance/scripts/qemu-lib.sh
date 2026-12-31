#!/usr/bin/env bash

source "$(dirname "${BASH_SOURCE[0]}")/qemu-serving.sh"

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
target=${CARGO_TARGET_DIR:-$repo/target}
fixture=$repo/crates/specrt/tests/fixtures/speech/tiny-whisper
work=$(mktemp -d /tmp/ib-appliance.XXXX)
qemu_pid=
cleanup_hooks=()
cleanup() {
    [ -n "$qemu_pid" ] && kill "$qemu_pid" 2>/dev/null || true
    for h in "${cleanup_hooks[@]}"; do "$h" || true; done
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
e2fsck=$(tool e2fsck e2fsprogs)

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
boot_loader=$(dirname "$stub")/systemd-bootx64.efi

build_binaries() {
    echo "== build"
    (cd "$repo" && cargo build --release -p inference-bench-server -p inference-bench-appliance-init -p inference-bench-appliance)
}

prebuild_kernels() {
    local nvrtc_lib=$1 out=$2 gpus=${IB_PREBUILD_GPUS:-rtx-pro-6000} args=()
    echo "== prebuilt kernels for $gpus"
    (cd "$repo" && cargo build --release -p inference-bench-cli)
    mkdir -p "$work/prebuild-root/models/tiny-qwen3.5" "$work/prebuild-home"
    cp "$repo/crates/specrt/tests/fixtures/tiny-qwen3.5/"* "$work/prebuild-root/models/tiny-qwen3.5/"
    for g in $gpus; do args+=(--gpu "$g"); done
    LD_LIBRARY_PATH=$nvrtc_lib HOME=$work/prebuild-home "$target/release/inference-bench" prebuild \
        --config "$repo/crates/appliance/gpu/server.toml" --root "$work/prebuild-root" "${args[@]}" --out "$out" | tee "$work/prebuild.txt"
    for g in $gpus; do
        grep -q "^tiny-qwen3.5 $g " "$work/prebuild.txt" || die "no prebuilt kernels for tiny-qwen3.5 on $g"
    done
}

le32() { printf "\\x$(printf %02x $(($1 & 255)))\\x$(printf %02x $((($1 >> 8) & 255)))\\x$(printf %02x $((($1 >> 16) & 255)))\\x$(printf %02x $((($1 >> 24) & 255)))"; }
le16() { printf "\\x$(printf %02x $(($1 & 255)))\\x$(printf %02x $((($1 >> 8) & 255)))"; }
fixture_wav() {
    local pcm=$fixture/reference/audio.full.bin bytes
    bytes=$(stat -c %s "$pcm")
    {
        printf RIFF; le32 $((36 + bytes)); printf WAVEfmt\ ; le32 16
        le16 3; le16 1; le32 16000; le32 64000; le16 4; le16 32
        printf data; le32 "$bytes"; cat "$pcm"
    } >"$1"
}

wait_models() {
    local port=$1 key=$2 timeout=$3 since=$4 boots
    local deadline=$((SECONDS + timeout))
    while [ "$SECONDS" -lt "$deadline" ]; do
        kill -0 "$qemu_pid" 2>/dev/null || die "QEMU exited before serving"
        boots=$(grep -c 'appliance-init .* started as pid 1\b' "$work/console.log" 2>/dev/null) || boots=0
        if [ "$boots" -ge "$since" ] &&
            curl -sf -m 1 -H "Authorization: Bearer $key" "http://127.0.0.1:$port/v1/models" -o "$work/models.json"; then
            return 0
        fi
        sleep 0.1
    done
    die "no /v1/models within $timeout s"
}

transcribe_check() {
    local port=$1 key=$2 code greedy served
    [ -f "$work/audio.wav" ] || fixture_wav "$work/audio.wav"
    code=$(curl -s -m 120 -o "$work/heard.json" -w '%{http_code}' -H "Authorization: Bearer $key" "http://127.0.0.1:$port/v1/audio/transcriptions" \
        -F "file=@$work/audio.wav;type=audio/wav" -F model=whisper-1 -F language=en -F response_format=verbose_json)
    [ "$code" = 200 ] || die "transcription answered $code: $(cat "$work/heard.json")"
    greedy=$(jq -c '.greedy' "$fixture/reference.json")
    served=$(jq -c --argjson n "$(jq '.greedy | length' "$fixture/reference.json")" '[.segments[].tokens[]] | .[:$n]' "$work/heard.json")
    [ "$served" = "$greedy" ] || die "served tokens $served, fixture greedy $greedy"
    [ "$(jq -r '.language' "$work/heard.json")" = en ] || die "language $(jq -r .language "$work/heard.json")"
    echo "tokens match the fixture greedy: $served"
}

power_off() {
    echo system_powerdown | socat - "unix-connect:$work/mon" >/dev/null
    for _ in $(seq 300); do
        kill -0 "$qemu_pid" 2>/dev/null || break
        sleep 0.1
    done
    kill -0 "$qemu_pid" 2>/dev/null && die "the guest did not power off within 30 s"
    wait "$qemu_pid" || true
    qemu_pid=
}
