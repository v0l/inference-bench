#!/usr/bin/env bash
set -euo pipefail

usage="usage: vfio-gpu-boot.sh --dry-run <pci address>, or gpu-run 1 -- vfio-gpu-boot.sh --window-granted <pci address>, e.g. 0000:21:00.0"
case ${1:-} in
--dry-run) dry=1 ;;
--window-granted) dry= ;;
*) echo "$usage" >&2; exit 2 ;;
esac
bdf=${2:?$usage}
[ -n "$dry" ] || [ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "run it under ~/.agents/bin/gpu-run 1 -- so the GPU lock is held for the whole window" >&2; exit 2; }

as_root() {
    if [ -n "$dry" ]; then echo "would run: sudo $*"; else sudo "$@"; fi
}
write_root() {
    if [ -n "$dry" ]; then echo "would run: echo '$1' | sudo tee $2"; else echo "$1" | sudo tee "$2" >/dev/null; fi
}

source "$(dirname "${BASH_SOURCE[0]}")/qemu-lib.sh"
source "$repo/crates/appliance/gpu/pins.sh"
port=${IB_QEMU_PORT:-18082}
host_port=${IB_HOST_PORT:-18083}
mem=${IB_VFIO_MEM:-24G}
store=${IB_VFIO_STORE:-$HOME/.cache/inference-bench/appliance-vfio}
payload=${IB_GPU_PAYLOAD:-$store/payload}
spec=$repo/crates/specrt/tests/fixtures/qwen3.8-27b-nvfp4.toml
model_id=qwen3.8-27b-nvfp4
repo_id=$(sed -n 's/^repo = "\(.*\)"/\1/p' "$spec")
hub=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
weights=$hub/models--${repo_id//\//--}
[ -d "$weights/snapshots" ] || die "no weights for $repo_id in $hub"

bdf=$(echo "$bdf" | tr 'A-F' 'a-f')
dev=/sys/bus/pci/devices/$bdf
[ -d "$dev" ] || die "no PCI device $bdf"
gpu0=$(nvidia-smi -i 0 --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f')
[ "${gpu0: -12}" != "$bdf" ] || die "$bdf is GPU0, the user's card: never"
index=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f' | awk -F', ' -v b="$bdf" 'substr($2, length($2) - 11) == b {print $1}')
[ -n "$index" ] || die "$bdf is not an NVIDIA GPU on the nvidia driver"
[ "$index" != 0 ] || die "$bdf is GPU 0, the user's card: never"
[ -n "$dry" ] || [ "$index" = "$CUDA_VISIBLE_DEVICES" ] || die "the lock is for GPU $CUDA_VISIBLE_DEVICES, $bdf is GPU $index"
busy=$(nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader | tr 'A-F' 'a-f' | grep -c "$bdf" || true)
if [ "$busy" != 0 ]; then
    msg="$busy processes run on $bdf: $(nvidia-smi --query-compute-apps=pid,process_name,gpu_bus_id --format=csv,noheader | grep -i "$bdf" | tr '\n' ' ')"
    [ -n "$dry" ] && echo "a real run would stop here now: $msg" || die "$msg"
fi
group=()
for f in "$dev"/iommu_group/devices/*; do group+=("$(basename "$f")"); done
for f in "${group[@]}"; do
    [ "${f%.*}" = "${bdf%.*}" ] || die "IOMMU group of $bdf also holds $f, which is not a function of the card"
done
iommu=$(basename "$(readlink -f "$dev/iommu_group")")

bind_vfio() {
    as_root nvidia-smi -i "$index" -pm 0
    if [ -z "$dry" ]; then
        holders=$(sudo lsof -t "/dev/nvidia$index" 2>/dev/null | tr '\n' ' ')
        [ -z "$holders" ] || die "processes still hold /dev/nvidia$index: $holders"
    else
        echo "would run: sudo lsof -t /dev/nvidia$index (stop if anything holds it)"
    fi
    as_root modprobe vfio-pci
    for f in "${group[@]}"; do
        write_root vfio-pci "/sys/bus/pci/devices/$f/driver_override"
        [ -e "/sys/bus/pci/devices/$f/driver" ] && write_root "$f" "/sys/bus/pci/devices/$f/driver/unbind"
        write_root "$f" /sys/bus/pci/drivers_probe
    done
    [ -n "$dry" ] || for _ in $(seq 50); do [ -e "/dev/vfio/$iommu" ] && break; sleep 0.1; done
    as_root chown "$(id -u)" "/dev/vfio/$iommu"
    as_root prlimit --pid $$ --memlock=unlimited:unlimited
}

give_back() {
    [ -n "$dry" ] || { [ -n "$qemu_pid" ] && wait "$qemu_pid" 2>/dev/null; }
    for f in "${group[@]}"; do
        write_root "$f" /sys/bus/pci/drivers/vfio-pci/unbind 2>/dev/null || true
        write_root "" "/sys/bus/pci/devices/$f/driver_override"
        write_root "$f" /sys/bus/pci/drivers_probe
    done
    as_root nvidia-smi -i "$index" -pm 1 || true
    [ -n "$dry" ] && return 0
    nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f' | grep -q "$bdf" &&
        echo "$bdf is back on the nvidia driver (${was[*]})" || echo "WARNING: $bdf did not come back on the nvidia driver, was ${was[*]}" >&2
}

was=()
for f in "${group[@]}"; do
    d=$(basename "$(readlink -f "/sys/bus/pci/devices/$f/driver" 2>/dev/null)" 2>/dev/null || true)
    was+=("$f=$d")
done

if [ -n "$dry" ]; then
    echo "plan for $bdf: GPU $index, $(nvidia-smi -i "$index" --query-gpu=name --format=csv,noheader), IOMMU group $iommu (${group[*]}), drivers now ${was[*]}"
    echo "== the Debian baseline runs first on GPU $index (no root)"
    echo "== bind to vfio-pci"
    bind_vfio
    echo "== boot: $qemu -enable-kvm ... -device vfio-pci,host=$bdf (as $(id -un), no root)"
    echo "== give the card back on exit"
    give_back
    echo "dry run: nothing was changed"
    exit 0
fi
sudo -n true || die "needs sudo without a password for vfio-pci binding and QEMU"
tool zstd zstd >/dev/null

build_binaries
if [ ! -f "$payload/payload.env" ]; then
    "$repo/crates/appliance/scripts/gpu-payload.sh" "$payload"
fi
grep -qx "release=$release" "$payload/payload.env" || die "the payload in $payload was built for another kernel"
appliance=$target/release/appliance
server=$target/release/inference-bench-server
results=$store/results-$(date +%Y%m%d-%H%M%S)
mkdir -p "$results"
prebuild_kernels "$payload/lib" "$results/kernels"

prompt_words() { yes "$2 the quick brown fox jumps over the lazy dog" | head -n "$(($1 / 10))" | tr '\n' ' '; }
bench() {
    local url=$1 out=$2 key=${3:-}
    local auth=()
    [ -n "$key" ] && auth=(-H "Authorization: Bearer $key")
    curl -sf -m 600 "${auth[@]}" "$url/v1/bench" -H 'content-type: application/json' \
        -d "$(jq -cn --arg m "$model_id" --arg a "$(prompt_words 4000 red)" --arg b "$(prompt_words 4000 green)" --arg c "$(prompt_words 4000 blue)" \
            '{model: $m, prompts: [$a, $b, $c], max_tokens: 1}')" >"$out-prefill.json"
    curl -sf -m 600 "${auth[@]}" "$url/v1/bench" -H 'content-type: application/json' \
        -d "$(jq -cn --arg m "$model_id" '{model: $m, prompts: ["Write a long story about a lighthouse keeper."], max_tokens: 256, repeat: 3}')" >"$out-decode.json"
    jq -r '"prefill_tok_s " + ((.runs | map(.prompt_tokens / .ttft_secs) | sort | .[length / 2 | floor]) | tostring)' "$out-prefill.json"
    jq -r '"decode_tok_s " + (.summary.decode_tok_s.p50 | tostring)' "$out-decode.json"
}
plain() { sed 's/\x1b\[[0-9;]*m//g' "$1"; }

echo "== Debian baseline on $bdf (GPU $index)"
cat >"$results/host.toml" <<EOF
bind = "127.0.0.1:$host_port"
max_concurrent = 1
max_num_seqs = 1
max_model_len = 8192

[specs]
auto_update = false

[[models]]
id = "$model_id"
model = "$spec"
preload = false
EOF
systemd-run --user --unit=ib-1528-host --collect -p MemoryMax=16G -p MemorySwapMax=0 \
    -E CUDA_VISIBLE_DEVICES="$index" -E CUDA_DEVICE_ORDER=PCI_BUS_ID -E HOME="$HOME" \
    "$server" --config "$results/host.toml" >/dev/null
host_cleanup() { systemctl --user stop ib-1528-host 2>/dev/null || true; }
cleanup_hooks+=(host_cleanup)
for _ in $(seq 600); do curl -sf -m 1 "http://127.0.0.1:$host_port/v1/models" >/dev/null && break; sleep 0.1; done
started=$(date +%s.%N)
curl -sf -m 900 -X POST "http://127.0.0.1:$host_port/admin/models/$model_id/load" >/dev/null || die "the 27B did not load on Debian"
awk -v a="$started" -v b="$(date +%s.%N)" 'BEGIN { printf "debian_model_load_s %.1f\n", b - a }' | tee "$results/debian.txt"
bench "http://127.0.0.1:$host_port" "$results/debian" | tee -a "$results/debian.txt"
host_cleanup
journalctl --user -u ib-1528-host --no-pager >"$results/debian-server.log" 2>&1 || true

echo "== image and data disk"
(cd "$repo" && "$appliance" build crates/appliance/gpu/appliance.toml \
    --var kernel="$kernel" --var release="$release" \
    --var init="$target/release/appliance-init" --var e2fsck="$e2fsck" \
    --var server="$server" --var config="$repo/crates/appliance/gpu/server.toml" \
    --var payload="$payload" --var kernels="$results/kernels" --var whisper="$fixture" \
    --var qwen="$repo/crates/specrt/tests/fixtures/tiny-qwen3.5" \
    --var tokenizer="$repo/crates/appliance/gpu/tiny-tokenizer.json" \
    --var libdir="${IB_VERBS_LIBDIR:-/usr/lib/x86_64-linux-gnu}" --var driver_dir="${IB_VERBS_DRIVERS:-/etc/libibverbs.d}" \
    --var stub="$stub" --var data_wait_secs=10 --var version=1 --var out="$results/out") | tee "$results/build.txt"
"$appliance" disk "$results/out/inference-bench.efi" --out "$results/boot.raw" >/dev/null
data=$store/data
if [ ! -f "$store/data.img" ] || [ "$store/data.img" -ot "$weights/refs/main" ]; then
    rm -rf "$data"
    mkdir -p "$data/models" "$data/.cache/huggingface/hub"
    cp "$repo/crates/appliance/qemu/data-server.toml" "$data/server.toml"
    cp "$spec" "$data/models/$model_id.toml"
    cp -a "$weights" "$data/.cache/huggingface/hub/"
    rm -f "$store/data.img"
    truncate -s "$(($(du -sbL "$data" | cut -f1) / 1073741824 + 16))G" "$store/data.img"
    "$mkfs_ext4" -q -F -L ib-data -d "$data" "$store/data.img" || die "mkfs.ext4 failed"
    rm -rf "$data"
fi
key=$(sed -n 's/^api_keys = \["\(.*\)"\]/\1/p' "$repo/crates/appliance/qemu/data-server.toml")

echo "== hand $bdf to vfio-pci"
cleanup_hooks+=(give_back)
bind_vfio

echo "== boot the appliance with $bdf passed through"
cp "$ovmf_vars" "$results/vars.fd"
keep_console() { cp "$work/console.log" "$results/console.log" 2>/dev/null || true; }
cleanup_hooks=(keep_console "${cleanup_hooks[@]}")
"$qemu" -enable-kvm -cpu host,host-phys-bits=on -smp 8 -m "$mem" -machine q35 \
    -display none -vga none -serial "file:$work/console.log" -monitor "unix:$work/mon,server,nowait" \
    -fw_cfg name=opt/ovmf/X-PciMmio64Mb,string=262144 \
    -drive "if=pflash,format=raw,readonly=on,file=$ovmf_code" \
    -drive "if=pflash,format=raw,file=$results/vars.fd" \
    -drive "file=$store/data.img,format=raw,if=virtio,cache=none,aio=native" \
    -drive "file=$results/boot.raw,format=raw,if=virtio" \
    -device "vfio-pci,host=$bdf" \
    -netdev "user,id=n0,hostfwd=tcp:127.0.0.1:$port-:8080" -device virtio-net-pci,netdev=n0 \
    -no-reboot &
qemu_pid=$!
wait_models "$port" "$key" 300 1
plain "$work/console.log" | grep -a "module nvidia\|gpu \|GPUs up" | tee "$results/appliance.txt"
grep -aq "1 of 1 GPUs up" "$work/console.log" || die "the GPU did not come up in the guest"

echo "== tiny fixtures on the GPU"
transcribe_check "$port" "$key"
[ "$(curl -sf -H "Authorization: Bearer $key" "http://127.0.0.1:$port/v1/audio/status" | jq -r .reading_on)" = GPU ] ||
    die "tiny-whisper is not on the GPU in the appliance"
code=$(curl -s -o "$results/tiny-qwen.json" -w '%{http_code}' -m 300 -H "Authorization: Bearer $key" \
    "http://127.0.0.1:$port/v1/completions" -H 'content-type: application/json' \
    -d '{"model":"tiny-qwen3.5","prompt":"a b a b","max_tokens":8}')
[ "$code" = 200 ] || die "tiny-qwen3.5 answered $code: $(cat "$results/tiny-qwen.json")"
echo "tiny-qwen3.5 completion tokens $(jq .usage.completion_tokens "$results/tiny-qwen.json")" | tee -a "$results/appliance.txt"
curl -sf -H "Authorization: Bearer $key" "http://127.0.0.1:$port/metrics" | grep "^inference_gpu_memory_used_bytes" | tee -a "$results/appliance.txt"

echo "== 27B NVFP4 in the appliance"
started=$(date +%s.%N)
curl -sf -m 900 -X POST -H "Authorization: Bearer $key" "http://127.0.0.1:$port/admin/models/$model_id/load" >/dev/null ||
    die "the 27B did not load in the appliance"
awk -v a="$started" -v b="$(date +%s.%N)" 'BEGIN { printf "appliance_model_load_s %.1f\n", b - a }' | tee -a "$results/appliance.txt"
curl -sf -m 300 -X POST -H "Authorization: Bearer $key" "http://127.0.0.1:$port/admin/models/$model_id/unload?wait=true" >/dev/null ||
    die "the 27B did not unload in the appliance"
started=$(date +%s.%N)
curl -sf -m 900 -X POST -H "Authorization: Bearer $key" "http://127.0.0.1:$port/admin/models/$model_id/load" >/dev/null ||
    die "the 27B did not load again in the appliance"
awk -v a="$started" -v b="$(date +%s.%N)" 'BEGIN { printf "appliance_model_load_warm_jit_s %.1f\n", b - a }' | tee -a "$results/appliance.txt"
bench "http://127.0.0.1:$port" "$results/appliance" "$key" | tee -a "$results/appliance.txt"
power_off

echo "== result in $results"
grep "^initramfs_bytes\|^uki_bytes\|^unpacked_bytes" "$results/build.txt"
sed 's/^/debian /' "$results/debian.txt"
sed 's/^/appliance /' "$results/appliance.txt"
echo PASS
