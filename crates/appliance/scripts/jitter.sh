#!/usr/bin/env bash
set -euo pipefail

usage="usage: gpu-run 1 -- jitter.sh --debian-only, or gpu-run 1 -- jitter.sh --window-granted <pci address>"
case ${1:-} in
--debian-only) window= ;;
--window-granted) window=1 ;;
*) echo "$usage" >&2; exit 2 ;;
esac
bdf=${2:-}
[ -z "$window" ] || [ -n "$bdf" ] || { echo "$usage" >&2; exit 2; }
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "run it under ~/.agents/bin/gpu-run 1 -- so the GPU lock is held" >&2; exit 2; }
[ "$CUDA_VISIBLE_DEVICES" != 0 ] || { echo "GPU0 is the user's card: never" >&2; exit 2; }

source "$(dirname "${BASH_SOURCE[0]}")/qemu-lib.sh"
rounds=${IB_JITTER_ROUNDS:-3}
tokens=${IB_JITTER_TOKENS:-512}
repeat=${IB_JITTER_REPEAT:-4}
keep=${IB_JITTER_KEEP:-0.95}
host_port=${IB_HOST_PORT:-18090}
vm_port=${IB_QEMU_PORT:-18091}
model_dir=${MODEL_DIR:-$HOME/.cache/specrt-models/Qwen3.5-4B-NVFP4}
model_id=qwen3.5-4b-nvfp4
store=${IB_JITTER_STORE:-$HOME/.cache/inference-bench/appliance-jitter}
results=$store/results-$(date +%Y%m%d-%H%M%S)
mkdir -p "$results"
[ -f "$model_dir/model.safetensors.index.json" ] || die "no Qwen3.5-4B NVFP4 checkpoint in $model_dir (crates/specrt/scripts/bench4b.sh makes it)"

echo "== build"
(cd "$repo" && cargo build --release -p inference-bench-server)
cp "$target/release/inference-bench-server" "$results/server-debian"
sed "s#@CHECKPOINT@#$model_dir#" "$repo/crates/specrt/scripts/qwen3.5-4b-nvfp4.toml.in" >"$results/$model_id.toml"

server_config() {
    local bind=$1 spec=$2 extra=${3:-}
    cat <<EOF
bind = "$bind"
max_concurrent = 1
max_num_seqs = 1
max_model_len = 4096
kv_cache_gb = 2
$extra
[speculative]
enabled = false

[specs]
auto_update = false

[[models]]
id = "$model_id"
model = "$spec"
preload = true
EOF
}

bench() {
    local url=$1 out=$2
    curl -sf -m 900 "$url/v1/bench" -H 'content-type: application/json' \
        -d "$(jq -cn --arg m "$model_id" --argjson n "$tokens" --argjson r 1 '{model: $m, prompts: ["Count slowly."], max_tokens: 8, repeat: $r}')" >/dev/null
    curl -sf -m 1800 "$url/v1/bench" -H 'content-type: application/json' \
        -d "$(jq -cn --arg m "$model_id" --argjson n "$tokens" --argjson r "$repeat" \
            '{model: $m, prompts: ["Write a long story about a lighthouse keeper and the ships she guides."], max_tokens: $n, repeat: $r}')" >"$out"
    jq -r '"step_p50_ms \(.summary.step_ms.p50) step_p99_ms \(.summary.step_ms.p99) step_p999_ms \(.summary.step_ms.p999) itl_p50_ms \(.summary.itl_ms.p50) itl_p99_ms \(.summary.itl_ms.p99) itl_p999_ms \(.summary.itl_ms.p999) steps \(.summary.step_ms.count) decode_tok_s \(.summary.decode_tok_s.p50)"' "$out"
}

debian_arm() {
    local name=$1 extra=${2:-} unit
    unit=ib-jitter-$name-$$
    server_config "127.0.0.1:$host_port" "$results/$model_id.toml" "$extra" >"$results/$name.toml"
    systemd-run --user --unit="$unit" --collect -p MemoryMax=16G -p MemorySwapMax=0 \
        -E CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" -E CUDA_DEVICE_ORDER=PCI_BUS_ID -E HOME="$HOME" \
        "$results/server-debian" --config "$results/$name.toml" >/dev/null
    for _ in $(seq 3000); do
        curl -sf -m 1 "http://127.0.0.1:$host_port/health" | jq -e --arg m "$model_id" '.loaded_models | index($m)' >/dev/null 2>&1 && break
        systemctl --user is-active -q "$unit" || die "the $name server exited: $(journalctl --user -u "$unit" --no-pager | tail -5)"
        sleep 0.1
    done
    bench "http://127.0.0.1:$host_port" "$results/$name-r$round.json" | sed "s/^/$name r$round /" | tee -a "$results/rounds.txt"
    systemctl --user stop "$unit"
    journalctl --user -u "$unit" --no-pager >"$results/$name-r$round.log" 2>&1 || true
}

if [ -n "$window" ]; then
    source "$repo/crates/appliance/gpu/pins.sh"
    sudo -n true || die "needs sudo without a password for vfio-pci binding"
    bdf=$(echo "$bdf" | tr 'A-F' 'a-f')
    dev=/sys/bus/pci/devices/$bdf
    index=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f' | awk -F', ' -v b="$bdf" 'substr($2, length($2) - 11) == b {print $1}')
    [ -n "$index" ] && [ "$index" != 0 ] || die "$bdf is not a GPU other than GPU0 on the nvidia driver"
    [ "$index" = "$CUDA_VISIBLE_DEVICES" ] || die "the lock is for GPU $CUDA_VISIBLE_DEVICES, $bdf is GPU $index"
    group=()
    for f in "$dev"/iommu_group/devices/*; do group+=("$(basename "$f")"); done
    for f in "${group[@]}"; do [ "${f%.*}" = "${bdf%.*}" ] || die "IOMMU group of $bdf also holds $f"; done
    iommu=$(basename "$(readlink -f "$dev/iommu_group")")
    payload=${IB_GPU_PAYLOAD:-$HOME/.cache/inference-bench/appliance-vfio/payload}
    [ -f "$payload/payload.env" ] || "$repo/crates/appliance/scripts/gpu-payload.sh" "$payload"
    grep -qx "release=$release" "$payload/payload.env" || die "the payload in $payload was built for another kernel"
    (cd "$repo" && cargo build --release -p inference-bench-appliance &&
        CARGO_TARGET_DIR=$target-driver-host cargo build --release -p inference-bench-server --features driver-host)
    vcpus=${IB_JITTER_VCPUS:-8}
    guest_spec=/var/lib/inference-bench/jitter/$model_id.toml
    server_config "127.0.0.1:8080" "$guest_spec" >"$results/guest-server.toml"
    (cd "$repo" && "$target/release/appliance" build crates/appliance/gpu/driver-host.toml \
        --var kernel="$kernel" --var release="$release" --var e2fsck="$e2fsck" \
        --var server="$target-driver-host/release/inference-bench-server" \
        --var config="$results/guest-server.toml" --var payload="$payload" \
        --var isolated="$((vcpus - 1))" \
        --var stub="$stub" --var version=1 --var out="$results/out") | tee "$results/build.txt"
    "$target/release/appliance" disk "$results/out/inference-bench.efi" --out "$results/boot.raw" >/dev/null
    data=$work/data
    mkdir -p "$data/jitter/$model_id"
    cp -a "$model_dir"/. "$data/jitter/$model_id/"
    sed "s#@CHECKPOINT@#/var/lib/inference-bench/jitter/$model_id#" "$repo/crates/specrt/scripts/qwen3.5-4b-nvfp4.toml.in" >"$data/jitter/$model_id.toml"
    truncate -s "$(($(du -sbL "$data" | cut -f1) / 1073741824 + 4))G" "$results/data.img"
    "$mkfs_ext4" -q -F -L ib-data -d "$data" "$results/data.img" || die "mkfs.ext4 failed"
    rm -rf "$data"
    host_cpus=($(taskset -cp $$ | awk -F': ' '{print $2}' | tr ',' '\n' | while IFS=- read -r a b; do seq "$a" "${b:-$a}"; done))
    pin_vcpus() {
        local i=0 tid
        for tid in $(echo '{"execute":"qmp_capabilities"}{"execute":"query-cpus-fast"}' | socat - "unix-connect:$work/qmp" | tail -1 | jq -r '.return[]."thread-id"'); do
            taskset -pc "${host_cpus[$(( ${#host_cpus[@]} - vcpus + i ))]}" "$tid" >/dev/null
            i=$((i + 1))
        done
        echo "pinned $i vCPU threads to host cpus ${host_cpus[*]: -$vcpus}"
    }
    bind_vfio() {
        sudo nvidia-smi -i "$index" -pm 0 >/dev/null
        holders=$(sudo lsof -t "/dev/nvidia$index" 2>/dev/null | tr '\n' ' ')
        [ -z "$holders" ] || die "processes still hold /dev/nvidia$index: $holders"
        sudo modprobe vfio-pci
        for f in "${group[@]}"; do
            echo vfio-pci | sudo tee "/sys/bus/pci/devices/$f/driver_override" >/dev/null
            [ -e "/sys/bus/pci/devices/$f/driver" ] && echo "$f" | sudo tee "/sys/bus/pci/devices/$f/driver/unbind" >/dev/null
            echo "$f" | sudo tee /sys/bus/pci/drivers_probe >/dev/null
        done
        for _ in $(seq 50); do [ -e "/dev/vfio/$iommu" ] && break; sleep 0.1; done
        sudo chown "$(id -u)" "/dev/vfio/$iommu"
        sudo prlimit --pid $$ --memlock=unlimited:unlimited
    }
    give_back() {
        [ -n "$qemu_pid" ] && { kill "$qemu_pid" 2>/dev/null; wait "$qemu_pid" 2>/dev/null; qemu_pid=; }
        for f in "${group[@]}"; do
            echo "$f" | sudo tee /sys/bus/pci/drivers/vfio-pci/unbind >/dev/null 2>&1 || true
            echo "" | sudo tee "/sys/bus/pci/devices/$f/driver_override" >/dev/null
            echo "$f" | sudo tee /sys/bus/pci/drivers_probe >/dev/null
        done
        sudo nvidia-smi -i "$index" -pm 1 >/dev/null || true
    }
    cleanup_hooks+=(give_back)
    host_arm() {
        bind_vfio
        cp "$ovmf_vars" "$results/vars.fd"
        "$qemu" -enable-kvm -cpu host,host-phys-bits=on -smp "$vcpus" -m 24G -machine q35 \
            -display none -vga none -serial "file:$work/console.log" -monitor "unix:$work/mon,server,nowait" \
            -qmp "unix:$work/qmp,server,nowait" \
            -fw_cfg name=opt/ovmf/X-PciMmio64Mb,string=262144 \
            -drive "if=pflash,format=raw,readonly=on,file=$ovmf_code" \
            -drive "if=pflash,format=raw,file=$results/vars.fd" \
            -drive "file=$results/data.img,format=raw,if=virtio,cache=none,aio=native" \
            -drive "file=$results/boot.raw,format=raw,if=virtio" \
            -device "vfio-pci,host=$bdf" \
            -netdev "user,id=n0,hostfwd=tcp:127.0.0.1:$vm_port-:8080" -device virtio-net-pci,netdev=n0 \
            -no-reboot &
        qemu_pid=$!
        sleep 1
        pin_vcpus | tee -a "$results/rounds.txt"
        for _ in $(seq 6000); do
            kill -0 "$qemu_pid" 2>/dev/null || die "QEMU exited"
            curl -sf -m 1 "http://127.0.0.1:$vm_port/health" | jq -e --arg m "$model_id" '.loaded_models | index($m)' >/dev/null 2>&1 && break
            sleep 0.1
        done
        bench "http://127.0.0.1:$vm_port" "$results/driver-host-r$round.json" | sed "s/^/driver-host r$round /" | tee -a "$results/rounds.txt"
        grep -a "decode thread\|user processes\|GPUs up" "$work/console.log" | tee "$results/driver-host-r$round.console" | head -5
        power_off
        give_back
    }
fi

for round in $(seq "$rounds"); do
    echo "== round $round"
    debian_arm debian
    debian_arm debian-aa
    debian_arm debian-pinned "decode_cpu = ${IB_JITTER_HOST_CPU:-$(($(nproc) - 1))}"
    [ -z "$window" ] || host_arm
done

echo "== verdict over $rounds rounds (p99 ratio to Debian, median of rounds; keep at or under $keep)"
ratio() {
    local arm=$1 key=$2
    for r in $(seq "$rounds"); do
        jq -n --slurpfile a "$results/debian-r$r.json" --slurpfile b "$results/$arm-r$r.json" "\$b[0].summary.$key.p99 / \$a[0].summary.$key.p99"
    done | sort -g | awk '{v[NR] = $1} END {printf "%.3f", v[int((NR + 1) / 2)]}'
}
arms="debian-aa debian-pinned"
[ -z "$window" ] || arms="$arms driver-host"
ceiling() {
    local key=$1
    for r in $(seq "$rounds"); do
        jq -n --slurpfile a "$results/debian-r$r.json" "\$a[0].summary.$key.p50 / \$a[0].summary.$key.p99"
    done | sort -g | awk '{v[NR] = $1} END {printf "%.3f", v[int((NR + 1) / 2)]}'
}
echo "debian p50/p99 (the best p99 ratio any profile can reach) step $(ceiling step_ms) itl $(ceiling itl_ms)" | tee -a "$results/verdict.txt"
for arm in $arms; do
    echo "$arm step_p99_ratio $(ratio "$arm" step_ms) itl_p99_ratio $(ratio "$arm" itl_ms)" | tee -a "$results/verdict.txt"
done
if [ -n "$window" ]; then
    s=$(ratio driver-host step_ms)
    i=$(ratio driver-host itl_ms)
    awk -v s="$s" -v i="$i" -v k="$keep" 'BEGIN { exit !(s <= k && i <= k) }' &&
        echo "KEEP the driver host profile: p99 improves by 5% or more" ||
        echo "DROP the driver host profile: p99 does not improve by 5%, keep the plain appliance"
fi | tee -a "$results/verdict.txt"
echo "== results in $results"
