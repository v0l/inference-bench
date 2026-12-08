#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)

basalt_dir=${BASALT_DIR:-/mnt/data/tmp/basalt}
basalt_pack=${BASALT_PACK:-/core/Backup/models/basalt/Qwen3.8-27B-QUASAR-NVFP4.basalt}
basalt_py=${BASALT_PY:-/mnt/data/tmp/basalt-venv/bin/python}
ours_bin=${OURS_BIN:-${CARGO_TARGET_DIR:-/mnt/data/cargo-target/inference-bench}/release/inference-bench-server}
ours_spec=${OURS_SPEC:-$here/../tests/fixtures/qwen3.8-27b-quasar-nvfp4.toml}
out=${OUT:-$root/docs/generated/perf/basalt}
rounds=${ROUNDS:-3}
depths=${DEPTHS:-512,4096,32768}
ram_reserve=${RAM_RESERVE_MIB:-8192}
configs=${CONFIGS:-basalt-spec ours-mtp basalt-plain ours-plain}
port=${PORT:-18543}
py=${PY:-python3}
max_len=40000

mkdir -p "$out"
work=$(mktemp -d /mnt/data/tmp/basalt-compare.XXXX)
unit=basalt-compare-$port

stop_server() {
    systemctl --user stop "$unit" 2>/dev/null || true
    systemctl --user reset-failed "$unit" 2>/dev/null || true
}
trap 'stop_server; rm -rf "$work"' EXIT

swap_used_mib() { awk '/SwapTotal/ {t=$2} /SwapFree/ {f=$2} END {print int((t-f)/1024)}' /proc/meminfo; }
pressure() { head -1 /proc/pressure/memory; }

ours_config() {
    local speculate=$1
    cat <<EOF
bind = "127.0.0.1:$port"
max_num_seqs = 1
max_model_len = $max_len
kv_cache_gb = 4
max_batched_tokens = 8192
tool_parser = "xml_function"
reasoning_parser = "think_tags"

[speculative]
enabled = $speculate
draft_tokens = 2

[runtime]
prefill_chunk = 4096
kv_dtype = "f16"
swap_rows = false

[runtime.prefix_cache]
enabled = true
max_snapshots = 4

[[models]]
id = "qwen3.8-27b"
model = "$ours_spec"
preload = true
EOF
}

start_basalt() {
    local spec=$1
    systemd-run --user --unit="$unit" --collect -q -p MemoryMax=16G -p MemorySwapMax=0 \
        -E CUDA_VISIBLE_DEVICES=1 -E CUDA_DEVICE_ORDER=PCI_BUS_ID -E HOME="$HOME" -E PATH="$PATH" \
        --working-directory="$basalt_dir" \
        -p StandardOutput="file:$work/server.log" -p StandardError="file:$work/server.log" \
        "$basalt_dir/bin/basalt" serve --model "$basalt_pack" --python "$basalt_py" --host 127.0.0.1 --port "$port" \
        --gpu 0 --max-context "$max_len" --kv fp16 --ram-reserve-mib "$ram_reserve" --spec "$spec"
}

start_ours() {
    local speculate=$1
    ours_config "$speculate" >"$work/ours.toml"
    systemd-run --user --unit="$unit" --collect -q -p MemoryMax=16G -p MemorySwapMax=0 \
        -E CUDA_VISIBLE_DEVICES=1 -E CUDA_DEVICE_ORDER=PCI_BUS_ID -E HOME="$HOME" -E PATH="$PATH" \
        -p StandardOutput="file:$work/server.log" -p StandardError="file:$work/server.log" \
        "$ours_bin" --config "$work/ours.toml"
}

wait_ready() {
    for _ in $(seq 600); do
        if curl -sf "localhost:$port/v1/models" >/dev/null 2>&1 && curl -sf -m 600 "localhost:$port/v1/chat/completions" -H 'content-type: application/json' \
            -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0}' >/dev/null 2>&1; then
            return 0
        fi
        systemctl --user is-active "$unit" >/dev/null || { tail -20 "$work/server.log" >&2; return 1; }
        sleep 1
    done
    return 1
}

server_pids() {
    local cg
    cg=$(systemctl --user show -p ControlGroup --value "$unit")
    cat "/sys/fs/cgroup$cg/cgroup.procs" 2>/dev/null || true
}

peak_vram_loop() {
    local file=$1 peak=0
    while true; do
        local pids used
        pids=$(server_pids | tr '\n' ' ')
        used=$(nvidia-smi --query-compute-apps=pid,gpu_bus_id,used_memory --format=csv,noheader,nounits | awk -F', ' -v p=" $pids" 'index(p, " " $1 " ") && $2 ~ /21:00.0/ {s += $3} END {print s + 0}')
        [ "$used" -gt "$peak" ] && peak=$used
        echo "$peak" >"$file"
        sleep 0.5
    done
}

run_one() {
    local config=$1 round=$2
    local engine=${config%%-*} mode=${config#*-}
    local tag=$config.r$round
    stop_server
    : >"$work/server.log"
    local swap0 p0 t0
    swap0=$(swap_used_mib)
    p0=$(pressure)
    t0=$(date +%s)
    case $config in
        basalt-spec) start_basalt 16 ;;
        basalt-plain) start_basalt 0 ;;
        ours-mtp) start_ours true ;;
        ours-plain) start_ours false ;;
    esac
    wait_ready || { echo "$tag: server did not come up" >&2; cp "$work/server.log" "$out/$tag.server.log"; return 1; }
    local load_s=$(( $(date +%s) - t0 ))
    local base_free
    base_free=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)
    peak_vram_loop "$work/peak" &
    local sampler=$!
    local model
    model=$(curl -sf "localhost:$port/v1/models" | jq -r '.data[0].id')
    ${CLIENT:-$py $here/basalt_client.py} --base "http://127.0.0.1:$port" --model "$model" --label "$tag" --out "$out/$tag.json" --depths "$depths" || echo "$tag client failed" >&2
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
    local swap1 p1
    swap1=$(swap_used_mib)
    p1=$(pressure)
    jq -n --arg tag "$tag" --arg engine "$engine" --arg mode "$mode" --argjson load_s "$load_s" --argjson peak_mib "$(cat "$work/peak")" \
        --argjson gpu1_used_after_load_mib "$base_free" --argjson swap_before_mib "$swap0" --argjson swap_after_mib "$swap1" \
        --arg pressure_before "$p0" --arg pressure_after "$p1" --arg model "$model" \
        '{tag: $tag, engine: $engine, mode: $mode, model_id: $model, load_s: $load_s, peak_process_vram_mib: $peak_mib, gpu1_used_after_load_mib: $gpu1_used_after_load_mib,
          swap_before_mib: $swap_before_mib, swap_after_mib: $swap_after_mib, pressure_before: $pressure_before, pressure_after: $pressure_after}' >"$out/$tag.meta.json"
    grep -E "done |accept|acc=" "$work/server.log" | tail -20 >"$out/$tag.server-tail.log" || true
    stop_server
    if [ "$(( swap1 - swap0 ))" -gt 1024 ]; then
        echo "swap grew by $(( swap1 - swap0 )) MiB during $tag, stopping" >&2
        exit 3
    fi
    sleep 5
}

if [ "${1:-}" = --one ]; then
    [ "${CUDA_VISIBLE_DEVICES:-}" = 1 ] || { echo "--one runs under gpu-run 1" >&2; exit 1; }
    run_one "$2" "$3"
    exit 0
fi

for round in $(seq "$rounds"); do
    order=$configs
    if [ $(( round % 2 )) -eq 0 ]; then
        order=$(echo $configs | tr ' ' '\n' | tac | tr '\n' ' ')
    fi
    for config in $order; do
        ~/.agents/bin/gpu-run 1 --min-free 40000 -- "$0" --one "$config" "$round"
    done
done
"$py" "$here/basalt_report.py" "$out"
