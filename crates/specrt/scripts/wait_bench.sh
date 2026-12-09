#!/usr/bin/env bash
set -euo pipefail
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "run as ~/.agents/bin/gpu-run 1 -- $0" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
here=$(cd "$(dirname "$0")" && pwd)
bin=${BIN:-/mnt/data/cargo-target/inference-bench-2279/release/inference-bench}
model=${MODEL_DIR:-$HOME/.cache/specrt-models/Qwen3.5-4B-NVFP4}
out=${OUT:-/tmp/wait_bench}
port=${PORT:-18279}
mkdir -p "$out"
free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" --query-gpu=memory.free --format=csv,noheader,nounits)
[ "${NEED_MIB:-12000}" -le "$free" ] || { echo "only $free MiB free" >&2; exit 1; }

threads() {
    for t in /proc/$1/task/*; do
        echo "$(cat $t/comm) $(awk '{print $14+$15}' $t/stat)"
    done
}

round() {
    wait_mode=$1
    clients=$2
    tag=$3
    spec=$out/$wait_mode.toml
    sed "s#@CHECKPOINT@#$model#" "${SPEC_IN:-$here/qwen3.5-4b-nvfp4.toml.in}" | sed "s/^prefill_chunk = 4096/prefill_chunk = 4096\nwait = \"$wait_mode\"/" >"$spec"
    "$bin" serve --bind 127.0.0.1:$port --model "$spec" --max-num-seqs ${SEQS:-16} --max-model-len 4096 --kv-cache-gb ${KV_GB:-2} >"$out/$tag.server.log" 2>&1 &
    server=$!
    for _ in $(seq ${WAIT_S:-240}); do
        curl -sf "localhost:$port/v1/models" >/dev/null && break
        kill -0 $server 2>/dev/null || { tail -5 "$out/$tag.server.log"; return 1; }
        sleep 1
    done
    curl -sf -m 300 localhost:$port/v1/completions -H 'content-type: application/json' -d "{\"model\":\"$wait_mode\",\"prompt\":\"hello\",\"max_tokens\":8}" >/dev/null
    "$bin" loadtest --url "http://127.0.0.1:$port" --model $wait_mode --json --requests 4 --rate 0 --clients 4 --mix "1:50-60" --output 64-64 >/dev/null 2>&1 || true
    threads $server >"$out/$tag.before"
    start=$(date +%s.%N)
    "$bin" loadtest --url "http://127.0.0.1:$port" --model $wait_mode --json --requests $((clients * 3)) --rate 0 --clients $clients \
        --mix "1:50-60" --output 512-512 >"$out/$tag.json" 2>"$out/$tag.err" &
    lt=$!
    sleep 4
    top -H -b -n 1 -p $server | head -20 >"$out/$tag.top"
    wait $lt
    end=$(date +%s.%N)
    threads $server >"$out/$tag.after"
    echo "$start $end" >"$out/$tag.wall"
    kill $server 2>/dev/null || true
    wait $server 2>/dev/null || true
}

for spec_round in "$@"; do
    IFS=: read -r mode clients tag <<<"$spec_round"
    round "$mode" "$clients" "$tag"
done
