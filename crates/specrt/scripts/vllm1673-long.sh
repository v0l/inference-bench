#!/usr/bin/env bash
set -uo pipefail
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "run as ~/.agents/bin/gpu-run 1 --min-free 40000 -- $0" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-/tmp/nsys1673v}
port=${PORT:-18402}
model=${MODEL:-orcarouter/Qwen3.8-27B-Uncensored-NVFP4}
venv=${VENV:-$HOME/.venv-vllm}
unit=vllm1673-long-$port
mkdir -p "$out"
log=$out/vllm-long.log

ids() {
    local n=$1 salt=$2 i s=""
    for ((i = 0; i < n; i++)); do s+="$((1000 + (i * 7 + salt * 131) % 5000)),"; done
    echo "[${s%,}]"
}

complete() {
    local len=$1 new=$2 salt=$3
    curl -sf "localhost:$port/v1/completions" -H 'content-type: application/json' \
        -d "{\"model\":\"qwen3.8-27b\",\"prompt\":$(ids "$len" "$salt"),\"max_tokens\":$new,\"min_tokens\":$new,\"temperature\":0,\"ignore_eos\":true}" >/dev/null
}

stop_vllm() {
    if systemctl --user is-active "$unit.service" >/dev/null 2>&1; then
        systemctl --user kill -s INT --kill-whom=main "$unit.service" 2>/dev/null
        for _ in $(seq 24); do
            systemctl --user is-active "$unit.service" >/dev/null 2>&1 || break
            sleep 5
        done
    fi
    systemctl --user stop "$unit.service" 2>/dev/null
    systemctl --user reset-failed "$unit.service" 2>/dev/null
    pkill -f "vllm serve .*--port $port" 2>/dev/null
}

free_mib() { nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" --query-gpu=memory.free --format=csv,noheader,nounits; }
free=$(free_mib)
if [ "$free" -lt 36000 ]; then echo "only $free MiB free, need 36000" >&2; exit 1; fi

prefix=$out/vllm1673
nsys="nsys profile --cuda-graph-trace=node --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=repeat:8 --force-overwrite=true -o ${prefix}-%n"
rm -f "$prefix"*.nsys-rep
trap stop_vllm EXIT
systemd-run --user -E CUDA_VISIBLE_DEVICES -E CUDA_DEVICE_ORDER --collect --unit "$unit" -p MemoryMax=24G -p MemorySwapMax=0 \
    -E MAX_JOBS=3 -E NVCC_THREADS=2 -E HF_HOME="$HOME/.cache/huggingface" \
    -E PYTHONPATH="$HOME/vllm-middleware" -E PATH="$venv/bin:/usr/local/cuda/bin:$PATH" \
    $nsys \
    "$venv/bin/vllm" serve "$model" \
    --served-model-name qwen3.8-27b \
    --max-num-batched-tokens 16384 --max-num-seqs 8 --max-model-len 24576 \
    --override-generation-config '{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0}' \
    --host 127.0.0.1 --port "$port" \
    --gpu-memory-utilization 0.38 --kv-cache-memory-bytes 3G \
    --skip-mm-profiling --mm-processor-cache-gb 0 --safetensors-load-strategy lazy --enable-prefix-caching --kv-cache-dtype fp8 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
    --profiler-config '{"profiler":"cuda"}' >/dev/null 2>&1
for _ in $(seq 120); do
    curl -sf "localhost:$port/v1/models" >/dev/null && break
    systemctl --user is-active "$unit.service" >/dev/null || { journalctl --user -u "$unit.service" -n 30 --no-pager; exit 1; }
    sleep 5
done
curl -sf "localhost:$port/v1/models" >/dev/null || { echo "vllm did not come up" >&2; exit 1; }
echo "vllm up, free $(free_mib) MiB" | tee -a "$log"

for i in $(seq 8); do complete 13000 40 "$((100 + i))" & done
wait
curl -sf -X POST "localhost:$port/start_profile" >/dev/null || { echo "start_profile failed" >&2; exit 1; }
for i in $(seq 8); do complete 13000 40 "$((600 + i))" & done
wait
curl -sf -X POST "localhost:$port/stop_profile" >/dev/null
echo "vllm long13k batch8 done" | tee -a "$log"
sleep 5
metrics() { curl -s "localhost:$port/metrics" | grep -E '^vllm:spec_decode_num_(drafts|accepted_tokens|draft_tokens)_total' | tee -a "$log"; }
metrics
stop_vllm
trap - EXIT
for f in "$prefix"*.nsys-rep; do nsys export --type sqlite --force-overwrite true -o "${f%.nsys-rep}" "$f"; done
echo done
