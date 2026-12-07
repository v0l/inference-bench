#!/usr/bin/env bash
set -uo pipefail
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "run as ~/.agents/bin/gpu-run 1 --min-free 40000 -- $0" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
here=$(cd "$(dirname "$0")" && pwd)
bin=${BIN:?inference-bench binary}
out=${OUT:-/tmp/nsys1673}
port=${PORT:-18673}
spec=$out/nsys1673.toml
mkdir -p "$out"
cp "$here/../tests/fixtures/qwen3.8-27b-nvfp4.toml" "$spec"
[ -z "${RUNTIME_EXTRA:-}" ] || printf '%s\n' "$RUNTIME_EXTRA" >>"$spec"
printf '\n[runtime.prefix_cache]\nenabled = true\n' >>"$spec"
nsys profile --cuda-graph-trace=node --trace=cuda -o "$out/round8" --force-overwrite true \
    "$bin" serve --bind 127.0.0.1:$port --model "$spec" --max-num-seqs 8 --max-model-len 24576 --kv-cache-gb 26 --max-concurrent 1 >"$out/server.log" 2>&1 &
server=$!
for _ in $(seq 300); do
    curl -sf "localhost:$port/v1/models" >/dev/null && break
    sleep 1
done
curl -sf "localhost:$port/v1/completions" -H 'content-type: application/json' -d '{"model":"nsys1673","prompt":"hello","max_tokens":4}' >/dev/null
"$bin" loadtest --url "http://127.0.0.1:$port" --model nsys1673 --json --requests 8 --rate 0 --clients 8 \
    --mix "1:${CTX:-12k-14k}" --output 400-500 --prefixes 2 --prefix-share 0.9 --fresh 0.4 --seed 7 >"$out/load.json"
kill -INT $server
wait $server 2>/dev/null || true
nsys export --type sqlite --force-overwrite true -o "$out/round8.sqlite" "$out/round8.nsys-rep"
