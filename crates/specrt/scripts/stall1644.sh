#!/usr/bin/env bash
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tag=${TAG:?arm name}
out=${OUT:-/tmp/ib1644}
port=${PORT:-18344}
mkdir -p "$out"
trace() {
    "$1" loadtest --url "$2" --model "$3" --json --requests "${REQUESTS:-60}" --rate "${RATE:-0.3}" --clients "${CLIENTS:-8}" \
        --mix "${MIX:-1:13k-18k}" --output "${OUTPUT:-300-1100}" --prefixes "${PREFIXES:-2}" --prefix-share "${SHARE:-0.9}" \
        --fresh "${FRESH:-0.4}" --seed "${SEED:-7}" >"$out/$tag.json"
}
if [ -n "${URL:-}" ]; then
    trace "${LOADTEST_BIN:?inference-bench binary for the load generator}" "$URL" "${MODEL:?served model name}"
    curl -s "$URL/metrics" >"$out/$tag.metrics"
    python3 "$here/stall1644.py" "$out/$tag.json" "$tag" | tee -a "$out/report.txt"
    exit 0
fi
bin=${BIN:?inference-bench binary}
spec=$out/stall1644.toml
cp "$here/../tests/fixtures/qwen3.8-27b-nvfp4.toml" "$spec"
printf '\n[runtime.prefix_cache]\nenabled = true\n' >>"$spec"
[ -n "${RUNTIME_EXTRA:-}" ] && sed -i "s/^\[runtime\]\$/[runtime]\n$RUNTIME_EXTRA/" "$spec"
model=stall1644
RUST_LOG=${RUST_LOG:-info} "$bin" --log-format json serve --bind 127.0.0.1:$port --model "$spec" --max-num-seqs 8 --max-model-len 40960 \
    --kv-cache-gb "${KV_GB:-26}" --max-concurrent 1 ${SERVE_ARGS:-} >"$out/$tag.server.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null || true' EXIT
for _ in $(seq 300); do
    curl -sf "localhost:$port/v1/models" >/dev/null && break
    kill -0 $server 2>/dev/null || { tail -5 "$out/$tag.server.log"; exit 1; }
    sleep 1
done
curl -sf "localhost:$port/v1/completions" -H 'content-type: application/json' \
    -d "{\"model\":\"$model\",\"prompt\":\"hello\",\"max_tokens\":4}" >/dev/null || exit 1
trace "$bin" "http://127.0.0.1:$port" "$model"
curl -s "localhost:$port/metrics" >"$out/$tag.metrics"
python3 "$here/stall1644.py" "$out/$tag.json" "$tag" "$out/$tag.server.log" | tee -a "$out/report.txt"
