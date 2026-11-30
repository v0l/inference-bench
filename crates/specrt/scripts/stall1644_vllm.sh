#!/usr/bin/env bash
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-/tmp/ib1644}
mkdir -p "$out"
systemd-run --user --unit=ib-1644-vllm --collect -q -p MemoryMax=24G -E HOME="$HOME" -E PATH="$PATH" \
    --working-directory="$PWD" "$here/vllm27b_serve.sh" mtp
trap 'systemctl --user stop ib-1644-vllm 2>/dev/null' EXIT
for _ in $(seq 900); do
    curl -sf localhost:8011/v1/models >/dev/null && break
    systemctl --user is-active -q ib-1644-vllm || { journalctl --user -u ib-1644-vllm -n 20 --no-pager; exit 1; }
    sleep 1
done
curl -sf localhost:8011/v1/completions -H 'content-type: application/json' -d '{"model":"qwen3.8-27b","prompt":"hello","max_tokens":4}' >/dev/null || exit 1
URL=http://127.0.0.1:8011 MODEL=qwen3.8-27b TAG=${TAG:-vllm} "$here/stall1644.sh"
