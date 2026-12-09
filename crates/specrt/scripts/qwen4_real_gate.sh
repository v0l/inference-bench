#!/usr/bin/env bash
set -euo pipefail
: "${QWEN4_REAL_REF_DIR:?folder with real.ref.json and real.logits.bin}"
avail() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
while [ "$(avail)" -lt 47000 ]; do sleep 20; done
cargo test -p inference-bench-specrt --test qwen4 --no-run
exec ~/.agents/bin/gpu-run 1 --min-free 52000 -- cargo test -p inference-bench-specrt --test qwen4 the_real_nvfp4 -- --ignored --nocapture
