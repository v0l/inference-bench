#!/usr/bin/env bash
set -euo pipefail
test_name="${1:-the_real_nvfp4}"
avail() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
while [ "$(avail)" -lt 47000 ]; do sleep 20; done
cargo test -p inference-bench-specrt --test suite --no-run
exec ~/.agents/bin/gpu-run 1 --min-free 52000 -- cargo test -p inference-bench-specrt --test suite "qwen4::$test_name" -- --ignored --nocapture --test-threads=1
