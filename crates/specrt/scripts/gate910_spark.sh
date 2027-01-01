#!/usr/bin/env bash
set -uo pipefail
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "run as ~/.agents/bin/gpu-run 1 -- $0" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
root=$HOME/ib-gates/910
target=$HOME/ib-gates-target/910
mkdir -p "$target"
systemd-run --user -E CUDA_VISIBLE_DEVICES -E CUDA_DEVICE_ORDER --wait --collect -P -q -p MemoryMax=16G -p MemorySwapMax=0 -p WorkingDirectory="$root" \
    --setenv=PATH="$PATH" --setenv=HOME="$HOME" --setenv=CARGO_TARGET_DIR="$target" --setenv=CARGO_BUILD_JOBS=6 \
    bash -lc "cargo test -p inference-bench-specrt --release --test suite -- vision_multi_gpu:: --include-ignored --test-threads=1 --nocapture 2>&1 | grep -E '^test |KL|panicked|test result|^error'"
