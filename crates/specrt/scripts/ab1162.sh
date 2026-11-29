#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
B=${BENCH:-/mnt/data/cargo-target/inference-bench/release/bench}
spec=${SPEC:-tests/fixtures/qwen3.8-27b-nvfp4.toml}
lens=${LENS:-1024,4096}
rounds=${ROUNDS:-3}
for round in $(seq 1 "$rounds"); do
    for arm in cp tma; do
        if [ "$arm" = cp ]; then set=(--set runtime.fp4_tma=false); else set=(); fi
        echo "== round $round $arm"
        nice -n 15 "$B" --runs 3 "${set[@]}" "$spec" "$lens" 16 2>&1 | grep -E "prompt=|gemm_select"
    done
done
