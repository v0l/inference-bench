#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export TEST_SWEEP=1
export CARGO_INCREMENTAL=0
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_PROFILE_TEST_DEBUG=0
export CUDA_VISIBLE_DEVICES=

exec cargo nextest run --config .config/cargo-ci.toml --locked --profile sweep --run-ignored all \
  -p inference-bench-specrt -p inference-bench-kirlang -p inference-bench-kir --test suite "$@"
