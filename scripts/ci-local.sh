#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export CARGO_INCREMENTAL=0
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_PROFILE_TEST_DEBUG=0
export CARGO_TERM_COLOR="${CARGO_TERM_COLOR:-always}"
export CUDA_VISIBLE_DEVICES=

cargo nextest --version >/dev/null 2>&1 || { echo "cargo nextest not found: curl -LsSf https://get.nexte.st/latest/linux | tar zxf - -C ~/.cargo/bin"; exit 1; }

echo "== fmt"
cargo fmt --all --check
echo "== clippy"
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked -p inference-bench-specrt --test gpu -- -D warnings
echo "== nextest"
cargo nextest run --config .config/cargo-ci.toml --locked --workspace --profile ci --fail-fast "$@"
scripts/test-budget.sh
