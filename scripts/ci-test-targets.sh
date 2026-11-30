#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
declare -A seen
args=(--lib --bins)
add() {
  if [ -z "${seen[$1]:-}" ]; then
    seen[$1]=1
    args+=(--test "$1")
  fi
}
for f in crates/*/tests/*.rs; do
  tests=$(grep -cE '#\[(tokio::)?test' "$f" || true)
  ignored=$(grep -c '#\[ignore' "$f" || true)
  if grep -q '^fn main()' "$f" || [ "$tests" -gt "$ignored" ]; then
    add "$(basename "$f" .rs)"
  fi
done
for m in crates/*/tests/*/main.rs; do
  [ -f "$m" ] || continue
  add "$(basename "$(dirname "$m")")"
done
echo "${args[@]}"
