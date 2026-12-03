#!/usr/bin/env bash
set -uo pipefail

BEFORE=${BEFORE:?bench binary before}
AFTER=${AFTER:?bench binary after}
MODEL=${MODEL:-$HOME/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf}
ROUNDS=${ROUNDS:-3}
RUNS=${RUNS:-5}
TRIES=${TRIES:-3}
OUT=${OUT:-$HOME/bench-out/format-ab}
mkdir -p "$OUT"

quiet() {
  local one fifteen
  read -r one _ fifteen < <(sysctl -n vm.loadavg | tr -d '{}')
  awk -v a="$one" -v b="$fifteen" 'BEGIN { exit !(a < b) }'
}

load() {
  sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1 "/" $3}'
}

wait_quiet() {
  for _ in $(seq 1 30); do
    quiet && return 0
    sleep 10
  done
  return 1
}

cell() {
  local label=$1 bin=$2 round=$3
  for try in $(seq 1 "$TRIES"); do
    if ! wait_quiet; then
      echo "round $round $label try $try: busy at start $(load)"
      continue
    fi
    local start=$(load)
    "$bin" --metal --runs "$RUNS" "$MODEL" 128 128 > "$OUT/r$round.$label.txt" 2>&1
    if quiet; then
      local tps=$(grep -o "decode=[0-9.]*" "$OUT/r$round.$label.txt" | head -1 | cut -d= -f2)
      echo "round $round $label decode=$tps tok/s load start $start end $(load)"
      return
    fi
    echo "round $round $label try $try: busy at end $(load)"
  done
  echo "round $round $label unmeasured"
}

for round in $(seq 1 "$ROUNDS"); do
  if [ $((round % 2)) -eq 1 ]; then order="before after"; else order="after before"; fi
  for label in $order; do
    bin=$BEFORE
    [ "$label" = after ] && bin=$AFTER
    cell "$label" "$bin" "$round"
  done
done
