#!/bin/bash
bin=$1
out=$2
shift 2
: > "$out"
quiet() {
  for _ in $(seq 1 360); do
    read -r l1 l5 l15 < <(sysctl -n vm.loadavg | tr -d '{}')
    if awk -v a="$l1" -v b="$l15" 'BEGIN { exit !(a < b && a < 12) }'; then return; fi
    sleep 10
  done
}
for round in 1 2 3; do
  if [ $((round % 2)) = 1 ]; then order="0 60"; else order="60 0"; fi
  for model in "$@"; do
    for warm in $order; do
      quiet
      echo "round=$round model=$(basename "$model") keep_warm_s=$warm load=$(sysctl -n vm.loadavg)" >> "$out"
      "$bin" --metal --runs 5 --set runtime.keep_warm_s=$warm "$model" 128 128 2>&1 | grep 'decode=' >> "$out"
    done
  done
done
echo FINISHED >> "$out"
