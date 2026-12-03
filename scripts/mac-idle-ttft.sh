#!/bin/bash
bin=$1
model=$2
out=$3
: > "$out"
for round in 1 2 3; do
  for idle in 300 900; do
    if [ $((round % 2)) = 1 ]; then order="0 60"; else order="60 0"; fi
    for warm in $order; do
      sudo purge
      echo "round=$round load=$(sysctl -n vm.loadavg)" >> "$out"
      MODEL=$model IDLE_S=$idle KEEP_WARM=$warm "$bin" time_to_first_token_after_idle --ignored --nocapture 2>&1 | grep '^TTFT' | sed "s/^/round=$round /" >> "$out"
    done
  done
done
echo FINISHED >> "$out"
