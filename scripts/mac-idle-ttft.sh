#!/bin/bash
bin=$1
model=$2
out=$3
: > "$out"
quiet() {
  for _ in $(seq 1 60); do
    read -r l1 l5 l15 < <(sysctl -n vm.loadavg | tr -d '{}')
    if awk -v a="$l1" -v b="$l15" 'BEGIN { exit !(a < b) }'; then return; fi
    sleep 10
  done
}
for round in 1 2 3; do
  for idle in 300 900; do
    if [ $((round % 2)) = 1 ]; then order="0 60"; else order="60 0"; fi
    for warm in $order; do
      quiet
      sudo purge
      host=$(ps -axo pcpu,command | grep '[i]nference-bench host' | awk '{print $1}' | head -1)
      echo "round=$round load=$(sysctl -n vm.loadavg) host_cpu=${host:-none}" >> "$out"
      MODEL=$model IDLE_S=$idle KEEP_WARM=$warm "$bin" time_to_first_token_after_idle --ignored --nocapture 2>&1 | grep '^TTFT' | sed "s/^/round=$round /" >> "$out"
    done
  done
done
echo FINISHED >> "$out"
