#!/usr/bin/env bash
set -uo pipefail
gpu=${GPU:-1}
mhz=${MHZ:-1600}
[ "$gpu" = 0 ] && { echo "capped_clock: never GPU0" >&2; exit 2; }
[ $# -ge 1 ] || { echo "usage: GPU=1 MHZ=1600 capped_clock.sh cmd args..." >&2; exit 2; }
log=${CLOCK_LOG:-/tmp/capped_clock.$$.csv}
sudo -n nvidia-smi -i "$gpu" -lgc "$mhz,$mhz" >/dev/null || exit 2
trap 'sudo -n nvidia-smi -i "$gpu" -rgc >/dev/null' EXIT
nvidia-smi -i "$gpu" --query-gpu=clocks.sm,power.draw --format=csv,noheader -lms 250 >"$log" &
mon=$!
"$@"
rc=$?
kill "$mon"
sort "$log" | awk -F, '{print $1}' | sort | uniq -c | sort -rn | head -3 >&2
exit $rc
