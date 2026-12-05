#!/bin/bash
BIN=${1:?binary}
TEST=${2:?test name}
OUT=${3:?output file}
export SPECRT_REF_DIR=/tmp/ref1866
rm -f $OUT $OUT.status $OUT.peak
( while [ ! -f $OUT.status ]; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
    echo "$(date +%T) $free" >> $OUT.peak
    code=$(curl -s -o /dev/null -m 3 -w %{http_code} localhost:8001/v1/models)
    if [ "$free" -lt 500 ] || [ "$code" != 200 ]; then
      echo "WATCHDOG free=$free glm=$code at $(date +%T), killing $TEST" >> $OUT
      pkill -f -- "$BIN --ignored --exact $TEST"
      break
    fi
    sleep 1
  done ) &
~/.agents/bin/gpu-run 1 --min-free 2000 -- timeout 1200 $BIN --ignored --exact $TEST --test-threads=1 --nocapture >> $OUT 2>&1
echo $? > $OUT.status
wait
