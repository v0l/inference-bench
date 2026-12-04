#!/bin/bash
D=${WINDOW_DIR:?WINDOW_DIR is required}
BIN=${1:?usage: gpu-window-tests.sh <test binary> <test name>...}
shift
GPU_RUN=${GPU_RUN:-"$HOME/.agents/bin/gpu-run 1 --min-free 2000 --"}
CUTOFF=${TEST_CUTOFF:-1200}
rm -f $D/result $D/test.log
echo "tests start $(date +%T)" >> $D/window.log
export SPECRT_REF_DIR=${SPECRT_REF_DIR:-/tmp/ref1866}
timeout $CUTOFF $GPU_RUN bash -c '
  bin=$1; shift
  rc=0
  for t in "$@"; do
    echo "=== $t $(date +%T)"
    "$bin" --ignored --exact "$t" --test-threads=1 --nocapture || rc=1
  done
  exit $rc
' _ "$BIN" "$@" > $D/test.log 2>&1
echo $? > $D/result
echo "tests end $(date +%T) status=$(cat $D/result)" >> $D/window.log
bash -c "cat $D/test.log; echo status=\$(cat $D/result)"
exec sleep 3600
