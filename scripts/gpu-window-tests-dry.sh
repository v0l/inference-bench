#!/bin/bash
set -u
here=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d /tmp/gpu-window-mine.XXXX)
fake() {
  cat > $W/fake.sh <<EOF
#!/bin/bash
echo "test \$3 ... running"
[ "\$FAKE_FAIL" = "\$3" ] && { echo "test \$3 ... FAILED"; exit 101; }
echo "test result: ok. 1 passed"
EOF
  chmod +x $W/fake.sh
}
run() {
  rm -f $W/window.log $W/result
  echo ok > $W/glm_state; echo 0 > $W/glm_starts
  printf 'echo active > %s/glm_state\n' $W > $W/glm_start.sh
  export WINDOW_DIR=$W WINDOW_DRY=1 SETTLE=1 GLM_WAIT=20 WINDOW_MEM=1G WINDOW_PORT=
  export GUARD_LAUNCH=setsid
  export GPU_PIDS='kill -0 $SP 2>/dev/null && echo $SP'
  export GPU_USED='kill -0 $SP 2>/dev/null && echo 75000 || echo 300'
  export GLM_START="bash $W/glm_start.sh" GLM_RESET="true" GLM_ACTIVE="cat $W/glm_state"
  export GLM_CHECK='[ "$(cat '$W'/glm_state)" = active ] && echo 200 || echo 000'
  export GPU_RUN="env" SPECRT_REF_DIR=/nonexistent
  export SERVER_CMD="bash $here/gpu-window-tests.sh $W/fake.sh t1 t2 t3"
  export SERVER_UP="test -f $W/result"
  export ASK='read rc < '$W'/result; echo "result status=$rc" >> '$W'/window.log; cp '$W'/test.log '$W'/server.log.copy; [ "$rc" = 0 ]'
  bash $here/gpu-window.sh
}
echo "== all pass"
fake; FAKE_FAIL= run; cat $W/window.log; cat $W/test.log
grep -q "result status=0" $W/window.log && grep -q "glm answers" $W/window.log && echo "ok   pass reaches the window log" || echo "FAIL pass"
echo "== one fails"
FAKE_FAIL=t2 run; grep -E "tests|result|glm" $W/window.log
grep -q "result status=1" $W/window.log && grep -q "t2 ... FAILED" $W/test.log && grep -q "glm answers" $W/window.log && echo "ok   failure reaches the window log and GLM still restarts" || echo "FAIL failure"
pgrep -f "gpu-window-tests.sh $W" > /dev/null && echo "FAIL leftover" || echo "ok   no leftover test script"
rm -rf $W
