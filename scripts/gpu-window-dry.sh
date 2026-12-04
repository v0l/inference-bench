#!/bin/bash
set -u
here=$(cd "$(dirname "$0")" && pwd)
fail=0

check() {
  if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi
}

setup() {
  W=$(mktemp -d /tmp/gpu-window-dry.XXXX)
  echo ok > $W/glm_state
  echo 0 > $W/glm_starts
  cat > $W/glm_start.sh <<EOF
n=\$(( \$(cat $W/glm_starts) + 1 )); echo \$n > $W/glm_starts
if [ \$n = 1 ] && [ "$1" = fail ]; then echo failed > $W/glm_state; else echo active > $W/glm_state; fi
EOF
  echo "asked" > /dev/null
  cat > $W/ask.sh <<EOF
echo asked >> $W/asked.log
EOF
  export WINDOW_DIR=$W WINDOW_DRY=1 SETTLE=1 GLM_WAIT=20 WINDOW_MEM=1G WINDOW_PORT=
  export SERVER_UP="true"
  export ASK="bash $W/ask.sh"
  export GUARD_LAUNCH=setsid
  export GPU_PIDS='kill -0 $SP 2>/dev/null && echo $SP'
  export GPU_USED='kill -0 $SP 2>/dev/null && echo 75000 || echo 300'
  export GLM_START="bash $W/glm_start.sh"
  export GLM_RESET="echo reset >> $W/reset.log"
  export GLM_ACTIVE="cat $W/glm_state"
  export GLM_CHECK='[ "$(cat '$W'/glm_state)" = active ] && echo 200 || echo 000'
}

echo "== normal order and forced first start failure"
setup fail
export SERVER_CMD="sleep 301"
bash $here/gpu-window.sh
echo "exit=$?"
cat $W/window.log
check "order: server up, done, stopped, cards free, glm start" \
  "grep -o -E '^(server up|done|server stopped|cards free|glm start)' $W/window.log | head -5 | tr '\n' ',' | grep -q 'server up,done,server stopped,cards free,glm start,'"
check "first glm start failed then restarted once" "[ \"\$(cat $W/glm_starts)\" = 2 ] && [ \"\$(wc -l < $W/reset.log)\" = 1 ]"
check "guard cancelled on clean finish" "grep -q 'guard cancelled' $W/window.log"
check "no leftover server" "! pgrep -f 'sleep 301' > /dev/null"
check "no leftover guard" "! pgrep -f -- '--guard' > /dev/null"
rm -rf $W

echo "== script killed with SIGKILL in the middle"
setup ok
export SERVER_CMD="sleep 302"
export SERVER_UP="false"
setsid bash $here/gpu-window.sh > /dev/null 2>&1 &
for _ in $(seq 1 30); do [ -s $W/server.pid ] && break; sleep 0.5; done
spid=$(pgrep -f "bash $here/gpu-window.sh" | head -1)
sleep 2
check "server running before the kill" "pgrep -f 'sleep 302' > /dev/null"
kill -9 $spid
for _ in $(seq 1 40); do [ "$(cat $W/glm_starts)" -ge 1 ] && break; sleep 1; done
sleep 3
cat $W/window.log
check "guard restarted glm after the kill" "grep -q 'guard restoring' $W/window.log && [ \"\$(cat $W/glm_starts)\" = 1 ]"
check "guard stopped the window server" "! pgrep -f 'sleep 302' > /dev/null"
check "glm verified" "grep -q 'glm answers' $W/window.log"
rm -rf $W

echo "== memory variable required"
env -u WINDOW_MEM WINDOW_DIR=$(mktemp -d) bash $here/gpu-window.sh 2>/dev/null
check "refuses without WINDOW_MEM" "[ $? = 2 ]"

[ $fail = 0 ] && echo "dry run passed" || { echo "dry run FAILED"; exit 1; }
