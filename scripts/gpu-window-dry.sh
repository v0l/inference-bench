#!/bin/bash
set -u
W=$(mktemp -d /tmp/gpu-window-dry.XXXX)
here=$(cd "$(dirname "$0")" && pwd)
echo ok > $W/glm_state
echo 0 > $W/glm_starts
cat > $W/glm_start.sh <<EOF
n=\$(( \$(cat $W/glm_starts) + 1 )); echo \$n > $W/glm_starts
if [ \$n = 1 ]; then echo failed > $W/glm_state; else echo active > $W/glm_state; fi
EOF
cat > $W/ask.sh <<EOF
echo asked >> $W/asked.log
EOF
export WINDOW_DIR=$W WINDOW_DRY=1 SETTLE=1 GLM_WAIT=20
export SERVER_CMD="sleep 300"
export SERVER_UP="true"
export ASK="bash $W/ask.sh"
export GPU_PIDS='kill -0 $SP 2>/dev/null && echo $SP'
export GPU_USED='kill -0 $SP 2>/dev/null && echo 75000 || echo 300'
export GLM_START="bash $W/glm_start.sh"
export GLM_RESET="echo reset >> $W/reset.log"
export GLM_ACTIVE="cat $W/glm_state"
export GLM_CHECK='[ "$(cat '$W'/glm_state)" = active ] && echo 200 || echo 000'
bash $here/gpu-window.sh
echo "exit=$?"
cat $W/window.log
echo "leftover sleep: $(pgrep -fc 'sleep 300')"
echo "resets: $(wc -l < $W/reset.log)"
rm -rf $W
