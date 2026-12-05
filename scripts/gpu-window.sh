#!/bin/bash
D=${WINDOW_DIR:-$HOME/scratch/ib1864}
log() { echo "$@" >> $D/window.log; }
GLM_CHECK=${GLM_CHECK:-"curl -s -o /dev/null -w %{http_code} localhost:8001/v1/models"}
GLM_ACTIVE=${GLM_ACTIVE:-"systemctl --user is-active glm53-flash"}
GLM_START=${GLM_START:-"systemd-run --user --unit=glm53-flash /usr/bin/bash -lc 'exec ~/glm-5.3-flash-1m.sh'"}
GLM_RESET=${GLM_RESET:-"systemctl --user reset-failed glm53-flash"}
GPU_USED=${GPU_USED:-"nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"}
GPU_PIDS=${GPU_PIDS:-"nvidia-smi --query-compute-apps=pid --format=csv,noheader"}
WINDOW_PORT=${WINDOW_PORT-8199}
GUARD_LAUNCH=${GUARD_LAUNCH:-}
SETTLE=${SETTLE:-20}
GLM_WAIT=${GLM_WAIT:-1500}

port_free() {
  [ -n "$WINDOW_PORT" ] || return 0
  for _ in $(seq 1 15); do
    [ -z "$(ss -ltnp "sport = :$WINDOW_PORT" | tail -n +2)" ] && return 0
    sleep 2
  done
  log "port $WINDOW_PORT still busy $(date +%T)"
  return 1
}

stop_mine() {
  [ -n "$OWNER" ] || return 0
  systemctl --user stop ib-window-$OWNER.scope 2>/dev/null
  systemctl --user reset-failed ib-window-$OWNER.scope 2>/dev/null
  log "server stopped $(date +%T) unit=ib-window-$OWNER"
  port_free
}

wait_cards_free() {
  for _ in $(seq 1 60); do
    mine=$(eval "$GPU_PIDS" | grep -cw "${SP:-0}")
    over=$(eval "$GPU_USED" | awk '$1 > 4096' | wc -l)
    if [ "$mine" = 0 ] && [ "$over" = 0 ]; then log "cards free $(date +%T)"; return 0; fi
    sleep $SETTLE
  done
  log "cards not free $(date +%T)"
  return 1
}

start_glm() {
  eval "$GLM_START" >> $D/window.log 2>&1
  log "glm start $(date +%T)"
}

verify_glm() {
  local restarted=0 t=0
  while [ $t -lt $GLM_WAIT ]; do
    state=$(eval "$GLM_ACTIVE" 2>&1)
    code=$(eval "$GLM_CHECK" 2>&1)
    if [ "$state" = failed ] || [ "$state" = inactive ]; then
      if [ $restarted = 0 ]; then
        log "glm unit $state at $(date +%T), restarting once"
        wait_cards_free
        eval "$GLM_RESET" >> $D/window.log 2>&1
        log "reset-failed $(date +%T)"
        start_glm
        restarted=1
      else
        log "glm unit $state again at $(date +%T)"
        return 1
      fi
    elif [ "$code" = 200 ]; then
      log "glm answers $(date +%T)"
      return 0
    fi
    sleep $SETTLE
    t=$((t + SETTLE))
  done
  log "glm did not answer within ${GLM_WAIT}s"
  return 1
}

restore() {
  stop_mine
  wait_cards_free
  start_glm
  verify_glm
}

start_guard() {
  local unit=ib-window-glm-guard-$$
  rm -f $D/guard.pid
  if [ -n "$GUARD_LAUNCH" ]; then
    $GUARD_LAUNCH bash "$(readlink -f "$0")" --guard $$ >> $D/window.log 2>&1 < /dev/null &
  else
    systemd-run --user --collect --quiet --unit=$unit \
      -E WINDOW_DIR=$D -E SETTLE=$SETTLE -E GLM_WAIT=$GLM_WAIT -E WINDOW_PORT=$WINDOW_PORT \
      -E "GLM_CHECK=$GLM_CHECK" -E "GLM_ACTIVE=$GLM_ACTIVE" -E "GLM_START=$GLM_START" \
      -E "GLM_RESET=$GLM_RESET" -E "GPU_USED=$GPU_USED" -E "GPU_PIDS=$GPU_PIDS" \
      /usr/bin/bash "$(readlink -f "$0")" --guard $$
  fi
  for _ in $(seq 1 50); do [ -s $D/guard.pid ] && break; sleep 0.1; done
  log "guard started $(date +%T) unit=$unit"
}

cancel_guard() {
  [ -s $D/guard.pid ] || return 0
  kill $(cat $D/guard.pid) 2>/dev/null
  rm -f $D/guard.pid
  log "guard cancelled $(date +%T)"
}

run_guard() {
  OWNER=$1
  echo $$ > $D/guard.pid
  while kill -0 $OWNER 2>/dev/null; do sleep 1; done
  SP=$(cat $D/server.pid 2>/dev/null)
  log "script $OWNER gone, guard restoring $(date +%T)"
  restore
  rm -f $D/guard.pid
}

finish() {
  restore
  cancel_guard
}

serve_and_ask() {
  systemd-run --user --scope --quiet --unit=ib-window-$OWNER -p MemoryMax=$WINDOW_MEM \
    bash -c "exec ${SERVER_CMD}" > $D/server.log 2>&1 &
  SP=$!
  echo $SP > $D/server.pid
  start=$(date +%s)
  until eval "$SERVER_UP"; do
    sleep $SETTLE
    [ $(( $(date +%s) - start )) -gt 2000 ] && { log "load timeout"; return 1; }
    kill -0 $SP 2>/dev/null || { log "server died"; return 1; }
  done
  log "server up $(date +%T)"
  eval "$ASK"
  log "done $(date +%T)"
}

if [ "$1" = --guard ]; then
  run_guard "$2"
  exit 0
fi

[ -n "$WINDOW_MEM" ] || { echo "WINDOW_MEM is required, for example WINDOW_MEM=56G" >&2; exit 2; }
OWNER=$$
rm -f $D/server.pid

if [ -z "$WINDOW_DRY" ]; then
  export HF_HUB_CACHE=/core/Backup/models/huggingface/hub
  rm -f $D/trace.txt.stage* $D/window.log
  run=$(curl -s localhost:8001/metrics | grep '^vllm:num_requests_running' | awk '{print $2}')
  log "glm stop $(date +%T) running=$run"
  [ "$run" = "0.0" ] || { log "busy, abort"; exit 1; }
  [ -n "$SERVER_CMD" ] || SERVER_CMD="$D/release/inference-bench-server --config $D/server.toml"
  [ -n "$SERVER_UP" ] || SERVER_UP="curl -s localhost:8199/v1/models | grep -q v41"
  [ -n "$ASK" ] || ASK='for q in "What is the capital of France?" "Write one sentence about the sea."; do s=$(date +%s.%N); curl -s localhost:8199/v1/chat/completions -H "content-type: application/json" -d "{\"model\":\"v41\",\"max_tokens\":24,\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}]}" >> $D/replies.log; echo " wall=$(echo "$(date +%s.%N) - $s" | bc) q=$q" >> $D/replies.log; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> $D/replies.log; done; curl -s localhost:8199/metrics > $D/metrics.txt'
  start_guard
  systemctl --user stop glm53-flash.service
  docker rm -f glm-uncensored >/dev/null 2>&1
  sleep 5
else
  start_guard
fi

trap finish EXIT
serve_and_ask
