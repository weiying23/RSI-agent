#!/usr/bin/env bash
# Five-minute reports and recovery for the 500->700 continuation, without duplicate Ray jobs.
set -uo pipefail
ROOT=/home/shanhaizhibian/yw/learning
LOGDIR=$ROOT/logs/verl
STATE=$LOGDIR/q25-3b-c1-pp3-continue700-state
DRIVER=$ROOT/RSI-agent/rl/verl/scripts/run_q25_3b_pp3_continue700_driver.sh
PIDFILE=$STATE/watchdog-driver.pid
WLOG=$LOGDIR/q25-3b-c1-pp3-continue700-watchdog.log
INTERVAL=${WATCHDOG_INTERVAL:-600}
mkdir -p "$STATE"
if [[ -f $STATE/watchdog.pid ]]; then
  old=$(cat "$STATE/watchdog.pid" 2>/dev/null || true)
  if [[ -n $old && $old != $$ ]] && kill -0 "$old" 2>/dev/null; then echo "watchdog already running pid=$old"; exit 0; fi
fi
echo $$ > "$STATE/watchdog.pid"
log() { printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$WLOG"; }
latest() { tr '\r' '\n' < "$LOGDIR/q25-3b-c1-pp3-continue700-driver.log" 2>/dev/null | grep -aE 'Training Progress|training/global_step|accuracy_avg_at_reps|candidate_minus_baseline|resume=|stage=' | tail -1 | cut -c1-700 || true; }
cluster_training_active() {
  local node
  for node in node1 node2 node3; do
    if [[ $node == node1 ]]; then
      docker exec q38-mg bash -c "pgrep -af 'python.*verl.trainer.main_ppo' | grep -v 'bash -c'" 2>/dev/null && return 0
    else
      ssh -o BatchMode=yes "$node" "docker exec q38-mg bash -c \"pgrep -af 'python.*verl.trainer.main_ppo' | grep -v 'bash -c'\"" 2>/dev/null && return 0
    fi
  done
  return 1
}
restart() {
  local reason=$1
  if cluster_training_active; then log "driver absent but Ray training entrypoint is alive; not submitting a duplicate ($reason)"; return 0; fi
  log "driver restart reason=$reason"
  setsid bash "$DRIVER" >> "$LOGDIR/q25-3b-c1-pp3-continue700-driver.log" 2>&1 < /dev/null & local pid=$!
  echo "$pid" > "$PIDFILE"; log "driver started pid=$pid"
}
log "watchdog started pid=$$ interval=${INTERVAL}s"
existing=$(cat "$PIDFILE" 2>/dev/null || true)
if [[ -n $existing ]] && kill -0 "$existing" 2>/dev/null; then log "attached to existing driver pid=$existing"; else restart initial; fi
last=0
while true; do
  pid=$(cat "$PIDFILE" 2>/dev/null || true); stage=$(cat "$STATE/current-stage" 2>/dev/null || echo starting)
  [[ $stage == complete ]] && { log 'complete; training and evaluation finished'; exit 0; }
  if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then
    now=$(date +%s)
    if (( now-last >= INTERVAL )); then latest_text=$(latest); log "running pid=$pid stage=$stage latest=${latest_text:-initializing}"; last=$now; fi
  else
    if cluster_training_active; then log "training still active; waiting without duplicate submission"; sleep 30; continue; fi
    wait "$pid" 2>/dev/null; rc=$?
    log "driver exited pid=${pid:-unknown} rc=$rc stage=$stage"
    tail -100 "$LOGDIR/q25-3b-c1-pp3-continue700-driver.log" 2>/dev/null > "$STATE/last-driver-failure.log" || true
    restart "exit_${rc}_at_${stage}"; last=$(date +%s)
  fi
  sleep 10
done
