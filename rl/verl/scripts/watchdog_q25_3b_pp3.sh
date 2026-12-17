#!/usr/bin/env bash
# Keep the validated 3B PP3 verl/evaluation pipeline running without duplicates.
set -uo pipefail
ROOT=/home/shanhaizhibian/yw/learning
LOGDIR=$ROOT/logs/verl
STATE=$LOGDIR/q25-3b-c1-pp3-overnight-state
DRIVER=$ROOT/RSI-agent/rl/verl/scripts/run_q25_3b_pp3_overnight_driver.sh
PIDFILE=$STATE/watchdog-driver.pid
WLOG=$LOGDIR/q25-3b-c1-pp3-watchdog.log
INTERVAL=${WATCHDOG_INTERVAL:-600}
POLL_INTERVAL=${WATCHDOG_POLL_INTERVAL:-10}
mkdir -p "$STATE"
if [[ -f $STATE/watchdog.pid ]]; then
  OLD=$(cat "$STATE/watchdog.pid" 2>/dev/null || true)
  if [[ -n $OLD && $OLD != $$ ]] && kill -0 "$OLD" 2>/dev/null; then
    echo "watchdog already running pid=$OLD" >&2
    exit 0
  fi
fi
echo $$ > "$STATE/watchdog.pid"
log() { printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$WLOG"; }
latest_progress() {
  tr '\r' '\n' < "$LOGDIR/q25-3b-c1-pp3-overnight-driver.log" 2>/dev/null | \
    grep -aE 'Training Progress|training/global_step|accuracy_avg_at_reps|candidate_minus_baseline|global_step_' | \
    tail -1 | cut -c1-700 || true
}
restart_driver() {
  local reason=$1
  log "driver restart reason=$reason"
  setsid bash "$DRIVER" >> "$LOGDIR/q25-3b-c1-pp3-overnight-driver.log" 2>&1 < /dev/null &
  local pid=$!
  echo "$pid" > "$PIDFILE"
  log "driver started pid=$pid stage=$(cat "$STATE/current-stage" 2>/dev/null || echo starting)"
}
log "watchdog started pid=$$ report_interval=${INTERVAL}s failure_poll=${POLL_INTERVAL}s"
EXISTING_DRIVER=$(cat "$PIDFILE" 2>/dev/null || true)
if [[ -n $EXISTING_DRIVER ]] && kill -0 "$EXISTING_DRIVER" 2>/dev/null; then
  log "attached to existing driver pid=$EXISTING_DRIVER"
else
  restart_driver initial_start
fi
LAST_REPORT=$(date +%s)
while true; do
  PID=$(cat "$PIDFILE" 2>/dev/null || true)
  STAGE=$(cat "$STATE/current-stage" 2>/dev/null || echo unknown)
  if [[ $STAGE == complete ]]; then
    log 'complete; 3B verl and frozen evaluation finished'
    exit 0
  fi
  if [[ -n $PID ]] && kill -0 "$PID" 2>/dev/null; then
    NOW=$(date +%s)
    if (( NOW - LAST_REPORT >= INTERVAL )); then
      MEM=$(free -g | awk '/Mem:|内存：/{printf "used=%sGiB available=%sGiB",$3,$7}')
      LATEST=$(latest_progress)
      log "running pid=$PID stage=$STAGE $MEM latest=${LATEST:-initializing}"
      LAST_REPORT=$NOW
    fi
  else
    wait "$PID" 2>/dev/null
    RC=$?
    log "driver exited pid=${PID:-unknown} rc=$RC stage=$STAGE"
    tail -100 "$LOGDIR/q25-3b-c1-pp3-overnight-driver.log" 2>/dev/null > "$STATE/last-driver-failure.log" || true
    restart_driver "exit_${RC}_at_${STAGE}"
    LAST_REPORT=$(date +%s)
  fi
  sleep "$POLL_INTERVAL"
done
