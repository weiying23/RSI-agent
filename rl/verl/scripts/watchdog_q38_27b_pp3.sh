#!/usr/bin/env bash
# Keep the matched PP3 pipeline running. The first check is immediate; later
# checks run every ten minutes. No model, data, reward, or sampling setting is
# changed by this watchdog.
set -uo pipefail
ROOT=/home/shanhaizhibian/yw/learning
LOGDIR=$ROOT/logs/verl
STATE=$LOGDIR/q38-27b-pp3-overnight-state
DRIVER=$ROOT/RSI-agent/rl/verl/scripts/run_q38_27b_pp3_overnight_driver.sh
PIDFILE=$STATE/watchdog-driver.pid
WLOG=$LOGDIR/q38-27b-pp3-watchdog.log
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

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$WLOG"
}

collect_reference() {
  local out=$STATE/last-msswift-reference.txt
  {
    echo 'ms-swift lifecycle references for failure diagnosis:'
    grep -nE 'sleep_level|offload_model|offload_optimizer|offload_bridge' \
      "$ROOT/algo-confs/grpo.conf" 2>/dev/null || true
    grep -nE 'def offload_context|offload_megatron_model_to_cpu|offload_megatron_optimizer|def _generate_completions|def _move_adapter_to_vllm' \
      "$ROOT/ms-swift-main/swift/megatron/trainers/rollout_mixin.py" 2>/dev/null || true
  } > "$out"
}

latest_progress() {
  local stage=$1 run_id
  case $stage in
    msswift_c1_pp3_500)
      run_id=$(grep -aoE 'grpo RUN_ID=[0-9-]+' "$LOGDIR/q38-27b-pp3-overnight-driver.log" 2>/dev/null | tail -1 | cut -d= -f2)
      if [[ -n $run_id ]]; then
        ssh -o BatchMode=yes -o ConnectTimeout=8 node3 \
          "tr '\r' '\n' < /home/j00937444/yw/learning/logs/q38-mg-q38-grpo-c1-parity-msswift-$run_id-r2.log 2>/dev/null | grep -aE 'Train:|EXIT:' | tail -1" \
          2>/dev/null | cut -c1-500 || true
      fi
      ;;
    *)
      tr '\r' '\n' < "$LOGDIR/q38-27b-pp3-overnight-driver.log" 2>/dev/null | \
        grep -aE 'Train:|training/global_step|Training Progress|accuracy_avg_at_reps|candidate_minus_baseline' | \
        tail -1 | cut -c1-500 || true
      ;;
  esac
}

restart_driver() {
  local reason=$1
  collect_reference
  log "driver restart reason=$reason; ms-swift reference=$STATE/last-msswift-reference.txt"
  setsid bash "$DRIVER" >> "$LOGDIR/q38-27b-pp3-overnight-driver.log" 2>&1 < /dev/null &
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
    log "complete; matched arms and evaluation finished"
    exit 0
  fi
  if [[ -n $PID ]] && kill -0 "$PID" 2>/dev/null; then
    NOW=$(date +%s)
    if (( NOW - LAST_REPORT >= INTERVAL )); then
      MEM=$(free -g | awk '/Mem:|内存：/{printf "used=%sGiB available=%sGiB",$3,$7}')
      LATEST=$(latest_progress "$STAGE")
      log "running pid=$PID stage=$STAGE $MEM latest=${LATEST:-initializing}"
      LAST_REPORT=$NOW
    fi
  else
    wait "$PID" 2>/dev/null
    RC=$?
    log "driver exited pid=${PID:-unknown} rc=$RC stage=$STAGE"
    tail -80 "$LOGDIR/q38-27b-pp3-overnight-driver.log" 2>/dev/null > "$STATE/last-driver-failure.log" || true
    restart_driver "exit_${RC}_at_${STAGE}"
    LAST_REPORT=$(date +%s)
  fi
  sleep "$POLL_INTERVAL"
done
