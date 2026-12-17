#!/usr/bin/env bash
# Read-only five-minute status monitor for all three evaluation pipelines.
set -uo pipefail
ROOT=/home/shanhaizhibian/yw/learning
STATE=$ROOT/logs/verl/q25-3b-c1-pp3-overnight-state
LOG=$ROOT/logs/verl/q25-eval-5min-monitor.log
PIDFILE=$STATE/eval-5min-monitor.pid
if [[ -f $PIDFILE ]]; then
  old=$(cat "$PIDFILE" 2>/dev/null || true)
  if [[ -n $old && $old != $$ ]] && kill -0 "$old" 2>/dev/null; then
    echo "monitor already running pid=$old"
    exit 0
  fi
fi
echo $$ > "$PIDFILE"
while true; do
  echo "[$(date -Is)] stage=$(cat "$STATE/current-stage" 2>/dev/null || echo unknown) markers=$(find "$STATE" -maxdepth 1 -name '*.complete' -printf '%f ' 2>/dev/null)" >> "$LOG"
  python3 - "$ROOT" >> "$LOG" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1])/'rsi-q38/eval'
paths={
 'init-gsm':r/'gsm8k-q25-c1-init-pp3-h0core-k3/summary.json',
 'init-math':r/'math500-q25-c1-init-pp3-h0core-k3-len1536/summary.json',
 'ms400-gsm':Path(sys.argv[1])/'rsi-q38/eval-import/gsm8k-q25-C1-default-h0core-k3/summary.json',
 'ms400-math':Path(sys.argv[1])/'rsi-q38/eval-import/math500-q25-C1-h0core-k3-len1536/summary.json',
 'ms500-gsm':r/'gsm8k-q25-c1-msswift-pp3-h0core-k3/summary.json',
 'ms500-math':r/'math500-q25-c1-msswift-pp3-h0core-k3-len1536/summary.json',
 'verl500-gsm':r/'gsm8k-q25-c1-verl-pp3-h0core-k3/summary.json',
 'verl500-math':r/'math500-q25-c1-verl-pp3-h0core-k3-len1536/summary.json',
 'verl400-gsm':r/'gsm8k-q25-c1-verl400-h0core-k3/summary.json',
 'verl400-math':r/'math500-q25-c1-verl400-h0core-k3-len1536/summary.json',
}
print('accuracies',json.dumps({k:json.loads(p.read_text())['accuracy_avg_at_reps'] if p.exists() else None for k,p in paths.items()}))
PY
  for item in 'verl500:watchdog-driver.pid:evaluation.complete' 'ms500:ms500-driver.pid:ms500.complete' 'verl400:verl400-driver.pid:verl400.complete'; do
    IFS=: read -r name pidfile marker <<< "$item"
    pid=$(cat "$STATE/$pidfile" 2>/dev/null || true)
    if [[ -f $STATE/$marker ]]; then status=complete
    elif [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then status="running_pid_$pid"
    else status="WARN_driver_not_running_pid_${pid:-missing}"
    fi
    echo "$name $status" >> "$LOG"
  done
  for target in node1 node2 node3; do
    if [[ $target == node1 ]]; then
      gpu=$(docker exec q38-mg nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null || echo unknown)
    else
      gpu=$(ssh -o BatchMode=yes "$target" "docker exec q38-mg nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader" 2>/dev/null || echo unknown)
    fi
    echo "$target gpu=$gpu" >> "$LOG"
  done
  if [[ -f $STATE/evaluation.complete && -f $STATE/ms500.complete && -f $STATE/verl400.complete ]]; then
    echo "[$(date -Is)] all evaluation pipelines complete" >> "$LOG"
    exit 0
  fi
  sleep 300
done
