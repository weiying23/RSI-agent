#!/usr/bin/env bash
# Manage the dedicated three-node verl Ray cluster from node1.
set -euo pipefail
ACTION=${1:-status}
RAY=/workspace/learning/verl/.venv-gb10/bin/ray
HEAD=192.168.0.1

start_head() {
  if docker exec q38-mg bash -lc 'pgrep -x raylet | while read -r pid; do ps -o stat= -p "$pid"; done | grep -q "^[^Z]"'; then echo 'node1 Ray already running'; return; fi
  docker exec q38-mg mkdir -p /workspace/learning/logs/verl/ray-head
  docker exec -e RAY_AUTH_MODE=disabled -e RAY_memory_usage_threshold=${RAY_memory_usage_threshold:-0.99} q38-mg "$RAY" start --head \
    --node-ip-address="$HEAD" --port=6379 --dashboard-host=0.0.0.0 --dashboard-port=8265 \
    --num-gpus=1 --temp-dir=/workspace/learning/logs/verl/ray-head --disable-usage-stats
}
start_worker() {
  local target=$1 ip=$2
  if ssh -o BatchMode=yes "$target" "docker exec q38-mg bash -lc 'pgrep -x raylet | while read -r pid; do ps -o stat= -p \"\$pid\"; done' | grep -q '^[^Z]'"; then
    echo "$target Ray already running"; return
  fi
  ssh -o BatchMode=yes "$target" "docker exec q38-mg mkdir -p /workspace/learning/logs/verl/ray-worker"
  ssh -o BatchMode=yes "$target" "docker exec -e RAY_AUTH_MODE=disabled -e RAY_memory_usage_threshold=${RAY_memory_usage_threshold:-0.99} q38-mg $RAY start \
    --address=$HEAD:6379 --node-ip-address=$ip --num-gpus=1 \
    --temp-dir=/workspace/learning/logs/verl/ray-worker --disable-usage-stats"
}
case "$ACTION" in
  start)
    start_head
    start_worker node2 192.168.0.2
    start_worker node3 192.168.2.2
    docker exec -e RAY_AUTH_MODE=disabled q38-mg "$RAY" status --address=$HEAD:6379
    ;;
  status)
    docker exec -e RAY_AUTH_MODE=disabled q38-mg "$RAY" status --address=$HEAD:6379
    ;;
  smoke)
    docker exec -e RAY_AUTH_MODE=disabled q38-mg "$RAY" job submit \
      --address="http://$HEAD:8265" \
      --runtime-env-json='{"env_vars":{"RAY_AUTH_MODE":"disabled"}}' \
      -- /workspace/learning/verl/.venv-gb10/bin/python \
      /workspace/learning/RSI-agent/rl/verl/scripts/ray_cpu_smoke.py
    ;;
  stop)
    ssh -o BatchMode=yes node3 "docker exec q38-mg $RAY stop --force" || true
    ssh -o BatchMode=yes node2 "docker exec q38-mg $RAY stop --force" || true
    docker exec q38-mg "$RAY" stop --force || true
    ;;
  *) echo "usage: $0 start|status|smoke|stop" >&2; exit 2 ;;
esac
