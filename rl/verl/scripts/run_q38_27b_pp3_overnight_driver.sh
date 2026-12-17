#!/usr/bin/env bash
# Sequential matched 27B PP3 arms. Completed stages are marked so the watchdog
# can restart a failed stage without duplicating an already successful arm.
set -euo pipefail
export RAY_AUTH_MODE=${RAY_AUTH_MODE:-disabled}
ROOT=/home/shanhaizhibian/yw/learning
STATE=$ROOT/logs/verl/q38-27b-pp3-overnight-state
mkdir -p "$STATE"
STATUS=$STATE/current-stage
MSSWIFT_CONF=RSI-agent/rl/experiments/q38-grpo-c1-parity-msswift-ds500.conf
VERL_SCRIPT=$ROOT/RSI-agent/rl/verl/scripts/run_q38_27b_c1_pp3.sh
EVAL_SCRIPT=$ROOT/RSI-agent/rl/verl/scripts/run_q38_27b_pp3_eval_and_compare.sh

stage() {
  printf '%s\n' "$1" > "$STATUS"
  printf '[%s] stage=%s\n' "$(date -Is)" "$1"
}

if [[ ! -f $STATE/msswift.complete ]]; then
  stage msswift_c1_pp3_500
  RESUME_MCORE_ADAPTER=
  LATEST_MARKER=$(find "$ROOT/output" -type f \
    -path '*/q38-mg-q38-grpo-c1-parity-msswift-*/checkpoint-*/latest_checkpointed_iteration.txt' | sort -V | tail -1)
  if [[ -n $LATEST_MARKER ]]; then
    RESUME_MCORE_ADAPTER=$(dirname "${LATEST_MARKER#$ROOT/}")
    echo "Resuming ms-swift native model/optimizer/RNG checkpoint: $RESUME_MCORE_ADAPTER"
  fi
  (
    cd "$ROOT"
    EXP_CONF=$MSSWIFT_CONF TIMEOUT=604800 RESUME_MCORE_ADAPTER=$RESUME_MCORE_ADAPTER \
      bash ./run-q38-mg-algo.sh grpo
  )
  touch "$STATE/msswift.complete"
fi

if [[ ! -f $STATE/verl.complete ]]; then
  stage verl_c1_pp3_500_shared_sft
  RUN_NAME=q38-27b-c1-pp3-verl-shared \
    TOTAL_STEPS=500 SAVE_FREQ=100 RESUME_MODE=auto \
    bash "$VERL_SCRIPT"
  touch "$STATE/verl.complete"
fi

if [[ ! -f $STATE/evaluation.complete ]]; then
  stage frozen_public_evaluation_and_paired_comparison
  [[ -x $EVAL_SCRIPT ]] || { echo "Missing evaluation driver: $EVAL_SCRIPT" >&2; exit 2; }
  bash "$EVAL_SCRIPT"
  touch "$STATE/evaluation.complete"
fi

stage complete
printf '[%s] all matched training and evaluation stages complete\n' "$(date -Is)"
