#!/usr/bin/env bash
# Continue ms-swift@500 on idle node3 without interrupting verl@500 on node1/2.
set -euo pipefail
ROOT=/home/shanhaizhibian/yw/learning
CROOT=/workspace/learning
ADAPTER=$CROOT/output/q38-mg-q25-grpo-rsi-v2-binary-20261209-075749/v0-20261209-155834/checkpoint-500
EVAL_ROOT=$ROOT/rsi-q38/eval
STATE=$ROOT/logs/verl/q25-3b-c1-pp3-overnight-state
mkdir -p "$STATE"
run_split() {
  local split=$1 name=$2
  if [[ -f $EVAL_ROOT/$name/summary.json ]]; then
    echo "SKIP complete $name"
    return 0
  fi
  local attempt
  for attempt in 1 2 3; do
    echo "[$(date -Is)] ms-swift@500 $split attempt=$attempt"
    if ssh -o BatchMode=yes node3 "docker exec -e ADAPTER='$ADAPTER' -e OUT='$CROOT/rsi-q38/eval/$name' q38-mg bash '$CROOT/RSI-agent/rl/scripts/eval_q25_3b_public.sh' '$split'"; then
      return 0
    fi
    sleep 30
  done
  return 1
}
copy_from_node3() {
  local name=$1
  ssh -o BatchMode=yes node3 "docker exec q38-mg test -f '$CROOT/rsi-q38/eval/$name/summary.json'"
  docker exec q38-mg mkdir -p "$CROOT/rsi-q38/eval"
  ssh -o BatchMode=yes node3 "docker exec q38-mg tar -cf - -C '$CROOT/rsi-q38/eval' '$name'" | \
    docker exec -i q38-mg tar -xf - -C "$CROOT/rsi-q38/eval"
}
GSM=gsm8k-q25-c1-msswift-pp3-h0core-k3
MATH=math500-q25-c1-msswift-pp3-h0core-k3-len1536
run_split gsm8k "$GSM"
copy_from_node3 "$GSM"
run_split math500 "$MATH"
copy_from_node3 "$MATH"
while [[ ! -f $EVAL_ROOT/gsm8k-q25-c1-verl-pp3-h0core-k3/summary.json || ! -f $EVAL_ROOT/math500-q25-c1-verl-pp3-h0core-k3-len1536/summary.json ]]; do
  echo "[$(date -Is)] waiting for verl@500 summaries before matched comparison"
  sleep 60
done
compare() {
  local baseline=$1 candidate=$2 baseline_label=$3 candidate_label=$4 split=$5 output=$6
  python3 "$ROOT/RSI-agent/rl/scripts/compare_paired_evals.py" \
    --baseline "$baseline" --candidate "$candidate" \
    --baseline-label "$baseline_label" --candidate-label "$candidate_label" \
    --title "Matched 3B C1@500 comparison: $split" --output "$EVAL_ROOT/$output"
}
compare "$EVAL_ROOT/$GSM" "$EVAL_ROOT/gsm8k-q25-c1-verl-pp3-h0core-k3" ms-swift@500 verl@500 GSM8K q25-c1-pp3-gsm8k-msswift500-vs-verl500.json
compare "$EVAL_ROOT/$MATH" "$EVAL_ROOT/math500-q25-c1-verl-pp3-h0core-k3-len1536" ms-swift@500 verl@500 MATH-500 q25-c1-pp3-math500-msswift500-vs-verl500.json
compare "$EVAL_ROOT/gsm8k-q25-c1-init-pp3-h0core-k3" "$EVAL_ROOT/$GSM" init ms-swift@500 GSM8K q25-c1-pp3-gsm8k-init-vs-msswift500.json
compare "$EVAL_ROOT/math500-q25-c1-init-pp3-h0core-k3-len1536" "$EVAL_ROOT/$MATH" init ms-swift@500 MATH-500 q25-c1-pp3-math500-init-vs-msswift500.json
touch "$STATE/ms500.complete"
echo "[$(date -Is)] ms-swift@500 evaluation and matched comparisons complete"
