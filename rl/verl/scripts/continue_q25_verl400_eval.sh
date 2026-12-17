#!/usr/bin/env bash
# Queue verl@400 after verl@500; never interrupt the running ms@500/verl@500 jobs.
set -euo pipefail
ROOT=/home/shanhaizhibian/yw/learning
CROOT=/workspace/learning
EVAL=$ROOT/rsi-q38/eval
STATE=$ROOT/logs/verl/q25-3b-c1-pp3-overnight-state
ADAPTER=$ROOT/output/verl/q25-3b-c1-pp3-verl-shared/global_step_400/actor/model/huggingface/adapter
CADAPTER=${ADAPTER/$ROOT/$CROOT}
while [[ ! -f $STATE/evaluation.complete ]]; do
  echo "[$(date -Is)] waiting for verl@500 evaluation to finish"
  sleep 60
done
[[ -f $ADAPTER/adapter_model.safetensors ]] || { echo 'Missing verl@400 adapter' >&2; exit 2; }
ssh -o BatchMode=yes node2 "docker exec q38-mg mkdir -p '$CROOT/output/verl/q25-3b-c1-pp3-verl-shared/global_step_400/actor/model/huggingface'"
docker exec q38-mg tar -cf - -C "$CROOT/output/verl/q25-3b-c1-pp3-verl-shared/global_step_400/actor/model/huggingface" adapter | \
  ssh -o BatchMode=yes node2 "docker exec -i q38-mg tar -xf - -C '$CROOT/output/verl/q25-3b-c1-pp3-verl-shared/global_step_400/actor/model/huggingface'"
GSM=gsm8k-q25-c1-verl400-h0core-k3
MATH=math500-q25-c1-verl400-h0core-k3-len1536
run_split() {
  local node=$1 split=$2 name=$3
  local attempt
  for attempt in 1 2 3; do
    echo "[$(date -Is)] verl@400 $split attempt=$attempt"
    if [[ $node == node1 ]]; then
      docker exec -e ADAPTER="$CADAPTER" -e OUT="$CROOT/rsi-q38/eval/$name" q38-mg bash "$CROOT/RSI-agent/rl/scripts/eval_q25_3b_public.sh" "$split" && return 0
    else
      ssh -o BatchMode=yes node2 "docker exec -e ADAPTER='$CADAPTER' -e OUT='$CROOT/rsi-q38/eval/$name' q38-mg bash '$CROOT/RSI-agent/rl/scripts/eval_q25_3b_public.sh' '$split'" && return 0
    fi
    sleep 30
  done
  return 1
}
run_split node1 gsm8k "$GSM" & p1=$!
run_split node2 math500 "$MATH" & p2=$!
failed=0
wait "$p1" || failed=1
wait "$p2" || failed=1
[[ $failed == 0 ]] || exit 1
ssh -o BatchMode=yes node2 "docker exec q38-mg tar -cf - -C '$CROOT/rsi-q38/eval' '$MATH'" | \
  docker exec -i q38-mg tar -xf - -C "$CROOT/rsi-q38/eval"
for split in gsm8k math500; do
  if [[ $split == gsm8k ]]; then
    baseline=$ROOT/rsi-q38/eval-import/gsm8k-q25-C1-default-h0core-k3
    candidate=$EVAL/$GSM
    cap=768
  else
    baseline=$ROOT/rsi-q38/eval-import/math500-q25-C1-h0core-k3-len1536
    candidate=$EVAL/$MATH
    cap=1536
  fi
  python3 "$ROOT/RSI-agent/rl/scripts/compare_paired_evals.py" \
    --baseline "$baseline" --candidate "$candidate" \
    --baseline-label ms-swift@400 --candidate-label verl@400 \
    --title "Matched 3B C1@400 comparison: $split" \
    --output "$EVAL/q25-c1-pp3-${split}-msswift400-vs-verl400.json"
done
touch "$STATE/verl400.complete"
echo "[$(date -Is)] verl@400 evaluation and matched ms@400 comparisons complete"
