#!/usr/bin/env bash
# Frozen paired public evaluation: shared 3B init, original-C1 ms-swift, verl.
set -euo pipefail
ROOT=/home/shanhaizhibian/yw/learning
CONTAINER_ROOT=/workspace/learning
EVAL_ROOT=$ROOT/rsi-q38/eval
LOGROOT=$ROOT/logs
INIT_ADAPTER=$ROOT/output/q38-mg-q25-sft-init-20261205-072637/v0-20261205-152647/checkpoint-1
MSSWIFT_ADAPTER=$ROOT/output/q38-mg-q25-grpo-rsi-v2-binary-20261209-075749/v0-20261209-155834/checkpoint-400
MSSWIFT_GSM=$ROOT/rsi-q38/eval-import/gsm8k-q25-C1-default-h0core-k3
MSSWIFT_MATH=$ROOT/rsi-q38/eval-import/math500-q25-C1-h0core-k3-len1536
VERL_ADAPTER=$(find "$ROOT/output/verl/q25-3b-c1-pp3-verl-shared" -type d \
  -path '*global_step_500*huggingface/adapter' | sort -V | tail -1)
[[ -f $INIT_ADAPTER/adapter_model.safetensors ]] || { echo 'Missing shared 3B SFT adapter' >&2; exit 2; }
[[ -f $MSSWIFT_ADAPTER/adapter_model.safetensors ]] || { echo 'Missing original-C1 ms-swift checkpoint-400' >&2; exit 2; }
[[ -f $MSSWIFT_GSM/summary.json && -f $MSSWIFT_MATH/summary.json ]] || { echo 'Missing frozen ms-swift@400 public results' >&2; exit 2; }
[[ -n $VERL_ADAPTER && -f $VERL_ADAPTER/adapter_model.safetensors ]] || { echo 'Missing verl global_step_500 HF adapter' >&2; exit 2; }
mkdir -p "$EVAL_ROOT"

sync_to_node2() {
  local adapter=$1 parent base
  parent=$(dirname "$adapter")
  base=$(basename "$adapter")
  ssh -o BatchMode=yes node2 "docker exec q38-mg mkdir -p '${parent/$ROOT/$CONTAINER_ROOT}'"
  docker exec q38-mg tar -cf - -C "${parent/$ROOT/$CONTAINER_ROOT}" "$base" | \
    ssh -o BatchMode=yes node2 "docker exec -i q38-mg tar -xf - -C '${parent/$ROOT/$CONTAINER_ROOT}'"
}
run_arm() {
  local label=$1 adapter=$2
  local container_adapter=${adapter/$ROOT/$CONTAINER_ROOT}
  local gsm=gsm8k-q25-c1-${label}-pp3-h0core-k3
  local math=math500-q25-c1-${label}-pp3-h0core-k3-len1536
  sync_to_node2 "$adapter"
  echo "[$label] adapter=$adapter"
  docker exec -e ADAPTER="$container_adapter" -e OUT="$CONTAINER_ROOT/rsi-q38/eval/$gsm" \
    q38-mg bash "$CONTAINER_ROOT/RSI-agent/rl/scripts/eval_q25_3b_public.sh" gsm8k \
    > "$LOGROOT/eval-public-$gsm.log" 2>&1 &
  local gsm_pid=$!
  ssh -o BatchMode=yes node2 \
    "docker exec -e ADAPTER='$container_adapter' -e OUT='$CONTAINER_ROOT/rsi-q38/eval/$math' q38-mg bash '$CONTAINER_ROOT/RSI-agent/rl/scripts/eval_q25_3b_public.sh' math500" \
    > "$LOGROOT/eval-public-$math.log" 2>&1 &
  local math_pid=$!
  local failed=0
  wait "$gsm_pid" || failed=1
  wait "$math_pid" || failed=1
  if [[ $failed != 0 ]]; then
    echo "[$label] public generation failed; see $LOGROOT/eval-public-*-$label-*.log" >&2
    return 1
  fi
  if [[ ! -f $EVAL_ROOT/$math/summary.json ]]; then
    ssh -o BatchMode=yes node2 "test -f /home/user/yw/learning/rsi-q38/eval/$math/summary.json"
    scp -qr "node2:/home/user/yw/learning/rsi-q38/eval/$math" "$EVAL_ROOT/"
  fi
}
run_arm init "$INIT_ADAPTER"
# Reuse the frozen default-backend ms-swift@400 generations. The primary
# accuracy comparison is intentionally ms-swift@400 versus verl@500.
run_arm verl "$VERL_ADAPTER"

compare_pair() {
  local baseline_dir=$1 candidate_dir=$2 baseline_label=$3 candidate_label=$4 split=$5 output=$6
  python3 "$ROOT/RSI-agent/rl/scripts/compare_paired_evals.py" \
    --baseline "$baseline_dir" --candidate "$candidate_dir" \
    --baseline-label "$baseline_label" --candidate-label "$candidate_label" \
    --title "3B C1 comparison: ${split}: ${baseline_label} vs ${candidate_label}" \
    --output "$EVAL_ROOT/$output"
}
compare_pair "$MSSWIFT_GSM" "$EVAL_ROOT/gsm8k-q25-c1-verl-pp3-h0core-k3" ms-swift@400 verl@500 GSM8K q25-c1-pp3-gsm8k-msswift400-vs-verl500.json
compare_pair "$MSSWIFT_MATH" "$EVAL_ROOT/math500-q25-c1-verl-pp3-h0core-k3-len1536" ms-swift@400 verl@500 MATH-500 q25-c1-pp3-math500-msswift400-vs-verl500.json
compare_pair "$EVAL_ROOT/gsm8k-q25-c1-init-pp3-h0core-k3" "$MSSWIFT_GSM" init ms-swift@400 GSM8K q25-c1-pp3-gsm8k-init-vs-msswift400.json
compare_pair "$EVAL_ROOT/math500-q25-c1-init-pp3-h0core-k3-len1536" "$MSSWIFT_MATH" init ms-swift@400 MATH-500 q25-c1-pp3-math500-init-vs-msswift400.json
compare_pair "$EVAL_ROOT/gsm8k-q25-c1-init-pp3-h0core-k3" "$EVAL_ROOT/gsm8k-q25-c1-verl-pp3-h0core-k3" init verl@500 GSM8K q25-c1-pp3-gsm8k-init-vs-verl500.json
compare_pair "$EVAL_ROOT/math500-q25-c1-init-pp3-h0core-k3-len1536" "$EVAL_ROOT/math500-q25-c1-verl-pp3-h0core-k3-len1536" init verl@500 MATH-500 q25-c1-pp3-math500-init-vs-verl500.json

docker exec q38-mg python3 "$CONTAINER_ROOT/RSI-agent/rl/scripts/analyze_eval_cost.py" \
  --baseline "${MSSWIFT_GSM/$ROOT/$CONTAINER_ROOT}" \
  --candidate "$CONTAINER_ROOT/rsi-q38/eval/gsm8k-q25-c1-verl-pp3-h0core-k3" \
  --baseline-label ms-swift@400 --candidate-label verl@500 --tokenizer "$CONTAINER_ROOT/models/Qwen2.5-3B-Instruct" --cap 768 \
  --out "$CONTAINER_ROOT/rsi-q38/eval/q25-c1-pp3-backend-gsm8k-cost.json" \
  > "$LOGROOT/eval-public-q25-c1-pp3-backend-gsm8k-cost.log" 2>&1
docker exec q38-mg python3 "$CONTAINER_ROOT/RSI-agent/rl/scripts/analyze_eval_cost.py" \
  --baseline "${MSSWIFT_MATH/$ROOT/$CONTAINER_ROOT}" \
  --candidate "$CONTAINER_ROOT/rsi-q38/eval/math500-q25-c1-verl-pp3-h0core-k3-len1536" \
  --baseline-label ms-swift@400 --candidate-label verl@500 --tokenizer "$CONTAINER_ROOT/models/Qwen2.5-3B-Instruct" --cap 1536 \
  --out "$CONTAINER_ROOT/rsi-q38/eval/q25-c1-pp3-backend-math500-cost.json" \
  > "$LOGROOT/eval-public-q25-c1-pp3-backend-math500-cost.log" 2>&1

MSSWIFT_LOGGING=$ROOT/rsi-q38/training-log-archive/q25-grpo-rsi-v2-binary-20261209-075749/logging.jsonl
[[ -f $MSSWIFT_LOGGING ]] || { echo 'Missing archived original-C1 ms-swift logging.jsonl' >&2; exit 2; }
python3 "$ROOT/RSI-agent/rl/verl/scripts/compare_q38_pp3_training.py" \
  --msswift-logging "$MSSWIFT_LOGGING" \
  --verl-console "$LOGROOT/verl/q25-3b-c1-pp3-overnight-driver.log" \
  --output "$EVAL_ROOT/q25-c1-pp3-backend-training.json" \
  > "$LOGROOT/eval-public-q25-c1-pp3-backend-training.log" 2>&1
