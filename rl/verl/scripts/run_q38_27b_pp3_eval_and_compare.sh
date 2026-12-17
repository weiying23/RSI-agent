#!/usr/bin/env bash
# Frozen public evaluation for the two matched 500-step adapters. Generation is
# paired by problem and repetition seed; raw responses remain under rsi-q38/eval.
set -euo pipefail
ROOT=/home/shanhaizhibian/yw/learning
CONTAINER_ROOT=/workspace/learning
EVAL_ROOT=$ROOT/rsi-q38/eval
LOGROOT=$ROOT/logs
MSSWIFT_ADAPTER=$(find "$ROOT/output" -type d \
  -path '*/q38-mg-q38-grpo-c1-parity-msswift-*/v0-*/checkpoint-500' | sort -V | tail -1)
VERL_ADAPTER=$(find "$ROOT/output/verl/q38-27b-c1-pp3-verl-shared" -type d \
  -path '*global_step_500*huggingface/adapter' | sort -V | tail -1)
[[ -n $MSSWIFT_ADAPTER && -d $MSSWIFT_ADAPTER ]] || { echo 'Missing ms-swift checkpoint-500' >&2; exit 2; }
[[ -n $VERL_ADAPTER && -d $VERL_ADAPTER ]] || { echo 'Missing verl global_step_500 HF adapter' >&2; exit 2; }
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
  local gsm=gsm8k-q38-c1-${label}-pp3-nothink-h0core-k3
  local math=math500-q38-c1-${label}-pp3-nothink-h0core-k3-len1536
  sync_to_node2 "$adapter"
  echo "[$label] adapter=$adapter"

  docker exec -e ADAPTER="$container_adapter" -e OUT="$CONTAINER_ROOT/rsi-q38/eval/$gsm" \
    q38-mg bash "$CONTAINER_ROOT/RSI-agent/rl/scripts/eval_q38_27b_public.sh" gsm8k \
    > "$LOGROOT/eval-public-$gsm.log" 2>&1 &
  local gsm_pid=$!
  ssh -o BatchMode=yes node2 \
    "docker exec -e ADAPTER='$container_adapter' -e OUT='$CONTAINER_ROOT/rsi-q38/eval/$math' q38-mg bash '$CONTAINER_ROOT/RSI-agent/rl/scripts/eval_q38_27b_public.sh' math500" \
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

MSSWIFT_EVAL_ADAPTER=${MSSWIFT_ADAPTER}-hf
if [[ ! -f $MSSWIFT_EVAL_ADAPTER/adapter_config.json ]]; then
  bash "$ROOT/run-q38-mg-export-adapter.sh" "$MSSWIFT_ADAPTER" "$MSSWIFT_EVAL_ADAPTER"
fi
# Fail closed before public generation if native export produced a partial or
# wrong-dtype adapter. Only aggregate tensor metadata is inspected here.
docker exec -e ADAPTER="${MSSWIFT_EVAL_ADAPTER/$ROOT/$CONTAINER_ROOT}" q38-mg python -c \
  'import json, os; from safetensors import safe_open; p=os.environ["ADAPTER"]; c=json.load(open(os.path.join(p,"adapter_config.json"))); f=safe_open(os.path.join(p,"adapter_model.safetensors"),framework="pt"); k=list(f.keys()); assert len(k)==992, len(k); assert c["r"]==8 and c["lora_alpha"]==32; assert all(str(f.get_slice(k).get_dtype())=="BF16" for k in k); print(f"validated exported ms-swift adapter: {len(k)} BF16 tensors")'
run_arm msswift "$MSSWIFT_EVAL_ADAPTER"
run_arm verl "$VERL_ADAPTER"

python3 "$ROOT/RSI-agent/rl/scripts/compare_paired_evals.py" \
  --baseline "$EVAL_ROOT/gsm8k-q38-c1-msswift-pp3-nothink-h0core-k3" \
  --candidate "$EVAL_ROOT/gsm8k-q38-c1-verl-pp3-nothink-h0core-k3" \
  --baseline-label ms-swift --candidate-label verl \
  --title '27B C1 PP3 backend comparison: GSM8K' \
  --output "$EVAL_ROOT/q38-c1-pp3-backend-gsm8k.json"
python3 "$ROOT/RSI-agent/rl/scripts/compare_paired_evals.py" \
  --baseline "$EVAL_ROOT/math500-q38-c1-msswift-pp3-nothink-h0core-k3-len1536" \
  --candidate "$EVAL_ROOT/math500-q38-c1-verl-pp3-nothink-h0core-k3-len1536" \
  --baseline-label ms-swift --candidate-label verl \
  --title '27B C1 PP3 backend comparison: MATH-500' \
  --output "$EVAL_ROOT/q38-c1-pp3-backend-math500.json"

docker exec q38-mg python3 "$CONTAINER_ROOT/RSI-agent/rl/scripts/analyze_eval_cost.py" \
  --baseline "$CONTAINER_ROOT/rsi-q38/eval/gsm8k-q38-c1-msswift-pp3-nothink-h0core-k3" \
  --candidate "$CONTAINER_ROOT/rsi-q38/eval/gsm8k-q38-c1-verl-pp3-nothink-h0core-k3" \
  --baseline-label ms-swift --candidate-label verl --tokenizer /opt/models/Qwen3.8-27B-FP8 --cap 768 \
  --out "$CONTAINER_ROOT/rsi-q38/eval/q38-c1-pp3-backend-gsm8k-cost.json" \
  > "$LOGROOT/eval-public-q38-c1-pp3-backend-gsm8k-cost.log" 2>&1
docker exec q38-mg python3 "$CONTAINER_ROOT/RSI-agent/rl/scripts/analyze_eval_cost.py" \
  --baseline "$CONTAINER_ROOT/rsi-q38/eval/math500-q38-c1-msswift-pp3-nothink-h0core-k3-len1536" \
  --candidate "$CONTAINER_ROOT/rsi-q38/eval/math500-q38-c1-verl-pp3-nothink-h0core-k3-len1536" \
  --baseline-label ms-swift --candidate-label verl --tokenizer /opt/models/Qwen3.8-27B-FP8 --cap 1536 \
  --out "$CONTAINER_ROOT/rsi-q38/eval/q38-c1-pp3-backend-math500-cost.json" \
  > "$LOGROOT/eval-public-q38-c1-pp3-backend-math500-cost.log" 2>&1

MSSWIFT_LOGGING=$(find "$ROOT/rsi-q38/training-log-archive" -type f \
  -path '*/q38-grpo-c1-parity-msswift-*/logging.jsonl' | sort -V | tail -1)
[[ -n $MSSWIFT_LOGGING ]] || { echo 'Missing archived ms-swift logging.jsonl' >&2; exit 2; }
python3 "$ROOT/RSI-agent/rl/verl/scripts/compare_q38_pp3_training.py" \
  --msswift-logging "$MSSWIFT_LOGGING" \
  --verl-console "$LOGROOT/verl/q38-27b-pp3-overnight-driver.log" \
  --output "$EVAL_ROOT/q38-c1-pp3-backend-training.json" \
  > "$LOGROOT/eval-public-q38-c1-pp3-backend-training.log" 2>&1
