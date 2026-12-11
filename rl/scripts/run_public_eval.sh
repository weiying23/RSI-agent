#!/usr/bin/env bash
# Public external validation: paired one-step-SFT init vs GRPO v2, no tools.
# Default is H0/avg@3/768-token; environment variables allow frozen supplementary budgets.
set -euo pipefail
ROOT=/workspace/learning
MODEL=$ROOT/models/Qwen2.5-3B-Instruct
INIT=$ROOT/output/q38-mg-q25-sft-init-20261205-072637/v0-20261205-152647/checkpoint-1
V2=$ROOT/output/q38-mg-q25-grpo-rsi-v2-500-20261207-041356/v0-20261207-121452/checkpoint-500
C1=$ROOT/output/q38-mg-q25-grpo-rsi-v2-binary-20261209-075749/v0-20261209-155834/checkpoint-400
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-768}
MAX_LENGTH=${MAX_LENGTH:-1024}
VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-1024}
REPS=${REPS:-3}
OUTPUT_SUFFIX=${OUTPUT_SUFFIX:-}

for dataset in ${DATASETS:-math500 gsm8k}; do
  if [[ $dataset == math500 ]]; then
    input=$ROOT/rsi-q38/public-eval/math500-test.q38.jsonl
    grader=math_verify
  else
    input=$ROOT/rsi-q38/public-eval/gsm8k-test.q38.jsonl
    grader=numeric
  fi
  for arm in ${ARMS:-v2 init}; do
    out=$ROOT/rsi-q38/eval/${dataset}-q25-${arm}-h0core-k3${OUTPUT_SUFFIX}
    if [[ -f $out/summary.json ]]; then
      echo "SKIP completed $dataset $arm"
      continue
    fi
    adapter=$INIT
    if [[ $arm == v2 ]]; then adapter=$V2; fi
    if [[ $arm == C1 ]]; then adapter=$C1; fi
    echo "=== $(date -Is) START $dataset $arm grader=$grader tokens=$MAX_NEW_TOKENS context=$MAX_LENGTH ==="
    python3 $ROOT/RSI-agent/lockbox/q38_eval.py \
      --input "$input" --grader "$grader" \
      --model "$MODEL" --model_type qwen2 --template qwen2_5 \
      --adapter "$adapter" --output_dir "$out" \
      --reps "$REPS" --max_new_tokens "$MAX_NEW_TOKENS" --max_length "$MAX_LENGTH" \
      --vllm_max_model_len "$VLLM_MAX_MODEL_LEN" \
      > $ROOT/logs/eval-public-${dataset}-${arm}${OUTPUT_SUFFIX}.log 2>&1
    echo "=== $(date -Is) DONE $dataset $arm ==="
  done
done
echo "PUBLIC_EVAL_ALL_DONE $(date -Is)"
