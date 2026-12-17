#!/usr/bin/env bash
# Evaluate a 27B adapter with the frozen C1 no-thinking public protocol.
# Defaults to the shared SFT init; ADAPTER and OUT may select another arm.
# Run inside q38-mg: bash rl/scripts/eval_q38_27b_public.sh gsm8k|math500
set -euo pipefail
SPLIT=${1:?usage: $0 gsm8k|math500}
ROOT=/workspace/learning
MODEL=/opt/models/Qwen3.8-27B-FP8
ADAPTER=${ADAPTER:-$ROOT/output/q38-mg-sft-20261204-054307/v0-20261204-134317/checkpoint-1}
case "$SPLIT" in
  gsm8k)
    INPUT=$ROOT/rsi-q38/public-eval/gsm8k-test.q38.jsonl
    GRADER=numeric
    OUT=${OUT:-$ROOT/rsi-q38/eval/gsm8k-q38-init-nothink-h0core-k3}
    MAX_NEW=768
    MAX_LENGTH=1024
    MAX_MODEL=1024
    ;;
  math500)
    INPUT=$ROOT/rsi-q38/public-eval/math500-test.q38.jsonl
    GRADER=math_verify
    OUT=${OUT:-$ROOT/rsi-q38/eval/math500-q38-init-nothink-h0core-k3-len1536}
    MAX_NEW=1536
    MAX_LENGTH=2048
    MAX_MODEL=2048
    ;;
  *) echo "usage: $0 gsm8k|math500" >&2; exit 2 ;;
esac
if [[ -f $OUT/summary.json ]]; then
  echo "SKIP complete $OUT"
  exit 0
fi
python3 $ROOT/RSI-agent/lockbox/q38_eval.py \
  --input "$INPUT" --grader "$GRADER" \
  --model "$MODEL" --model_type qwen3_5 --template qwen3_8 \
  --adapter "$ADAPTER" --output_dir "$OUT" --reps 3 \
  --max_new_tokens "$MAX_NEW" --max_length "$MAX_LENGTH" \
  --vllm_max_model_len "$MAX_MODEL" --enable_thinking false
