#!/usr/bin/env bash
# Frozen Qwen2.5-3B public evaluation; raw generations remain outside git.
set -euo pipefail
SPLIT=${1:?usage: $0 gsm8k|math500}
ROOT=/workspace/learning
MODEL=$ROOT/models/Qwen2.5-3B-Instruct
ADAPTER=${ADAPTER:-$ROOT/output/q38-mg-q25-sft-init-20261205-072637/v0-20261205-152647/checkpoint-1}
case "$SPLIT" in
  gsm8k)
    INPUT=$ROOT/rsi-q38/public-eval/gsm8k-test.q38.jsonl
    GRADER=numeric
    OUT=${OUT:-$ROOT/rsi-q38/eval/gsm8k-q25-init-nothink-h0core-k3}
    MAX_NEW=768
    MAX_LENGTH=1024
    MAX_MODEL=1024
    ;;
  math500)
    INPUT=$ROOT/rsi-q38/public-eval/math500-test.q38.jsonl
    GRADER=math_verify
    OUT=${OUT:-$ROOT/rsi-q38/eval/math500-q25-init-nothink-h0core-k3-len1536}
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
  --model "$MODEL" --model_type qwen2 --template qwen2_5 \
  --adapter "$ADAPTER" --output_dir "$OUT" --reps 3 \
  --max_new_tokens "$MAX_NEW" --max_length "$MAX_LENGTH" \
  --vllm_max_model_len "$MAX_MODEL"
