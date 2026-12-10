#!/usr/bin/env bash
# Frozen 1410-pool evaluation. Usage: run-q38-pool1410-arm.sh ADAPTER OUTPUT_NAME
set -euo pipefail
ROOT=/workspace/learning
ADAPTER=$1
NAME=$2
INPUT=$ROOT/rsi-q38/train-pool-v2.jsonl
EXPECTED=547f1a144002cf423fb5f5f91b944ad80969e8e0724d98a6bf47b4400c938742
ACTUAL=$(sha256sum "$INPUT" | awk '{print $1}')
[[ $ACTUAL == "$EXPECTED" ]] || { echo "input hash mismatch: $ACTUAL"; exit 1; }
OUT=$ROOT/rsi-q38/eval/$NAME
if [[ -f $OUT/summary.json ]]; then
  echo "SKIP completed $NAME"
  exit 0
fi
python3 $ROOT/RSI-agent/lockbox/q38_eval.py \
  --input "$INPUT" --grader numeric \
  --model $ROOT/models/Qwen2.5-3B-Instruct --model_type qwen2 --template qwen2_5 \
  --adapter "$ADAPTER" --output_dir "$OUT" \
  --reps 3 --max_new_tokens 768 --max_length 1024
python3 - "$OUT" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);s=json.loads((p/'summary.json').read_text())
assert s['n']==1410 and s['reps']==3
assert s['harness']['max_new_tokens']==768 and s['harness']['temperature']==0.7 and s['harness']['top_p']==0.9
assert s['harness']['k_shots']==0 and s['harness']['format_retry']==0 and s['harness']['self_consistency_k']==1
assert s['harness']['enable_thinking'] is None and s['grader']=='numeric'
assert hashlib.sha256((p/'input.jsonl').read_bytes()).hexdigest()=='547f1a144002cf423fb5f5f91b944ad80969e8e0724d98a6bf47b4400c938742'
print('FROZEN_1410_PROTOCOL_VERIFIED',s['accuracy_avg_at_reps'])
PY
