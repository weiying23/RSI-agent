#!/usr/bin/env bash
# Archive last-pipeline PP3 metrics on the control node. Usage: RUN_NAME RUN_ID
set -euo pipefail
RUN_NAME=${1:?usage: archive_pp3_training_logs.sh RUN_NAME RUN_ID}
RUN_ID=${2:?usage: archive_pp3_training_logs.sh RUN_NAME RUN_ID}
ROOT=${LEARNING_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
ARCHIVE=$ROOT/rsi-q38/training-log-archive/$RUN_NAME-$RUN_ID
SUMMARY=$ROOT/RSI-agent/rl/results/training-log-archive-$RUN_NAME-$RUN_ID.json
REMOTE_ROOT=/home/j00937444/yw/learning
REMOTE_OUTPUT=$REMOTE_ROOT/output/q38-mg-$RUN_NAME-$RUN_ID
mkdir -p "$ARCHIVE"

cp "$ROOT/logs/q38-mg-$RUN_NAME-$RUN_ID-r0.log" "$ARCHIVE/rank0.log"
scp -q "node2:/home/user/yw/learning/logs/q38-mg-$RUN_NAME-$RUN_ID-r1.log" "$ARCHIVE/rank1.log"
scp -q "node3:$REMOTE_ROOT/logs/q38-mg-$RUN_NAME-$RUN_ID-r2.log" "$ARCHIVE/rank2.log"
remote_logging=$(ssh -o BatchMode=yes node3 "find '$REMOTE_OUTPUT' -type f -name logging.jsonl -print | sort | tail -1")
[[ -n $remote_logging ]] || { echo "missing remote logging.jsonl for $RUN_NAME-$RUN_ID" >&2; exit 1; }
scp -q "node3:$remote_logging" "$ARCHIVE/logging.jsonl"
python3 "$ROOT/RSI-agent/rl/scripts/archive_pp3_training_logs.py" \
  --archive-dir "$ARCHIVE" --summary-output "$SUMMARY" \
  --run-name "$RUN_NAME" --run-id "$RUN_ID"
echo "PP3_LOG_ARCHIVE_DONE $SUMMARY"
