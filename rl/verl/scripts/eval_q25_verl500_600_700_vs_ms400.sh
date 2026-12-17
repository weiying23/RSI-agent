#!/usr/bin/env bash
# Reuse verl@500/ms@400 and evaluate only new verl@600/@700 on the frozen public sets.
set -euo pipefail
ROOT=/home/shanhaizhibian/yw/learning
CROOT=/workspace/learning
EVAL=$ROOT/rsi-q38/eval
LOGS=$ROOT/logs
RUN=output/verl/q25-3b-c1-pp3-verl-shared
MS_GSM=$ROOT/rsi-q38/eval-import/gsm8k-q25-C1-default-h0core-k3
MS_MATH=$ROOT/rsi-q38/eval-import/math500-q25-C1-h0core-k3-len1536
V500_GSM=$EVAL/gsm8k-q25-c1-verl-pp3-h0core-k3
V500_MATH=$EVAL/math500-q25-c1-verl-pp3-h0core-k3-len1536
for p in "$MS_GSM/summary.json" "$MS_MATH/summary.json" "$V500_GSM/summary.json" "$V500_MATH/summary.json"; do [[ -f $p ]] || { echo "Missing frozen result $p" >&2; exit 2; }; done
# The node3 container has a separate view of the scripts directory; install the same worker explicitly.
docker exec q38-mg cat "$CROOT/RSI-agent/rl/scripts/eval_q25_3b_public.sh" | ssh -o BatchMode=yes node3 "docker exec -i q38-mg bash -c 'mkdir -p /workspace/learning/RSI-agent/rl/scripts && cat > /workspace/learning/RSI-agent/rl/scripts/eval_q25_3b_public.sh'"
name_for() { local step=$1 split=$2; if [[ $split == gsm8k ]]; then echo "gsm8k-q25-c1-verl${step}-h0core-k3"; else echo "math500-q25-c1-verl${step}-h0core-k3-len1536"; fi; }
adapter_for() { local step=$1; echo "$CROOT/$RUN/global_step_${step}/actor/model/huggingface/adapter"; }
sync_adapter() {
  local step=$1 node=$2 adapter parent local_sha remote_sha
  adapter=$(adapter_for "$step"); parent=$(dirname "$adapter")
  docker exec q38-mg test -f "$adapter/adapter_model.safetensors"
  [[ $node == node1 ]] && return 0
  local_sha=$(docker exec q38-mg sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')
  remote_sha=$(ssh -o BatchMode=yes "$node" "docker exec q38-mg sha256sum '$adapter/adapter_model.safetensors' 2>/dev/null" | awk '{print $1}' || true)
  [[ $local_sha == "$remote_sha" ]] && return 0
  ssh -o BatchMode=yes "$node" "docker exec q38-mg mkdir -p '$parent'"
  docker exec q38-mg tar -cf - -C "$parent" adapter | ssh -o BatchMode=yes "$node" "docker exec -i q38-mg tar -xf - -C '$parent'"
}
has_summary() { local node=$1 name=$2; if [[ $node == node1 ]]; then docker exec q38-mg test -f "$CROOT/rsi-q38/eval/$name/summary.json"; else ssh -o BatchMode=yes "$node" "docker exec q38-mg test -f '$CROOT/rsi-q38/eval/$name/summary.json'"; fi; }
active() { local node=$1 name=$2; if [[ $node == node1 ]]; then docker exec q38-mg bash -c "pgrep -af 'lockbox/q38_eval.py' | grep -E '^[0-9]+ python3 ' | grep -F '$CROOT/rsi-q38/eval/$name' >/dev/null"; else ssh -o BatchMode=yes "$node" "docker exec q38-mg bash -c \"pgrep -af 'lockbox/q38_eval.py' | grep -E '^[0-9]+ python3 ' | grep -F '$CROOT/rsi-q38/eval/$name' >/dev/null\""; fi; }
wait_active() { local node=$1 name=$2; while active "$node" "$name"; do echo "[$(date -Is)] existing $name generation on $node still active; waiting"; sleep 60; done; }
run_split() {
  local node=$1 step=$2 split=$3 name adapter attempt rc
  name=$(name_for "$step" "$split"); adapter=$(adapter_for "$step")
  for attempt in 1 2 3; do
    if has_summary "$node" "$name"; then echo "SKIP $name on $node"; return 0; fi
    if active "$node" "$name"; then wait_active "$node" "$name"; continue; fi
    echo "[$(date -Is)] verl@$step $split on $node attempt=$attempt"
    if [[ $node == node1 ]]; then
      docker exec -e ADAPTER="$adapter" -e OUT="$CROOT/rsi-q38/eval/$name" q38-mg bash "$CROOT/RSI-agent/rl/scripts/eval_q25_3b_public.sh" "$split" >> "$LOGS/eval-public-$name.log" 2>&1 && return 0
    else
      ssh -o BatchMode=yes "$node" "docker exec -e ADAPTER='$adapter' -e OUT='$CROOT/rsi-q38/eval/$name' q38-mg bash '$CROOT/RSI-agent/rl/scripts/eval_q25_3b_public.sh' '$split'" >> "$LOGS/eval-public-$name.log" 2>&1 && return 0
    fi
    rc=$?; echo "verl@$step $split command rc=$rc; checking for a surviving process before retry" >&2
    if active "$node" "$name"; then wait_active "$node" "$name"; fi
    has_summary "$node" "$name" && return 0
    sleep 30
  done
  return 1
}
copy_result() {
  local node=$1 name=$2
  [[ $node == node1 ]] && return 0
  has_summary "$node" "$name"
  docker exec q38-mg mkdir -p "$CROOT/rsi-q38/eval"
  ssh -o BatchMode=yes "$node" "docker exec q38-mg tar -cf - -C '$CROOT/rsi-q38/eval' '$name'" | docker exec -i q38-mg tar -xf - -C "$CROOT/rsi-q38/eval"
}
sync_adapter 600 node2
sync_adapter 700 node3
G600=$(name_for 600 gsm8k); M600=$(name_for 600 math500); G700=$(name_for 700 gsm8k); M700=$(name_for 700 math500)
failed=0
run_split node1 600 gsm8k & p_g600=$!
run_split node2 600 math500 & p_m600=$!
run_split node3 700 gsm8k & p_g700=$!
wait "$p_g600" || failed=1
# node1 is free after 600-GSM; run the remaining 700-MATH immediately.
run_split node1 700 math500 || failed=1
wait "$p_m600" || failed=1
wait "$p_g700" || failed=1
[[ $failed == 0 ]] || { echo 'One or more public evaluations failed' >&2; exit 1; }
copy_result node2 "$M600"; copy_result node3 "$G700"
for step in 600 700; do has_summary node1 "$(name_for "$step" gsm8k)"; has_summary node1 "$(name_for "$step" math500)"; done
compare() {
  local baseline=$1 candidate=$2 bl=$3 cl=$4 split=$5 output=$6
  python3 "$ROOT/RSI-agent/rl/scripts/compare_paired_evals.py" --baseline "$baseline" --candidate "$candidate" \
    --baseline-label "$bl" --candidate-label "$cl" --title "3B C1 continuation: $split: $bl vs $cl" --output "$EVAL/$output"
}
for split in gsm8k math500; do
  if [[ $split == gsm8k ]]; then ms=$MS_GSM; v500=$V500_GSM; v600=$EVAL/$G600; v700=$EVAL/$G700; cap=768; else ms=$MS_MATH; v500=$V500_MATH; v600=$EVAL/$M600; v700=$EVAL/$M700; cap=1536; fi
  compare "$ms" "$v600" ms-swift@400 verl@600 "$split" "q25-c1-pp3-${split}-msswift400-vs-verl600.json"
  compare "$ms" "$v700" ms-swift@400 verl@700 "$split" "q25-c1-pp3-${split}-msswift400-vs-verl700.json"
  compare "$v500" "$v600" verl@500 verl@600 "$split" "q25-c1-pp3-${split}-verl500-vs-verl600.json"
  compare "$v500" "$v700" verl@500 verl@700 "$split" "q25-c1-pp3-${split}-verl500-vs-verl700.json"
  compare "$v600" "$v700" verl@600 verl@700 "$split" "q25-c1-pp3-${split}-verl600-vs-verl700.json"
  for step in 600 700; do
    candidate=$v600; [[ $step == 700 ]] && candidate=$v700
    docker exec q38-mg python3 "$CROOT/RSI-agent/rl/scripts/analyze_eval_cost.py" \
      --baseline "${ms/$ROOT/$CROOT}" --candidate "${candidate/$ROOT/$CROOT}" \
      --baseline-label ms-swift@400 --candidate-label "verl@$step" --tokenizer "$CROOT/models/Qwen2.5-3B-Instruct" --cap "$cap" \
      --out "$CROOT/rsi-q38/eval/q25-c1-pp3-${split}-msswift400-vs-verl${step}-cost.json" > "$LOGS/eval-public-q25-c1-pp3-${split}-verl${step}-cost.log" 2>&1
  done
done
python3 - "$ROOT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); r=root/'rsi-q38/eval'
paths={500:{'GSM8K':r/'gsm8k-q25-c1-verl-pp3-h0core-k3/summary.json','MATH-500':r/'math500-q25-c1-verl-pp3-h0core-k3-len1536/summary.json'},600:{'GSM8K':r/'gsm8k-q25-c1-verl600-h0core-k3/summary.json','MATH-500':r/'math500-q25-c1-verl600-h0core-k3-len1536/summary.json'},700:{'GSM8K':r/'gsm8k-q25-c1-verl700-h0core-k3/summary.json','MATH-500':r/'math500-q25-c1-verl700-h0core-k3-len1536/summary.json'}}
result={'scope':'Post-training frozen public comparison only; no early stopping or checkpoint selection used these sets.','ms-swift@400':{},'verl':{}}
for split,p in [('GSM8K',root/'rsi-q38/eval-import/gsm8k-q25-C1-default-h0core-k3/summary.json'),('MATH-500',root/'rsi-q38/eval-import/math500-q25-C1-h0core-k3-len1536/summary.json')]: result['ms-swift@400'][split]=json.loads(p.read_text())['accuracy_avg_at_reps']
for step,sets in paths.items():
 result['verl'][step]={}
 for split,p in sets.items(): result['verl'][step][split]=json.loads(p.read_text())['accuracy_avg_at_reps']
result['highest_observed']={split:max((step for step in paths),key=lambda step:result['verl'][step][split]) for split in ['GSM8K','MATH-500']}
result['comparisons']={}
for split in ['gsm8k','math500']:
 for pair in ['msswift400-vs-verl600','msswift400-vs-verl700','verl500-vs-verl600','verl500-vs-verl700','verl600-vs-verl700']:
  p=r/f'q25-c1-pp3-{split}-{pair}.json'; d=json.loads(p.read_text()); result['comparisons'][f'{split}:{pair}']=d['candidate_minus_baseline']
out=r/'q25-c1-pp3-verl500-600-700-vs-ms400.json'; out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
PY
