#!/usr/bin/env bash
# Resume the original 3B C1 run from the latest complete of 500/600 and train to 700.
set -euo pipefail
ROOT=/home/shanhaizhibian/yw/learning
CROOT=/workspace/learning
STATE=$ROOT/logs/verl/q25-3b-c1-pp3-continue700-state
RUN_NAME=q25-3b-c1-pp3-verl-shared
RUN_OUTPUT=$ROOT/output/verl/$RUN_NAME
LAUNCHER=$CROOT/RSI-agent/rl/verl/scripts/run_q25_3b_c1_pp3.sh
EVAL=$ROOT/RSI-agent/rl/verl/scripts/eval_q25_verl500_600_700_vs_ms400.sh
mkdir -p "$STATE"
stage() { printf '%s\n' "$1" > "$STATE/current-stage"; printf '[%s] stage=%s\n' "$(date -Is)" "$1"; }
copy_node1_file() {
  local target=$1 rel=$2
  ssh -o BatchMode=yes "$target" "docker exec q38-mg mkdir -p '$(dirname "$CROOT/$rel")'"
  docker exec q38-mg cat "$CROOT/$rel" | ssh -o BatchMode=yes "$target" "docker exec -i q38-mg bash -c 'cat > $CROOT/$rel'"
}
copy_remote_to_node1() {
  local source=$1 rel=$2
  docker exec q38-mg mkdir -p "$(dirname "$CROOT/$rel")"
  ssh -o BatchMode=yes "$source" "docker exec q38-mg cat '$CROOT/$rel'" | docker exec -i q38-mg bash -c "cat > '$CROOT/$rel'"
}
copy_remote_file() {
  local source=$1 target=$2 rel=$3
  ssh -o BatchMode=yes "$target" "docker exec q38-mg mkdir -p '$(dirname "$CROOT/$rel")'"
  ssh -o BatchMode=yes "$source" "docker exec q38-mg cat '$CROOT/$rel'" | ssh -o BatchMode=yes "$target" "docker exec -i q38-mg bash -c 'cat > $CROOT/$rel'"
}
node1_core_complete() {
  local rel=output/verl/$RUN_NAME/global_step_$1
  [[ -f $ROOT/$rel/actor/ckpt_contents.json && -f $ROOT/$rel/actor/model/huggingface/adapter/adapter_model.safetensors ]] || return 1
  local c
  # A fresh save has only the local rank-0 shard on node1. The other two
  # shards are gathered from node2/node3 by prepare_checkpoint below.
  for c in model optimizer extra; do
    [[ -f $ROOT/$rel/actor/$c/dist_ckpt/.metadata ]] || return 1
    [[ -f $ROOT/$rel/actor/$c/dist_ckpt/__0_0.distcp ]] || return 1
  done
}
remote_complete() {
  local node=$1
  local step=$2
  local rel=output/verl/$RUN_NAME/global_step_$step
  ssh -o BatchMode=yes "$node" "docker exec q38-mg bash -c 'for c in model optimizer extra; do test -f $CROOT/$rel/actor/\$c/dist_ckpt/.metadata && test -f $CROOT/$rel/actor/\$c/dist_ckpt/__0_0.distcp && test -f $CROOT/$rel/actor/\$c/dist_ckpt/__1_0.distcp && test -f $CROOT/$rel/actor/\$c/dist_ckpt/__2_0.distcp || exit 1; done; test -f $CROOT/$rel/data.pt'"
}
prepare_checkpoint() {
  local step=$1
  local rel=output/verl/$RUN_NAME/global_step_$step
  local c r
  node1_core_complete "$step" || return 1
  if [[ ! -f $ROOT/$rel/data.pt ]]; then
    if ssh -o BatchMode=yes node2 "docker exec q38-mg test -f '$CROOT/$rel/data.pt'"; then copy_remote_to_node1 node2 "$rel/data.pt"
    elif ssh -o BatchMode=yes node3 "docker exec q38-mg test -f '$CROOT/$rel/data.pt'"; then copy_remote_to_node1 node3 "$rel/data.pt"
    else return 1; fi
  fi
  if remote_complete node2 "$step" && remote_complete node3 "$step"; then printf '%s\n' "$CROOT/$rel"; return 0; fi
  for c in model optimizer extra; do
    for r in .metadata metadata.json; do
      [[ ! -f $ROOT/$rel/actor/$c/dist_ckpt/$r ]] || { copy_node1_file node2 "$rel/actor/$c/dist_ckpt/$r"; copy_node1_file node3 "$rel/actor/$c/dist_ckpt/$r"; }
    done
    copy_node1_file node2 "$rel/actor/$c/dist_ckpt/__0_0.distcp"
    copy_node1_file node3 "$rel/actor/$c/dist_ckpt/__0_0.distcp"
    copy_remote_to_node1 node2 "$rel/actor/$c/dist_ckpt/__1_0.distcp"
    copy_remote_file node2 node3 "$rel/actor/$c/dist_ckpt/__1_0.distcp"
    copy_remote_to_node1 node3 "$rel/actor/$c/dist_ckpt/__2_0.distcp"
    copy_remote_file node3 node2 "$rel/actor/$c/dist_ckpt/__2_0.distcp"
  done
  copy_node1_file node2 "$rel/data.pt"; copy_node1_file node3 "$rel/data.pt"
  remote_complete node2 "$step" && remote_complete node3 "$step" || return 1
  printf '%s\n' "$CROOT/$rel"
}
if [[ ! -f $STATE/training.complete ]]; then
  RESUME=$(prepare_checkpoint 700 || true)
  if [[ -z $RESUME ]]; then RESUME=$(prepare_checkpoint 600 || true); fi
  if [[ -z $RESUME ]]; then RESUME=$(prepare_checkpoint 500); fi
  if [[ $RESUME == */global_step_700 ]]; then
    prepare_checkpoint 600 >/dev/null
  else
    stage verl_q25_3b_c1_pp3_resume_to_700
    printf '[%s] resume=%s\n' "$(date -Is)" "$RESUME"
    docker exec -e RAY_AUTH_MODE=disabled -e RAY_memory_usage_threshold=0.99 \
      -e RUN_NAME="$RUN_NAME" -e TOTAL_STEPS=700 -e SAVE_FREQ=100 \
      -e RESUME_MODE=resume_path -e RESUME_FROM_PATH="$RESUME" \
      q38-mg bash "$LAUNCHER"
    prepare_checkpoint 600 >/dev/null
    prepare_checkpoint 700 >/dev/null
  fi
  touch "$STATE/training.complete"
fi
if [[ ! -f $STATE/evaluation.complete ]]; then
  stage frozen_public_evaluation_500_600_700_vs_ms400
  [[ -f $EVAL ]] || { echo "Missing evaluation driver: $EVAL" >&2; exit 2; }
  bash "$EVAL"
  touch "$STATE/evaluation.complete"
fi
stage complete
printf '[%s] verl 500/600/700 training and evaluation complete\n' "$(date -Is)"
