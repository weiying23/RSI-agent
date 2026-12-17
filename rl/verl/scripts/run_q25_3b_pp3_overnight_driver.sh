#!/usr/bin/env bash
# Continue only after the real shared-SFT PP3 smoke and native resume pass.
set -euo pipefail
export RAY_AUTH_MODE=${RAY_AUTH_MODE:-disabled}
ROOT=/home/shanhaizhibian/yw/learning
CONTAINER_ROOT=/workspace/learning
STATE=$ROOT/logs/verl/q25-3b-c1-pp3-overnight-state
mkdir -p "$STATE"
STATUS=$STATE/current-stage
VERL_SCRIPT=$ROOT/RSI-agent/rl/verl/scripts/run_q25_3b_c1_pp3.sh
EVAL_SCRIPT=$ROOT/RSI-agent/rl/verl/scripts/run_q25_3b_pp3_eval_and_compare.sh
RUN_NAME=q25-3b-c1-pp3-verl-shared
RUN_OUTPUT=$ROOT/output/verl/$RUN_NAME
[[ -f $STATE/smoke-resume.complete ]] || { echo 'Missing real PP3 smoke/resume completion marker' >&2; exit 2; }
stage() {
  printf '%s\n' "$1" > "$STATUS"
  printf '[%s] stage=%s\n' "$(date -Is)" "$1"
}
copy_node1_file() {
  local target=$1 rel=$2
  docker exec q38-mg cat "$CONTAINER_ROOT/$rel" | \
    ssh -o BatchMode=yes "$target" "docker exec -i q38-mg bash -c 'cat > $CONTAINER_ROOT/$rel'"
}
copy_remote_file_to_node1() {
  local target=$1 rel=$2
  ssh -o BatchMode=yes "$target" "docker exec q38-mg cat '$CONTAINER_ROOT/$rel'" | \
    docker exec -i q38-mg bash -c "cat > '$CONTAINER_ROOT/$rel'"
}
copy_remote_file() {
  local source=$1 target=$2 rel=$3
  ssh -o BatchMode=yes "$source" "docker exec q38-mg cat '$CONTAINER_ROOT/$rel'" | \
    ssh -o BatchMode=yes "$target" "docker exec -i q38-mg bash -c 'cat > $CONTAINER_ROOT/$rel'"
}
latest_complete_checkpoint() {
  local dir step rel
  while IFS= read -r dir; do
    step=${dir##*global_step_}
    rel=output/verl/$RUN_NAME/global_step_$step
    [[ -f $ROOT/$rel/actor/ckpt_contents.json ]] || continue
    [[ -f $ROOT/$rel/actor/model/dist_ckpt/.metadata ]] || continue
    [[ -f $ROOT/$rel/actor/optimizer/dist_ckpt/.metadata ]] || continue
    [[ -f $ROOT/$rel/actor/extra/dist_ckpt/.metadata ]] || continue
    [[ -f $ROOT/$rel/actor/model/huggingface/adapter/adapter_model.safetensors ]] || continue
    ssh -o BatchMode=yes node2 "test -f /home/user/yw/learning/$rel/actor/model/dist_ckpt/__1_0.distcp && test -f /home/user/yw/learning/$rel/actor/optimizer/dist_ckpt/__1_0.distcp && test -f /home/user/yw/learning/$rel/actor/extra/dist_ckpt/__1_0.distcp" || continue
    ssh -o BatchMode=yes node3 "test -f /home/j00937444/yw/learning/$rel/actor/model/dist_ckpt/__2_0.distcp && test -f /home/j00937444/yw/learning/$rel/actor/optimizer/dist_ckpt/__2_0.distcp && test -f /home/j00937444/yw/learning/$rel/actor/extra/dist_ckpt/__2_0.distcp" || continue
    # Megatron writes distcp shards locally but rank-0 metadata on node1.
    # Replicate the small metadata files so every rank passes local validation.
    local component metadata_file
    for component in model optimizer extra; do
      for metadata_file in .metadata metadata.json; do
        [[ -f $ROOT/$rel/actor/$component/dist_ckpt/$metadata_file ]] || continue
        copy_node1_file node2 "$rel/actor/$component/dist_ckpt/$metadata_file"
        copy_node1_file node3 "$rel/actor/$component/dist_ckpt/$metadata_file"
      done
      copy_node1_file node2 "$rel/actor/$component/dist_ckpt/__0_0.distcp"
      copy_node1_file node3 "$rel/actor/$component/dist_ckpt/__0_0.distcp"
      copy_remote_file_to_node1 node2 "$rel/actor/$component/dist_ckpt/__1_0.distcp"
      copy_remote_file node2 node3 "$rel/actor/$component/dist_ckpt/__1_0.distcp"
      copy_remote_file_to_node1 node3 "$rel/actor/$component/dist_ckpt/__2_0.distcp"
      copy_remote_file node3 node2 "$rel/actor/$component/dist_ckpt/__2_0.distcp"
    done
    # The streaming actor is colocated with TaskRunner, whose node can change
    # between Ray jobs. Replicate its cursor before selecting this checkpoint.
    if [[ ! -f $ROOT/$rel/data.pt ]]; then
      if ssh -o BatchMode=yes node2 "docker exec q38-mg test -f '$CONTAINER_ROOT/$rel/data.pt'"; then
        copy_remote_file_to_node1 node2 "$rel/data.pt"
      elif ssh -o BatchMode=yes node3 "docker exec q38-mg test -f '$CONTAINER_ROOT/$rel/data.pt'"; then
        copy_remote_file_to_node1 node3 "$rel/data.pt"
      else
        continue
      fi
    fi
    copy_node1_file node2 "$rel/data.pt"
    copy_node1_file node3 "$rel/data.pt"
    printf '%s/%s\n' "$CONTAINER_ROOT" "$rel"
    return 0
  done < <(find "$RUN_OUTPUT" -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' 2>/dev/null | sort -rV)
  return 1
}
if [[ ! -f $STATE/verl.complete ]]; then
  stage verl_q25_3b_c1_pp3_500_shared_sft
  RESUME_FROM_PATH=$(latest_complete_checkpoint || true)
  if [[ -n $RESUME_FROM_PATH ]]; then
    RESUME_MODE=resume_path
    printf '[%s] explicit distributed resume from %s\n' "$(date -Is)" "$RESUME_FROM_PATH"
  else
    RESUME_MODE=disable
    printf '[%s] no complete checkpoint on all three nodes; starting a new run\n' "$(date -Is)"
  fi
  docker exec \
    -e RAY_AUTH_MODE=disabled -e RAY_memory_usage_threshold=0.99 \
    -e RUN_NAME="$RUN_NAME" -e TOTAL_STEPS=500 -e SAVE_FREQ=100 \
    -e RESUME_MODE="$RESUME_MODE" -e RESUME_FROM_PATH="$RESUME_FROM_PATH" \
    q38-mg bash "$CONTAINER_ROOT/RSI-agent/rl/verl/scripts/run_q25_3b_c1_pp3.sh"
  FINAL=$(latest_complete_checkpoint || true)
  [[ $FINAL == "$CONTAINER_ROOT/output/verl/$RUN_NAME/global_step_500" ]] || {
    echo "Training returned without a complete global_step_500 on all three nodes: ${FINAL:-none}" >&2
    exit 1
  }
  touch "$STATE/verl.complete"
fi
if [[ ! -f $STATE/evaluation.complete ]]; then
  stage frozen_public_evaluation_and_paired_comparison
  [[ -f $EVAL_SCRIPT ]] || { echo "Missing evaluation driver: $EVAL_SCRIPT" >&2; exit 2; }
  bash "$EVAL_SCRIPT"
  touch "$STATE/evaluation.complete"
fi
stage complete
printf '[%s] 3B verl training and frozen evaluation complete\n' "$(date -Is)"
