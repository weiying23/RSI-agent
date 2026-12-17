#!/usr/bin/env bash
# Prepare verl without replacing the NGC CUDA/torch/vLLM stack.
# Run inside the existing q38-mg container.
set -euo pipefail
ROOT=${VERL_ROOT:-/workspace/learning/verl}
cd "$ROOT"
command -v uv >/dev/null
if [[ ! -x .venv-gb10/bin/python ]]; then
  uv venv --python 3.12 --system-site-packages .venv-gb10
else
  echo 'Reusing existing .venv-gb10'
fi
# setup.py currently pins transformers below the NGC version. Register source
# trees directly and supplement only missing runtime packages; do not run a full
# dependency sync or an editable build that probes host-owned git metadata.
UV_INDEX_ARGS=()
if [[ -n ${PYTHON_INDEX_URL:-} ]]; then
  UV_INDEX_ARGS=(--index-url "$PYTHON_INDEX_URL")
fi
# These packages declare torch dependencies. The NGC interpreter already provides
# torch, so never let uv resolve a second CUDA/torch wheel stack into this venv.
uv pip install --python .venv-gb10/bin/python --no-deps "${UV_INDEX_ARGS[@]}" \
  'TransferQueue==0.2.0' 'torchdata==0.11.0' 'tensordict==0.14.3' 'pyvers==0.2.3'
# Bridge pins ModelOpt; install without dependencies to protect the NGC GPU stack.
uv pip install --python .venv-gb10/bin/python --no-deps "${UV_INDEX_ARGS[@]}" \
  --extra-index-url https://pypi.nvidia.com 'nvidia-modelopt==0.49.0rc0'
# Use the lockfile wheel directly; the default package index stalled on this 16MB wheel.
uv pip install --python .venv-gb10/bin/python --no-deps \
  'pulp @ https://files.pythonhosted.org/packages/dd/6e/d674f1dde91c71e2ac19e5e5cf1ee6d5845e3aefecd9c39ed9c4b0c9a696/pulp-3.3.2-py3-none-any.whl#sha256=631b166f72086971a9597f7a0233ababa99bb8d50a01cd543f7758be5a9f86c0'
uv pip install --python .venv-gb10/bin/python "${UV_INDEX_ARGS[@]}" \
  'codetiming==1.4.0' 'hydra-core==1.3.8' 'orjson==3.13.0' 'pybind11==3.1.0' \
  'pylatexenc==2.11' 'ray[default]==2.61.0' 'wandb==0.31.3' 'mathruler==0.1.0' \
  'pre-commit==4.7.0' 'pytest==9.2.0' 'pytest-asyncio==1.5.0' 'pytest-rerunfailures==16.7'
# Register the independently pinned verl, Core and Bridge sources without builds.
# Bridge must precede Core so its bridge namespace wins; Core then resolves from
# Megatron-LM rather than NGC Core 0.20. verl remains importable outside its root.
MEGATRON_LM_ROOT=${MEGATRON_LM_ROOT:-/workspace/learning/Megatron-LM}
MEGATRON_BRIDGE_ROOT=${MEGATRON_BRIDGE_ROOT:-/workspace/learning/Megatron-Bridge}
printf "import sys; sys.path.insert(0, '%s'); sys.path.insert(0, '%s'); sys.path.insert(0, '%s')\n" \
  "$ROOT" "$MEGATRON_LM_ROOT" "$MEGATRON_BRIDGE_ROOT/src" \
  > .venv-gb10/lib/python3.12/site-packages/rsi_verl_sources.pth
.venv-gb10/bin/python - <<'PY'
import hydra
import megatron.bridge
import megatron.core
import ray
import tensordict
import torch
import transformers
import verl
import vllm
from megatron.bridge import AutoBridge
from verl.workers.engine.megatron.transformer_impl import MegatronEngine
print('VERL_IMPORT_OK', verl.__file__)
print('RAY', ray.__version__)
print('TORCH', torch.__version__)
print('TRANSFORMERS_CUSTOM_UNVERIFIED', transformers.__version__)
print('VLLM', vllm.__version__)
print('MCORE_SOURCE', megatron.core.__file__)
print('BRIDGE_SOURCE', megatron.bridge.__file__)
print('BACKEND_IMPORTS_OK', AutoBridge.__module__, MegatronEngine.__module__)
PY
