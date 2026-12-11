#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
CONFIG=${CONFIG:-$PROJECT_ROOT/configs/stage1_lfie_pan_lora.yaml}
[[ "$CONFIG" = /* ]] || CONFIG="$PWD/$CONFIG"
cd "$PROJECT_ROOT"
PYTHON=${TRAIN_PYTHON:-python}
if [[ -n "${TRAIN_ACCELERATE:-}" ]]; then
  ACCELERATE=("$TRAIN_ACCELERATE")
else
  ACCELERATE=("$PYTHON" -m accelerate.commands.accelerate_cli)
fi
GPU_LIST=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
IFS=',' read -r -a GPU_IDS <<< "$GPU_LIST"
NUM_PROCESSES=${NUM_PROCESSES:-${#GPU_IDS[@]}}
[[ "$NUM_PROCESSES" -eq "${#GPU_IDS[@]}" ]] || {
  echo "NUM_PROCESSES must match CUDA_VISIBLE_DEVICES" >&2; exit 1;
}
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PYTHON" scripts/check_setup.py --stage 1 --config "$CONFIG"
if [[ "${VALIDATE_ONLY:-0}" == 1 ]]; then
  exit 0
fi
export CUDA_VISIBLE_DEVICES="$GPU_LIST"
exec "${ACCELERATE[@]}" launch \
  --config_file "$PROJECT_ROOT/configs/accelerate_stage1.yaml" \
  --num_processes "$NUM_PROCESSES" \
  --main_process_port "${MASTER_PORT:-29711}" \
  "$PROJECT_ROOT/physforce/training/stage1.py" --config "$CONFIG" "$@"
