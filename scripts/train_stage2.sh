#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
CONFIG=${CONFIG:-$PROJECT_ROOT/configs/stage2_parl.yaml}
[[ "$CONFIG" = /* ]] || CONFIG="$PWD/$CONFIG"
cd "$PROJECT_ROOT"
PYTHON=${TRAIN_PYTHON:-python}
if [[ -n "${TRAIN_ACCELERATE:-}" ]]; then
  ACCELERATE=("$TRAIN_ACCELERATE")
else
  ACCELERATE=("$PYTHON" -m accelerate.commands.accelerate_cli)
fi
GPU_LIST=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}
IFS=',' read -r -a GPU_IDS <<< "$GPU_LIST"
NUM_PROCESSES=${NUM_PROCESSES:-${#GPU_IDS[@]}}
export NUM_PROCESSES
export TRAIN_GPUS="$GPU_LIST"
[[ "$NUM_PROCESSES" -eq "${#GPU_IDS[@]}" ]] || {
  echo "NUM_PROCESSES must match CUDA_VISIBLE_DEVICES" >&2; exit 1;
}
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PYTHON" scripts/check_setup.py --stage 2 --config "$CONFIG"
if [[ "${VALIDATE_ONLY:-0}" == 1 ]]; then
  exit 0
fi

REWARD_SETTINGS=$(
  "$PYTHON" - "$CONFIG" <<'PY'
import sys
from urllib.parse import urlparse
import yaml

with open(sys.argv[1], encoding="utf-8") as stream:
    nft = yaml.safe_load(stream)["nft"]
urls = nft["wmreward_server_urls"]
if len(urls) != 2:
    raise SystemExit("The local reward launcher needs two service URLs")
ports = []
for url in urls:
    parts = urlparse(url)
    if parts.hostname not in {"127.0.0.1", "localhost"} or parts.port is None:
        raise SystemExit("Use local reward URLs or launch Stage2 directly for remote services")
    ports.append(parts.port)
print(nft["vjepa_window_size"], nft["vjepa_context_frames"], nft["vjepa_stride"], *ports)
PY
)
read -r CFG_WINDOW CFG_CONTEXT CFG_STRIDE CFG_PORT_A CFG_PORT_B <<< "$REWARD_SETTINGS"
export WMREWARD_WINDOW_SIZE="$CFG_WINDOW"
export WMREWARD_CONTEXT_FRAMES="$CFG_CONTEXT"
export WMREWARD_STRIDE="$CFG_STRIDE"
export WMREWARD_PORT_A="$CFG_PORT_A"
export WMREWARD_PORT_B="$CFG_PORT_B"
export WMREWARD_GPU_A=${WMREWARD_GPU_A:-6}
export WMREWARD_GPU_B=${WMREWARD_GPU_B:-7}
for reward_gpu in "$WMREWARD_GPU_A" "$WMREWARD_GPU_B"; do
  for train_gpu in "${GPU_IDS[@]}"; do
    [[ "$reward_gpu" != "$train_gpu" ]] || {
      echo "Training and reward GPU assignments overlap: $reward_gpu" >&2; exit 1;
    }
  done
done
bash "$PROJECT_ROOT/scripts/start_reward_servers.sh"
export CUDA_VISIBLE_DEVICES="$GPU_LIST"
exec "${ACCELERATE[@]}" launch \
  --config_file "$PROJECT_ROOT/configs/accelerate_stage2.yaml" \
  --num_processes "$NUM_PROCESSES" \
  --main_process_port "${MASTER_PORT:-29712}" \
  "$PROJECT_ROOT/physforce/training/stage2.py" --config "$CONFIG" "$@"
