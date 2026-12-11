#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
ENTRY="$PROJECT_ROOT/physforce/rewards/vjepa_server.py"
PYTHON=${WMREWARD_PYTHON:-python}
MODEL=${WMREWARD_MODEL:-vjepa2_1_vitg_384}
CHECKPOINT=${WMREWARD_CHECKPOINT:-${PHYSFORCE_REWARD_ROOT:-$PROJECT_ROOT/models}/VJEPA2.1/vjepa2_1_vitg_384.pt}
VJEPA_ROOT=${VJEPA_ROOT:-$PROJECT_ROOT/third_party/vjepa2}
VBENCH_ROOT=${VBENCH_ROOT:-$PROJECT_ROOT/third_party/VBench}
INPUT_HEIGHT=${WMREWARD_INPUT_HEIGHT:-384}
INPUT_WIDTH=${WMREWARD_INPUT_WIDTH:-384}
WINDOW_BATCH_SIZE=${WMREWARD_WINDOW_BATCH_SIZE:-4}
WINDOW_SIZE=${WMREWARD_WINDOW_SIZE:-16}
CONTEXT_FRAMES=${WMREWARD_CONTEXT_FRAMES:-8}
STRIDE=${WMREWARD_STRIDE:-8}
GPU_A=${WMREWARD_GPU_A:-6}
GPU_B=${WMREWARD_GPU_B:-7}
PORT_A=${WMREWARD_PORT_A:-18200}
PORT_B=${WMREWARD_PORT_B:-18201}
LOG_DIR="$PROJECT_ROOT/logs/reward"
STARTUP_TIMEOUT=${WMREWARD_STARTUP_TIMEOUT:-600}
REWARD_PROTOCOL=gt_vjepa_region_negative_l1_v31

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Reward interpreter is unavailable: $PYTHON" >&2
  exit 1
fi
if [[ "$PORT_A" == "$PORT_B" ]]; then
  echo "The two reward services must use distinct ports" >&2
  exit 1
fi
mkdir -p "$LOG_DIR"

healthcheck() {
  local gpu=$1
  local port=$2
  "$PYTHON" - "$gpu" "$port" "$ENTRY" "$PROJECT_ROOT" \
    "$MODEL" "$CHECKPOINT" "$VJEPA_ROOT" "$VBENCH_ROOT" \
    "$REWARD_PROTOCOL" "$WINDOW_SIZE" "$CONTEXT_FRAMES" "$STRIDE" \
    "$INPUT_HEIGHT" "$INPUT_WIDTH" "$WINDOW_BATCH_SIZE" <<'PY'
import pickle
import sys
import urllib.error
import urllib.request
from pathlib import Path

(
    gpu, port, entry, project, model, checkpoint, vjepa, vbench, protocol,
    window, context, stride, height, width, batch_size,
) = sys.argv[1:]
try:
    with urllib.request.urlopen(
        f"http://127.0.0.1:{int(port)}/health", timeout=3
    ) as response:
        health = pickle.loads(response.read())
except urllib.error.HTTPError:
    raise SystemExit(2)
except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
    raise SystemExit(1)
except Exception:
    raise SystemExit(2)

expected = {
    "ok": True,
    "server_entry": str(Path(entry).resolve()),
    "project_root": str(Path(project).resolve()),
    "cuda_visible_devices": gpu,
    "model": model,
    "checkpoint": checkpoint,
    "vjepa_root": str(Path(vjepa).resolve()),
    "vbench_root": str(Path(vbench).resolve()),
    "reward_protocol": protocol,
    "window_size": int(window),
    "context_frames": int(context),
    "future_frames": int(window) - int(context),
    "stride": int(stride),
    "input_size": {"height": int(height), "width": int(width)},
    "window_batch_size": int(batch_size),
}
if not isinstance(health, dict):
    raise SystemExit(2)
different = [key for key, value in expected.items() if health.get(key) != value]
if different:
    print(f"Port {port} has an incompatible service: {', '.join(different)}", file=sys.stderr)
    raise SystemExit(2)
PY
}

start_one() {
  local gpu=$1
  local port=$2
  local pid_file="$LOG_DIR/server-$port.pid"
  local log_file="$LOG_DIR/server-$port.log"
  local status=0
  healthcheck "$gpu" "$port" || status=$?
  if [[ "$status" == 0 ]]; then
    echo "PhysForce reward service on GPU $gpu / port $port is ready; reusing it"
    return
  fi
  if [[ "$status" == 2 ]]; then
    echo "Port $port is occupied by a different service; use WMREWARD_PORT_A/B to choose free ports" >&2
    return 1
  fi
  if [[ -s "$pid_file" ]]; then
    local pid
    local process_args
    pid=$(<"$pid_file")
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      process_args=$(ps -p "$pid" -o args= || true)
      if [[ "$process_args" == *"$ENTRY"* ]]; then
        echo "Awaiting this project's reward process $pid on port $port"
        return
      fi
      echo "PID $pid in $pid_file belongs to another process; refusing to alter it" >&2
      return 1
    fi
  fi

  local vlm_args=()
  if [[ -n "${PHYSFORCE_VLM_ENDPOINTS_FILE:-}" ]]; then
    vlm_args+=(--physforce-vlm-endpoints-file "$PHYSFORCE_VLM_ENDPOINTS_FILE")
  fi
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$PYTHON" "$ENTRY" \
    --model "$MODEL" --checkpoint "$CHECKPOINT" \
    --vjepa-root "$VJEPA_ROOT" --vbench-root "$VBENCH_ROOT" \
    --input-height "$INPUT_HEIGHT" --input-width "$INPUT_WIDTH" \
    --window-size "$WINDOW_SIZE" --context-frames "$CONTEXT_FRAMES" \
    --stride "$STRIDE" --window-batch-size "$WINDOW_BATCH_SIZE" \
    --physforce-vlm-frames "${PHYSFORCE_VLM_FRAMES:-6}" \
    --physforce-vlm-timeout "${PHYSFORCE_VLM_TIMEOUT:-120}" \
    --physforce-vlm-max-side "${PHYSFORCE_VLM_MAX_SIDE:-384}" \
    --port "$port" "${vlm_args[@]}" \
    > "$log_file" 2>&1 &
  printf '%s\n' "$!" > "$pid_file"
  echo "Starting PhysForce reward service on GPU $gpu / port $port; log: $log_file"
}

start_one "$GPU_A" "$PORT_A"
start_one "$GPU_B" "$PORT_B"
deadline=$((SECONDS + STARTUP_TIMEOUT))
next_report=$((SECONDS + 30))
while (( SECONDS < deadline )); do
  status_a=0
  status_b=0
  healthcheck "$GPU_A" "$PORT_A" || status_a=$?
  healthcheck "$GPU_B" "$PORT_B" || status_b=$?
  if (( status_a == 2 || status_b == 2 )); then
    echo "A reward port became occupied by an incompatible service; no processes were stopped" >&2
    exit 1
  fi
  if (( status_a == 0 && status_b == 0 )); then
    echo "PhysForce reward ready: GPUs=$GPU_A,$GPU_B ports=$PORT_A,$PORT_B window=$WINDOW_SIZE context=$CONTEXT_FRAMES stride=$STRIDE"
    exit 0
  fi
  if (( SECONDS >= next_report )); then
    echo "Waiting for local reward models; GPU $GPU_A ready=$((status_a == 0)), GPU $GPU_B ready=$((status_b == 0))"
    next_report=$((SECONDS + 30))
  fi
  sleep 2
done

echo "PhysForce reward services were not ready within ${STARTUP_TIMEOUT}s; inspect $LOG_DIR" >&2
tail -n 30 "$LOG_DIR/server-$PORT_A.log" >&2 || true
tail -n 30 "$LOG_DIR/server-$PORT_B.log" >&2 || true
exit 1
