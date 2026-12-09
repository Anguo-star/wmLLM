#!/usr/bin/env bash
# Expose a wmLLM EmbodiedAgent as a standard WebSocket Policy Server (`OpenPI / LaWAM / RoboTwin 2.0`).
# Example:
#   bash scripts/run/serve_agent.sh --BASE_URL=http://127.0.0.1:30000/v1 --MODEL_NAME=Qwen3.5-9B --MODE=lookahead --PORT=10093
set -euo pipefail

WM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
BACKEND="${BACKEND:-vlm}"
BASE_URL="${BASE_URL:-http://127.0.0.1:30000/v1}"
MODEL_NAME="${MODEL_NAME:-Qwen3.5-9B}"
MODE="${MODE:-direct}"
THINK_MODE="${THINK_MODE:-fast}"
POSITION_UNIT="${POSITION_UNIT:-${WM_POSITION_UNIT:-cm}}"
ROBOT_PROMPT_FILE="${ROBOT_PROMPT_FILE:-${WM_ROBOT_PROMPT_FILE:-}}"
WM_URI="${WM_URI:-}"
WS_URI="${WS_URI:-ws://127.0.0.1:10094}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-10093}"
EXTRA_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --BACKEND=*) BACKEND="${arg#*=}" ;;
        --BASE_URL=*) BASE_URL="${arg#*=}" ;;
        --MODEL_NAME=*) MODEL_NAME="${arg#*=}" ;;
        --MODE=*) MODE="${arg#*=}" ;;
        --THINK_MODE=*) THINK_MODE="${arg#*=}" ;;
        --POSITION_UNIT=*) POSITION_UNIT="${arg#*=}" ;;
        --ROBOT_PROMPT_FILE=*) ROBOT_PROMPT_FILE="${arg#*=}" ;;
        --WM_URI=*) WM_URI="${arg#*=}" ;;
        --WS_URI=*) WS_URI="${arg#*=}" ;;
        --HOST=*) HOST="${arg#*=}" ;;
        --PORT=*) PORT="${arg#*=}" ;;
        *) EXTRA_ARGS+=("$arg") ;;
    esac
done

PY_BIN="python3"
if [[ -n "${WM_VENV:-}" && -x "${WM_VENV}/bin/python" ]]; then
    PY_BIN="${WM_VENV}/bin/python"
fi

CMD=(
    "$PY_BIN" -m wmllm.agent.serve
    --backend "$BACKEND"
    --base-url "$BASE_URL"
    --model-name "$MODEL_NAME"
    --mode "$MODE"
    --think-mode "$THINK_MODE"
    --position-unit "$POSITION_UNIT"
    --ws-uri "$WS_URI"
    --host "$HOST"
    --port "$PORT"
)
[[ -n "$ROBOT_PROMPT_FILE" ]] && CMD+=(--robot-prompt-file "$ROBOT_PROMPT_FILE")
[[ -n "$WM_URI" ]] && CMD+=(--wm-uri "$WM_URI")
CMD+=("${EXTRA_ARGS[@]}")

export PYTHONPATH="${WM_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
exec "${CMD[@]}"
