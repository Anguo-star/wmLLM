#!/usr/bin/env bash
# Closed-loop task execution & evaluation launcher (RoboTwin 2.0 / Mock / Remote Real-Robot).
# Supports:
#   1) Auto-serving a local checkpoint via temporary SGLang (--MODEL_DIR=/path/to/ckpt)
#   2) Connecting to an existing SGLang / vLLM / OpenAI endpoint (--BASE_URL=http://.../v1)
#   3) Connecting to an external VLA/WAM WebSocket server (--AGENT=lawam --WS_URI=ws://...)
#   4) Deterministic baseline smoke check (--AGENT=all_wait)
set -euo pipefail

entry_file=$(realpath -- "${BASH_SOURCE[0]}")
WM_ROOT="${WM_ROOT:-$(cd -- "$(dirname -- "$entry_file")/../.." && pwd -P)}"
export WM_ROOT

SERVER_PID=""
log() { printf '[wm-run] %s\n' "$*"; }
fail() { printf '[wm-run] ERROR: %s\n' "$*" >&2; exit 1; }

cleanup() {
    local rc=$?
    trap - EXIT INT TERM HUP
    set +e
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        log "Shutting down temporary SGLang server (PID=$SERVER_PID)..."
        kill -TERM -"$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
        sleep 2
        kill -KILL -"$SERVER_PID" 2>/dev/null || kill -KILL "$SERVER_PID" 2>/dev/null || true
    fi
    exit "$rc"
}

select_idle_gpus() {
    local count="$1"
    command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi not found; specify --GPU explicitly or use --BASE_URL"
    python3 - "$count" <<'PY'
import subprocess, sys
need = int(sys.argv[1])
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
    text=True,
)
rows = []
for line in out.strip().splitlines():
    idx_s, free_s, util_s = [p.strip() for p in line.split(",")]
    rows.append((int(free_s), -int(util_s), int(idx_s)))
rows.sort(reverse=True)
if len(rows) < need:
    raise SystemExit(f"Requested {need} GPUs, only {len(rows)} visible")
print(",".join(str(r[2]) for r in rows[:need]))
PY
}

ENV_NAME="${ENV_NAME:-robotwin}"
TASKS="${TASKS:-click_bell}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
EPISODES="${EPISODES:-1}"
SEED_START="${SEED_START:-100000}"
MAX_TURNS="${MAX_TURNS:-15}"
STEP_LIM="${STEP_LIM:-}"
AGENT="${AGENT:-vlm}"
MODE="${MODE:-direct}"
THINK_MODE="${THINK_MODE:-fast}"
POSITION_UNIT="${POSITION_UNIT:-${WM_POSITION_UNIT:-cm}}"
ROBOT_PROMPT_FILE="${ROBOT_PROMPT_FILE:-${WM_ROBOT_PROMPT_FILE:-}}"
MODEL_DIR="${MODEL_DIR:-}"
BASE_URL="${BASE_URL:-}"
MODEL_NAME="${MODEL_NAME:-}"
GPU="${GPU:-auto}"
TP="${TP:-1}"
PORT="${PORT:-30191}"
MEM_FRACTION="${MEM_FRACTION:-0.50}"
WS_URI="${WS_URI:-ws://127.0.0.1:10093}"
WM_URI="${WM_URI:-}"
REMOTE_URI="${REMOTE_URI:-ws://127.0.0.1:10096}"
ACTION_SPACE="${ACTION_SPACE:-joint_pos}"
OUT_DIR="${OUT_DIR:-}"
DRY_RUN=0
STARTUP_TIMEOUT="${WM_SGLANG_START_TIMEOUT:-600}"
EXTRA_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --ENV=*) ENV_NAME="${arg#*=}" ;;
        --TASKS=*) TASKS="${arg#*=}" ;;
        --TASK_CONFIG=*) TASK_CONFIG="${arg#*=}" ;;
        --EPISODES=*) EPISODES="${arg#*=}" ;;
        --SEED_START=*) SEED_START="${arg#*=}" ;;
        --MAX_TURNS=*) MAX_TURNS="${arg#*=}" ;;
        --STEP_LIM=*) STEP_LIM="${arg#*=}" ;;
        --AGENT=*) AGENT="${arg#*=}" ;;
        --MODE=*) MODE="${arg#*=}" ;;
        --THINK_MODE=*) THINK_MODE="${arg#*=}" ;;
        --POSITION_UNIT=*) POSITION_UNIT="${arg#*=}" ;;
        --ROBOT_PROMPT_FILE=*) ROBOT_PROMPT_FILE="${arg#*=}" ;;
        --MODEL_DIR=*) MODEL_DIR="${arg#*=}" ;;
        --BASE_URL=*) BASE_URL="${arg#*=}" ;;
        --MODEL_NAME=*|--MODEL=*) MODEL_NAME="${arg#*=}" ;;
        --GPU=*) GPU="${arg#*=}" ;;
        --TP=*) TP="${arg#*=}" ;;
        --PORT=*) PORT="${arg#*=}" ;;
        --MEM_FRACTION=*) MEM_FRACTION="${arg#*=}" ;;
        --WS_URI=*) WS_URI="${arg#*=}" ;;
        --WM_URI=*) WM_URI="${arg#*=}" ;;
        --REMOTE_URI=*) REMOTE_URI="${arg#*=}" ;;
        --ACTION_SPACE=*) ACTION_SPACE="${arg#*=}" ;;
        --OUT_DIR=*) OUT_DIR="${arg#*=}" ;;
        *) EXTRA_ARGS+=("$arg") ;;
    esac
done

AUTO_SERVE=0
if [[ "$AGENT" =~ ^(vlm|openai|sglang|vllm)$ && -z "$BASE_URL" ]]; then
    if [[ -n "$MODEL_DIR" ]]; then
        AUTO_SERVE=1
        BASE_URL="http://127.0.0.1:${PORT}/v1"
        [[ -z "$MODEL_NAME" ]] && MODEL_NAME=$(basename -- "$MODEL_DIR")
    else
        BASE_URL="http://127.0.0.1:30000/v1"
    fi
fi
MODEL_NAME="${MODEL_NAME:-Qwen3.5-9B}"

EVAL_ARGS=(
    -m wmllm.eval sim-closed-loop
    --env "$ENV_NAME"
    --tasks "$TASKS"
    --task-config "$TASK_CONFIG"
    --episodes-per-task "$EPISODES"
    --seed-start "$SEED_START"
    --max-turns "$MAX_TURNS"
    --agent "$AGENT"
    --mode "$MODE"
    --think-mode "$THINK_MODE"
    --position-unit "$POSITION_UNIT"
    --base-url "${BASE_URL:-http://127.0.0.1:30000/v1}"
    --model-name "$MODEL_NAME"
    --ws-uri "$WS_URI"
    --remote-uri "$REMOTE_URI"
    --action-space "$ACTION_SPACE"
)
[[ -n "$STEP_LIM" ]] && EVAL_ARGS+=(--step-lim "$STEP_LIM")
[[ -n "$ROBOT_PROMPT_FILE" ]] && EVAL_ARGS+=(--robot-prompt-file "$ROBOT_PROMPT_FILE")
[[ -n "$WM_URI" ]] && EVAL_ARGS+=(--wm-uri "$WM_URI")
[[ -n "$OUT_DIR" ]] && EVAL_ARGS+=(--out-dir "$OUT_DIR")
EVAL_ARGS+=("${EXTRA_ARGS[@]}")

if (( AUTO_SERVE == 0 )); then
    export PYTHONPATH="${WM_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
    PY_BIN="python3"
    if [[ -n "${WM_VENV:-}" && -x "${WM_VENV}/bin/python" ]]; then
        PY_BIN="${WM_VENV}/bin/python"
    fi
    if (( DRY_RUN == 1 )); then
        log "Dry-run task command: $PY_BIN ${EVAL_ARGS[*]}"
        exit 0
    fi
    exec "$PY_BIN" "${EVAL_ARGS[@]}"
fi

RESOLVED_GPUS="$GPU"
if [[ "$RESOLVED_GPUS" == "auto" ]]; then
    if (( DRY_RUN == 1 )); then
        RESOLVED_GPUS="0"
    else
        RESOLVED_GPUS=$(select_idle_gpus "$TP")
    fi
fi

SGLANG_ARGS=(
    -u -m sglang.launch_server
    --model-path "$MODEL_DIR"
    --served-model-name "$MODEL_NAME"
    --host 127.0.0.1
    --port "$PORT"
    --tp-size "$TP"
    --mem-fraction-static "$MEM_FRACTION"
    --disable-cuda-graph
    --trust-remote-code
)

if (( DRY_RUN == 1 )); then
    log "Dry-run SGLang server (CUDA_VISIBLE_DEVICES=$RESOLVED_GPUS): python ${SGLANG_ARGS[*]}"
    log "Dry-run task command: python ${EVAL_ARGS[*]}"
    exit 0
fi

[[ -d "$MODEL_DIR" ]] || fail "MODEL_DIR does not exist: $MODEL_DIR"
export WM_RUNTIME_PROFILE="${WM_RUNTIME_PROFILE:-areal}"
source "$WM_ROOT/scripts/env/wm_env.sh"
wm_stage_areal_local
wm_set_cuda_library_path
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONPATH="${WM_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

SERVER_LOG="${TMPDIR:-/tmp}/wmllm_run_sglang_${PORT}.log"
rm -f -- "$SERVER_LOG"
trap cleanup EXIT INT TERM HUP

log "Starting temporary SGLang on GPU(s)=$RESOLVED_GPUS port=$PORT model=$MODEL_DIR (log: $SERVER_LOG)"
setsid env CUDA_VISIBLE_DEVICES="$RESOLVED_GPUS" no_proxy=127.0.0.1,localhost \
    "$WM_VENV/bin/python" "${SGLANG_ARGS[@]}" >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

elapsed=0
ready=0
while (( elapsed < STARTUP_TIMEOUT )); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        tail -n 50 "$SERVER_LOG" >&2 || true
        fail "SGLang server startup failed"
    fi
    if curl -sf --noproxy "*" "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        ready=1
        log "SGLang ready after ${elapsed}s."
        break
    fi
    sleep 2
    elapsed=$(( elapsed + 2 ))
done
(( ready == 1 )) || { tail -n 50 "$SERVER_LOG" >&2 || true; fail "SGLang health check timed out"; }

"$WM_VENV/bin/python" "${EVAL_ARGS[@]}"
