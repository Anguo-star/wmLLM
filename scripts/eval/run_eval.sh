#!/usr/bin/env bash
# Unified standalone evaluation launcher for wmLLM.
# Supports three execution modes:
#   1. Auto-serve local checkpoint via temporary SGLang (--MODEL_DIR=/path/to/model)
#   2. Connect to an existing vLLM/SGLang/OpenAI endpoint (--BASE_URL=http://.../v1)
#   3. Pure-CPU deterministic baseline / self-test (--POLICY=oracle|all_wait)
set -euo pipefail

entry_file=$(realpath -- "${BASH_SOURCE[0]}")
WM_ROOT="${WM_ROOT:-$(cd -- "$(dirname -- "$entry_file")/../.." && pwd -P)}"
export WM_ROOT

SERVER_PID=""

log() {
    printf '[wm-eval] %s\n' "$*"
}

fail() {
    printf '[wm-eval] ERROR: %s\n' "$*" >&2
    exit 1
}

usage() {
    cat <<'HELP'
Usage:
  # 1. One-command local model/checkpoint evaluation (auto-starts & cleans up SGLang):
  bash scripts/eval/run_eval.sh \
    --MODEL_DIR=/path/to/Qwen3.5-9B \
    --MANIFEST=/path/to/val.jsonl \
    --OUT_DIR=/path/to/eval_out [--GPU=auto] [--TP=1] [--CONCURRENCY=8]

  # 2. Evaluate against an already-running vLLM / SGLang / remote OpenAI server:
  bash scripts/eval/run_eval.sh \
    --BASE_URL=http://127.0.0.1:30000/v1 --MODEL=Qwen3.5-9B \
    --MANIFEST=/path/to/val.jsonl --OUT_DIR=/path/to/eval_out

  # 3. Pure-CPU self-test or zero-motion baseline (no GPU / server required):
  bash scripts/eval/run_eval.sh \
    --POLICY=oracle --MANIFEST=/path/to/val.jsonl [--OUT_DIR=/path/to/oracle_out]

Options:
  --SUITE=fineart-offline   Evaluation suite name (default: fineart-offline).
  --MANIFEST=PATH           TaskSpec JSONL manifest path (required).
  --OUT_DIR=PATH            Directory for predictions.jsonl / summary.json / badcases.html.
  --MODEL_DIR=PATH          Local HuggingFace model or SFT/RL checkpoint to auto-serve with SGLang.
  --BASE_URL=URL            Existing OpenAI-compatible /v1 endpoint (skips local SGLang startup).
  --MODEL=NAME              Model identifier sent in API requests (default: basename of MODEL_DIR).
  --POLICY=openai|all_wait|oracle
  --GPU=auto|ID[,ID...]     GPU selection for auto-served SGLang (default: auto picks idle GPU).
  --TP=N                    Tensor parallel size when auto-serving (default: 1).
  --PORT=PORT               Local port for temporary SGLang server (default: 30189).
  --MEM_FRACTION=FLOAT      SGLang --mem-fraction-static (default: 0.50).
  --CONCURRENCY=N           Parallel evaluation worker threads (default: 8).
  --THINK_MODE=fast|slow_short|slow_free|slow
  --POSITION_UNIT=cm|mm
  --dry-run                 Print resolved server and evaluation commands without executing.
HELP
}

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
picked = [str(r[2]) for r in rows[:need]]
print(",".join(picked))
PY
}

main() {
    local suite="fineart-offline"
    local manifest="" out_dir="" model_dir="" base_url="" model_name=""
    local policy="openai" gpu="auto" tp=1 port=30189 mem_fraction="0.50"
    local concurrency=8 think_mode="fast" position_unit="cm" dry_run=0
    local startup_timeout="${WM_SGLANG_START_TIMEOUT:-600}"
    local -a extra_args=()

    while (( $# )); do
        case "$1" in
            -h|--help) usage; return 0 ;;
            --dry-run) dry_run=1 ;;
            --SUITE=*|--suite=*) suite="${1#*=}" ;;
            --MANIFEST=*|--manifest=*) manifest="${1#*=}" ;;
            --OUT_DIR=*|--out_dir=*|--out-dir=*) out_dir="${1#*=}" ;;
            --MODEL_DIR=*|--model_dir=*|--model-dir=*) model_dir="${1#*=}" ;;
            --BASE_URL=*|--base_url=*|--base-url=*) base_url="${1#*=}" ;;
            --MODEL=*|--model=*) model_name="${1#*=}" ;;
            --POLICY=*|--policy=*) policy="${1#*=}" ;;
            --GPU=*|--gpu=*) gpu="${1#*=}" ;;
            --TP=*|--tp=*) tp="${1#*=}" ;;
            --PORT=*|--port=*) port="${1#*=}" ;;
            --MEM_FRACTION=*|--mem_fraction=*) mem_fraction="${1#*=}" ;;
            --CONCURRENCY=*|--concurrency=*) concurrency="${1#*=}" ;;
            --THINK_MODE=*|--think_mode=*|--think-mode=*) think_mode="${1#*=}" ;;
            --POSITION_UNIT=*|--position_unit=*|--position-unit=*) position_unit="${1#*=}" ;;
            --) shift; extra_args+=("$@"); break ;;
            *) extra_args+=("$1") ;;
        esac
        shift
    done

    [[ -n "$manifest" ]] || fail "--MANIFEST is required (see --help)"

    local auto_serve=0
    if [[ "$policy" == "openai" && -z "$base_url" ]]; then
        [[ -n "$model_dir" ]] || fail "Specify either --MODEL_DIR (auto-serve), --BASE_URL (existing server), or --POLICY=oracle|all_wait"
        auto_serve=1
        base_url="http://127.0.0.1:${port}/v1"
        if [[ -z "$model_name" ]]; then
            model_name=$(basename -- "$model_dir")
        fi
    fi
    model_name="${model_name:-Qwen3.5-9B}"

    local -a eval_args=(
        -m wmllm.eval "$suite"
        --manifest "$manifest"
        --policy "$policy"
        --model "$model_name"
        --think-mode "$think_mode"
        --position-unit "$position_unit"
        --concurrency "$concurrency"
    )
    if [[ -n "$out_dir" ]]; then
        eval_args+=(--out-dir "$out_dir")
    fi
    if [[ "$policy" == "openai" ]]; then
        eval_args+=(--base-url "$base_url")
    fi
    eval_args+=("${extra_args[@]}")

    if (( auto_serve == 0 )); then
        export PYTHONPATH="$WM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
        local py_bin="python3"
        if [[ -n "${WM_VENV:-}" && -x "${WM_VENV}/bin/python" ]]; then
            py_bin="${WM_VENV}/bin/python"
        fi
        if (( dry_run == 1 )); then
            log "Dry-run eval command: $py_bin ${eval_args[*]}"
            return 0
        fi
        exec "$py_bin" "${eval_args[@]}"
    fi

    local resolved_gpus="$gpu"
    if [[ "$resolved_gpus" == "auto" ]]; then
        if (( dry_run == 1 )); then
            resolved_gpus="0"
        else
            resolved_gpus=$(select_idle_gpus "$tp")
        fi
    fi

    local -a sglang_args=(
        -u -m sglang.launch_server
        --model-path "$model_dir"
        --served-model-name "$model_name"
        --host 127.0.0.1
        --port "$port"
        --tp-size "$tp"
        --mem-fraction-static "$mem_fraction"
        --disable-cuda-graph
        --trust-remote-code
    )

    if (( dry_run == 1 )); then
        log "Dry-run SGLang server (CUDA_VISIBLE_DEVICES=$resolved_gpus): python ${sglang_args[*]}"
        log "Dry-run eval command: python ${eval_args[*]}"
        return 0
    fi

    [[ -d "$model_dir" ]] || fail "MODEL_DIR does not exist: $model_dir"
    export WM_RUNTIME_PROFILE="${WM_RUNTIME_PROFILE:-areal}"
    source "$WM_ROOT/scripts/env/wm_env.sh"
    wm_stage_areal_local
    wm_set_cuda_library_path
    export PYTHONUNBUFFERED=1
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
    export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
    export PYTHONPATH="$WM_ROOT${PYTHONPATH:+:$PYTHONPATH}"

    local server_log="${TMPDIR:-/tmp}/wmllm_eval_sglang_${port}.log"
    rm -f -- "$server_log"
    trap cleanup EXIT INT TERM HUP

    log "Starting temporary SGLang on GPU(s)=$resolved_gpus port=$port model=$model_dir (log: $server_log)"
    setsid env CUDA_VISIBLE_DEVICES="$resolved_gpus" no_proxy=127.0.0.1,localhost \
        "$WM_VENV/bin/python" "${sglang_args[@]}" >"$server_log" 2>&1 &
    SERVER_PID=$!

    local elapsed=0
    local ready=0
    while (( elapsed < startup_timeout )); do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            log "SGLang exited prematurely. Last 50 log lines:"
            tail -n 50 "$server_log" >&2 || true
            fail "SGLang server startup failed"
        fi
        if curl -sf --noproxy "*" "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
            ready=1
            log "SGLang ready after ${elapsed}s."
            break
        fi
        sleep 2
        elapsed=$(( elapsed + 2 ))
    done

    if (( ready == 0 )); then
        log "Timed out after ${startup_timeout}s waiting for SGLang. Last 50 log lines:"
        tail -n 50 "$server_log" >&2 || true
        fail "SGLang health check timed out"
    fi

    "$WM_VENV/bin/python" "${eval_args[@]}"
}

main "$@"
