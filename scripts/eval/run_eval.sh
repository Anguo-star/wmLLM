#!/usr/bin/env bash
# Unified standalone evaluation launcher for wmLLM.
# Supports three execution modes:
#   1. Auto-serve local checkpoint via temporary SGLang or vLLM (--MODEL_DIR=/path/to/model)
#   2. Connect to an existing vLLM/SGLang/OpenAI endpoint (--BASE_URL=http://.../v1)
#   3. Pure-CPU deterministic baseline / self-test (--POLICY=oracle|all_wait)
set -euo pipefail

entry_file=$(realpath -- "${BASH_SOURCE[0]}")
WM_ROOT="${WM_ROOT:-$(cd -- "$(dirname -- "$entry_file")/../.." && pwd -P)}"
export WM_ROOT
if [[ -d "$WM_ROOT/.wm_runtime/envs" && -z ${WM_RUNTIME:-} ]]; then
    export WM_RUNTIME="$WM_ROOT/.wm_runtime"
fi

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
  # 1. One-command local model/checkpoint evaluation (starts and stops the selected backend):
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
  --MANIFEST=PATH           TaskSpec JSONL for action evaluation.
  --SUITE=vqa-benchmarks    Run VQA tasks via the selected backend or an existing endpoint. Requires --OUT_DIR.
                            WM_BENCHMARK_PYTHON selects the lmms-eval interpreter.
  --OUT_DIR=PATH            Directory for predictions.jsonl / summary.json / badcases.html.
  --MODEL_DIR=PATH          Local HuggingFace model or SFT/RL checkpoint to auto-serve.
  --BASE_URL=URL            Existing OpenAI-compatible /v1 endpoint (skips local server startup).
  --MODEL=NAME              Model identifier sent in API requests (default: basename of MODEL_DIR).
  --POLICY=openai|all_wait|oracle
  --GPU=auto|ID[,ID...]     GPU selection for a local server (default: auto picks idle GPU).
  --TP=N                    Tensor parallel size when auto-serving (default: 1).
  --PORT=PORT               Local port for temporary inference server (default: 30189).
  --MEM_FRACTION=FLOAT      Set the selected engine memory fraction (default: engine default).
  --BACKEND=sglang|vllm     Inference server for local checkpoints (default: sglang).
  --SERVER_ARG=VALUE        Append one backend CLI argument; repeat for each token.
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
    stop_server
    exit "$rc"
}

stop_server() {
    local i
    if [[ -n "$SERVER_PID" ]] && kill -0 -- "-$SERVER_PID" 2>/dev/null; then
        log "Shutting down temporary inference server (PID=$SERVER_PID)..."
        # Give the server time to release its engine workers before training restores CUDA state.
        kill -TERM "$SERVER_PID" 2>/dev/null
        for ((i=0; i<80; i++)); do
            kill -0 -- "-$SERVER_PID" 2>/dev/null || break
            sleep 0.25
        done
        kill -KILL -- "-$SERVER_PID" 2>/dev/null
    fi
    if [[ -n "$SERVER_PID" ]]; then wait "$SERVER_PID" 2>/dev/null; fi
    SERVER_PID=""
}

select_idle_gpus() {
    local count="$1"
    command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi not found; specify --GPU explicitly or use --BASE_URL"
    python3 - "$count" <<'PY'
import subprocess, sys
count = sys.argv[1]
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
    text=True,
)
rows = []
for line in out.strip().splitlines():
    idx_s, free_s, util_s = [p.strip() for p in line.split(",")]
    rows.append((int(free_s), -int(util_s), int(idx_s)))
rows.sort(reverse=True)
need = len(rows) if count == "all" else int(count)
if not rows or len(rows) < need:
    raise SystemExit(f"Requested {need} GPUs, only {len(rows)} visible")
picked = [str(r[2]) for r in rows[:need]]
print(",".join(picked))
PY
}

main() {
    local suite="fineart-offline" backend="sglang" listen_host=127.0.0.1 ready_file="" router_config=""
    local manifest="" out_dir="" model_dir="" base_url="" model_name=""
    local policy="openai" gpu="auto" tp="" port=30189 mem_fraction=""
    local concurrency=8 think_mode="fast" position_unit="cm" dry_run=0
    local startup_timeout="${WM_SGLANG_START_TIMEOUT:-600}"
    local -a extra_args=() server_options=()

    while (( $# )); do
        case "$1" in
            -h|--help) usage; return 0 ;;
            --dry-run) dry_run=1 ;;
            --LISTEN_HOST=*) listen_host="${1#*=}" ;;
            --READY_FILE=*) ready_file="${1#*=}" ;;
            --ROUTER_CONFIG=*) router_config="${1#*=}" ;;
            --BACKEND=*|--backend=*) backend="${1#*=}" ;;
            --SERVER_ARG=*) server_options+=("${1#*=}") ;;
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

    # Health checks and the scorer must follow explicit native endpoint settings.
    local option key value i typed_bool=0
    for ((i=0; i<${#server_options[@]}; i++)); do
        option=${server_options[i]}
        if [[ "$option" == --*=true || "$option" == --*=false ]]; then typed_bool=1; fi
        key=${option%%=*}
        if [[ $option == *=* ]]; then value=${option#*=}; else value=${server_options[i+1]:-}; fi
        case "$key" in
            --host) listen_host=$value ;;
            --port) port=$value ;;
            --served-model-name) model_name=$value ;;
        esac
    done
    local connect_host=$listen_host
    if [[ $connect_host == 0.0.0.0 ]]; then connect_host=127.0.0.1; fi
    if [[ "$suite" != vqa-benchmarks && -z "$manifest" ]]; then fail "--MANIFEST is required (see --help)"; fi

    local auto_serve=0
    if [[ "$policy" == "openai" && -z "$base_url" ]]; then
        [[ -n "$model_dir" ]] || fail "Specify either --MODEL_DIR (auto-serve), --BASE_URL (existing server), or --POLICY=oracle|all_wait"
        auto_serve=1
        base_url="http://${connect_host}:${port}/v1"
        if [[ -z "$model_name" ]]; then
            model_name=$(basename -- "$model_dir")
        fi
    fi
    model_name="${model_name:-Qwen3.5-9B}"

    local -a eval_args=(-m wmllm.eval "$suite" --model "$model_name" --concurrency "$concurrency")
    local vqa_python=""
    local -a score_env=()
    if [[ "$suite" == vqa-benchmarks ]]; then
        [[ "$policy" == openai && -n "$out_dir" ]] || fail "vqa-benchmarks requires an endpoint or model and --OUT_DIR"
        local shared_root="${WM_AG_DATA:-$WM_ROOT/../..}"
        local runtime="${RUNTIME_DIR:-${WM_RUNTIME:-$shared_root/wm_runtime}}"
        vqa_python="${WM_BENCHMARK_PYTHON:-$runtime/envs/vqa-eval-py312/bin/python}"
        # The CPU scorer ships its own torch libraries. The serving process uses CUDA.
        score_env=(env -u LD_LIBRARY_PATH -u PYTHONHOME "PYTHONPATH=$WM_ROOT" PYTHONNOUSERSITE=1 SETUPTOOLS_USE_DISTUTILS=local)
        eval_args+=(--data-dir "${WM_VQA_DATA_DIR:-${DATA_DIR:-$shared_root/data}/vqa_benchmarks}")
    else
        eval_args+=(--manifest "$manifest" --policy "$policy" --think-mode "$think_mode" --position-unit "$position_unit")
    fi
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
        if [[ -n "$vqa_python" ]]; then py_bin="$vqa_python"; fi
        if (( dry_run == 1 )); then
            log "Dry-run eval command: $py_bin ${eval_args[*]}"
            return 0
        fi
        exec "${score_env[@]}" "$py_bin" "${eval_args[@]}"
    fi

    local resolved_gpus="$gpu"
    if [[ "$resolved_gpus" == "auto" ]]; then
        if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
            resolved_gpus=$CUDA_VISIBLE_DEVICES
        elif (( dry_run == 1 )); then
            resolved_gpus="0"
        else
            local gpu_count=${tp:-1}
            # A native backend can combine TP, PP and DP. Let it choose the
            # count from devices ordered by available memory when no mask is set.
            if (( ${#server_options[@]} )); then gpu_count=all; fi
            resolved_gpus=$(select_idle_gpus "$gpu_count")
        fi
    fi

    local -a server_args
    case "$backend" in
        sglang)
            server_args=(-u -m sglang.launch_server --model-path "$model_dir")
            if [[ -n "$tp" ]]; then server_args+=(--tp-size "$tp"); fi
            if [[ -n "$mem_fraction" ]]; then server_args+=(--mem-fraction-static "$mem_fraction"); fi ;;
        vllm)
            server_args=(-u -m vllm.entrypoints.openai.api_server --model "$model_dir")
            if [[ -n "$tp" ]]; then server_args+=(--tensor-parallel-size "$tp"); fi
            if [[ -n "$mem_fraction" ]]; then server_args+=(--gpu-memory-utilization "$mem_fraction"); fi ;;
        *) fail "Unknown evaluation backend: $backend" ;;
    esac
    server_args+=(--served-model-name "$model_name" --host "$listen_host" --port "$port" "${server_options[@]}")

    if (( typed_bool )) || [[ -n ${WM_EVAL_CONTROL_TOKEN:-} ]]; then
        server_args=(-u -m wmllm.eval.serving "${server_args[@]:2}")
    fi
    local health_path=/health
    if [[ -n "$router_config" ]]; then
        server_args=(-u -c 'from litellm import run_server; run_server()' --config "$router_config" --host 127.0.0.1 --port "$port")
        health_path=/v1/models
        backend=router
        export LITELLM_LOCAL_MODEL_COST_MAP=True LITELLM_TELEMETRY=False
        unset ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy
    fi
    if (( dry_run == 1 )); then
        log "Dry-run $backend server (CUDA_VISIBLE_DEVICES=$resolved_gpus): python ${server_args[*]}"
        log "Dry-run eval command: python ${eval_args[*]}"
        return 0
    fi

    [[ -d "$model_dir" ]] || fail "MODEL_DIR does not exist: $model_dir"
    export WM_RUNTIME_PROFILE="${WM_RUNTIME_PROFILE:-areal}"
    local shared_runtime=${RUNTIME_DIR:-${WM_RUNTIME:-${WM_AG_DATA:-$WM_ROOT/../..}/wm_runtime}}
    local server_python=${WM_EVAL_SERVER_PYTHON:-} bundle=""
    # Online installations include LiteLLM in the CPU scorer. Legacy bundles use AReaL.
    if [[ -n "$router_config" && -n "$vqa_python" ]] && grep -qs '^uv-' "${vqa_python%/bin/python}/.wm-ready"; then
        export WM_VENV="${vqa_python%/bin/python}"
    elif [[ -z "$router_config" && -z "$server_python" ]]; then
        if [[ -f "$model_dir/config.json" ]] && grep -Eq '"model_type"[[:space:]]*:[[:space:]]*"qwen4_moe"' "$model_dir/config.json"; then
            bundle="$backend-qwen4-py312"
            export WM_VENV="$shared_runtime/envs/$bundle"
        elif [[ $backend == vllm ]]; then
            server_python="$shared_runtime/envs/vllm-py312/bin/python"
        fi
    fi
    if [[ -z "$router_config" && -n "$server_python" ]]; then
        [[ -x "$server_python" ]] || fail "Missing $backend interpreter: $server_python"
        export WM_VENV="$(cd -- "$(dirname -- "$server_python")/.." && pwd -P)"
    fi
    source "$WM_ROOT/scripts/env/wm_env.sh"
    if [[ -n "$bundle" ]]; then
        wm_stage_local "$bundle"
        [[ -x "$WM_VENV/bin/python" ]] || fail "Missing $bundle. Check $WM_RUNTIME/overlays and local disk space."
    else
        wm_stage_areal_local
    fi
    wm_set_cuda_library_path
    export PYTHONUNBUFFERED=1
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
    export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
    export PYTHONPATH="$WM_ROOT${PYTHONPATH:+:$PYTHONPATH}"

    local eval_python="$WM_VENV/bin/python"
    if [[ "$suite" == vqa-benchmarks ]]; then
        eval_python="$vqa_python"
        [[ -x "$eval_python" ]] || fail "Missing VQA interpreter: $eval_python (see scripts/env/setup_vqa_eval_env.sh)"
    fi
    local server_log="${TMPDIR:-/tmp}/wmllm_eval_${backend}_${port}.log"
    rm -f -- "$server_log"
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    trap 'exit 129' HUP

    local elapsed=0 ready=0 retried=0
    while (( elapsed < startup_timeout )); do
        if [[ -z "$SERVER_PID" ]]; then
            log "Starting temporary $backend on GPU(s)=$resolved_gpus port=$port model=$model_dir (log: $server_log)"
            (umask 077; exec setsid env CUDA_VISIBLE_DEVICES="$resolved_gpus" no_proxy=127.0.0.1,localhost \
                "$WM_VENV/bin/python" "${server_args[@]}" >"$server_log" 2>&1) &
            SERVER_PID=$!
        fi
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            # SGLang releases its internal DP ports before the schedulers bind them.
            if [[ $backend == sglang && $retried == 0 ]] && grep -q 'DistNetworkError: .*EADDRINUSE' "$server_log"; then
                log "SGLang distributed port conflict. Retrying once within the startup timeout."
                stop_server || true
                mv -- "$server_log" "$server_log.first"
                retried=1
                continue
            fi
            log "$backend exited prematurely. Last 50 log lines:"
            tail -n 50 "$server_log" >&2 || true
            fail "$backend server startup failed"
        fi
        if curl -sf --noproxy "*" "http://${connect_host}:${port}${health_path}" >/dev/null 2>&1; then
            ready=1
            log "$backend ready after ${elapsed}s."
            break
        fi
        sleep 2
        elapsed=$(( elapsed + 2 ))
    done

    if (( ready == 0 )); then
        log "Timed out after ${startup_timeout}s waiting for $backend. Last 50 log lines:"
        tail -n 50 "$server_log" >&2 || true
        fail "$backend health check timed out"
    fi

    if [[ -n "$ready_file" ]]; then
        printf '%s\n' "$base_url" "$model_name" > "$ready_file.tmp"
        mv -- "$ready_file.tmp" "$ready_file"
        wait "$SERVER_PID"
        return
    fi
    "${score_env[@]}" "$eval_python" "${eval_args[@]}"
}

# Parse exit with main so Bash cannot read a changed script tail after scoring.
main "$@"; exit "$?"
