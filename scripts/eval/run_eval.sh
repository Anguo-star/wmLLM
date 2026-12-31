#!/usr/bin/env bash
# One benchmark supervisor per CCE/Volcano node. WM_EVAL_OUTPUT must be shared.
set -euo pipefail
entry_file=$(realpath -- "${BASH_SOURCE[0]}")
server_args=()
recipe_env=()
recipe_args=()
servers=()
groups=()
endpoints=()
scratch=
client=
tee_pid=
recipe_dir=
dry=0
startup=0

fail() { printf '[benchmark] %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'HELP'
bash scripts/eval/run_eval.sh --EVAL_CONFIG=configs/eval/base/qwen3_8_27b.yaml --dry-run
bash scripts/eval/run_eval.sh --EVAL_CONFIG=configs/eval/sft/fast_action/v9_qwen3_8_27b_sft3000.yaml --SAVE_VIDEOS=true --dry-run
bash scripts/eval/run_eval.sh --EVAL_CONFIG configs/eval/template.yaml --ENABLE_THINKING=false
bash scripts/eval/run_eval.sh --MODEL_DIR=/checkpoint --TP=2 --RUN_KEY=trial --COLLECTION=open-lite
bash scripts/eval/run_eval.sh --MODEL_DIR=/checkpoint --TP=2 --RUN_KEY=trial -- suite lite
bash scripts/eval/run_eval.sh --MODEL_DIR=/checkpoint --RUN_KEY=trial -- suite track-b
bash scripts/eval/run_eval.sh --BASE_URL=http://localhost:8000/v1 --MODEL=name -- run erqa --all
bash scripts/eval/run_eval.sh --dry-run --MODEL_DIR=/checkpoint --SERVE_MODE=single -- suite open-full
bash scripts/eval/run_eval.sh --startup-check

Use the same --RUN_KEY or --RUN_ID and shared WM_EVAL_OUTPUT on all nodes.
With --EVAL_CONFIG, use --ITER=400 to select one checkpoint or --ITERS=400,800,2000 to override the list.
Rank 0 exports missing Swift FSDP2 checkpoints to HF before evaluation. --dry-run only previews.
An iters list runs in order on all nodes with automatic run keys. Omit --RUN_KEY and --RUN_ID.
--GPU=0,1,... --WORKERS_PER_NODE=N --BACKEND=sglang|vllm --SERVE_MODE=auto|tp_pool|single|none
--SAVE_TRAJECTORIES=true|false --SAVE_VIDEOS=true|false --SAVE_LOGS=true|false
--MEM_FRACTION=F --SERVER_ARG=TOKEN (repeatable) --STAGGER_SECONDS=S --MIN_FREE_GPU_MB=MB
--CODE_DIR --DOWNLOAD_DIR --DATA_DIR --MODELS_DIR --RUNTIME_DIR --WM_RUNTIME --WM_VENV accept path overrides.

Standalone FineART / VQA:
bash scripts/eval/run_eval.sh --MANIFEST=val.jsonl --POLICY=oracle --dry-run
bash scripts/eval/run_eval.sh --MANIFEST=val.jsonl --MODEL_DIR=/checkpoint --OUT_DIR=/results
bash scripts/eval/run_eval.sh --SUITE=vqa-benchmarks --MODEL_DIR=/checkpoint --OUT_DIR=/results -- --tasks erqa
--POLICY=openai|oracle|all_wait --CONCURRENCY=8 --THINK_MODE=fast|slow_short|slow_free|slow --POSITION_UNIT=cm|mm
Use --BASE_URL=URL --MODEL=NAME for an existing endpoint. For serving only, see python -m wmllm.serving --help.
HELP
}

configure_platform() {
    local platform_entry=${run_shell_script:-}
    export WM_PLATFORM_LAUNCH=0
    [[ -n $platform_entry ]] || return 0
    if [[ $platform_entry != /* && ! $platform_entry -ef $entry_file ]]; then
        platform_entry="${work_dir:-$PWD}/$platform_entry"
    fi
    [[ $platform_entry -ef $entry_file ]] || return 0
    export WM_PLATFORM_LAUNCH=1
    unset GLOO_SOCKET_IFNAME NCCL_SOCKET_IFNAME NCCL_IB_GID_INDEX NCCL_IB_TC
    unset NCCL_IB_HCA NCCL_DEBUG NCCL_P2P_LEVEL NCCL_IB_DISABLE NCCL_IBEXT_DISABLE
    unset NCCL_TIMEOUT NCCL_P2P_DISABLE NCCL_NET_GDR_LEVEL
}

detect_topology() {
    local worker_hosts=${VC_WORKER_HOSTS:-}
    local -a hosts
    export NNODES="${NNODES:-${MA_NUM_HOSTS:-1}}"
    if [[ $NNODES != 1 && -z ${NODE_RANK:-}${VC_TASK_INDEX:-} ]]; then
        fail 'Multi-node runs require NODE_RANK or VC_TASK_INDEX'
    fi
    export NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:-0}}"
    export MASTER_PORT="${MASTER_PORT:-${VC_MASTER_PORT:-29500}}"
    [[ $NNODES =~ ^[1-9][0-9]*$ ]] || fail 'NNODES must be a positive integer'
    [[ $NODE_RANK =~ ^(0|[1-9][0-9]*)$ ]] && (( NODE_RANK < NNODES )) || fail 'Invalid NODE_RANK'
    [[ $MASTER_PORT =~ ^[1-9][0-9]*$ ]] && (( MASTER_PORT <= 65535 )) || fail 'Invalid MASTER_PORT'
    worker_hosts=${worker_hosts//[[:space:]]/}
    if [[ -n $worker_hosts ]]; then
        [[ $worker_hosts != ,* && $worker_hosts != *, && $worker_hosts != *,,* ]] ||
            fail 'VC_WORKER_HOSTS must be a comma-separated list of nonempty hosts'
        IFS=, read -r -a hosts <<< "$worker_hosts"
        (( NNODES == 1 || ${#hosts[@]} == NNODES )) || fail 'VC_WORKER_HOSTS count must match NNODES'
    elif (( NNODES > 1 )) && [[ -z ${MASTER_ADDR:-} ]]; then
        fail 'Provide VC_WORKER_HOSTS or MASTER_ADDR for multi-node evaluation'
    fi
    export MASTER_ADDR="${MASTER_ADDR:-${hosts[0]:-127.0.0.1}}"
}

prepare_recipe() {
    local table row key value
    local -a flags=()
    if (( dry )); then flags+=(--dry-run)
    elif (( !startup )); then flags+=(--prepare-logs)
    fi
    table=$("$py" -m wmllm.eval.benchmarks.recipe "$EVAL_CONFIG" "${recipe_args[@]}" "${flags[@]}") || fail 'Invalid EVAL_CONFIG'
    while IFS= read -r row; do
        key=${row%%=*}
        value=${row#*=}
        case $key in
            @directory)
                recipe_dir=$value
                if (( dry || startup )); then printf '[benchmark] directory=%s\n' "$value"; fi ;;
            @arg) server_args+=("$value") ;;
            @summary) printf '[benchmark] %s\n' "$value" ;;
            WM_DOWNLOAD_DIR|WM_AG_DATA|DATA_DIR|WM_RUNTIME|RUNTIME_DIR|MODELS_DIR|CODE_DIR|WM_EVAL_OUTPUT|WM_VQA_DATA_DIR|WM_BENCHMARK_ERQA_DIR|WM_TRACK_B_BUNDLE)
                export "$row"
                if (( dry )); then printf '%s\n' "$row"; fi ;;
            WM_BENCHMARK_CHECKPOINT_IDENTITY|WM_BENCHMARK_SAVE_TRAJECTORIES|WM_BENCHMARK_SAVE_VIDEOS|WM_BENCHMARK_SAVE_LOGS|MODEL_DIR|MODEL|RUN_KEY|BACKEND|SERVE_MODE|TP|GPU|MEM_FRACTION|BASE_URL|WORKERS_PER_NODE|STAGGER_SECONDS|MIN_FREE_GPU_MB|WM_BENCHMARK_ENABLE_THINKING|WM_SGLANG_START_TIMEOUT)
                export "$row" ;;
            *) recipe_env+=("$row") ;;
        esac
    done <<< "$table"
}

select_python() {
    if [[ -n ${WM_VENV:-} ]]; then
        py="$WM_VENV/bin/python"
        return
    fi
    if [[ -n ${WM_BENCHMARK_PYTHON:-} ]]; then
        py="$WM_BENCHMARK_PYTHON"
        return
    fi
    local base=${RUNTIME_DIR:-${WM_RUNTIME:-}} candidate
    if [[ -z $base ]]; then
        if [[ -d "$CODE_DIR/.wm_runtime/envs" ]]; then
            base="$CODE_DIR/.wm_runtime"
        elif [[ -n ${download_dir:-} ]]; then
            base="$download_dir/wm_runtime"
        elif [[ -n ${WM_DOWNLOAD_DIR:-} ]]; then
            base="$WM_DOWNLOAD_DIR/wm_runtime"
        elif [[ -n ${WM_AG_DATA:-} ]]; then
            base="$WM_AG_DATA/wm_runtime"
        else
            base="$CODE_DIR/../../wm_runtime"
        fi
    fi
    base=$(cd -- "$base" 2>/dev/null && pwd -P || printf '%s' "$base")
    for candidate in vqa-eval-py312 swift-py311 swift-fp8-py312 areal-py312; do
        if [[ -x "$base/envs/$candidate/bin/python" ]]; then
            py="$base/envs/$candidate/bin/python"
            return
        fi
    done
    py=python3
}

sanitize_python_env() {
    unset PYTHONHOME
    if [[ ${SETUPTOOLS_USE_DISTUTILS:-} == stdlib ]]; then unset SETUPTOOLS_USE_DISTUTILS; fi
    export PYTHONNOUSERSITE=1
    local active_venv=${WM_VENV:-} resolved_py key path filtered
    local -a paths
    if [[ -z $active_venv ]]; then
        resolved_py=$(command -v "$py" 2>/dev/null || printf '%s' "$py")
        case $resolved_py in
            /usr/bin/python*|/usr/local/bin/python*) ;;
            */bin/python*) active_venv=${resolved_py%/bin/python*} ;;
        esac
    fi
    active_venv=${active_venv%/}
    # A foreign torch/lib can override the selected Python's native extensions.
    for key in LD_LIBRARY_PATH PYTHONPATH; do
        filtered=
        if [[ $key == PYTHONPATH ]]; then filtered=$WM_ROOT; fi
        IFS=: read -r -a paths <<< "${!key:-}"
        for path in "${paths[@]}"; do
            [[ -n $path && :$filtered: != *":$path:"* ]] || continue
            case $path in
                */site-packages|*/site-packages/*|*/dist-packages|*/dist-packages/*)
                    [[ -n $active_venv && ( $path == "$active_venv" || $path == "$active_venv/"* ) ]] || continue ;;
            esac
            filtered+=${filtered:+:}$path
        done
        if [[ -n $filtered ]]; then export "$key=$filtered"; else unset "$key"; fi
    done
}

prepare_runtime() {
    cd -- "${work_dir:-$PWD}"
    export CODE_DIR="${CODE_DIR:-${WM_ROOT:-${entry_file%/scripts/eval/*}}}"
    CODE_DIR=$(realpath -- "$CODE_DIR")
    export WM_ROOT="$CODE_DIR"
    select_python
    sanitize_python_env
    command -v "$py" >/dev/null || fail "Missing Python: $py"
    export WM_BENCHMARK_PYTHON="$(command -v "$py")"
    cd -- "$CODE_DIR"
    if [[ -n ${EVAL_CONFIG:-} ]]; then
        if [[ -n $download_dir ]]; then export WM_DOWNLOAD_DIR="$download_dir"; fi
        return
    fi
    local table row key value
    table=$("$py" - "$download_dir" "${entry_file%/scripts/eval/*}" <<'PYTHON'
import sys
from pathlib import Path
if not Path("wmllm/paths.py").is_file():
    sys.path.insert(0, sys.argv[2])
from wmllm.paths import path_environment, resolve_paths
for key, value in path_environment(resolve_paths(sys.argv[1] or None)).items():
    print(f"{key}={value}")
PYTHON
    ) || fail 'Invalid benchmark paths'
    while IFS= read -r row; do
        key=${row%%=*}
        value=${row#*=}
        case $key in
            WM_DOWNLOAD_DIR|DATA_DIR|WM_RUNTIME|RUNTIME_DIR|WM_VQA_DATA_DIR|WM_BENCHMARK_ERQA_DIR|WM_TRACK_B_BUNDLE)
                export "$key=$value" ;;
            *) fail 'Invalid path key' ;;
        esac
    done <<< "$table"
    export MODELS_DIR="${MODELS_DIR:-$WM_DOWNLOAD_DIR/models}"
    if (( dry )); then printf '%s\n' "$table"; fi
}

plan_servers() {
    TP=${TP:-1}
    BACKEND=${BACKEND:-sglang}
    SERVE_MODE=${SERVE_MODE:-auto}
    [[ $TP =~ ^[1-9][0-9]*$ ]] || fail 'Invalid TP'
    [[ $BACKEND == sglang || $BACKEND == vllm ]] || fail 'Invalid BACKEND'
    [[ $SERVE_MODE =~ ^(auto|tp_pool|single|none)$ ]] || fail 'Invalid SERVE_MODE'
    local mask=${GPU:-auto} i token flag
    if [[ $mask == auto ]]; then mask=${CUDA_VISIBLE_DEVICES:-}; fi
    if [[ -z $mask ]]; then
        for ((i=0; i<NPROC_PER_NODE; i++)); do gpus+=("$i"); done
    else
        [[ $mask =~ ^[a-zA-Z0-9_-]+(,[a-zA-Z0-9_-]+)*$ ]] || fail 'Invalid GPU list'
        IFS=, read -r -a gpus <<< "$mask"
        [[ $(printf '%s\n' "${gpus[@]}" | sort -u | wc -l) == ${#gpus[@]} ]] || fail 'Duplicate GPU'
    fi
    local count=${#gpus[@]}
    gpu_list=$(IFS=,; echo "${gpus[*]}")
    client_gpus=$gpu_list
    WORKERS_PER_NODE=${WORKERS_PER_NODE:-$count}
    [[ $WORKERS_PER_NODE =~ ^[1-9][0-9]*$ ]] || fail 'Invalid WORKERS_PER_NODE'
    if [[ -n ${BASE_URL:-} || -z ${MODEL_DIR:-} || $policy == reference || $policy == empty ]]; then
        SERVE_MODE=none
    elif [[ $SERVE_MODE == auto ]]; then
        SERVE_MODE=$("$py" - "$count" "$TP" "${args[0]}" "${args[1]}" "$protocol" <<'PY'
import sys
from wmllm.eval.benchmarks import registry
from wmllm.eval.benchmarks.collections import collection_requests
count, tp, op, name, protocol = sys.argv[1:]
items = collection_requests(name) if op == "suite" else [{"benchmark": name, "protocol": protocol or None}]
sim = any(registry.protocol(r["benchmark"], r.get("protocol")).kind == "simulation" for r in items)
print("tp_pool" if sim and int(count) >= int(tp) else "single")
PY
        )
    fi
    printf '[benchmark] SERVE_MODE=%s WORKERS_PER_NODE=%s GPU=%s TP=%s\n' "$SERVE_MODE" "$WORKERS_PER_NODE" "$gpu_list" "$TP"
    if [[ $SERVE_MODE == none ]]; then
        endpoints+=("${BASE_URL:-${WM_BENCHMARK_BASE_URL:-${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}}}")
        return
    fi
    for token in "${server_args[@]}"; do
        flag=${token%%=*}
        case "${flag//_/-}" in
            --host|--port|--served-model-name|--tp-size|--tensor-parallel-size|-tp|--tp|--model|--model-path)
                fail "Server option managed by launcher: $token" ;;
        esac
    done
    if [[ $SERVE_MODE == tp_pool ]]; then
        (( count >= TP )) || fail "TP exceeds selected GPUs"
        (( count % TP == 0 )) || fail "GPU count must be divisible by TP in tp_pool"
        # Keep servers contiguous. Give the first client slots one GPU from each server.
        local offset
        local -a slots=()
        for ((offset=0; offset<TP; offset++)); do
            for ((i=offset; i<count; i+=TP)); do slots+=("${gpus[i]}"); done
        done
        client_gpus=$(IFS=,; echo "${slots[*]}")
        for ((i=0; i<count; i+=TP)); do
            groups+=("$(IFS=,; echo "${gpus[*]:i:TP}")")
        done
    else
        groups+=("$gpu_list")
        local native
        native=$("$py" - "$BACKEND" "$count" "$TP" "${server_args[@]}" <<'PY'
import json, sys
from wmllm.serving import configure_eval_parallelism
backend, local, tp, *flags = sys.argv[1:]
args = ["--tensor-parallel-size", tp, *flags]
env = dict(NNODES="1", NPROC_PER_NODE=local, EVAL_BACKEND=backend, WM_EVAL_REUSE_SERVICE="false",
           WM_EVAL_BACKEND_ARGS=json.dumps({backend: args}))
configure_eval_parallelism(env)
print(env["WM_VQA_CONCURRENCY"])
print(*json.loads(env["WM_EVAL_BACKEND_ARGS"])[backend][len(args):], sep="\n")
PY
        )
        mapfile -t native_flags <<< "$native"
        export WM_VQA_CONCURRENCY=${native_flags[0]}
        server_args+=("${native_flags[@]:1}")
        echo "[benchmark] WM_VQA_CONCURRENCY=$WM_VQA_CONCURRENCY"
    fi
}

start_node_log() {
    local directory="$recipe_dir/logs" log stamp
    [[ -n $recipe_dir ]] || fail 'Missing recipe directory'
    mkdir -p -- "$directory"
    printf -v stamp 'node-%02d-%s' "$NODE_RANK" "$(date -u +%Y%m%dT%H%M%SZ)"
    log=$(mktemp -- "$directory/$stamp-XXXXXXXX.log")
    exec 3>&1 4>&2
    exec > >(tee -a -- "$log") 2>&1
    tee_pid=$!
    printf '[benchmark] log=%s\n' "$log"
}

cleanup() {
    local rc=$? pid
    trap - EXIT INT TERM HUP
    set +e
    if [[ -n $client ]]; then kill -TERM "$client" 2>/dev/null; fi
    for pid in "${servers[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null; done
    for pid in "${servers[@]}"; do wait "$pid" 2>/dev/null; done
    if [[ -n $client ]]; then wait "$client" 2>/dev/null; fi
    if [[ -n $scratch ]]; then rm -rf -- "$scratch"; fi
    if [[ -n $tee_pid ]]; then
        exec 1>&3 2>&4 3>&- 4>&-
        wait "$tee_pid" || { (( rc )) || rc=1; }
    fi
    exit "$rc"
}

serve() {
    local i port token ready deadline
    local -a cmd ports info
    if (( !dry )); then
        scratch=$(mktemp -d "${TMPDIR:-/tmp}/wm-benchmark.XXXXXXXX")
        # Reserve distinct ephemeral ports together, one per service.
        local available
        available=$("$py" -c 'import socket, sys
sockets = [socket.socket() for _ in range(int(sys.argv[1]))]
for s in sockets:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])' "${#groups[@]}")
        mapfile -t ports <<< "$available"
    fi
    for i in "${!groups[@]}"; do
        port=${ports[i]:-$((30189 + i))}
        ready="${scratch:-<tmp>}/ready-$i"
        cmd=("$py" -m wmllm.serving "--MODEL_DIR=$MODEL_DIR" "--MODEL=${MODEL#local:}"
             "--BACKEND=$BACKEND" "--GPU=${groups[i]}" "--TP=$TP" "--PORT=$port" --LISTEN_HOST=127.0.0.1
             "--READY_FILE=$ready")
        if [[ -n ${MEM_FRACTION:-} ]]; then cmd+=("--MEM_FRACTION=$MEM_FRACTION"); fi
        for token in "${server_args[@]}"; do cmd+=("--SERVER_ARG=$token"); done
        if (( dry )); then
            "$py" -c 'import shlex, sys; print("[benchmark] server", shlex.join(sys.argv[1:]))' "${cmd[@]}"
            endpoints+=("http://127.0.0.1:$port/v1")
        else
            if [[ ${WM_BENCHMARK_SAVE_LOGS:-} == true && -n ${recipe_dir:-} ]]; then
                cmd+=("--LOG_DIR=$recipe_dir/logs"
                      "--LOG_PREFIX=$(printf 'node-%02d-%s-%02d_' "${NODE_RANK:-0}" "$BACKEND" "$i")")
            fi
            if (( i == 0 )) && [[ ${WM_BENCHMARK_SAVE_LOGS:-} == true || -t 1 ]]; then
                cmd+=(--STREAM_STARTUP)
            fi
            setsid env -u WM_VENV -u WORLD_SIZE -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE -u GROUP_RANK \
                -u MASTER_ADDR -u MASTER_PORT -u NNODES -u NODE_RANK -u NPROC_PER_NODE "${recipe_env[@]}" "${cmd[@]}" &
            servers+=("$!")
        fi
    done
    deadline=$((SECONDS + ${WM_SGLANG_START_TIMEOUT:-600} + 120))
    for i in "${!servers[@]}"; do
        ready="$scratch/ready-$i"
        until [[ -s $ready ]]; do
            if ! kill -0 "${servers[i]}" 2>/dev/null; then
                wait "${servers[i]}" || exit "$?"
                fail "Server $i exited during startup"
            fi
            (( SECONDS < deadline )) || fail "Server $i startup timed out"
            sleep 0.25
        done
        mapfile -t info < "$ready"
        [[ ${info[0]} == http://127.0.0.1:*/v1 && ${info[1]:-} == "${MODEL#local:}" ]] || fail 'Invalid ready file'
        endpoints+=("${info[0]}")
    done
}

benchmark() {
    local key value i forwarded_key=0 identity=0 signature=0
    local download_dir= forwarded_model=0 policy= protocol= iters=${ITERS:-}
    local -a args=() gpus=()
    while (( $# )); do
        case $1 in
            --help|-h) usage; return ;;
            --dry-run) dry=1 ;;
            --startup-check) startup=1 ;;
            --) shift; args=("$@"); break ;;
            --SERVER_ARG=*) server_args+=("${1#*=}") ;;
            --*)
                key=${1%%=*}; key=${key#--}
                case $key in
                    NAME|ITER|ITERS) ;;
                    work_dir|run_shell_script|MA_NUM_HOSTS|MA_NUM_GPUS|ag_data|np|OUTPUT_DIR|LOG_DIR|wm_share|ag_models_nlp|END_POINT) ;;
                    SAVE_TRAJECTORIES|SAVE_VIDEOS|SAVE_LOGS|EVAL_CONFIG|ENABLE_THINKING|CODE_DIR|DOWNLOAD_DIR|DATA_DIR|MODELS_DIR|RUNTIME_DIR|WM_RUNTIME|WM_VENV|WORKERS_PER_NODE|MODEL_DIR|MODEL|BASE_URL|BACKEND|SERVE_MODE|TP|MEM_FRACTION|GPU|RUN_KEY|RUN_ID|COLLECTION|STAGGER_SECONDS|MIN_FREE_GPU_MB|NNODES|NODE_RANK|NPROC_PER_NODE|MASTER_ADDR|MASTER_PORT) ;;
                    *) fail "Unknown option $1. Use -- before run or suite." ;;
                esac
                if [[ $1 == *=* ]]; then value=${1#*=}; else shift; value=${1:-}; fi
                [[ -n $value && $value != --* ]] || fail "Missing value for $key"
                case $key in
                    NAME|ITER) recipe_args+=("--${key,,}=$value") ;;
                    ITERS) iters=$value ;;
                    MODEL) export MODEL="$value"; forwarded_model=1 ;;
                    SAVE_TRAJECTORIES|SAVE_VIDEOS|SAVE_LOGS)
                        [[ ${value,,} =~ ^(true|false)$ ]] || fail "Invalid $key"
                        export "WM_BENCHMARK_$key=${value,,}" ;;
                    DOWNLOAD_DIR) download_dir=$value ;;
                    RUNTIME_DIR|WM_RUNTIME) export RUNTIME_DIR="$value" WM_RUNTIME="$value" ;;
                    *) export "$key=$value" ;;
                esac ;;
            *) fail "Use -- before $1" ;;
        esac
        shift
    done
    if [[ -n $iters ]]; then recipe_args+=("--iters=$iters"); fi
    if [[ -n ${EVAL_CONFIG:-} ]]; then
        [[ -z ${COLLECTION:-} && ${#args[@]} == 0 ]] || fail 'EVAL_CONFIG conflicts with COLLECTION or -- run/suite'
        (( !${#server_args[@]} )) || fail 'Use serving.backend_args with EVAL_CONFIG'
        if (( forwarded_model )); then recipe_args+=(--model "$MODEL"); fi
        args=(recipe "$EVAL_CONFIG" "${recipe_args[@]}")
    elif (( ${#recipe_args[@]} )); then
        fail 'Use --NAME, --ITER and --ITERS with --EVAL_CONFIG'
    else
        forwarded_model=0
    fi
    if [[ -n ${ENABLE_THINKING:-} ]]; then
        [[ ${ENABLE_THINKING,,} =~ ^(true|false)$ ]] || fail 'Invalid ENABLE_THINKING'
        export WM_BENCHMARK_ENABLE_THINKING="${ENABLE_THINKING,,}"
    fi
    configure_platform
    detect_topology
    if (( dry || startup )); then export PYTHONDONTWRITEBYTECODE=1; fi
    prepare_runtime
    if [[ -n ${EVAL_CONFIG:-} ]]; then
        run_recipes
    else
        run_one
    fi
}

stop_batch() {
    trap '' INT TERM HUP
    if [[ -n $active ]]; then
        # Async Bash children may inherit SIGINT ignored. TERM runs their EXIT cleanup.
        kill -TERM "$active" 2>/dev/null || true
        wait "$active" 2>/dev/null || true
    fi
    exit "$1"
}

run_recipes() {
    local active= fd row index iteration snapshot rc
    local -a plan=() flags=() helper=("$py" -m wmllm.eval.benchmarks.recipe "$EVAL_CONFIG")
    trap 'stop_batch 130' INT
    trap 'stop_batch 143' TERM
    trap 'stop_batch 129' HUP
    if (( dry )); then
        flags+=(--dry-run)
    elif (( !startup )); then
        "${helper[@]}" "${recipe_args[@]}" --export-missing-hf &
        active=$!
        wait "$active" || return "$?"
        active=
        flags+=(--synchronize)
    fi
    # Keep the helper waitable so failed preflight cannot look like an empty plan.
    exec {fd}< <(exec "${helper[@]}" "${recipe_args[@]}" --plan-batch "${flags[@]}")
    active=$!
    mapfile -t plan <&"$fd"
    exec {fd}<&-
    local plan_rc=0
    wait "$active" || plan_rc=$?
    active=
    if (( plan_rc )); then return "$plan_rc"; fi
    if (( !${#plan[@]} )); then
        run_one
        return
    fi
    for row in "${plan[@]}"; do
        IFS=' ' read -r index iteration snapshot <<< "$row"
        [[ $index =~ ^[0-9]+$ && -n $snapshot ]] || fail 'Invalid batch plan'
        [[ $iteration =~ ^iter-[0-9]+$ || ( ${#plan[@]} == 1 && $iteration == base ) ]] || fail 'Invalid batch iteration'
        (
            if (( ${#plan[@]} > 1 )); then
                recipe_args+=("--iter=$iteration")
                args+=("--iter=$iteration" --batch-index "$index")
            fi
            recipe_args+=(--batch-snapshot "$snapshot")
            args+=(--batch-snapshot "$snapshot")
            run_one
        ) &
        active=$!
        rc=0
        wait "$active" || rc=$?
        active=
        if (( NNODES > 1 && !dry && !startup )); then
            local barrier_rc=0
            "${helper[@]}" --finish-batch "$snapshot" "$rc" &
            active=$!
            wait "$active" || barrier_rc=$?
            active=
            if (( !rc )); then rc=$barrier_rc; fi
        fi
        if (( rc )); then return "$rc"; fi
    done
}

run_one() {
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    trap 'exit 129' HUP
    if [[ -n ${EVAL_CONFIG:-} ]]; then prepare_recipe; fi
    # An offline preview with no allocation can still describe one complete TP group.
    if (( dry )) && [[ -z ${NPROC_PER_NODE:-}${MA_NUM_GPUS:-}${CUDA_VISIBLE_DEVICES:-} &&
                       ${GPU:-auto} == auto && ${TP:-1} != 1 && -n ${MODEL_DIR:-} ]]; then
        echo "[benchmark] No GPU allocation specified, previewing one TP group ($TP GPUs)"
        NPROC_PER_NODE=$TP
    fi
    export NPROC_PER_NODE="${NPROC_PER_NODE:-${MA_NUM_GPUS:-1}}"
    [[ $NPROC_PER_NODE =~ ^[1-9][0-9]*$ ]] || fail 'NPROC_PER_NODE must be a positive integer'
    if (( !dry && !startup )) && [[ -n ${EVAL_CONFIG:-} && ${WM_BENCHMARK_SAVE_LOGS:-} == true ]]; then
        start_node_log
    fi
    printf '[benchmark] WM_PLATFORM_LAUNCH=%s NPROC_PER_NODE=%s NNODES=%s NODE_RANK=%s master=%s:%s\n' \
        "$WM_PLATFORM_LAUNCH" "$NPROC_PER_NODE" "$NNODES" "$NODE_RANK" "$MASTER_ADDR" "$MASTER_PORT"
    if (( startup )); then
        if [[ -n ${EVAL_CONFIG:-} ]]; then plan_servers; fi
        "$py" -c 'import sys, wmllm.eval.benchmarks
from wmllm.eval.benchmarks.service import BenchmarkService
assert not {"torch","sapien"} & sys.modules.keys()
print("[benchmark] startup-check OK", sys.executable)'
        return
    fi
    if [[ -n ${COLLECTION:-} ]]; then args=(suite "$COLLECTION" "${args[@]}"); fi
    [[ -n ${EVAL_CONFIG:-} || ( ${args[0]:-} =~ ^(run|suite)$ && -n ${args[1]:-} ) ]] || fail 'Specify --EVAL_CONFIG, --COLLECTION or -- run/suite NAME'
    for i in "${!args[@]}"; do
        case ${args[i]} in
            --model) MODEL=${args[i+1]:-}; forwarded_model=1 ;;
            --model=*) MODEL=${args[i]#*=}; forwarded_model=1 ;;
            --policy) policy=${args[i+1]:-} ;;
            --policy=*) policy=${args[i]#*=} ;;
            --protocol) protocol=${args[i+1]:-} ;;
            --protocol=*) protocol=${args[i]#*=} ;;
            --run-key|--run-key=*|--run-id|--run-id=*) forwarded_key=1 ;;
            --checkpoint-identity|--checkpoint-identity=*) identity=1 ;;
            --serving-signature|--serving-signature=*) signature=1 ;;
            --dry-run) dry=1 ;;
        esac
    done
    if (( NNODES > 1 && !forwarded_key )) && [[ -z ${RUN_KEY:-}${RUN_ID:-} ]]; then
        (( dry )) || fail 'Multi-node runs require --RUN_KEY or --RUN_ID'
        RUN_KEY='<shared-key>'
    fi
    if [[ -n ${RUN_ID:-} && ! $RUN_ID =~ ^[0-9a-f]{32}$ ]]; then fail 'Invalid RUN_ID'; fi
    if [[ -z ${MODEL:-} && -n ${MODEL_DIR:-} ]]; then MODEL=$(basename -- "$MODEL_DIR"); fi
    if [[ -z ${MODEL:-} ]]; then MODEL=${WM_BENCHMARK_MODELS:-local:Qwen4-35B-A3B}; MODEL=${MODEL%%,*}; fi
    export WM_BENCHMARK_MODELS="$MODEL"
    plan_servers
    if (( ${#groups[@]} )) && [[ -z ${EVAL_CONFIG:-} && ${MODEL_DIR%/} =~ (^|/)checkpoint-[0-9]+$ &&
                                -d $MODEL_DIR/pytorch_model_fsdp_0 ]]; then
        local -a export_args=(--export-missing-hf)
        if (( dry )); then export_args+=(--dry-run); fi
        "$py" -m wmllm.eval.benchmarks.recipe "$MODEL_DIR" "${export_args[@]}"
        export MODEL_DIR="${MODEL_DIR%/}/hf"
    fi
    if (( ${#groups[@]} )); then serve; fi
    export WM_BENCHMARK_BASE_URL=${endpoints[0]}
    export CUDA_VISIBLE_DEVICES=${gpus[0]}
    local urls mapping
    urls=$(IFS=,; echo "${endpoints[*]}")
    mapping=$("$py" -c 'import json,sys
gpus,urls,tp = sys.argv[1:]
urls = urls.split(",")
print(json.dumps({g: urls[(i//int(tp)) % len(urls)] for i,g in enumerate(gpus.split(","))}))' "$gpu_list" "$urls" "$TP")
    if (( !forwarded_model )) && [[ -z ${EVAL_CONFIG:-} && $policy != reference && $policy != empty ]]; then
        args+=(--model "$MODEL")
    fi
    local -a cmd=("$py" -m wmllm.eval benchmark "${args[@]}"
        --nnodes "$NNODES" --node-rank "$NODE_RANK" --workers-per-node "$WORKERS_PER_NODE"
        --gpus "$client_gpus" --endpoints "$urls" --gpu-endpoints "$mapping"
        --stagger-seconds "${STAGGER_SECONDS:-0}" --min-free-gpu-mb "${MIN_FREE_GPU_MB:-0}")
    if [[ -n ${RUN_KEY:-} ]]; then cmd+=(--run-key "$RUN_KEY"); fi
    if [[ -n ${RUN_ID:-} ]]; then cmd+=(--run-id "$RUN_ID"); fi
    if [[ -n ${MODEL_DIR:-} && $SERVE_MODE != none ]]; then
        if (( !identity )); then cmd+=(--checkpoint-identity "${WM_BENCHMARK_CHECKPOINT_IDENTITY:-$MODEL_DIR}"); fi
        if (( !signature )); then
            local flags=
            if (( ${#server_args[@]} )); then
                printf -v flags '%q ' "${server_args[@]}"
            fi
            cmd+=(--serving-signature "$BACKEND/$TP/${MEM_FRACTION:-}/$flags${WM_BENCHMARK_ENABLE_THINKING:+/enable_thinking=$WM_BENCHMARK_ENABLE_THINKING}")
        fi
    fi
    if (( dry )); then
        if [[ -z ${EVAL_CONFIG:-} ]]; then
            "$py" - "${args[@]}" <<'PY'
import sys
from wmllm.eval.benchmarks.cli import parser
from wmllm.eval.benchmarks.recipe import recording_summary
print("[benchmark]", recording_summary(vars(parser().parse_args(sys.argv[1:]))))
PY
        fi
        echo "[benchmark] WM_BENCHMARK_MODELS=$WM_BENCHMARK_MODELS WM_BENCHMARK_BASE_URL=$WM_BENCHMARK_BASE_URL"
        "$py" -c 'import shlex, sys; print("[benchmark]", shlex.join(sys.argv[1:]))' "${cmd[@]}"
    else
        env "${recipe_env[@]}" "${cmd[@]}" &
        client=$!
        wait "$client"
        client=
    fi
}

# Legacy single-node scoring. Forward native server tokens without interpreting them.
standalone() {
    export WM_ROOT="${WM_ROOT:-${entry_file%/scripts/eval/*}}"
    if [[ -d "$WM_ROOT/.wm_runtime/envs" && -z ${WM_RUNTIME:-} ]]; then
        export WM_RUNTIME="$WM_ROOT/.wm_runtime"
    fi
    local py CODE_DIR="${CODE_DIR:-$WM_ROOT}"
    select_python
    sanitize_python_env
    local suite=fineart-offline manifest="" out_dir="" base_url="" model_name="" policy=openai
    local concurrency=8 think_mode=fast position_unit=cm ready_file="" py_bin="$py"
    local -a launcher=("$py" -m wmllm.serving) extra_args=() score_env=()
    while (( $# )); do
        case "$1" in
            -h|--help) usage; return ;;
            --dry-run) dry=1; launcher+=("$1") ;;
            --READY_FILE=*) ready_file="${1#*=}"; launcher+=("$1") ;;
            --MODEL=*|--model=*) model_name="${1#*=}"; launcher+=("$1") ;;
            --MODEL_DIR=*|--model_dir=*|--model-dir=*|--LISTEN_HOST=*|--ROUTER_CONFIG=*|--SERVER_ARG=*|\
            --BACKEND=*|--backend=*|--GPU=*|--gpu=*|--TP=*|--tp=*|--PORT=*|--port=*|--MEM_FRACTION=*|--mem_fraction=*)
                launcher+=("$1") ;;
            --SUITE=*|--suite=*) suite="${1#*=}" ;;
            --MANIFEST=*|--manifest=*) manifest="${1#*=}" ;;
            --OUT_DIR=*|--out_dir=*|--out-dir=*) out_dir="${1#*=}" ;;
            --BASE_URL=*|--base_url=*|--base-url=*) base_url="${1#*=}" ;;
            --POLICY=*|--policy=*) policy="${1#*=}" ;;
            --CONCURRENCY=*|--concurrency=*) concurrency="${1#*=}" ;;
            --THINK_MODE=*|--think_mode=*|--think-mode=*) think_mode="${1#*=}" ;;
            --POSITION_UNIT=*|--position_unit=*|--position-unit=*) position_unit="${1#*=}" ;;
            --) shift; extra_args+=("$@"); break ;;
            *) extra_args+=("$1") ;;
        esac
        shift
    done

    if [[ -n $ready_file && $policy == openai && -z $base_url ]]; then
        exec "${launcher[@]}"
    fi
    local -a eval_args=(-m wmllm.eval "$suite" --concurrency "$concurrency")
    if [[ "$suite" == vqa-benchmarks ]]; then
        [[ "$policy" == openai && -n "$out_dir" ]] || fail "vqa-benchmarks requires an endpoint or model and --OUT_DIR"
        local shared_root="${WM_AG_DATA:-$WM_ROOT/../..}"
        local runtime="${RUNTIME_DIR:-${WM_RUNTIME:-$shared_root/wm_runtime}}"
        py_bin="${WM_BENCHMARK_PYTHON:-$runtime/envs/vqa-eval-py312/bin/python}"
        # The CPU scorer ships its own torch libraries. The serving process uses CUDA.
        score_env=(env -u LD_LIBRARY_PATH -u PYTHONHOME "PYTHONPATH=$WM_ROOT" PYTHONNOUSERSITE=1 SETUPTOOLS_USE_DISTUTILS=local)
        eval_args+=(--data-dir "${WM_VQA_DATA_DIR:-${DATA_DIR:-$shared_root/data}/vqa_benchmarks}")
        (( dry )) || [[ -x $py_bin ]] || fail "Missing VQA interpreter: $py_bin"
    else
        [[ -n $manifest ]] || fail "--MANIFEST is required (see --help)"
        eval_args+=(--manifest "$manifest" --policy "$policy" --think-mode "$think_mode" --position-unit "$position_unit")
    fi
    if [[ -n "$out_dir" ]]; then
        eval_args+=(--out-dir "$out_dir")
    fi
    if [[ $policy == openai && -z $base_url ]]; then
        # Resolve the endpoint after native --host, --port and --served-model-name overrides.
        if [[ $suite != vqa-benchmarks ]]; then py_bin=python; fi
        exec "${launcher[@]}" -- bash -c 'exec "$@" --base-url "$WM_SERVER_URL" --model "$WM_SERVER_MODEL"' \
            score "${score_env[@]}" "$py_bin" "${eval_args[@]}" "${extra_args[@]}"
    fi
    eval_args+=(--model "${model_name:-Qwen3.5-9B}")
    if [[ $policy == openai ]]; then eval_args+=(--base-url "$base_url"); fi
    eval_args+=("${extra_args[@]}")
    if (( dry )); then
        echo "[wm-eval] Dry-run eval command: $py_bin ${eval_args[*]}"
        return
    fi
    exec "${score_env[@]}" "$py_bin" "${eval_args[@]}"
}

main() {
    # Only launcher options select compatibility mode. Everything after -- belongs to the client.
    local option
    for option in "$@"; do
        case "${option,,}" in
            --) break ;;
            --suite=*|--manifest=*|--policy=*|--out_dir=*|--out-dir=*|--router_config=*|\
            --think_mode=*|--think-mode=*|--position_unit=*|--position-unit=*|--ready_file=*)
                standalone "$@"; return ;;
        esac
    done
    benchmark "$@"
}

main "$@"; exit "$?"
