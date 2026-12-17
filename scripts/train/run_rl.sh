#!/usr/bin/env bash
# Dedicated RL training entry for local runs and multi-node CCE/Ray clusters.
# Separate from scripts/train/run_sft.sh (SFT/torchrun): RL backends (AReaL-v2,
# verl, slime) coordinate rollouts and training via a Ray cluster.
set -euo pipefail

entry_file=$(realpath -- "${BASH_SOURCE[0]}")
WM_ROOT="${WM_ROOT:-$(cd -- "$(dirname -- "$entry_file")/../.." && pwd -P)}"
export WM_ROOT
if [[ -d "$WM_ROOT/.wm_runtime/envs" && -z ${WM_RUNTIME:-} ]]; then
    export WM_RUNTIME="$WM_ROOT/.wm_runtime"
fi

RAY_STARTED=0
RAY_BIN=""
COMPLETION_FILE=""
TRAIN_PID=""

log() {
    printf '[wm-rl-startup] %s\n' "$*"
}

fail() {
    printf '[wm-rl-startup] ERROR: %s\n' "$*" >&2
    exit 1
}

usage() {
    cat <<'HELP'
Usage: bash scripts/train/run_rl.sh [--RL_BACKEND=areal] [--TRAIN_CONFIG=configs/training/rl/robotwin_smoke.yaml] [--dry-run] [--NAME=value ...]
       bash scripts/train/run_rl.sh --startup-check

Dedicated Ray-based RL launcher (decoupled from SFT scripts/train/run_sft.sh).
Supports single-node local mode (default when NNODES=1) and multi-node CCE/Volcano
Ray clusters via MA_NUM_HOSTS / MA_NUM_GPUS / VC_TASK_INDEX / VC_WORKER_HOSTS.

Options:
  --startup-check         Verify the external AReaL-v2 runtime and GPU compatibility.
  --dry-run               Print resolved topology, Ray plan, and backend command without launching.
  --RAY_MODE=auto|local|ray
                          auto (default): local on 1 node, Ray cluster on >1 nodes.
  --SWANLAB_API_KEY=...   Captured as env var before forwarding remaining flags to wmllm/trainer/rl.py.
HELP
}

cleanup() {
    local exit_code=$?
    trap - EXIT INT TERM HUP
    set +e
    if [[ -n "$TRAIN_PID" ]]; then
        kill -TERM "$TRAIN_PID" 2>/dev/null || true
        wait "$TRAIN_PID" 2>/dev/null || true
    fi
    if [[ "${NODE_RANK:-0}" == "0" && -n "$COMPLETION_FILE" ]]; then
        mkdir -p -- "$(dirname -- "$COMPLETION_FILE")" 2>/dev/null || true
        printf '%s\n' "$exit_code" > "$COMPLETION_FILE" 2>/dev/null || true
    fi
    if [[ "$RAY_STARTED" == "1" && -n "$RAY_BIN" ]]; then
        "$RAY_BIN" stop --force >/dev/null 2>&1 || true
    fi
    exit "$exit_code"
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
    NNODES="${WM_RL_NNODES:-${MA_NUM_HOSTS:-${NNODES:-1}}}"
    NODE_RANK="${WM_RL_NODE_RANK:-${VC_TASK_INDEX:-${NODE_RANK:-0}}}"
    GPUS_PER_NODE="${WM_RL_GPUS_PER_NODE:-${MA_NUM_GPUS:-${NPROC_PER_NODE:-}}}"
    if [[ -z "$GPUS_PER_NODE" ]]; then
        if command -v nvidia-smi >/dev/null 2>&1; then
            GPUS_PER_NODE=$(nvidia-smi --list-gpus 2>/dev/null | wc -l | tr -d ' ')
        fi
        GPUS_PER_NODE="${GPUS_PER_NODE:-1}"
    fi
    [[ "$NNODES" =~ ^[1-9][0-9]*$ ]] || fail "Invalid NNODES: $NNODES"
    [[ "$NODE_RANK" =~ ^[0-9]+$ ]] && (( NODE_RANK < NNODES )) || fail "Invalid NODE_RANK=$NODE_RANK for NNODES=$NNODES"
    [[ "$GPUS_PER_NODE" =~ ^[1-9][0-9]*$ ]] || fail "Invalid GPUS_PER_NODE: $GPUS_PER_NODE"
    TOTAL_GPUS=$(( NNODES * GPUS_PER_NODE ))

    MASTER_PORT="${WM_RL_MASTER_PORT:-${AREAL_MASTER_PORT:-${VC_MASTER_PORT:-${MASTER_PORT:-6060}}}}"
    [[ "$MASTER_PORT" =~ ^[1-9][0-9]*$ ]] || fail "Invalid MASTER_PORT: $MASTER_PORT"

    local worker_hosts="${VC_WORKER_HOSTS:-}"
    MASTER_ADDR="${WM_RL_MASTER_ADDR:-${AREAL_MASTER_ADDR:-${MASTER_ADDR:-}}}"
    if (( NNODES > 1 )); then
        [[ -n "$worker_hosts" ]] || fail "VC_WORKER_HOSTS is required for multi-node RL (NNODES=$NNODES)"
        IFS=',' read -r -a host_array <<< "$worker_hosts"
        [[ "${#host_array[@]}" -eq "$NNODES" ]] || fail "VC_WORKER_HOSTS has ${#host_array[@]} hosts, expected $NNODES"
        LOCAL_ADDR="${host_array[$NODE_RANK]}"
        [[ -n "$LOCAL_ADDR" ]] || fail "Empty host in VC_WORKER_HOSTS for rank $NODE_RANK"
        MASTER_ADDR="${MASTER_ADDR:-${host_array[0]}}"
    else
        MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
        LOCAL_ADDR="$MASTER_ADDR"
    fi

    readarray -t resolved_ips < <(
        python3 - "$MASTER_ADDR" "$LOCAL_ADDR" <<'PY'
import socket, sys
for host in sys.argv[1:]:
    print(socket.gethostbyname(host))
PY
    )
    [[ "${#resolved_ips[@]}" -eq 2 ]] || fail "Cannot resolve MASTER_ADDR=$MASTER_ADDR / LOCAL_ADDR=$LOCAL_ADDR"
    MASTER_IP="${resolved_ips[0]}"
    LOCAL_IP="${resolved_ips[1]}"
    RAY_ADDRESS="${MASTER_IP}:${MASTER_PORT}"
}

wait_for_ray_resources() {
    local timeout="${WM_RAY_START_TIMEOUT:-300}"
    local poll="${WM_RAY_POLL_INTERVAL:-3}"
    local deadline=$(( SECONDS + timeout ))
    local snapshot alive=0 gpus=0 min_gpu=0

    while (( SECONDS < deadline )); do
        snapshot=$("$WM_VENV/bin/python" - "$RAY_ADDRESS" <<'PY' 2>/dev/null || printf '0 0 0\n'
import contextlib, sys, ray
addr = sys.argv[1]
with contextlib.redirect_stdout(sys.stderr):
    ray.init(address=addr, ignore_reinit_error=True, logging_level="ERROR")
try:
    nodes = [n for n in ray.nodes() if n.get("Alive")]
    per_node = [int(n.get("Resources", {}).get("GPU", 0)) for n in nodes]
    print(len(nodes), sum(per_node), min(per_node, default=0))
finally:
    ray.shutdown()
PY
        )
        read -r alive gpus min_gpu <<< "$snapshot"
        if (( alive >= NNODES && gpus >= TOTAL_GPUS && min_gpu >= GPUS_PER_NODE )); then
            log "Ray cluster ready: nodes=${alive}/${NNODES} GPUs=${gpus}/${TOTAL_GPUS}"
            return 0
        fi
        log "Waiting for Ray cluster: nodes=${alive}/${NNODES} GPUs=${gpus}/${TOTAL_GPUS}"
        sleep "$poll"
    done
    fail "Ray cluster did not reach ${NNODES} nodes and ${TOTAL_GPUS} GPUs within ${timeout}s"
}

main() {
    local mode=train dry_run=0 ray_mode="${RAY_MODE:-auto}"
    local -a rl_args=()

    case "${1:-}" in
        --startup-help|--help|-h) usage; return 0 ;;
        --startup-check)
            mode=check
            shift
            ;;
    esac

    while (( $# )); do
        case "$1" in
            --dry-run)
                dry_run=1
                rl_args+=("$1")
                ;;
            --RAY_MODE=*|--ray_mode=*) ray_mode=${1#*=} ;;
            --RAY_MODE|--ray_mode)
                (( $# > 1 )) && [[ $2 != --* ]] || fail 'Missing value for --RAY_MODE'
                ray_mode=$2
                shift
                ;;
            --SWANLAB_API_KEY=*|--swanlab_api_key=*)
                [[ -n ${1#*=} ]] || fail 'Missing value for SWANLAB_API_KEY'
                export SWANLAB_API_KEY="${1#*=}"
                ;;
            --SWANLAB_API_KEY|--swanlab_api_key)
                (( $# > 1 )) && [[ -n $2 && $2 != --* ]] || fail 'Missing value for SWANLAB_API_KEY'
                export SWANLAB_API_KEY="$2"
                shift
                ;;
            --) rl_args+=("$@"); break ;;
            *) rl_args+=("$1") ;;
        esac
        shift
    done

    case "$ray_mode" in
        auto|local|ray) ;;
        *) fail "Invalid RAY_MODE=$ray_mode (expected auto, local, or ray)" ;;
    esac

    local job_dir=${work_dir:-$PWD}
    configure_platform
    [[ -d $job_dir ]] || fail "Working directory not found: $job_dir"
    cd -- "$job_dir"

    detect_topology

    local resolved_rl
    local -a rl_settings
    if [[ $mode == check ]]; then
        export WM_RUNTIME_PROFILE="${WM_RUNTIME_PROFILE:-areal}"
    else
        local python=python3 path
        for path in "${RUNTIME_DIR:-${WM_RUNTIME:-$WM_ROOT/../../wm_runtime}}"/envs/{areal,swift}*/bin/python; do
            if [[ -x "$path" ]] && grep -qs '^uv-' "${path%/bin/python}/.wm-ready"; then python=$path; break; fi
        done
        resolved_rl=$(PYTHONPATH="$WM_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$python" -m wmllm.trainer.rl --recipe-runtime "${rl_args[@]}") || exit $?
        mapfile -t rl_settings <<< "$resolved_rl"
        export WM_RUNTIME_PROFILE="${WM_RUNTIME_PROFILE:-${rl_settings[0]:-areal}}"
        if [[ -n ${rl_settings[1]:-} ]]; then
            if [[ "$WM_RUNTIME_PROFILE" == "swift" ]]; then
                export SWIFT_DIR="${rl_settings[1]}"
            else
                export AREAL_DIR="${rl_settings[1]}"
            fi
        fi
    fi

    [[ -r "$WM_ROOT/scripts/env/wm_env.sh" ]] || fail "WM environment script not found: $WM_ROOT/scripts/env/wm_env.sh"
    source "$WM_ROOT/scripts/env/wm_env.sh"

    local use_ray=0
    if [[ "$WM_RUNTIME_PROFILE" != "swift" ]]; then
        if [[ "$ray_mode" == "ray" ]] || { [[ "$ray_mode" == "auto" ]] && (( NNODES > 1 )); }; then
            use_ray=1
        fi
    fi
    export NNODES NODE_RANK NPROC_PER_NODE="${GPUS_PER_NODE}" MASTER_ADDR="${MASTER_IP}" MASTER_PORT

    log "cwd=$PWD runtime_profile=$WM_RUNTIME_PROFILE nodes=$NNODES rank=$NODE_RANK gpus_per_node=$GPUS_PER_NODE ray=$use_ray master=$RAY_ADDRESS"

    if [[ $mode == check ]]; then
        wm_stage_areal_local
        [[ -x "$WM_VENV/bin/python" ]] || fail "RL environment not installed: $WM_VENV. Run bash scripts/env/setup_areal_env.sh first."
        wm_set_cuda_library_path
        exec "$WM_VENV/bin/python" "$WM_ROOT/scripts/env/check_areal_env.py" --gpu "${rl_args[@]}"
    fi

    local scheduler_type=local
    if (( use_ray == 1 )); then
        scheduler_type=ray
    fi

    local -a extra_cluster_args=()
    if [[ "$WM_RUNTIME_PROFILE" == "areal" ]]; then
        extra_cluster_args=(
            "cluster.n_nodes=${NNODES}"
            "cluster.n_gpus_per_node=${GPUS_PER_NODE}"
            "scheduler.type=${scheduler_type}"
        )
    fi

    if (( dry_run == 1 )); then
        local py_bin="/usr/bin/python3"
        if [[ -x "$WM_VENV/bin/python" && -f "$WM_VENV/.wm-ready" ]]; then
            py_bin="$WM_VENV/bin/python"
        elif ! [[ -x "$py_bin" ]]; then
            py_bin="python3"
        fi
        if (( use_ray == 1 )); then
            if (( NODE_RANK == 0 )); then
                log "Dry-run Ray head: ray start --head --node-ip-address=${MASTER_IP} --port=${MASTER_PORT} --include-dashboard=false --num-gpus=${GPUS_PER_NODE}"
            else
                log "Dry-run Ray worker: ray start --address=${RAY_ADDRESS} --node-ip-address=${LOCAL_IP} --num-gpus=${GPUS_PER_NODE}"
                return 0
            fi
        fi
        local has_sep=0 arg
        for arg in "${rl_args[@]}"; do
            if [[ "$arg" == "--" ]]; then has_sep=1; break; fi
        done
        if (( ${#extra_cluster_args[@]} == 0 )); then
            exec "$py_bin" -m wmllm.trainer.rl "${rl_args[@]}"
        elif (( has_sep == 1 )); then
            exec "$py_bin" -m wmllm.trainer.rl "${rl_args[@]}" "${extra_cluster_args[@]}"
        else
            exec "$py_bin" -m wmllm.trainer.rl "${rl_args[@]}" -- "${extra_cluster_args[@]}"
        fi
    fi

    if [[ "$WM_RUNTIME_PROFILE" == "areal" ]]; then
        wm_stage_areal_local
        [[ -x "$WM_VENV/bin/python" && -f "$WM_VENV/.wm-ready" ]] ||
            fail "AReaL RL environment is not ready: $WM_VENV. Run bash $WM_ROOT/scripts/env/setup_areal_env.sh first."
    else
        [[ -x "$WM_VENV/bin/python" ]] ||
            fail "Swift RL environment is not ready: $WM_VENV. Run bash $WM_ROOT/scripts/env/setup_swift_env.sh first."
    fi
    wm_set_cuda_library_path
    export PATH="$WM_VENV/bin:$PATH"
    export NO_PROXY='*' no_proxy='*'
    unset AREAL_SPMD_MODE
    export PYTHONUNBUFFERED=1

    local has_sep=0 arg
    for arg in "${rl_args[@]}"; do
        if [[ "$arg" == "--" ]]; then has_sep=1; break; fi
    done
    local -a train_cmd=("$WM_VENV/bin/python" -m wmllm.trainer.rl "${rl_args[@]}")
    if (( ${#extra_cluster_args[@]} > 0 )); then
        if (( has_sep == 0 )); then
            train_cmd+=(--)
        fi
        train_cmd+=("${extra_cluster_args[@]}")
    fi

    if (( use_ray == 0 )); then
        exec "${train_cmd[@]}"
    fi

    RAY_BIN="${WM_VENV}/bin/ray"
    [[ -x "$RAY_BIN" ]] || RAY_BIN=$(command -v ray || true)
    [[ -n "$RAY_BIN" ]] || fail "ray executable not found in $WM_VENV/bin or PATH"

    local launch_id="${WM_RL_LAUNCH_ID:-rl-${MASTER_PORT}}"
    local ray_temp="${WM_RAY_TEMP_DIR:-/tmp/wm-ray-${UID}/${launch_id}/rank${NODE_RANK}}"
    mkdir -p -- "$ray_temp"
    COMPLETION_FILE="${WM_RL_COMPLETION_FILE:-$WM_RUNTIME/outputs/rl/.coordination/${launch_id}.exit}"

    trap cleanup EXIT INT TERM HUP
    export RAY_ADDRESS

    if (( NODE_RANK == 0 )); then
        mkdir -p -- "$(dirname -- "$COMPLETION_FILE")"
        rm -f -- "$COMPLETION_FILE"
        RAY_STARTED=1
        "$RAY_BIN" start --head \
            "--node-ip-address=${MASTER_IP}" \
            "--port=${MASTER_PORT}" \
            "--temp-dir=${ray_temp}" \
            --include-dashboard=false \
            --disable-usage-stats \
            "--num-gpus=${GPUS_PER_NODE}" || fail "Ray head failed to start at ${RAY_ADDRESS}"
        wait_for_ray_resources

        log "Launching RL controller on Ray head"
        "${train_cmd[@]}" &
        TRAIN_PID=$!
        set +e
        wait "$TRAIN_PID"
        local rc=$?
        set -e
        TRAIN_PID=""
        exit "$rc"
    fi

    local timeout="${WM_RAY_START_TIMEOUT:-300}"
    local poll="${WM_RAY_POLL_INTERVAL:-3}"
    local deadline=$(( SECONDS + timeout ))
    RAY_STARTED=1
    while ! "$RAY_BIN" start \
        "--address=${RAY_ADDRESS}" \
        "--node-ip-address=${LOCAL_IP}" \
        "--temp-dir=${ray_temp}" \
        --disable-usage-stats \
        "--num-gpus=${GPUS_PER_NODE}"; do
        "$RAY_BIN" stop --force >/dev/null 2>&1 || true
        if (( SECONDS >= deadline )); then
            fail "Could not join Ray head ${RAY_ADDRESS} within ${timeout}s"
        fi
        log "Ray head not ready yet; retrying in ${poll}s"
        sleep "$poll"
    done
    log "Ray worker rank=${NODE_RANK} joined ${RAY_ADDRESS}; waiting for head completion"

    local failures=0
    while true; do
        if [[ -f "$COMPLETION_FILE" ]]; then
            local head_rc
            head_rc=$(<"$COMPLETION_FILE")
            [[ "$head_rc" =~ ^[0-9]+$ ]] && (( head_rc <= 255 )) || fail "Invalid head exit code in $COMPLETION_FILE"
            log "Ray head completed with exit code $head_rc"
            exit "$head_rc"
        fi
        if "$RAY_BIN" status --address="$RAY_ADDRESS" >/dev/null 2>&1; then
            failures=0
        else
            failures=$(( failures + 1 ))
            if (( failures >= 3 )); then
                fail "Ray head ${RAY_ADDRESS} became unreachable before writing completion status"
            fi
        fi
        sleep "$poll"
    done
}

main "$@"
