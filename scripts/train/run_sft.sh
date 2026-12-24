#!/usr/bin/env bash
# Training entry for local runs and the cloud platform.
set -euo pipefail

entry_file=$(realpath -- "${BASH_SOURCE[0]}")
temporary_runtime=

main() {
    local mode=train trainer=${TRAINER:-sft}
    local -a training_args=()

    case "${1:-}" in
        --startup-help|--help|-h) usage; return ;;
        --startup-check)
            mode=check
            shift
            [[ $# -eq 0 ]] || fail '--startup-check does not take training arguments'
            ;;
    esac

    while (( $# )); do
        case "$1" in
            --CODE_DIR=*|--DATA_DIR=*|--MODELS_DIR=*|--RUNTIME_DIR=*|--WM_RUNTIME=*|--WM_VENV=*|--SWIFT_DIR=*)
                [[ -n ${1#*=} ]] || fail "Missing path for ${1%%=*}"
                export "${1#--}"
                ;;
            --CODE_DIR|--DATA_DIR|--MODELS_DIR|--RUNTIME_DIR|--WM_RUNTIME|--WM_VENV|--SWIFT_DIR)
                (( $# > 1 )) && [[ -n $2 && $2 != --* ]] || fail "Missing path for $1"
                export "${1#--}=$2"
                shift
                ;;
            --TRAINER=*|--trainer=*) trainer=${1#*=} ;;
            --TRAINER|--trainer)
                (( $# > 1 )) && [[ $2 != --* ]] || fail 'Missing value for --TRAINER'
                trainer=$2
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
            --) training_args+=("$@"); break ;;
            *) training_args+=("$1") ;;
        esac
        shift
    done
    [[ $trainer =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || fail "Invalid trainer name: $trainer"
    if [[ $trainer == trainer_sft ]]; then trainer=sft; fi

    local job_dir=${work_dir:-$PWD}
    configure_platform
    [[ -d $job_dir ]] || fail "Working directory not found: $job_dir"
    cd -- "$job_dir"
    if [[ -n ${work_dir:-} && -z ${CODE_DIR:-} && -z ${WM_ROOT:-} ]]; then
        export CODE_DIR="$PWD"
    fi
    prepare_runtime "$mode" "$trainer" "${training_args[@]}"
    configure_torchrun
    configure_network
    printf '[wm-startup] cwd=%s\n' "$PWD"
    printf '[wm-startup] python=%s\n' "$WM_VENV/bin/python"

    launch_task "$mode" "$trainer" "${training_args[@]}"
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
    # Clear communication settings injected by the platform's startup script.
    unset GLOO_SOCKET_IFNAME NCCL_SOCKET_IFNAME NCCL_IB_GID_INDEX NCCL_IB_TC
    unset NCCL_IB_HCA NCCL_DEBUG NCCL_P2P_LEVEL NCCL_IB_DISABLE NCCL_IBEXT_DISABLE
    unset NCCL_TIMEOUT NCCL_P2P_DISABLE NCCL_NET_GDR_LEVEL
}

prepare_runtime() {
    local mode=$1 trainer=$2 scripts_dir=${entry_file%/*}
    shift 2
    local wm_load_train_recipe=0
    if [[ $trainer == sft && -z ${WM_RUN_SHELL_SCRIPT:-} ]]; then
        wm_load_train_recipe=1
    fi
    export CODE_DIR="${CODE_DIR:-${WM_ROOT:-$(cd -- "$scripts_dir/../.." && pwd -P)}}"
    [[ -r "$CODE_DIR/scripts/env/wm_env.sh" ]] || fail "WM environment script not found: $CODE_DIR/scripts/env/wm_env.sh"
    source "$CODE_DIR/scripts/env/wm_env.sh" "$@"

    if [[ ! -x "$WM_VENV/bin/python" && -f "$WM_VENV/.wm-ready" ]]; then
        relocate_runtime
    fi
    [[ -x "$WM_VENV/bin/python" && -f "$WM_VENV/.wm-ready" ]] ||
        fail "Environment is not ready: $WM_VENV. Run $CODE_DIR/scripts/env/setup_swift_env.sh first."
    wm_set_cuda_library_path
    export PYTHONUNBUFFERED=1
}

relocate_runtime() {
    # A shared venv can reference the interpreter under the original mount prefix.
    local venv=$WM_VENV target base site
    local -a packages=("$WM_VENV"/lib/python*/site-packages)
    target=$(readlink -- "$venv/bin/python" || true)
    base="$WM_RUNTIME/python/${target##*/python/}"
    if [[ $target != /*/python/*/bin/python* || ! -x $base ||
          ${#packages[@]} != 1 || ! -d ${packages[0]} ]]; then
        fail "Cannot locate the interpreter for $venv. Set WM_VENV to the mounted environment."
    fi

    temporary_runtime=$(mktemp -d -- "${TMPDIR:-/tmp}/wm-swift-python.XXXXXX")
    trap 'rm -rf -- "$temporary_runtime"' EXIT
    "$base" -m venv --without-pip "$temporary_runtime/env"
    site="$temporary_runtime/env/lib/$(basename -- "$(dirname -- "${packages[0]}")")/site-packages"
    rmdir -- "$site"
    ln -s -- "${packages[0]}" "$site"
    cp -- "$venv/.wm-ready" "$temporary_runtime/env/.wm-ready"
    export WM_VENV="$temporary_runtime/env"
    source "$WM_VENV/bin/activate"
    printf '[wm-startup] Using relocated Swift environment from %s\n' "$venv"
}

configure_network() {
    local profile=${WM_NETWORK_PROFILE:-auto} interface=${WM_SOCKET_IFNAME:-}
    case "$profile" in
        auto)
            if [[ -d /sys/class/net/bond0 ]]; then profile=cloud; else profile=default; fi
            ;;
        cloud|default) ;;
        *) fail 'WM_NETWORK_PROFILE must be auto, cloud, or default' ;;
    esac

    if [[ -n $interface ]]; then
        [[ -d "/sys/class/net/$interface" ]] || fail "Network interface not found: $interface"
    elif [[ -d /sys/class/net/bond0 ]]; then
        interface=bond0
    elif [[ -d /sys/class/net/eth0 ]]; then
        interface=eth0
    fi
    if [[ -n $interface ]]; then
        export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-=$interface}"
        export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$interface}"
    fi
    if [[ $profile == cloud ]]; then
        export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
        export NCCL_IB_TC="${NCCL_IB_TC:-128}"
        export NCCL_IB_HCA="${NCCL_IB_HCA:-^=mlx5_bond_0}"
        export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
        export NCCL_IBEXT_DISABLE="${NCCL_IBEXT_DISABLE:-1}"
    fi
    if (( NNODES > 1 )); then
        export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
        export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"
    fi
    export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
    printf '[wm-startup] network=%s NCCL_SOCKET_IFNAME=%s\n' "$profile" "${NCCL_SOCKET_IFNAME:-automatic}"
}

configure_torchrun() {
    local worker_hosts
    local -a hosts

    export NPROC_PER_NODE="${NPROC_PER_NODE:-${MA_NUM_GPUS:-1}}"
    export NNODES="${NNODES:-${MA_NUM_HOSTS:-1}}"
    [[ $NPROC_PER_NODE =~ ^[1-9][0-9]*$ ]] || fail 'NPROC_PER_NODE must be a positive integer'
    [[ $NNODES =~ ^[1-9][0-9]*$ ]] || fail 'NNODES must be a positive integer'

    NODE_RANK=${NODE_RANK:-${VC_TASK_INDEX:-}}
    if (( NNODES > 1 )); then
        if [[ -z ${MASTER_ADDR:-} && -n ${VC_WORKER_HOSTS:-} ]]; then
            worker_hosts=${VC_WORKER_HOSTS//[[:space:]]/}
            [[ $worker_hosts != ,* && $worker_hosts != *, && $worker_hosts != *,,* ]] ||
                fail 'VC_WORKER_HOSTS must be a comma-separated list of nonempty hosts'
            IFS=, read -r -a hosts <<< "$worker_hosts"
            (( ${#hosts[@]} == NNODES )) || fail 'VC_WORKER_HOSTS count must match NNODES'
            MASTER_ADDR=${hosts[0]}
        fi
        [[ -n $NODE_RANK && -n ${MASTER_ADDR:-} ]] ||
            fail 'Set NODE_RANK and MASTER_ADDR or provide VC_TASK_INDEX and VC_WORKER_HOSTS'
    fi

    export NODE_RANK="${NODE_RANK:-0}"
    [[ $NODE_RANK =~ ^(0|[1-9][0-9]*)$ ]] || fail 'NODE_RANK must be a nonnegative integer'
    (( NODE_RANK < NNODES )) || fail 'NODE_RANK must be smaller than NNODES'
    export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
    export MASTER_PORT="${MASTER_PORT:-${VC_MASTER_PORT:-29500}}"
    [[ $MASTER_PORT =~ ^[1-9][0-9]*$ ]] || fail 'MASTER_PORT must be an integer from 1 to 65535'
    (( MASTER_PORT <= 65535 )) || fail 'MASTER_PORT must be an integer from 1 to 65535'
    printf '[wm-startup] NPROC_PER_NODE=%s NNODES=%s NODE_RANK=%s master=%s:%s\n' \
        "$NPROC_PER_NODE" "$NNODES" "$NODE_RANK" "$MASTER_ADDR" "$MASTER_PORT"
}

launch_task() {
    local mode=$1 trainer=$2 task interpreter
    shift 2

    if [[ $mode == check ]]; then
        if [[ -n ${SWIFT_DIR:-} ]]; then
            [[ -d "$SWIFT_DIR/swift" ]] || fail "Swift source checkout not found: $SWIFT_DIR"
        fi
        local check=check_swift_env.py
        if [[ $WM_SWIFT_PROFILE == fp8 ]]; then check=check_swift_fp8.py; fi
        task="$CODE_DIR/scripts/env/$check"
        interpreter="$WM_VENV/bin/python"
        set -- --gpu
    elif [[ -n ${WM_RUN_SHELL_SCRIPT:-} ]]; then
        task=$WM_RUN_SHELL_SCRIPT
        interpreter=bash
    else
        task="$CODE_DIR/wmllm/trainer/$trainer.py"
        [[ -f $task ]] || fail "Unknown trainer '$trainer': $task"
        interpreter="$WM_VENV/bin/python"
    fi
    [[ -f $task && -r $task ]] || fail "Training script not found: $task"
    task=$(realpath -- "$task")
    [[ $task != "$entry_file" ]] || fail 'Training script cannot point to run_sft.sh itself'

    printf '[wm-startup] script=%s\n' "$task"
    if [[ -z $temporary_runtime ]]; then
        exec "$interpreter" "$task" "$@"
    fi
    # Keep the relocated interpreter available while the trainer drains its log.
    "$interpreter" "$task" "$@" &
    local task_pid=$! status=0
    trap 'kill -TERM "$task_pid" 2>/dev/null || true' TERM
    trap 'kill -INT "$task_pid" 2>/dev/null || true' INT
    wait "$task_pid" || status=$?
    if (( status > 128 )) && kill -0 "$task_pid" 2>/dev/null; then
        wait "$task_pid" || status=$?
    fi
    trap - TERM INT
    return "$status"
}

usage() {
    cat <<'HELP'
Usage: bash scripts/train/run_sft.sh [--TRAIN_CONFIG=path/to/recipe.yaml] [--NAME=value ...]
       bash scripts/train/run_sft.sh --startup-check

Command-line values override the recipe. Without TRAIN_CONFIG, SFT uses the backend's default recipe.
Benchmark defaults for configured tasks (lowercase variables are also accepted):
  --evaluation_enabled=true --evaluation_before_train=false --evaluation_interval=0 --evaluation_after_train=true
Use --eval_interval for validation loss. Add --dry-run to inspect the effective schedule.
SWANLAB_API_KEY can be provided as an environment variable or as --SWANLAB_API_KEY=value.
TRAINER selects wmllm/trainer/<name>.py (default: sft; trainer_sft is accepted as an alias).
WM_RUN_SHELL_SCRIPT selects an explicit shell task.
work_dir defaults to the caller's working directory.

CODE_DIR / DATA_DIR / MODELS_DIR / RUNTIME_DIR / WM_VENV / SWIFT_DIR may override paths.
WM_NETWORK_PROFILE selects auto, cloud, or default. WM_SOCKET_IFNAME selects an interface.
Distributed settings use CCE topology or explicit NNODES, NODE_RANK, MASTER_ADDR,
MASTER_PORT and NPROC_PER_NODE. NPROC_PER_NODE defaults to 1 locally.
Set WM_SWIFT_PROFILE=fp8 with --startup-check to check Transformer Engine on the GPU.
HELP
}

fail() {
    printf '[wm-startup] ERROR: %s\n' "$*" >&2
    exit 1
}

main "$@"
