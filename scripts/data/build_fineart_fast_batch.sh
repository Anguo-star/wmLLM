#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
export PYTHONDONTWRITEBYTECODE=1

usage() {
    printf 'Usage: %s [--fixed-window | --resume] [pilot_manifest.jsonl]\n' "$0"
    printf '       %s --make-groups COUNT\n' "$0"
    printf '       %s --group ID\n' "$0"
    printf '       %s --token-stats\n' "$0"
    printf 'Resolved ag_data root %s\n' "$WM_RUNTIME"
    echo "Default run: event sampling from $FINEART_DATA_ROOT"
    echo "Default output parent: $default_output_root"
    echo "Total process pool capacity: $FINEART_WORKERS (Parquet, episode, validation)"
    echo "Group lists: $groups_dir (IDs start at 0; repeat --group ID to resume)"
    echo "To resume an ungrouped batch, set SAVE_DIR and pass --resume."
    cat <<'EOF'

Optional settings (environment variables, --NAME VALUE, or --NAME=VALUE)
  WM_AG_DATA           ag_data root when the checkout uses a different layout
  FINEART_DATA_ROOT    FineART dataset directory
  FINEART_GROUPS_DIR   Shared group lists and default grouped outputs
  FINEART_GROUP        Default group when no run mode is given (cloud group works too)
  FINEART_WORKERS      Total process pool capacity per machine
  SAVE_DIR             Batch directory to write or summarize with --token-stats
  FINEART_ASSETS_DIR   FineART geometry assets directory
  FINEART_TEMPLATE_MODEL  Local Swift template processor directory
  WM_GEOMETRY_PYTHON   Geometry environment Python executable
  WM_SWIFT_PYTHON      Swift and PyAV environment Python executable
  WM_ROBOT_PROFILE     Robot profile JSON
  TMPDIR               Local temporary space for episode staging
  FINEART_EPISODES     Space-separated episode IDs for a subset run
EOF
}

usage_error() {
    printf 'FineART argument error: %s\n' "$1" >&2
    printf 'Run %s --help for supported settings.\n' "$0" >&2
    exit 2
}

# The cloud entry forwards its complete job configuration to the task script.
cloud_launch=false
if [[ -n ${work_dir:-} && -n ${run_shell_script:-} ]]; then
    cloud_launch=true
fi
task_args=()
cloud_metadata=()
while (( $# )); do
    option=${1%%=*}
    setting=${option#--}
    case $setting in
        WM_AG_DATA|FINEART_DATA_ROOT|FINEART_GROUPS_DIR|FINEART_GROUP|FINEART_WORKERS|\
        SAVE_DIR|FINEART_ASSETS_DIR|FINEART_TEMPLATE_MODEL|WM_GEOMETRY_PYTHON|\
        WM_SWIFT_PYTHON|WM_ROBOT_PROFILE|TMPDIR|FINEART_EPISODES)
            if [[ $1 == *=* ]]; then
                value=${1#*=}
            else
                (( $# >= 2 )) && [[ $2 != --* ]] || usage_error "Missing value for $option."
                value=$2
                shift
            fi
            export "$setting=$value"
            ;;
        group|make-groups|fixed-window|resume|token-stats|help|-h) task_args+=("$1") ;;
        *)
            if $cloud_launch &&
                [[ $option =~ ^--[[:alnum:]_.-]+$ ||
                   ( $1 == *=* && $option =~ ^[[:alpha:]_][[:alnum:]_]*$ ) ]]; then
                cloud_metadata+=("$option")
                if [[ $1 != *=* && $# -gt 1 && $2 != --* && $2 != -h &&
                      $2 != group && $2 != group[[:blank:]]* &&
                      ! $2 =~ ^[[:alpha:]_][[:alnum:]_]*= ]]; then
                    shift
                fi
            else
                task_args+=("$1")
            fi
            ;;
    esac
    shift
done
set -- "${task_args[@]}"
if (( ${#cloud_metadata[@]} )); then
    printf 'Ignored cloud metadata: %s\n' "${cloud_metadata[*]}"
fi

export WM_RUNTIME="${WM_AG_DATA:-$(cd -- "$repo_dir/../.." && pwd -P)}"
shared_data_dir="$(dirname -- "$WM_RUNTIME")/wm_share/data"
default_output_root="$shared_data_dir/processed/llm_wm"
FINEART_DATA_ROOT=${FINEART_DATA_ROOT:-$shared_data_dir/lerobot/FineART}
FINEART_WORKERS=${FINEART_WORKERS:-160}
groups_dir=${FINEART_GROUPS_DIR:-$default_output_root/fineart_file_groups_7}

if [[ ${1:-} == -- ]]; then shift; fi
if [[ ${1:-} =~ ^(--group|group)[[:blank:]]+([0-9]+)[[:blank:]]*$ ]]; then
    set -- --group "${BASH_REMATCH[2]}" "${@:2}"
fi
case ${1:-} in
    --group=*|group=*) set -- --group "${1#*=}" "${@:2}" ;;
    group) shift; set -- --group "$@" ;;
esac

# Cloud startup can select a group through a job parameter instead of CLI arguments.
default_group=${FINEART_GROUP:-${group:-}}
if (( $# == 0 )) && [[ -n $default_group ]]; then
    set -- --group "$default_group"
fi

make_groups=
group=
fixed_window=false
resume=false
token_stats=false
case ${1:-} in
    -h|--help) usage; exit 0 ;;
    --make-groups)
        if [[ $# != 2 || ! ${2:-} =~ ^[1-9][0-9]*$ ]]; then
            usage_error 'Provide one positive count with --make-groups.'
        fi
        make_groups=$2
        shift 2
        ;;
    --group)
        if [[ $# != 2 || ! ${2:-} =~ ^(0|[1-9][0-9]*)$ ]]; then
            usage_error 'Provide one non-negative group ID, such as --group 0.'
        fi
        group=$2
        shift 2
        ;;
    --token-stats)
        if [[ $# != 1 ]]; then usage_error '--token-stats takes no arguments.'; fi
        token_stats=true
        shift
        ;;
    --fixed-window) fixed_window=true; shift ;;
    --resume) resume=true; shift ;;
esac
if [[ ${1:-} == --* ]]; then usage_error "Unknown option ${1%%=*}."; fi
if (( $# > 1 )); then usage_error "Unexpected extra arguments (received $#)."; fi

# Reuse inputs provisioned under the previous layout when they are absent at the root.
existing_input() {
    local path=$1
    if [[ ! -e "$WM_RUNTIME/$path" && -e "$WM_RUNTIME/wm_runtime/$path" ]]; then
        printf '%s\n' "$WM_RUNTIME/wm_runtime/$path"
    else
        printf '%s\n' "$WM_RUNTIME/$path"
    fi
}

runtime_stage=
trap 'if [[ -n $runtime_stage ]]; then rm -rf -- "$runtime_stage"; fi' EXIT

resolve_python() {
    local name=$1 setting=$2
    local python=${!setting:-}
    local installed target base local_env packages_dir swift_source
    local -a packages
    if [[ -n $python ]]; then
        if [[ ! -x $python ]]; then
            printf 'Python interpreter unavailable for %s: %s\n' "$setting" "$python" >&2
            return 1
        fi
        export "$setting=$python"
        return
    fi

    installed=$(existing_input "envs/$name")
    python="$installed/bin/python"
    if [[ -x $python ]]; then
        export "$setting=$python"
        return
    fi

    # A mounted venv can still link to the interpreter under its original mount.
    target=$(readlink -- "$python" || true)
    base="${installed%/envs/*}/python/${target##*/python/}"
    packages=("$installed"/lib/python*/site-packages)
    if [[ $target != /*/python/*/bin/python* || ! -x $base ||
          ${#packages[@]} != 1 || ! -d ${packages[0]} ]]; then
        printf 'Python interpreter unavailable: %s. Mount its runtime or set %s.\n' "$python" "$setting" >&2
        return 1
    fi

    if [[ -z $runtime_stage ]]; then
        runtime_stage=$(mktemp -d -- "${TMPDIR:-/tmp}/wm-fineart-python.XXXXXX")
    fi
    local_env="$runtime_stage/$name"
    "$base" -m venv --without-pip "$local_env"
    packages_dir="$local_env/lib/$(basename -- "$(dirname -- "${packages[0]}")")/site-packages"
    rmdir -- "$packages_dir"
    ln -s -- "${packages[0]}" "$packages_dir"
    python="$local_env/bin/python"

    if [[ $name == swift-py311 ]]; then
        swift_source="$WM_RUNTIME/code/ms-swift"
        if [[ -d "$swift_source/swift" ]]; then
            export PYTHONPATH="$swift_source${PYTHONPATH:+:$PYTHONPATH}"
        fi
        "$python" -c 'import av, swift'
    else
        "$python" -c 'import cv2, pyarrow, pinocchio'
    fi
    printf 'Using relocated %s from %s\n' "$name" "$installed"
    export "$setting=$python"
}

run_pipeline() {
    if [[ -z $runtime_stage ]]; then
        exec "$@"
    fi
    "$@"
}

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
resolve_python geometry-py311 WM_GEOMETRY_PYTHON
if $token_stats; then
    run_pipeline "$WM_GEOMETRY_PYTHON" "$repo_dir/tools/data/fineart_token_lengths.py" \
        "${SAVE_DIR:-$groups_dir}"
    exit
fi
if [[ -n $make_groups ]]; then
    run_pipeline "$WM_GEOMETRY_PYTHON" "$repo_dir/tools/data/prepare_fineart_file_groups.py" \
        --dataset-root "$FINEART_DATA_ROOT" --groups "$make_groups" --out "$groups_dir"
    exit
fi

default_output_dir="$default_output_root/fineart_fast_act_$(date -u +%Y%m%dT%H%M%SZ)"
if [[ -n $group ]]; then
    source_file="$groups_dir/group-$group.txt"
    if [[ ! -s "$groups_dir/groups.json" || ! -s "$source_file" ]]; then
        printf 'No file list for group %s under %s\n' "$group" "$groups_dir" >&2
        exit 2
    fi
    source_args=(--dataset-root "$FINEART_DATA_ROOT" --parquet-list "$source_file")
    default_output_dir="$groups_dir/runs/group-$group"
elif $fixed_window || (( $# )); then
    source_file=${1:-$(existing_input data/processed/fineart_pilot100_v1/manifest.jsonl)}
    source_args=(--pilot-manifest "$source_file")
else
    source_file="$FINEART_DATA_ROOT/meta/info.json"
    source_args=(--dataset-root "$FINEART_DATA_ROOT")
fi
assets_dir=${FINEART_ASSETS_DIR:-$(existing_input assets/fineart_geometry_20261130)}
model_dir=${FINEART_TEMPLATE_MODEL:-$(dirname -- "$WM_RUNTIME")/ag_models_nlp/Qwen3.5-0.8B}
output_dir=${SAVE_DIR:-$default_output_dir}

for input in "$source_file" "$assets_dir/joint_mapping.json" "$model_dir/config.json"; do
    [[ -s "$input" ]] || { printf 'Missing or empty input: %s\n' "$input" >&2; exit 1; }
done
resolve_python swift-py311 WM_SWIFT_PYTHON

printf 'Source: %s\nOutput: %s\n' "$source_file" "$output_dir"
limits=(--max-position-mm 3 --max-rotation-deg 1 --max-carriage-mm 0.1)
if $fixed_window; then
    run_pipeline bash "$repo_dir/tools/data/run_fineart_fast_pipeline.sh" \
        "$source_file" "$assets_dir" "$model_dir" "$output_dir" \
        --knots 2 4 6 --limit 100 "${limits[@]}"
    exit
fi

sampling_args=()
if [[ -n $group ]]; then
    mkdir -p -- "$output_dir"
    sampling_args+=(--resume)
elif $resume; then
    if [[ -z ${SAVE_DIR:-} || ! -d "$output_dir" ]]; then
        echo 'Set SAVE_DIR to the existing batch directory to resume.' >&2
        exit 2
    fi
    sampling_args+=(--resume)
else
    mkdir -p -- "$(dirname -- "$output_dir")"
    mkdir -- "$output_dir"
fi
exec 9>"$output_dir/.run.lock"
flock -n 9 || { echo "Batch already running: $output_dir" >&2; exit 1; }
if [[ -n ${WM_ROBOT_PROFILE:-} ]]; then
    sampling_args+=(--robot-profile "$WM_ROBOT_PROFILE")
fi
if [[ -n ${FINEART_EPISODES:-} ]]; then
    read -r -a episodes <<< "$FINEART_EPISODES"
    sampling_args+=(--episodes "${episodes[@]}")
fi
run_pipeline "$WM_GEOMETRY_PYTHON" "$repo_dir/tools/data/build_fineart_event_manifest.py" \
    "${source_args[@]}" --assets "$assets_dir" --video-python "$WM_SWIFT_PYTHON" \
    --model "$model_dir" \
    --out "$output_dir/events" --workers "$FINEART_WORKERS" \
    "${sampling_args[@]}"
