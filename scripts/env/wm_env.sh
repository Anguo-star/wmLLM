#!/usr/bin/env bash
# Source this file; paths can be overridden before sourcing.
export WM_ROOT="${WM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)}"
export WM_AG_DATA="${WM_AG_DATA:-$(cd -- "$WM_ROOT/../.." && pwd -P)}"
export WM_RUNTIME="${WM_RUNTIME:-$WM_AG_DATA/wm_runtime}"

# An explicit FineART recipe can select the backend before activating its venv.
wm_apply_recipe_runtime() {
    local recipe=${TRAIN_CONFIG:-} arg resolved
    local -a settings
    for arg in "$@"; do
        [[ $arg != -- ]] || break
        case "$arg" in --TRAIN_CONFIG|--TRAIN_CONFIG=*) recipe=1; break ;; esac
    done
    [[ -n $recipe ]] || return 0

    resolved=$(python3 "$WM_ROOT/trainer/trainer_sft.py" --recipe-runtime "$@") || return
    mapfile -t settings <<< "$resolved"
    export WM_SWIFT_PROFILE="${WM_SWIFT_PROFILE:-${settings[0]}}"
    if [[ -n ${settings[1]:-} ]]; then export SWIFT_DIR="${settings[1]}"; fi
    if [[ -n ${settings[2]:-} ]]; then export WM_DATA_ROOT="${settings[2]}"; fi
}

if [[ ${wm_load_train_recipe:-} == 1 ]]; then
    wm_apply_recipe_runtime "$@" || return
fi

# The cloud entry selects the environment before configuring its CUDA library paths.
wm_swift_profile() {
    local backend=${TRAIN_BACKEND:-} precision=${TRAIN_PRECISION:-}
    local fp8_format=${FP8_FORMAT:-} fp8_recipe=${FP8_RECIPE:-} name value
    while (( $# )); do
        [[ $1 != -- ]] || break
        name=${1%%=*}; name=${name#--}
        case "$name" in
            TRAIN_BACKEND|TRAIN_PRECISION|FP8_FORMAT|FP8_RECIPE)
                if [[ $1 == *=* ]]; then
                    value=${1#*=}
                elif (( $# > 1 )) && [[ $2 != --* ]]; then
                    value=$2; shift
                else
                    shift; continue
                fi
                case "$name" in
                    TRAIN_BACKEND) backend=$value ;;
                    TRAIN_PRECISION) precision=$value ;;
                    FP8_FORMAT) fp8_format=$value ;;
                    FP8_RECIPE) fp8_recipe=$value ;;
                esac
                ;;
        esac
        shift
    done
    if [[ $backend == megatron || ( -z $backend && $precision == fp8 ) ||
          ( -z $backend && -z $precision && -n $fp8_format$fp8_recipe ) ]]; then
        printf 'fp8\n'
    else
        printf 'bf16\n'
    fi
}
wm_fp8_gdn_bundle() {
    local pins="$WM_ROOT/environments/swift/requirements-fp8-gdn.lock" digest
    [[ -f $pins ]] || return 1
    digest=$(sha256sum -- "$pins") || return
    printf '%s/overlays/swift-fp8-gdn-%s.tar.gz\n' "$WM_RUNTIME" "${digest%% *}"
}

wm_prepare_fp8_gdn_overlay() {
    [[ -z ${WM_VENV:-} && -z ${WM_SWIFT_OVERLAY:-} ]] || return 0
    local bundle cache_root cache_dir
    bundle=$(wm_fp8_gdn_bundle) || return 0
    [[ -s $bundle ]] || return 0
    cache_root="${TMPDIR:-/tmp}/wm-swift-gdn-${UID}"
    cache_dir="$cache_root/${bundle##*/}"
    cache_dir=${cache_dir%.tar.gz}
    if [[ ! -f $cache_dir/requirements.pinned ]]; then
        (umask 077; mkdir -p -- "$cache_root") || return
        (
            flock 9 || exit 1
            [[ ! -f $cache_dir/requirements.pinned ]] || exit 0
            unpack=$(mktemp -d -- "$cache_root/.unpack.XXXXXX") || exit 1
            trap 'rm -rf -- "$unpack"' EXIT
            tar -xzf "$bundle" -C "$unpack" || exit 1
            cmp -s -- "$WM_ROOT/environments/swift/requirements-fp8-gdn.lock" "$unpack/requirements.pinned" || exit 1
            mv -T -- "$unpack" "$cache_dir"
        ) 9>"$cache_root/.lock" || return
    fi
    export WM_SWIFT_OVERLAY="$cache_dir"
}

export WM_RUNTIME_PROFILE="${WM_RUNTIME_PROFILE:-swift}"
if [[ $WM_RUNTIME_PROFILE == areal ]]; then
    export WM_VENV="${WM_VENV:-$WM_RUNTIME/envs/areal-py312}"
    export AREAL_DIR="${AREAL_DIR:-$WM_AG_DATA/code/AReaL-v2}"
    # Older cloud images select stdlib distutils, which Python 3.12 removed.
    if [[ ${SETUPTOOLS_USE_DISTUTILS:-} == stdlib ]]; then unset SETUPTOOLS_USE_DISTUTILS; fi
else
    export WM_SWIFT_PROFILE="${WM_SWIFT_PROFILE:-$(wm_swift_profile "$@")}"
    case "$WM_SWIFT_PROFILE" in
        bf16) wm_venv_name=swift-py311; wm_swift_repo=ms-swift ;;
        fp8)
            wm_venv_name=swift-fp8-py312
            wm_swift_repo=ms-swift-qwen4
            wm_prepare_fp8_gdn_overlay || { echo 'Cannot unpack the Hopper GDN runtime overlay.' >&2; return 1; }
            # Older cloud images select stdlib distutils, which Python 3.12 removed.
            if [[ ${SETUPTOOLS_USE_DISTUTILS:-} == stdlib ]]; then unset SETUPTOOLS_USE_DISTUTILS; fi
            ;;
        *) echo "Unknown WM_SWIFT_PROFILE: $WM_SWIFT_PROFILE" >&2; return 2 ;;
    esac
    export WM_VENV="${WM_VENV:-$WM_RUNTIME/envs/$wm_venv_name}"
    export SWIFT_DIR="${SWIFT_DIR:-$WM_AG_DATA/code/$wm_swift_repo}"
fi
export WM_DATA_ROOT="${WM_DATA_ROOT:-$(dirname -- "$WM_AG_DATA")/wm_share/data}"
# This shared filesystem does not support hard links, including uv cache locks.
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/wm-uv-cache-${UID}}"
export UV_LINK_MODE=copy
export UV_PYTHON_INSTALL_DIR="$WM_RUNTIME/python"
export PYTHONNOUSERSITE=1
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/wm-pycache-${UID}}"
export HF_HOME="${HF_HOME:-$WM_RUNTIME/cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$WM_RUNTIME/cache/modelscope}"
export TORCH_HOME="${TORCH_HOME:-$WM_RUNTIME/cache/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/wm-triton-${UID}}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-/tmp/wm-tilelang-${UID}}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/tmp/wm-torch-extensions-${UID}}"
export TOKENIZERS_PARALLELISM=false

wm_set_cuda_library_path() {
    local site_packages path preferred
    local -a library_paths=() inherited_paths=()
    site_packages=$("$WM_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    for path in "$site_packages/torch/lib" "$site_packages"/nvidia/*/lib; do
        [[ ! -d "$path" ]] || library_paths+=("$path")
    done
    preferred=$(IFS=:; printf '%s' "${library_paths[*]}")
    IFS=: read -r -a inherited_paths <<< "${LD_LIBRARY_PATH:-}"
    for path in "${inherited_paths[@]}"; do
        [[ -n $path && :$preferred: != *":$path:"* ]] || continue
        case "$path" in
            */site-packages/*|*/dist-packages/*)
                [[ "$path" == "$WM_VENV/"* ]] || continue ;;
        esac
        library_paths+=("$path")
    done
    LD_LIBRARY_PATH=$(IFS=:; printf '%s' "${library_paths[*]}")
    export LD_LIBRARY_PATH
}

if [[ $WM_RUNTIME_PROFILE == areal ]]; then
    export PYTHONPATH="$WM_ROOT:$AREAL_DIR${PYTHONPATH:+:$PYTHONPATH}"
else
    export PYTHONPATH="$SWIFT_DIR${WM_SWIFT_OVERLAY:+:$WM_SWIFT_OVERLAY}${PYTHONPATH:+:$PYTHONPATH}"
fi
export PATH="$WM_RUNTIME/bin:$PATH"
if [[ -x "$WM_VENV/bin/python" ]]; then
    source "$WM_VENV/bin/activate"
fi
