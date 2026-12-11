#!/usr/bin/env bash
# Source this file; paths can be overridden before sourcing.
export CODE_DIR="${CODE_DIR:-${WM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)}}"
CODE_DIR=$(cd -- "$CODE_DIR" && pwd -P) || return 1
export WM_ROOT="$CODE_DIR"
# Resolve relative roots against the checkout before any launcher changes directory.
wm_code_path() {
    if [[ $1 == /* ]]; then realpath -m -- "$1"; else realpath -m -- "$CODE_DIR/$1"; fi
}
export WM_AG_DATA="$(wm_code_path "${WM_AG_DATA:-../..}")"
export DATA_DIR="$(wm_code_path "${DATA_DIR:-$WM_AG_DATA/data}")"
export MODELS_DIR="$(wm_code_path "${MODELS_DIR:-$WM_AG_DATA/models}")"
export RUNTIME_DIR="$(wm_code_path "${RUNTIME_DIR:-${WM_RUNTIME:-$WM_AG_DATA/wm_runtime}}")"
export WM_RUNTIME="$RUNTIME_DIR"

# An explicit FineART recipe can select the backend before activating its venv.
wm_apply_recipe_runtime() {
    local recipe=${TRAIN_CONFIG:-} arg resolved
    local -a settings
    for arg in "$@"; do
        [[ $arg != -- ]] || break
        case "$arg" in --TRAIN_CONFIG|--TRAIN_CONFIG=*) recipe=1; break ;; esac
    done
    [[ -n $recipe ]] || return 0

    resolved=$(python3 "$WM_ROOT/wmllm/trainer/sft.py" --recipe-runtime "$@") || return
    mapfile -t settings <<< "$resolved"
    export WM_SWIFT_PROFILE="${WM_SWIFT_PROFILE:-${settings[0]}}"
    if [[ -n ${settings[1]:-} ]]; then export SWIFT_DIR="${settings[1]}"; fi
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
_WM_EXPLICIT_VENV=${WM_VENV:+1}
if [[ $WM_RUNTIME_PROFILE == areal ]]; then
    export WM_VENV="${WM_VENV:-$WM_RUNTIME/envs/areal-py312}"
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
    if [[ -z ${SWIFT_DIR:-} && -d "$WM_AG_DATA/code/$wm_swift_repo/swift" ]]; then
        export SWIFT_DIR="$WM_AG_DATA/code/$wm_swift_repo"
    fi
fi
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

wm_stage_areal_local() {
    # Stage areal-py312 + managed CPython onto node-local NVMe to avoid SFS Turbo
    # metadata latency during multi-process SGLang/FSDP/Ray Python imports.
    local mode="${WM_LOCAL_ENV_CACHE:-auto}"
    [[ "$mode" != "0" && "$mode" != "false" && "$mode" != "off" ]] || return 0
    [[ -z "${_WM_EXPLICIT_VENV:-}" ]] || return 0
    [[ "${WM_RUNTIME_PROFILE:-}" == "areal" ]] || return 0

    local shared_venv="$WM_RUNTIME/envs/areal-py312"
    local bundle="$WM_RUNTIME/overlays/areal-py312.tar"
    local bundle_stamp="$WM_RUNTIME/overlays/areal-py312.stamp"
    [[ -f "$shared_venv/.wm-ready" ]] || return 0

    # In auto mode, stage only when a fast single-file bundle exists (or mode=1).
    if [[ "$mode" == "auto" && ! -s "$bundle" ]]; then
        return 0
    fi

    local cache_base="${WM_LOCAL_ENV_ROOT:-${TMPDIR:-/tmp}/wm-local-runtime-${UID}}"
    local local_root="$cache_base/areal-py312"
    local local_venv="$local_root/envs/areal-py312"
    local expected_stamp
    if [[ -s "$bundle_stamp" ]]; then
        expected_stamp=$(<"$bundle_stamp")
    else
        expected_stamp=$(<"$shared_venv/.wm-ready")
    fi

    # Fast cache hit path (0.01s)
    if [[ -f "$local_root/.wm-local-stamp" && "$(<"$local_root/.wm-local-stamp")" == "$expected_stamp" && -x "$local_venv/bin/python" ]]; then
        export WM_VENV="$local_venv"
        export VIRTUAL_ENV="$local_venv"
        export PATH="$local_venv/bin:$PATH"
        return 0
    fi

    # Require at least 25 GiB free on local cache filesystem before staging.
    mkdir -p -- "$cache_base" 2>/dev/null || return 0
    local avail_kb
    avail_kb=$(df -Pk "$cache_base" 2>/dev/null | awk 'NR==2 {print $4}')
    if [[ -z "$avail_kb" || "$avail_kb" -lt 26214400 ]]; then
        printf '[wm-env] Local cache %s has <25 GiB free; using shared venv %s\n' "$cache_base" "$shared_venv" >&2
        return 0
    fi

    (
        flock 9 || exit 1
        if [[ -f "$local_root/.wm-local-stamp" && "$(<"$local_root/.wm-local-stamp")" == "$expected_stamp" && -x "$local_venv/bin/python" ]]; then
            exit 0
        fi
        local unpack
        unpack=$(mktemp -d -- "$cache_base/.stage-areal.XXXXXX") || exit 1
        trap 'rm -rf -- "$unpack"' EXIT

        if [[ -s "$bundle" ]]; then
            printf '[wm-env] Staging local NVMe areal-py312 from %s -> %s ...\n' "$bundle" "$local_root" >&2
            tar -xf "$bundle" -C "$unpack" || exit 1
        else
            printf '[wm-env] Staging local NVMe areal-py312 directly from %s -> %s ...\n' "$WM_RUNTIME" "$local_root" >&2
            local py_target py_name
            py_target=$(readlink -f -- "$shared_venv/bin/python")
            py_name=$(basename -- "$(dirname -- "$(dirname -- "$py_target")")")
            tar -C "$WM_RUNTIME" -cf - "python/$py_name" "envs/areal-py312" | tar -C "$unpack" -xf - || exit 1
        fi

        local staged_venv="$unpack/envs/areal-py312"
        local py_dir
        py_dir=$(find "$unpack/python" -mindepth 1 -maxdepth 1 -type d | head -n 1)
        [[ -n "$py_dir" && -d "$staged_venv/bin" ]] || exit 1
        local py_rel="${py_dir#"$unpack/"}"
        local final_py_home="$local_root/$py_rel/bin"
        local final_py_bin="$final_py_home/python3.12"
        [[ -x "$py_dir/bin/python3.12" ]] || final_py_bin="$final_py_home/python3"

        # Relocate python symlink, pyvenv.cfg, and console script shebangs to local NVMe.
        ln -snf "$final_py_bin" "$staged_venv/bin/python"
        ln -snf python "$staged_venv/bin/python3"
        ln -snf python "$staged_venv/bin/python3.12"
        if [[ -f "$staged_venv/pyvenv.cfg" ]]; then
            sed -i "s|^home = .*|home = $final_py_home|" "$staged_venv/pyvenv.cfg"
        fi
        local old_venv_prefix="$shared_venv"
        local f first_line
        for f in "$staged_venv/bin"/*; do
            [[ -f "$f" && ! -L "$f" ]] || continue
            IFS= read -r first_line < "$f" || true
            case "$first_line" in
                "#!"*"/areal-py312/bin/python"*)
                    sed -i "1s|^#!.*|#!$local_venv/bin/python|" "$f"
                    ;;
            esac
        done
        if [[ -f "$staged_venv/bin/activate" ]]; then
            sed -i "s|VIRTUAL_ENV=.*|VIRTUAL_ENV='$local_venv'|g" "$staged_venv/bin/activate"
        fi
        printf '%s\n' "$expected_stamp" > "$unpack/.wm-local-stamp"
        rm -rf -- "$local_root"
        mv -T -- "$unpack" "$local_root"
        trap - EXIT
    ) 9>"$cache_base/.areal-stage.lock" || {
        printf '[wm-env] Local staging failed; falling back to shared venv %s\n' "$shared_venv" >&2
        return 0
    }

    if [[ -x "$local_venv/bin/python" ]]; then
        export WM_VENV="$local_venv"
        export VIRTUAL_ENV="$local_venv"
        export PATH="$local_venv/bin:$PATH"
    fi
}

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
    export PYTHONPATH="$WM_ROOT${AREAL_DIR:+:$AREAL_DIR}${PYTHONPATH:+:$PYTHONPATH}"
else
    export PYTHONPATH="$WM_ROOT${SWIFT_DIR:+:$SWIFT_DIR}${WM_SWIFT_OVERLAY:+:$WM_SWIFT_OVERLAY}${PYTHONPATH:+:$PYTHONPATH}"
fi
export PATH="$WM_RUNTIME/bin:$PATH"
if [[ -x "$WM_VENV/bin/python" ]]; then
    source "$WM_VENV/bin/activate"
fi
