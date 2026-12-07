#!/usr/bin/env bash
# One-time installation/rebuild of the persistent external AReaL-v2 environment.
set -euo pipefail

skip_gpu=false
extra=cuda
for arg; do
    case "$arg" in
        --skip-gpu-check) skip_gpu=true ;;
        --extra=*) extra=${arg#*=} ;;
        *)
            echo "Usage: $0 [--extra=cuda|sglang] [--skip-gpu-check]" >&2
            exit 2
            ;;
    esac
done

export WM_RUNTIME_PROFILE=areal
source "$(dirname -- "${BASH_SOURCE[0]}")/wm_env.sh"

[[ -f "$AREAL_DIR/pyproject.toml" && -f "$AREAL_DIR/uv.lock" ]] || {
    echo "External AReaL-v2 checkout not found or incomplete: $AREAL_DIR" >&2
    exit 1
}

mkdir -p "$WM_RUNTIME"/{bin,python,envs,logs,outputs} "$UV_CACHE_DIR"
uv="$WM_RUNTIME/bin/uv"
if [[ ! -x "$uv" ]]; then
    uv=$(command -v uv) || { echo 'Install uv first.' >&2; exit 1; }
fi

python_version=3.12.14
python_minor=${python_version%.*}
python_name="cpython-${python_version}-linux-x86_64-gnu"
python_dir="$WM_RUNTIME/python/$python_name"
python_bin="$python_dir/bin/python$python_minor"
[[ -x "$python_bin" ]] || {
    echo "Managed Python $python_version not found at $python_bin" >&2
    exit 1
}

rm -f -- "$WM_VENV/.wm-ready"
unset SETUPTOOLS_USE_DISTUTILS

echo "[wm-areal-setup] Syncing AReaL-v2 ($AREAL_DIR) -> $WM_VENV (extra=$extra)"
UV_PROJECT_ENVIRONMENT="$WM_VENV" \
UV_CACHE_DIR="$UV_CACHE_DIR" \
UV_LINK_MODE=copy \
UV_PYTHON_PREFERENCE=only-system \
"$uv" sync \
    --project "$AREAL_DIR" \
    --locked \
    --extra "$extra" \
    --no-dev \
    --python "$python_bin" \
    --link-mode copy

wm_set_cuda_library_path
check_args=()
if ! $skip_gpu; then
    check_args+=(--gpu)
fi
"$WM_VENV/bin/python" "$WM_ROOT/scripts/env/check_areal_env.py" "${check_args[@]}"

date -u +%FT%TZ > "$WM_VENV/.wm-ready"
echo "Ready. AReaL-v2 environment is installed in $WM_VENV"
