#!/usr/bin/env bash
# One-time installation/rebuild of the persistent external AReaL-v2 environment.
set -euo pipefail

skip_gpu=false
pack_only=false
pack_bundle=true
extra=cuda
for arg; do
    case "$arg" in
        --skip-gpu-check) skip_gpu=true ;;
        --pack-bundle) pack_only=true; pack_bundle=true ;;
        --no-pack-bundle) pack_bundle=false ;;
        --extra=*) extra=${arg#*=} ;;
        *)
            echo "Usage: $0 [--extra=cuda|sglang] [--skip-gpu-check] [--pack-bundle | --no-pack-bundle]" >&2
            exit 2
            ;;
    esac
done

export WM_RUNTIME_PROFILE=areal
export WM_LOCAL_ENV_CACHE=0
source "$(dirname -- "${BASH_SOURCE[0]}")/wm_env.sh"
source "$WM_ROOT/environments/areal/pins.env"

python_version=3.12.14
python_minor=${python_version%.*}
python_name="cpython-${python_version}-linux-x86_64-gnu"
python_dir="$WM_RUNTIME/python/$python_name"
python_bin="$python_dir/bin/python$python_minor"
stage_dir=""
cleanup_stage() {
    [[ -z "$stage_dir" ]] || rm -rf -- "$stage_dir"
}
trap cleanup_stage EXIT

pack_local_bundle() {
    [[ -f "$WM_VENV/.wm-ready" ]] || {
        echo "Cannot pack bundle: $WM_VENV/.wm-ready is missing." >&2
        exit 1
    }
    mkdir -p -- "$WM_RUNTIME/overlays"
    local bundle="$WM_RUNTIME/overlays/areal-py312.tar"
    local stamp="$WM_RUNTIME/overlays/areal-py312.stamp"
    local tmp_bundle="$WM_RUNTIME/overlays/.areal-py312.tar.tmp.$$"
    local ready_ts
    ready_ts=$(<"$WM_VENV/.wm-ready")
    echo "[wm-areal-setup] Packing single-file local cache bundle -> $bundle"
    rm -f -- "$tmp_bundle"
    tar -C "$WM_RUNTIME" -cf "$tmp_bundle" "python/$python_name" "envs/areal-py312"
    mv -f -- "$tmp_bundle" "$bundle"
    printf '%s|%s\n' "$ready_ts" "$AREAL_COMMIT" > "$stamp"
    echo "[wm-areal-setup] Bundle ready: $(ls -lh "$bundle" | awk '{print $5}') ($bundle)"
}

if $pack_only; then
    pack_local_bundle
    exit 0
fi

mkdir -p "$WM_RUNTIME"/{bin,python,envs,logs,outputs} "$UV_CACHE_DIR"
uv="$WM_RUNTIME/bin/uv"
if [[ ! -x "$uv" ]]; then
    uv=$(command -v uv) || { echo 'Install uv first.' >&2; exit 1; }
fi

[[ -x "$python_bin" ]] || {
    echo "Managed Python $python_version not found at $python_bin" >&2
    exit 1
}

areal_src="${AREAL_DIR:-}"
if [[ -z "$areal_src" ]]; then
    stage_dir=$(mktemp -d -- "${TMPDIR:-/tmp}/wm-areal-src.XXXXXX")
    areal_src="$stage_dir/AReaL"
    echo "[wm-areal-setup] Fetching pinned AReaL $AREAL_VERSION ($AREAL_COMMIT) from $AREAL_REPO ..."
    git clone --filter=blob:none "$AREAL_REPO" "$areal_src"
    git -C "$areal_src" checkout --detach "$AREAL_COMMIT"
fi

[[ -f "$areal_src/pyproject.toml" && -f "$areal_src/uv.lock" ]] || {
    echo "AReaL package source incomplete: $areal_src" >&2
    exit 1
}

rm -f -- "$WM_VENV/.wm-ready"
unset SETUPTOOLS_USE_DISTUTILS

echo "[wm-areal-setup] Installing locked dependencies + non-editable areal==$AREAL_VERSION -> $WM_VENV (extra=$extra)"
UV_PROJECT_ENVIRONMENT="$WM_VENV" \
UV_CACHE_DIR="$UV_CACHE_DIR" \
UV_LINK_MODE=copy \
UV_PYTHON_PREFERENCE=only-system \
"$uv" sync \
    --project "$areal_src" \
    --locked \
    --no-editable \
    --extra "$extra" \
    --no-dev \
    --python "$python_bin" \
    --link-mode copy

UV_CACHE_DIR="$UV_CACHE_DIR" UV_LINK_MODE=copy \
"$uv" pip install --python "$WM_VENV/bin/python" --no-deps --no-build-isolation --reinstall-package areal "$areal_src"

wm_set_cuda_library_path
check_args=()
if ! $skip_gpu; then
    check_args+=(--gpu)
fi
"$WM_VENV/bin/python" "$WM_ROOT/scripts/env/check_areal_env.py" "${check_args[@]}"

date -u +%FT%TZ > "$WM_VENV/.wm-ready"
if $pack_bundle; then
    pack_local_bundle
fi
echo "Ready. AReaL-v2 environment is installed in $WM_VENV"
