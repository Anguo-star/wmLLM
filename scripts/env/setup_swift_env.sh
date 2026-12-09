#!/usr/bin/env bash
# One-time installation/rebuild; training does not call this script automatically.
set -euo pipefail
profile=bf16
offline=false
relock=false
for arg; do
    case "$arg" in
        --offline) offline=true ;;
        --fp8) profile=fp8 ;;
        --fp8-gdn) profile=fp8-gdn ;;
        --qwen4) profile=qwen4 ;;
        --relock) relock=true ;;
        *) echo "Usage: $0 [--offline] [--fp8 | --fp8-gdn | --qwen4] [--relock]" >&2; exit 2 ;;
    esac
done
if $relock && { $offline || [[ $profile == qwen4 || $profile == fp8-gdn ]]; }; then
    echo 'Use --relock with an online BF16 or FP8 build.' >&2; exit 2
fi
case $profile in
    qwen4) export WM_SWIFT_PROFILE=bf16 ;;
    fp8-gdn) export WM_SWIFT_PROFILE=fp8 ;;
    *) export WM_SWIFT_PROFILE=$profile ;;
esac
source "$(dirname -- "${BASH_SOURCE[0]}")/wm_env.sh"
requirements="$WM_ROOT/environments/swift"
offline_dir=${WM_OFFLINE_DIR:-$WM_RUNTIME/offline}
shared_runtime=$(dirname -- "$offline_dir")
bundle="$offline_dir/$profile"
stage=
upload_stage=
cleanup() {
    [[ -z $stage ]] || rm -rf -- "$stage"
    [[ -z $upload_stage ]] || rm -f -- "$upload_stage"
}
trap cleanup EXIT

if [[ $profile == fp8-gdn ]]; then
    lock="$requirements/requirements-fp8-gdn.lock"
    overlay=$(wm_fp8_gdn_bundle)
    if [[ -s $overlay ]]; then
        echo "Ready. Hopper GDN overlay is installed in $overlay"
        exit 0
    fi
    [[ -x "$WM_VENV/bin/python" && -f "$WM_VENV/.wm-ready" ]] || {
        echo "Install the FP8 environment before adding the Hopper GDN overlay." >&2; exit 1;
    }
    uv=$(command -v uv) || { echo 'Install uv first.' >&2; exit 1; }
    install_options=()
    if $offline; then
        install_options=(--offline --no-index --find-links "${WM_FP8_WHEELS:-$offline_dir/fp8/wheels}")
    fi
    stage=$(mktemp -d -- "${TMPDIR:-/tmp}/wm-swift-gdn-build.XXXXXX")
    mkdir -- "$stage/overlay"
    "$uv" pip install --python "$WM_VENV/bin/python" --target "$stage/overlay" \
        --no-deps --only-binary :all: --link-mode copy "${install_options[@]}" -r "$lock"
    cp -- "$lock" "$stage/overlay/requirements.pinned"
    tar -czf "$stage/overlay.tar.gz" -C "$stage/overlay" .
    mkdir -p -- "${overlay%/*}"
    upload_stage=$(mktemp -- "${overlay%/*}/.swift-fp8-gdn.XXXXXX")
    install -m 0644 -- "$stage/overlay.tar.gz" "$upload_stage"
    mv -T -- "$upload_stage" "$overlay"
    echo "Ready. Hopper GDN overlay is installed in $overlay"
    exit 0
fi

if $offline; then
    [[ -s "$bundle/uv-cache.tar" && -s "$bundle/.wm-ready" ]] || {
        echo "Offline bundle is not ready: $bundle" >&2; exit 1;
    }
    stage=$(mktemp -d -- "${TMPDIR:-/tmp}/wm-swift-setup.XXXXXX")
    export UV_OFFLINE=1 UV_CACHE_DIR="$stage/cache"
    mkdir -p "$UV_CACHE_DIR"
    tar -xf "$bundle/uv-cache.tar" -C "$UV_CACHE_DIR"
fi

mkdir -p "$WM_RUNTIME"/{bin,python,envs,logs,outputs,data/processed} "$UV_CACHE_DIR"
uv_path=$(command -v uv || true)
if $offline && [[ -x "$shared_runtime/bin/uv" ]]; then uv_path="$shared_runtime/bin/uv"; fi
[[ -n $uv_path ]] || { echo 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/' >&2; exit 1; }
if [[ "$uv_path" != "$WM_RUNTIME/bin/uv" ]]; then
    if [[ ! -x "$WM_RUNTIME/bin/uv" ]]; then cp -- "$uv_path" "$WM_RUNTIME/bin/uv"; fi
fi
uv="$WM_RUNTIME/bin/uv"

python_version=3.11.14
lock=requirements.lock
input=requirements.in
sync_options=(--torch-backend cu126 --link-mode copy)
if [[ -d "$offline_dir/wheels" ]]; then
    sync_options+=(--find-links "$offline_dir/wheels")
fi
if [[ $profile == fp8 ]]; then
    python_version=3.12.14
    lock=requirements-fp8.lock
    input=requirements-fp8.in
    wheels=${WM_FP8_WHEELS:-$bundle/wheels}
    [[ -d $wheels ]] || { echo "Transformer Engine wheel directory not found: $wheels" >&2; exit 1; }
    sync_options+=(--find-links "$wheels" --only-binary transformer-engine-torch)
fi
python_minor=${python_version%.*}
python_name="cpython-${python_version}-linux-x86_64-gnu"
python_dir="$WM_RUNTIME/python/$python_name"
if [[ ! -f "$python_dir/.wm-copy-complete" ]]; then
    if $offline; then
        python_source="$shared_runtime/python/$python_name"
        [[ -x "$python_source/bin/python$python_minor" ]] || {
            echo "Offline Python interpreter not found: $python_source" >&2; exit 1;
        }
    else
        # Python downloads use a local filesystem for uv's locks.
        stage=$(mktemp -d -- "${TMPDIR:-/tmp}/wm-swift-setup.XXXXXX")
        UV_PYTHON_INSTALL_DIR="$stage/python" "$uv" python install "$python_version" --no-bin
        python_source="$stage/python/$python_name"
    fi
    mkdir -p "$python_dir"
    cp -a -- "$python_source/." "$python_dir/"
    touch "$python_dir/.wm-copy-complete"
fi

if [[ $profile == qwen4 ]]; then
    overlay="$WM_RUNTIME/overlays/swift-qwen4"
    mkdir -p "$overlay"
    "$uv" pip install --python "$python_dir/bin/python$python_minor" --target "$overlay" \
        --no-deps --only-binary :all: --link-mode copy -r "$requirements/requirements-qwen4.lock"
    cp -- "$requirements/requirements-qwen4.lock" "$overlay/requirements.pinned"
    echo "Ready. Qwen4 packages are installed in $overlay"
    exit 0
fi

if [[ ! -x "$WM_VENV/bin/python" ]]; then
    "$uv" venv --python "$python_dir/bin/python$python_minor" "$WM_VENV"
fi
rm -f -- "$WM_VENV/.wm-ready"
unset SETUPTOOLS_USE_DISTUTILS
export DS_BUILD_OPS=0
if $relock || [[ ! -f "$requirements/$lock" ]]; then
    "$uv" pip compile "$requirements/$input" --python "$WM_VENV/bin/python" \
        "${sync_options[@]}" --no-header --output-file "$requirements/$lock"
fi
"$uv" pip sync "$requirements/$lock" --python "$WM_VENV/bin/python" "${sync_options[@]}"
swift_pkg_spec="${SWIFT_DIR:-git+https://github.com/modelscope/ms-swift.git@7bbbe488b19f303c92ae62f60777e1d02eb893bd}"
"$uv" pip install --python "$WM_VENV/bin/python" --no-deps --no-build-isolation --reinstall-package ms-swift "$swift_pkg_spec"
"$WM_VENV/bin/python" "$WM_ROOT/scripts/env/fix_decord_wheel_tag.py"
"$uv" pip check --python "$WM_VENV/bin/python"
if [[ $profile == fp8 ]]; then
    wm_set_cuda_library_path
    "$WM_VENV/bin/python" "$WM_ROOT/scripts/env/check_swift_fp8.py"
else
    "$WM_VENV/bin/python" "$WM_ROOT/scripts/env/check_swift_env.py"
fi
date -u +%FT%TZ > "$WM_VENV/.wm-ready"
echo "Ready. Swift environment is installed in $WM_VENV"
