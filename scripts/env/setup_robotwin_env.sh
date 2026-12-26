#!/usr/bin/env bash
# Provision and verify the standardized offline RoboTwin 2.0 runtime under $WM_RUNTIME:
#   - $WM_RUNTIME/offline/robotwin/       (relocatable Python+SAPIEN+mplib+curobo bundle + SHA256)
#   - $WM_RUNTIME/assets/robotwin/        (3D embodiment, object, and texture assets)
#   - $WM_RUNTIME/simulators/robotwin/    (RoboTwin benchmark runtime directory)
#   - $WM_RUNTIME/envs/robotwin/bin/sim_python.sh  (flock-safe node-local NVMe auto-restoring interpreter)
set -euo pipefail

export WM_ROOT="${WM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)}"
export WM_AG_DATA="${WM_AG_DATA:-$(cd -- "$WM_ROOT/../.." && pwd -P)}"
export WM_RUNTIME="${WM_RUNTIME:-$WM_AG_DATA/wm_runtime}"
source "$WM_ROOT/environments/sim/pins.env"

offline_dir="$WM_RUNTIME/$ROBOTWIN_OFFLINE_REL"
assets_dir="$WM_RUNTIME/$ROBOTWIN_ASSETS_REL"
sim_dir="$WM_RUNTIME/$ROBOTWIN_SIM_REL"
wrapper_path="$WM_RUNTIME/$ROBOTWIN_ENV_WRAPPER_REL"
archive_path="$offline_dir/$ROBOTWIN_ARCHIVE_NAME"

mkdir -p "$offline_dir" "$assets_dir" "$sim_dir" "$(dirname -- "$wrapper_path")"

if [[ ! -f "$archive_path" ]]; then
    echo "Offline RoboTwin archive missing: $archive_path" >&2
    echo "Place $ROBOTWIN_ARCHIVE_NAME (sha256=$ROBOTWIN_ARCHIVE_SHA256) in $offline_dir first." >&2
    exit 1
fi

printf '%s  %s\n' "$X11_ARCHIVE_SHA256" "$offline_dir/$X11_ARCHIVE_NAME" | sha256sum -c -
printf '%s  %s\n' "$ROBOTWIN_ARCHIVE_SHA256" "$archive_path" | sha256sum -c -

if [[ -f "$offline_dir/robotwin-benchmark.tar.gz" && ! -f "$sim_dir/.wm-ready" ]]; then
    tar -xzf "$offline_dir/robotwin-benchmark.tar.gz" -C "$sim_dir"
fi

mkdir -p "$sim_dir/assets"
for sub in background_texture embodiments files objects; do
    if [[ -e "$assets_dir/$sub" ]]; then
        rel=$(realpath --relative-to="$sim_dir/assets" "$assets_dir/$sub")
        ln -snf "$rel" "$sim_dir/assets/$sub"
    fi
done

# Minimal cloud images lack the X11 client libraries used by SAPIEN and OpenCV.
# Keep these separate from the 4.5 GB Python environment and the GPU driver.
if [[ ! -d "$WM_RUNTIME/envs/x11-jammy" ]]; then
    native=$(mktemp -d -- "$WM_RUNTIME/envs/.x11.XXXXXX")
    tar --no-same-owner -xzf "$offline_dir/$X11_ARCHIVE_NAME" -C "$native"
    chmod 0755 "$native"
    # Shared mounts can reject directory renames. Publish a relative link only
    # after extraction so both local and cloud mount prefixes work.
    ln -sT -- "${native##*/}" "$WM_RUNTIME/envs/x11-jammy"
fi

wrapper_tmp=$(mktemp -- "$wrapper_path.XXXXXX")
cat <<'EOF' > "$wrapper_tmp"
#!/usr/bin/env bash
set -euo pipefail

WRAPPER_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
WM_RUNTIME_DEFAULT=$(cd -- "$WRAPPER_DIR/../../.." && pwd -P)
export WM_RUNTIME="${WM_RUNTIME:-$WM_RUNTIME_DEFAULT}"
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$WM_RUNTIME/simulators/robotwin}"

ARCHIVE="$WM_RUNTIME/offline/robotwin/robotwin-py310-cu121-linux-x86_64.tar.gz"
EXPECTED_SHA="4c2aa0328a0cf98ca2d020954144a1b76724ba7c21901494d5bebc588ae1bc0e"
EXTRA_TAR="$WM_RUNTIME/offline/robotwin/site-extra.tar.gz"

CACHE_BASE="${WM_LOCAL_ENV_ROOT:-${TMPDIR:-/tmp}/wm-local-runtime-${UID}}"
LOCAL_STAGE="$CACHE_BASE/robotwin-py310"
ENV_ROOT="$LOCAL_STAGE/robotwin-env"
EXTRA_DIR="$LOCAL_STAGE/site-extra"

if [[ ! -f "$ENV_ROOT/.wm-ready-$EXPECTED_SHA" ]]; then
    mkdir -p -- "$CACHE_BASE"
    (
        flock 9 || exit 1
        if [[ -f "$ENV_ROOT/.wm-ready-$EXPECTED_SHA" ]]; then
            exit 0
        fi
        printf '%s  %s\n' "$EXPECTED_SHA" "$ARCHIVE" | sha256sum -c - >&2
        unpack=$(mktemp -d -- "$CACHE_BASE/.stage-robotwin.XXXXXX")
        trap 'rm -rf -- "$unpack"' EXIT
        tar --no-same-owner -xzf "$ARCHIVE" -C "$unpack"
        staged_env="$unpack/robotwin-env"
        "$staged_env/python/cpython-3.10-linux-x86_64-gnu/bin/python3.10" -I "$staged_env/repair_paths.py" "$staged_env" >&2
        if [[ -f "$EXTRA_TAR" ]]; then
            mkdir -p -- "$unpack/site-extra"
            tar --no-same-owner -xzf "$EXTRA_TAR" -C "$unpack/site-extra"
        fi
        touch "$staged_env/.wm-ready-$EXPECTED_SHA"
        rm -rf -- "$LOCAL_STAGE"
        mv -T -- "$unpack" "$LOCAL_STAGE"
        trap - EXIT
    ) 9>"$CACHE_BASE/.robotwin-stage.lock"
fi

PP_PARTS=()
[[ -z "${WM_ROOT:-}" ]] || PP_PARTS+=("$WM_ROOT")
PP_PARTS+=("$ROBOTWIN_ROOT")
[[ ! -d "$EXTRA_DIR" ]] || PP_PARTS+=("$EXTRA_DIR")
[[ -z "${PYTHONPATH:-}" ]] || PP_PARTS+=("$PYTHONPATH")
JOINED_PP=$(IFS=:; printf '%s' "${PP_PARTS[*]}")

# run.sh resets LD_LIBRARY_PATH and points JIT caches at one shared directory.
# Isolate mutable compiler/shader/font caches per worker slot after run.sh runs.
exec bash "$ENV_ROOT/run.sh" env PYTHONPATH="$JOINED_PP" bash -c '
    libs="$WM_RUNTIME/envs/x11-jammy/lib"
    if [[ -d "$libs" ]]; then
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$libs"
    fi
    if [[ "${WM_WORKER_SLOT:-}" =~ ^[A-Za-z0-9_.-]{1,32}$ ]]; then
        slot_key="slot-$WM_WORKER_SLOT"
    else
        slot_key="pid-$$"
    fi
    slot_cache="/tmp/wm-robotwin-cache-${UID:-0}/$slot_key"
    export WARP_CACHE_PATH="$slot_cache/warp"
    export MPLCONFIGDIR="$slot_cache/matplotlib"
    export NUMBA_CACHE_DIR="$slot_cache/numba"
    export TRITON_CACHE_DIR="$slot_cache/triton"
    export TORCHINDUCTOR_CACHE_DIR="$slot_cache/torchinductor"
    export CUDA_CACHE_PATH="$slot_cache/cuda"
    export __GL_SHADER_DISK_CACHE_PATH="$slot_cache/nvidia-gl"
    export XDG_CACHE_HOME="$slot_cache/xdg"
    export XDG_RUNTIME_DIR="$slot_cache/runtime"
    mkdir -p -- "$WARP_CACHE_PATH" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$TRITON_CACHE_DIR" \
        "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$__GL_SHADER_DISK_CACHE_PATH" \
        "$XDG_CACHE_HOME" "$XDG_RUNTIME_DIR"
    chmod 700 "$XDG_RUNTIME_DIR" 2>/dev/null || true
    exec python "$@"
' sim_python "$@"
EOF
chmod 0755 "$wrapper_tmp"
"$wrapper_tmp" - <<'PY'
import ctypes
import os
from pathlib import Path

import cv2
import mplib
import sapien
import torch

# A successful import alone can silently fall back to the build host's X11.
native = (Path(os.environ["WM_RUNTIME"]) / "envs/x11-jammy/lib").resolve()
required = ("libX11.so.6", "libXext.so.6", "libxcb.so.1", "libXau.so.6", "libXdmcp.so.6")
for library in required:
    ctypes.CDLL(library)
maps = Path("/proc/self/maps").read_text().splitlines()
loaded = {Path(parts[5]) for line in maps if len(parts := line.split(maxsplit=5)) == 6}
for library in required:
    if native / library not in loaded:
        raise SystemExit(f"RoboTwin did not load the offline library {library}")
print("[wm-robotwin] Ready:", torch.__version__, sapien.__version__, cv2.__version__)
PY
mv -T -- "$wrapper_tmp" "$wrapper_path"

touch "$sim_dir/.wm-ready"
date -u +%FT%TZ > "$WM_RUNTIME/envs/robotwin/.wm-ready"
