#!/usr/bin/env bash
# One-time installation/rebuild of the isolated headless MuJoCo environment
# (wm_runtime/envs/fineart-mujoco-py310, locked via environments/sim/requirements-mujoco.lock).
set -euo pipefail

export WM_ROOT="${WM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)}"
export WM_AG_DATA="${WM_AG_DATA:-$(cd -- "$WM_ROOT/../.." && pwd -P)}"
export WM_RUNTIME="${WM_RUNTIME:-$WM_AG_DATA/wm_runtime}"
export MUJOCO_VENV="${MUJOCO_VENV:-$WM_RUNTIME/envs/fineart-mujoco-py310}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/wm-uv-cache-${UID}}"
export UV_LINK_MODE=copy

lock_file="$WM_ROOT/environments/sim/requirements-mujoco.lock"
[[ -f "$lock_file" ]] || { echo "Lock file not found: $lock_file" >&2; exit 1; }

uv="$WM_RUNTIME/bin/uv"
if [[ ! -x "$uv" ]]; then
    uv=$(command -v uv) || { echo "Install uv first." >&2; exit 1; }
fi

if [[ ! -x "$MUJOCO_VENV/bin/python" ]]; then
    "$uv" venv --python python3 "$MUJOCO_VENV"
fi

"$uv" pip install --python "$MUJOCO_VENV/bin/python" --link-mode copy -r "$lock_file" "numpy>=1.26,<3"
"$MUJOCO_VENV/bin/python" -c 'import mujoco, numpy, PIL; print("Ready: mujoco", mujoco.__version__, "in", "'"$MUJOCO_VENV"'")'
