#!/usr/bin/env bash
# Compatibility entry point for existing Linux workflows.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
runtime=${WM_RUNTIME:-${WM_AG_DATA:-$(dirname "$(dirname "$root")")}/wm_runtime}
uv="$runtime/bin/uv"
[[ -x "$uv" ]] || uv=$(command -v uv)
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$runtime/python}"
exec "$uv" run --no-project --python 3.12 "$root/scripts/env/setup_inspatio_env.py" "$@"
