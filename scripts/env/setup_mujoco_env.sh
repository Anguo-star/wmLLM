#!/usr/bin/env bash
# One-time installation/rebuild of the isolated headless MuJoCo environment
# (wm_runtime/envs/fineart-mujoco-py310, locked via environments/sim/requirements-mujoco.lock).
set -euo pipefail

export WM_ROOT="${WM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)}"
export WM_AG_DATA="${WM_AG_DATA:-$(cd -- "$WM_ROOT/../.." && pwd -P)}"
export WM_RUNTIME="${WM_RUNTIME:-$WM_AG_DATA/wm_runtime}"
source "$WM_ROOT/environments/sim/pins.env"
export MUJOCO_VENV="${MUJOCO_VENV:-$WM_RUNTIME/$MUJOCO_VENV_REL}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/wm-uv-cache-${UID}}"
export UV_LINK_MODE=copy

lock_file="$WM_ROOT/environments/sim/requirements-mujoco.lock"
[[ -f "$lock_file" ]] || { echo "Lock file not found: $lock_file" >&2; exit 1; }

uv="$WM_RUNTIME/bin/uv"
if [[ ! -x "$uv" ]]; then
    uv=$(command -v uv) || { echo "Install uv first." >&2; exit 1; }
fi

base_python="/usr/bin/python3.10"
if [[ ! -x "$base_python" ]]; then
    base_python=$(command -v python3.10 || command -v python3) || { echo "Install python3 first." >&2; exit 1; }
fi

if [[ ! -x "$MUJOCO_VENV/bin/python" ]]; then
    "$uv" venv --python "$base_python" "$MUJOCO_VENV"
else
    if [[ -L "$MUJOCO_VENV/bin/python" && "$(readlink "$MUJOCO_VENV/bin/python")" == "/usr/bin/python" ]]; then
        tmp_py=$(mktemp -u "$MUJOCO_VENV/bin/.python.XXXXXX")
        ln -s "$base_python" "$tmp_py"
        mv -Tf "$tmp_py" "$MUJOCO_VENV/bin/python"
    fi
    if [[ -f "$MUJOCO_VENV/pyvenv.cfg" ]] && grep -q '^include-system-site-packages = true$' "$MUJOCO_VENV/pyvenv.cfg"; then
        tmp_cfg=$(mktemp "$MUJOCO_VENV/.pyvenv.cfg.XXXXXX")
        sed 's/^include-system-site-packages = true$/include-system-site-packages = false/' "$MUJOCO_VENV/pyvenv.cfg" > "$tmp_cfg"
        chmod 0644 "$tmp_cfg"
        mv -f "$tmp_cfg" "$MUJOCO_VENV/pyvenv.cfg"
    fi
fi

"$uv" pip install --python "$MUJOCO_VENV/bin/python" --link-mode copy -r "$lock_file" "numpy>=1.26,<3"

osmesa_archive="$WM_RUNTIME/$MUJOCO_OSMESA_OFFLINE_REL/$MUJOCO_OSMESA_ARCHIVE_NAME"
libedit_archive="$WM_RUNTIME/$MUJOCO_OSMESA_OFFLINE_REL/libedit2-jammy-x86_64.tar.gz"
libedit_sha256="616f9bfa1b25236ff9bbf627e6f1cfe5fe83bd6f991213a98d2bc50b9b9f3580"
native_root="$MUJOCO_VENV/native"
native_libdir="$native_root/usr/lib/x86_64-linux-gnu"
if [[ -f "$osmesa_archive" ]]; then
    printf '%s  %s\n' "$MUJOCO_OSMESA_ARCHIVE_SHA256" "$osmesa_archive" | sha256sum -c -
    if [[ ! -f "$native_root/.wm-ready-$MUJOCO_OSMESA_ARCHIVE_SHA256" ]]; then
        mkdir -p -- "$native_root"
        if [[ ! -f "$native_libdir/libOSMesa.so.8" || ! -f "$native_libdir/libGL.so.1" ]]; then
            tar --no-same-owner -xzf "$osmesa_archive" -C "$native_root"
        fi
        touch "$native_root/.wm-ready-$MUJOCO_OSMESA_ARCHIVE_SHA256"
    fi
fi
if [[ -f "$libedit_archive" ]]; then
    printf '%s  %s\n' "$libedit_sha256" "$libedit_archive" | sha256sum -c -
    if [[ ! -f "$native_root/.wm-ready-$libedit_sha256" || ! -f "$native_libdir/libedit.so.2" ]]; then
        mkdir -p -- "$native_root"
        tar --no-same-owner -xzf "$libedit_archive" -C "$native_root"
        touch "$native_root/.wm-ready-$libedit_sha256"
    fi
fi

site_pkg=$("$MUJOCO_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
rm -f "$site_pkg/sitecustomize.py"
cat > "$site_pkg/_wm_mujoco_bootstrap.py" <<'PY'
"""Persistent headless pure-CPU OSMesa & 1-thread bootstrap for `fineart-mujoco-py310`."""
from __future__ import annotations
import ctypes, ctypes.util, os, sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "LP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MUJOCO_GL", "osmesa")

if os.environ.get("MUJOCO_GL", "osmesa").lower() == "osmesa":
    _native = Path(sys.prefix) / "native" / "usr" / "lib" / "x86_64-linux-gnu"
    if _native.is_dir() and not (ctypes.util.find_library("OSMesa") and ctypes.util.find_library("GL")):
        _x11 = Path(sys.prefix).parent / "x11-jammy" / "lib"
        if _x11.is_dir():
            for _so in ("libmd.so.0", "libbsd.so.0", "libXau.so.6", "libXdmcp.so.6", "libxcb.so.1", "libX11.so.6", "libXext.so.6"):
                _p = _x11 / _so
                if _p.is_file():
                    ctypes.CDLL(str(_p), mode=ctypes.RTLD_GLOBAL)
        for _so in ("libglvnd.so.0", "libGLdispatch.so.0", "libGLX.so.0", "libOpenGL.so.0", "libGL.so.1", "libdrm.so.2", "libglapi.so.0", "libicudata.so.70", "libicuuc.so.70", "libxml2.so.2", "libedit.so.2", "libLLVM-15.so.1", "libOSMesa.so.8"):
            _p = _native / _so
            if _p.is_file():
                ctypes.CDLL(str(_p), mode=ctypes.RTLD_GLOBAL)
        _orig_find = ctypes.util.find_library
        def _find_lib(name: str) -> str | None:
            found = _orig_find(name)
            if found:
                return found
            alias = {"OSMesa": "libOSMesa.so.8", "GL": "libGL.so.1"}.get(name)
            return str(_native / alias) if (alias and (_native / alias).is_file()) else None
        ctypes.util.find_library = _find_lib
PY
printf 'import _wm_mujoco_bootstrap\n' > "$site_pkg/_wm_mujoco_bootstrap.pth"

if [[ -d "$native_libdir" ]]; then
    export LD_LIBRARY_PATH="$native_libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1

CUDA_VISIBLE_DEVICES="" "$MUJOCO_VENV/bin/python" -c '
import mujoco, numpy, PIL, yaml
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><light pos=\"0 0 2\"/><geom type=\"box\" size=\"0.1 0.1 0.1\"/></worldbody></mujoco>")
d = mujoco.MjData(m)
mujoco.mj_step(m, d)
r = mujoco.Renderer(m, 64, 64)
r.update_scene(d)
img = r.render()
r.close()
assert img.shape == (64, 64, 3)
print("Ready: mujoco", mujoco.__version__, "pure-CPU OSMesa verified in", "'"$MUJOCO_VENV"'")
'
