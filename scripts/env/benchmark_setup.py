"""Shared isolated bootstrap for benchmark workers."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wmllm.eval.benchmarks.availability import runtime, worker_environment

# SFSTurbo may remap ownership. Limit the exception to these installer invocations.
GIT = ("git", "-c", "safe.directory=*")


def arguments(libero=False):
    parser = argparse.ArgumentParser(description=__doc__)
    if libero:
        parser.add_argument("--target", choices=("original", "plus"), default="original")
    parser.add_argument(
        "--offline", action="store_true", help="Only local sources, assets and cached wheels"
    )
    parser.add_argument("--check", action="store_true", help="Read-only installation check")
    parser.add_argument("--smoke", action="store_true", help="Render and step the actual environment")
    return parser.parse_args()


def install(base, requirements, extras, offline):
    uv = runtime() / "bin/uv"
    if not uv.is_file():
        uv = shutil.which("uv")
    if not uv:
        raise SystemExit("需要 uv，请放入 $WM_RUNTIME/bin/uv")
    env = worker_environment()
    # TMPDIR itself can point at the NFS mount.
    local = Path("/tmp") if os.name == "posix" else Path(tempfile.gettempdir())
    owner = os.getuid() if os.name == "posix" else "local"
    cache = os.getenv("WM_UV_CACHE_DIR") or str(local / f"wm-uv-cache-{owner}")
    env.update(
        UV_CACHE_DIR=cache,
        UV_PYTHON_INSTALL_DIR=str(runtime() / "python"),
        UV_LINK_MODE="copy",
        UV_OFFLINE="1" if offline else "0",
    )
    base.parent.mkdir(parents=True, exist_ok=True)
    python = base / "bin/python"
    if not python.exists():
        py310 = shutil.which("python3.10") or "3.10"
        subprocess.run([uv, "venv", "--python", py310, base], env=env, check=True)
    wheels = runtime() / "offline/wheels"
    flags = ["--find-links", str(wheels)] if wheels.is_dir() else []
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            python,
            *flags,
            "-r",
            ROOT / "environments/sim" / requirements,
            *extras,
        ],
        env=env,
        check=True,
    )
    subprocess.run([uv, "pip", "check", "--python", python], env=env, check=True)
    lock = subprocess.check_output([uv, "pip", "freeze", "--python", python], env=env)
    (base / "installed.lock").write_bytes(lock)


def check(benchmark, protocol, smoke):
    import json

    from wmllm.eval.benchmarks.service import BenchmarkService
    from wmllm.eval.benchmarks.types import wire

    service = BenchmarkService()
    result = service.check(benchmark, protocol, "smoke" if smoke else "runtime", refresh=True)
    print(json.dumps(wire(result), ensure_ascii=False, indent=2))
    if (
        result.installation != "installed"
        or result.status in ("unavailable", "degraded")
        or (smoke and result.status != "ready")
    ):
        raise SystemExit(1)
