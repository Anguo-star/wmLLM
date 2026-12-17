"""Lightweight Real2Sim entry point. All physics and rendering run in an isolated interpreter."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

_WM_ROOT = Path(__file__).resolve().parents[1]


def inspatio_runtime() -> Path:
    default = Path.home() if os.name == "nt" else _WM_ROOT.parent.parent
    data = Path(os.environ.get("WM_AG_DATA") or default)
    return Path(os.environ.get("WM_RUNTIME") or data / "wm_runtime").resolve()


def inspatio_python() -> Path:
    exe = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return inspatio_runtime() / "envs/inspatio-py312" / exe


def discover_mujoco_python() -> str | None:
    """Resolve the isolated headless MuJoCo Python interpreter under `$WM_RUNTIME`."""
    explicit = os.environ.get("MUJOCO_PY_EXECUTABLE")
    if explicit:
        # Preserve symlink path (`.../venv/bin/python`) so Python resolves `pyvenv.cfg` instead of system `/usr/bin/python`!
        return os.path.abspath(os.path.expanduser(explicit))
    wm_ag_data = Path(os.environ.get("WM_AG_DATA") or _WM_ROOT.parent.parent).resolve()
    wm_runtime = Path(os.environ.get("WM_RUNTIME") or (wm_ag_data / "wm_runtime")).resolve()
    candidate = wm_runtime / "envs" / "fineart-mujoco-py310" / "bin" / "python"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return os.path.abspath(str(candidate))
    return None


def discover_mujoco_native_libdir(py_executable: str | Path) -> str | None:
    """Locate persistent bundled OSMesa/OpenGL shared libraries inside the MuJoCo venv."""
    p = Path(py_executable)
    # Important: inspect symlink parent (`.../fineart-mujoco-py310/bin/python`) before resolving target CPython!
    venv_root = p.parent.parent if p.parent.name == "bin" else p.resolve().parent.parent
    native_lib = venv_root / "native" / "usr" / "lib" / "x86_64-linux-gnu"
    if native_lib.is_dir():
        return str(native_lib)
    wm_ag_data = Path(os.environ.get("WM_AG_DATA") or _WM_ROOT.parent.parent).resolve()
    wm_runtime = Path(os.environ.get("WM_RUNTIME") or (wm_ag_data / "wm_runtime")).resolve()
    fallback = wm_runtime / "envs" / "fineart-mujoco-py310" / "native" / "usr" / "lib" / "x86_64-linux-gnu"
    if fallback.is_dir():
        return str(fallback)
    return None


_SINGLE_THREAD_DEFAULTS: tuple[tuple[str, str], ...] = (
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("LP_NUM_THREADS", "1"),
)


def mujoco_environment(py: str) -> dict[str, str]:
    """Use the same native libraries and CPU thread limits for offline jobs and RPC."""
    env = os.environ.copy()
    root = str(Path(env.get("WM_ROOT") or _WM_ROOT).resolve())
    env["WM_ROOT"] = root
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
    if native_lib := discover_mujoco_native_libdir(py):
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (native_lib, env.get("LD_LIBRARY_PATH"))))
    env.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "osmesa")
    env.update(_SINGLE_THREAD_DEFAULTS)
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use COMMAND --help for options. verify checks engineering gates. audit measures real replay errors.",
    )
    parser.add_argument(
        "command",
        choices=(
            "sample",
            "tasks",
            "prepare",
            "build",
            "calibrate",
            "variant",
            "observe",
            "verify",
            "audit",
            "review",
            "benchmark",
            "demo",
        ),
    )
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        py = inspatio_python()
        if not py.is_file():
            parser.error("Run bash scripts/env/setup_inspatio_env.sh first")
        return subprocess.run(
            [str(py), "-m", "tools.sim.prepare_inspatio", *args.options],
            env=mujoco_environment(str(py)),
            check=False,
        ).returncode
    if args.command == "tasks":
        from wmllm.env.inspatio import DEFAULT_SCENE, public_tasks

        tasks = argparse.ArgumentParser(description="Export the public PiPER layout index as TaskSpec JSONL.")
        tasks.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
        tasks.add_argument("--out", type=Path, required=True)
        options = tasks.parse_args(args.options)
        rows = public_tasks(options.scene)
        options.out.parent.mkdir(parents=True, exist_ok=True)
        with options.out.open("w", encoding="utf-8") as stream:
            for task in rows:
                print(json.dumps(task.to_dict(), ensure_ascii=False), file=stream)
        return 0
    if args.command == "sample":
        base = Path(os.environ.get("WM_AG_DATA", _WM_ROOT.parent.parent))
        runtime = Path(os.environ.get("WM_RUNTIME", base / "wm_runtime"))
        reader = Path(os.environ.get("REAL2SIM_DATA_PYTHON", _WM_ROOT / ".venv-real2sim/bin/python"))
        if not reader.is_file() and "REAL2SIM_DATA_PYTHON" not in os.environ:
            reader = runtime / "envs/swift-py311/bin/python"
        if not reader.is_file():
            parser.error("Set REAL2SIM_DATA_PYTHON to Python with PyArrow and optional pylance")
        return subprocess.run(
            [str(reader), "-m", "tools.sim.sample_real2sim", *args.options],
            env={**os.environ, "PYTHONPATH": str(_WM_ROOT), "CUDA_VISIBLE_DEVICES": ""},
            check=False,
        ).returncode
    py = discover_mujoco_python()
    if not py or not os.path.isfile(py) or not os.access(py, os.X_OK):
        parser.error("Set MUJOCO_PY_EXECUTABLE or run bash scripts/env/setup_mujoco_env.sh")
    if args.command in ("calibrate", "variant", "observe"):
        command = ["-m", "wmllm.env.bimanual_code.model", args.command]
    elif args.command in ("build", "verify"):
        command = [str(_WM_ROOT / "tools/sim/headless_onboarding.py"), args.command]
    else:
        command = [str(_WM_ROOT / "tools/sim" / f"{args.command}_real2sim.py")]
    env = mujoco_environment(py)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [py, *command, *args.options],
        env=env,
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
