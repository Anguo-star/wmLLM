"""Lightweight Real2Sim entry point. All physics and rendering run in an isolated interpreter."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

from wmllm.paths import current_paths

_WM_ROOT = Path(__file__).resolve().parents[1]


def dataset_dir(source):
    return current_paths().data_dir / source["dataset"]


def inspatio_runtime() -> Path:
    return current_paths().runtime


def inspatio_python() -> Path:
    exe = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return inspatio_runtime() / "envs/inspatio-py312" / exe


def discover_mujoco_python() -> str | None:
    """Resolve the isolated headless MuJoCo Python interpreter under `$WM_RUNTIME`."""
    explicit = os.environ.get("MUJOCO_PY_EXECUTABLE")
    if explicit:
        # Preserve symlink path (`.../venv/bin/python`) so Python resolves `pyvenv.cfg` instead of system `/usr/bin/python`!
        return os.path.abspath(os.path.expanduser(explicit))
    wm_runtime = inspatio_runtime()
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
    wm_runtime = inspatio_runtime()
    fallback = wm_runtime / "envs" / "fineart-mujoco-py310" / "native" / "usr" / "lib" / "x86_64-linux-gnu"
    if fallback.is_dir():
        return str(fallback)
    return None


def discover_x11_native_libdir() -> str | None:
    """Locate shared X11/GLib client libraries used by OSMesa/OpenGL on headless nodes."""
    x11 = inspatio_runtime() / "envs" / "x11-jammy" / "lib"
    return str(x11) if x11.is_dir() else None


_SINGLE_THREAD_DEFAULTS: tuple[tuple[str, str], ...] = (
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("LP_NUM_THREADS", "1"),
)


def mujoco_environment(py: str, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Use the same native libraries and CPU thread limits for offline jobs and RPC."""
    env = dict(base_env) if base_env is not None else os.environ.copy()
    root = str(Path(env.get("WM_ROOT") or _WM_ROOT).resolve())
    env["WM_ROOT"] = root
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
    gl = env.get("MUJOCO_GL") or ("glfw" if os.name == "nt" else "osmesa")
    env["MUJOCO_GL"] = gl
    if os.name == "posix":
        existing = [p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
        prepend: list[str] = []
        if gl.lower() == "osmesa":
            native_dir = discover_mujoco_native_libdir(py)
            if native_dir:
                prepend.append(native_dir)
        x11_dir = discover_x11_native_libdir()
        if x11_dir:
            prepend.append(x11_dir)
        merged = list(dict.fromkeys([*prepend, *existing]))
        if merged:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(merged)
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
            "rua",
            "nero",
            "pour",
            "trial",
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
    if args.command in ("nero", "pour", "trial"):
        module = {"nero": "tools.sim.nero_lab", "pour": "tools.sim.nero_pour", "trial": "tools.sim.nero_trial"}[args.command]
        py = Path(os.environ.get("NERO_PYTHON", inspatio_runtime() / "envs/swift-py311/bin/python"))
        if not py.is_file():
            parser.error("Set NERO_PYTHON to Python with NumPy, SciPy, PyAV and OpenCV for pour/trial")
        return subprocess.run(
            [str(py), "-m", module, *args.options],
            env={
                **os.environ,
                "PYTHONPATH": str(_WM_ROOT),
                "CUDA_VISIBLE_DEVICES": "",
                **dict(_SINGLE_THREAD_DEFAULTS),
            },
            check=False,
        ).returncode
    if args.command in ("sample", "rua"):
        runtime = inspatio_runtime()
        reader = Path(os.environ.get("REAL2SIM_DATA_PYTHON", _WM_ROOT / ".venv-real2sim/bin/python"))
        if not reader.is_file() and "REAL2SIM_DATA_PYTHON" not in os.environ:
            reader = runtime / "envs/swift-py311/bin/python"
        if not reader.is_file():
            parser.error("Set REAL2SIM_DATA_PYTHON to Python with PyArrow and optional pylance")
        module = "tools.sim.nero_rua" if args.command == "rua" else "tools.sim.sample_real2sim"
        return subprocess.run(
            [str(reader), "-m", module, *args.options],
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
