"""RoboTwin 2.0 subprocess-isolated environment bridge (Track B simulator)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..registry import register_env_backend
from ..rpc.client import SubprocessRpcEnvBackend

_WM_ROOT = Path(__file__).resolve().parents[3]


def discover_robotwin_runtime() -> tuple[str | None, str | None]:
    """Resolve `(python_or_wrapper, robotwin_root)` from env vars or standardized `$WM_RUNTIME`."""
    py = os.environ.get("ROBOTWIN_PY_EXECUTABLE")
    root = os.environ.get("ROBOTWIN_ROOT")
    wm_ag_data = Path(os.environ.get("WM_AG_DATA") or _WM_ROOT.parent.parent).resolve()
    wm_runtime = Path(os.environ.get("WM_RUNTIME") or (wm_ag_data / "wm_runtime")).resolve()

    if not root:
        std_root = wm_runtime / "simulators" / "robotwin"
        if std_root.is_dir():
            root = str(std_root.resolve())

    if not py:
        std_wrapper = wm_runtime / "envs" / "robotwin" / "bin" / "sim_python.sh"
        if std_wrapper.is_file() and os.access(std_wrapper, os.X_OK):
            py = str(std_wrapper.resolve())
        else:
            std_py = wm_runtime / "envs" / "robotwin" / "bin" / "python"
            if std_py.is_file() and os.access(std_py, os.X_OK):
                py = str(std_py.resolve())

    return py, root


class RoboTwinEnvBackend(SubprocessRpcEnvBackend):
    """Launches RoboTwin 2.0 in its isolated Python interpreter via SubprocessRpcEnvBackend."""

    name = "robotwin"

    def __init__(
        self,
        *,
        python_executable: str | None = None,
        robotwin_root: str | None = None,
        worker_module: str = "wmllm.env.robotwin.worker",
        timeout_s: float = 120.0,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        auto_py, auto_root = discover_robotwin_runtime()
        py = python_executable or auto_py
        root = robotwin_root or auto_root
        if not py:
            raise RuntimeError(
                "RoboTwinEnvBackend requires ROBOTWIN_PY_EXECUTABLE (or python_executable=) "
                "pointing to the isolated RoboTwin Python interpreter."
            )
        if root and not Path(root).is_dir():
            raise FileNotFoundError(f"ROBOTWIN_ROOT does not exist: {root}")
        env = os.environ.copy()
        wm_root = str(Path(env.get("WM_ROOT") or _WM_ROOT).resolve())
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{wm_root}{os.pathsep}{existing_pp}" if existing_pp else wm_root
        env["WM_ROOT"] = wm_root
        if root:
            env["ROBOTWIN_ROOT"] = str(Path(root).resolve())
        if extra_env:
            env.update(extra_env)

        worker_script = Path(wm_root) / "wmllm" / "env" / "robotwin" / "worker.py"
        if py.endswith(".sh"):
            if worker_module == "wmllm.env.robotwin.worker" and worker_script.is_file():
                cmd = ["bash", py, str(worker_script)]
            else:
                cmd = ["bash", py, "-m", worker_module]
        else:
            cmd = [py, "-m", worker_module]
        super().__init__(cmd, cwd=root, env=env, timeout_s=timeout_s)


def _create_robotwin(**kwargs: Any) -> RoboTwinEnvBackend:
    return RoboTwinEnvBackend(**kwargs)


register_env_backend("robotwin", _create_robotwin)
