"""RoboTwin subprocess-isolated environment bridge (Track B simulator)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..registry import register_env_backend
from ..rpc.client import SubprocessRpcEnvBackend

_WM_ROOT = Path(__file__).resolve().parents[3]


class RoboTwinEnvBackend(SubprocessRpcEnvBackend):
    """Launches RoboTwin in its isolated Python interpreter via SubprocessRpcEnvBackend."""

    name = "robotwin"

    def __init__(
        self,
        *,
        python_executable: str | None = None,
        robotwin_root: str | None = None,
        worker_module: str = "wmllm.env.robotwin.worker",
        timeout_s: float = 60.0,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        py = python_executable or os.environ.get("ROBOTWIN_PY_EXECUTABLE")
        root = robotwin_root or os.environ.get("ROBOTWIN_ROOT")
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
        if root:
            env["ROBOTWIN_ROOT"] = str(Path(root).resolve())
        if extra_env:
            env.update(extra_env)
        super().__init__([py, "-m", worker_module], cwd=root, env=env, timeout_s=timeout_s)


def _create_robotwin(**kwargs: Any) -> RoboTwinEnvBackend:
    return RoboTwinEnvBackend(**kwargs)


register_env_backend("robotwin", _create_robotwin)
