"""RoboTwin subprocess-isolated backend contract (Phase 2 simulator bridge)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .base import register_env_backend
from .subprocess_rpc import SubprocessRpcEnvBackend


class RoboTwinEnvBackend(SubprocessRpcEnvBackend):
    """Launches RoboTwin in its isolated Python interpreter via SubprocessRpcEnvBackend."""

    name = "robotwin"

    def __init__(
        self,
        *,
        python_executable: str | None = None,
        robotwin_root: str | None = None,
        worker_module: str = "env_runtime.workers.robotwin_worker",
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
        if root:
            env["ROBOTWIN_ROOT"] = str(Path(root).resolve())
        if extra_env:
            env.update(extra_env)
        super().__init__([py, "-m", worker_module], cwd=root, env=env, timeout_s=timeout_s)


def _create_robotwin(**kwargs: Any) -> RoboTwinEnvBackend:
    return RoboTwinEnvBackend(**kwargs)


register_env_backend("robotwin", _create_robotwin)
