"""LIBERO subprocess-isolated environment bridge (extension slot)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..registry import register_env_backend
from ..rpc.client import SubprocessRpcEnvBackend

_WM_ROOT = Path(__file__).resolve().parents[3]


class LiberoEnvBackend(SubprocessRpcEnvBackend):
    """Launches LIBERO in its isolated Python interpreter via SubprocessRpcEnvBackend."""

    name = "libero"

    def __init__(
        self,
        *,
        python_executable: str | None = None,
        worker_module: str = "wmllm.env.libero.worker",
        timeout_s: float = 60.0,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        py = python_executable or os.environ.get("LIBERO_PY_EXECUTABLE")
        if not py:
            raise RuntimeError(
                "LiberoEnvBackend requires LIBERO_PY_EXECUTABLE (or python_executable=) "
                "pointing to the isolated LIBERO Python interpreter."
            )
        env = os.environ.copy()
        wm_root = str(Path(env.get("WM_ROOT") or _WM_ROOT).resolve())
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{wm_root}{os.pathsep}{existing_pp}" if existing_pp else wm_root
        if extra_env:
            env.update(extra_env)
        super().__init__([py, "-m", worker_module], env=env, timeout_s=timeout_s)


def _create_libero(**kwargs: Any) -> LiberoEnvBackend:
    return LiberoEnvBackend(**kwargs)


register_env_backend("libero", _create_libero)
