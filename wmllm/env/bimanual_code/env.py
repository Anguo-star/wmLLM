"""Subprocess-isolated bridge to the headless Trossen MuJoCo causal engine (`bimanual_code`).

Zero MuJoCo / OpenGL / NumPy dependency in the main training, evaluation, or agent process.
Automatically resolves `$WM_RUNTIME/envs/fineart-mujoco-py310/bin/python`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from wmllm.api.causal import CausalTrace

from ..registry import register_env_backend
from ..rpc.client import SubprocessRpcEnvBackend

_WM_ROOT = Path(__file__).resolve().parents[3]

SCENARIO_NAMES: tuple[str, ...] = (
    "handover_reorient",
    "hold_and_pull",
    "obstacle_deconfliction",
    "simultaneous_lift",
)

ALL_SCENARIO_NAMES: tuple[str, ...] = SCENARIO_NAMES + ("dual_bin_sort",)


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


class BimanualCodeEnvBackend(SubprocessRpcEnvBackend):
    """Launches `wmllm.env.bimanual_code.worker` inside `$WM_RUNTIME/envs/fineart-mujoco-py310`."""

    name = "bimanual_code"

    def __init__(
        self,
        *,
        python_executable: str | None = None,
        worker_module: str = "wmllm.env.bimanual_code.worker",
        timeout_s: float = 60.0,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        py = python_executable or discover_mujoco_python()
        if not py:
            raise RuntimeError(
                "BimanualCodeEnvBackend requires MUJOCO_PY_EXECUTABLE or `$WM_RUNTIME/envs/fineart-mujoco-py310`. "
                "Run `bash scripts/env/setup_mujoco_env.sh` first."
            )
        env = os.environ.copy()
        wm_root = str(Path(env.get("WM_ROOT") or _WM_ROOT).resolve())
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{wm_root}{os.pathsep}{existing_pp}" if existing_pp else wm_root
        env["WM_ROOT"] = wm_root
        native_lib = discover_mujoco_native_libdir(py)
        if native_lib:
            existing_ld = env.get("LD_LIBRARY_PATH", "")
            ld_parts = [native_lib] + ([existing_ld] if existing_ld else [])
            env["LD_LIBRARY_PATH"] = os.pathsep.join(ld_parts)
        env.setdefault("MUJOCO_GL", "osmesa")
        # Explicitly cap BLAS / OpenMP / Mesa llvmpipe threads per worker (overriding inherited parent OMP_NUM_THREADS=8)
        # to prevent thread storms on 100+ core nodes unless explicitly overridden via `extra_env`.
        for k, v in _SINGLE_THREAD_DEFAULTS:
            env[k] = v
        if extra_env:
            env.update(extra_env)
        super().__init__([py, "-m", worker_module], cwd=wm_root, env=env, timeout_s=timeout_s)

    def eval_trace(
        self,
        scenario_name: str,
        trace: CausalTrace | dict[str, Any],
        *,
        seed: int = 0,
        arms_0: dict[str, Any] | None = None,
        observation_state_14d: list[float] | None = None,
        track_orientation: bool = True,
        table_z_m: float = 0.0,
        controller_mode: str = "pose_6dof",
    ) -> dict[str, Any]:
        """Verify a multi-step `CausalTrace` against headless MuJoCo physics in one RPC call."""
        payload = trace.to_dict() if isinstance(trace, CausalTrace) else dict(trace)
        return self._call(
            "eval_trace",
            {
                "scenario_name": scenario_name,
                "seed": int(seed),
                "trace": payload,
                "arms_0": arms_0,
                "observation_state_14d": observation_state_14d,
                "track_orientation": bool(track_orientation),
                "table_z_m": float(table_z_m),
                "controller_mode": str(controller_mode),
            },
        )

    def eval_response(
        self,
        scenario_name: str,
        action: dict[str, Any],
        *,
        seed: int = 0,
        probes: list[dict[str, Any]] | None = None,
        trace: dict[str, Any] | None = None,
        arms_0: dict[str, Any] | None = None,
        observation_state_14d: list[float] | None = None,
        track_orientation: bool = True,
        table_z_m: float = 0.0,
        controller_mode: str = "pose_6dof",
    ) -> dict[str, Any]:
        """Execute `ee_delta` action chain + optional `<sim>` probes or `CausalTrace` in one headless RPC call."""
        return self._call(
            "eval_response",
            {
                "scenario_name": scenario_name,
                "seed": int(seed),
                "action": action,
                "probes": probes or [],
                "trace": trace,
                "arms_0": arms_0,
                "observation_state_14d": observation_state_14d,
                "track_orientation": bool(track_orientation),
                "table_z_m": float(table_z_m),
                "controller_mode": str(controller_mode),
            },
        )

    def inspect_scenario(
        self,
        scenario_name: str,
        *,
        seed: int = 0,
        render_init: bool = True,
        render_checkpoint: bool = False,
        render_perturbation: bool = False,
        render_width: int = 640,
        render_height: int = 360,
    ) -> dict[str, Any]:
        """Inspect initial state, $t=0$ 4-camera frames, nominal rollout, optional checkpoint, and counterfactuals."""
        return self._call(
            "inspect_scenario",
            {
                "scenario_name": scenario_name,
                "seed": int(seed),
                "render_init": bool(render_init),
                "render_checkpoint": bool(render_checkpoint),
                "render_perturbation": bool(render_perturbation),
                "render_width": int(render_width),
                "render_height": int(render_height),
            },
        )


def _create_bimanual_code(**kwargs: Any) -> BimanualCodeEnvBackend:
    return BimanualCodeEnvBackend(**kwargs)


register_env_backend("bimanual_code", _create_bimanual_code)
