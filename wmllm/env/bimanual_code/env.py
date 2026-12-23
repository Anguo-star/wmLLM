"""Isolated MuJoCo backends for robot kinematics and Trossen contact tasks.

Zero MuJoCo / OpenGL / NumPy dependency in the main training, evaluation, or agent process.
Automatically resolves `$WM_RUNTIME/envs/fineart-mujoco-py310/bin/python`.
"""

from __future__ import annotations

from typing import Any

from wmllm.api.causal import CausalTrace
from wmllm.real2sim import (
    discover_mujoco_native_libdir,
    discover_mujoco_python,
    mujoco_environment,
)

from ..registry import register_env_backend
from ..rpc.client import SubprocessRpcEnvBackend

__all__ = [
    "ALL_SCENARIO_NAMES",
    "SCENARIO_NAMES",
    "BimanualCodeEnvBackend",
    "FineARTReplayEnvBackend",
    "KinematicReplayEnvBackend",
    "discover_mujoco_native_libdir",
    "discover_mujoco_python",
]

SCENARIO_NAMES: tuple[str, ...] = (
    "handover_reorient",
    "hold_and_pull",
    "obstacle_deconfliction",
    "simultaneous_lift",
)

ALL_SCENARIO_NAMES: tuple[str, ...] = SCENARIO_NAMES + ("dual_bin_sort",)


def layout_key(name: str, state: dict[str, Any]) -> tuple:
    # Ignore textures, camera order and seed. The serialized coordinates are rounded to millimeters.
    return name, tuple(sorted((obj["name"], *obj["pos_cm"]) for obj in state["objects"]))


class _MujocoRpcBackend(SubprocessRpcEnvBackend):
    """One isolated resident simulator process per environment."""

    worker_module: str

    def __init__(
        self,
        *,
        python_executable: str | None = None,
        worker_module: str | None = None,
        timeout_s: float = 60.0,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        py = python_executable or discover_mujoco_python()
        if not py:
            raise RuntimeError("Set MUJOCO_PY_EXECUTABLE or run bash scripts/env/setup_mujoco_env.sh")
        env = mujoco_environment(py)
        if extra_env:
            env.update(extra_env)
        super().__init__(
            [py, "-m", worker_module or self.worker_module], cwd=env["WM_ROOT"], env=env, timeout_s=timeout_s
        )


class KinematicReplayEnvBackend(_MujocoRpcBackend):
    name = "kinematic_replay"
    worker_module = "wmllm.env.kinematics"


class FineARTReplayEnvBackend(_MujocoRpcBackend):
    """Reset from a recorded scene without loading the reference actions."""

    name = "fineart_replay"
    worker_module = "wmllm.env.bimanual_code.replay"


class BimanualCodeEnvBackend(_MujocoRpcBackend):
    """Procedural bimanual tasks and causal trace scoring."""

    name = "bimanual_code"
    worker_module = "wmllm.env.bimanual_code.worker"

    _terminal_judge = False

    def reset(self, task):
        self._terminal_judge = False
        judged = (task.init_kwargs or {}).get("judge_ref") is not None
        if judged and type(task.seed) is not int:
            raise ValueError("TaskSpec.seed must be an integer")
        observation = super().reset(task)
        self._terminal_judge = judged
        return observation

    @property
    def finalize(self):
        # EnvGuard and AsyncEpisodeDriver probe this optional capability at
        # runtime. Ordinary RL rollouts must retain their parse-error path.
        return self._finalize if self._terminal_judge else None

    def _finalize(self) -> dict[str, Any]:
        result = self._call("finalize", {})
        self._last_privileged = self._call("privileged_state", {})["privileged_state"]
        return result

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

    def physical_state_summary(self) -> dict[str, Any]:
        """Request a read-only dynamics digest for opt-in native replay checks."""
        return self._call("physical_state_summary", {})

    def inspect_scenario(
        self,
        scenario_name: str,
        *,
        seed: int = 0,
        render_init: bool = True,
        render_checkpoint: bool = False,
        render_outcomes: bool = False,
        render_perturbation: bool = False,
        render_width: int = 640,
        render_height: int = 360,
        continuation: dict[str, Any] | None = None,
        label_profile: str = "legacy",
    ) -> dict[str, Any]:
        """Inspect initial state, $t=0$ 4-camera frames, nominal rollout, optional checkpoint, and counterfactuals."""
        return self._call(
            "inspect_scenario",
            {
                "scenario_name": scenario_name,
                "seed": int(seed),
                "render_init": bool(render_init),
                "render_checkpoint": bool(render_checkpoint),
                "render_outcomes": bool(render_outcomes),
                "render_perturbation": bool(render_perturbation),
                "render_width": int(render_width),
                "render_height": int(render_height),
                **({"continuation": continuation} if continuation is not None else {}),
                **({"label_profile": label_profile} if label_profile != "legacy" else {}),
            },
        )


def _create_bimanual_code(**kwargs: Any) -> BimanualCodeEnvBackend:
    return BimanualCodeEnvBackend(**kwargs)


register_env_backend("bimanual_code", _create_bimanual_code)
register_env_backend("fineart_replay", FineARTReplayEnvBackend)
register_env_backend("kinematic_replay", KinematicReplayEnvBackend)
