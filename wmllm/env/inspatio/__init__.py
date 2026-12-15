"""InSpatio PiPER public task. Only the isolated worker imports r2s2r."""

from __future__ import annotations

import json
import os
from pathlib import Path

from wmllm.api.types import TaskSpec
from wmllm.real2sim import mujoco_environment

from ..registry import register_env_backend
from ..rpc.client import SubprocessRpcEnvBackend

NAME = "inspatio_mujoco"
SCENES = Path(__file__).resolve().parents[3] / "configs/real2sim/scenes/inspatio"
DEFAULT_SCENE = SCENES / "piper_retail.yaml"


def runtime() -> Path:
    data = Path(os.environ.get("WM_AG_DATA") or Path(__file__).resolve().parents[5])
    return Path(os.environ.get("WM_RUNTIME") or data / "wm_runtime").resolve()


def scene_config(scene=DEFAULT_SCENE) -> dict:
    from ..scene import read_scene

    path = Path(scene).resolve()
    if path.parent != SCENES or path.suffix != ".yaml" or not path.stem.isidentifier():
        raise ValueError(f"Use a registered scene in {SCENES}")
    cfg = read_scene(path)
    if cfg["program"] != NAME:
        raise ValueError("Expected the InSpatio MuJoCo backend")
    return cfg


def task_dir(config=None) -> Path:
    assets = (runtime() / "assets").resolve()
    directory = (assets / (config or scene_config())["package"]).resolve()
    if not directory.is_relative_to(assets):
        raise ValueError("Task package must be under WM_RUNTIME/assets")
    return directory


def public_tasks(scene=DEFAULT_SCENE, *, views=None) -> list[TaskSpec]:
    """Read the offline layout index once, without loading any meshes or simulator."""
    cfg = scene_config(scene)
    cases = json.loads((task_dir(cfg) / "assets/cases_public_dev.json").read_text())["cases"]
    return case_tasks(cfg, cases, views=views)


def case_tasks(cfg, cases, *, views=None, batch=None):
    task = cfg["task"]
    sides = {"left": "左", "right": "右"}
    return [
        TaskSpec(
            task_id=case["case_id"],
            env_name=NAME,
            instruction=task["instruction"].format(side=sides[case["side"]]),
            seed=case["seed"],
            layout_index=index,
            init_kwargs={
                "scene_ref": cfg["scene_ref"],
                "split": case["partition"] if batch else cfg["split"],
                **({"batch": batch} if batch else {}),
                "regime": case["regime"],
                "goal": dict(task["goal"]),
                "judge_ref": task["judge_ref"],
                "views": list(cfg["views"] if views is None else views),
            },
        )
        for index, case in enumerate(cases)
    ]


class InSpatioEnvBackend(SubprocessRpcEnvBackend):
    name = NAME
    # The worker enforces the actual opening range from the task contract.
    carriage_bounds_mm = None

    def __init__(self, *, timeout_s: float = 60.0) -> None:
        py = runtime() / "envs/inspatio-py312/bin/python"
        if not py.is_file():
            raise RuntimeError("Run bash scripts/env/setup_inspatio_env.sh first")
        env = mujoco_environment(str(py))
        env["WM_RUNTIME"] = str(runtime())
        env["PYTHONPATH"] = env["WM_ROOT"]
        super().__init__(
            [str(py), "-m", "wmllm.env.inspatio.worker"],
            cwd=env["WM_ROOT"],
            env=env,
            timeout_s=timeout_s,
        )

    def finalize(self) -> dict:
        """Settle at most once, including when no valid action arrived on the last turn."""
        if not self._last_privileged.get("evaluated"):
            self._last_privileged = self._call("finalize", {})
        return self.privileged_state()


register_env_backend(NAME, InSpatioEnvBackend)
