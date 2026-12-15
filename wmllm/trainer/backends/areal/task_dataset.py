"""Task-manifest loader for AReaL-v2 rollout datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from wmllm.api.types import TaskSpec


def default_smoke_tasks(env_name: str = "mock") -> list[dict[str, Any]]:
    """Minimal built-in task list so smoke runs work without external manifests."""
    if env_name == "inspatio_mujoco":
        from wmllm.env.inspatio import public_tasks

        return [task.to_dict() for task in public_tasks()]
    if env_name == "bimanual_code":
        return [
            TaskSpec(
                task_id="handover_reorient_s0100",
                instruction="Transfer the blue rod from the far-left table zone into the far-right yellow target socket with its orange tip free.",
                env_name="bimanual_code",
                seed=100,
                layout_index=0,
                init_kwargs={"scenario_name": "handover_reorient", "seed": 100, "causal_trace_eval": True},
            ).to_dict(),
            TaskSpec(
                task_id="hold_and_pull_s1100",
                instruction="Open the drawer of the lightweight cabinet by at least 7 cm without letting the cabinet housing slide.",
                env_name="bimanual_code",
                seed=1100,
                layout_index=1,
                init_kwargs={"scenario_name": "hold_and_pull", "seed": 1100, "causal_trace_eval": True},
            ).to_dict(),
            TaskSpec(
                task_id="obstacle_deconfliction_s2100",
                instruction="Clear the red obstacle blocking the yellow tray, then place the green cube into the yellow tray without dual-arm collision.",
                env_name="bimanual_code",
                seed=2100,
                layout_index=2,
                init_kwargs={"scenario_name": "obstacle_deconfliction", "seed": 2100, "causal_trace_eval": True},
            ).to_dict(),
            TaskSpec(
                task_id="simultaneous_lift_s3100",
                instruction="Lift the heavy purple balance beam horizontally above 13 cm while keeping its tilt below 12 degrees.",
                env_name="bimanual_code",
                seed=3100,
                layout_index=3,
                init_kwargs={"scenario_name": "simultaneous_lift", "seed": 3100, "causal_trace_eval": True},
            ).to_dict(),
        ]
    if env_name == "robotwin":
        return [
            TaskSpec(
                task_id="click_bell",
                instruction="click bell",
                env_name="robotwin",
                seed=100000,
                layout_index=0,
                init_kwargs={"task_name": "click_bell", "task_config": "demo_clean", "step_lim": 60},
            ).to_dict(),
            TaskSpec(
                task_id="click_bell",
                instruction="click bell",
                env_name="robotwin",
                seed=100001,
                layout_index=1,
                init_kwargs={"task_name": "click_bell", "task_config": "demo_clean", "step_lim": 60},
            ).to_dict(),
        ]
    return [
        TaskSpec(
            task_id="pick_place_smoke_0",
            instruction="Pick up the target block with the right arm and place it into the bin.",
            env_name=env_name,
            seed=0,
            layout_index=0,
        ).to_dict(),
        TaskSpec(
            task_id="pick_place_smoke_1",
            instruction="Pick up the target block with the right arm and place it into the bin.",
            env_name=env_name,
            seed=1,
            layout_index=1,
        ).to_dict(),
    ]


def load_task_manifest(
    path: str | Path | None,
    *,
    default_env: str = "mock",
    as_hf_dataset: bool = False,
) -> Any:
    """Load JSONL task specs and optionally wrap them as a HuggingFace Dataset."""
    if path is None:
        rows = default_smoke_tasks(env_name=default_env)
    else:
        manifest = Path(path)
        if not manifest.is_file():
            raise FileNotFoundError(f"RL task manifest not found: {manifest}")
        rows = []
        with manifest.open("r", encoding="utf-8") as stream:
            for lineno, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                raw = json.loads(line)
                if "env_name" not in raw:
                    raw["env_name"] = default_env
                init_kw = raw.get("init_kwargs")
                if isinstance(init_kw, dict) and isinstance(init_kw.get("images"), list):
                    resolved_imgs = []
                    for img in init_kw["images"]:
                        p_img = Path(str(img))
                        resolved_imgs.append(
                            str(p_img.resolve() if p_img.is_absolute() else (manifest.parent / p_img).resolve())
                        )
                    raw["init_kwargs"] = {**init_kw, "images": resolved_imgs}
                try:
                    spec = TaskSpec.from_dict(raw)
                except KeyError as exc:
                    raise ValueError(
                        f"Task manifest {manifest}:{lineno} missing required key {exc}"
                    ) from exc
                rows.append(spec.to_dict())
        if not rows:
            raise ValueError(f"RL task manifest is empty: {manifest}")

    if as_hf_dataset:
        from datasets import Dataset

        return Dataset.from_list(rows)
    return rows
