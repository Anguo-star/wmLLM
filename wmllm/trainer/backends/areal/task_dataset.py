"""Task-manifest loader for AReaL-v2 rollout datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from wmllm.api.types import TaskSpec


def default_smoke_tasks(env_name: str = "mock") -> list[dict[str, Any]]:
    """Minimal built-in task list so smoke runs work without external manifests."""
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
