"""AReaL-v2 RL launcher translating wmLLM recipes to AReaL-v2 CLI invocations."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from ..base import BaseRLBackend, LaunchPlan, RLJobSpec, flatten_overrides, register_rl_backend


def resolve_areal_dir(env: dict[str, str], recipe: dict[str, Any]) -> Path:
    explicit = env.get("AREAL_DIR") or recipe.get("areal_dir")
    if explicit:
        return Path(explicit).expanduser().resolve()
    wm_ag_data = env.get("WM_AG_DATA")
    if wm_ag_data:
        return (Path(wm_ag_data) / "code" / "AReaL-v2").resolve()
    wm_root = Path(env.get("WM_ROOT") or Path(__file__).resolve().parents[2])
    return (wm_root.parent / "AReaL-v2").resolve()


class ArealRLBackend(BaseRLBackend):
    """Launches wmLLM RL episodes on an external AReaL-v2 checkout (no fork needed)."""

    name = "areal"
    runtime_profile = "areal"

    def validate(self, spec: RLJobSpec) -> None:
        super().validate(spec)
        areal_dir = resolve_areal_dir(spec.env, spec.recipe)
        if not spec.dry_run and not (areal_dir / "areal").is_dir():
            raise FileNotFoundError(
                f"External AReaL-v2 checkout not found at {areal_dir}. "
                "Clone inclusionAI/AReaL into code/AReaL-v2 or set AREAL_DIR."
            )
        backend_cfg = spec.recipe.get("areal") or {}
        rollout_backend = str((backend_cfg.get("rollout") or {}).get("backend", "sglang:d1p1t1"))
        engine_kind = rollout_backend.split(":", 1)[0]
        if engine_kind not in {"sglang", "vllm"}:
            raise ValueError(
                f"Unsupported AReaL rollout backend {rollout_backend!r}; expected sglang:* or vllm:*"
            )

    def build_launch(self, spec: RLJobSpec) -> LaunchPlan:
        self.validate(spec)
        wm_root = Path(spec.env.get("WM_ROOT") or Path(__file__).resolve().parents[2]).resolve()
        areal_dir = resolve_areal_dir(spec.env, spec.recipe)
        areal_cfg = dict(spec.recipe.get("areal") or {})

        base_cfg = areal_cfg.pop("base_config", None)
        cli_args: list[str] = [sys.executable, "-m", "backends.areal.entry"]
        if base_cfg:
            base_path = Path(base_cfg)
            if not base_path.is_absolute():
                base_path = (wm_root / base_path).resolve()
            cli_args.extend(["--config", str(base_path)])

        merged_overrides: dict[str, Any] = {
            "actor": {"path": str(spec.model_dir)},
            "tokenizer_path": str(spec.model_dir),
            "cluster": {"fileroot": str(spec.save_dir)},
            "wm_env_backend": str((spec.recipe.get("env") or {}).get("backend", "mock")),
            "wm_verifier": str((spec.recipe.get("env") or {}).get("verifier", "terminal_binary")),
            "wm_position_unit": str((spec.recipe.get("protocol") or {}).get("position_unit", "cm")),
            "wm_think_mode": str((spec.recipe.get("context") or {}).get("think_mode", "fast")),
            "wm_max_turns": int((spec.recipe.get("context") or {}).get("max_turns", 6)),
            "wm_max_history_turns": int((spec.recipe.get("context") or {}).get("max_history_turns", 2)),
            "wm_keep_images_turns": int((spec.recipe.get("context") or {}).get("keep_images_for_last_k_turns", 1)),
            "wm_reward_mode": str((spec.recipe.get("reward") or {}).get("mode", "terminal_binary")),
            "wm_trajectory_sink": str(spec.save_dir / "trajectories" / "rollouts.jsonl"),
        }
        if task_manifest := (spec.recipe.get("env") or {}).get("task_manifest"):
            manifest_path = Path(task_manifest)
            if not manifest_path.is_absolute():
                manifest_path = (wm_root / manifest_path).resolve()
            merged_overrides["wm_task_manifest"] = str(manifest_path)

        for key, value in areal_cfg.items():
            if isinstance(value, dict) and isinstance(merged_overrides.get(key), dict):
                merged_overrides[key] = {**merged_overrides[key], **value}
            else:
                merged_overrides[key] = value

        if lr := spec.env.get("LEARNING_RATE"):
            merged_overrides.setdefault("actor", {}).setdefault("optimizer", {})["lr"] = lr
        if seed := spec.env.get("SEED"):
            merged_overrides["seed"] = int(seed)
        if exp_name := spec.env.get("SWANLAB_EXP_NAME"):
            merged_overrides["trial_name"] = exp_name

        cli_args.extend(flatten_overrides(merged_overrides))
        cli_args.extend(spec.backend_args)

        existing_pp = spec.env.get("PYTHONPATH", "")
        pythonpath_parts = [str(wm_root), str(areal_dir)]
        if existing_pp:
            pythonpath_parts.append(existing_pp)

        env_overrides = {
            "PYTHONPATH": os.pathsep.join(pythonpath_parts),
            "AREAL_DIR": str(areal_dir),
            "AREAL_VLM_ALIGN_SGLANG": spec.env.get("AREAL_VLM_ALIGN_SGLANG", "true"),
        }
        return LaunchPlan(
            backend=self.name,
            cwd=wm_root,
            command=tuple(cli_args),
            env_overrides=env_overrides,
            audit_extra={
                "areal_source": str(areal_dir),
                "rollout_backend": (merged_overrides.get("rollout") or {}).get("backend"),
                "actor_backend": (merged_overrides.get("actor") or {}).get("backend"),
                "wm_env_backend": merged_overrides["wm_env_backend"],
                "wm_verifier": merged_overrides["wm_verifier"],
            },
        )


register_rl_backend(ArealRLBackend())
