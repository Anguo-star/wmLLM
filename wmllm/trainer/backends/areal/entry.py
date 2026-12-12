"""AReaL-v2 PPOTrainer entry module launched by wmllm.trainer.backends.areal.rl."""

from __future__ import annotations

import sys
from dataclasses import dataclass

from wmllm.env.offline_fineart import discover_fineart_robot_prompt

from .task_dataset import load_task_manifest

try:
    from areal.api.cli_args import GRPOConfig as _BaseGRPOConfig
except ImportError:  # Allow syntax/metadata imports in CPU-only environments.
    _BaseGRPOConfig = object


@dataclass
class WmArealGRPOConfig(_BaseGRPOConfig):
    """Top-level importable GRPOConfig subclass (required by AReaL RPC workers)."""

    wm_env_backend: str = "mock"
    wm_verifier: str = "terminal_binary"
    wm_position_unit: str = "cm"
    wm_think_mode: str = "fast"
    wm_max_turns: int = 6
    wm_max_history_turns: int = 2
    wm_keep_images_turns: int = 1
    wm_reward_mode: str = "terminal_binary"
    wm_task_manifest: str = ""
    wm_valid_task_manifest: str = ""
    wm_robot_prompt_file: str = ""
    wm_trajectory_sink: str = ""
    wm_save_rollout_frames: bool = False
    wm_max_pixels: int = 784000
    wm_production_strict: bool = False


def main(argv: list[str] | None = None) -> int:
    from areal import PPOTrainer
    from areal.api.cli_args import load_expr_config

    args = sys.argv[1:] if argv is None else argv
    config, _ = load_expr_config(args, WmArealGRPOConfig)

    if config.wm_production_strict and not config.wm_task_manifest:
        raise ValueError("wm_production_strict=True requires explicit wm_task_manifest (refusing smoke fallback)")
    train_dataset = load_task_manifest(
        config.wm_task_manifest or None,
        default_env=config.wm_env_backend,
        as_hf_dataset=True,
    )
    eval_enabled = any(
        getattr(config.evaluator, attr, None) is not None
        for attr in ("freq_epochs", "freq_steps", "freq_secs")
    )
    valid_dataset = None
    if eval_enabled:
        if config.wm_production_strict and not config.wm_valid_task_manifest:
            raise ValueError(
                "wm_production_strict=True with evaluator enabled requires explicit wm_valid_task_manifest "
                "(refusing train-split eval fallback)"
            )
        valid_dataset = (
            load_task_manifest(
                config.wm_valid_task_manifest,
                default_env=config.wm_env_backend,
                as_hf_dataset=True,
            )
            if config.wm_valid_task_manifest
            else train_dataset
        )

    sample_rows = [train_dataset[i] for i in range(min(4, len(train_dataset)))]
    resolved_robot_prompt = (
        discover_fineart_robot_prompt(
            manifest_path=config.wm_task_manifest or None,
            tasks=sample_rows,
            explicit_prompt_file=config.wm_robot_prompt_file or None,
        )
        if config.wm_env_backend == "offline_fineart" or config.wm_robot_prompt_file
        else None
    )

    workflow_kwargs = {
        "processor": config.tokenizer_path,
        "gconfig": config.gconfig,
        "env_backend": config.wm_env_backend,
        "verifier": config.wm_verifier,
        "position_unit": config.wm_position_unit,
        "think_mode": config.wm_think_mode,
        "max_turns": config.wm_max_turns,
        "max_history_turns": config.wm_max_history_turns,
        "keep_images_turns": config.wm_keep_images_turns,
        "reward_mode": config.wm_reward_mode,
        "trajectory_sink": config.wm_trajectory_sink or None,
        "save_rollout_frames": bool(config.wm_save_rollout_frames),
        "robot_prompt_file": config.wm_robot_prompt_file or None,
        "robot_prompt_text": resolved_robot_prompt,
        "max_pixels": config.wm_max_pixels,
    }
    eval_gconfig = getattr(config, "eval_gconfig", None) or config.gconfig.new(
        n_samples=1, temperature=0.2
    )
    eval_workflow_kwargs = {**workflow_kwargs, "gconfig": eval_gconfig}

    with PPOTrainer(
        config,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
    ) as trainer:
        trainer.train(
            workflow="wmllm.trainer.backends.areal.workflow_vlm.WmVlmRolloutWorkflow",
            workflow_kwargs=workflow_kwargs,
            eval_workflow=(
                "wmllm.trainer.backends.areal.workflow_vlm.WmVlmRolloutWorkflow"
                if valid_dataset is not None
                else None
            ),
            eval_workflow_kwargs=eval_workflow_kwargs if valid_dataset is not None else None,
        )
    return 0


if __name__ == "__main__":
    from wmllm.trainer.backends.areal.entry import main as canonical_main

    raise SystemExit(canonical_main(sys.argv[1:]))
