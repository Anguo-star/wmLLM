"""AReaL-v2 PPOTrainer entry module launched by backends.areal.rl."""

from __future__ import annotations

import sys
from dataclasses import dataclass

from .task_dataset import load_task_manifest


def _build_config_class():
    from areal.api.cli_args import GRPOConfig

    @dataclass
    class WmArealGRPOConfig(GRPOConfig):
        wm_env_backend: str = "mock"
        wm_verifier: str = "terminal_binary"
        wm_position_unit: str = "cm"
        wm_think_mode: str = "fast"
        wm_max_turns: int = 6
        wm_max_history_turns: int = 2
        wm_keep_images_turns: int = 1
        wm_reward_mode: str = "terminal_binary"
        wm_task_manifest: str = ""
        wm_trajectory_sink: str = ""
        wm_max_pixels: int = 784000

    return WmArealGRPOConfig


def main(argv: list[str] | None = None) -> int:
    from areal import PPOTrainer
    from areal.api.cli_args import load_expr_config

    args = sys.argv[1:] if argv is None else argv
    config_cls = _build_config_class()
    config, _ = load_expr_config(args, config_cls)

    train_dataset = load_task_manifest(
        config.wm_task_manifest or None,
        default_env=config.wm_env_backend,
        as_hf_dataset=True,
    )
    valid_dataset = train_dataset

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
        "max_pixels": config.wm_max_pixels,
    }
    eval_workflow_kwargs = {**workflow_kwargs, "gconfig": config.eval_gconfig}

    with PPOTrainer(
        config,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
    ) as trainer:
        trainer.train(
            workflow="backends.areal.workflow_vlm.WmVlmRolloutWorkflow",
            workflow_kwargs=workflow_kwargs,
            eval_workflow="backends.areal.workflow_vlm.WmVlmRolloutWorkflow",
            eval_workflow_kwargs=eval_workflow_kwargs,
        )
    return 0


if __name__ == "__main__":
    from backends.areal.entry import main as canonical_main

    raise SystemExit(canonical_main(sys.argv[1:]))
