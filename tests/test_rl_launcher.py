"""Unit tests for wmLLM RL driver, reward composition, and wmllm/trainer/rl.py launcher."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

import wmllm.trainer.backends  # noqa: F401
from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.api.types import TaskSpec
from wmllm.env import MockEnvBackend
from wmllm.reward import RewardComposer, RewardConfig, create_verifier, is_group_informative
from wmllm.trainer import rl as rl_trainer
from wmllm.trainer.backends.base import get_rl_backend, list_rl_backends
from wmllm.workflow import AsyncEpisodeDriver, ContextBudget, ModelTurn, TrajectorySink


def _action_json(right_cmds: list[str], progress: str = "step") -> str:
    return json.dumps({"progress": progress, "steps": [{"left": ["wait"], "right": right_cmds}]})


def test_async_episode_driver_and_hybrid_reward(tmp_path: Path):
    backend = MockEnvBackend()
    proto = FineARTEeDeltaProtocol(position_unit="cm")
    sink = TrajectorySink(tmp_path / "async_rollouts.jsonl")
    driver = AsyncEpisodeDriver(
        backend=backend,
        protocol=proto,
        verifier=create_verifier("staged_pick_place"),
        budget=ContextBudget(max_turns=5),
        reward_composer=RewardComposer(RewardConfig(mode="hybrid", terminal_success_reward=1.0)),
        sink=sink,
    )

    scripted = [
        _action_json(["move x +10.0", "move z -8.0"]),
        _action_json(["grip -30.0"]),
        _action_json(["move z +8.0"]),
        _action_json(["move y +10.0", "move z -8.0", "grip +30.0"]),
    ]

    async def fake_generate(_messages, _frames, turn_idx):
        return ModelTurn(
            text=scripted[turn_idx - 1],
            output_tokens=16,
            backend_payload={"turn": turn_idx},
        )

    rollout = asyncio.run(
        driver.run_episode(
            TaskSpec(task_id="async_pick", instruction="Pick and place"),
            fake_generate,
        )
    )
    assert rollout.aborted is False
    assert rollout.record.success is True
    assert len(rollout.transitions) == 4
    # Net progress delta (1.0) + terminal bonus (1.0) == 2.0
    assert rollout.record.total_reward == pytest.approx(2.0)
    assert sink.count == 1
    assert is_group_informative([0.0, 1.0, 0.0, 1.0]) is True
    assert is_group_informative([1.0, 1.0, 1.0, 1.0]) is False


def test_async_episode_driver_drops_aborted_rollout_from_sink(tmp_path: Path):
    sink = TrajectorySink(tmp_path / "aborted.jsonl")
    driver = AsyncEpisodeDriver(
        backend=MockEnvBackend(),
        protocol=FineARTEeDeltaProtocol(position_unit="cm"),
        sink=sink,
    )

    async def abort_generate(_messages, _frames, _turn_idx):
        return ModelTurn(text="", aborted=True)

    rollout = asyncio.run(
        driver.run_episode(TaskSpec(task_id="abort_ep", instruction="test"), abort_generate)
    )
    assert rollout.aborted is True
    assert rollout.transitions == ()
    assert sink.count == 0


def test_rl_launcher_dry_run_areal_and_secret_redaction(tmp_path: Path, capsys):
    assert {"areal", "verl", "swift"} <= set(list_rl_backends())
    wm_root = Path(__file__).resolve().parents[1]
    fake_model = tmp_path / "Qwen3.5-9B"
    fake_save = tmp_path / "out_rl"

    rc = rl_trainer.main(
        [
            "--dry-run",
            "--RL_BACKEND=areal",
            "--TRAIN_CONFIG=configs/training/rl/robotwin_smoke.yaml",
            f"--MODEL_DIR={fake_model}",
            f"--SAVE_DIR={fake_save}",
            "--LEARNING_RATE=2e-6",
            "--WM_MAX_TURNS=4",
            "--",
            "gconfig.n_samples=8",
        ],
        base_env={
            "WM_ROOT": str(wm_root),
            "SWANLAB_API_KEY": "super-secret-value",
        },
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "super-secret-value" not in out
    assert "wmllm.trainer.backends.areal.entry" in out
    assert "wm_max_turns=4" in out
    assert "actor.optimizer.lr=2e-6" in out
    assert "gconfig.n_samples=8" in out
    assert '"AREAL_DIR"' not in out
    assert '"areal_source": "package:areal==' in out


def test_rl_launcher_recipe_runtime_and_reserved_backends(tmp_path: Path, capsys):
    wm_root = Path(__file__).resolve().parents[1]
    rc = rl_trainer.main(
        ["--recipe-runtime", "--TRAIN_CONFIG=configs/training/rl/robotwin_smoke.yaml"],
        base_env={"WM_ROOT": str(wm_root)},
    )
    assert rc == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "areal"

    # Reserved backends validate and raise explicit NotImplementedError cleanly.
    spec, _ = rl_trainer.build_job_spec(
        [
            "--dry-run",
            "--RL_BACKEND=verl",
            f"--MODEL_DIR={tmp_path / 'model'}",
            f"--SAVE_DIR={tmp_path / 'save'}",
        ],
        base_env={"WM_ROOT": str(wm_root)},
    )
    with pytest.raises(NotImplementedError, match="verl"):
        get_rl_backend("verl").build_launch(spec)

    # Passing secret directly to wmllm/trainer/rl.py is blocked.
    with pytest.raises(SystemExit) as exc:
        rl_trainer.main(["--SWANLAB_API_KEY=leak"], base_env={"WM_ROOT": str(wm_root)})
    assert exc.value.code == 2


def test_run_rl_sh_single_and_multinode_cce_dry_run(tmp_path: Path):
    import os
    import subprocess

    wm_root = Path(__file__).resolve().parents[1]
    script = wm_root / "scripts/train/run_rl.sh"
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"NNODES", "NODE_RANK", "MA_NUM_HOSTS", "MA_NUM_GPUS", "VC_TASK_INDEX", "VC_WORKER_HOSTS"}
    }

    # 1-node local dry-run
    res1 = subprocess.run(
        [
            "bash",
            str(script),
            "--dry-run",
            "--TRAIN_CONFIG=configs/training/rl/robotwin_smoke.yaml",
            f"--MODEL_DIR={tmp_path / 'model'}",
        ],
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "nodes=1 rank=0" in res1.stdout
    assert "ray=0" in res1.stdout
    assert "scheduler.type=local" in res1.stdout

    # 2-node CCE Ray head (rank 0)
    cce_env = {
        **base_env,
        "MA_NUM_HOSTS": "2",
        "MA_NUM_GPUS": "8",
        "VC_TASK_INDEX": "0",
        "VC_WORKER_HOSTS": "127.0.0.1,127.0.0.1",
    }
    res_head = subprocess.run(
        [
            "bash",
            str(script),
            "--dry-run",
            "--TRAIN_CONFIG=configs/training/rl/robotwin_smoke.yaml",
            f"--MODEL_DIR={tmp_path / 'model'}",
        ],
        env=cce_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "nodes=2 rank=0" in res_head.stdout
    assert "ray=1" in res_head.stdout
    assert "Dry-run Ray head: ray start --head" in res_head.stdout
    assert "scheduler.type=ray" in res_head.stdout

    # 2-node CCE Ray worker (rank 1)
    res_worker = subprocess.run(
        [
            "bash",
            str(script),
            "--dry-run",
            "--TRAIN_CONFIG=configs/training/rl/robotwin_smoke.yaml",
            f"--MODEL_DIR={tmp_path / 'model'}",
        ],
        env={**cce_env, "VC_TASK_INDEX": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "nodes=2 rank=1" in res_worker.stdout
    assert "Dry-run Ray worker: ray start --address=127.0.0.1:6060" in res_worker.stdout


def test_track_a_fineart_rlvr_recipe_dry_run(tmp_path: Path):
    import os
    import subprocess

    wm_root = Path(__file__).resolve().parents[1]
    script = wm_root / "scripts/train/run_rl.sh"
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"NNODES", "NODE_RANK", "MA_NUM_HOSTS", "MA_NUM_GPUS", "VC_TASK_INDEX", "VC_WORKER_HOSTS"}
    }
    res = subprocess.run(
        [
            "bash",
            str(script),
            "--dry-run",
            "--RL_CONFIG=configs/training/rl/fineart_rlvr_smoke.yaml",
            f"--MODEL_DIR={tmp_path / 'model'}",
        ],
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "wm_env_backend=offline_fineart" in res.stdout
    assert "wm_verifier=offline_fineart" in res.stdout
    assert "wm_max_turns=1" in res.stdout
    assert "wm_reward_mode=progress_delta" in res.stdout
    assert "actor.backend=fsdp:d4p1t1" in res.stdout
    assert "rollout.backend=sglang:d2p1t2" in res.stdout


