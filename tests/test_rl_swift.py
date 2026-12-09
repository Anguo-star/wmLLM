"""Unit tests for SwiftRLBackend, WmFineArtORM, AReaL RoboTwin task defaults,
and closed-loop rollout trajectory curation into `chat_files` SFT datasets.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.data.curate_rollout_trajectories import main as curate_rollouts_main
from wmllm.agent import EmbodiedAgent, MockPolicyClient
from wmllm.api import AgentMode, TaskSpec
from wmllm.dataset import create_dataset_source, parse_datasets_config
from wmllm.env import MockEnvBackend
from wmllm.env.offline_fineart import task_spec_from_fineart_row
from wmllm.eval.sim_closed_loop import evaluate_sim_closed_loop
from wmllm.trainer import rl as rl_trainer
from wmllm.trainer.backends.areal.task_dataset import default_smoke_tasks
from wmllm.trainer.backends.swift.orm_plugin import (
    WmActionFormatORM,
    WmFineArtORM,
    prepare_swift_grpo_dataset,
)


def _sample_fineart_task(wm_root: Path) -> tuple[TaskSpec, str]:
    example_file = wm_root / "examples" / "fineart" / "fast" / "ee_delta_training_row_v3.jsonl"
    row = json.loads(example_file.read_text(encoding="utf-8").splitlines()[0])
    spec = task_spec_from_fineart_row(row, task_id="sample_0", anchor_dir=example_file.parent)
    gt_json = str(row["messages"][-1]["content"])
    return spec, gt_json


def test_swift_orm_plugin_scores_oracle_wait_oob_and_syntax() -> None:
    wm_root = Path(__file__).resolve().parents[1]
    spec, _ = _sample_fineart_task(wm_root)
    from wmllm.eval.fineart_offline import OracleFineARTPolicyClient

    oracle_cm = OracleFineARTPolicyClient([spec], position_unit="cm").generate([], (), 1).text
    wait_json = '{"progress":null,"steps":[{"left":["wait"],"right":["wait"]}]}'
    oob_json = '{"progress":"oob","steps":[{"left":["wait"],"right":["grip +40.0"]}]}'
    bad_syntax = '{"progress":"bad","steps":['

    orm = WmFineArtORM(position_unit="cm")
    scores = orm(
        completions=[
            oracle_cm,
            [{"role": "assistant", "content": wait_json}],
            oob_json,
            bad_syntax,
        ],
        task_spec=[spec.to_dict(), json.dumps(spec.to_dict()), spec, spec.to_dict()],
    )
    assert scores[0] == pytest.approx(1.0, abs=1e-4)
    assert 0.0 <= scores[1] <= 0.05
    assert scores[2] == pytest.approx(-0.20, abs=1e-4)
    assert -0.50 <= scores[3] < -0.20

    fmt_orm = WmActionFormatORM(position_unit="cm")
    fmt_scores = fmt_orm([oracle_cm, bad_syntax])
    assert fmt_scores[0] == 1.0
    assert -0.50 <= fmt_scores[1] < -0.20


def test_swift_rl_backend_dataset_compile_launch_and_run_rl_sh(tmp_path: Path, capsys) -> None:
    wm_root = Path(__file__).resolve().parents[1]
    spec, _ = _sample_fineart_task(wm_root)
    dummy_imgs = []
    for i in range(4):
        img_p = tmp_path / f"cam_{i}.jpg"
        img_p.write_bytes(b"\xff\xd8\xff\xd9")
        dummy_imgs.append(str(img_p))
    patched_spec = TaskSpec(
        task_id=spec.task_id,
        instruction=spec.instruction,
        env_name="offline_fineart",
        seed=0,
        init_kwargs={**spec.init_kwargs, "images": dummy_imgs},
        metadata=spec.metadata,
    )

    manifest = tmp_path / "fineart_rlvr_mini.jsonl"
    manifest.write_text(json.dumps(patched_spec.to_dict(), ensure_ascii=False) + "\n", encoding="utf-8")

    compiled = tmp_path / "compiled_grpo.jsonl"
    n_rows = prepare_swift_grpo_dataset(manifest, compiled, position_unit="cm")
    assert n_rows == 1
    row = json.loads(compiled.read_text(encoding="utf-8").splitlines()[0])
    assert len(row["messages"]) == 2
    assert row["messages"][1]["content"].count("<image>") == 4
    assert len(row["images"]) == 4

    fake_model = tmp_path / "Qwen3.5-9B"
    fake_save = tmp_path / "swift_rl_out"

    rc = rl_trainer.main(
        [
            "--dry-run",
            "--RL_CONFIG=configs/training/rl/fineart_swift_grpo_smoke.yaml",
            f"--MODEL_DIR={fake_model}",
            f"--SAVE_DIR={fake_save}",
            f"--WM_TASK_MANIFEST={manifest}",
            "--LEARNING_RATE=3e-6",
            "--",
            "--num_generations",
            "8",
        ],
        base_env={"WM_ROOT": str(wm_root), "NPROC_PER_NODE": "4"},
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "torch.distributed.run" in out
    assert "--nproc_per_node=4" in out
    assert "swift.cli.rlhf" in out
    assert "--rlhf_type grpo" in out
    assert "orm_plugin.py" in out
    assert "wmllm_fineart" in out
    assert "--tuner_type lora" in out
    assert "--learning_rate 3e-6" in out

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"NNODES", "NODE_RANK", "MA_NUM_HOSTS", "MA_NUM_GPUS", "VC_TASK_INDEX", "VC_WORKER_HOSTS"}
    }
    res = subprocess.run(
        [
            "bash",
            str(wm_root / "scripts" / "train" / "run_rl.sh"),
            "--dry-run",
            "--RL_CONFIG=configs/training/rl/fineart_swift_grpo_smoke.yaml",
            f"--MODEL_DIR={fake_model}",
            f"--WM_TASK_MANIFEST={manifest}",
        ],
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "runtime_profile=swift" in res.stdout
    assert "ray=0" in res.stdout
    assert "cluster.n_nodes=" not in res.stdout
    assert "swift.cli.rlhf" in res.stdout


def test_areal_robotwin_tasks_and_rollout_curation_to_sft(tmp_path: Path) -> None:
    rt_tasks = default_smoke_tasks("robotwin")
    assert len(rt_tasks) >= 1
    assert rt_tasks[0]["task_id"] == "click_bell"
    assert rt_tasks[0]["init_kwargs"]["task_name"] == "click_bell"

    env = MockEnvBackend()
    client = MockPolicyClient(
        [
            # Ep 1: single-pass success without runtime guard feedback
            '{"progress":"grasp","steps":[{"left":["wait"],"right":["move x +10.0","move z -8.0"]},{"left":["wait"],"right":["grip -30.0"]}]}',
            '{"progress":"carry","steps":[{"left":["wait"],"right":["move z +8.0"]},{"left":["wait"],"right":["move y +10.0","move z -8.0"]}]}',
            '{"progress":"release","steps":[{"left":["wait"],"right":["grip +25.0"]}]}',
            # Ep 2: unsuccessful episode
            '{"progress":"idle1","steps":[{"left":["wait"],"right":["wait"]}]}',
            '{"progress":"idle2","steps":[{"left":["wait"],"right":["wait"]}]}',
            # Ep 3: Turn 1 guard feedback -> Turn 2-4 closed-loop adaptation to completion
            '{"progress":"oob_grip","steps":[{"left":["wait"],"right":["grip +20.0"]}]}',
            '{"progress":"grasp_adapted","steps":[{"left":["wait"],"right":["move x +10.0","move z -8.0"]},{"left":["wait"],"right":["grip -30.0"]}]}',
            '{"progress":"carry_adapted","steps":[{"left":["wait"],"right":["move z +8.0"]},{"left":["wait"],"right":["move y +10.0","move z -8.0"]}]}',
            '{"progress":"release_adapted","steps":[{"left":["wait"],"right":["grip +25.0"]}]}',
        ]
    )
    agent = EmbodiedAgent(client, mode=AgentMode.DIRECT)
    rollout_dir = tmp_path / "rollouts"

    evaluate_sim_closed_loop(
        env=env,
        agent=agent,
        tasks=[TaskSpec(task_id="ep_clean", instruction="Place block")],
        max_turns=4,
        save_frames=True,
        out_dir=rollout_dir / "batch1",
    )
    evaluate_sim_closed_loop(
        env=env,
        agent=agent,
        tasks=[TaskSpec(task_id="ep_fail", instruction="Place block")],
        max_turns=2,
        save_frames=True,
        out_dir=rollout_dir / "batch2",
    )
    evaluate_sim_closed_loop(
        env=env,
        agent=agent,
        tasks=[TaskSpec(task_id="ep_adapted", instruction="Place block")],
        max_turns=5,
        save_frames=True,
        out_dir=rollout_dir / "batch3",
    )

    curated_dir = tmp_path / "curated_out"
    rc = curate_rollouts_main(
        [
            "--inputs",
            str(rollout_dir),
            "--out-dir",
            str(curated_dir),
            "--require-saved-images",
        ]
    )
    assert rc == 0

    summary = json.loads((curated_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["total_episodes"] == 3
    assert summary["successful_episodes"] == 2
    assert summary["curated_episodes"] == 1
    assert summary["episodes_by_event"] == {"guard_clamp": 1}
    assert summary["exported_sft_turns"] == 3

    sft_file = curated_dir / "sft_chat.jsonl"
    train_specs, _, _ = parse_datasets_config(
        {"train": [{"name": "chat_files", "path": str(sft_file)}]}, {}
    )
    ds_source = create_dataset_source(train_specs[0])
    gen_fn, gen_kw = ds_source.generator_and_kwargs()
    rows = list(gen_fn(**gen_kw))
    assert len(rows) == 3
    assert "PREVIOUS TURN FEEDBACK" in rows[0]["messages"][1]["content"]
    assert "Safety guard intercepted action" in rows[0]["messages"][1]["content"]
    assert len(rows[0]["images"]) == 4
    assert all(
        Path(p["path"] if isinstance(p, dict) else p).is_file()
        for p in rows[0]["images"]
    )
