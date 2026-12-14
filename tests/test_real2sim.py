"""Lightweight entry point, reconstruction, and interactive replay contracts."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.api.types import TaskSpec
from wmllm.env import EnvGuard, create_env
from wmllm.real2sim import discover_mujoco_python
from wmllm.workflow.context import ContextBudget
from wmllm.workflow.driver import AsyncEpisodeDriver, ModelTurn

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "configs/headless/fineart_real_ep08691_replay.yaml"


def cli(*args, ok=True):
    proc = subprocess.run(
        [sys.executable, "-BS", "-m", "wmllm.real2sim", *map(str, args)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert (proc.returncode == 0) == ok, proc.stdout + proc.stderr
    return proc


def test_cli_without_site_packages():
    help_text = cli("--help").stdout
    for name in ("build", "calibrate", "variant", "observe", "verify", "audit", "benchmark", "demo"):
        assert name in help_text


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    root = Path(os.getenv("WM_AG_DATA", ROOT.parent.parent))
    if (
        not discover_mujoco_python()
        or not (
            Path(os.getenv("DATA_DIR", root / "data")) / "lerobot/FineART/data/chunk-000/file-044.parquet"
        ).is_file()
    ):
        pytest.skip("Requires local FineART assets and isolated MuJoCo environment")
    dest = tmp_path_factory.mktemp("replay")
    cli("build", "--spec", SPEC, "--out-dir", dest)
    return dest


def test_observation_and_calibration(episode, tmp_path):
    model = episode / "model.json"
    initial = episode / "observation.json"
    assert "q14_start" not in model.read_text()
    cli("observe", "--model", model, "--observation", initial, "--out-dir", tmp_path / "reset")
    assert (tmp_path / "reset/task.jsonl").read_bytes() == (episode / "task.jsonl").read_bytes()
    # Synthetic planar landmarks. Holdout checks the solver, not real camera accuracy.
    points = {
        "camera": "cam_high",
        "resolution": [640, 360],
        "z_m": -0.028,
        "fit": [[0, 0, 0, 0], [300, 0, 0.3, 0], [0, 300, 0, 0.3], [300, 300, 0.3, 0.3]],
        "holdout": [[90, 70, 0.09, 0.07]],
    }
    samples = tmp_path / "samples.json"
    samples.write_text(json.dumps(points))
    cli("calibrate", "--model", model, "--samples", samples, "--out-dir", tmp_path / "new")
    changed = tmp_path / "new/model.json"
    calibrated = json.loads(changed.read_text())
    assert calibrated["parent"] == json.loads(model.read_text())["version"]
    assert calibrated["planes"]["cam_high"]["holdout"]["max_mm"] < 1e-6
    obs = json.loads(initial.read_text())
    obs["objects"]["yellow_cube"] = {"camera": "cam_high", "center_px": [100, 150]}
    inp = tmp_path / "obs.json"
    inp.write_text(json.dumps(obs))
    cli("observe", "--model", changed, "--observation", inp, "--out-dir", tmp_path / "next")
    new = json.loads((tmp_path / "next/task.jsonl").read_text())
    assert new["init_kwargs"]["scene"]["objects"][0]["pos_m"] == pytest.approx([0.1, 0.15, -0.028])
    assert new["metadata"]["estimated_objects"] == ["yellow_cube"]
    obs["objects"].clear()
    inp.write_text(json.dumps(obs))
    assert (
        "Missing current pose"
        in cli(
            "observe", "--model", model, "--observation", inp, "--out-dir", tmp_path / "bad", ok=False
        ).stderr
    )


def test_asset_variant_without_source_recording(episode, tmp_path):
    changes = {
        "yellow_cube": {
            "mass_kg": 0.11,
            "size_m": [0.016, 0.017, 0.017],
            "friction": [0.6, 0.01, 0.002],
            "rgba": [1, 0.8, 0, 1],
        },
        "right_bin": {"wall_thickness_m": 0.012, "floor_thickness_m": 0.006},
    }
    path = tmp_path / "changes.json"
    path.write_text(json.dumps(changes))
    model = episode / "model.json"
    cli("variant", "--model", model, "--properties", path, "--out-dir", tmp_path / "new")
    new = tmp_path / "new/model.json"
    assert json.loads(new.read_text())["parent"] == json.loads(model.read_text())["version"]
    cli(
        "observe",
        "--model",
        new,
        "--observation",
        episode / "observation.json",
        "--out-dir",
        tmp_path / "obs",
    )
    task = json.loads((tmp_path / "obs/task.jsonl").read_text())
    cube, bin_, _ = task["init_kwargs"]["scene"]["objects"]
    assert cube["mass_kg"] == 0.11 and cube["friction"][0] == 0.6 and bin_["floor_thickness_m"] == 0.006
    for invalid in (
        {"friciton": 0.2},
        {"mass_kg": -1},
        {"mass_kg": True},
        {"size_m": [0.01]},
        {"friction": None},
        {"rgba": [1, 2, 0, 1]},
    ):
        path.write_text(json.dumps({"yellow_cube": invalid}))
        proc = cli("variant", "--model", model, "--properties", path, "--out-dir", tmp_path / "bad", ok=False)
        assert "ValueError" in proc.stderr
        assert not (tmp_path / "bad").exists()


def test_interactive_replay_and_branching(episode):
    raw = (episode / "task.jsonl").read_text()
    assert all(k not in raw for k in ("q14_end", "compiled_ee_delta_cm", "world_state_after", "parquet_path"))
    # AReaL batches heterogeneous object records through Arrow, which fills absent fields with null.
    from wmllm.trainer.backends.areal.task_dataset import load_task_manifest

    manifest = load_task_manifest(episode / "task.jsonl", default_env="fineart_replay", as_hf_dataset=True)
    task = TaskSpec.from_dict(manifest[0])
    demo = json.loads((episode / "replay_twin_episode.json").read_text())
    commands = demo["compiled_ee_delta_cm"]["steps"]
    env = create_env(task.env_name)
    protocol = FineARTEeDeltaProtocol(dynamic_views=True)
    try:
        assert not env.reset(task).frames
        snapshot = env.snapshot()
        partial = env.step(protocol.parse_response(json.dumps({"progress": "", "steps": commands[:9]})))
        assert not partial.success
        env.restore(snapshot)
        full = env.step(protocol.parse_response(json.dumps(demo["compiled_ee_delta_cm"])))
        assert full.success and full.executed_steps == 19
        assert env.privileged_state()["world_state"] == demo["world_state_after"]
        cams = ["cam_right_wrist", "cam_high"]
        visual = replace(task, init_kwargs={**task.init_kwargs, "render_init": True, "cameras": cams})
        first = env.reset(visual)
        assert [f.camera for f in first.frames] == cams
        assert env.reset(visual).frames == first.frames
        # The real rollout driver gets current images only. No demo is sent to the worker.
        driver = AsyncEpisodeDriver(EnvGuard(env), protocol, budget=ContextBudget(max_turns=2))

        async def policy(messages, frames, turn):
            assert sum(m["content"].count("<image>") for m in messages) == len(frames)
            assert len(frames) == (2 if turn == 1 else 0)
            steps = commands[:9] if turn == 1 else commands[9:]
            return ModelTurn(text=json.dumps({"progress": "test", "steps": steps}))

        rollout = asyncio.run(driver.run_episode(visual, policy))
        assert rollout.record.success and len(rollout.transitions) == 2
        assert env.privileged_state()["world_state"] == demo["world_state_after"]
    finally:
        env.close()


def test_loaded_tracking_and_release_sampling(episode, tmp_path):
    output = tmp_path / "audit"
    cli("audit", "--spec", SPEC, "--out-dir", output, "--strict")
    audit = json.loads((output / "audit.json").read_text())
    for mode in ("selected", "automatic"):
        run = audit[mode]
        assert all(run["checks"].values())
        assert run["real_fidelity"] == "unverified"
        assert run["recorded_clock"]["task_success"]
        assert run["recorded_clock"]["summary"]["elapsed_offset_s"]["max"] <= 0.001
        assert max(c["penetration_mm"].get("table_top", 0) for c in run["contacts"]) < 1
        assert len(run["trials"]) == 21
    assert 586 in [w["frame"] for w in audit["automatic"]["waypoints"]]
    for name in ("model.json", "observation.json", "task.jsonl", "replay_twin_episode.json"):
        assert (episode / name).read_bytes() == (
            ROOT / "examples/real2sim/fineart_yellow_bin" / name
        ).read_bytes()
