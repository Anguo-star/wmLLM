"""Nero export conventions, kinematic replay, RUA tool calls and console handoff."""

import json
import math
import sys
from types import SimpleNamespace

import pytest

from apps.console import recordings
from tools.sim import nero_rua
from tools.sim.sample_real2sim import read_window
from wmllm.agent.rua.demonstration import rollout
from wmllm.api.types import TaskSpec
from wmllm.env import create_env
from wmllm.env.kinematics import PROFILES
from wmllm.real2sim import discover_mujoco_python, main

CONFIG = json.loads(PROFILES.read_bytes())
SOURCE = CONFIG["sources"]["nero"]
SUBSET = "pour_rice_simplified"
NEEDS_SIM = pytest.mark.skipif(not discover_mujoco_python(), reason="needs the isolated MuJoCo worker")


def write(file, data):
    file.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("REAL2SIM_DATA_PYTHON", sys.executable)
    monkeypatch.setenv("WM_REAL2SIM_PROFILES", str(PROFILES))
    path = tmp_path / "collected_data" / SUBSET
    meta = path / "meta"
    (meta / "episodes").mkdir(parents=True)
    joints, poses = [], []
    for side in ("left", "right"):
        joints.extend([f"{side}_joint_{i}" for i in range(1, 8)] + [f"{side}_gripper_width_m"])
        poses.extend(f"{side}_{k}" for k in ["x", "y", "z", "roll", "pitch", "yaw"])
    write(
        meta / "info.json",
        {
            "robot_type": "nero_dual",
            "total_episodes": 1,
            "fps": 20,
            "features": {
                "observation.state": {"names": {"axes": joints}},
                "observation.state.ee_pose": {"names": {"axes": poses}},
            },
        },
    )
    score = {"episode_index": 0, "episode_id": "actual", "score": 3}
    write(meta / "scores.json", {"episodes": [dict(score, note="2 3")]})
    write(path / "nero_manifest.json", {"episodes": ["stale"]})
    stages = [
        {"index": i, "start_frame": a, "end_frame": b, "arm": "双臂", "label": f"段{i}", "name": f"s{i}"}
        for i, (a, b) in enumerate([(1, 4), (5, 13)])
    ]
    item = dict(score, frames=14, colors=["red", "blue"], subtasks=stages)
    write(meta / "subtasks.json", {"episodes": [item], "fps": 20})
    return path


def add_parquet(path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    data = path / "data/chunk-000"
    data.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": [0],
                "dataset_from_index": [0],
                "dataset_to_index": [14],
                "data/chunk_index": [0],
                "data/file_index": [0],
            }
        ),
        path / "meta/episodes/index.parquet",
    )
    states, poses = [], []
    for i in range(14):
        angle = 0.005 * i
        states.append([angle] + [0.0] * 6 + [0.06] + [0.0] * 7 + [0.08])
        # Only joint 1 turns, both flange poses expressed in their respective bases.
        poses.append(
            [
                x
                for a in (angle, 0)
                for x in (0.0235 * math.sin(a), -0.0235 * math.cos(a), 0.718, math.pi / 2, -math.pi / 2, a)
            ]
        )
    pq.write_table(
        pa.table(
            {
                "frame_index": pa.array([[i] for i in range(14)], type=pa.list_(pa.int64(), 1)),
                "timestamp": pa.array([[i / 20] for i in range(14)], type=pa.list_(pa.float32(), 1)),
                "episode_index": pa.array([[0]] * 14, type=pa.list_(pa.int64(), 1)),
                "observation.state": states,
                "observation.state.ee_pose": poses,
            }
        ),
        data / "file-000.parquet",
    )


def test_demo_index_and_console_validation(dataset, tmp_path):
    info = recordings.catalog(tmp_path)["rua"]["subsets"][SUBSET]["episodes"][0]
    assert info["episode_id"] == "actual" and info["note"] == "2 3"
    data = {
        "mode": "rua",
        "dataset": "nero",
        "subset": SUBSET,
        "episode": 0,
        "subtask": 1,
        "execution_mode": "rua-clean",
    }
    args = recordings.plan(dict(data, root="/bad", command="ignored"))["args"]
    assert args[0] == "rua" and str(dataset) in args and "/bad" not in args
    for fields in [
        {"dataset": "hy"},
        {"subset": ".."},
        {"episode": False},
        {"episode": 1},
        {"subtask": True},
        {"subtask": 2},
        {"subtask": -1},
        {"execution_mode": "native"},
    ]:
        with pytest.raises(ValueError):
            recordings.plan(dict(data, **fields))
    file = dataset / "meta/subtasks.json"
    tasks = json.loads(file.read_bytes())
    tasks["episodes"][0]["score"] = 5
    write(file, tasks)
    with pytest.raises(ValueError, match="score mismatch"):
        nero_rua.episodes(dataset)
    assert "error" in recordings.catalog(tmp_path)["rua"]["subsets"][SUBSET]
    tasks["episodes"][0]["score"] = 3
    tasks["episodes"][0]["subtasks"][1]["start_frame"] = 4
    write(file, tasks)
    with pytest.raises(ValueError, match="boundary"):
        nero_rua.episodes(dataset)


def test_singleton_columns_and_dataset_clock(dataset):
    add_parquet(dataset)
    rows = read_window(dataset, SOURCE, 0, 4, 2)
    assert [r["frame_index"] for r in rows] == [4, 5]
    assert rows[0]["timestamp"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="frame count"):
        read_window(dataset, SOURCE, 0, 1, 2, expected_length=17)
    with pytest.raises(ValueError, match="episode boundary"):
        read_window(dataset, SOURCE, 0, 13, 2)
    info = json.loads((dataset / "meta/info.json").read_bytes())
    info["features"]["observation.state"]["names"]["axes"].reverse()
    with pytest.raises(ValueError, match="axes"):
        nero_rua.validate_layout(info, SOURCE, CONFIG["robots"]["nero_dual"])


@NEEDS_SIM
def test_cli_batch_history_and_independent_policy(dataset, tmp_path):
    add_parquet(dataset)
    out = tmp_path / "batch"
    assert main(["rua", "--all", "--subset", SUBSET, "--out-dir", str(out)]) == 0
    (summary,) = json.loads((out / "index.json").read_bytes())
    key = f"batch/{SUBSET}/ep000"
    assert key in recordings.catalog(tmp_path)["history"]
    result = recordings.result(tmp_path, key)
    policy = result["rua_policy"]
    assert result["check"]["recorded_tip_max_mm"] < 1e-5
    assert result["check"]["recorded_tip_max_deg"] < 1e-5
    assert summary["replay_frames"] == 13 and summary["start"] == 1
    assert summary["usage"] == {"calls": 7, "steps": 12, "simulated_steps": 12, "invalid": 0}
    assert [i for i, _ in policy["keyframes"]] == [1, 4, 5, 13]
    assert not {"score", "note", "episode_id"} & policy.keys()
    folder = tmp_path / key
    calls = [json.loads(s) for s in (folder / "rua_calls.jsonl").read_text().splitlines()]
    assert [len(c["actions"]) for c in calls if c.get("tool") == "simulate"] == [3, 8, 1]
    assert calls[-1] == {"submit": True}
    task = TaskSpec.from_dict(json.loads((folder / "task.jsonl").read_bytes()))
    assert not {"score", "note", "reference", "stages", "keyframes"} & task.init_kwargs.keys()
    env = create_env(task.env_name)
    try:
        assert len(list(rollout(env, task, policy))) == 13
        policy["keyframes"][0][1][0] += 1
        with pytest.raises(ValueError, match="diverged"):
            list(rollout(env, task, policy))
    finally:
        env.close()
    with pytest.raises(ValueError, match="交互"):
        recordings.activate(SimpleNamespace(root=tmp_path), key)
    write(folder / "rua_policy.json", policy)
    with pytest.raises(ValueError, match="策略"):
        recordings.result(tmp_path, key)


@NEEDS_SIM
def test_batch_console_and_cli_agree(dataset, tmp_path):
    add_parquet(dataset)
    request = {"mode": "rua", "dataset": "nero", "subset": SUBSET, "episode": "all"}
    with pytest.raises(ValueError):
        recordings.plan(dict(request, subtask=0))
    plan = recordings.plan(request)
    result = recordings.run(plan, tmp_path / "console")
    assert result == {"status": "completed", "rua_batch": "console", "episodes": 1}
    assert main(["rua", "--subset", SUBSET, "--out-dir", str(tmp_path / "cli")]) == 0
    first = recordings.result(tmp_path, f"console/{SUBSET}/ep000")
    second = recordings.result(tmp_path, "cli")
    for field in ("check", "rua_policy", "calls", "trace", "task"):
        assert first[field] == second[field]
    with pytest.raises(ValueError):
        recordings.result(tmp_path, f"../console/{SUBSET}/ep000")


@NEEDS_SIM
def test_console_single_stage_clean(dataset, tmp_path):
    add_parquet(dataset)
    data = {
        "mode": "rua",
        "dataset": "nero",
        "subset": SUBSET,
        "episode": 0,
        "subtask": 1,
        "execution_mode": "rua-clean",
    }
    path = tmp_path / "job"
    recordings.run(recordings.plan(data), path)
    result = recordings.result(tmp_path, path.name)
    assert [p["frame"] for p in result["track"]] == list(range(5, 14))
    calls = [json.loads(line) for line in (path / "rua_calls.jsonl").read_text().splitlines()]
    assert [c["tool"] for c in calls] == ["move"] * 8 + ["finish"]
    assert calls[0]["action"][0] == pytest.approx(0.03)
    assert result["check"]["rua"]["usage"]["simulated_steps"] == 0
    (path / "rua_calls.jsonl").write_text("")
    with pytest.raises(ValueError, match="调用记录"):
        recordings.result(tmp_path, path.name)
