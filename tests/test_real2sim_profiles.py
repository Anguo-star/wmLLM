"""Robot identity, source dimensions and cross-profile reset contracts."""

import json
import os
import subprocess
import sys
from unittest.mock import patch

import pytest

from tools.sim.sample_real2sim import PROFILES, ROOT, decode
from wmllm.api.types import ActionChunk, ActionSpace
from wmllm.env import create_env
from wmllm.env.kinematics import bind, make_model
from wmllm.env.rpc import RpcProtocolError
from wmllm.real2sim import discover_mujoco_python

CONFIG = json.loads(PROFILES.read_text())
SOURCES, ROBOTS = CONFIG["sources"], CONFIG["robots"]
needs_worker = pytest.mark.skipif(
    not discover_mujoco_python(), reason="Requires an isolated MuJoCo interpreter"
)


def test_recording_layouts():
    def read(key, *data):
        src = SOURCES[key]
        row = {col: v for (col, _), v in zip(src["fields"], data)}
        return decode(dict(row, frame_index=0), src, ROBOTS[src["robot"]])

    fine = read("fineart", list(range(14)))
    assert fine["left"]["joints_rad"] == list(range(6))
    assert fine["right"]["gripper"] == 13
    assert read("droid", list(range(7)), 0.25)["arm"] == {"joints_rad": list(range(7)), "gripper": 0.25}
    assert read("bridge", [0] * 6 + [1.07])["arm"]["quaternion_xyzw"] == [0, 0, 0, 1]
    hy = read("hy", [0, 0, 0, 0, 0, 0, 1, 80] * 2)
    assert hy["right"]["gripper"] == 80 and "joints_rad" not in hy["right"]
    with pytest.raises(ValueError, match="zero quaternion"):
        read("hy", [0] * 16)
    for bad in ([0] * 14, [float("nan")] * 7, [False] * 7):
        with pytest.raises(ValueError, match="finite"):
            read("droid", bad, 0.1)


@needs_worker
def test_switch_robot_without_changing_worker(tmp_path):
    # Non-Trossen URDF, no gripper. Source columns are in reverse order.
    assets = tmp_path / "assets"
    assets.mkdir()
    path = assets / "fixture.urdf"
    path.write_text("""<robot name="two">
      <link name="base"/><link name="elbow"/><link name="wrist"/><link name="tool"/>
      <joint name="a" type="continuous"><parent link="base"/><child link="elbow"/><axis xyz="0 0 1"/></joint>
      <joint name="b" type="continuous"><parent link="elbow"/><child link="wrist"/><origin xyz=".1 0 0"/><axis xyz="0 0 1"/></joint>
      <joint name="end" type="fixed"><parent link="wrist"/><child link="tool"/><origin xyz=".1 0 0"/></joint>
    </robot>""")
    robot = {"urdf": path.name, "arms": {"tool": {"joints": ["a", "b"], "tip": "tool"}}}
    src = {"layout": "joints", "order": ["tool"], "fields": [["angles", 2]], "indices": [1, 0]}
    initial = decode({"angles": [0, 0]}, src, robot)
    goal = decode({"angles": [0, 1.5707963267948966]}, src, robot)
    with patch.dict(os.environ, WM_RUNTIME=str(tmp_path)):
        model = make_model("two", robot, 10)
        changed = dict(model["robot"], urdf_sha256="0" * 64)
        with pytest.raises(ValueError, match="URDF differs"):
            make_model("two", changed, 10)
    task = bind(model, {"id": "start", "profile_id": "two", "arms": initial})
    env = create_env(task.env_name, extra_env={"WM_RUNTIME": str(tmp_path)})
    try:
        assert env.reset(task).arms["tool"].position_mm == pytest.approx((200, 0, 0))
        snap = env.snapshot()
        act = ActionChunk.from_arm_targets([goal], space=ActionSpace.JOINT_POS)
        out = env.step(act)
        assert out.observation.arms["tool"].position_mm == pytest.approx((0, 200, 0), abs=1e-8)
        assert out.observation.timestamp_s == 0.1 and out.success is None
        env.restore(snap)
        assert env.step(act).observation == out.observation
        ee = make_model("widowx_bridge", ROBOTS["widowx_bridge"], 5)
        with pytest.raises(ValueError, match="profiles differ"):
            bind(ee, {"profile_id": "two", "arms": initial})
        target = {"arm": {"position_m": [0.2, 0.1, 0.3], "quaternion_xyzw": [0, 0, 0, 1], "gripper": 1.07}}
        reset = env.reset(bind(ee, {"id": "pose", "profile_id": "widowx_bridge", "arms": target}))
        assert reset.arms["arm"].qpos is None and reset.arms["arm"].carriage_mm is None
        assert reset.extra["gripper"] == {"arm": 1.07}
        with pytest.raises(RpcProtocolError, match="ee_pose"):
            env.step(act)
        path.write_text(path.read_text() + "\n")
        with pytest.raises(RpcProtocolError, match="URDF differs"):
            env.reset(task)
    finally:
        env.close()


@needs_worker
def test_legacy_scene_binds_named_arms(tmp_path):
    example = ROOT / "examples/real2sim"
    original = json.loads((example / "fineart_yellow_bin/observation.json").read_text())
    q = original.pop("q14")
    original.update(
        profile_id="fineart_trossen_v1",
        arms=decode({"observation.state": q}, SOURCES["fineart"], ROBOTS["fineart_trossen_v1"]),
    )
    source = tmp_path / "state.json"
    source.write_text(json.dumps(original))
    folder = example / "fineart_yellow_bin"
    cmd = [
        sys.executable,
        "-BS",
        "-m",
        "wmllm.real2sim",
        "observe",
        "--model",
        str(folder / "model.json"),
        "--observation",
        str(source),
        "--out-dir",
        str(tmp_path / "task"),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    task = json.loads((tmp_path / "task/task.jsonl").read_text())
    assert task["init_kwargs"] == json.loads((folder / "task.jsonl").read_text())["init_kwargs"]


@needs_worker
def test_sample_keeps_reference_out_of_reset(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    data = tmp_path / "data/chunk-003"
    meta = tmp_path / "meta/episodes"
    data.mkdir(parents=True)
    meta.mkdir(parents=True)
    (meta.parent / "info.json").write_text('{"fps":5}')
    pq.write_table(
        pa.table(
            {
                "episode_index": [42],
                "dataset_from_index": [125],
                "dataset_to_index": [127],
                "data/chunk_index": [3],
                "data/file_index": [7],
            }
        ),
        meta / "index.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "episode_index": [42, 42],
                "frame_index": [0, 1],
                "timestamp": [0.0, 0.2],
                "observation.state": [[0.2, 0, 0, 0, 0, 0, 1.04], [0.3, 0, 0, 0, 0, 0, 0.42]],
            }
        ),
        data / "file-007.parquet",
    )
    # The exported scene must still work when the original custom registry disappears.
    profiles = tmp_path / "custom.json"
    custom = {
        "sources": {"bridge": dict(SOURCES["bridge"], robot="local_arm")},
        "robots": {"local_arm": ROBOTS["widowx_bridge"]},
    }
    profiles.write_text(json.dumps(custom))
    cmd = [
        sys.executable,
        "-BS",
        "-m",
        "wmllm.real2sim",
        "sample",
        "--root",
        str(tmp_path),
        "--source",
        "bridge",
        "--profiles",
        str(profiles),
        "--episode",
        "42",
    ]

    def run(count):
        return subprocess.run(
            [*cmd, "--count", str(count), "--out-dir", str(tmp_path / str(count))],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    for count in (1, 2):
        proc = run(count)
        assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "1/task.jsonl").read_bytes() == (tmp_path / "2/task.jsonl").read_bytes()
    assert not (tmp_path / "1/reference.jsonl").exists()
    assert json.loads((tmp_path / "2/reference.jsonl").read_text())["arms"]["arm"]["gripper"] == 0.42
    assert "episode boundary" in run(3).stderr and not (tmp_path / "3").exists()
    assert (tmp_path / "1/scene.yaml").read_bytes() == (tmp_path / "2/scene.yaml").read_bytes()
    profiles.rename(tmp_path / "unused.json")
    out = tmp_path / "bound"
    subprocess.run(
        [
            sys.executable,
            "-BS",
            "-m",
            "wmllm.real2sim",
            "observe",
            "--scene",
            tmp_path / "2/scene.yaml",
            "--observation",
            tmp_path / "2/observation.json",
            "--out-dir",
            out,
        ],
        cwd=ROOT,
        check=True,
    )
    for name in ("model.json", "task.jsonl"):
        assert json.loads((out / name).read_text()) == json.loads((tmp_path / "2" / name).read_text())
