"""Robot identity, source dimensions and cross-profile reset contracts."""

import json
import math
import os
import subprocess
import sys
from unittest.mock import patch

import pytest

from tools.sim.sample_real2sim import PROFILES, ROOT, decode, read_window, sample
from wmllm.api.types import ActionChunk, ActionSpace
from wmllm.env import create_env
from wmllm.env.kinematics import KinematicWorker, bind, digest, make_model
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


def test_custom_pose_units_and_dimensions():
    robot = {"arms": {"tool": {}}, "gripper": "closed_fraction"}
    for fps in (True, 0, -1, float("nan"), "5"):
        with pytest.raises(ValueError, match="fps"):
            make_model("local", robot, fps)
    model = make_model("local", robot, 5)
    source = {"order": ["tool"], "layout": "xyz_xyzw", "fields": [["pose", 7], ["grip", 1]]}
    row = {"pose": [0.2, 0, 0, 0, 0, 0, -0.9999], "grip": 0.25}
    arms = decode(row, source, robot)
    worker = KinematicWorker()
    obs = worker.reset(bind(model, {"profile_id": "local", "id": "a", "arms": arms}))
    assert obs.arms["tool"].quaternion_xyzw == (0, 0, 0, -1)
    assert obs.arms["tool"].carriage_mm is None
    assert obs.extra["gripper"] == {"tool": 0.25}
    with pytest.raises(ValueError, match="closed fraction"):
        worker.step(ActionChunk.from_arm_targets([decode(dict(row, grip=1.1), source, robot)]))
    with pytest.raises(ValueError, match="gripper"):
        decode(row, dict(source, indices=list(range(7))), robot)
    with pytest.raises(ValueError, match="indices"):
        decode(row, dict(source, indices=[0] * 8), robot)


def test_bind_and_reused_worker_reject_stale_versions_and_nonfinite_json():
    model = make_model("local", ROBOTS["widowx_bridge"], 5)
    state = decode({"observation.state": [0.0] * 7}, SOURCES["bridge"], model["robot"])
    obs = {"profile_id": "local", "id": "start", "arms": state}
    with pytest.raises(ValueError, match="version"):
        bind(dict(model, fps=6), obs)
    task = bind(model, obs)
    worker = KinematicWorker()
    worker.reset(task)
    task.metadata["model_version"] = "stale"
    with pytest.raises(ValueError, match="bound model"):
        worker.reset(task)
    with pytest.raises(ValueError):
        digest(json.loads('{"state": [NaN]}'))


def test_reference_arm_is_explicit_and_outside_reset(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text('{"fps":10}')
    source = {
        "robot": "pair",
        "fields": [["poses", 12]],
        "layout": "xyz_rpy",
        "order": ["base", "probe"],
        "reference": "tip",
        "reference_arm": "probe",
    }
    profiles = {"sources": {"local": source}, "robots": {"pair": {"arms": {"base": {}, "probe": {}}}}}
    tip = [0.25, 0, 0, 0, 0, 0]
    row = {"frame_index": 0, "timestamp": 1.0, "poses": [0] * 6 + tip, "tip": tip}
    with patch("tools.sim.sample_real2sim.read_window", return_value=[row]), patch(
        "tools.sim.sample_real2sim.create_env", return_value=KinematicWorker()
    ):
        sample("local", profiles, tmp_path, 0, 0, 1, tmp_path / "probe")
        check = json.loads((tmp_path / "probe/check.json").read_text())
        assert check["recorded_tip_arm"] == "probe" and check["recorded_tip_field"] == "tip"
        assert check["recorded_tip_max_mm"] == 0
        del source["reference_arm"]
        sample("local", profiles, tmp_path, 0, 0, 1, tmp_path / "base")
        check = json.loads((tmp_path / "base/check.json").read_text())
        assert check["recorded_tip_arm"] == "base" and check["recorded_tip_max_mm"] == 250
        assert (tmp_path / "probe/task.jsonl").read_bytes() == (tmp_path / "base/task.jsonl").read_bytes()
        source["reference_arm"] = "missing"
        with pytest.raises(ValueError, match="reference_arm"):
            sample("local", profiles, tmp_path, 0, 0, 1, tmp_path / "missing")


@pytest.mark.parametrize(
    "frames,times",
    [([0, 2], [1, 2]), ([1, 1], [1, 2]), ([1, 2], [1, 1]), ([1, 2], [1, None]), ([1, 2], [1, float("nan")])],
)
def test_reject_invalid_frame_or_time(tmp_path, frames, times):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    data = tmp_path / "data/chunk-000"
    meta = tmp_path / "meta/episodes"
    data.mkdir(parents=True)
    meta.mkdir(parents=True)
    index = {
        "episode_index": [8],
        "dataset_from_index": [90],
        "dataset_to_index": [93],
        "data/chunk_index": [0],
        "data/file_index": [0],
    }
    rows = {
        "episode_index": [8, 8],
        "frame_index": frames,
        "timestamp": times,
        "observation.state": [[0] * 7] * 2,
    }
    pq.write_table(pa.table(index), meta / "index.parquet")
    pq.write_table(pa.table(rows), data / "file-000.parquet")
    with pytest.raises(ValueError, match="state window"):
        read_window(tmp_path, SOURCES["bridge"], 8, 1, 2)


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
        env.reset(task)  # Same profile on the next reset. Revalidate even with a warm FK cache.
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
    root = tmp_path / "custom/local"
    data = root / "parts"
    meta = root / "meta/episodes"
    data.mkdir(parents=True)
    meta.mkdir(parents=True)
    info = {"fps": 5, "chunks_size": 8, "data_path": "parts/{chunk_index}-{file_index}.parquet"}
    (meta.parent / "info.json").write_text(json.dumps(info))
    pq.write_table(
        pa.table(
            {
                "episode_index": [42],
                "dataset_from_index": [125],
                "dataset_to_index": [128],
                "data/chunk_index": [3],
                "data/file_index": [7],
            }
        ),
        meta / "index.parquet",
    )
    rows = {
        "episode_index": [42, 42, 42],
        "frame_index": [0, 1, 2],
        "timestamp": [2.8, 3.0, 3.27],
        "observation.state": [[0.0] * 7, [0.2, 0, 0, 0, 0, 0, 1.04], [0.3, 0, 0, 0, 0, 0, 0.42]],
        "tip": [[0.0] * 6, [0.2, 0, 0, 0, 0, math.tau], [0.303, 0.004, 0, 0, 0, math.pi / 2]],
    }
    pq.write_table(pa.table(rows).slice(0, 2), data / "3-7.parquet")
    pq.write_table(pa.table(rows).slice(2), data / "4-0.parquet")
    # The exported scene must still work when the original custom registry disappears.
    profiles = tmp_path / "custom.json"
    source = dict(SOURCES["bridge"], robot="local_arm", dataset="custom", subset="other", reference="tip")
    custom = {
        "sources": {"local": source},
        "robots": {"local_arm": ROBOTS["widowx_bridge"]},
    }
    profiles.write_text(json.dumps(custom))
    cmd = [
        sys.executable,
        "-BS",
        "-m",
        "wmllm.real2sim",
        "sample",
        "--source",
        "local",
        "--episode",
        "42",
        "--frame",
        "1",
    ]

    def run(count, name=None):
        opts = ["--subset", "local", "--trace"]
        if count == 1:
            opts = ["--root", str(root), "--profiles", str(profiles)]
        return subprocess.run(
            [*cmd, *opts, "--count", str(count), "--out-dir", str(tmp_path / (name or str(count)))],
            cwd=ROOT,
            env={**os.environ, "DATA_DIR": str(tmp_path), "WM_REAL2SIM_PROFILES": str(profiles)},
            capture_output=True,
            text=True,
            check=False,
        )

    for count in (1, 2):
        proc = run(count)
        assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "1/task.jsonl").read_bytes() == (tmp_path / "2/task.jsonl").read_bytes()
    assert not (tmp_path / "1/reference.jsonl").exists()
    assert not (tmp_path / "1/trace.json").exists()
    track = json.loads((tmp_path / "2/trace.json").read_text())
    assert [(r["frame"], r["time"], r["gripper"]["arm"]) for r in track] == [(1, 3.0, 1.04), (2, 3.27, 0.42)]
    check = json.loads((tmp_path / "2/check.json").read_text())
    assert check["initial"] == track[0]["arms"]
    assert check["recorded_tip_max_mm"] == pytest.approx(5)
    assert check["recorded_tip_max_deg"] == pytest.approx(90)
    assert json.loads((tmp_path / "1/check.json").read_text())["recorded_tip_max_deg"] == pytest.approx(0)
    assert json.loads((tmp_path / "2/reference.jsonl").read_text())["arms"]["arm"]["gripper"] == 0.42
    assert "episode boundary" in run(3).stderr and not (tmp_path / "3").exists()
    assert (tmp_path / "1/scene.yaml").read_bytes() == (tmp_path / "2/scene.yaml").read_bytes()
    rows["tip"][2][-1] = float("nan")
    pq.write_table(pa.table(rows).slice(2), data / "4-0.parquet")
    err = run(2, "bad")
    assert err.returncode != 0 and "finite numbers for tip at frame 2" in err.stderr
    assert "Traceback" not in err.stderr and not (tmp_path / "bad").exists()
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
