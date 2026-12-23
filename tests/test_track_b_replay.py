import base64
import io
import json
import sys
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tools.sim.prepare_track_b import main
from wmllm.api.protocol import compose_arm_step
from wmllm.api.types import ArmState, CameraFrame, Observation, StepOutcome
from wmllm.env.robotwin.worker import RoboTwinWorkerBackend
from wmllm.env.rpc.client import SubprocessRpcEnvBackend
from wmllm.eval.benchmarks import manifest
from wmllm.eval.benchmarks.track_b.action_adapter import encode_state, profile_config
from wmllm.eval.benchmarks.track_b.prompting import PublicObservation
from wmllm.eval.benchmarks.track_b.replay import (
    SCHEMA,
    FrozenBundle,
    ReplayMismatch,
    Transition,
    _rebuild,
    _validate_reset,
    digest,
    evaluate_reach,
    inventory,
    physical_record,
    restore_verified,
    state_digest,
    strict_json,
)

LIMITS = {"position_mm": 5, "rotation_deg": 5, "opening": 0.05}
NAMES = profile_config("piper")["cameras"]


def png(x):
    buf = io.BytesIO()
    Image.new("RGB", (9, 7), (100 + int(x), 42, 16)).save(buf, "PNG")
    return buf.getvalue()


def step(x=4):
    return {"left": [f"move x {x:+.1f}"] if x else ["wait"], "right": ["wait"]}


def measurement(x):
    frames = tuple(
        CameraFrame(k, image_base64=base64.b64encode(png(x)).decode(), mime_type="image/png")
        for k in NAMES
    )
    arms = {
        s: ArmState((float(x) if s == "left" else 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 42.0)
        for s in ("left", "right")
    }
    return Observation(0, frames, arms)


def physical(x, hidden=0):
    return physical_record(x=float(x), drive=hidden, budget=300)


def target(x):
    return {
        "state": encode_state(measurement(x), "piper"),
        "step": step(x / 10),
        "digest": physical(x)["state_hash"],
        "facts": None,
    }


def transition(x=40):
    before = PublicObservation(
        "piper", dict.fromkeys(NAMES, png(0)), encode_state(measurement(0), "piper")
    )
    alt = dict(target(-40), images=dict.fromkeys(NAMES, "images/alt.png"))
    snap = {
        "schema_version": SCHEMA,
        "version": "v1",
        "transition_id": "s0",
        "reset": {"task_id": "pick", "seed": 2, "layout_index": 0},
        "prefix": [],
        "before_digest": physical(0)["state_hash"],
        "reference": target(x),
        "alternative": alt,
        "outcomes": [],
    }
    return Transition(
        "s0",
        "t0",
        "secret instruction",
        before,
        dict.fromkeys(NAMES, png(x)),
        snap,
        LIMITS,
        "v1",
        dict.fromkeys(NAMES, png(-40)),
    )


class CPUWorker:
    """Use real worker composition with deterministic images and an independent hidden state."""

    def __init__(self, fault=None):
        self.x = self.calls = self.restores = 0
        self.fault = fault

    def restore(self, key, *, drop):
        assert key == "k" and drop is False
        self.restores += 1
        if self.fault == "restore":
            raise KeyError(key)
        self.x = 0

    def raw_observation(self):
        obs = measurement(self.x)
        if self.fault == "image":
            return replace(obs, frames=measurement(1).frames)
        if self.fault == "measurement":
            return replace(obs, arms=measurement(1).arms)
        return obs

    def physical_state(self):
        return physical(
            self.x,
            int(self.fault == "hidden" or self.fault == "late" and self.restores > 1),
        )

    def step(self, batch):
        self.calls += 1
        arm = compose_arm_step(measurement(self.x).arms["left"], batch.steps[0]["left"])
        self.x = arm.position_mm[0] + (1 if self.fault == "reference" else 0)
        return StepOutcome(self.raw_observation(), 1)


@pytest.mark.parametrize(
    ("fault", "reason", "steps"),
    [
        ("hidden", "restore_state_mismatch", 0),
        ("late", "restore_state_mismatch", 1),
        ("reference", "reference_replay_mismatch", 1),
        ("image", "restore_image_mismatch", 0),
        ("measurement", "restore_measurement_mismatch", 0),
        ("restore", "restore_failed", 0),
    ],
)
def test_quarantine(fault, reason, steps):
    env = CPUWorker(fault)
    with pytest.raises(ReplayMismatch, match=reason):
        restore_verified(env, transition(), snapshot_id="k")
    assert env.calls == steps


def test_restore_rechecks_snapshot_and_start():
    env, case = CPUWorker(), transition()
    replay = restore_verified(env, case, snapshot_id="k")
    assert env.x == 0 and env.calls == 1
    env.fault = "hidden"
    with pytest.raises(ReplayMismatch, match="restore_state"):
        replay.restore()
    case.judge["version"] = "v2"
    with pytest.raises(ReplayMismatch, match="version"):
        restore_verified(env, case, snapshot_id="k")


def test_canonical_hash_and_thresholds():
    one = {
        "objects": [
            {"name": "a", "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]},
            {"name": "b"},
        ]
    }
    two = {
        "objects": [
            {"name": "b"},
            {"name": "a", "quaternion_wxyz": [-1.0, 0.0, 0.0, 0.0]},
        ]
    }
    assert state_digest(one) == state_digest(two)
    assert state_digest(one) != state_digest(dict(one, clock=0.01))
    a, b = target(40)["state"], target(45)["state"]
    b["left"]["rpy_deg"][2] = 5
    b["right"]["measured_opening"] += 0.05
    assert evaluate_reach(a, b, LIMITS)
    assert not evaluate_reach(a, b, dict(LIMITS, position_mm=4))
    assert not evaluate_reach(a, b, LIMITS, ({"stage_goal_met": False}, {"stage_goal_met": True}))


def test_rpc_backward_compatibility_and_raw_pixels():
    worker = object.__new__(RoboTwinWorkerBackend)
    worker._elapsed_s = 0
    joint = SimpleNamespace(get_limits=lambda: [[0, 0.044]])
    entity = SimpleNamespace(get_active_joints=lambda: [joint], get_qpos=lambda: [0.022])
    robot = SimpleNamespace()
    for side in ("left", "right"):
        setattr(robot, side + "_entity", entity)
        setattr(robot, side + "_arm_joints", [])
        setattr(robot, side + "_gripper", [[joint]])
    raw = {
        "observation": {
            k: {"rgb": np.full((7, 9, 3), i, np.uint8)}
            for i, k in enumerate(("head_camera", "left_camera", "right_camera"))
        },
        "endpose": {key: [0, 0, 0, 1, 0, 0, 0] for key in ("left_endpose", "right_endpose")},
    }
    worker._task_env = SimpleNamespace(get_obs=lambda: raw, robot=robot, take_action_cnt=0)
    client = SubprocessRpcEnvBackend([sys.executable])
    calls = []

    def dispatch(method, params):
        calls.append((method, params))
        return worker.rpc_raw_observation() if method == "raw_observation" else {}

    client._call = dispatch
    client.restore("k")
    client.restore("k", drop=False)
    assert calls == [
        ("restore", {"snapshot_id": "k"}),
        ("restore", {"snapshot_id": "k", "drop": False}),
    ]
    obs = client.raw_observation()
    assert encode_state(obs, "robotwin")["right"]["measured_opening"] == 0.5
    assert [f.camera for f in obs.frames] == ["overview", "left_wrist", "right_wrist"]
    for i, frame in enumerate(obs.frames):
        with Image.open(io.BytesIO(base64.b64decode(frame.image_base64))) as img:
            assert np.all(np.array(img) == i)


def _rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def captures(root, *, shortcut=False):
    # All quotas exercised using tiny in-memory sensor fixtures.
    (root / "images").mkdir(parents=True)
    (root / "snapshots").mkdir()
    for j in (0, 40):
        (root / f"images/{j}.png").write_bytes(png(j))
    tracks, transitions, pairs = [], [], []
    case = transition()
    tasks = manifest.expand("sampled50")
    for i in range(100):
        profile = "piper" if i < 50 else "robotwin"
        if profile == "piper":
            product = f"obj_{i // 10:06d}"
            side = "left" if i % 10 < 5 else "right"
            reset = {
                "task_id": f"{product}-{side}-{i}",
                "seed": i,
                "layout_index": i,
                "cell_key": f"cell-{i}",
            }
            if i % 2:
                reset.update(product=product, side=side)
        else:
            reset = {"task_id": tasks[i - 50]["task"], "seed": 1000000 + i, "layout_index": 0}
        cameras = profile_config(profile)["cameras"]
        tracks.append({"id": f"t{i}", "task": "pick", "profile": profile})
        for j in range(4):
            key = f"s{4 * i + j}"
            snap = deepcopy(case.judge)
            snap.update(transition_id=key, before_digest=digest(key.encode()), alternative=None)
            snap["reset"] = reset
            transitions.append(
                {
                    "id": key,
                    "trajectory_id": f"t{i}",
                    "judge_ref": key,
                    "before_images": dict.fromkeys(cameras, "images/0.png"),
                    "after_images": dict.fromkeys(cameras, "images/40.png"),
                    "before_state": case.before.state,
                }
            )
            if not j:
                pairs.append(
                    {
                        "id": f"p{i}",
                        "transition_id": key,
                        "kind": "grasp_timing" if i % 50 < 25 else "release_position",
                        "candidates": [[step()], [step(-4)]],
                    }
                )
                snap["outcomes"] = [
                    {
                        "physical_facts": {"stage_goal_met": shortcut or (i + k) % 2 == 0},
                        "events": {},
                    }
                    for k in range(2)
                ]
            (root / f"snapshots/{key}.json").write_text(json.dumps(snap))
    for name, data in zip(
        ("trajectory", "transitions", "branches"),
        (tracks, transitions, pairs),
    ):
        _rows(root / f"{name}.jsonl", data)


def cli(root, stage="b1", *options):
    main(["--output-root", str(root), "--version", "v1", "--stage", stage, *options])


def test_freeze_and_separation(tmp_path):
    captures(tmp_path / "sources/v1")
    cli(tmp_path)
    cli(tmp_path, "freeze")
    root = tmp_path / "v1"
    package = FrozenBundle(root)
    assert len(package.trajectories) == 100 and len(package.transitions) == 400
    assert len(package.postgrasp) == 88
    assert not {"reference", "seed", "after_state"} & package.transitions["s0"].keys()
    assert package.case("s0").reference["step"] == step()
    assert len(list(package.pairs_for_eval())) == 100
    with pytest.raises(SystemExit):
        cli(tmp_path, "freeze")
    env = CPUWorker()
    case = package.case("s0")
    case.reference["step"] = step(4.3)
    with pytest.raises(ReplayMismatch, match="evidence"):
        restore_verified(env, case, snapshot_id="k")
    case = package.case("s0")
    (root / "snapshots/s0.json").write_text("{}")
    with pytest.raises(ReplayMismatch, match="evidence"):
        restore_verified(env, case, snapshot_id="k")
    assert env.calls == env.restores == 0
    with pytest.raises(ValueError, match="hash"):
        package.judge("s0")
    with pytest.raises(ValueError, match="hash"):
        FrozenBundle(root)


def test_staging_rejects_forgery_even_with_new_hashes(tmp_path):
    captures(tmp_path / "sources/v1")
    cli(tmp_path)
    root = tmp_path / "staging/v1"
    path = root / "transitions.jsonl"
    original = [json.loads(s) for s in path.read_text().splitlines()]
    manifest = json.loads((root / "manifest.json").read_text())
    for bad in (
        {"id": "s1"},
        {"answer": 0},
        {"judge_ref": "absent"},
        {"judge_ref": "../x"},
        {"judge_ref": "/tmp/x"},
        {"after_images": dict(original[0]["after_images"], front="images/../0.png")},
    ):
        _rows(path, [dict(original[0], **bad), *original[1:]])
        manifest["files"] = inventory(root)
        (root / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(ValueError):
            FrozenBundle(root, staged=True)
    _rows(path, original)
    image = root / "images/0.png"
    image.write_bytes(png(3))
    with pytest.raises(ValueError, match="hash"):
        FrozenBundle(root, staged=True)
    (root / "images/link.png").symlink_to(image)
    with pytest.raises(ValueError, match="symlink"):
        inventory(root)
    for data in ("NaN", "1e999", '{"x":1,"x":2}'):
        with pytest.raises(ValueError):
            strict_json(data)


def test_dry_run_no_writes_and_fail_closed(tmp_path, capsys):
    modules = set(sys.modules)
    cli(tmp_path, "b1", "--dry-run")
    assert not list(tmp_path.iterdir())
    assert not (set(sys.modules) - modules) & {"sapien", "mujoco", "torch"}
    assert json.loads(capsys.readouterr().out)["quotas"] == {
        "trajectory": 100,
        "transitions": 400,
        "branches": 100,
    }
    (tmp_path / "staging/v1").mkdir(parents=True)
    (tmp_path / "staging/v1/manifest.json").write_text("{}")
    with pytest.raises(SystemExit):
        cli(tmp_path, "freeze")
    assert not (tmp_path / "v1").exists()


def test_shortcut_blocks_publication(tmp_path):
    captures(tmp_path / "sources/v1", shortcut=True)
    with pytest.raises(SystemExit):
        cli(tmp_path)
    assert not (tmp_path / "staging/v1").exists()


def test_piper_repeated_restore_without_backend_import(monkeypatch):
    import runpy
    from unittest.mock import Mock

    for name in (
        "r2s2r.code_policy.evaluate",
        "r2s2r.policies.code_policy.classical",
        "r2s2r.policies.code_policy.interfaces",
        "wmllm.env.inspatio.physics",
    ):
        monkeypatch.setitem(sys.modules, name, Mock())
    worker = runpy.run_module("wmllm.env.inspatio.worker")["PiperWorker"]()

    class FakeData(SimpleNamespace):
        def __copy__(self):
            return deepcopy(self)

    data = FakeData(
        qpos=np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] * 2),
        qvel=np.zeros(12),
        time=0.25,
        act=np.ones(2),
        ctrl=np.ones(4),
        qacc_warmstart=np.zeros(12),
    )
    bundle = SimpleNamespace(
        data=data, model=SimpleNamespace(geom_friction=np.ones((3, 3))), item_qadr=0, bin_qadr=7
    )
    worker.env = SimpleNamespace(
        _bundle=bundle,
        _lift_run=1,
        _step_idx=3,
        _violations=[],
        _rng=np.random.default_rng(17),
        _make_obs=lambda: measurement(0),
        _fidelity=SimpleNamespace(_grip_state={"left": 0.07}),
    )
    worker.obs = measurement(0)
    worker.skill_mode, worker.judge, worker.max_steps = False, "test", 42
    worker.command = {"left": np.ones(6)}
    before = worker.rpc_physical_state()
    key = worker.rpc_snapshot()["snapshot_id"]
    for drop in (False, False, True):
        for field in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart"):
            getattr(bundle.data, field)[0] += 1
        bundle.data.time += 0.1
        bundle.model.geom_friction[0, 0] = 0.1
        worker.command["left"][0] += 1
        worker.env._fidelity._grip_state["left"] = 0.01
        worker.env._lift_run += 1
        worker.env._violations.append("test")
        worker.env._step_idx += 1
        assert worker.rpc_physical_state()["state_hash"] != before["state_hash"]
        worker.rpc_restore(key, drop=drop)
        assert worker.rpc_physical_state() == before
    with pytest.raises(KeyError):
        worker.rpc_restore(key)


def test_robotwin_snapshot_restores_task_and_drives():
    worker = object.__new__(RoboTwinWorkerBackend)
    worker._snapshots, worker._snap_seq, worker._elapsed_s = {}, 0, 0.5
    worker._interactive, worker._eval_success = True, False
    worker._extract_observation = lambda: None
    drive, speed = np.array([0.02]), np.array([0.0])
    joint = SimpleNamespace(
        get_drive_target=lambda: drive,
        get_drive_velocity_target=lambda: speed,
        set_drive_target=lambda value: np.copyto(drive, value),
        set_drive_velocity_target=lambda value: np.copyto(speed, value),
    )
    entity = SimpleNamespace(
        get_active_joints=lambda: [joint], get_qpos=lambda: [0.01], get_qvel=lambda: [0.0]
    )
    robot = SimpleNamespace()
    for side in ("left", "right"):
        setattr(robot, side + "_entity", entity)
        setattr(robot, side + "_arm_joints", [])
        setattr(robot, side + "_gripper", [[joint]])
        setattr(robot, "get_" + side + "_gripper_val", lambda: 0.5)
    physx = SimpleNamespace(pack=lambda: b"blob", unpack=lambda _: None)
    scene = SimpleNamespace(physx_system=physx, get_all_actors=list, get_all_articulations=list)
    task = SimpleNamespace(
        robot=robot,
        scene=scene,
        take_action_cnt=5,
        step_lim=100,
        stage_success_tag=False,
        counters={"held": [1, 2]},
    )
    worker._task_env = task
    original = worker.rpc_physical_state()
    key = worker.rpc_snapshot()["snapshot_id"]
    for drop in (False, False, True):
        task.stage_success_tag = True
        task.counters["held"].append(3)
        task.take_action_cnt += 1
        worker._elapsed_s += 0.5
        drive[0] += 1
        speed[0] += 1
        worker.rpc_restore(key, drop=drop)
        assert worker.rpc_physical_state() == original
    with pytest.raises(KeyError):
        worker.rpc_restore(key)


def test_distribution_rejects_rehashed_captures(tmp_path):
    captures(tmp_path / "sources/v1")
    cli(tmp_path)
    root = tmp_path / "staging/v1"
    meta = root / "manifest.json"
    original = json.loads(meta.read_bytes())
    tasks = manifest.expand("sampled50")

    def rejected(reason):
        meta.write_text(json.dumps(dict(original, files=inventory(root))))
        with pytest.raises(ValueError, match=reason):
            FrozenBundle(root, staged=True).audit()

    for index, fields, reason in (
        (50, {"task_id": tasks[1]["task"]}, "RoboTwin task coverage"),
        (50, {"seed": tasks[0]["seed"]}, "overlaps full500"),
        (0, {"cell_key": "cell-1"}, "duplicate PiPER spatial cell"),
        (0, {"task_id": "obj_000000-right-0"}, "product/side balance"),
        (0, {"task_id": "unknown"}, "missing or inconsistent"),
    ):
        snapshots = [root / f"snapshots/s{index * 4 + j}.json" for j in range(4)]
        saved = {path: path.read_bytes() for path in snapshots}
        for path, data in saved.items():
            obj = json.loads(data)
            obj["reset"].update(fields)
            path.write_text(json.dumps(obj))
        rejected(reason)
        for path, data in saved.items():
            path.write_bytes(data)
    # Preserve both marginal quotas while breaking the joint distribution.
    branches = root / "branches.jsonl"
    rows = [json.loads(line) for line in branches.read_text().splitlines()]
    rows[0]["kind"], rows[-1]["kind"] = rows[-1]["kind"], rows[0]["kind"]
    _rows(branches, rows)
    rejected("intervention quota")


def test_registered_batch_rebuild_and_robotwin_config(tmp_path, monkeypatch):
    from wmllm.env.inspatio import case_tasks, layouts, scene_config

    data = {
        "cases": [
            {
                "case_id": "obj_000022-left-1",
                "side": "left",
                "seed": 33,
                "regime": "normal",
                "partition": "test",
            },
            {
                "case_id": "obj_000023-right-2",
                "side": "right",
                "seed": 44,
                "regime": "shift",
                "partition": "test",
            },
        ]
    }
    batch = layouts.digest(data)
    monkeypatch.setattr(layouts, "runtime", lambda: tmp_path)
    path = layouts.batch_path(batch)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(data))
    case = transition()
    reset = {
        "task_id": "obj_000023-right-2",
        "seed": 44,
        "layout_index": 1,
        "batch_sha256": batch,
        "scene_ref": "piper_retail",
        "product": "obj_000023",
        "side": "right",
        "cell_key": "-20,30",
    }
    case.judge["reset"] = reset
    _validate_reset(reset, "piper")
    observed = []
    env = SimpleNamespace(reset=observed.append, snapshot=lambda: "k")
    expected = case_tasks(scene_config(), data["cases"], views=NAMES, batch=batch)[1]
    for scene in ("piper_retail", None):
        if not scene:
            reset.pop("scene_ref")
        assert _rebuild(env, case) == "k" and observed[-1] == expected
    for change in ({"seed": 45}, {"layout_index": 0}, {"task_id": "other"}):
        case.judge["reset"] = dict(reset, **change)
        with pytest.raises(ReplayMismatch, match="restore_version_mismatch"):
            _rebuild(env, case)
    case.judge["reset"] = reset
    data["cases"][0]["seed"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ReplayMismatch, match="restore_version_mismatch"):
        _rebuild(env, case)
    assert len(observed) == 2
    with pytest.raises(ValueError):
        _validate_reset(reset, "robotwin")
    for change in (
        {"seed": True},
        {"batch_sha256": "bad"},
        {"scene_ref": "../x"},
        {"product": ""},
        {"side": "both"},
        {"cell_key": "../a"},
        {"extra": 1},
    ):
        with pytest.raises(ValueError):
            _validate_reset(dict(reset, **change), "piper")
    case.judge["reset"] = {"task_id": "lift_pot", "seed": 8, "layout_index": 0}
    images = dict.fromkeys(profile_config("robotwin")["cameras"], png(0))
    robot = replace(case, before=replace(case.before, profile="robotwin", images=images))
    assert _rebuild(env, robot) == "k"
    assert observed[-1].init_kwargs == {"interactive": True, "task_config": "demo_randomized"}
