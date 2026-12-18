"""Calibration contracts using public, synthetic observations only."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from examples.real2sim.console import calibration as cal
from wmllm.api.protocol import compose_arm_step
from wmllm.api.types import ArmState


def camera():
    return SimpleNamespace(
        rgb=np.zeros((180, 180, 3), np.uint8),
        depth_m=np.ones((180, 180)),
        K=np.array([[200.0, 0, 90], [0, 200.0, 90], [0, 0, 1]]),
        T_world_optical=np.eye(4),
    )


ARM = ArmState((0, 0, 1000), (0, 0, 0, 1), 50)


def test_measurements_are_independent_of_geometric_projection():
    before = camera()
    before.rgb[:] = np.random.default_rng(1).integers(
        0, 256, before.rgb.shape, dtype=np.uint8
    )
    after = camera()
    after.rgb[:] = np.roll(before.rgb, (-3, 7), axis=(0, 1))
    moved = replace(ARM, position_mm=(10, 0, 1000))
    feature = cal._reference(before, ARM, front=True)
    data = cal._visual(before, after, feature, ARM, moved, front=True)
    assert data["projection"] == [2, 0] and data["flow"] == [7, -3]
    assert data["changed_pct"] > 90
    after.T_world_optical[0, 3] = 0.01
    wrist = cal._visual(before, after, feature, ARM, moved, front=False)
    assert wrist["projection"] == [-2, 0] and wrist["flow"] == [7, -3]
    # The first view of the next motion is already displaced from the anchor.
    offset = replace(ARM, position_mm=(2, 0, 1000))
    before.rgb = np.roll(before.rgb, (1, 2), axis=(0, 1))
    measured = cal._visual(before, after, feature, offset, moved, front=True)
    assert measured["start_px"] == [2, 1] and measured["flow"] == [5, -4]
    assert cal._reference(before, replace(ARM, position_mm=(0, 0, -1)), True) is None
    assert cal._flow(camera().rgb, feature) is None
    assert cal._reference(camera(), ARM, False) is None


def test_world_rotation_does_not_subtract_euler_angles():
    def pose(yaw):
        q = Rotation.from_euler("xyz", [0, 89, yaw], degrees=True).as_quat()
        return replace(ARM, quaternion_xyzw=tuple(q))

    assert cal._difference(pose(179), pose(-178))[3:6] == pytest.approx([0, 0, 3])


class Worker:
    sides = ("left", "right")
    max_steps = 1000
    hz, max_delta, grip_delta, opening = 1000, 0.001, 0.045, 89

    def __init__(self):
        self.closed = False
        self.cam = camera()
        self.kin = {
            s: SimpleNamespace(q_min=-np.ones(6), q_max=np.ones(6)) for s in self.sides
        }
        self._violations = []

    def reset(self, task):
        self.arms = dict.fromkeys(self.sides, ARM)
        self.obs = SimpleNamespace(
            q_pos=dict.fromkeys(self.sides, np.zeros(6)),
            get_camera=lambda role: self.cam,
            step=0,
        )
        return SimpleNamespace(arms=self.arms)

    def _arm(self, side):
        return self.arms[side]

    def preview(self, batch, **kwargs):
        return 1

    def step(self, batch):
        self.obs.step += 1
        self.on_tick(self, batch, self.obs)
        self.arms = {
            s: compose_arm_step(a, batch.steps[0][s]) for s, a in self.arms.items()
        }
        return SimpleNamespace(
            executed_steps=1, observation=SimpleNamespace(arms=self.arms)
        )

    def close(self):
        self.closed = True


@pytest.fixture
def worker(monkeypatch):
    w = Worker()

    def create(*, high_rate, on_tick):
        assert high_rate
        w.on_tick = on_tick
        return w

    class Monitor:
        contacts = ()

        def __call__(self, *_):
            pass

    monkeypatch.setitem(
        sys.modules, "wmllm.env.inspatio.worker", SimpleNamespace(PiperWorker=create)
    )
    monkeypatch.setitem(
        sys.modules, "wmllm.env.inspatio.trace", SimpleNamespace(ContactTrace=Monitor)
    )
    return w


def test_full_run_needs_no_task_state_and_gates_each_arm_separately(worker):
    events = []
    profile = cal.run(None, lambda n, t, label: events.append((n, t)), lambda: None)
    json.dumps(profile, allow_nan=False)
    assert worker.closed and events[-1] == (30, 30)
    assert profile["quality"] == {"ok": 28, "total": 28, "verified": False}
    assert profile["steps"] == 60
    left = profile["arms"]["left"]
    assert left["check"]["ok"] and left["check"]["error_px"] is None
    assert left["check"]["visual"] == {"front": False, "left_wrist": False}
    assert [(p["axis"], p["delta"]) for p in left["probes"]] == cal.PROBES
    readings = cal.readings(profile, worker.arms)
    assert readings["left_plus"] == readings["right_minus"] == [1] * 7
    assert "[10, -10, 10]mm" in cal.context(profile, worker.arms)
    left["probes"][0]["status"] = "degraded"
    assert cal.readings(profile, worker.arms)["left_plus"][0] is None
    far = {**worker.arms, "left": replace(ARM, position_mm=(11, 0, 1000))}
    values = cal.readings(profile, far)
    assert "left_plus" not in values and "left_minus" not in values
    assert "left_origin" in values and "right_plus" in values
    assert "front" not in cal.context(profile, far)
    left["check"]["ok"] = False
    assert "left_plus" not in cal.readings(profile, worker.arms)


def test_return_drift_aborts_before_another_probe(worker):
    step = worker.step

    def drift(batch):
        result = step(batch)
        if worker.obs.step == 2:
            worker.arms["right"] = replace(ARM, position_mm=(1.1, 0, 1000))
        return result

    worker.step = drift
    with pytest.raises(ValueError, match="回位偏差"):
        cal.run(None, lambda *_: None, lambda: None)
    assert worker.closed and worker.obs.step == 2


def test_holdout_checks_real_flow_and_direction_independently():
    def sample(axis, delta, actual, shift):
        view = {"projection": shift, "flow": shift}
        return {
            "axis": axis,
            "delta": delta,
            "status": "ok",
            "actual": actual,
            "views": {"front": view, "left_wrist": dict(view)},
        }

    rows = [
        sample("x", 10, [10, 0, 0], [10, 0]),
        sample("y", -10, [0, -10, 0], [0, 10]),
        sample("z", 10, [0, 0, 10], [2, -4]),
    ]
    probe = sample("check", [5, -5, 5], [5, -5, 5], [6, 3])
    check = cal._verify(rows, probe, "left")
    assert check["ok"] and check["errors_px"] == {"front": 0.0, "left_wrist": 0.0}
    probe["views"]["front"]["flow"] = [-6, -3]
    check = cal._verify(rows, probe, "left")
    assert check["ok"] and check["visual"] == {"front": False, "left_wrist": True}
    probe["actual"] = [0, 0, 0]
    assert not cal._verify(rows, probe, "left")["ok"]


def test_signature_uses_machine_and_camera_inputs(worker):
    worker.reset(None)
    base = cal.signature(worker)
    assert base == cal.signature(worker)
    worker.cam.K[0, 0] += 1
    assert cal.signature(worker) != base
    worker.cam.K[0, 0] -= 1
    worker.hz = 50
    assert cal.signature(worker) != base


@pytest.mark.parametrize("trigger", ["cancel", "collision", "timeout"])
def test_no_partial_result_and_worker_closed_on_interruption(worker, trigger):
    if trigger == "collision":
        worker._violations.append("self_collision")
    if trigger == "timeout":
        worker.max_steps = 1

    def checkpoint():
        if trigger == "cancel" and getattr(worker, "obs", None) and worker.obs.step:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled|保护|时间"):
        cal.run(None, lambda *_: None, checkpoint)
    assert worker.closed and worker.obs.step == 1
