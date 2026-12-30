"""Exercise the LIBERO adapter on CPU without a renderer or a model server."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wmllm.eval.benchmarks import libero_delta as delta
from wmllm.eval.benchmarks import models, results, worker
from wmllm.eval.benchmarks.adapters import libero
from wmllm.eval.benchmarks.model_protocol import policy_fingerprint
from wmllm.eval.benchmarks.service import BenchmarkService
from wmllm.eval.benchmarks.types import BenchmarkError, RunRequest, WorkUnit
from wmllm.protocols.action_primitives import parse_step
from wmllm.protocols.eef_delta import parse_delta_reply

DELTA_PROTOCOLS = ("eef_delta_cm_rad_v1", "eef_delta_cm_rad_v2", "eef_delta_cm_rad_v3")


def _proprio(x=0.0, rpy=(0, 0, 0), width=4.0):
    quat = Rotation.from_euler("xyz", rpy).as_quat()
    return [x, 0.2, -0.1, *quat, width / 200, -width / 200]


def _target(proprio, **parts):
    change = parse_delta_reply(json.dumps(parts), view="control", arms=("arm",))
    return delta.Target.from_delta(delta.measurement(proprio), change)


def test_measured_pose_and_world_rotation():
    rpy = np.array([0.6, -0.3, 3.1])
    first = _proprio(0.125, rpy, 4.5)
    state = delta.measurement(first)
    assert state["arm"] == pytest.approx(
        {"x": 12.5, "y": 20, "z": -10, "roll": 0.6, "pitch": -0.3, "yaw": 3.1}
    )
    assert state["gripper"] == {"width": 4.5}
    goal = _target(first, arm={"x": 2.5, "roll": 0.1, "pitch": -0.2, "yaw": 0.3})
    action = goal.action(first, 4.5)
    assert action[:3] == pytest.approx([0.5, 0, 0])
    assert action[-1] == 0
    # Rotation applied by robosuite to the site, whose frame is fixed in the hand.
    offset = Rotation.from_euler("z", -np.pi / 2)
    relative = Rotation.from_rotvec(np.array(action[3:6]) * 0.5)
    after = relative * Rotation.from_euler("xyz", rpy) * offset
    expected = Rotation.from_euler("xyz", rpy + [0.1, -0.2, 0.3]) * offset
    assert after.as_matrix() == pytest.approx(expected.as_matrix())
    assert goal.action(_proprio(0.15, rpy + [0.1, -0.2, 0.3]), 4.5) is None


@pytest.mark.parametrize("origin", [[-66, 0, 91.2], [-60, 0, 0], [-51, 0, 42], [-75, 0, 91.2]])
def test_measured_root_and_translation_invariance(scene, origin):
    assert libero._base_pose(scene) is None
    pos = np.array(origin) / 100
    mat = np.eye(3).ravel()
    scene.robots = [SimpleNamespace(robot_model=SimpleNamespace(root_body="panda_mount"))]
    scene.sim = SimpleNamespace(data=SimpleNamespace(
        get_body_xpos={"panda_mount": pos}.__getitem__, get_body_xmat={"panda_mount": mat}.__getitem__,
    ))
    base = libero._base_pose(scene)
    pos[:] = mat[:] = np.nan  # Simulator buffers may change on the next step.
    assert base.origin_cm == pytest.approx(origin)
    assert base.rotation == pytest.approx(np.eye(3))
    proprio = _proprio(rpy=[0.6, -0.3, 3.1])
    proprio[:3] = (np.array(origin) + [45, 0, 26]) / 100
    state = delta.measurement(proprio, base)
    assert list(state["arm"].values()) == pytest.approx([45, 0, 26, 0.6, -0.3, 3.1])
    change = parse_delta_reply('{"arm":{"x":2,"yaw":0.2}}', view="control", arms=("arm",))
    target = delta.Target.from_delta(state, change, base)
    original = delta.Target.from_delta(delta.measurement(proprio), change)
    assert target.action(proprio, 4) == pytest.approx(original.action(proprio, 4), abs=1e-12)


@pytest.mark.parametrize("mount", [[0, 0, np.pi / 2], [0.8, -0.6, 1.2]])
def test_rotated_base_roundtrip_and_world_osc(mount):
    rotation = Rotation.from_euler("xyz", mount)
    base = delta.BasePose([-51, 0, 42], rotation.as_matrix())
    position = base.origin_cm + rotation.apply([45, 3, 26])
    rpy = np.array([2.8, 0.3, -3.1])
    hand = rotation * Rotation.from_euler("xyz", rpy)
    proprio = [*(position / 100), *hand.as_quat(), 0.03, -0.03]
    state = delta.measurement(proprio, base)
    assert list(state["arm"].values()) == pytest.approx([45, 3, 26, *rpy])
    assert state["gripper"]["width"] == pytest.approx(6)
    change = parse_delta_reply('{"arm":{"x":2,"roll":0.1,"yaw":-0.2}}', view="control", arms=("arm",))
    target = delta.Target.from_delta(state, change, base)
    expected = rotation * Rotation.from_euler("xyz", rpy + [0.1, 0, -0.2])
    action = target.action(proprio, 6)
    assert target.position == pytest.approx(position + rotation.apply([2, 0, 0]))
    assert action[:3] == pytest.approx(rotation.apply([0.4, 0, 0]))
    if mount[0] == 0:
        assert action[:3] == pytest.approx([0, 0.4, 0])
    relative = Rotation.from_rotvec(np.array(action[3:6]) * 0.5)
    assert (relative * hand).as_matrix() == pytest.approx(expected.as_matrix())
    final = [*(target.position / 100), *expected.as_quat(), 0.03, -0.03]
    assert target.action(final, 6) is None and target.reached


@pytest.mark.parametrize("mounted", [False, True])
@pytest.mark.parametrize("move,turn", [
    ([1, -2, 0.5], [0, 0, 0]),
    ([0, 0, 0], [0.1, -0.12, 0.15]),
    ([1, -2, 0.5], [0.1, -0.12, 0.15]),
])
def test_flange_roundtrip_and_site_compensation(mounted, move, turn):
    mount = Rotation.from_euler("xyz", [0.8, -0.6, 1.2]) if mounted else Rotation.identity()
    origin = np.array([-51, 7, 42]) if mounted else np.zeros(3)
    base = delta.BasePose(origin, mount.as_matrix()) if mounted else None
    xyz = np.array([45, 3, 26])
    rpy = np.array([2.8, 0.3, -0.4])
    hand = mount * Rotation.from_euler("xyz", rpy)
    flange = origin + mount.apply(xyz)
    site = flange + hand.apply([0, 0, 9.65])
    proprio = [*(site / 100), *hand.as_quat(), 0.03, -0.03]
    state = delta.measurement(proprio, base, flange=True)
    assert list(state["arm"].values()) == pytest.approx([*xyz, *rpy], abs=1e-12)
    change = {"arm": dict(zip(state["arm"], move + turn)), "gripper": {"width": 0}}
    target = delta.Target.from_delta(state, change, base, flange=True)
    expected = mount * Rotation.from_euler("xyz", rpy + turn)
    final_site = flange + mount.apply(move) + expected.apply([0, 0, 9.65])
    assert target.orientation.as_matrix() == pytest.approx(expected.as_matrix(), abs=1e-12)
    assert target.position == pytest.approx(final_site, abs=1e-12)
    action = target.action(proprio, 6)
    assert action[:3] == pytest.approx((final_site - site) / 5, abs=1e-12)
    assert action[3:6] == pytest.approx((expected * hand.inv()).as_rotvec() / 0.5, abs=1e-12)
    if not any(move):
        assert np.linalg.norm(target.position - site) > 1
        assert target.position - target.orientation.apply([0, 0, 9.65]) == pytest.approx(flange, abs=1e-12)
    final = [*(final_site / 100), *expected.as_quat(), 0.03, -0.03]
    measured = delta.measurement(final, base, flange=True)
    assert list(measured["arm"].values()) == pytest.approx([*(xyz + move), *(rpy + turn)], abs=1e-12)
    assert target.action(final, 6) is None and target.reached


@pytest.mark.parametrize("origin,rotation", [
    ([0, 1], np.eye(3)), ([0, np.inf, 0], np.eye(3)), (np.zeros(3), np.eye(3).ravel()),
    (np.zeros(3), np.full((3, 3), np.nan)), (np.zeros(3), np.diag([-1, 1, 1])),
    (np.zeros(3), np.diag([0.5, 2, 1])),
])
def test_invalid_base_pose(origin, rotation):
    with pytest.raises(ValueError, match="LIBERO base"):
        delta.BasePose(origin, rotation)


@pytest.mark.parametrize("interfaces", [{"robots": []}, {"sim": None}, {"robots": [None], "sim": None}])
def test_partial_simulator_never_defaults_to_identity(interfaces):
    with pytest.raises(ValueError, match="base pose"):
        libero._base_pose(SimpleNamespace(**interfaces))


def test_gripper_contact_requires_complete_simulator_interface():
    assert libero._gripper_contact(SimpleNamespace()) is False
    for scene in (
        SimpleNamespace(sim=None),
        SimpleNamespace(robots=[], check_contact=lambda g: False),
        SimpleNamespace(robots=[SimpleNamespace()], check_contact=lambda g: False),
        SimpleNamespace(robots=[SimpleNamespace(gripper=object())]),
    ):
        with pytest.raises(ValueError, match="gripper contact"):
            libero._gripper_contact(scene)


def test_public_images_rotate_once(monkeypatch):
    from wmllm.eval.benchmarks import rua

    obs = _Env().set_init_state(b"selected")
    pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    obs["agentview_image"], obs["robot0_eye_in_hand_image"] = pixels, pixels + 20
    monkeypatch.setattr(rua, "rgb", lambda rgb: rgb)
    images = libero.public(obs)["images"]
    np.testing.assert_array_equal(images["agentview"], pixels[::-1, ::-1])
    np.testing.assert_array_equal(images["wrist"], pixels[::-1, ::-1] + 20)


def test_finger_commands_and_hold():
    first = _proprio()
    for change, signal, end in [(40, -1, 8), (-40, 1, 0), (2, -1, 6)]:
        goal = _target(first, gripper={"width": change})
        assert goal.action(first, 4) == [0] * 6 + [signal]
        assert goal.action(_proprio(width=end), end) is None
    hold = _target(first)
    assert hold.action(first, 4) == [0] * 7
    assert hold.action(first, 4) is None
    move = _target(first, arm={"x": 8})
    assert move.action(first, 0)[-1] == move.action(_proprio(width=2), 0)[-1] == 0
    with pytest.raises(ValueError):
        delta.measurement(_proprio(x=float("nan")))


@pytest.mark.parametrize("left,right,drive,contact,width,reported", [
    (0.038723, -0.038723, 8, False, 8, 8),
    (0.038, -0.038, 8, False, 8, 8),
    (0.0375, -0.0375, 8, False, 8, 8),
    (0.021, -0.021, 8, False, 4.2, 4.2),
    (0.0387, -0.0387, 7, False, 7.74, 7.7),
    (0.0387, -0.0387, None, False, 7.74, 7.7),
    (0.039, -0.036, 8, False, 7.5, 7.5),
    (0.036, -0.039, 8, False, 7.5, 7.5),
    (0.0387, -0.0387, 8, True, 7.74, 7.7),
])
def test_full_open_requires_both_fingers_and_free_drive(left, right, drive, contact, width, reported):
    proprio = _proprio()
    proprio[7:] = [left, right]
    state = delta.measurement(proprio, flange=True, drive_cm=drive, gripper_contact=contact)
    assert state["gripper"]["width"] == pytest.approx(width)
    policy = delta.Controller("Lift", DELTA_PROTOCOLS[0]).policy
    assert policy._state(state)["gripper"]["width"] == reported
    raw = delta.measurement(proprio, drive_cm=drive, gripper_contact=contact)
    assert raw["gripper"]["width"] == pytest.approx((left - right) * 100)
    assert raw == delta.measurement(proprio)


@pytest.mark.parametrize("protocol", DELTA_PROTOCOLS)
@pytest.mark.parametrize("plan", [{}, {"gripper": {"width": 0}}])
def test_calibrated_open_hold_costs_one_physical_step(protocol, plan):
    control = delta.Controller("Hold", protocol)
    recorder = SimpleNamespace()
    proprio = _proprio(width=7.7446)
    current = {"proprio": proprio, "images": {"agentview": "a", "wrist": "b"}}

    def complete(model, *, messages, **kwargs):
        state = json.loads(messages[-1]["content"][0]["text"].splitlines()[0])
        assert state["gripper"]["width"] == 8
        return json.dumps(plan if protocol == DELTA_PROTOCOLS[0] else {"subtask": "Hold", "action": plan})

    assert control.action(current, "model", complete, recorder) == pytest.approx([0] * 7, abs=1e-12)
    assert control.target.width is None and control.target.steps == 1
    assert control.action({"proprio": proprio}, "model", None, recorder) is None
    assert control.target is None and control.drive_cm == 8 and control.decisions == 1


@pytest.mark.parametrize("protocol", DELTA_PROTOCOLS)
def test_delta_controller_turns_about_flange_and_closes_from_reported_width(protocol):
    control = delta.Controller("Lift", protocol)
    current = {"proprio": _proprio(width=7.7446), "images": {"agentview": "a", "wrist": "b"}}

    def complete(model, *, messages, **kwargs):
        assert (
            "Keep the recorded end-effector reference point. "
            "Position is measured at the Panda flange, not the fingertips. "
            "Orientation is the hand body orientation. "
            "A downward-facing gripper has roll near +3.14 or -3.14 and pitch near zero."
        ) in messages[0]["content"]
        state = json.loads(messages[-1]["content"][0]["text"].splitlines()[0])
        assert state["gripper"]["width"] == 8
        plan = {"arm": {"roll": 0.2}, "gripper": {"width": -4}}
        return json.dumps(plan if protocol == DELTA_PROTOCOLS[0] else {"subtask": "Lift", "action": plan})

    action = control.action(current, "model", complete, SimpleNamespace())
    assert control.target.width == 4 and control.drive_cm == 7
    assert action == pytest.approx([0, -9.65 * np.sin(0.2) / 5, 9.65 * (np.cos(0.2) - 1) / 5, 0.4, 0, 0, 1])


def test_open_endpoint_returns_only_after_drive_reopens():
    control = delta.Controller("Reopen", DELTA_PROTOCOLS[0])
    recorder = SimpleNamespace()
    widths = []
    replies = iter(['{"gripper":{"width":-1}}', '{"gripper":{"width":1}}', "{}"])

    def complete(model, *, messages, **kwargs):
        state = json.loads(messages[-1]["content"][0]["text"].splitlines()[0])
        widths.append(state["gripper"]["width"])
        return next(replies)

    for measured, signal, drive in [(7.7446, 1, 7), (7.5, -1, 8), (7.6, 0, 8)]:
        current = {"proprio": _proprio(width=measured), "images": {"agentview": "a", "wrist": "b"}}
        if control.target is not None:
            assert control.action(current, "model", None, recorder) is None
        assert control.action(current, "model", complete, recorder)[-1] == signal
        assert control.drive_cm == drive
    assert widths == [8, 7.5, 8]


def test_finger_lag_does_not_overdrive_an_intermediate_width():
    control = delta.Controller("pick bowl", "eef_delta_cm_rad_v1")
    recorder = SimpleNamespace()
    reply = '{"gripper":{"width":-4}}'
    signals = []
    for width in (8, 7.72, 7.35, 6.71, 5.91, 5.20, 4.72):
        current = {"proprio": _proprio(width=width), "images": {"agentview": "a", "wrist": "b"}}
        signals.append(control.action(current, "model", lambda *a, **kw: reply, recorder)[-1])
    assert signals == [1, 1, 1, 1, 0, 0, 0]
    assert control.drive_cm == 4 and control.decisions == 1
    assert control.action({"proprio": _proprio(width=4.3)}, "model", None, recorder) is None


def test_primitive_target_uses_fixed_axes_mm_and_absolute_gripper():
    first = _proprio(0.12, [0.8, -0.2, 0.3], width=4)
    commands = parse_step(
        {"arm": ["move z -2.5", "rotate yaw +15", "rotate roll -10", "gripper 0.75"]},
        ("arm",),
    )
    goal = delta.Target.from_primitives(first, commands["arm"])
    action = goal.action(first, 4)
    assert action[:3] == pytest.approx([0, 0, -0.5])
    expected = Rotation.from_euler("zx", [15, -10], degrees=True).as_rotvec()
    assert action[3:6] == pytest.approx(expected / 0.5)
    assert goal.width == 6 and action[-1] == -1


def test_reobserve_after_stall_or_timeout():
    goal = _target(_proprio(), arm={"x": 50, "y": -25, "yaw": 2})
    for _ in range(delta.STALL_STEPS):
        assert goal.action(_proprio(), 4) == pytest.approx([1, -0.5, 0, 0, 0, 1, 0])
    assert goal.action(_proprio(), 4) is None
    goal = _target(_proprio(), arm={"x": 50})
    for i in range(delta.MAX_STEPS):
        assert goal.action(_proprio(i / 100), 4)[0] == 1
    assert goal.action(_proprio(delta.MAX_STEPS / 100), 4) is None


def _request(protocol="libero_spatial", model_protocol="eef_delta_cm_rad_v1", **options):
    return RunRequest(
        "libero",
        protocol=protocol,
        model_protocol=model_protocol,
        model="local:test",
        seed=42,
        budget_profile="openvla-oft",
        save_trajectories=True,
        save_videos=False,
        **options,
    )


@pytest.mark.parametrize(
    "options",
    [
        {"execution_mode": "rua-sim"},
        {"protocol": "libero_plus"},
        {"model_protocol": "typo"},
    ],
)
def test_no_native_fallback(options):
    with pytest.raises(BenchmarkError):
        libero.normalize(_request(**options))


class _Env:
    """Exact translation tracking makes step accounting and feedback deterministic."""

    def __init__(self):
        self.actions = []
        self.closed = False
        self.fingers = [0.04, -0.04]

    def set_init_state(self, state):
        assert state == b"selected"
        self.x = 0.0
        return self.obs()

    def obs(self):
        pixel = len(self.actions)
        return {
            "robot0_eef_pos": [self.x, 0, 0],
            "robot0_eef_quat": [0, 0, 0, 1],
            "robot0_gripper_qpos": self.fingers,
            "agentview_image": np.full((4, 4, 3), pixel, dtype=np.uint8),
            "robot0_eye_in_hand_image": np.full((4, 4, 3), pixel + 1, dtype=np.uint8),
        }

    def step(self, action):
        self.actions.append(action)
        self.x += action[0] * 0.05
        return self.obs(), 0, len(self.actions) == libero.WARMUP + 4, {}

    def close(self):
        self.closed = True


@pytest.fixture
def scene(monkeypatch):
    env = _Env()
    task = SimpleNamespace(name="pick", problem_folder="libero_spatial", language="pick bowl")

    def create(task_arg, seed):
        assert task_arg is task and seed == 42
        return env

    monkeypatch.setattr(libero, "task_data", lambda *_: (task, [b"unused", b"selected"]))
    monkeypatch.setattr(libero, "create_env", create)
    return env


@pytest.mark.parametrize("protocol", ["native", "spar_steps_v1", "spar_actions_v3", *DELTA_PROTOCOLS])
@pytest.mark.parametrize("mode", ["preview", "smoke", "rollout"])
def test_camera_orientation_for_each_output(monkeypatch, scene, tmp_path, protocol, mode):
    from wmllm.eval.benchmarks import recording, rua

    raw = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    expected = raw[::-1] if protocol in DELTA_PROTOCOLS else raw[::-1, ::-1]
    frames, video = [], []
    original = scene.obs

    def obs():
        # A distinct asymmetric pattern per camera and physical step.
        pixels = raw + len(scene.actions) - libero.WARMUP
        return dict(original(), agentview_image=pixels, robot0_eye_in_hand_image=pixels + 30)

    def encode(image):
        frames.append(image.copy())
        return f"data:image/png;base64,{len(frames)}"

    def complete(model, *, messages, **kwargs):
        parts = messages[-1]["content"]
        urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
        assert urls == ["data:image/png;base64,1", "data:image/png;base64,2"]
        if protocol == "spar_steps_v1":
            return '{"progress":"Move","steps":[{"arm":["move x +2"]}]}'
        if protocol == "spar_actions_v3":
            return '{"subtask":"Move","actions":[{"arm":["move x +2"]}]}'
        return "{}" if protocol == DELTA_PROTOCOLS[0] else '{"subtask":"Hold","action":{}}'

    scene.obs = obs
    scene.check_success = lambda: False
    monkeypatch.setattr(rua, "rgb", encode)
    monkeypatch.setattr(libero, "complete", complete)
    monkeypatch.setattr(libero, "native", lambda *args: [libero.NOOP])
    monkeypatch.setattr(recording, "Video", lambda path: SimpleNamespace(write=video.append, close=lambda: None))
    monkeypatch.setitem(libero.STEPS["openvla-oft"], "libero_spatial", 1)
    req = replace(_request(model_protocol=protocol), save_videos=True, save_trajectories=False)
    value = libero.rollout(req, "libero_spatial:0", 1, sink=SimpleNamespace(upstream=tmp_path),
                           preview_only=mode == "preview", smoke=mode == "smoke")
    assert scene.closed and len(frames) == 2
    np.testing.assert_array_equal(frames[0], expected + int(mode == "smoke"))
    np.testing.assert_array_equal(frames[1], frames[0] + 30)
    if mode == "rollout":
        assert value["steps"] == 1
        np.testing.assert_array_equal(video, [expected, expected + 1])
    elif mode == "preview":
        assert [p["camera"] for p in value.content] == ["agentview", "wrist"]
    else:
        assert value is True


@pytest.mark.parametrize("protocol", DELTA_PROTOCOLS)
def test_multiturn_feedback_and_trajectory(monkeypatch, tmp_path, scene, protocol):
    monkeypatch.delenv("MODEL_DIR", raising=False)
    scene.fingers = [0.038723, -0.038723]
    contact_reads = []

    def contact(env):
        contact_reads.append(len(env.actions))
        return len(contact_reads) == 2

    monkeypatch.setattr(libero, "_gripper_contact", contact)
    fast = protocol != "eef_delta_cm_rad_v1"
    calls = []
    answers = ['move</think>\n\n```json\n{"arm":{"x":12}}\n```', "{}"]

    if fast:
        answers = ['{"subtask":"Reach the bowl","action":{"arm":{"x":12}}}', '{"subtask":"Reach the bowl","action":{}}']

    def post(request):
        calls.append(json.loads(request.data))
        return {"choices": [{"message": {"content": answers[len(calls) - 1]}}]}

    monkeypatch.setattr(models, "_post_json", post)
    # Keep real plan and policy fingerprints, substituting only installation files.
    locations = SimpleNamespace(
        info={"revision": "rev"}, lib=tmp_path, config=tmp_path, base=tmp_path
    )
    monkeypatch.setattr(libero, "paths", lambda protocol: locations)
    monkeypatch.setattr(libero, "digest", lambda path: path.name)
    monkeypatch.setattr(libero, "catalog", lambda protocol: {"libero_spatial:0": "pick"})
    monkeypatch.setenv("WM_BENCHMARK_MODELS", "local:test")
    service = BenchmarkService()
    monkeypatch.setattr(
        service.cache, "get", lambda *a, **kw: SimpleNamespace(capabilities=("run",))
    )
    plan = service.plan(_request(episodes=2, model_protocol=protocol))
    assert plan.fingerprint.endswith(f"/{protocol}/" + policy_fingerprint(plan.request))
    sink = results.RunFiles(tmp_path)
    sink.start(plan.request, plan, {})
    results.atomic(
        tmp_path / "input.json",
        {
            "operation": "run",
            "request": plan.request,
            "directory": str(tmp_path),
            "unit": WorkUnit("unit", 0, ("libero_spatial:0",), episodes=(1,)),
            "fingerprint": plan.fingerprint,
        },
    )
    worker.main(tmp_path)
    assert results.read(tmp_path / "output.json") == {"value": None}
    assert results.read(tmp_path / "environment.json")["model_protocol"] == protocol
    (row,) = sink.samples
    assert scene.closed and row["correct"] and row["model_calls"] == 2 and row["steps"] == 4
    assert scene.actions[: libero.WARMUP] == [libero.NOOP] * libero.WARMUP
    assert [a[0] for a in scene.actions[-4:]] == pytest.approx([1, 1, 0.4, 0])
    assert contact_reads == [libero.WARMUP, libero.WARMUP + 3]
    first, second = (call["messages"] for call in calls)
    assert [
        json.loads(m[-1]["content"][0]["text"].splitlines()[0])["gripper"]["width"]
        for m in (first, second)
    ] == [8, 7.7]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert second[:2] == first
    assert "pick bowl" in first[0]["content"] and libero.FORMAT not in first[0]["content"]
    system = first[0]["content"]
    assert "its own fixed base frame" in system and "hand body orientation" in system
    assert "+x points toward the bottom and +y toward the right" in system
    assert "at yaw 0, +x points toward the top of the image and +y toward the left" in system
    parts = first[-1]["content"]
    assert parts[0]["text"].endswith("[ext1]") and parts[2]["text"] == "[wrist]"
    if fast:
        assert all('containing "subtask" and "action".' in m["content"][0]["text"] for m in second[1::2])
        assert second[2] == {"role": "assistant", "content": answers[0]}
    else:
        assert second[2]["reasoning_content"] == "move"
    assert json.loads(second[-1]["content"][0]["text"].split("\n")[0])["arm"]["x"] == 12
    assert calls[0]["chat_template_kwargs"] == ({"enable_thinking": False} if fast else delta.DELTA_CHAT_KWARGS)
    assert calls[0]["max_tokens"] == 512
    assert json.dumps(second).count("data:image/") == 4
    assert second[1]["content"] != second[-1]["content"]
    (path,) = (sink.upstream / "trajectories").glob("*.jsonl")
    assert "data:image/" not in path.read_text()
    *steps, end = results.records(path)
    assert [step["raw_reply"] for step in steps] == [answers[0], None, None, answers[1]]
    assert [step["proprio"][0] for step in steps] == pytest.approx([0, 0.05, 0.1, 0.12])
    for step in steps:
        assert set(step) == {"type", "step", "instruction", "proprio", "action", "terminated", "raw_reply"}
        assert step["proprio"][1:] == [0, 0, 0, 0, 0, 1, 0.038723, -0.038723]
    assert end["model_calls"] == 2 and end["steps"] == 4


def test_osc_budget_is_physical(monkeypatch, scene):
    monkeypatch.setitem(libero.STEPS["openvla-oft"], "libero_spatial", 2)
    monkeypatch.setattr(libero, "complete", lambda *a, **kw: '{"arm":{"x":30}}')
    row = libero.rollout(_request(), "libero_spatial:0", 1)
    assert scene.closed and not row["correct"]
    assert row["model_calls"] == 1 and row["steps"] == 2
    assert len(scene.actions) == libero.WARMUP + 2


@pytest.mark.parametrize("protocol,reply", [
    ("eef_delta_cm_rad_v1", json.dumps({"action": libero.NOOP})),
    ("eef_delta_cm_rad_v2", '{"arm":{"x":12}}'),
    ("eef_delta_cm_rad_v2", '{"subtask":"Reach","arm":{"x":12}}'),
    ("eef_delta_cm_rad_v2", '{"action":{}}'),
    ("eef_delta_cm_rad_v2", '{"subtask":"","action":{}}'),
])
def test_wrong_reply_is_invalid_action(monkeypatch, scene, protocol, reply):
    monkeypatch.setattr(libero, "complete", lambda *a, **kw: reply)
    row = libero.rollout(_request(model_protocol=protocol), "libero_spatial:0", 1)
    assert scene.closed and not row["correct"] and row["finished_reason"] == "invalid_action"
    assert len(scene.actions) == libero.WARMUP and row["steps"] == 0


@pytest.mark.parametrize("width", [8, 7.7446])
@pytest.mark.parametrize(
    "protocol, answer, commands",
    [
        ("spar_steps_v1", {"progress": "Move.", "steps": [{"arm": ["move x +6"]}]}, [1, 0.2]),
        (
            "spar_actions_v3",
            {
                "subtask": "approach",
                "actions": [
                    {"arm": ["move x +2"]},
                    {"arm": ["move x +4"]},
                ],
            },
            [0.4, 0.8],
        ),
    ],
)
def test_primitive_rollout(monkeypatch, scene, protocol, answer, commands, width):
    calls = []
    scene.robots = []  # Accessing the robot root would fail.
    scene.fingers = [width / 200, -width / 200]

    def post(request):
        calls.append(json.loads(request.data))
        return {"choices": [{"message": {"content": json.dumps(answer)}}]}

    monkeypatch.setattr(models, "_post_json", post)
    monkeypatch.setitem(libero.STEPS["openvla-oft"], "libero_spatial", 2)
    row = libero.rollout(_request(model_protocol=protocol), "libero_spatial:0", 1)
    assert scene.closed and row["model_calls"] == 1 and row["steps"] == 2
    assert [action[0] for action in scene.actions[-2:]] == pytest.approx(commands)
    (request,) = calls
    assert "fixed world frame" in request["messages"][0]["content"]
    assert "Position is the grip site." in request["messages"][0]["content"]
    assert request["chat_template_kwargs"] == {"enable_thinking": False}
    assert request["max_tokens"] == (1536 if protocol == "spar_actions_v3" else 512)
    user = request["messages"][-1]["content"]
    assert [user[0]["text"], user[2]["text"]] == ["[ext1]", "[wrist]"]
    assert "pick bowl" in user[-1]["text"]
    state = json.loads(user[-1]["text"].split("CURRENT STATE: ")[1])
    assert state["arm"]["position_cm"] == [0, 0, 0]
    assert state["arm"]["measured_opening"] == round(width / 8, 5)


def test_v3_rebases_each_target_at_the_measured_pose():
    control = delta.Controller("pick bowl", "spar_actions_v3")
    reply = '{"subtask":"approach","actions":[{"arm":["move x +3"]},{"arm":["move x +1"]}]}'
    recorder = SimpleNamespace()
    first = {"proprio": _proprio(), "images": {"agentview": "a", "wrist": "b"}}
    assert control.action(first, "model", lambda *a, **kw: reply, recorder)[0] == pytest.approx(0.6)
    # Actual arrival is 2.7 cm. The next +1 cm moves to 3.7 cm.
    second = control.action({"proprio": _proprio(0.027)}, "model", None, recorder)
    assert second[0] == pytest.approx(0.2) and control.decisions == 1


def test_v3_settled_grasp_continues_to_lift():
    control = delta.Controller("pick bowl", "spar_actions_v3")
    reply = '{"subtask":"pick","actions":[{"arm":["gripper close"]},{"arm":["move z +5"]}]}'
    recorder = SimpleNamespace()
    actions = []
    for width in (8, 7, 6, 5, 4, 3.5, 3.4, 3.3, 3.2, 3.0, 3.0, 3.0):
        current = {"proprio": _proprio(width=width), "images": {"agentview": "a", "wrist": "b"}}
        actions.append(control.action(current, "model", lambda *a, **kw: reply, recorder))
    assert actions[:8] == [[0] * 6 + [1]] * 8
    assert actions[8:-1] == [[0] * 7] * 3
    assert actions[-1] == pytest.approx([0, 0, 1, 0, 0, 0, 0])
    assert control.drive_cm == 0 and control.decisions == 1


@pytest.mark.parametrize("opening, x", [(4, 0), (-4, 5)])
def test_stable_width_never_excuses_blocked_opening_or_unreached_pose(opening, x):
    goal = _target(_proprio(), gripper={"width": opening}, arm={"x": x})
    for _ in range(delta.STALL_STEPS):
        assert goal.action(_proprio(), 4 + opening) is not None
    assert goal.action(_proprio(), 4 + opening) is None and not goal.reached


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("steps, dx", [(delta.STALL_STEPS, 0), (delta.MAX_STEPS, 0.01)])
def test_v3_replans_after_unfinished_target(steps, dx, last):
    control = delta.Controller("pick bowl", "spar_actions_v3")
    recorder = SimpleNamespace()
    calls = []

    def complete(model, **kwargs):
        calls.append(kwargs["messages"])
        actions = [{"arm": ["move x +30"]}, {"arm": ["gripper close"]}]
        return json.dumps({"subtask": "approach", "actions": actions[:1] if last else actions})

    for index in range(steps):
        current = {"proprio": _proprio(index * dx), "images": {"agentview": "a", "wrist": "b"}}
        assert control.action(current, "model", complete, recorder) == [1, 0, 0, 0, 0, 0, 0]
    current["proprio"] = _proprio(steps * dx)
    assert control.action(current, "model", complete, recorder) is None
    assert control.action(current, "model", complete, recorder)[-1] == 0
    assert len(calls) == 2 and [m["role"] for m in calls[-1]] == ["system", "user"]


@pytest.mark.parametrize("protocol", DELTA_PROTOCOLS)
def test_rollout_reads_root_once_after_warmup(monkeypatch, scene, protocol):
    reads = []
    gripper = object()

    def origin(name):
        reads.append((name, len(scene.actions)))
        return [-0.66, 0, 0.912]

    def check_contact(model):
        assert model is gripper
        reads.append(("contact", len(scene.actions)))
        return False

    scene.robots = [SimpleNamespace(robot_model=SimpleNamespace(root_body="robot0_base"), gripper=gripper)]
    scene.env = SimpleNamespace(check_contact=check_contact)
    scene.sim = SimpleNamespace(data=SimpleNamespace(get_body_xpos=origin, get_body_xmat=lambda root: np.eye(3)))

    def complete(model, *, messages, **kwargs):
        arm = json.loads(messages[-1]["content"][0]["text"].splitlines()[0])["arm"]
        assert (arm["x"], arm["z"]) == (66, round(-9.65 - 91.2, 1))
        move = {"arm": {"x": 2}}
        return json.dumps(move if protocol == DELTA_PROTOCOLS[0] else {"subtask": "Move", "action": move})

    monkeypatch.setitem(libero.STEPS["openvla-oft"], "libero_spatial", 1)
    monkeypatch.setattr(libero, "complete", complete)
    row = libero.rollout(_request(model_protocol=protocol), "libero_spatial:0", 1)
    assert reads == [("robot0_base", libero.WARMUP), ("contact", libero.WARMUP)]
    assert row["steps"] == 1 and scene.actions[-1] == pytest.approx([0.4, 0, 0, 0, 0, 0, 0])


def test_native_ignores_robot_root(monkeypatch, scene):
    scene.sim = None
    monkeypatch.setattr(libero, "native", lambda *args: [libero.NOOP])
    row = libero.rollout(_request(model_protocol="native"), "libero_spatial:0", 1)
    assert row["steps"] == 4 and scene.closed


@pytest.mark.parametrize("protocol", DELTA_PROTOCOLS)
def test_stalled_motion_refreshes_images_without_advice(monkeypatch, scene, protocol):
    calls = []

    def complete(model, *, messages, **kwargs):
        calls.append(messages)
        action = {"arm": {"yaw": 0.5}} if len(calls) == 1 else {}
        return json.dumps(action if protocol == DELTA_PROTOCOLS[0] else {"subtask": "Lift", "action": action})

    def blocked_step(action):
        scene.actions.append(action)
        return scene.obs(), 0, False, {}

    scene.step = blocked_step
    monkeypatch.setattr(libero, "complete", complete)
    monkeypatch.setitem(libero.STEPS["openvla-oft"], "libero_spatial", 7)
    row = libero.rollout(_request(model_protocol=protocol), "libero_spatial:0", 1)
    assert row["steps"] == 7 and row["model_calls"] == 3
    assert len(scene.actions) == libero.WARMUP + 7
    assert [a[5] for a in scene.actions[libero.WARMUP:]] == pytest.approx([1] * 5 + [0, 0])
    first, second, third = calls
    assert first[-1]["content"][1] != second[-1]["content"][1]
    assert second[-1]["content"][0]["text"] == first[-1]["content"][0]["text"]
    assert all(x not in json.dumps(calls) for x in ("barely changed", "smaller step", "previous target"))
    assert third[3]["content"][0]["text"] == first[-1]["content"][0]["text"]


@pytest.mark.parametrize("reply,progress,steps", [
    ("{}", lambda i: _proprio(), 1),
    ('{"arm":{"x":0.2}}', lambda i: _proprio(), 1),
    ('{"gripper":{"width":4}}', lambda i: _proprio(), 5),
    ('{"gripper":{"width":-8}}', lambda i: _proprio(width=max(3, 8 - i)), 10),
    ('{"arm":{"x":50}}', lambda i: _proprio(x=i / 100), 20),
    ('{"arm":{"x":50}}', lambda i: _proprio(x=0.005 if i else 0), 6),
    ('{"arm":{"x":50}}', lambda i: _proprio(rpy=[0, 0, np.radians(3)] if i else [0, 0, 0]), 5),
    ('{"arm":{"x":50}}', lambda i: _proprio(width=4.11 if i else 4), 5),
])
def test_hold_grasp_and_progress_keep_physical_step_counts(reply, progress, steps):
    control = delta.Controller("Lift", DELTA_PROTOCOLS[0], base=delta.BasePose([-66, 0, 91.2], np.eye(3)))
    recorder = SimpleNamespace()
    first = {"proprio": progress(0), "images": {"agentview": "a", "wrist": "b"}}
    assert control.action(first, "model", lambda *a, **kw: reply, recorder) is not None
    for i in range(1, steps):
        assert control.action({"proprio": progress(i)}, "model", None, recorder) is not None
    assert control.action({"proprio": progress(steps)}, "model", None, recorder) is None
    assert control.target is None and control.decisions == 1


@pytest.mark.parametrize("width,expected", [(-4.7, 0), (-2, 2.74)])
def test_v7_libero_preload(monkeypatch, width, expected):
    monkeypatch.delenv("WM_BENCHMARK_ENABLE_THINKING", raising=False)
    controller = delta.Controller("Lift", "eef_delta_cm_rad_v4")
    current = {"proprio": _proprio(width=4.74), "images": {"agentview": "a", "wrist": "b"}}
    reply = json.dumps({"subtask": "Close", "action": {"gripper": {"width": width}}}, separators=(",", ":"))
    assert controller.action(current, "model", lambda *a, **kw: reply, SimpleNamespace())[-1] == 1
    assert controller.target.width == pytest.approx(expected)


@pytest.mark.parametrize("stall", [False, True])
def test_v7_libero_rebases_and_reports_completed_prefix(monkeypatch, stall):
    monkeypatch.setenv("WM_BENCHMARK_ENABLE_THINKING", "true")
    controller = delta.Controller("Lift", "eef_delta_cm_rad_v4")
    recorder = SimpleNamespace()
    current = {"proprio": _proprio(), "images": {"agentview": "a", "wrist": "b"}}
    requests = []

    def complete(model, **kwargs):
        requests.append(kwargs)
        return '<think>Move to the object before grasping.</think>\n\n' \
               '{"subtask":"Approach","actions":[{"arm":{"x":3}},{"arm":{"x":1}},{}]}'

    def advance(x):
        current["proprio"] = _proprio(x)
        return controller.action(current, "model", complete, recorder)

    assert advance(0)[0] == pytest.approx(0.6)
    assert advance(0.027)[0] == pytest.approx(0.2)
    assert controller.target.position[0] == pytest.approx(3.7)
    assert not controller.policy.history and controller.decisions == 1
    if stall:
        for _ in range(delta.STALL_STEPS - 1):
            assert advance(0.027)[0] == pytest.approx(0.2)
        assert advance(0.027) is None
    else:
        assert advance(0.037) == pytest.approx([0] * 7)
        assert advance(0.037) is None
    assert controller.target is None and not controller.pending and controller._v7_plan is None
    assert len(controller.policy.history) == 1
    advance(0.037)
    assert requests[-1]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "medium"}
    history, prompt = requests[-1]["messages"][-2:]
    assert history["content"].startswith("<think>\nMove")
    text = prompt["content"][0]["text"]
    if stall:
        assert history["content"].endswith('{"subtask":"Approach","action":{"arm":{"x":3}}}')
        assert json.loads(text.splitlines()[1].removeprefix("Feedback: ")) == {
            "status": "stalled", "planned_steps": 3, "executed_steps": 1, "skipped_steps": 2,
        }
    else:
        assert len(json.loads(history["content"].splitlines()[-1])["actions"]) == 3
        assert "Feedback:" not in text


def test_v7_timeout_before_first_target_records_hold(monkeypatch):
    monkeypatch.delenv("WM_BENCHMARK_ENABLE_THINKING", raising=False)
    monkeypatch.setattr(delta, "MAX_STEPS", 1)
    controller = delta.Controller("Lift", "eef_delta_cm_rad_v4")
    current = {"proprio": _proprio(), "images": {"agentview": "a", "wrist": "b"}}
    reply = '{"subtask":"Reach","actions":[{"arm":{"x":20}},{"gripper":{"width":-4}}]}'
    recorder = SimpleNamespace()
    assert controller.action(current, "model", lambda *a, **kw: reply, recorder)[0] == 1
    assert controller.action(current, "model", None, recorder) is None
    assert controller.policy.history[-1][1]["content"].endswith('{"subtask":"Reach","action":{}}')
    assert controller.policy.next_feedback == {
        "status": "stalled", "planned_steps": 2, "executed_steps": 0, "skipped_steps": 2,
    }
