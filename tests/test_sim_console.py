"""Console contracts. No model, credentials, or MuJoCo assets required."""

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.real2sim.console import episode
from examples.real2sim.console.accounts import AccountModel
from examples.real2sim.console.server import Session


def test_codex_passes_selected_effort_only_to_current_command(monkeypatch, tmp_path):
    def execute(args, **kwargs):
        assert args[args.index("-c") + 1] == 'model_reasoning_effort="xhigh"'
        assert args[args.index("--model") + 1] == "test-model"
        Path(args[args.index("--output-last-message") + 1]).write_text("ok")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("subprocess.run", execute)
    model = AccountModel("test-model", "codex", ("low", "xhigh"), "xhigh")
    assert model._codex(tmp_path, "test", []) == "ok"


def test_custom_goal_and_visible_frames_only():
    def generate(messages):
        blocks = messages[0]["content"]
        assert "仅接近" in str(blocks) and "hidden" not in str(blocks)
        assert sum(b["type"] == "image_url" for b in blocks) == 3
        yield "观察 左侧有罐子\n"
        yield '预期 夹爪接近\n动作 [{"left":[null,null,140,null,null,null,60]}]'

    frame = {
        "images": dict.fromkeys(episode.VIEWS, "YQ=="),
        "grip": {},
        "hidden": "judge",
    }
    model = SimpleNamespace(generate=generate)
    assert episode.decide(model, "仅接近", frame, [], lambda *a, **kw: None) == (
        '[{"left":[null,null,140,null,null,null,60]}]',
        {"观察": "左侧有罐子", "预期": "夹爪接近"},
    )


@pytest.mark.parametrize("bad", ["left_approach", "left\n动作 grasp", ""])
def test_invalid_or_multiple_actions_are_not_executed(bad):
    model = SimpleNamespace(generate=lambda _: [f"观察 罐子\n预期 接近\n动作 {bad}"])
    with pytest.raises(ValueError):
        episode.decide(
            model, "仅接近", {"images": {}, "grip": {}}, [], lambda *a, **kw: None
        )


def test_log_only_keeps_public_observation_and_expectation():
    chunks = [
        "<think>\n观察 hidden\n",
        "</think>\n```\n  观察 罐子\n预期 接近\n动作 stop\n```",
    ]
    log = []
    episode.decide(
        SimpleNamespace(generate=lambda _: chunks),
        "仅接近",
        {"images": {}, "grip": {}},
        [],
        lambda kind, text: log.append(text),
    )
    assert log == ["观察 罐子\n预期 接近"]


def test_editing_next_goal_does_not_redownload_old_frames():
    session = Session(None)
    session.id = 2
    session.emit("frame", step=12)
    assert session.read(2, -1)["events"] == []
    assert session.read(1, -1)["events"] == [{"kind": "frame", "step": 12}]


def test_cloud_stream_hides_private_fields(monkeypatch):
    import io
    from email.message import Message

    response = io.BytesIO(
        b'data: {"choices":[{"delta":{"content":"ok","reasoning":"hidden"}}]}\ndata: [DONE]\n'
    )
    response.headers = Message()
    response.headers["Content-Type"] = "text/event-stream; charset=utf-8"

    def deliver(request, timeout):
        assert request.get_header("Authorization") == "Bearer test-key"
        assert json.loads(request.data) == {
            "model": "test",
            "stream": True,
            "messages": [],
        }
        return response

    monkeypatch.setenv("GEMINI_MODEL", "test")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(episode.urllib.request, "urlopen", deliver)
    assert list(episode.models()["GEMINI:test"].generate([])) == ["ok"]


def test_pause_and_stop_discard_inflight_decision():
    ready, release, closed = (threading.Event() for _ in range(3))

    def run(selection, emit, checkpoint):
        ready.set()
        try:
            assert release.wait(3)
            emit("action", name="left")
        finally:
            closed.set()

    session = Session(run)
    session.control("run", {})
    assert ready.wait(3)
    with pytest.raises(ValueError):
        session.control("run", {})
    with pytest.raises(ValueError):
        session.control("pause", {"id": 0})
    session.control("pause", {"id": 1})
    release.set()
    assert session.read()["state"] == "paused"
    session.control("stop", {"id": 1})
    assert closed.wait(3)
    assert not session.read()["events"]


def test_pause_on_refusal_and_prompted_retry():
    calls = []
    ended = threading.Event()

    def perform(selection, emit, checkpoint):
        calls.append(emit("turn", number=1))
        if len(calls) == 1:
            emit("action", name="right")
            emit("feedback", ticks=0, error="接近被拒", hold=True)
            ended.set()
            calls.append(emit("turn", number=2))
        emit("result", label="失败", reason="横倒")
        ended.set()

    session = Session(perform)
    session.control("run", {"model": "api", "instruction": "保持直立"})
    assert ended.wait(3)
    assert session.state == "paused" and calls == [[]]
    ended.clear()
    session.control("hint", {"id": 1, "hint": "看看篮子"})
    assert ended.wait(3)
    with session.lock:
        session.lock.wait_for(lambda: session.state == "finished", timeout=1)
    assert calls[1][-1] == {"kind": "hint", "text": "看看篮子", "turn": 2}
    ended.clear()
    session.control("retry", {"id": 1, "hint": "检查夹爪"})
    assert ended.wait(3)
    earlier, hint = calls[-1]
    assert "横倒" in earlier["text"] and "接近被拒" in earlier["text"]
    assert hint["text"] == "检查夹爪" and hint["turn"] == 1
    assert session.selection["instruction"] == "保持直立"


def test_custom_endpoint_does_not_inherit_other_credentials(monkeypatch):
    monkeypatch.setenv("WM_VL_URL", "http://127.0.0.1:1234/v1")
    assert episode.api_model("http://127.0.0.1:1234/v1", "test").key_env == "WM_VL_KEY"
    service = episode.api_model("https://example.org/v1/chat/completions", "test")
    assert not service.key_env
    assert service.url == "https://example.org/v1/chat/completions"
    for invalid in (
        "file:///foo",
        "https://example.org/?token=a",
        "https://u:p@example.org",
    ):
        with pytest.raises(ValueError):
            episode.api_model(invalid, "test")


@pytest.mark.parametrize(
    "reply, expected", [("结果 失败\n原因 横倒", "失败"), ("done", "无法确认")]
)
def test_review_custom_goal(reply, expected):
    def generate(messages):
        prompt = str(messages)
        assert "直立" in prompt and "90 度" in prompt
        yield reply

    label, reason = episode.assess(
        SimpleNamespace(generate=generate),
        "直立",
        {"images": {}, "grip": {}},
        [],
        [],
        90,
    )
    assert label == expected and reason


def test_contacts_keep_interruptions_and_distinguish_arm_from_product():
    trace = episode.ContactTrace()
    contact = SimpleNamespace()
    bundle = SimpleNamespace(
        data=SimpleNamespace(contact=contact),
        geom_cat=[1, 2, 2, 4, 5],
        geom_arm=[0, 0, 1, -1, -1],
    )
    env = SimpleNamespace(_bundle=bundle)
    cmd = SimpleNamespace(gripper_targets={"left": 0})
    for step, pairs in enumerate(
        [[(1, 4), (4, 1)], [(4, 1)], [(2, 4)], [(1, 4)], [(4, 3)]],
        start=10,
    ):
        contact.geom = pairs
        trace(env, cmd, SimpleNamespace(step=step))
    assert trace.contacts == {
        "left_pad_item": [[10, 11], [13, 13]],
        "right_pad_item": [[12, 12]],
        "item_bin": [[14, 14]],
    }
    summary = episode.contact_summary(trace, "left")
    assert "第 13 步" in summary and "第 14 步" in summary
    assert "全程指令为闭爪" in summary and "未测到机械臂碰篮" in summary
    cmd.gripper_targets["left"] = 0.06
    contact.geom = [(3, 0)]
    trace(env, cmd, SimpleNamespace(step=15))
    summary = episode.contact_summary(trace, "left")
    assert "第 15 步测到机械臂碰篮" in summary and "全程指令为闭爪" not in summary


def test_drop_warning_reports_measured_order_without_assuming_a_collision():
    trace = episode.ContactTrace()
    trace.closed["left"] = True
    trace.contacts = {"left_pad_item": [[542, 967]], "item_bin": [[973, 1056]]}
    worker = SimpleNamespace(skills=SimpleNamespace(pending=None))
    outcome = SimpleNamespace(execution_error=None, executed_steps=515)
    before = {"grip": {"left": 64.1}}
    after = {"grip": {"left": 0.0}}
    error, warning, diagnosis = episode.feedback(
        worker, "carry", outcome, before, after, trace
    )
    assert not error and "疑似滑落" in warning and "碰篮" not in warning
    assert "967" in diagnosis and "973" in diagnosis and "未测到机械臂碰篮" in diagnosis
    assert not episode.feedback(worker, "release", outcome, before, after, trace)[1]


def test_dual_arm_commands_are_absolute_and_omissions_hold():
    from scipy.spatial.transform import Rotation

    from examples.real2sim.console import motion
    from wmllm.api.protocol import compose_arm_step
    from wmllm.api.types import ArmState

    start = ArmState(
        (11, 22, 33),
        tuple(Rotation.from_euler("xyz", [40, 55, 60], degrees=True).as_quat()),
        45,
        (),
    )
    arms = dict.fromkeys(["left", "right"], start)
    rows = motion.waypoints(
        '[{"left":[10,20,30,40,50,60,0],"right":[5,6,7,12,34,-175,80]},{"left":[null,0,null,null,33,null,null]}]',
        arms,
        89,
    )
    batch, held = motion.batch(rows, arms, {})
    assert held == {"left": 0, "right": 80}
    for cmds, expected in zip(
        batch.steps, [rows[0], dict(rows[0], left=[10, 0, 30, 40, 33, 60, 0])]
    ):
        arms = {s: compose_arm_step(a, cmds[s]) for s, a in arms.items()}
        assert motion.state(arms) == expected
    batch, _ = motion.batch(
        [{"right": [None] * 6 + [25]}], {"left": start, "right": start}, held
    )
    assert compose_arm_step(start, batch.steps[0]["left"]).carriage_mm == 0
    assert compose_arm_step(start, batch.steps[0]["right"]).carriage_mm == 25


@pytest.mark.parametrize(
    "bad",
    [
        "[]",
        "grasp",
        '[{"left":[1,2,3,4,5,6,90]}]',
        '[{"left":[0,0,0,0,0,0,NaN]}]',
        '[{"left":[1,2,3,4,5,6,7],"left":[1,2,3,4,5,6,0]}]',
        '[{"right":[null,null,null,null,null,null,null]}]',
    ],
)
def test_invalid_waypoints(bad):
    from examples.real2sim.console.motion import waypoints

    with pytest.raises(ValueError):
        waypoints(bad, ["left", "right"], 89)


def test_release_duration_uses_drive_state_not_blocked_finger_gap():
    pytest.importorskip("r2s2r")
    import numpy as np

    from examples.real2sim.console import motion
    from wmllm.api.types import ArmState
    from wmllm.env.inspatio.worker import PiperWorker

    w = PiperWorker(high_rate=True)
    w.env = SimpleNamespace(_fidelity=SimpleNamespace(_grip_state={"left": 0.0}))
    w.obs = SimpleNamespace(step=0)
    w.sides = ["left"]
    w.grip_delta, w.opening, w.max_delta, w.max_steps = 0.045, 89, 1, 5000
    w.command = {"left": np.zeros(6)}
    arm = ArmState((0, 0, 0), (0, 0, 0, 1), 64, ())
    w._arm = lambda side: arm
    batch, _ = motion.batch([{"left": [None] * 6 + [85]}], {"left": arm}, {"left": 0})
    commands = w._plan(batch)
    assert len(commands) == 1889
    assert commands[-1].gripper_targets["left"] == pytest.approx(0.085)
    assert commands[-1].metadata["waypoint"] == 1


def test_contact_loss_and_rim_evidence_survive_turns_and_retry():
    from examples.real2sim.console.server import attempt_summary
    from wmllm.env.inspatio.trace import contact_changes, describe_contacts

    trace = episode.ContactTrace()
    trace.contacts = {
        "left_pad_item": [[15, 20]],
        "item_bin": [[18, 19]],
        "物体碰容器上沿": [[18, 19]],
    }
    trace.impacts = {"物体碰容器上沿": [12, 45, 93]}
    last = {}
    assert not contact_changes(trace, last, 20, {"left": 0})
    earlier = describe_contacts(trace, 1000)
    warning = contact_changes(episode.ContactTrace(), last, 25, {"left": 0})
    assert "上沿 第18" in earlier and "[12, 45, 93]" in earlier
    assert "第 20 步" in warning and "0 mm" in warning and "导致" not in warning
    assert not contact_changes(episode.ContactTrace(), last, 30, {"left": 0})
    events = [
        {"kind": "feedback", "error": None, "ticks": 10, "diagnosis": earlier},
        {"kind": "feedback", "error": None, "ticks": 5, "warning": warning},
        *[{"kind": "action", "name": "x" * 600}] * 9,
    ]
    retry = attempt_summary(events)
    assert earlier in retry and warning in retry


def test_mark_maps_to_the_original_camera_plane():
    from examples.real2sim.console.marks import project

    rays = [[0.001, 0, 0, 0], [0, 0.001, 0, 0], [0, 0, -1, 1]]
    assert project(rays, [140, 200], 0) == pytest.approx([0.14, 0.20])
    with pytest.raises(ValueError, match="invalid_ray"):
        project(rays, [140, 200], 2)


def test_upright_final_pose_cannot_hide_loss_tilt_or_wrong_zone():
    import numpy as np

    from wmllm.env.inspatio.trace import PlacementReview

    data = SimpleNamespace(
        xpos=np.zeros((2, 3)),
        xipos=np.zeros((2, 3)),
        xmat=np.ones((2, 9)),
        contact=SimpleNamespace(geom=[(1, 2)]),
    )
    b = SimpleNamespace(
        data=data, bin_bid=0, item_bid=1, pad_gids={"left": [1]}, item_gids=[2]
    )
    offset = (0.022, -0.052)
    data.xipos[1, :2] = offset
    carry = SimpleNamespace(metadata={"phase": "carry", "arm": "left"})
    release = SimpleNamespace(metadata={"phase": "release"})
    review = PlacementReview(b, offset)
    review.sample(b, carry)
    assert not review.result(b)["passed"]
    review.sample(b, release)
    assert review.result(b)["passed"]
    data.xipos[1, 0] += 0.016
    assert not review.result(b)["passed"]
    data.xipos[1, 0] -= 0.016
    data.xmat[1, 8] = 0.8
    review.sample(b, carry)
    data.xmat[1, 8] = 1
    assert not review.result(b)["passed"]
    review = PlacementReview(b, offset)
    data.contact.geom = []
    review.sample(b, carry)
    data.contact.geom = [(1, 2)]
    review.sample(b, carry)
    review.sample(b, release)
    assert not review.result(b)["held_until_release"]


def test_marks_use_frozen_reference_without_painting_live_cameras():
    import base64
    import io

    from PIL import Image

    jpg = io.BytesIO()
    Image.new("RGB", (120, 80), "white").save(jpg, "JPEG")
    original = base64.b64encode(jpg.getvalue()).decode("ascii")
    frame = {"images": dict.fromkeys(episode.VIEWS, original), "step": 9, "grip": {}}
    session = Session(None)
    session.selection = {"model": "api"}
    session.emit("frame", **frame)
    session.emit("turn", number=1)
    session.state = "paused"
    marks = {
        "view": "left_wrist",
        "frame": 0,
        "shapes": [
            {"tool": "box", "points": [[400, 800], [50, 100]]},
            {"tool": "point", "points": [[500, 500]]},
            {"tool": "arrow", "points": [[400, 400], [500, 500]]},
            {"tool": "pen", "points": [[0, 0], [20, 30], [1000, 1000]]},
        ],
    }
    session.control("hint", {"id": 0, "marks": marks})
    session.emit("frame", **dict(frame, step=16))
    notes = session.emit("turn", number=2)
    assert notes[0]["reference"]["step"] == 9
    assert session.emit("turn", number=3)[0]["reference"] is notes[0]["reference"]
    assert "reference" not in next(e for e in session.events if e["kind"] == "hint")

    def generate(messages):
        blocks = messages[0]["content"]
        assert "左腕，第 9 步" in str(blocks)
        photos = [
            b["image_url"]["url"].split(",")[1]
            for b in blocks
            if b["type"] == "image_url"
        ]
        assert photos[:3] == [original] * 3 and len(photos) == 4
        image = Image.open(io.BytesIO(base64.b64decode(photos[3])))
        assert image.size == (120, 80) and min(image.getpixel((60, 40))) < 220
        yield "观察 已标注\n预期 停止\n动作 stop"

    assert (
        episode.decide(
            SimpleNamespace(generate=generate),
            "看箭头",
            frame,
            [],
            lambda *a, **kw: None,
            notes,
        )[0]
        == "stop"
    )
    assert frame["images"] == dict.fromkeys(episode.VIEWS, original)


def test_marks_must_match_current_frame_and_valid_tools():
    from examples.real2sim.console.marks import validate

    mark = {
        "view": "front",
        "frame": 0,
        "shapes": [{"tool": "point", "points": [[10, 800]]}],
    }
    session = Session(None)
    with pytest.raises(ValueError, match="参考演示"):
        session.control("run", {"model": "script", "marks": mark})
    with pytest.raises(ValueError, match="暂停"):
        session.control("hint", {"id": 0, "marks": mark})
    with pytest.raises(ValueError, match="重新标注"):
        validate(mark, 1, episode.VIEWS)
    for tool, points in [
        ("other", [[1, 1]]),
        ("box", [[1, 1], [1, 4]]),
        ("pen", [[0, 0]] * 193),
        ("point", [[1001, 12]]),
        ("arrow", [[1, 2]]),
        ("point", [[True, 0]]),
    ]:
        with pytest.raises(ValueError):
            validate(
                dict(mark, shapes=[{"tool": tool, "points": points}]), 0, episode.VIEWS
            )
