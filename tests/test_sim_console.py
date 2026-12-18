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


def test_stop_must_be_a_separate_decision():
    model = SimpleNamespace(
        generate=lambda _: [
            '观察 A\n预期 B\n动作 [{"left":[1,2,3,4,5,6,7]}]\n动作 stop'
        ]
    )
    with pytest.raises(ValueError, match="stop"):
        episode.decide(model, "测试", {"images": {}}, [], lambda *a, **kw: None)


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
    with pytest.raises(ValueError):
        session.control("retry", {"id": 1, "hint": "检查夹爪", "rounds": 0})
    session.control(
        "retry", {"id": 1, "hint": "检查夹爪", "calibration": "selected", "rounds": 37}
    )
    assert ended.wait(3)
    earlier, hint = calls[-1]
    assert "横倒" in earlier["text"] and "接近被拒" in earlier["text"]
    assert hint["text"] == "检查夹爪" and hint["turn"] == 1
    assert session.selection["instruction"] == "保持直立"
    assert session.selection["calibration"] == "selected"
    assert session.selection["rounds"] == 37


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


@pytest.mark.parametrize("idle", [None, [None] * 7])
def test_explicitly_idle_arm_is_an_omission(idle):
    from examples.real2sim.console.motion import waypoints

    move = {"left": [None] * 6 + [35]}
    assert waypoints(json.dumps([{**move, "right": idle}]), ["left", "right"], 89) == [
        move
    ]
    with pytest.raises(ValueError):
        waypoints(json.dumps([{"right": idle}]), ["left", "right"], 89)


@pytest.mark.parametrize(
    "decision", ['[{"left":[null,null,null,null,null,null,40]}]', "stop"]
)
def test_new_hint_supersedes_inflight_move_or_stop(decision):
    session = Session(None)
    session.state = "running"
    session.selection = {"model": "api", "rounds": 1}
    hints = session.emit("turn", number=1)
    session.control("hint", {"id": 0, "hint": "取消之前操作，只调右爪"})
    with pytest.raises(episode.Superseded):
        episode.submit(session.emit, hints, decision)
    assert not any(e["kind"] == "action" for e in session.events)
    latest = session.emit("turn", number=1)
    assert latest[-1]["text"].endswith("只调右爪")
    episode.submit(session.emit, latest, "stop")
    with pytest.raises(ValueError, match="没有剩余决策"):
        session.control("hint", {"id": 0, "hint": "不能悄悄丢掉"})


def test_gripper_settling_depends_on_speed_not_update_rate():
    pytest.importorskip("r2s2r")
    import numpy as np

    from wmllm.env.inspatio.worker import PiperWorker

    w = PiperWorker(high_rate=True)
    w.sides = ["left"]
    before = SimpleNamespace(gripper_pos={"left": 0.055})
    w.obs = SimpleNamespace(q_vel={"left": np.zeros(6)}, gripper_pos={})
    for w.hz in (50, 1000):
        for speed, settled in ((0.045, False), (0.001, True)):
            w.obs.gripper_pos["left"] = 0.055 - speed / w.hz
            assert w._settled(before) is settled


def test_disconnected_stream_never_commits_a_valid_prefix(monkeypatch):
    import io

    text = "观察 未动\n预期 结束\n动作 stop"
    raw = json.dumps({"choices": [{"delta": {"content": text}}]})
    response = io.BytesIO(f"data: {raw}\n".encode())
    response.headers = SimpleNamespace(get_content_type=lambda: "text/event-stream")
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: response)
    model = episode.api_model("http://127.0.0.1:19784/v1", "fixture")
    with pytest.raises(ConnectionError, match="中断"):
        episode.decide(model, "测试", {"images": {}}, [], lambda *a, **k: None)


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
    w.hz, w.grip_delta, w.opening, w.max_delta, w.max_steps = 1000, 0.045, 89, 1, 5000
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
        {"kind": "action", "name": "check ptp [{...}]", "targets": [{"left": [12]}]},
        {"kind": "feedback", "error": None, "ticks": 10, "diagnosis": earlier},
        {"kind": "feedback", "error": None, "ticks": 5, "warning": warning},
        *[{"kind": "action", "name": "x" * 600}] * 9,
    ]
    retry = attempt_summary(events)
    assert earlier in retry and warning in retry
    assert "check ptp " in retry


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
    with pytest.raises(ValueError, match="已有策略"):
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


def test_program_compiles_with_frozen_inputs_and_accumulates_relative_moves():
    from examples.real2sim.console.program import compile_steps

    arms = {"left": [10, 20, 30, 0, 0, 0, 50], "right": [50, 60, 70, 0, 0, 0, 80]}
    steps = compile_steps(
        """dz = left[2] / 10
for i in range(2):
    shift(left=[0,0,dz],right=[-1,0,0])
rotate(left=[0,0,30])
grip(left=40,right=left[6])
step(right=[None,None,right[2]+5,None,None,None,None])""",
        arms,
        89,
    )
    assert [a["left"][2] for a in steps[:2]] == [33, 36]
    assert steps[1]["right"][:3] == [48, None, None]
    assert steps[2]["left"][3:6] == pytest.approx([0, 0, 30])
    assert steps[3]["right"][6] == 50 and steps[4]["right"][2] == 75
    assert arms["left"] == [10, 20, 30, 0, 0, 0, 50]


@pytest.mark.parametrize(
    "source",
    [
        "import pathlib",
        "open('x')",
        "shift(left=left.__class__)",
        "while True: pass",
        "left[0]=3",
        "step(left=[True]*7)",
        "for i in range(9): grip(left=i)",
        "v=10**10000000",
        "grip(left=90)",
        "grip(left=1/0)",
        "step()",
        "grip(left=2,left=3)",
    ],
)
def test_program_rejects_non_motion_code_or_unbounded_values(source):
    from examples.real2sim.console.program import compile_steps

    with pytest.raises(ValueError):
        compile_steps(source, {"left": [0] * 7}, 89)


def test_plans_are_separate_from_native_and_expire_on_new_guidance():
    reply = "观察 当前状态\n预期 试算\n动作 plan\nshift(left=[0,0,10])"
    args = (
        SimpleNamespace(generate=lambda _: [reply]),
        "测试",
        {"images": {}},
        [],
        lambda *a, **k: None,
    )
    with pytest.raises(ValueError):
        episode.decide(*args)
    act, _ = episode.decide(*args, programming=True)
    worker = SimpleNamespace(opening=89, sides=["left"])
    start = {"left": [1, 2, 3, 0, 0, 0, 55]}

    op, rows = episode.prepare(act, worker, start, None, [])
    assert op == "plan" and rows[0]["left"][2] == 13
    for prior, hints in [(None, []), ((0, rows), [{"kind": "hint"}])]:
        with pytest.raises(ValueError):
            episode.prepare("run", worker, start, prior, hints)
    with pytest.raises(episode.Superseded, match="提示已变"):
        episode.submit(lambda *a, **k: 1, [], "run", rows)
    assert episode.prepare("run", worker, start, (0, rows), []) == ("run", rows)


def test_missing_model_never_falls_back_to_preset():
    task = SimpleNamespace(instruction="默认指令")
    with pytest.raises(ValueError, match="显式指定"):
        episode.run(task, task.instruction, None, None, None, 1)
    with pytest.raises(ValueError, match="不能混用"):
        episode.run(task, task.instruction, object(), None, None, 1, policy="inspatio")


def test_policy_registry_is_scoped_to_the_selected_scene():
    from examples.real2sim.console.server import configure_mode

    catalog = {"policies": {"s": episode.POLICIES}}
    configure_mode({"model": "script", "scene": "s", "policy": "upright"}, catalog)
    for rounds in (1, 7, 24, 37, 999):
        configure_mode({"model": "api", "programming": True, "rounds": rounds}, catalog)
    for rounds in (True, "12", None, -1, 0, 3.5):
        with pytest.raises(ValueError):
            configure_mode({"model": "api", "rounds": rounds}, catalog)
    for data in [
        {"model": "script", "scene": "other", "policy": "upright"},
        {"model": "script", "scene": "s", "programming": True},
        {"model": "api", "policy": "inspatio"},
        {"model": "api", "programming": "yes"},
        {"model": "api", "rounds": 1000},
    ]:
        with pytest.raises(ValueError):
            configure_mode(data, catalog)


def test_query_has_no_physical_effect_and_identifies_orientation_failure():
    pytest.importorskip("r2s2r")
    from wmllm.env.inspatio import task_dir

    if not (task_dir() / "task_contract.yaml").is_file():
        pytest.skip("optional PiPER task")
    from examples.real2sim.console import motion
    from wmllm.env.inspatio.worker import PiperWorker, Unreachable

    w = PiperWorker(high_rate=True)
    try:
        o = w.reset(next(iter(episode.scenes(None).values())))
        start = motion.state(o.arms)
        rows = [{"left": [None, None, 255, None, None, None, None]}]
        assert w.preview(motion.batch(rows, o.arms, {})[0]) > 0
        bad = [{"left": [-252, -133, 60, 3.4, 83.62, 98.33, 0]}]
        with pytest.raises(Unreachable) as e:
            w.preview(motion.batch(bad, o.arms, {})[0])
        assert e.value.position_ok
        assert "J5" in episode.execution_error(e.value)
        assert e.value.direction[2] > 0
        # Previously missed from the home joint seed. Verify the original 6D target.
        import numpy as np
        from scipy.spatial.transform import Rotation

        trials = [
            ("left", [[-252, -133, 100, 0, 135, 90, None]]),
            (
                "left",
                [
                    [-252, -215, 180, 0, 125, 90, 89],
                    [-252, -170, 115, 0, 125, 90, None],
                ],
            ),
            ("right", [[0, -64, 190, 0, 115, 90, None]]),
        ]
        for side, goals in trials:
            batch, _ = motion.batch([{side: g} for g in goals], o.arms, {})
            # Both endpoints have IK solutions, but the straight segment between
            # the two left poses crosses the wrist limit and changes IK branch.
            if len(goals) == 2:
                with pytest.raises(ValueError, match="中途"):
                    w.preview(batch, path="line")
            actions = w._plan(batch, path="ptp")
            assert w.preview(batch, path="ptp") == len(actions)
            ticks, endpoint = w.preview(batch, path="ptp", with_joints=True)
            assert ticks == len(actions)
            np.testing.assert_allclose(endpoint[side], actions[-1].joint_targets[side])
            goal = goals[-1]
            q = actions[-1].joint_targets[side]
            kin = w.kin[side]
            assert np.all((kin.q_min <= q) & (q <= kin.q_max))
            p, r = kin.fk(q)
            target = Rotation.from_euler("xyz", goal[3:6], degrees=True)
            assert np.linalg.norm(p * 1000 - goal[:3]) <= 0.25
            assert (target.inv() * Rotation.from_matrix(r)).magnitude() <= 0.003
        assert w.obs.step == 0 and motion.state(w._observe().arms) == start
    finally:
        w.close()


def test_park_feedback_uses_actual_backend_limits():
    pytest.importorskip("r2s2r")
    metrics = {
        "park_err_deg_left": 0.035,
        "park_err_deg_right": 13.621,
        "final_grip_mm_left": 69.99,
        "final_grip_mm_right": 69.99,
    }
    limits = episode.park_requirements(89)
    assert "75.65 mm" in limits and "6°" in limits
    detail = episode.park_requirements(89, metrics)
    assert detail.startswith(limits) and "13.621°" in detail and "69.99 mm" in detail


def test_last_turn_hint_during_ik_cancels_before_first_tick(monkeypatch):
    pytest.importorskip("r2s2r")
    from wmllm.env.inspatio import task_dir
    from wmllm.env.inspatio.worker import PiperWorker

    if not (task_dir() / "task_contract.yaml").is_file():
        pytest.skip("optional PiPER task")
    session = Session(None)
    session.selection = {"model": "api", "rounds": 1}
    session.state = "running"
    plan = PiperWorker._plan

    def delayed(self, batch, **kwargs):
        actions = plan(self, batch, **kwargs)
        session.control("hint", {"id": 0, "hint": "撤销，直接结束"})
        return actions

    def generate(messages):
        text = messages[0]["content"][0]["text"]
        if "请检查任务是否完成" in text:
            yield "结果 成功\n原因 没有移动"
        else:
            action = (
                "stop"
                if "撤销" in text
                else '[{"left":[null,null,262,null,null,null,null]}]'
            )
            yield f"观察 初始画面\n预期 检查\n动作 {action}"

    monkeypatch.setattr(PiperWorker, "_plan", delayed)
    model = SimpleNamespace(generate=generate)
    task = next(iter(episode.scenes(None).values()))
    episode.run(task, "上移", model, session.emit, session.checkpoint, 25, rounds=1)
    assert [e["name"] for e in session.events if e["kind"] == "action"] == ["stop"]
    assert [e["ticks"] for e in session.events if e["kind"] == "feedback"] == [0, 0]
    assert [e["number"] for e in session.events if e["kind"] == "turn"] == [1, 1]


def test_in_place_rotation_stays_at_the_requested_point():
    pytest.importorskip("r2s2r")
    import numpy as np

    from examples.real2sim.console import motion
    from wmllm.env.inspatio import task_dir
    from wmllm.env.inspatio.worker import PiperWorker

    if not (task_dir() / "task_contract.yaml").is_file():
        pytest.skip("optional PiPER task")
    w = PiperWorker(high_rate=True)
    try:
        obs = w.reset(next(iter(episode.scenes(None).values())))
        start = motion.state(obs.arms)["left"]
        point = np.array(start[:3]) + [0, 0, 100]
        rows = [
            {"left": [None, None, point[2], None, None, None, None]},
            {"left": [None, None, None, None, None, start[5] + 8, None]},
        ]
        batch, _ = motion.batch(rows, obs.arms, {})
        ticks = w.preview(batch)
        assert w.obs.step == 0
        previous = w.command["left"]
        waypoints, errors = [], []

        def sample(env, cmd, measured):
            nonlocal previous
            current = cmd.joint_targets["left"]
            assert np.max(np.abs(current - previous)) <= w.max_delta + 1e-10
            previous = current
            waypoint = cmd.metadata.get("waypoint")
            if waypoint and waypoints[-1:] != [waypoint]:
                waypoints.append(waypoint)
            if waypoints:
                pos, _ = w.kin["left"].fk(measured.q_pos["left"])
                errors.append(np.linalg.norm(pos * 1000 - point))

        w.on_tick = sample
        result = w.step(batch)
        assert result.executed_steps >= ticks
        assert waypoints == [1, 2] and max(errors) < 2
        end = motion.state(result.observation.arms)["left"]
        assert end[5] - start[5] == pytest.approx(8, abs=0.5)

        # The commanded and measured positions can differ under load.
        w.on_tick = None
        w.command["left"] = w.command["left"].copy()
        w.command["left"][0] += 0.01
        back = [{"left": [None] * 5 + [start[5], None]}]
        turn, _ = motion.batch(back, result.observation.arms, {})
        pos, _ = w.kin["left"].fk(w.command["left"])
        assert (
            np.linalg.norm(pos * 1000 - result.observation.arms["left"].position_mm)
            > 1.3
        )
        ticks = w.preview(turn)
        step = w.obs.step
        w.max_steps = step + ticks + 2
        for attempt in (w.preview, w.step):
            with pytest.raises(ValueError, match="收稳"):
                attempt(turn)
        assert w.obs.step == step
    finally:
        w.close()


@pytest.mark.parametrize("stream", [True, False])
def test_truncated_api_response_does_not_execute_a_valid_prefix(monkeypatch, stream):
    import io

    result = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {"content": "动作 stop"},
                "delta": {"content": "动作 stop"},
            }
        ]
    }
    raw = json.dumps(result).encode()
    response = io.BytesIO(b"data: " + raw + b"\n" if stream else raw)
    response.headers = SimpleNamespace(
        get_content_type=lambda: "text/event-stream" if stream else "application/json"
    )
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: response)
    with pytest.raises(ValueError, match="截断"):
        list(episode.api_model("http://127.0.0.1:19784/v1", "fixture").generate([]))


def test_local_vl_receives_full_response_budget(monkeypatch):
    import io

    monkeypatch.setenv("WM_VL_URL", "http://127.0.0.1:19784/v1")

    def receive(request, timeout):
        assert json.loads(request.data)["max_tokens"] == 4096
        assert timeout >= 4096 / 10
        response = io.BytesIO(
            json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        )
        response.headers = SimpleNamespace(get_content_type=lambda: "application/json")
        return response

    monkeypatch.setattr("urllib.request.urlopen", receive)
    assert list(
        episode.api_model("http://127.0.0.1:19784/v1", "Qwen4-35B-A3B").generate([])
    ) == ["ok"]


def test_provider_timeout_is_not_an_invalid_action(tmp_path):
    import subprocess
    import sys

    from examples.real2sim.console.accounts import rpc

    with (
        rpc(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            tmp_path,
            timeout_s=0.3,
        ) as call,
        pytest.raises(subprocess.TimeoutExpired),
    ):
        call(1, "initialize", {})


@pytest.mark.parametrize("mode", ["line", "ptp"])
def test_motion_preview_and_execution_use_the_same_path(mode):
    w = SimpleNamespace(sides=["left"], opening=89)
    rows = [{"left": [None, None, 280, None, None, None, None]}]
    for prefix in ("", "check "):
        action = prefix + mode + " " + json.dumps(rows)
        op, targets = episode.prepare(action, w, {}, None, [])
        assert (op == "check") == bool(prefix)
        assert episode.path_mode(action) == mode and targets == rows
    with pytest.raises(ValueError):
        episode.prepare("check " + mode + " stop", w, {}, None, [])


def test_two_contacts_on_one_pad_do_not_mean_two_fingers():
    trace = episode.ContactTrace()
    contact = SimpleNamespace(geom=[(0, 2), (0, 3)])
    b = SimpleNamespace(
        data=SimpleNamespace(contact=contact),
        geom_cat=[2, 2, 5, 5],
        geom_arm=[0, 0, -1, -1],
    )
    cmd = SimpleNamespace(gripper_targets={"left": 0})
    env = SimpleNamespace(_bundle=b)
    trace(env, cmd, SimpleNamespace(step=1))
    contact.geom.append((2, 1))
    trace(env, cmd, SimpleNamespace(step=2))
    assert trace.contacts["left_pad_item"] == [[1, 2]]
    assert trace.contacts["left_both_pads"] == [[2, 2]]


def test_native_carry_preserves_contact_until_requested_release():
    """Replay the two VL commands that used to eject the product at the bend."""
    pytest.importorskip("r2s2r")
    import numpy as np

    from examples.real2sim.console import motion
    from wmllm.env.inspatio import task_dir
    from wmllm.env.inspatio.physics import bounds
    from wmllm.env.inspatio.worker import PiperWorker

    if not (task_dir() / "task_contract.yaml").is_file():
        pytest.skip("optional PiPER task")
    task = episode.scenes(None)["piper_retail@v1/obj_000010-right"]
    trace = episode.ContactTrace()
    w = PiperWorker(high_rate=True, on_tick=trace)
    try:
        w.reset(task)
        b = w.env._bundle
        inertia = b.model.dof_armature.copy()
        obs = w.reset(task)
        assert np.array_equal(b.model.dof_armature, inertia)
        held = {}

        def execute(*poses):
            nonlocal held, obs
            rows = [{"right": p} for p in poses]
            batch, held = motion.batch(rows, obs.arms, held)
            count = w.preview(batch)
            outcome = w.step(batch)
            assert outcome.executed_steps >= count
            obs = outcome.observation

        execute(
            [252, -220, 95, 0, 115, 90, 80],
            [None, -132, 46, None, None, None, None],
            [None, None, None, None, None, None, 40],
            [None, None, 105, None, None, None, None],
        )
        lifted = w.obs.step
        execute(
            [None, None, 190, None, None, None, None],
            [175, -110, None, 0, 115, 110, None],
            [95, -85, None, None, None, 125, None],
            [10, -64, None, None, None, 140, None],
        )
        assert held["right"] == 40 and obs.arms["right"].carriage_mm > 50
        assert b.data.xipos[b.item_bid, 2] > 0.17
        start, end = trace.contacts["right_both_pads"][-1]
        assert start <= lifted and end == w.obs.step
        execute([None, None, None, None, None, None, 89])
        assert trace.contacts["right_pad_item"][-1][1] < w.obs.step
        assert bounds(b)["inside"]
        grade = w.rpc_finalize()
        assert grade["safety_passed"] and not grade["task_success"]  # no return to rest
    finally:
        w.close()


def test_calibration_store_isolated_atomic_and_cancellable(tmp_path):
    from examples.real2sim.console.server import CalibrationStore

    waiting, proceed = threading.Event(), threading.Event()

    def measure(task, progress, checkpoint):
        progress(0, 2, "测量")
        progress(1, 2, {"side": "left"})
        if waiting.is_set():
            proceed.set()
            for _ in range(200):
                checkpoint()
                threading.Event().wait(0.01)
            raise AssertionError("missing cancellation")
        return {"signature": "fixture", "quality": {"ok": 1}}

    def finished():
        for _ in range(200):
            data = store.read("a")
            if not data.get("running"):
                return data
            threading.Event().wait(0.01)
        pytest.fail("calibration did not stop")

    store = CalibrationStore({"a": 1, "b": 2}, tmp_path, measure)
    store.control("a")
    first = finished()
    assert "trace" not in first
    revision = first["revision"]
    assert store.read("a", first["job_id"], 1)["trace"] == []
    assert "trace" not in store.resolve("a", revision)
    assert store.resolve("a", revision)["scene"] == "a"
    with pytest.raises(ValueError):
        store.resolve("b", revision)
    with pytest.raises(ValueError):
        store.resolve("a", "stale")
    waiting.set()
    store.control("a")
    assert proceed.wait(2)
    progress = store.read("a", first["job_id"], 1)
    assert progress["start"] == 0 and progress["trace"] == [{"side": "left"}]
    assert progress["done"] == 1 and "trace" not in store.read("b", None, 0)
    with pytest.raises(ValueError):
        store.control("b")
    store.control("a", stop=True)
    assert finished()["revision"] == revision
    assert store.read("a", progress["job_id"], 0)["trace"] == progress["trace"]


def test_program_uses_read_only_measurements_and_rejects_missing_values():
    from examples.real2sim.console.program import compile_steps

    arms = {"left": [1] * 7}
    readings = {"left_plus": [0.8, None, 1, 1, 1, 1, 1]}
    moves = compile_steps("shift(left=[8/left_plus[0],0,0])", arms, 89, readings)
    assert moves[0]["left"][0] == 11
    for source in ("left_plus = 9", "grip(left=left_plus[1])", "grip(left_plus=2)"):
        with pytest.raises(ValueError):
            compile_steps(source, arms, 89, readings)


def test_notebook_reuses_one_port_and_defers_upgrade_until_settled(
    tmp_path, monkeypatch
):
    from examples.real2sim.console import lab, server

    catalog = {"models": {}, "views": {}, "scenes": {}}
    job = SimpleNamespace(job={})
    session = Session(None)
    path = tmp_path / "handoff.json"
    with server.create_server(0, catalog, session, None, None, job, path) as backend:
        port = backend.server_port
        thread = threading.Thread(target=backend.serve_forever, args=(0.01,))
        thread.start()
        try:
            lab.ensure(port)
            assert lab.request(port, "/config")["console_id"] == catalog["console_id"]
            assert "error" in lab.request(port, "/_sync", {"workspace": "other"})
            monkeypatch.setattr(server, "revision", lambda: "changed")
            for state in ("running", "paused", "stopping"):
                session.state = state
                lab.ensure(port)
                assert session.state == state and not backend.restarting
            session.state = "finished"
            job.job["running"] = True
            lab.ensure(port)
            assert not backend.restarting and not path.exists()
            job.job.clear()
            session.id = 7
            session.selection = {"instruction": "保持直立"}
            session.events = [{"kind": "frame", "step": i} for i in range(97)]
            result = lab.request(port, "/_sync", {"workspace": str(lab.HERE)})
            assert result["state"] == "updating"
        finally:
            backend.shutdown()
            thread.join(timeout=2)
    assert backend.restarting
    restored = Session(None)
    restored.restore(path)
    assert restored.read() == session.read()
    assert restored.events == session.events and not path.exists()


def test_notebook_does_not_scan_or_replace_an_occupied_port(monkeypatch):
    from examples.real2sim.console import lab

    calls = []

    def foreign(port, url):
        calls.append((port, url))
        return {"name": "another app"}

    monkeypatch.setattr(lab, "request", foreign)
    with pytest.raises(RuntimeError, match="占用"):
        lab.ensure(lab.PORT)
    assert calls == [(lab.PORT, "/config")]
