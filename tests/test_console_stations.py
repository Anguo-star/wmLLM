"""Interactive control must work from observations alone, with no probe or task oracle."""

from threading import Event
from types import SimpleNamespace

import pytest

from wmllm.api.types import ArmState, CameraFrame, Observation, StepOutcome, TaskSpec
from wmllm.workflow.native import episode, stations


def observation(step, z):
    return Observation(
        step,
        frames=tuple(
            CameraFrame(k, image_base64=k + str(step)) for k in ("cam_high", "hidden")
        ),
        arms={"left": ArmState((5, 10, z), (0, 0, 0, 1), 32)},
        extra={"world_state": "hidden"},
    )


def simulate(monkeypatch, commands, results, programming=False):
    messages, events, sent = [], [], []
    task = TaskSpec("example", "默认目标", "bimanual_code")

    def step(batch):
        sent.append(batch)
        return next(results)

    def generate(request):
        messages.append(request[0]["content"])
        if "请检查任务是否完成" in str(messages[-1]):
            yield "结果 无法确认\n原因 缺少证据"
        else:
            yield "观察 比对\n预期 试动\n动作 " + next(commands)

    def emit(kind, **data):
        events.append((kind, data))

    env = SimpleNamespace(
        reset=lambda _: observation(0, 100), step=step, close=lambda: None
    )
    monkeypatch.setattr(stations, "create_env", lambda *a, **k: env)
    episode.run(
        task,
        "自定义目标",
        SimpleNamespace(generate=generate),
        emit,
        lambda: None,
        1,
        views=["cam_high"],
        programming=programming,
    )
    assert events[-1][1]["label"] == "无法确认"
    assert all(
        v not in str(messages)
        for v in (
            "hidden",
            "默认目标",
            "world_state",
            "物体起初",
            "桌面约",
            "停放关节角",
            "逆解失败，整段不动",
        )
    )
    return messages, [e for k, e in events if k == "feedback"], sent


def test_partial_execution_and_correction_without_calibration(monkeypatch):
    first = '{"left":[null,null,105,null,null,null,null]}'
    second = first.replace("105", "115")
    commands = iter([f"[{first},{second}]", f"[{first}]", "stop"])
    results = iter(
        [
            StepOutcome(observation(1, 104), 1, terminated=True, success=True),
            StepOutcome(
                observation(1, 104), 0, terminated=True, execution_error="不可达"
            ),
            StepOutcome(observation(2, 105), 1),
        ]
    )
    messages, fb, sent = simulate(monkeypatch, commands, results)
    assert [b.steps[0]["left"][0].value for b in sent] == [5, 11, 1]
    assert fb[0]["ticks"] == 1 and "第 2 个目标点" in fb[0]["error"]
    assert fb[0]["delta"]["left"] == [0, 0, 4]
    assert fb[0]["error_mm"]["left"] == [None, None, 1]
    assert "不可达" in str(messages[1])
    for i in (1, 2):
        images = [
            v["image_url"]["url"].split(",")[1]
            for v in messages[i]
            if v["type"] == "image_url"
        ]
        assert images == [f"cam_high{i - 1}", f"cam_high{i}"]


def test_program_requires_explicit_run_and_only_promises_format_check(monkeypatch):
    commands = iter(["plan\nshift(left=[0,0,2])", "run", "stop"])
    messages, fb, sent = simulate(
        monkeypatch, commands, iter([StepOutcome(observation(1, 102), 1)]), True
    )
    assert fb[0]["ticks"] == 0 and "未验证可达性" in fb[0]["preview"]
    assert len(sent) == 1 and fb[1]["delta"]["left"] == [0, 0, 2]
    assert "上次实际动作前" not in str(messages[1])


def test_no_fake_calibration_or_packaged_controller():
    t = TaskSpec("example", "目标", "robotwin")
    assert not stations.scene_info(t)["probe"]
    with pytest.raises(ValueError, match="标定"):
        episode.run(t, t.instruction, object(), None, None, 1, profile={})
    p = TaskSpec("case", "目标", "inspatio_mujoco", init_kwargs={"batch": "extra"})
    with pytest.raises(ValueError, match="已有策略"):
        episode.run(p, p.instruction, None, None, None, 1, policy="upright")


def test_dry_run_does_not_erase_refusals_or_trigger_a_pause(monkeypatch):
    move = '[{"left":[null,null,110,null,null,null,null]}]'
    commands = iter([move, move, "check " + move, move, "stop"])
    results = iter(
        [
            StepOutcome(observation(i, 100), 0, execution_error="不可达")
            for i in range(1, 4)
        ]
    )
    _, feedback, sent = simulate(monkeypatch, commands, results)
    assert len(sent) == 3
    assert [v["hold"] for v in feedback] == [False, False, False, True, False]
    assert [v["step"] for v in feedback] == [1, 2, 2, 3, 3]


@pytest.mark.parametrize(
    "case",
    [
        "accept",
        "late",
        "pause",
        "hint",
        "partial",
        "offset",
        "closed",
        "recheck",
        "carrying",
        "glitch",
        "stale",
        "invalid",
    ],
)
def test_inflight_observation_and_guarded_handover(monkeypatch, case):
    from apps.console.server import Session

    session = Session(None)
    session.state = "running"
    session.selection = {"model": "api", "rounds": 2}
    started, release = Event(), Event()
    seen, moves = [], []

    def step(batch):
        moves.append(batch.steps[0]["left"][0].value)
        i = len(moves)
        if i == 2:
            # The second motion and the live prediction must overlap.
            if case not in ("stale", "glitch"):
                assert started.wait(3)
            if case == "hint":
                session.control("hint", {"id": 0, "hint": "取消后续移动"})
            if case == "pause":
                session.control("pause", {"id": 0})
                session.control("resume", {"id": 0})
            if case == "partial":
                return StepOutcome(observation(1, 105), 0, execution_error="不可达")
            return StepOutcome(observation(i, 120 if case == "offset" else 109), 1)
        obs = observation(i, 100 + 5 * i)
        if case == "glitch":
            obs.arms["left"] = ArmState((5, 10, 105), (0, 0, 0, 1), 28)
        if case == "stale":
            obs = Observation(
                1,
                (CameraFrame("cam_high", image_base64="cam_high1", timestamp_s=0.1),),
                obs.arms,
            )
        return StepOutcome(obs, 1)

    def generate(req):
        text = str(req)
        seen.append(text)
        if "请检查任务是否完成" in text:
            yield "结果 无法确认\n原因 只测试接续"
            return
        if "全双工预判" in text:
            started.set()
            if case == "late":
                release.wait(5)
            grip = 10 if case == "closed" else "null"
            mode = {"recheck": "复看", "carrying": "持物"}.get(case, "空载")
            action = f'[{{"left":[null,null,115,null,null,null,{grip}]}}]'
            if case == "invalid":
                action = "[]"
            yield f"观察 提前候选\n预期 空载\n动作 {action}\n接续 {mode}"
        elif len(seen) == 1:
            yield (
                '观察 起点\n预期 上移\n动作 [{"left":[null,null,105,null,null,null,null]},'
                '{"left":[null,null,110,null,null,null,null]}]'
            )
        else:
            yield "观察 新画面\n预期 停止\n动作 stop"

    env = SimpleNamespace(
        reset=lambda _: observation(0, 100), step=step, close=lambda: None
    )
    monkeypatch.setattr(stations, "create_env", lambda *a, **k: env)
    try:
        episode.run(
            TaskSpec("example", "正常移动", "bimanual_code"),
            "移到目标",
            SimpleNamespace(generate=generate),
            session.emit,
            session.checkpoint,
            1,
            execution="duplex",
            delay_ms=0 if case == "late" else 2000,
            views=["cam_high"],
            rounds=2,
            revision=session.version,
        )
    finally:
        release.set()
    events = [e for e in session.events if e["kind"] == "duplex"]
    assert events[0]["sides"] is None
    if case in ("stale", "glitch"):
        assert events[0]["status"] == "skipped"
        if case == "glitch":
            assert "途中变化" in events[0]["reason"] and "途中变化" in seen[1]
        assert not started.is_set() and "cam_high2" in seen[1]
        return
    assert "cam_high1" in seen[1] and "cam_high2" not in seen[1]
    assert "world_state" not in seen[1] and "hidden" not in seen[1]
    assert events[0]["status"] == "started" and events[0]["step"] == 1
    if case == "accept":
        assert [e["status"] for e in events] == ["started", "ready", "used"]
        assert moves == [
            5,
            5,
            6,
        ]  # The last move starts at measured 109, not commanded 110.
        assert len(seen) == 3  # Two decisions and one review.
    elif case == "recheck":
        assert events[-1]["status"] == "review" and events[-1]["mode"] == "复看"
        assert "cam_high2" in seen[2] and "在途草稿" in seen[2]
        assert "115" in seen[2] and moves == [5, 5]
        assert "在途草稿" not in seen[-1]  # The draft is never execution history.
    else:
        assert events[-1]["status"] == "discarded"
        assert moves == [5, 5]
        assert len(seen) == 4 and "提前候选" not in seen[2]
        if case == "carrying":
            assert "无接触读数" in events[-1]["reason"]
        if case == "hint":
            assert "取消后续移动" in seen[2]
        if case == "late":
            assert events[-1]["wait_ms"] == 0
            assert "时限" in events[-1]["reason"]


def test_timing_is_explicit_and_cannot_bypass_model_control():
    from apps.console import server
    from wmllm.workflow.native import duplex

    assert duplex.trigger(64, 40) == 38
    assert duplex.trigger(1, 40) is None
    assert duplex.trigger(2, 99) == duplex.trigger(2, 1) == 1
    for args in (
        {"overlap": True},
        {"overlap": 0},
        {"overlap": 100},
        {"delay_ms": -1},
        {"delay_ms": 0.5},
        {"delay_ms": duplex.MAX_DELAY_MS + 1},
        {"execution": "unknown"},
        {"execution": "duplex", "programming": True},
        {"execution": "duplex", "model": "script"},
    ):
        with pytest.raises(ValueError):
            server.configure_mode({"model": "api", **args}, {})

    session = server.Session(None)
    session.state = "running"
    session.emit("turn", number=1)
    version = session.version()
    session.control("pause", {"id": 0})
    session.control("resume", {"id": 0})
    assert session.emit("action", name="old", expected_revision=version) == -1
    assert not any(e["kind"] == "action" for e in session.events)
