"""Interactive control must work from observations alone, with no probe or task oracle."""

from types import SimpleNamespace

import pytest

from examples.real2sim.console import episode, stations
from wmllm.api.types import ArmState, CameraFrame, Observation, StepOutcome, TaskSpec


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
