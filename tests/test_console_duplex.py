"""Continuation requires compatible measurements, not task or object identifiers."""

import json
from types import SimpleNamespace

import pytest

from examples.real2sim.console import duplex


def pose(gap, angle=0):
    return {"right": [0, 0, 200, 0, 0, angle, gap]}


def both(first, last):
    return {"right_pad_item": [[first, last]], "right_both_pads": [[first, last]]}


def test_grip_is_measured_across_the_boundary_and_every_tick():
    start, held = pose(53), {"right": 40}
    grip = duplex.Grip(start, held, [pose(None)], 10, both(7, 10), 89)
    grip.observe({"right": 0.0529}, scale=1000)
    assert grip.sides == ["right"]
    assert not grip.check(both(11, 30), 30, pose(52.9), held)
    assert not grip.authorize("持物", [pose(None)], held)
    assert grip.authorize("空载", [pose(None)], held)
    assert grip.authorize("持物", [pose(75), pose(40)], held)
    assert not grip.authorize("复看", [pose(75)], held)
    assert not duplex.check_pose(pose(53, 179), held, pose(53, -179), grip.sides)
    assert duplex.check_pose(pose(53, 179), held, pose(53, -177), grip.sides)
    assert duplex.check_pose(pose(53), held, pose(53))
    grip.observe({"right": 49})
    grip.observe({"right": 53})
    assert "途中变化" in grip.check(both(11, 30), 30, pose(53), held)


@pytest.mark.parametrize(
    "changes",
    [
        {"right_both_pads": [[11, 19], [21, 30]]},  # Lost and regained.
        {"right_both_pads": [[12, 30]]},  # First sample already discontinuous.
        {"right_both_pads": [[11, 29]]},  # Lost during settling.
        {"right_both_pads": []},
        {"left_pad_item": [[15, 16]]},
        {"item_table": [[20, 20]]},
        {"arm_table": [[15, 15]]},
        {"item_bin": [[29, 30]]},
    ],
)
def test_single_gap_or_unexpected_contact_invalidates_carry(changes):
    held = {"right": 40}
    grip = duplex.Grip(
        {**pose(53), "left": [0] * 7}, held, [pose(None)], 10, both(7, 10), 89
    )
    assert grip.check({**both(11, 30), **changes}, 30, grip.start, held)


def test_closing_and_releasing_always_require_a_fresh_decision():
    held = {"right": 40}
    close = duplex.Grip(pose(80), {"right": 80}, [pose(40)], 10, {}, 89)
    assert "抓空" in close.check({}, 30, pose(40), held)
    assert close.check({"right_pad_item": [[20, 30]]}, 30, pose(53), held)
    assert not close.check(both(20, 30), 30, pose(53), held)
    release = duplex.Grip(pose(53), held, [pose(80)], 10, both(7, 10), 89)
    assert release.check(both(11, 30), 30, pose(80), {"right": 80})
    assert not release.check(both(11, 18), 30, pose(80), {"right": 80})
    for grip in close, release:
        for mode in "空载", "持物", None:
            assert grip.authorize(mode, [pose(None)], held)
        assert not grip.authorize("复看", [pose(None)], held)


def test_unknown_contact_sensor_cannot_claim_a_grasp_or_infer_a_release():
    held = {"right": 40}
    grip = duplex.Grip(pose(40), held, [pose(None)], 10, None, 44)
    assert grip.sides is None
    assert grip.authorize("空载", [pose(None)], held)
    assert grip.authorize("持物", [pose(None)], held)
    assert not grip.authorize("复看", [pose(None)], held)


def test_changed_or_missing_view_cannot_support_a_handover():
    previous = {"views": {"a": "a"}, "step": 1}
    frame = {"views": {"b": "b"}, "step": 2, "images": {"b": "new"}}
    assert not duplex.updated(frame, previous)
    frame.update(views=previous["views"], images={"a": ""})
    assert not duplex.updated(frame, previous)


def test_unknown_contact_sensor_reopens_empty_motion_only_with_full_aperture():
    held = {"right": 44}
    for gap in (41, 42, 44):
        grip = duplex.Grip(pose(gap), held, [pose(None)], 10, None, 44)
        assert bool(grip.authorize("空载", [pose(None)], held)) == (gap == 41)
        assert grip.authorize("持物", [pose(None)], held)
    grip = duplex.Grip(pose(42), held, [pose(None)], 10, None, 44)
    grip.observe({"right": 41})
    assert grip.authorize("空载", [pose(None)], held)


def test_equal_rotations_can_still_disagree_after_a_partial_angle_update():
    expected = {"right": [0, 0, 200, 0, 90, 0, 40]}
    actual = {"right": [0, 0, 200, 180, 90, 180, 40]}
    assert not duplex.check_pose(expected, {}, actual)
    assert duplex.check_angles(expected, actual, [{"right": [None] * 5 + [5, None]}])
    assert not duplex.check_angles(expected, actual, [pose(None, 5)])


def test_residual_touch_after_release_needs_review_without_claiming_a_drop():
    held = {"right": 89}
    grip = duplex.Grip(
        pose(89), held, [pose(None)], 10, {"right_pad_item": [[9, 10]]}, 89
    )
    assert not grip.check({}, 30, pose(89), held)
    assert grip.authorize("空载", [pose(None)], held)
    assert not grip.authorize("复看", [pose(None)], held)


def test_piper_handover_on_measured_contacts():
    """Fixed model replies exercise scheduling with live MuJoCo contacts."""
    pytest.importorskip("r2s2r")
    from examples.real2sim.console import episode
    from wmllm.env.inspatio import task_dir

    if not (task_dir() / "task_contract.yaml").is_file():
        pytest.skip("optional PiPER task")
    task = episode.scenes(None)["piper_retail@v1/obj_000010-right"]

    def command(*poses):
        return json.dumps([{"right": p} for p in poses])

    approach = command(
        [252, -220, 95, 0, 115, 90, 80], [None, -132, 46, None, None, None, None]
    )
    close = command([None] * 6 + [40])
    lift = command([None, None, 105, None, None, None, None])
    carry = command([None, None, 115, None, None, None, None])
    release = command([None] * 6 + [89])
    draft = command([None, None, 170, None, None, None, None])
    replies = iter(
        [
            (approach, None),
            (draft, "复看"),
            (close, None),
            (draft, "复看"),
            (lift, None),
            (carry, "持物"),
            (release, "复看"),
            (release, None),
            (draft, "复看"),
            ("stop", None),
        ]
    )
    events = []

    def generate(request):
        prompt = str(request)
        if "请检查任务是否完成" in prompt:
            yield "结果 无法确认\n原因 仅检查接续"
            return
        action, mode = next(replies)
        assert ("全双工预判" in prompt) == bool(mode)
        yield f"观察 实测\n预期 测试\n动作 {action}" + (
            f"\n接续 {mode}" if mode else ""
        )

    def emit(kind, **data):
        if kind in ("action", "duplex", "feedback"):
            events.append(dict(kind=kind, **data))

    episode.run(
        task,
        "检查夹爪",
        SimpleNamespace(generate=generate),
        emit,
        lambda: None,
        500,
        views=["right_wrist"],
        execution="duplex",
        rounds=6,
    )
    assert [e["name"] for e in events if e["kind"] == "action"] == [
        approach,
        close,
        lift,
        carry,
        release,
        "stop",
    ]
    handoffs = [e for e in events if e.get("status") in ("review", "used", "discarded")]
    assert [e["status"] for e in handoffs] == [
        "review",
        "review",
        "used",
        "review",
        "review",
    ]
    assert handoffs[2]["mode"] == "持物" and handoffs[2]["sides"] == ["right"]
    assert handoffs[4]["sides"] == []
    measured = [e for e in events if e["kind"] == "feedback"]
    assert (
        measured[2]["actual"]["right"][6] > 50
        and measured[2]["command_mm"]["right"] == 40
    )
