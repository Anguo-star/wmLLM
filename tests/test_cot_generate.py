"""Offline contract, causal firewall, billing and supervised-view regression tests."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wmllm.agent.backends import InvokeResult, TokenUsage
from wmllm.agent.backends.invoke import validate_request_messages_and_frames
from wmllm.api.protocol import (
    EefDeltaProtocol,
    ParseError,
    compose_arm_step,
    euler_xyz_to_quat_xyzw,
    quat_xyzw_to_euler_xyz,
    resolve_gripper_carriage_mm,
    validate_execution_feedback,
)
from wmllm.api.types import ArmState, Observation, ParsedCommand, TaskSpec, ThinkMode
from wmllm.dataset.cot import generate, pipeline
from wmllm.dataset.cot.annotate.generate import build_request, decide
from wmllm.dataset.cot.audit.generate import distribution_summary, summarize
from wmllm.dataset.cot.core.contracts import BudgetExceededError
from wmllm.dataset.cot.validation.generate import (
    CATEGORIES,
    GRASP_GUIDANCE,
    HOLDOUT,
    LEGACY_V1,
    TEACHER_GUIDANCE,
    check_layouts,
    classify_trajectory,
    compact,
    contains_template_jargon,
    measured_outcome,
    parse_teacher_reply,
    prediction_metrics,
    protocol_for,
    validate_forward_think,
)
from wmllm.dataset.fineart_fast import CAMERAS
from wmllm.env.guard import EnvGuard
from wmllm.loss.num_loss_targets import action_numbers
from wmllm.reward.causal_trace import _check_carriage_bounds

REASON = (
    "The left jaws straddle the block at 2.4 cm width. With the hand above the rim, "
    "moving across first would hit the wall. If the gap increases by 4 cm to 6.4 cm, "
    "the block can settle before the hand withdraws. I will check clearance of both arms. "
)
THINK = "<think>\n" + REASON * 4 + "</think>\n\n"
PARAGRAPHS = {
    "state_and_feedback_check": "The left wrist shows the block centered over the bin.",
    "counterfactual_risk_analysis": "Retracting with closed jaws might drag it across the rim.",
    "step_by_step_rollout": "Open the fingers while keeping both arms still.",
    "horizon_decision": "A fresh view can confirm release.",
}
BODY = '{"subtask":"Release","action":{"left_gripper":{"width":4.4}}}'
OK = {"status": "ok", "planned_steps": 1, "executed_steps": 1, "skipped_steps": 0}
ERROR = {
    "status": "error",
    "planned_steps": 1,
    "executed_steps": 0,
    "skipped_steps": 1,
    "failed_arms": ["left"],
}


def test_quaternion_math_against_scipy_xyz_including_both_poles():
    rng = np.random.default_rng(61004)
    angles = rng.uniform(-math.pi, math.pi, size=(500, 3))
    angles[:, 1] = np.tile([-1, 1], 250) * (
        np.pi / 2 + np.repeat(np.r_[0, np.geomspace(1e-15, 1e-3, 249)], 2)
    )
    rotations = Rotation.from_euler("xyz", angles)
    quats = rotations.as_quat()
    assert np.max(np.abs(quats - [euler_xyz_to_quat_xyzw(a) for a in angles])) < 1e-12
    values = np.vstack((quats, Rotation.random(500, random_state=rng).as_quat()))
    with pytest.warns(UserWarning, match="Gimbal lock"):
        expected = Rotation.from_quat(values).as_euler("xyz")
    actual = np.array([quat_xyzw_to_euler_xyz(tuple(q)) for q in values])
    assert np.max(np.abs(actual - expected)) < 1e-12
    with pytest.raises(ValueError):
        quat_xyzw_to_euler_xyz([0] * 4)


@pytest.mark.parametrize("k,kind", [(1, "actions"), (8, "actions"), (6, "rollout"), (24, "rollout")])
def test_long_horizon_loss_numbers_and_signs(k, kind):
    actions = [
        {"left_arm": {"x": -i, "yaw": 0.23}, "right_gripper": {"width": -1.2}} for i in range(1, k + 1)
    ]
    items = (
        actions
        if kind == "actions"
        else [{"action": a, "outcome": {"right_arm": {"x": 91.2}}} for a in actions]
    )
    raw = THINK + compact({"subtask": "Lift 88", kind: items})
    assert parse_teacher_reply(raw, request_mode=kind)["actions"] == actions
    matches = action_numbers(raw)
    assert [m[1] for m in matches] == [n for i in range(1, k + 1) for n in (str(-i), "0.23", "-1.2")]
    assert all(m.start(1) > raw.index("</think>") for m in matches)
    assert all(raw[m.start(1) : m.end(1)] == m[1] for m in matches)
    if k > 4:
        with pytest.raises(ParseError):
            EefDeltaProtocol(action_mode=kind).parse_response(raw, think_mode=ThinkMode.SLOW_FREE)
    protocol = EefDeltaProtocol(action_mode=kind, max_steps_per_turn=k)
    for mode in (ThinkMode.SLOW_FREE, ThinkMode.SLOW_SHORT):
        system = protocol.render_system(think_mode=mode)
        assert "Starting at S0" not in system and f"1 to {k}" in system
        assert system.endswith("Follow the task in the current user message.")
        assert len(protocol.parse_response(raw, think_mode=mode).steps) == k


@pytest.mark.parametrize("limit", [True, 0, -1, 25, 4.0])
def test_limit_types(limit):
    with pytest.raises(ValueError):
        EefDeltaProtocol(max_steps_per_turn=limit)


@pytest.mark.parametrize(
    "text",
    [
        BODY,
        "<think>short</think>\n\n" + BODY,
        THINK.rstrip() + BODY,
        THINK + BODY + "\n",
        THINK.replace("</think>", "") + BODY,
        THINK + THINK + BODY,
        THINK.replace("left", "<think>") + BODY,
        THINK.replace("left", "```") + BODY,
        THINK.replace("left", "failure_code") + BODY,
        THINK.replace("left", "reference_steps") + BODY,
        THINK.replace("left", "world_state") + BODY,
        THINK + BODY.replace("Release", "retained_grasp"),
        THINK + BODY.replace("4.4", "0"),
        THINK + BODY.replace("4.4", "8.9"),
        THINK + BODY.replace("4.4", "NaN"),
        THINK + BODY.replace("4.4", "true"),
        THINK + BODY.replace("4.4", '4.4,"width":1'),
        THINK + BODY.replace("4.4", " 4.4"),
        THINK + BODY.replace("width", "grip"),
        THINK + '{"subtask":"Lift","action":{"right_arm":{"z":31}}}',
        THINK + '{"subtask":"Lift","action":{"right_arm":{"roll":1.6}}}',
        THINK + '{"action":{},"subtask":"Lift"}',
        THINK + '{"subtask":"","action":{}}',
        THINK + '{"subtask":"Lift","actions":[{}]}',
        THINK + '{"subtask":"Lift","actions":[]}',
        THINK + compact({"subtask": "Lift", "actions": [{}] * 25}),
        THINK + '{"subtask":"Lift","actions":[{},{},{},{},{"unknown":{"y":1}}]}',
    ],
)
def test_reject_unsafe_or_malformed(text):
    with pytest.raises(ValueError):
        parse_teacher_reply(text)


def test_reasoning_still_requires_length_vocabulary_and_physical_grounding():
    sentence = "The left wrist maintains a steady height 5 cm above the raised bin rim during release. "
    assert parse_teacher_reply(f"<think>{sentence * 2}Pause.</think>\n\n{BODY}")
    for reason in (
        sentence + "Pause.",  # Shorter than 120 characters.
        sentence * 2,  # Only 14 distinct words.
        (
            "The current description appears consistent with every previous observation. "
            "A further review might help resolve any remaining uncertainty about the plan."
        ),
    ):
        with pytest.raises(ValueError, match="substantive"):
            parse_teacher_reply(f"<think>{reason}</think>\n\n{BODY}")


def test_private_fields_and_numeric_seeds_are_distinct_from_ordinary_english():
    ordinary = "The camera is no oracle. Use the table as ground truth to seed a pose estimate."
    assert parse_teacher_reply(THINK.replace(REASON, REASON + ordinary) + BODY)
    for private in (
        "seed = 42",
        "Seed:7",
        "61004",
        "13099",
        "10000",
        "privileged_state",
        "nominal_skills",
        "reference_steps",
        "state_hash",
        "held_by",
        "qpos",
        "qvel",
        "carriage_mm",
        "split_group_id",
        "a" * 64,
    ):
        with pytest.raises(ValueError, match="Private"):
            parse_teacher_reply(THINK.replace("left", private) + BODY)


def test_sim_camera_axes_and_pose_origins_in_both_prompts():
    from wmllm.dataset.cot.problem_bank import ALOHA
    from wmllm.dataset.cot.sim_adapters import get_sim_adapter

    panda = get_sim_adapter("libero")
    piper = get_sim_adapter("inspatio_mujoco")
    aloha = get_sim_adapter("robotwin", **ALOHA)
    assert "+x points down the image, +y points right and +z projects up" in panda.cameras["agentview"]
    assert "world +x points up the image, +y left and +z toward the lens" in panda.cameras["eye_in_hand"]
    assert "grip site between the fingers" in panda.reference_point
    assert "90 cm in the kitchen" in panda.frame
    assert "+y up and slightly right" in piper.cameras["front"]
    assert "pinch site between the fingers" in piper.reference_point
    assert "+y up and away, +z up and toward" in aloha.cameras["head_camera"]
    assert "12 cm ahead" in aloha.reference_point
    for side, axis in (("left", "0.043"), ("right", "0.050")):
        assert axis in piper.cameras[f"{side}_wrist"]
        assert "0.389 local +x" in aloha.cameras[f"{side}_camera"]
    for adapter in (panda, piper, aloha):
        assert "right-handed world frame" in adapter.frame
        for think_mode in (ThinkMode.FAST, ThinkMode.SLOW_FREE):
            system = adapter.protocol("actions", 16).render_system(think_mode=think_mode)
            for text in (adapter.frame, adapter.reference_point, *adapter.cameras.values()):
                assert text and text in system


def test_trossen_frame_and_camera_directions_in_both_prompts():
    protocol = protocol_for("rollout", 16)
    assert list(protocol.cameras) == [name for name, _ in CAMERAS]
    assert "+x points toward the top/depth" in protocol.cameras["cam_high"]
    assert (
        "looking along +x" in protocol.cameras["cam_low"]
        and "+z points image-up" in protocol.cameras["cam_low"]
    )
    for name in ("cam_high", "cam_low"):
        assert "+y (left arm side) points toward image-left" in protocol.cameras[name]
        assert "-y (right arm side) points toward image-right" in protocol.cameras[name]
    for side in ("left", "right"):
        assert f"mounted on the {side} gripper" in protocol.cameras[f"cam_{side}_wrist"]
    from wmllm.protocols.eef_delta.unified import render_unified_delta_system

    for mode in (ThinkMode.SLOW_FREE, ThinkMode.SLOW_SHORT, ThinkMode.FAST):
        system = protocol.render_system(think_mode=mode)
        expected = render_unified_delta_system(
            robot={
                "embodiment": protocol.embodiment,
                "arms": protocol.arms,
                "frame": protocol.frame,
                "reference_point": protocol.reference_point,
                "camera_rules": "Use the labeled views in the current turn.",
            },
            width=protocol.width_cm,
            cameras="\n".join(f"- {k}: {v}" for k, v in protocol.cameras.items()),
            task="Follow the task in the current user message.",
            think_mode="fast" if mode == ThinkMode.FAST else "cot",
        )
        assert system == expected.replace("1 to 4", "1 to 16")
        for fact in (
            "FineART Trossen dual-arm robot",
            "right-handed world frame",
            "tabletop at z=0",
            "right arm base is at (0, 0, 0)",
            "left arm base is at (0, 91.5, 0)",
            "+x points forward",
            "+y points left",
            "ee_gripper_link",
            "8.8 (open)",
            "62.5 cm radial reach",
            *protocol.cameras.values(),
        ):
            assert fact in system


@pytest.mark.parametrize(
    "bad",
    [
        {"left_arm": {"yaw": 1}},
        {"left_gripper": {"width": 0.05}},
        {"right_arm": {"x": 0}},
        {"right_arm": {}},
        {"right_arm": {"y": True}},
    ],
)
def test_late_rollout_outcome_validation(bad):
    pairs = [{"action": {}, "outcome": {}}] * 6 + [{"action": {}, "outcome": bad}]
    with pytest.raises(ValueError):
        parse_teacher_reply(
            THINK + compact({"rollout": pairs}), request_mode="rollout", include_subtask=False
        )


def test_hold_and_feedback_validation():
    assert parse_teacher_reply(THINK + '{"action":{}}', request_mode="fast", include_subtask=False)[
        "actions"
    ] == [{}]
    valid = {
        "status": "partial",
        "planned_steps": 24,
        "executed_steps": 9,
        "skipped_steps": 15,
        "measured_outcome": {},
    }
    assert validate_execution_feedback(valid) == valid
    arm = ArmState((0, 0, 0), (0, 0, 0, 1), 30)
    msg = EefDeltaProtocol(max_steps_per_turn=24).render_user(
        TaskSpec("a", "Lift"),
        Observation(0, (), dict.fromkeys(("left", "right"), arm)),
        turn=2,
        feedback=valid,
    )
    assert msg.count("Feedback: ") == 1 and compact(valid) in msg
    for change in (
        {"status": "ok"},
        {"status": "done"},
        {"planned_steps": 25, "executed_steps": 10},
        {"skipped_steps": True},
        {"failed_arms": ["left"] * 2},
        {"failed_arms": ["arm"]},
        {"executed_steps": 8},
        {"task_success": True},
        {"measured_outcome": {"right_arm": {"yaw": 1}}},
    ):
        with pytest.raises(ValueError):
            validate_execution_feedback({**valid, **change})


def test_grip_conversion_guard_reward_and_legacy():
    arm = ArmState((1, 2, 3), (0, 0, 0, 1), 40)
    guard = EnvGuard(SimpleNamespace(name="test"), clamp_gripper=True)
    guard._last_obs = Observation(0, (), {"left": arm})
    v4 = EefDeltaProtocol()
    for change, ok in ((2, False), (-8.8, True), (0.8, True)):
        batch = v4.parse_response(BODY.replace("4.4", str(change)))
        assert (guard._validate_batch(batch)[1] is None) is ok
        assert _check_carriage_bounds(batch, {"left": arm}) is ok
    assert resolve_gripper_carriage_mm(11, 0, ()) == 0
    assert resolve_gripper_carriage_mm(11, None, ()) == 11
    assert resolve_gripper_carriage_mm(11, 3, [ParsedCommand("grip", None, 0, "width_cm")]) == 3
    assert resolve_gripper_carriage_mm(11, 3, [ParsedCommand("grip", None, -2.2, "width_cm")]) == 0
    for delta in (4, -40):
        assert resolve_gripper_carriage_mm(40, 3, [ParsedCommand("grip", None, delta, "mm")]) == 40 + delta
    for delta in (5, -41):
        with pytest.raises(ValueError):
            resolve_gripper_carriage_mm(40, None, [ParsedCommand("grip", None, delta, "mm")])
    assert compose_arm_step(arm, (), commanded_carriage_mm=0).carriage_mm == 0


def test_half_up_metrics_and_missing_motion():
    before = {"left_arm": {"x": 1, "y": 2, "z": 3, "yaw": 0}, "right_gripper": {"width": 2.2}}
    after = {"left_arm": {"x": 1.05, "y": 1.95, "z": 3.049, "yaw": 1}, "right_gripper": {"width": 2.35}}
    assert measured_outcome(before, after) == {
        "left_arm": {"x": 0.1, "y": -0.1},
        "right_gripper": {"width": 0.2},
    }
    actual = [{"left_arm": {"x": 1.1}}]
    assert prediction_metrics([{}], [{}])["exact_0p1cm_match"]
    for value, expected in [(0.1, True), (1.7, True), (2.1, True), (2.2, False), (-1, False), (None, False)]:
        m = prediction_metrics([{"left_arm": {"x": value}} if value else {}], actual)
        assert m["tolerant_match"] is expected and not m["exact_0p1cm_match"]
    with pytest.raises(ValueError):
        prediction_metrics([{}], [])


def test_rollout_open_with_uncommanded_settling_and_direction_denominator():
    prediction = {"left_gripper": {"width": 4.4}}
    actual = {
        "left_gripper": {"width": 3.4},
        "left_arm": {"x": 0.3, "y": -0.1, "z": 0.6},
        "right_arm": {"z": -0.1},
    }
    assert prediction_metrics([prediction], [actual]) == {
        "exact_0p1cm_match": False,
        "tolerant_match": True,
        "max_abs_error_cm": 1.0,
        "direction_match_rate": 2 / 3,
    }
    assert prediction_metrics([actual], [actual])["exact_0p1cm_match"]


@pytest.mark.parametrize(
    "x,y,passes,rate",
    [
        (-0.1, 0.1, True, 1),
        (-0.2, 0.3, True, 1),
        (-0.3, 0.3, False, 0),
        (0, -0.4, True, 1),
        (0, -0.5, True, 0),
        (0.5, 0, True, 0),
        (0, 1.1, False, 0),
    ],
)
def test_rollout_direction_and_arm_limits(x, y, passes, rate):
    metrics = prediction_metrics(
        [{"right_arm": {"z": x}} if x else {}], [{"right_arm": {"z": y}} if y else {}]
    )
    assert metrics["tolerant_match"] is passes and metrics["direction_match_rate"] == rate


def test_rollout_contact_width_has_its_own_limit_on_each_step():
    def grip(width):
        return {"right_gripper": {"width": width}}

    for width, passes in [(-3.6, True), (-3.2, True), (-3.1, False)]:
        metrics = prediction_metrics([{}, grip(-5.2)], [{}, grip(width)])
        assert metrics["tolerant_match"] is passes
        assert metrics["max_abs_error_cm"] == pytest.approx(5.2 + width)
    assert not prediction_metrics([grip(0.3)], [grip(-0.3)])["tolerant_match"]
    assert not prediction_metrics([{}], [grip(1.3)])["tolerant_match"]
    assert not prediction_metrics([grip(-5.2)], [dict(grip(-3.6), left_arm={"x": 1.1})])["tolerant_match"]


def _observation():
    state = {
        f"{side}_arm": {"x": 10, "y": 20, "z": 30, "roll": 0, "pitch": 0, "yaw": 0, "qpos": "SECRET"}
        for side in ("left", "right")
    }
    state.update(left_gripper={"width": 2.4}, right_gripper={"width": 7.2}, world_state="SECRET")
    return {"state": state, "frames": {name: "ZmFrZQ==" for name, _ in CAMERAS}, "pair": "SECRET"}


def test_generate_v1_replays_original_segmented_transport():
    request, prompt, fast = build_request(
        "Release the blue block",
        _observation(),
        [],
        mode="action",
        limit=16,
        effort="medium",
        version=LEGACY_V1,
    )
    fields = [*PARAGRAPHS, "action_json"]
    assert request.schema == {
        "type": "object",
        "properties": {key: {"type": "string"} for key in fields},
        "required": fields,
        "additionalProperties": False,
    }
    for key in fields:
        assert f'"{key}"' in request.messages[0]["content"]
        assert all(key not in messages[0]["content"] for messages in (prompt, fast))
    body = BODY.replace("4.4", "4.40")
    data = {key: f" <think>\n{value}\n</think> " for key, value in reversed(PARAGRAPHS.items())}
    data["action_json"] = f"\n{body}  "
    attempts = []
    reply = decide(
        request, lambda _: InvokeResult(text=compact(data), data=data), attempts, mode="action", limit=16
    )
    expected = "<think>\n" + "\n".join(PARAGRAPHS.values()) + "\n</think>\n\n" + body
    assert attempts == [{"raw_text": expected, "repair": False}]
    assert reply["raw_text"] == expected


@pytest.mark.parametrize("field", PARAGRAPHS)
@pytest.mark.parametrize("empty", ["", " \n ", "<think> \n</think>"])
def test_generate_v1_empty_paragraph_retries_the_same_observation(field, empty):
    request, _, _ = build_request(
        "Release", _observation(), [], mode="action", limit=16, effort="medium", version=LEGACY_V1
    )
    seen, attempts = [], []

    def answer(req):
        seen.append(req)
        data = {**PARAGRAPHS, "action_json": BODY}
        if len(seen) == 1:
            data[field] = empty
        return InvokeResult(text=compact(data), data=data)

    reply = decide(request, answer, attempts, mode="action", limit=16)
    assert len(seen) == 2 and seen[0].frames == seen[1].frames
    assert seen[1].messages[1]["content"].startswith(seen[0].messages[1]["content"])
    assert field in attempts[0]["rejection"]
    assert attempts[1] == {"raw_text": reply["raw_text"], "repair": True}


@pytest.mark.parametrize("think", [REASON, f"<think>\n{REASON}\n</think>"])
def test_two_field_transport_reconstructs_training_text(think):
    request, _, _ = build_request("Release", _observation(), [], mode="action", limit=16, effort="medium")
    body = BODY.replace("4.4", "4.40")
    assert request.schema["required"] == ["think", "action_json"]
    assert not request.schema["additionalProperties"]
    data = {"think": f"  {think}\n", "action_json": f"\n{body}  "}
    attempts = []
    reply = decide(
        request, lambda _: InvokeResult(text=compact(data), data=data), attempts, mode="action", limit=16
    )
    expected = f"<think>\n{REASON.strip()}\n</think>\n\n{body}"
    assert attempts == [{"raw_text": expected, "repair": False}]
    assert reply == parse_teacher_reply(expected, request_mode="action")


def test_empty_think_repair_stays_out_of_training_messages():
    request, slow, fast = build_request("Release", _observation(), [], mode="action", limit=16, effort="medium")
    assert request.schema["properties"]["think"] == {"type": "string"}
    developer = request.messages[1]
    assert developer["role"] == "developer"
    assert 'Never leave "think" empty' in developer["content"]
    assert "1 to 3 paragraphs (at least 120 characters)" in developer["content"]
    seen, attempts = [], []

    def answer(req):
        seen.append(req)
        data = {"think": "" if len(seen) == 1 else REASON, "action_json": BODY}
        return InvokeResult(text=compact(data), data=data)

    decide(request, answer, attempts, mode="action", limit=16)
    assert attempts[0]["rejection"] == "Empty think field" and attempts[1]["repair"]
    assert seen[1].messages[:2] == request.messages[:2] and seen[1].frames == request.frames
    assert (
        'The "think" JSON string was empty; write 1 to 3 paragraphs (at least 120 characters) '
        'of grounded English physical reasoning inside "think" (without <think> tags).'
    ) in seen[1].messages[-1]["content"]
    assert "120 characters" not in repr((slow, fast))


@pytest.mark.parametrize(
    "data",
    [
        {**PARAGRAPHS, "action_json": BODY, "think": REASON},
        {**PARAGRAPHS, "action_json": BODY, "horizon_decision": None},
        {**PARAGRAPHS, "action_json": BODY, "step_by_step_rollout": "<think><think>Lift</think></think>"},
        {**PARAGRAPHS, "action_json": BODY, "counterfactual_risk_analysis": "reference_steps"},
        {"think": None, "action_json": BODY},
        {"think": REASON, "action_json": {}},
        {"think": REASON, "action_json": BODY, "reply": THINK + BODY},
        {"think": f"<think><think>{REASON}</think></think>", "action_json": BODY},
    ],
)
def test_invalid_transport_cannot_bypass_validation(data):
    request, _, _ = build_request("Release", _observation(), [], mode="action", limit=16, effort="medium")
    with pytest.raises(ValueError, match="invalid_teacher_reply"):
        decide(request, lambda _: InvokeResult(text=compact(data), data=data), [], mode="action", limit=16)


def test_frontier_white_list_and_same_observation_repair():
    history = [
        {
            "teacher_reply": "SECRET",
            "execution": {
                "step_records": [
                    {"action": {"left_arm": {"x": 3}}, "advanced": True, "target_state": "SECRET"},
                    {"action": {"left_arm": {"x": 22}}, "advanced": False},
                ],
                "feedback": dict(ERROR, planned_steps=2, executed_steps=1),
            },
        }
    ]
    request, prompt, fast = build_request(
        "Release the blue block", _observation(), history, mode="fast", limit=16, effort="medium"
    )
    assert [m["role"] for m in validate_request_messages_and_frames(request)] == [
        "system",
        "developer",
        "user",
    ]
    assert len(request.frames) == 4 and compact(prompt).count("<image>") == 4
    assert "SECRET" not in compact(prompt) + compact(fast)
    assert '"x":3' in prompt[1]["content"] and '"x":22' not in prompt[1]["content"]
    assert prompt[1]["content"].count("Feedback: ") == 1
    seen, attempts = [], []

    def answer(req):
        seen.append(req)
        return InvokeResult(
            text="",
            data={
                "think": "bad" if len(seen) == 1 else "The left arm stalled. " + REASON,
                "action_json": BODY,
            },
        )

    reply = decide(request, answer, attempts, mode="fast", limit=16)
    assert seen[1].messages[:2] == seen[0].messages[:2]
    assert seen[1].messages[-1]["content"].startswith(seen[0].messages[-1]["content"] + "\nCorrection 1")
    assert (
        seen[0].frames == seen[1].frames
        and len(attempts) == 2
        and reply["raw_text"] == f"<think>\nThe left arm stalled. {REASON.strip()}\n</think>\n\n{BODY}"
    )
    attempts = []
    with pytest.raises(ValueError):
        decide(request, lambda r: InvokeResult(text="bad"), attempts, mode="fast", limit=16)
    assert len(attempts) == 2
    for forbidden in ("stage_progress", "seed 61005", "Feedback: ok", "<image>"):
        with pytest.raises(ValueError):
            build_request(forbidden, _observation(), [], mode="fast", limit=16, effort="medium")
    history[0]["execution"]["feedback"]["hidden"] = "SECRET"
    with pytest.raises(ValueError):
        build_request("Lift", _observation(), history, mode="fast", limit=16, effort="medium")


@pytest.mark.parametrize("status", ["ok", "partial", "stalled", "error"])
def test_next_turn_only_renders_non_ok_receipts(status):
    receipt = (
        dict(OK, status=status)
        if status == "ok"
        else dict(ERROR, status=status, planned_steps=2, executed_steps=1)
    )
    first = {
        "scenario": "hold_and_pull",
        "start": "autonomous",
        "feedback_in": {},
        "teacher_reply": parse_teacher_reply(THINK + BODY),
        "execution": {"feedback": receipt, "step_records": [{"action": {}, "advanced": True}]},
    }
    request, prompt, fast = build_request(
        "Lift", _observation(), [first], mode="fast", limit=16, effort="medium"
    )
    incoming = {} if status == "ok" else receipt
    for messages in (request.messages, prompt, fast):
        user = messages[-1]["content"]
        assert "Executed prefix" in user and user.count("Feedback: ") == int(bool(incoming))
        if incoming:
            assert "Feedback: " + compact(incoming) in user
    last = dict(first, feedback_in=incoming, execution={"feedback": OK, "task_success": True})
    assert classify_trajectory([first, last]) == CATEGORIES[0 if status == "ok" else 2]
    last["feedback_in"] = receipt if status == "ok" else {}
    assert classify_trajectory([first, last]) == CATEGORIES[3]
    assert "feedback_mismatch" in last["eligibility"]["reasons"]


def test_layout_gate_and_permission(tmp_path):
    job = {"scenario": "hold_and_pull", "seed": 61004, "start": "autonomous", "request_mode": "actions"}
    keys = {str(i): f"{i:064x}" for i in HOLDOUT}
    hashes = {"hold_and_pull": {**keys, "61004": keys["13042"]}}
    with pytest.raises(ValueError, match="13042"):
        check_layouts([job], hashes)
    hashes["hold_and_pull"]["61004"] = "e" * 64
    hashes["hold_and_pull"]["61005"] = "e" * 64
    other = {**keys, "10001": "e" * 64}
    with pytest.raises(ValueError, match="dual_bin_sort s10001"):
        check_layouts([job], dict(hashes, dual_bin_sort=other))
    with pytest.raises(ValueError, match="Duplicate"):
        check_layouts([job, dict(job, seed=61005)], hashes)
    paired = [job, dict(job, request_mode="rollout"), dict(job, start="checkpoint_takeover")]
    assert check_layouts(paired, hashes) == ["e" * 64] * 3
    settings = {"model": "codex:gpt-6.3-astra", "jobs": [*paired, dict(job, id="replicate")]}
    for key, invalid in (
        ("allow_transport_reconnects", [1, "true"]),
        ("server_max_calls", [0, -1, True, 2.5]),
    ):
        for value in invalid:
            with pytest.raises(ValueError, match=key):
                generate.prepare({**settings, key: value}, preflight=False)
    prepared = generate.prepare(settings, preflight=False)
    assert [j["id"] for j in prepared["jobs"]] == [
        "hold_and_pull_s61004_autonomous_actions",
        "hold_and_pull_s61004_autonomous_rollout",
        "hold_and_pull_s61004_checkpoint_takeover_actions",
        "replicate",
    ]
    assert "id" not in job
    for other in (job, dict(job, id=prepared["jobs"][0]["id"]), dict(job, id=" "), dict(job, id=42)):
        with pytest.raises(ValueError, match="job id"):
            generate.prepare(dict(settings, jobs=[job, other]), preflight=False)
    with pytest.raises(ValueError, match="allow-models"):
        pipeline.run(
            {"steps": [{"id": "trial", "op": "generate", "model": "codex:gpt-6.3-astra", "jobs": [job]}]},
            tmp_path / "out",
        )
    assert not (tmp_path / "out").exists()
    for stage in ("export", "replay", "report"):
        assert not pipeline._step_uses_live_model("generate", {"stage": stage})
    assert pipeline._step_uses_live_model("generate", {})
    with pytest.raises(ValueError):
        generate.execute({"stage": "collect"}, tmp_path / "out")


@pytest.mark.parametrize("legacy_factory", [False, True])
def test_generate_transport_rotation(tmp_path, monkeypatch, legacy_factory):
    job = {"scenario": "hold_and_pull", "seed": 62162, "start": "autonomous", "request_mode": "actions"}
    options = generate.prepare(
        {
            "model": "codex:gpt-6.3-astra",
            "jobs": [job],
            "allow_transport_reconnects": True,
            "server_max_calls": 2,
        },
        preflight=False,
    )
    events = []

    def legacy(model, *, mode, effort, endpoint):
        return SimpleNamespace(
            backend="codex_app_server", mode=mode, invoke=events.append, close=lambda: events.append("close")
        )

    def factory(model, *, mode, effort, endpoint, allow_transport_reconnects):
        assert allow_transport_reconnects is True
        return legacy(model, mode=mode, effort=effort, endpoint=endpoint)

    def episode(env, options, job, layout, checkpoint, tracker):
        for index in range(3):
            checkpoint.inner.call(lambda client, i=index: client.invoke(i))
        return [{}]

    monkeypatch.setattr(generate, "_preflight", lambda opt: ["a" * 64])
    monkeypatch.setattr(generate, "simulator", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(generate, "_episode", episode)
    generate._collect(options, tmp_path, legacy if legacy_factory else factory)
    assert events == [0, 1, "close", 2, "close"]
    replay = generate.prepare({"stage": "replay", "source": tmp_path}, preflight=False)
    assert replay["allow_transport_reconnects"] is True and replay["server_max_calls"] == 2


@pytest.mark.parametrize("reconnect, error, count", [
    (True, "flagged as potentially violating our usage policy", 2),
    (False, "flagged as potentially violating our usage policy", 1),
    (True, "timeout", 1),
])
def test_collect_unmetered_isolation(reconnect, error, count):
    req, _, _ = build_request("Release", _observation(), [], mode="fast", limit=16, effort="medium")
    tracker = generate.CallBudget(
        {"max_calls": 300, "max_total_tokens": 60000, "allow_transport_reconnects": reconnect}
    )
    row = {"calls": []}

    def invoke(request):
        if tracker.live_calls == 0:
            raise RuntimeError(error)
        return InvokeResult(text="", usage=TokenUsage(input_tokens=9, output_tokens=1))

    checkpoint = SimpleNamespace(request_digest=lambda _: "digest", invoke=invoke, last_call_was_replay=False)
    args = {"row": row, "checkpoint": checkpoint, "tracker": tracker, "replay": False}
    if count == 1:
        with pytest.raises(RuntimeError, match=error):
            generate._invoke(req, **args)
        assert len(row["calls"]) == 1 and not tracker.stopped
    generate._invoke(req, **args)
    assert row["calls"][0]["unmetered"] and len(row["calls"]) == 2
    assert tracker.remaining == 298 and tracker.live_calls == 2
    assert tracker.live_total_tokens == 10 and tracker.unmetered_penalty_tokens == 15000
    assert tracker.in_flight_tokens == 0 and not tracker.stopped


def test_collect_unmetered_retry_only_once():
    req, _, _ = build_request("Release", _observation(), [], mode="fast", limit=16, effort="medium")
    tracker = generate.CallBudget(
        {"max_calls": 300, "max_total_tokens": 60000, "allow_transport_reconnects": True}
    )

    def reject(request):
        raise RuntimeError("flagged as potentially violating our usage policy")

    checkpoint = SimpleNamespace(request_digest=lambda _: "digest", invoke=reject)
    row = {"calls": []}
    with pytest.raises(RuntimeError, match="flagged"):
        generate._invoke(req, row=row, checkpoint=checkpoint, tracker=tracker, replay=False)
    assert len(row["calls"]) == tracker.unmetered_calls == 2
    assert tracker.remaining == 298 and not tracker.stopped
    assert tracker.unmetered_penalty_tokens == 30000 and tracker.live_total_tokens == 0


def test_collect_unmetered_caps():
    req, _, _ = build_request("Release", _observation(), [], mode="fast", limit=16, effort="medium")
    for calls, tokens, limit in [(99, 99999, 1), (200, 99999, 2), (1000, 999999, 8), (300, 15000, 1)]:
        tracker = generate.CallBudget({"max_calls": calls, "max_total_tokens": tokens})
        for _ in range(limit):
            assert not tracker.stopped
            tracker.record_failed_call("failed")
        assert tracker.stopped and tracker.live_total_tokens == 0
    tracker = generate.CallBudget({"max_calls": 300, "max_total_tokens": 15001})
    tracker.record_failed_call("failed")
    assert not tracker.stopped
    with pytest.raises(BudgetExceededError):
        tracker.reserve_before_call(req)


def test_dispatch_cap_and_token_gate():
    request, _, _ = build_request("Release", _observation(), [], mode="fast", limit=16, effort="medium")
    for calls, tokens in ((1, 99999), (10, 1000)):
        tracker = generate.CallBudget({"max_calls": calls, "max_total_tokens": tokens})
        reservation = tracker.reserve_before_call(request)
        tracker.settle(
            reservation,
            InvokeResult(text="", usage=TokenUsage(input_tokens=950, output_tokens=50)),
            replay=False,
            bound=None,
        )
        with pytest.raises(BudgetExceededError):
            tracker.reserve_before_call(request)


def test_category_masks_corrected_only_and_failure_inclusive_cost():
    rows = []
    for i, start in enumerate(
        (
            "autonomous",
            "checkpoint_takeover",
            "autonomous",
            "feedback_self_correction",
            "failure_recovery",
            "autonomous",
        )
    ):
        turn = {
            "episode_id": str(i),
            "injected_fault": False,
            "scenario": "hold_and_pull",
            "start": start,
            "feedback_in": {},
            "calls": [{"total_tokens": 100, "weighted_credits": 200, "attempts": 1}],
            "execution": {"task_success": True, "feedback": OK, "measured_outcomes": [{}]},
            "teacher_reply": parse_teacher_reply(THINK + BODY),
        }
        seq = [turn]
        if i in (2, 3):
            seq.insert(
                0,
                dict(
                    turn,
                    injected_fault=i == 3,
                    execution={"task_success": False, "feedback": ERROR},
                    teacher_reply=None if i == 3 else turn["teacher_reply"],
                    calls=[],
                ),
            )
            turn["feedback_in"] = ERROR
        if i == 5:
            turn["teacher_reply"] = {"kind": "rollout", "predicted_outcomes": [{"left_arm": {"x": 4}}]}
        expected = [0, 1, 2, 2, 3, 3][i]
        assert classify_trajectory(seq) == CATEGORIES[expected]
        assert [r["supervision"]["loss"] for r in seq] == [False] * (len(seq) - 1) + [i < 4]
        rows.extend(seq)
    assert distribution_summary(rows)["accepted"] == 4
    rows[-1]["batch"] = {"wall_seconds": 8, "unmetered_calls": 0}
    summary = summarize(rows)
    assert summary["per_accepted_trajectory"]["total_tokens"] == 150
    assert summary["per_accepted_trajectory"]["weighted_credits"] == 300
    assert summary["per_accepted_trajectory"]["wall_seconds"] == 2
    comparison = summary["posthoc_comparison"]
    assert comparison["per_accepted_trajectory"] == {
        "total_tokens": 150,
        "wall_seconds": 2,
        "weighted_credits": 300,
    }
    baselines = comparison["baselines"]
    assert baselines["A"]["tokens_per_recording"] == [130000, 260000]
    assert baselines["A"]["wall_seconds"] == [65, 70]
    assert baselines["A"]["wall_seconds_ratio"] == [round(2 / 70, 6), round(2 / 65, 6)]
    assert baselines["A"]["tokens_ratio"] == [round(150 / 260000, 6), round(150 / 130000, 6)]
    assert baselines["B_short"]["tokens_per_recording"] == [350000, 700000]
    assert baselines["B_long"]["tokens_per_recording"] == [3410000, 3410000]
    assert baselines["B_long"]["source"] == "docs/cot.html Fig. 1"
    for name in ("B_short", "B_long"):
        assert baselines[name]["wall_seconds_ratio"] is None
    for name in ("A", "B_short"):
        assert baselines[name]["estimated_credits_ratio"] is None
    low, high = baselines["B_long"]["estimated_credit_range_full_to_zero_cache"]
    assert baselines["B_long"]["estimated_credits_ratio"] == [round(300 / high, 6), round(300 / low, 6)]
    rows[-1]["batch"]["unmetered_calls"] = 1
    assert summarize(rows)["posthoc_comparison"]["baselines"]["A"]["tokens_ratio"] is None


@pytest.mark.parametrize(
    "leak",
    [
        "run_dual_bin_sort_s62107_failure_recovery_action",
        "part_Ｓ１２３４５６_more",
        "label_s1234_previous",
        "episo\u200bde_id",
        "cf_right_direct_unreachable",
        "ＱＰＯＳ",
        "MISSED_GRASP",
        "BASE_SLIPPED",
        "x_OTHER_FAILURE_CODE_y",
        "before_place",
        "second_skill",
        "close_pre_grasp",
        "braced_pre_pull",
        "underclosed_grasp",
        "unbraced_handle_grasp",
        "retained_socket_grasp",
        "underclosed_green_grasp",
        "prefix_steps",
        "drawer_open_cm",
        "teacher_end_to_end",
        "paired_recovery",
        "paired\ufeff_recovery",
        "c_observation",
    ],
)
def test_private_identifiers_in_free_text_and_subtask(leak):
    with pytest.raises(ValueError, match="Private"):
        parse_teacher_reply(THINK.replace("left", leak) + BODY)
    with pytest.raises(ValueError):
        parse_teacher_reply(THINK + BODY.replace("Release", leak))
    with pytest.raises(ValueError):
        build_request(f"Release {leak}", _observation(), [], mode="action", limit=16, effort="medium")


def test_units_ordinary_geometry_and_public_mechanism():
    from wmllm.dataset.cot.annotate.generate import SLOW
    from wmllm.dataset.cot.validation.generate import contains_private

    explanation = (
        "Use the wrist view to seed the estimate. The right arm must hold and pull. "
        "I keep x=21.62101 cm, roll=0.10000 rad and adjust the wrist by -0.13042 rad. "
        "If IK fails, I will realign x and y before closing both jaws."
    )
    assert parse_teacher_reply(THINK.replace(REASON, explanation) + BODY)
    new, slow, fast = build_request("Lift", _observation(), [], mode="actions", limit=16, effort="medium")
    old, old_slow, old_fast = build_request(
        "Lift", _observation(), [], mode="actions", limit=16, effort="medium", legacy=True
    )
    assert old.schema_name == "distill_control" and new.schema_name == "generate_control"
    assert slow[1] == old_slow[1] and fast[1] == old_fast[1]
    assert old_slow[0] != slow[0] and old_fast[0] != fast[0]
    for messages in (slow, fast):
        assert all(
            term not in messages[0]["content"]
            for term in (SLOW, TEACHER_GUIDANCE, GRASP_GUIDANCE, "Starting at S0", "IK rejection")
        )
    assert TEACHER_GUIDANCE in new.messages[0]["content"]
    assert GRASP_GUIDANCE in new.messages[0]["content"]
    for text in (SLOW, new.messages[0]["content"]):
        for term in (
            "1.8",
            "2.8",
            "0.0 cm",
            "<=1.2 cm",
            "4 to 6 cm",
            "current measured",
            "+-0.10 rad",
            "x and y",
        ):
            assert term in text
        assert not contains_private(text.replace("<image>", ""))


def test_batch1_recipe_and_family_validation():
    import json
    from collections import Counter
    from pathlib import Path

    from wmllm.dataset.cot.validation.generate import CHECKPOINTS, INTERVENTIONS

    (step,) = json.loads(Path("configs/data/cot/recipes/generate_batch1.yaml").read_bytes())["steps"]
    assert step.pop("op") == "generate" and step.pop("id") == "batch1"
    settings = generate.prepare(step, preflight=False)
    jobs = settings.pop("jobs")
    assert settings == {
        "model": "codex:gpt-6.3-astra",
        "effort": "medium",
        "stage": "collect",
        "workers": 8,
        "slots": 8,
        "initial_slots": 8,
        "allow_transport_reconnects": True,
        "server_max_calls": 6,
        "max_steps_per_turn": 16,
        "max_turns": 5,
        "max_calls": 280,
        "max_total_tokens": 1750000,
        "include_subtask": True,
    }
    assert len({j["seed"] for j in jobs}) == len(jobs) == 60
    for family, checkpoints in CHECKPOINTS.items():
        group = [j for j in jobs if j["scenario"] == family]
        assert Counter(j["start"] for j in group) == {
            "autonomous": 2,
            "checkpoint_takeover": 4,
            "failure_recovery": 4,
            "feedback_self_correction": 2,
        }
        assert {j["checkpoint"] for j in group if "checkpoint" in j} == set(checkpoints)
        assert {j["intervention"] for j in group if "intervention" in j} == {INTERVENTIONS[family][0]}
        for start in ("checkpoint_takeover", "failure_recovery"):
            assert {j["request_mode"] for j in group if j["start"] == start} == {
                "action",
                "actions",
                "rollout",
                "adaptive",
            }
        assert all(
            j.get("next_mode") == "adaptive" for j in group if j["request_mode"] in ("action", "rollout")
        )
        for key, options in [("checkpoint", CHECKPOINTS), ("intervention", INTERVENTIONS)]:
            job = next(j for j in group if key in j)
            wrong = next(x for values in options.values() for x in values if x not in options[family])
            with pytest.raises(ValueError):
                generate.prepare(dict(settings, jobs=[dict(job, **{key: wrong})]), preflight=False)


def test_collect_cli_resume_from(tmp_path, monkeypatch):
    from unittest.mock import Mock

    recipe = tmp_path / "collect.json"
    recipe.write_text(json.dumps({"steps": [{"op": "generate", "resume_from": "previous"}]}))
    prepare = Mock(return_value={})
    monkeypatch.setattr(generate, "prepare", prepare)
    monkeypatch.setattr(generate, "execute", lambda *a, **kw: None)
    args = ["collect", "--recipe", str(recipe), "--out", str(tmp_path / "out")]
    generate.main(args + ["--resume-from", str(tmp_path / "interrupted")])
    prepare.assert_called_once_with({"resume_from": tmp_path / "interrupted"})
    generate.main(args)
    prepare.assert_called_with({"resume_from": "previous"})


def test_yaml_preview_and_manifest_versions(tmp_path, monkeypatch, capsys):
    import json

    from wmllm.dataset.cot.validation.generate import LEGACY, VERSION

    monkeypatch.setattr(generate, "create_invoker", lambda *a, **k: pytest.fail("live model"))
    monkeypatch.setattr(generate, "_preflight", lambda opt: ["a" * 64])
    recipe = tmp_path / "test.yaml"
    recipe.write_text("""steps:
  - op: generate
    model: codex:gpt-6.3-astra
    jobs:
      - {scenario: hold_and_pull, seed: 62162, start: autonomous, request_mode: actions}
""")
    generate.main(["collect", "--recipe", str(recipe), "--preview"])
    assert json.loads(capsys.readouterr().out)["live_calls"] == 0
    captured = {}
    monkeypatch.setattr(generate, "execute", lambda options, *a, **k: captured.update(options))
    generate.main(
        ["collect", "--recipe", str(recipe), "--out", str(tmp_path), "--allow-transport-reconnects"]
    )
    assert captured["allow_transport_reconnects"] is True
    settings = {
        "stage": "collect",
        "model": "codex:gpt-6.3-astra",
        "jobs": [
            {"scenario": "hold_and_pull", "seed": 62162, "start": "autonomous", "request_mode": "actions"}
        ],
    }
    for extra, expected in (
        ({}, LEGACY),
        ({"version": LEGACY}, LEGACY),
        ({"version": LEGACY_V1}, LEGACY_V1),
        ({"version": VERSION}, VERSION),
    ):
        manifest = dict(settings=settings, backend="test", **extra)
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        replay = generate.prepare({"stage": "replay", "source": tmp_path}, preflight=False)
        assert replay["version"] == expected
        assert replay["allow_transport_reconnects"] is False and replay["server_max_calls"] == 6


@pytest.mark.parametrize(
    "phrase",
    [
        "S0",
        "S8",
        "S₈",
        "Ｓ８",
        "S_8",
        "S_K",
        "SK",
        "State 0",
        "Step 23:",
        "S\u200b8",
        "S\ufeff₈",
        "Both exterior views show",
        "In cam_high",
        "cam_right_wrist",
        "cam_left_wrist",
        "The overhead and low views show",
        "front and wrist views show",
        *PARAGRAPHS,
        "positive width increment",
        "negative aperture increments",
        "omitted fields",
        "compact control JSON",
        "markdown fences",
        "within the requested horizon",
        "A subsequent observation is needed",
        "Fresh observations are necessary",
        "A new observation will be required",
    ],
)
def test_template_gate(phrase):
    assert contains_template_jargon(phrase)
    with pytest.raises(ValueError):
        parse_teacher_reply(f"<think>{REASON}{phrase}</think>\n\n{BODY}")


def test_forward_context_and_grounding():
    good = (
        "The left jaws are 2.7 cm apart around the tube. Its far side is occluded, so raising it "
        "before moving 5.0 cm along -y would test whether it clears the table without slipping."
    )
    assert not contains_template_jargon(good)
    check = {"has_history": False, "has_feedback": False, "actions": [{}]}
    validate_forward_think(good, **check)
    for empty in ("No execution fault is reported", "No previous stall error", "Without reported fault"):
        with pytest.raises(ValueError, match="receipt"):
            validate_forward_think(good + " " + empty, **check)
        validate_forward_think(good + " " + empty, **dict(check, has_history=True))
    for boilerplate in (
        "preserve the current measured wrist attitudes",
        "wrist attitudes remain near their initial values",
    ):
        with pytest.raises(ValueError, match="wrist"):
            validate_forward_think(good + " " + boilerplate, **check)
        validate_forward_think(
            good + " " + boilerplate, **dict(check, actions=[{"left_arm": {"pitch": 0.1}}])
        )
    for bad in ("The receipt is clear.", "A change of 1 cm.", "The right gripper is closed."):
        with pytest.raises(ValueError, match="numeric"):
            validate_forward_think(bad, **check)
    check["has_feedback"] = True
    with pytest.raises(ValueError, match="Diagnose"):
        validate_forward_think(good, **check)
    validate_forward_think("The right arm stalled during descent. " + good, **check)


def test_rethink_request_is_independent_of_future_evidence_and_old_reasoning(tmp_path):
    from wmllm.dataset.cot.annotate.generate import build_rethink_request
    from wmllm.dataset.cot.plan_checkpoint import PlanCheckpoint
    from wmllm.dataset.cot.validation.generate import rethink_inputs

    control = '{"subtask":"Raise","actions":[{},{"left_arm":{"z":5.0}}]}'
    prior = {
        "episode_id": "a",
        "supervision": {"loss": False},
        "execution": {
            "step_records": [
                {"advanced": True, "action": {"left_arm": {"z": 3}}},
                {"advanced": False, "action": {"left_arm": {"z": 19}}},
            ]
        },
    }
    current = {
        "episode_id": "a",
        "instruction": "Raise the beam",
        "request_mode": "actions",
        "max_steps_per_turn": 16,
        "include_subtask": True,
        "supervision": {"loss": True},
        "feedback_in": ERROR,
        "observation": _observation(),
        "execution": {},
        "teacher_reply": {"raw_text": THINK + control},
    }
    checkpoint = PlanCheckpoint(
        SimpleNamespace(backend="local", mode="single_call"), tmp_path, None, (), None
    )

    def request():
        _, inputs = next(rethink_inputs([prior, current, {"SENTINEL": True}]))
        return build_rethink_request(**inputs, effort="medium")

    original = request()
    assert original.schema["required"] == ["think"] and not original.schema["additionalProperties"]
    current.update(stop_observation="SENTINEL", c_observation="SENTINEL", measured_outcomes="SENTINEL")
    current["execution"].update(measured_outcomes="SENTINEL", task_success="SENTINEL")
    current["teacher_reply"]["raw_text"] = "<think>SENTINEL</think>\n\n" + control
    prior["execution"].update(measured_outcomes="SENTINEL", task_success="SENTINEL")
    revised = request()
    assert checkpoint.request_digest(original) == checkpoint.request_digest(revised)
    assert "SENTINEL" not in repr(revised) and "SECRET" not in repr(revised)
    user = revised.messages[-1]["content"]
    assert control in user and '"z":3' in user and '"z":19' not in user and "Feedback:" in user
    current["teacher_reply"]["raw_text"] = THINK + control.replace("5.0", "5")
    assert checkpoint.request_digest(original) != checkpoint.request_digest(request())
    assert pipeline._step_uses_live_model("generate", {"stage": "rethink"})
    with pytest.raises(ValueError, match="allow-models"):
        generate.execute({"stage": "rethink"}, tmp_path / "blocked")


def test_posthoc_examples_use_only_confirmed_prefix_and_reviewed_mechanisms():
    from wmllm.dataset.cot.validation.generate import (
        assemble_posthoc_sft_example,
        contains_private,
    )

    path = Path("wmllm/dataset/cot/validation/posthoc_examples.json")
    examples = json.loads(path.read_bytes())
    assert {x["robot"] for x in examples} == {"robodojo", "fineart"}
    for example in examples:
        del example["label"], example["source"]
        record = example["record"]
        original = assemble_posthoc_sft_example(**example)
        system, user, answer = original["messages"]
        assert [m["role"] for m in original["messages"]] == ["system", "user", "assistant"]
        assert "Reason naturally" in system["content"] and GRASP_GUIDANCE not in system["content"]
        assert user["content"].count("<image>") == (3 if example["robot"] == "robodojo" else 4)
        body = answer["content"]
        assert not contains_template_jargon(body) and not contains_private(body)
        assert body.partition("</think>\n\n")[2] == example["action_json"]
        assert parse_teacher_reply(body, request_mode=next(reversed(json.loads(example["action_json"]))))
        record.update(result="SENTINEL", transition_reasoning="SENTINEL", memory_update="SENTINEL")
        record["prior_memory"].extend(
            [
                {"visible_step": 777, "text": "SENTINEL"},
                {"visible_frame": 999, "text": "SENTINEL"},
                {"visible_step": 1, "confirmed_step": 999, "text": "SENTINEL"},
                {"confirmed_frame": 1, "memory_status": "uncertain", "text": "SENTINEL"},
                {"text": "SENTINEL"},
            ]
        )
        assert assemble_posthoc_sft_example(**example) == original
        example["state"]["left_gripper"]["width"] = 3.6
        assert "3.6 cm" in assemble_posthoc_sft_example(**example)["messages"][-1]["content"]
        if "start_frame" in record:
            record["prior_memory"].append(
                {"confirmed_frame": record["start_frame"], "text": "Both hands have risen."}
            )
            assert (
                "Both hands have risen" in assemble_posthoc_sft_example(**example)["messages"][-1]["content"]
            )


def test_static_wire_prefix_and_clean_training_roles():
    from wmllm.dataset.cot.validation.generate import (
        LEGACY_DISTILL,
        RETHINK_TRANSPORT,
        TRANSPORT,
        build_rethink_request,
    )

    obs = _observation()
    prefix = protocol_for("actions", 16).render_system(think_mode=ThinkMode.SLOW_FREE)
    prefix += TEACHER_GUIDANCE + GRASP_GUIDANCE
    for mode in ("action", "actions", "adaptive", "rollout"):
        request, slow, fast = build_request("Release", obs, [], mode=mode, limit=16, effort="medium")
        assert request.messages[0]["content"].encode() == prefix.encode()
        assert request.messages[1]["role"] == "developer"
        assert request.messages[1]["content"].endswith(TRANSPORT)
        assert request.messages[2] == slow[1]
        for train in (slow, fast):
            assert [m["role"] for m in train] == ["system", "user"]
            assert TEACHER_GUIDANCE not in train[0]["content"]
    rethink = build_rethink_request(
        "Release", obs["state"], obs["frames"], [], {}, BODY, mode="action", limit=16, effort="medium"
    )
    assert rethink.messages[0] == request.messages[0]
    assert rethink.messages[1] == {"role": "developer", "content": RETHINK_TRANSPORT.strip()}
    assert BODY in rethink.messages[-1]["content"]
    for legacy in (LEGACY_DISTILL, LEGACY_V1):
        request, slow, _ = build_request(
            "Release", obs, [], mode="action", limit=16, effort="medium", version=legacy
        )
        assert [m["role"] for m in request.messages] == ["system", "user"]
        assert request.messages[1] == slow[1]


def _posthoc_pair():
    example = json.loads(Path("wmllm/dataset/cot/validation/posthoc_examples.json").read_bytes())[-1]
    del example["label"], example["source"]
    return example


def test_lazy_sft_both_sources_share_control_bytes_and_measurements():
    from wmllm.dataset.cot.sft_assembly import (
        CoTSFTDataset,
        adapt_generated,
        adapt_posthoc,
        assemble_sft,
    )

    example = _posthoc_pair()
    example.update(action_json=BODY.replace("4.4", "4.40"), images=list("abcd"), measured_outcomes=[{}])
    posthoc = adapt_posthoc(**example)
    row = {
        "supervision": {"loss": True},
        "observation": {"state": example["state"]},
        "teacher_reply": {"raw_text": posthoc.raw_text},
        "request_mode": "action",
        "instruction": posthoc.task,
        "feedback_in": {},
        "max_steps_per_turn": 16,
        "include_subtask": True,
        "execution": {"measured_outcomes": [{}], "task_success": "SECRET"},
        "episode_id": "ep",
        "turn": 1,
        "layout_hash": "abc",
    }
    seen = []

    def adapt(item):
        seen.append(item)
        return adapt_generated(item, example["images"], history=[])

    for mode in ("cot", "fast"):
        dataset = CoTSFTDataset([row], adapter=adapt, think_mode=mode)
        assert len(dataset) == 1 and not seen
        sample = dataset[0]
        assert seen.pop() is row
        assert sample.keys() == {"messages", "images", "metadata"}
        assert sample["images"] == example["images"]
        assert sample["messages"] == assemble_sft(posthoc, think_mode=mode)["messages"]
        assert "SECRET" not in compact(sample)
        answer = sample["messages"][-1]["content"]
        if mode == "cot":
            assert answer.endswith(example["action_json"])
        else:
            assert json.loads(answer)["rollout"][0]["outcome"] == {}
    row["supervision"]["loss"] = False
    with pytest.raises(ValueError, match="Unsupervised"):
        dataset[0]


def test_posthoc_dual_clocks_and_independent_scene():
    from wmllm.dataset.cot.sft_assembly import adapt_posthoc, assemble_sft

    example = _posthoc_pair()
    record = example["record"]
    record["provenance"] = {"pre_state_mode": "posthoc_2A", "forward_safe_pre_state": False}
    record["action"] = {"start_frame": record.pop("start_frame"), "start_step": 9, "description": "SECRET"}
    record.pop("prior_memory")
    record["state_before"] = {
        "summary": "SECRET",
        "prior_memory": [
            {"confirmed_frame": 74, "memory": ["The rim is clear.", "Both hands are empty."]},
            {"confirmed_frame": 74, "visible_step": 10, "memory": ["SECRET"]},
            {"confirmed_frame": 75, "visible_step": 9, "text": "SECRET"},
            {"confirmed_frame": 3, "status": "uncertain", "memory": ["SECRET"]},
            {"confirmed_frame": 3, "confirmed": False, "memory": ["SECRET"]},
            {"memory": ["SECRET"]},
        ],
    }
    with pytest.raises(ValueError, match="independent"):
        adapt_posthoc(**example)
    example["forward_state"] = {"summary": "The blocks lie together.", "frame": 75}
    with pytest.raises(ValueError, match="cutoff"):
        adapt_posthoc(**example)
    example["forward_state"]["frame"] = 74
    spec = adapt_posthoc(**example)
    answer = assemble_sft(spec)["messages"][-1]["content"]
    assert "The rim is clear. Both hands are empty." in answer and "SECRET" not in answer
    with pytest.raises(ValueError, match="measured"):
        assemble_sft(spec, think_mode="fast")
    record["action"] = {}
    with pytest.raises(ValueError, match="start time"):
        adapt_posthoc(**example)


def test_profile_single_arm_uses_its_camera_and_width():
    from wmllm.dataset.cot.sft_assembly import adapt_posthoc, assemble_sft

    example = _posthoc_pair()
    example["forward"]["motion"] = "The gripper is {arm_width} cm open above the block."
    example.update(
        robot="robomind_franka_1rgb",
        action_json=BODY.replace("left_gripper", "gripper"),
        state={"arm": _observation()["state"]["left_arm"], "gripper": {"width": 8}},
    )
    sample = assemble_sft(adapt_posthoc(**example))
    assert sample["messages"][1]["content"].count("<image>") == 1
    assert "8.0 cm" in sample["messages"][-1]["content"]
    example["state"]["gripper"]["width"] = 8.1
    with pytest.raises(ValueError, match="Width"):
        adapt_posthoc(**example)


def test_official_quota_redaction_window_and_failure(tmp_path, monkeypatch):
    from wmllm.dataset.cot.audit.generate import _quota_panel

    secret = "12345678-1234-1234-1234-123456789abc"
    client = SimpleNamespace(backend="fake", mode="single_call")
    samples = iter((31, 32))

    def read():
        used = next(samples)
        limits = {
            "accountId": secret,
            "limitId": "codex",
            "planType": "promax",
            "primary": {
                "usedPercent": used,
                "windowDurationMins": 10080,
                "resetsAt": 999,
                "accountId": secret,
            },
        }
        return {"rateLimits": limits} if used == 31 else {"rateLimitsByLimitId": {"codex": limits}}

    client.read_rate_limits = read
    monkeypatch.setattr(generate, "_preflight", lambda opt: ["a" * 64])
    monkeypatch.setattr(generate, "simulator", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(generate, "_episode", lambda *args: [{}])
    generate._collect(
        dict(generate.DEFAULTS, stage="collect", jobs=[{"id": "a"}], model="fake"),
        tmp_path,
        lambda *a, **kw: client,
    )
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    batch = json.loads((tmp_path / "turns.jsonl").read_bytes())["batch"]
    q = manifest["quota_telemetry"]
    assert q == batch["quota_telemetry"] and q["used_percent_delta"] == 1
    assert q["before"] == {
        "limit_id": "codex",
        "plan_type": "promax",
        "window_minutes": 10080,
        "used_percent": 31,
        "resets_at": 999,
    }
    assert secret not in compact(manifest) + compact(batch)
    assert generate._read_quota(client) is None
    assert (
        generate._quota_telemetry(q["before"], dict(q["after"], resets_at=1000))["used_percent_delta"] is None
    )
    assert "未采样" in _quota_panel({})
    assert "32%" in _quota_panel(manifest)
    client.read_rate_limits = lambda: {"rateLimits": {"limitId": secret, "primary": {"usedPercent": 10}}}
    assert generate._read_quota(client) is None


def test_rethink_cli_budget_and_failed_run_sampling(tmp_path, monkeypatch):
    from wmllm.dataset.cot.audit import generate as audit

    options = {}
    monkeypatch.setattr(generate, "execute", lambda opts, *a, **kw: options.update(opts))
    args = ["rethink", "--model", "codex:gpt-6.3-astra", "--source", str(tmp_path), "--out", str(tmp_path)]
    generate.main(args + ["--max-calls", "2", "--max-total-tokens", "1234"])
    assert (options["max_calls"], options["max_total_tokens"]) == (2, 1234)
    options.clear()
    generate.main(args)
    monkeypatch.setattr(audit, "revision_source", lambda source: ({}, []))
    monkeypatch.setattr(generate, "rethink_inputs", lambda rows: [({}, {})])
    samples = iter([8, 9])
    client = SimpleNamespace(
        backend="fake",
        mode="single_call",
        read_rate_limits=lambda: {"rateLimits": {"primary": {"usedPercent": next(samples)}}},
    )
    with pytest.raises(TypeError, match="missing"):
        generate._rethink(options, tmp_path, lambda *a, **kw: client)
    manifest = json.loads((tmp_path / "revision_manifest.json").read_bytes())
    assert not manifest["complete"]
    assert manifest["settings"]["max_total_tokens"] == 900000 and manifest["settings"]["max_calls"] == 3
    assert manifest["quota_telemetry"]["after"]["used_percent"] == 9
    assert not (tmp_path / "turns.jsonl").exists()


def test_cost_html_separates_counters_live_and_reused_billing():
    from wmllm.dataset.cot.audit.generate import _cost, _episode_reference

    bill = {
        "calls": 3,
        "input_tokens": 100,
        "cached_input_tokens": 40,
        "output_tokens": 10,
        "total_tokens": 110,
        "weighted_credits": 112,
    }
    stats = {"live": bill, "replayed": bill, "all": bill, "accepted": bill}
    mean = dict(bill, wall_seconds=3)
    counter = {
        "limit_id": "codex",
        "plan_type": "promax",
        "window_minutes": 10080,
        "used_percent": 44,
        "resets_at": 500,
    }
    revision = {
        "supervised_turns": 2,
        "wall_seconds": 5,
        "billing": stats,
        "quota_telemetry": generate._quota_telemetry(counter, counter),
    }
    page = _cost(
        {
            "billing": stats,
            "rethink": revision,
            "per_accepted_trajectory": mean,
            "direct_per_accepted_trajectory": mean,
            "episode_pilot_200": _episode_reference(),
        }
    )
    for term in (
        "采集时未采样",
        "44%",
        "+0 个百分点",
        "40.00%",
        "rethink 独立账单",
        "1,208-token",
        "323,149.4",
        "1,350,558",
        "0.190%",
        "213,581",
        "3,175,731",
        "4,931,217",
        "803,286",
    ):
        assert term in page


@pytest.mark.parametrize("version", [LEGACY_V1, "generate_v2"])
def test_verified_candidate_retains_original_prompt_history_and_measured_targets(version):
    from wmllm.dataset.cot.audit.generate import _candidate

    obs = _observation()
    prior = {
        "execution": {"step_records": [{"action": {"left_arm": {"z": 1}}, "advanced": True}], "feedback": OK}
    }
    _, slow, fast = build_request(
        "Release", obs, [prior], mode="action", limit=16, effort="medium", version=version
    )
    row = {
        "observation": obs,
        "messages": slow,
        "fast_messages": fast,
        "reasoning_version": version,
        "teacher_reply": {"raw_text": THINK + BODY},
        "request_mode": "action",
        "instruction": "Release",
        "supervision": {"loss": True},
        "feedback_in": {},
        "max_steps_per_turn": 16,
        "include_subtask": True,
        "execution": {"measured_outcomes": [{"left_gripper": {"width": 3.2}}]},
        "episode_id": "ep",
        "turn": 2,
        "layout_hash": "abc",
        "eligibility": {"accepted": True},
    }
    for quick, prompt in ((False, slow), (True, fast)):
        sample = _candidate(row, list("abcd"), fast=quick)
        assert sample["messages"][:-1] == prompt
        content = sample["messages"][-1]["content"]
        if quick:
            assert json.loads(content)["rollout"][0]["outcome"] == {"left_gripper": {"width": 3.2}}
        else:
            assert content == THINK + BODY


def test_online_registry_calibration_and_holdouts(monkeypatch):
    from dataclasses import FrozenInstanceError

    from wmllm.dataset.cot.sim_adapters import (
        INSPATIO_BATCH,
        SIM_ENV_ADAPTERS,
        SIM_EXPANSION_CATALOG,
        get_sim_adapter,
        robotwin_holdout,
    )
    from wmllm.dataset.cot.validation.generate import VERSION, request_identity
    from wmllm.env.inspatio.layouts import batch_path

    assert {k: v["tier"] for k, v in SIM_EXPANSION_CATALOG.items()} == {
        "trossen_bimanual": "P0",
        "libero": "P1",
        "inspatio_mujoco": "P1",
        "robotwin": "P1",
        "simpler": "P2",
        "nero_mujoco": "P2",
        "spar_cosft_sim": "P3",
    }
    assert set(SIM_ENV_ADAPTERS) == {"trossen_bimanual", "libero", "inspatio_mujoco", "robotwin"}
    for key, adapter in SIM_ENV_ADAPTERS.items():
        assert adapter.worker_module == f"wmllm.env.{adapter.backend}.generate_worker"
        assert tuple(adapter.cameras) == SIM_EXPANSION_CATALOG[key]["cameras"]
        with pytest.raises(TypeError):
            adapter.cameras["future"] = "private"
        with pytest.raises(FrozenInstanceError):
            adapter.width_cm = 100
        if key != "trossen_bimanual":
            assert adapter.supported_starts == {"autonomous"}
    with pytest.raises(ValueError):
        get_sim_adapter("simpler")
    settings = {"model": "codex:gpt-6.3-astra", "effort": "medium"}

    def identity(**kwargs):
        return request_identity({**settings, **kwargs}, "L", "E", VERSION)

    assert (
        identity()
        == identity(env_id="trossen_bimanual")
        == (VERSION, settings["model"], "medium", None, "L", "E")
    )
    assert identity(env_id="libero")[-2] == "libero"
    assert identity(env_id="libero") != identity(env_id="libero", max_steps_per_turn=4)
    calib = {"env_id": "robotwin", "embodiment": "Piper", "width_cm": 8.9, "gripper_width_scale": 1.0}
    assert identity(**calib) != identity(**{**calib, "gripper_width_scale": 2.0})
    robot = get_sim_adapter(**calib)
    pairs, seeds = robotwin_holdout()
    assert (len(pairs), len(seeds)) == (500, 44)
    job = {"scenario": "handover_block", "seed": 1, "start": "autonomous", "request_mode": "action"}
    robot.validate_job(job)
    for task, seed in pairs:
        for name in (task, job["scenario"]):
            with pytest.raises(ValueError, match="Held-out"):
                robot.validate_job(dict(job, scenario=name, seed=seed))
    panda = get_sim_adapter("libero")
    monkeypatch.setenv("LIBERO_PY_EXECUTABLE", "/tmp/custom-python")
    assert panda.python_executable == "/tmp/custom-python"
    valid = dict(
        job, suite="libero_90", task_id=0, scenario="KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet"
    )
    panda.validate_job(valid)
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        with pytest.raises(ValueError):
            panda.validate_job(dict(valid, suite=suite))
    samples = json.loads(Path("configs/eval/manifests/libero_plus_v1.json").read_bytes())["samples"]
    assert len(samples) == 140
    for sample in samples:
        for key in ("name", "original"):
            with pytest.raises(ValueError):
                panda.validate_job(dict(valid, scenario=sample[key]))
    piper = get_sim_adapter("inspatio_mujoco")
    batch = json.loads(batch_path(INSPATIO_BATCH).read_bytes())
    train = [c["seed"] for c in batch["cases"] if c["partition"] == "train"]
    assert len(train) == 128
    valid = dict(job, scenario="piper_retail", split="train", scene_digest=batch["scene"], seed=train[0])
    piper.validate_job(valid)
    for changes in (
        {"split": "dev"},
        {"batch": "a" * 64},
        {"scene_digest": "b" * 64},
        {"seed": 20001},
        {"start": "failure_recovery"},
    ):
        with pytest.raises(ValueError):
            piper.validate_job({**valid, **changes})


def test_trossen_history_and_frozen_system(monkeypatch):
    from wmllm.dataset.cot.core.codec import sha256_hex
    from wmllm.dataset.cot.sim_adapters import historical_jobs

    request, *_ = build_request("Release", _observation(), [], mode="action", limit=16, effort="medium")
    assert (
        sha256_hex(request.messages[0]["content"])
        == "3fd6c3610d0a00364a5a83bc0d6480ca0b179752292571cf9b74680237ff1725"
    )
    batches = historical_jobs()
    assert list(map(len, batches)) == [9, 2, 60]

    def layouts(family, seeds):
        return {str(seed): sha256_hex(f"{family}/{seed}") for seed in (*HOLDOUT, *seeds)}

    monkeypatch.setattr(generate, "_layouts", layouts)
    options = {"stage": "collect", "workers": 2}
    for jobs in batches:
        assert len(generate._preflight(dict(options, jobs=jobs))) == len(jobs)
        with pytest.raises(ValueError, match="seed"):
            generate._preflight(dict(options, jobs=jobs, exclude_history=True))
    new = dict(batches[0][0], seed=62506)
    with pytest.raises(ValueError, match="seed"):
        generate._preflight(dict(options, jobs=[new, dict(new, scenario="hold_and_pull")]))
    with pytest.raises(ValueError, match="seed"):
        generate._preflight(dict(options, jobs=[dict(new, seed=62162)]))
    old = batches[-1][-1]
    assert old["scenario"] != new["scenario"]
    same = layouts(old["scenario"], [old["seed"]])[str(old["seed"])]

    def collision(family, seeds):
        return {**layouts(family, seeds), "62506": same}

    monkeypatch.setattr(generate, "_layouts", collision)
    with pytest.raises(ValueError, match="layout overlaps"):
        generate._preflight(dict(options, jobs=[new]))
    assert generate._preflight(dict(options, jobs=[new], stage="replay")) == [same]


def test_batch2_distribution_and_geometry():
    import subprocess
    from collections import Counter

    from wmllm.dataset.cot.sim_adapters import RECIPES, get_sim_adapter, historical_jobs
    from wmllm.dataset.cot.validation.forward import CHECKPOINTS, INTERVENTIONS

    (step,) = json.loads((RECIPES / "generate_batch2_300.yaml").read_bytes())["steps"]
    assert step.pop("op") == "generate" and step.pop("id") == "batch2"
    options = generate.prepare(step, preflight=False)
    jobs = options.pop("jobs")
    assert options == {
        "stage": "collect",
        "env_id": "trossen_bimanual",
        "model": "codex:gpt-6.3-astra",
        "effort": "medium",
        "workers": 8,
        "slots": 10,
        "initial_slots": 8,
        "allow_transport_reconnects": True,
        "server_max_calls": 6,
        "max_steps_per_turn": 16,
        "max_turns": 4,
        "max_calls": 1600,
        "max_total_tokens": 9500000,
        "include_subtask": True,
    }
    seeds = {j["seed"]: j for j in jobs}
    blocked = {j["seed"] for batch in historical_jobs() for j in batch} | set(HOLDOUT)
    assert len(seeds) == len(jobs) == 300 and not blocked.intersection(seeds)
    assert sum(j.get("max_turns", 4) for j in jobs) == 1400
    pairs = json.loads((RECIPES / "generate_batch2_300_pairs.json").read_bytes())
    assert len(pairs) == 50
    assert Counter(s for pair in pairs for s in pair["seeds"]) == Counter(
        j["seed"] for j in jobs if j["start"] == "autonomous"
    )
    for family, checkpoints in CHECKPOINTS.items():
        group = [j for j in jobs if j["scenario"] == family]
        assert len(group) == 60
        for start, counts in (
            ("autonomous", (2, 6)),
            ("failure_recovery", (2, 4)),
            ("feedback_self_correction", (1, 3)),
            ("checkpoint_takeover", (1, 5)),
        ):
            subset = [j for j in group if j["start"] == start]
            a, b = counts
            assert Counter(j["request_mode"] for j in subset) == {
                "action": a,
                "actions": b,
                "adaptive": b,
                "rollout": b,
            }
            assert all(j.get("max_turns", 4) == (6 if start == "autonomous" else 4) for j in subset)
        assert Counter(j["checkpoint"] for j in group if "checkpoint" in j) == dict(
            zip(checkpoints, [8, 8] if len(checkpoints) == 2 else [6, 5, 5], strict=True)
        )
        assert Counter(j["intervention"] for j in group if "intervention" in j) == {
            k: 14 // len(INTERVENTIONS[family]) for k in INTERVENTIONS[family]
        }
        assert Counter(p["axis"] for p in pairs if p["scenario"] == family) == {"x": 5, "y": 5}
    for pair in pairs:
        for seed in pair["seeds"]:
            job = seeds[seed]
            assert job["scenario"] == pair["scenario"] and job["request_mode"] == pair["request_mode"]
            assert set(get_sim_adapter().scene(job)) == {"scenario", "seed", "start"}
        k = "xy".index(pair["axis"])
        delta = [round(abs(a - b), 1) for a, b in zip(*pair["xy_cm"], strict=True)]
        assert delta[k] >= 2 and delta[1 - k] <= 0.5
    # Verify the sidecar against the actual scene generator, outside production Python.
    script = """
import json,sys
from wmllm.env.bimanual_code.scenarios import build_scenario_instance
for pair in json.load(sys.stdin):
    for seed,xy in zip(pair["seeds"],pair["xy_cm"],strict=True):
        scene=build_scenario_instance(pair["scenario"],seed)
        assert scene.perturbation_obj==pair["object"]
        target=next(o for o in scene.objects if o.name==scene.perturbation_obj)
        assert xy==[round(x*100,1) for x in target.pos_m[:2]]
"""
    subprocess.run(
        [get_sim_adapter().python_executable, "-c", script], input=json.dumps(pairs), text=True, check=True
    )


def test_libero_offline_loop_audit_and_turn_override(tmp_path, monkeypatch):
    import base64

    from wmllm.dataset.cot.audit.generate import export
    from wmllm.dataset.cot.core.codec import iter_jsonl
    from wmllm.dataset.cot.sim_adapters import get_sim_adapter
    from wmllm.dataset.cot.validation.generate import (
        build_rethink_request,
        rethink_inputs,
        validate_feedback,
    )

    family = "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet"
    job = {
        "scenario": family,
        "suite": "libero_90",
        "task_id": 0,
        "seed": 77,
        "start": "autonomous",
        "max_turns": 2,
        "request_mode": "rollout",
        "_private": {"pair": "SECRET"},
    }
    settings = {"model": "codex:gpt-6.3-astra", "env_id": "libero", "max_turns": 1, "jobs": [job]}
    for bad in [True, 0, -1, 1.5]:
        with pytest.raises(ValueError, match="max_turns"):
            generate.prepare({**settings, "jobs": [dict(job, max_turns=bad)]}, preflight=False)
    profile = get_sim_adapter("libero")
    validate_feedback(dict(ERROR, failed_arms=["arm"]), profile=profile)
    with pytest.raises(ValueError):
        validate_feedback(ERROR, profile=profile)
    finals = []
    action = {"gripper": {"width": -1}}
    data = {
        "think": "The open gripper is aligned with the drawer handle. Closing by 1 cm reduces the gap without dragging the drawer or shifting the wrist before the fingers make contact.",
        "action_json": compact(
            {"subtask": "Close fingers", "rollout": [{"action": action, "outcome": action}]}
        ),
    }

    def observation(i):
        return {
            "state": {
                "arm": {"x": 1, "y": 2, "z": 3, "roll": 0, "pitch": 0, "yaw": 0},
                "gripper": {"width": 8 - i},
            },
            "frames": {
                k: base64.b64encode(b"\xff\xd8" + k.encode() + b"\xff\xd9").decode()
                for k in reversed(profile.cameras)
            },
            "state_hash": str(i) * 64,
        }

    def rpc(method, params):
        if method == "layouts":
            assert params == {"scenario": family, "suite": "libero_90", "task_id": 0, "seeds": [77]}
            return {"77": "a" * 64}
        if method == "start":
            assert params == {k: job[k] for k in ("scenario", "suite", "task_id", "seed", "start")}
            return {
                "instruction": "Close the drawer",
                "observation": observation(0),
                "layout_hash": "a" * 64,
                "start_state_hash": "0" * 64,
                "prefix_steps": 0,
                "injected": None,
                "pair": None,
            }
        assert method == "execute" and params["actions"] == [action]
        finals.append(params["final"])
        i = len(finals)
        before, after = observation(i - 1), observation(i)
        step = {
            "before_state": before["state"],
            "after_state": after["state"],
            "action": action,
            "advanced": True,
            "completed": True,
            "measured_outcome": action,
            "start_state_hash": before["state_hash"],
            "end_state_hash": after["state_hash"],
        }
        return {
            "observation": after,
            "stop_state_hash": after["state_hash"],
            "step_records": [step],
            "feedback": dict(OK, measured_outcome=action),
            "task_success": i == 2,
            "measured_outcomes": [action],
        }

    def invoke(req):
        assert "SECRET" not in repr(req) and "left_arm" not in repr(req.messages)
        assert [f.camera for f in req.frames] == list(profile.cameras)
        return InvokeResult(
            text=compact(data), data=data, usage=TokenUsage(input_tokens=30, output_tokens=20)
        )

    monkeypatch.setattr(generate, "simulator", lambda env_id: SimpleNamespace(_call=rpc, close=lambda: None))

    def factory(*args, **kwargs):
        return SimpleNamespace(mode="single_call", backend="local", invoke=invoke)

    options = generate.prepare(settings)
    generate._collect(options, tmp_path, factory)
    assert finals == [False, True]
    progress = json.loads((tmp_path / "progress.json").read_bytes())
    assert progress.pop("elapsed_seconds") >= 0
    assert progress == {"completed_episodes": 1, "total_episodes": 1, "live_calls": 2, "live_tokens": 100}
    dest = tmp_path / "offline"
    dest.mkdir()
    summary = export(tmp_path, dest)
    dist = summary["distribution_summary"]
    assert dist["family_kinds"][family]["rollout"]["supervised_turns"] == 2
    assert "单臂控制" in (dest / "report.html").read_text()
    samples = list(iter_jsonl(dest / "candidates/sft_cot.jsonl"))
    assert len(samples) == 2 and all(len(s["images"]) == 2 for s in samples)
    assert "Executed prefix" in samples[1]["messages"][1]["content"]
    rows = list(iter_jsonl(tmp_path / "turns.jsonl"))
    assert all(r["eligibility"]["strict_rollout_pass"] for r in rows)
    for _, inputs in rethink_inputs(rows):
        assert len(build_rethink_request(**inputs, effort="medium").frames) == 2
    rows[-1]["stop_observation"]["frames"].pop("agentview")
    (tmp_path / "turns.jsonl").write_text("".join(compact(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Camera"):
        export(tmp_path, tmp_path / "broken")


def test_progress_follows_completion_ledger_follows_recipe(monkeypatch, tmp_path):
    import threading

    from wmllm.dataset.cot.core.codec import iter_jsonl

    jobs = [
        {"scenario": "dual_bin_sort", "seed": s, "start": "autonomous", "request_mode": "action"}
        for s in (71, 72)
    ]
    options = generate.prepare({"jobs": jobs, "model": "codex:gpt-6.3-astra", "workers": 2}, preflight=False)
    ready = threading.Event()
    original = Path.replace
    snapshots = []

    def observe(path, target):
        result = original(path, target)
        if target.name == "progress.json":
            snapshots.append(json.loads(target.read_bytes())["completed_episodes"])
            ready.set()
        return result

    def episode(env, opts, job, *args):
        if job["seed"] == 71:
            assert ready.wait(timeout=5)
        return [{"seed": job["seed"]}]

    monkeypatch.setattr(Path, "replace", observe)
    monkeypatch.setattr(generate, "_episode", episode)
    monkeypatch.setattr(generate, "simulator", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(generate, "_preflight", lambda opts: ["a" * 64, "b" * 64])
    generate._collect(options, tmp_path, lambda *a, **k: SimpleNamespace(backend="local", mode="single_call"))
    assert snapshots == [1, 2]
    assert [r["seed"] for r in iter_jsonl(tmp_path / "turns.jsonl")] == [71, 72]


@pytest.mark.parametrize("name", ["batch1", "batch1_aligned"])
def test_historical_candidate_compatibility(name, tmp_path):
    from wmllm.dataset.cot.audit.generate import export
    from wmllm.dataset.cot.core.codec import file_sha256

    source = Path("work/sim_generate_batch1_20261230") / name
    if not source.is_dir():
        pytest.skip("Historical recording is not installed")
    result = export(source, tmp_path)
    assert (
        result["distribution_summary"]
        == json.loads((source / "summary.json").read_bytes())["distribution_summary"]
    )
    assert result["distribution_summary"]["accepted"] == 38
    for view in ("sft_cot.jsonl", "fast_measured_rollout.jsonl"):
        assert file_sha256(tmp_path / "candidates" / view) == file_sha256(source / "candidates" / view)
