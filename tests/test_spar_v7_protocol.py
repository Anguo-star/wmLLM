"""V7 control, policy history, auxiliary views and compatibility with legacy hashes."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from wmllm.eval.benchmarks.model_protocol import (
    SPAR_PROTOCOLS,
    policy_fingerprint,
    reply_budget,
    training_protocol,
)
from wmllm.eval.benchmarks.unified_delta_policy import UnifiedDeltaPolicy
from wmllm.protocols.eef_delta.fast import EMPTY_THINK
from wmllm.protocols.eef_delta.unified import (
    UNIFIED_PROTOCOL_ID,
    canonical_executed_reply,
    parse_unified_delta_reply,
    render_unified_delta_system,
    render_unified_user_prefix,
    validate_feedback,
)
from wmllm.protocols.robot_profile import SINGLE

PROFILE = {"embodiment": "Panda", "arms": SINGLE, "frame": "Fixed base.", "reference_point": "Flange."}
STATE = {"arm": dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw"), 0), "gripper": {"width": 4.74}}
IMAGES = {"ext1": {"type": "image_url", "image_url": {"url": "test"}}}
SINGLE_REPLY = '{"subtask":"Reach","action":{"arm":{"x":1,"yaw":0}}}'
MULTI = '{"subtask":"Reach","actions":[{"arm":{"x":1}},{"gripper":{"width":-4.7}}]}'
STALL = {"status": "stalled", "planned_steps": 2, "executed_steps": 1, "skipped_steps": 1}


def policy(**kwargs):
    return UnifiedDeltaPolicy(**PROFILE, task="Lift", width_cm=8, cameras={"ext1": "fixed"}, **kwargs)


def test_single_and_optional_empty_think():
    for prefix in ("", EMPTY_THINK, "<think> </think>"):
        reply = parse_unified_delta_reply(prefix + SINGLE_REPLY, arms=SINGLE)
        assert reply.steps[0]["arm"]["y"] == reply.steps[0]["gripper"]["width"] == 0
        assert reply.canonical_json == '{"subtask":"Reach","action":{"arm":{"x":1}}}'
        assert reply.payload_kind == "action" and not reply.reasoning and reply.outcomes is None


@pytest.mark.parametrize("mode,prefix", [
    ("fast", "<think>See it</think>"), ("fast", "<think>"), ("fast", "</think>"),
    ("fast", "```json\n"), ("cot", ""), ("cot", EMPTY_THINK), ("cot", "Lift</think>"),
    ("cot", "<think><think>lift</think></think>"), ("cot", "<think>lift</think></think>"),
    ("cot", "<think>lift</think>\n```json\n"), ("slow", ""),
])
def test_invalid_reasoning(mode, prefix):
    with pytest.raises(ValueError):
        parse_unified_delta_reply(prefix + SINGLE_REPLY, arms=SINGLE, think_mode=mode)


@pytest.mark.parametrize("kind", ["actions", "rollout"])
@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5])
def test_bounded_control(kind, n):
    step = {"gripper": {"width": -1.22}}
    outcome = {"gripper": {"width": -1.1}}
    item = {"action": step, "outcome": outcome} if kind == "rollout" else step
    body = json.dumps({kind: [item] * n}, separators=(",", ":"))
    controller = policy(mode=kind, include_subtask=False)
    if not 1 <= n <= 4:
        with pytest.raises(ValueError):
            controller.parse_plan(body)
        return
    plan = controller.parse_plan(body)
    assert len(plan.steps) == n and plan.subtask is None
    assert plan.canonical_json == body and plan.payload_kind == kind
    assert plan.outcomes == ((outcome,) * n if kind == "rollout" else None)
    if n > 1:
        with pytest.raises(ValueError):
            policy(mode=kind, include_subtask=False, max_actions=n - 1).parse_plan(body)


@pytest.mark.parametrize("body", [
    '{"action":{}}', '{"action":{},"subtask":"Lift"}', '{"subtask":" ","action":{}}',
    '{"subtask":"a\\nb","action":{}}', '{"subtask":"<think>","action":{}}',
    '{"subtask":"a","action":{},"action":{}}', '{"subtask":"a","action":{"arm":{"x":true}}}',
    '{"subtask":"a","action":{"left_arm":{}}}', '{"subtask":"a","action":{"arm":{"x":NaN}}}',
    '{"subtask":"a","actions":[{},{"gripper":{"width":1e400}}]}',
    '{"subtask":"a","action":{},"actions":[{}]}', '{"subtask":"a","rollout":[{"action":{}}]}',
    json.dumps({"subtask": "a" * 241, "action": {}}, separators=(",", ":")), SINGLE_REPLY + "\nextra",
    '{"subtask": "Reach", "action": {}}', '{"subtask":"Reach",\n"action":{}}',
])
def test_invalid_control(body):
    with pytest.raises(ValueError):
        parse_unified_delta_reply(body, arms=SINGLE)


@pytest.mark.parametrize("outcome", [
    {"arm": {"yaw": 0.1}}, {"gripper": {"width": -0.05}}, {"arm": {"x": 0}}, {"arm": {}},
    {"wrong": {"y": 1}}, {"arm": {"x": False}},
])
def test_outcome_fields_and_quantization(outcome):
    body = {"subtask": "Lift", "rollout": [{"action": {}, "outcome": outcome}]}
    with pytest.raises(ValueError):
        policy(mode="rollout").parse_plan(json.dumps(body, separators=(",", ":")))


def test_feedback_render_and_history():
    receipt = dict(STALL, failed_arms=["arm"], measured_outcome={"arm": {"z": 0.5}})
    for feedback in (None, {}):
        assert render_unified_user_prefix({}, instruction="Lift", feedback=feedback) == (
            "{}\n\nThe current camera frames follow. Lift"
        )
    controller = policy(model_family="qwen3_5_9b")
    assert controller.chat_kwargs == {"enable_thinking": False}
    controller.messages(STATE, IMAGES)
    pending = controller.pending
    plan = controller.parse_plan(MULTI)
    assert not controller.history and controller.pending is pending
    controller.record_execution(plan, plan.steps[:1], feedback=receipt)
    assert controller.pending is None
    messages = controller.messages(STATE, IMAGES)
    assert messages[-2]["content"] == EMPTY_THINK + '{"subtask":"Reach","action":{"arm":{"x":1}}}'
    state, line, blank, instruction = messages[-1]["content"][0]["text"].splitlines()
    assert json.loads(state)["gripper"]["width"] == 4.7
    assert line == "Feedback: " + json.dumps(receipt, separators=(",", ":"))
    assert not blank and '"actions"' in instruction and instruction.endswith("[ext1]")
    assert controller.next_feedback is None
    assert "Feedback:" not in controller.messages(STATE, IMAGES)[-1]["content"][0]["text"]
    for _ in range(4):
        controller.parse(MULTI)
        controller.messages(STATE, IMAGES)
    assert len(controller.history) == 3
    assert canonical_executed_reply(subtask="Lift", executed_steps=[], arms=SINGLE) == (
        '{"subtask":"Lift","action":{}}'
    )


@pytest.mark.parametrize("changes", [
    {"status": "invalid"}, {"executed_steps": True}, {"skipped_steps": -1}, {"planned_steps": 3},
    {"failed_arms": ["left"]}, {"failed_arms": ["arm", "arm"]}, {"extra": object()},
    {"measured_outcome": {"arm": {"x": float("nan")}}}, {"measured_outcome": {"arm": {"y": float("inf")}}},
])
def test_receipt_validation(changes):
    with pytest.raises(ValueError):
        validate_feedback(dict(STALL, **changes), arms=SINGLE)


def test_cot_and_direct_requests():
    controller = policy(think_mode="cot", include_feedback=False, model_family="qwen3_5_9b")
    assert controller.chat_kwargs == {"enable_thinking": True, "reasoning_effort": "medium"}
    assert "Feedback:" not in controller.messages(STATE, IMAGES, feedback=STALL)[-1]["content"][0]["text"]
    controller.parse("<think>Contact will stop the jaw.</think>\n\n" + MULTI)
    assert controller.history[-1][1]["content"] == "<think>\nContact will stop the jaw.\n</think>\n\n" + MULTI
    with pytest.raises(ValueError):
        policy(mode="fast").parse_plan(MULTI)
    with pytest.raises(ValueError):
        policy(mode="actions").parse_plan(SINGLE_REPLY)
    with pytest.raises(ValueError):
        policy().parse_plan('{"subtask":"Lift","rollout":[{"action":{},"outcome":{}}]}')
    direct = policy(mode="fast", include_subtask=False)
    assert direct.parse('{"action":{}}')["arm"]["x"] == 0
    with pytest.raises(ValueError):
        direct.parse(SINGLE_REPLY)


@pytest.mark.parametrize("view,payload", [
    ("idm", {"action": {}}), ("future_action", {"actions": [{}] * 4}),
    ("grounding_2d3d", {"current_point_2d": [0, 1000], "target_point_2d": [100, 200], "action": {}}),
])
def test_auxiliary_views(view, payload):
    system = render_unified_delta_system(
        robot=dict(PROFILE, camera_rules="Use all."), task="" if view == "idm" else "Lift",
        width=8, cameras="- ext1: fixed\n- wrist: moving", view=view, camera="ext1", think_mode="cot",
    )
    assert "full jaw" in system and "extrinsic" in system and "<think>" in system
    assert ("wrist" not in system) == (view == "grounding_2d3d")
    assert parse_unified_delta_reply(json.dumps(payload), arms=SINGLE, view=view)


@pytest.mark.parametrize("runner", ["robotwin", "libero"])
def test_registration_and_fingerprint_isolation(runner, monkeypatch):
    assert UNIFIED_PROTOCOL_ID in SPAR_PROTOCOLS and reply_budget(UNIFIED_PROTOCOL_ID) == 1536
    assert training_protocol({"train": [{"type": "spar_v7"}]}) == UNIFIED_PROTOCOL_ID
    requests = [SimpleNamespace(model_protocol=f"eef_delta_cm_rad_v{i}", benchmark=runner) for i in range(1, 5)]
    before = list(map(policy_fingerprint, requests))
    read = Path.read_bytes
    for suffix in ("unified_delta_policy.py", "eef_delta/unified.py", "eef_delta_cm_rad_v4/prompt.yaml",
                   "model_protocol.py", runner + "_delta.py"):
        def mutate(path, suffix=suffix):
            data = read(path)
            if not str(path).endswith(suffix):
                return data
            if path.name in ("model_protocol.py", runner + "_delta.py"):
                return data.replace(b'eef_delta_cm_rad_v4', b'new_v7')
            return data + b"!"

        monkeypatch.setattr(Path, "read_bytes", mutate)
        after = list(map(policy_fingerprint, requests))
        assert before[:3] == after[:3] and before[3] != after[3]


def test_partial_rollout_consumes_feedback_once_and_omits_predictions():
    controller = policy(mode="rollout", model_family="qwen3_8_27b")
    controller.messages(STATE, IMAGES)
    plan = controller.parse_plan(
        '{"subtask":"Move forward","rollout":[{"action":{"arm":{"x":2}},"outcome":{"arm":{"x":1.9}}},'
        '{"action":{"arm":{"z":3}},"outcome":{}}]}'
    )
    controller.record_execution(plan, plan.steps[:1], feedback=STALL)
    messages = controller.messages(STATE, IMAGES, feedback={})
    assert messages[-2] == {"role": "assistant", "content": '{"subtask":"Move forward","action":{"arm":{"x":2}}}'}
    assert "Feedback:" not in messages[-1]["content"][0]["text"] and controller.next_feedback is None
    controller.record_execution(plan, [], feedback=dict(STALL, executed_steps=0, skipped_steps=2))
    assert controller.history[-1][1]["content"] == '{"subtask":"Move forward","action":{}}'
