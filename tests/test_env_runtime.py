"""Unit tests for the framework-agnostic wmllm api/env/reward/workflow packages."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from wmllm.api.protocol import FineARTEeDeltaProtocol, ParseError
from wmllm.api.types import TaskSpec, ThinkMode
from wmllm.env import (
    MockEnvBackend,
    RpcTimeoutError,
    SubprocessRpcEnvBackend,
    create_env_backend,
    list_env_backends,
)
from wmllm.reward import (
    StagedProgressVerifier,
    TerminalBinaryVerifier,
    create_verifier,
    default_pick_place_stages,
)
from wmllm.workflow import ContextBudget, ContextWindow, EpisodeRunner, TrajectorySink


def _action_json(right_cmds: list[str], left_cmds: list[str] | None = None, progress: str = "act") -> str:
    return json.dumps(
        {
            "progress": progress,
            "steps": [{"left": left_cmds or ["wait"], "right": right_cmds}],
        }
    )


def test_protocol_parses_cm_to_mm_and_enforces_safety_and_think_mode():
    proto = FineARTEeDeltaProtocol(position_unit="cm", max_move_mm=200.0)
    batch = proto.parse_response(
        '<think></think>' + _action_json(["rotate yaw +15.0", "move x +10.0", "grip -25.0"]),
        think_mode=ThinkMode.FAST,
    )
    right = batch.steps[0]["right"]
    assert [(c.kind, c.axis, c.value, c.unit) for c in right] == [
        ("rotate", "yaw", 15.0, "deg"),
        ("move", "x", 100.0, "mm"),
        ("grip", None, -25.0, "mm"),
    ]

    # Non-empty <think> is rejected in FAST mode but accepted in SLOW_SHORT mode.
    slow_resp = "<think>Target block is right of gripper.</think>" + _action_json(["move x +5.0"])
    with pytest.raises(ParseError, match="FAST"):
        proto.parse_response(slow_resp, think_mode=ThinkMode.FAST)
    slow_batch = proto.parse_response(slow_resp, think_mode=ThinkMode.SLOW_SHORT)
    assert slow_batch.reasoning == "Target block is right of gripper."

    # Safety bound rejects excessive displacement.
    with pytest.raises(ParseError, match="safety limit"):
        proto.parse_response(_action_json(["move x +50.0"]), think_mode=ThinkMode.FAST)

    # Wrong axis ordering is rejected.
    with pytest.raises(ParseError, match="unique axes"):
        proto.parse_response(_action_json(["move x +1.0", "rotate yaw +5.0"]))


def test_context_window_bounds_turns_and_omits_older_images():
    backend = MockEnvBackend()
    obs = backend.reset(TaskSpec(task_id="t0", instruction="Pick block"))
    proto = FineARTEeDeltaProtocol(position_unit="cm")
    budget = ContextBudget(max_turns=5, max_history_turns=1, keep_images_for_last_k_turns=1)
    window = ContextWindow(proto.render_system(), budget)

    for turn in range(1, 4):
        user_text = proto.render_user(TaskSpec(task_id="t0", instruction="Pick block"), obs, turn=turn)
        window.push_observation(user_text, obs.frames)
        messages, frames = window.build_model_inputs()
        # Only the latest turn retains the 4 camera frames.
        assert len(frames) == 4
        if turn == 3:
            # system + turn2(user, assistant) + turn3(user)
            assert len(messages) == 4
            assert "Earlier images omitted" in messages[1]["content"]
            assert "<image>" not in messages[1]["content"]
            assert "<image>" in messages[3]["content"]
        window.record_assistant(_action_json(["wait"]))


def test_episode_runner_succeeds_with_staged_verifier_and_writes_jsonl(tmp_path: Path):
    assert {"mock", "robotwin", "libero"} <= set(list_env_backends())
    backend = create_env_backend("mock")
    proto = FineARTEeDeltaProtocol(position_unit="cm")
    verifier = create_verifier("staged_pick_place")
    sink = TrajectorySink(tmp_path / "rollouts.jsonl")
    runner = EpisodeRunner(
        backend=backend,
        protocol=proto,
        verifier=verifier,
        budget=ContextBudget(max_turns=6, max_history_turns=2),
        sink=sink,
    )

    scripted_responses = [
        _action_json(["move x +10.0", "move z -8.0"], progress="approach object"),
        _action_json(["grip -30.0"], progress="grasp object"),
        _action_json(["move z +8.0"], progress="lift object"),
        _action_json(["move y +10.0", "move z -8.0", "grip +30.0"], progress="place in bin"),
    ]

    def policy_fn(_messages, _frames, turn_idx):
        return scripted_responses[turn_idx - 1]

    record = runner.run_episode(
        TaskSpec(task_id="pick_place_0", instruction="Pick block and place into bin."),
        policy_fn,
    )
    assert record.success is True
    assert record.terminated is True
    assert record.truncated is False
    assert record.final_progress == pytest.approx(1.0)
    assert len(record.turns) == 4
    # Turn-level progress deltas sum strictly to final_progress - initial_progress.
    assert sum(t.verify.progress_delta for t in record.turns) == pytest.approx(1.0)
    assert sink.count == 1

    saved = json.loads((tmp_path / "rollouts.jsonl").read_text(encoding="utf-8").strip())
    assert saved["success"] is True
    assert len(saved["turns"]) == 4


def test_staged_verifier_cancels_oscillatory_reward_hacking():
    verifier = StagedProgressVerifier(default_pick_place_stages())
    backend = MockEnvBackend()
    obs0 = backend.reset(TaskSpec(task_id="hack", instruction="test"))
    del obs0
    p0 = backend.privileged_state()
    verifier.reset(p0)

    proto = FineARTEeDeltaProtocol(position_unit="cm")
    step_in = proto.parse_response(_action_json(["move x +10.0", "move z -8.0"]))
    step_back = proto.parse_response(_action_json(["move x -10.0", "move z +8.0"]))

    out1 = backend.step(step_in)
    p1 = backend.privileged_state()
    v1 = verifier.evaluate(p0, p1, out1)
    assert v1.progress_delta > 0.0

    out2 = backend.step(step_back)
    p2 = backend.privileged_state()
    v2 = verifier.evaluate(p1, p2, out2)
    assert v2.progress_delta < 0.0
    assert (v1.progress_delta + v2.progress_delta) == pytest.approx(0.0, abs=1e-4)


def test_parse_error_recovers_with_feedback_instead_of_crashing():
    backend = MockEnvBackend()
    proto = FineARTEeDeltaProtocol(position_unit="cm")
    runner = EpisodeRunner(
        backend=backend,
        protocol=proto,
        verifier=TerminalBinaryVerifier(),
        budget=ContextBudget(max_turns=2),
    )

    seen_prompts: list[str] = []

    def policy_fn(messages, _frames, turn_idx):
        seen_prompts.append(messages[-1]["content"])
        if turn_idx == 1:
            return "not valid json"
        return _action_json(["wait"])

    record = runner.run_episode(TaskSpec(task_id="err", instruction="test"), policy_fn)
    assert record.turns[0].parse_error is not None
    assert record.turns[0].executed_steps == 0
    assert record.turns[1].parse_error is None
    assert "Invalid action output" in seen_prompts[1]


def test_subprocess_rpc_backend_roundtrip_and_timeout(tmp_path: Path):
    worker_script = tmp_path / "fake_sim_worker.py"
    worker_script.write_text(
        """
import json, sys, time
OBS = {
    "step_index": 0,
    "frames": [{"camera": "cam_high", "image_base64": "AA==", "mime_type": "image/png"}],
    "arms": {
        "left": {"position_mm": [0, 0, 100], "quaternion_xyzw": [0, 0, 0, 1], "carriage_mm": 40},
        "right": {"position_mm": [0, 0, 100], "quaternion_xyzw": [0, 0, 0, 1], "carriage_mm": 40},
    },
}
for line in sys.stdin:
    req = json.loads(line)
    method = req["method"]
    if method == "close":
        break
    if method == "reset":
        if req["params"]["task"].get("task_id") == "hang":
            time.sleep(5)
        resp = {"id": req["id"], "result": {"observation": OBS, "privileged_state": {"task_success": False}}}
    elif method == "step":
        resp = {
            "id": req["id"],
            "result": {
                "observation": {**OBS, "step_index": 1},
                "executed_steps": 1,
                "terminated": True,
                "success": True,
                "privileged_state": {"task_success": True},
            },
        }
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )

    backend = SubprocessRpcEnvBackend([sys.executable, str(worker_script)], timeout_s=0.6)
    try:
        obs = backend.reset(TaskSpec(task_id="ok", instruction="test"))
        assert obs.step_index == 0
        proto = FineARTEeDeltaProtocol(position_unit="cm")
        outcome = backend.step(proto.parse_response(_action_json(["wait"])))
        assert outcome.success is True
        assert backend.privileged_state()["task_success"] is True

        with pytest.raises(RpcTimeoutError):
            backend.reset(TaskSpec(task_id="hang", instruction="timeout test"))
    finally:
        backend.close()


def test_offline_fineart_backend_and_verifier_monotonic_scoring(tmp_path: Path):
    from wmllm.env.offline_fineart import task_spec_from_fineart_row
    from wmllm.reward import RewardComposer, RewardConfig

    assert "offline_fineart" in list_env_backends()
    # Build a synthetic FineART FAST row matching production schema.
    img_paths = [str(tmp_path / f"cam_{i}.jpg") for i in range(4)]
    gt_answer = {
        "progress": "Place canned beverage on shelf",
        "steps": [
            {
                "left": ["wait"],
                "right": ["rotate yaw -5.0", "move x +20.0", "move z -10.0", "grip -4.0"],
            },
            {
                "left": ["wait"],
                "right": ["move x +10.0", "grip -2.0"],
            },
        ],
    }
    raw_row = {
        "images": img_paths,
        "messages": [
            {
                "role": "user",
                "content": (
                    "cam_high: <image>\ncam_low: <image>\ncam_left_wrist: <image>\ncam_right_wrist: <image>\n"
                    + json.dumps(
                        {
                            "task": "Place canned beverage on shelf",
                            "state": {
                                "left": {
                                    "position_mm": [100.0, 700.0, 200.0],
                                    "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                                    "carriage_mm": 30.0,
                                },
                                "right": {
                                    "position_mm": [150.0, 200.0, 180.0],
                                    "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                                    "carriage_mm": 30.0,
                                },
                            },
                        }
                    )
                ),
            },
            {"role": "assistant", "content": json.dumps(gt_answer)},
        ],
    }
    task = task_spec_from_fineart_row(raw_row, task_id="fa_0")
    proto = FineARTEeDeltaProtocol(position_unit="cm")
    composer = RewardComposer(RewardConfig(mode="progress_delta"))

    def run_with_response(response_text: str):
        runner = EpisodeRunner(
            backend=create_env_backend("offline_fineart"),
            protocol=proto,
            verifier=create_verifier("offline_fineart"),
            budget=ContextBudget(max_turns=1),
        )
        rec = runner.run_episode(task, lambda _m, _f, _t: response_text)
        t0 = rec.turns[0]
        reward = composer.score_turn(
            t0.verify,
            parse_error=t0.parse_error,
            execution_error=t0.execution_error if t0.parse_error is None else None,
            is_terminal=True,
        )
        return rec, reward

    # 1. Exact GT match (converted to cm for policy output!) -> score == 1.0, success == True
    exact_cm = json.dumps(
        {
            "progress": "Place canned beverage on shelf",
            "steps": [
                {
                    "left": ["wait"],
                    "right": ["rotate yaw -5.0", "move x +2.0", "move z -1.0", "grip -4.0"],
                },
                {
                    "left": ["wait"],
                    "right": ["move x +1.0", "grip -2.0"],
                },
            ],
        }
    )
    rec_exact, r_exact = run_with_response(exact_cm)
    assert rec_exact.success is True
    assert rec_exact.terminated is True
    assert len(rec_exact.turns) == 1
    assert r_exact == pytest.approx(1.0)

    # 2. Small numerical error -> high dense reward but < exact
    near_cm = json.dumps(
        {
            "progress": "Place canned beverage",
            "steps": [
                {
                    "left": ["wait"],
                    "right": ["rotate yaw -4.0", "move x +1.5", "move z -0.8", "grip -3.5"],
                },
                {
                    "left": ["wait"],
                    "right": ["move x +0.9", "grip -2.0"],
                },
            ],
        }
    )
    rec_near, r_near = run_with_response(near_cm)
    assert 0.7 < r_near < r_exact

    # 3. Wrong direction / wrong arm / wrong gripper sign -> much lower reward
    bad_cm = json.dumps(
        {
            "progress": "Open drawer",
            "steps": [
                {
                    "left": ["move x -10.0"],
                    "right": ["move x -10.0", "grip +10.0"],
                }
            ],
        }
    )
    rec_bad, r_bad = run_with_response(bad_cm)
    assert rec_bad.success is False
    assert r_bad < r_near

    # 4. Gripper safety violation (30mm + 20mm = 50mm > 44mm) triggers penalty
    unsafe_cm = json.dumps(
        {
            "progress": "Place canned beverage on shelf",
            "steps": [
                {
                    "left": ["wait"],
                    "right": ["rotate yaw -5.0", "move x +2.0", "move z -1.0", "grip +20.0"],
                },
                {"left": ["wait"], "right": ["move x +1.0"]},
            ],
        }
    )
    rec_unsafe, r_unsafe = run_with_response(unsafe_cm)
    assert rec_unsafe.success is False
    assert rec_unsafe.turns[0].execution_error is not None
    assert r_unsafe < r_near

    # 5. Parse error yields negative reward
    rec_err, r_err = run_with_response("not json at all")
    assert rec_err.turns[0].parse_error is not None
    assert r_err < 0.0
