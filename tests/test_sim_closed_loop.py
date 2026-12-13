"""Unit tests for EnvGuard, StdioJsonRpcServer (with stdout isolation),
WebsocketEnvServer / RemoteWebsocketEnvBackend, and closed-loop simulation evaluation.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from wmllm.agent import EmbodiedAgent, MockPolicyClient, ShadowSimFutureSimulator
from wmllm.api import (
    ActionChunk,
    ActionSpace,
    AgentMode,
    FineARTEeDeltaProtocol,
    ParseError,
    StepOutcome,
    TaskSpec,
    ThinkMode,
)
from wmllm.workflow.context import ContextBudget
from wmllm.env import (
    EnvGuard,
    MockEnvBackend,
    SubprocessRpcEnvBackend,
    WebsocketEnvServer,
    create_env,
)
from wmllm.eval.sim_closed_loop import evaluate_sim_closed_loop, main as sim_eval_main


def test_calibrated_robotwin_isolates_temp_and_checks_completion(tmp_path, monkeypatch):
    wrapper = Path(__file__).resolve().parents[1] / "scripts/eval/run_robotwin_calibrated.py"
    monkeypatch.setenv("NANOASTRA_ROOT", str(tmp_path))
    script = tmp_path / "scripts/eval_robotwin.py"
    script.parent.mkdir()
    script.write_text("""
from pathlib import Path
import sys, tempfile
assert sys.argv[-2:] == ["--mode", "paused"]
print(tempfile.gettempdir())
""")
    output = tmp_path / "results"
    cmd = [sys.executable, str(wrapper), "--output", str(output),
           "--start_episode", "7", "--episodes", "1", "--mode", "paused"]
    missing = subprocess.run(cmd, capture_output=True, text=True)
    assert missing.returncode and "episode_007" in missing.stderr
    scratch = Path(missing.stdout.strip())
    assert "aloha-agilex" in scratch.name and not scratch.exists()
    script.write_text(script.read_text() + """
result = Path(sys.argv[2]) / "episode_007/result.json"
result.parent.mkdir(parents=True)
result.write_text('{"success":false}')
""")
    subprocess.run(cmd, check=True)
    repeated = subprocess.run(cmd, capture_output=True, text=True)
    assert repeated.returncode and "new output directory" in repeated.stderr


def test_env_guard_bounds_nan_clamp_exception_and_intervention() -> None:
    proto = FineARTEeDeltaProtocol(position_unit="cm")
    raw_env = MockEnvBackend()
    guarded = EnvGuard(
        raw_env,
        position_bounds_mm={"x": (-50.0, 150.0), "y": (-150.0, 150.0), "z": (0.0, 200.0)},
        carriage_bounds_mm=(0.0, 44.0),
        clamp_gripper=False,
    )
    obs0 = guarded.reset(TaskSpec(task_id="guard_t", instruction="Test safety"))

    # 1) Gripper OOB rejected before touching inner env
    oob_grip = proto.parse_response(
        '{"progress":"bad_grip","steps":[{"left":["wait"],"right":["grip +20.0"]}]}'
    )  # 40 + 20 = 60 > 44 mm
    out_grip = guarded.step(oob_grip)
    assert out_grip.executed_steps == 0
    assert out_grip.info.get("guard_rejected") is True
    assert "outside [0.0, 44.0] mm" in (out_grip.feedback or "")
    assert raw_env._step_index == 0

    # 2) Workspace X bound violation rejected
    oob_pos = proto.parse_response(
        '{"progress":"bad_x","steps":[{"left":["wait"],"right":["move x +20.0"]}]}'
    )  # 0 + 200mm > 150mm
    out_pos = guarded.step(oob_pos)
    assert out_pos.executed_steps == 0
    assert "exits workspace bounds" in (out_pos.feedback or "")

    # 3) NaN in continuous VLA ActionChunk vector rejected
    nan_chunk = ActionChunk.from_vectors([[0.1, float("nan"), 0.3]], space=ActionSpace.JOINT_POS)
    out_nan = guarded.step(nan_chunk)
    assert out_nan.executed_steps == 0
    assert "NaN or Inf" in (out_nan.feedback or "")

    # 4) clamp_gripper=True clamps safely into [0, 44] mm and executes
    clamping_guard = EnvGuard(raw_env, carriage_bounds_mm=(0.0, 44.0), clamp_gripper=True)
    clamping_guard.reset(TaskSpec(task_id="clamp_t", instruction="Test clamp"))
    out_clamped = clamping_guard.step(oob_grip)
    assert out_clamped.executed_steps == 1
    assert out_clamped.observation.arms["right"].carriage_mm == pytest.approx(44.0)

    # 5) Human intervention & controller exception handling
    class _TeleopAndFaultEnv(MockEnvBackend):
        def __init__(self) -> None:
            super().__init__()
            self.fail_next = True

        def step(self, action: Any) -> StepOutcome:
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("IK solver failed to converge")
            base = super().step(action)
            return StepOutcome(
                observation=base.observation,
                executed_steps=base.executed_steps,
                feedback=base.feedback,
                intervened=True,
                executed_action={"teleop": "gamepad_override"},
            )

    hil_guard = EnvGuard(_TeleopAndFaultEnv())
    hil_guard.reset(TaskSpec(task_id="hil", instruction="Teleop"))
    valid_act = proto.parse_response(
        '{"progress":"move","steps":[{"left":["wait"],"right":["move x +1.0"]}]}'
    )
    err_out = hil_guard.step(valid_act)
    assert err_out.executed_steps == 0
    assert "IK solver failed to converge" in (err_out.feedback or "")

    hil_out = hil_guard.step(valid_act)
    assert hil_out.intervened is True
    assert "[HUMAN_INTERVENED]" in (hil_out.feedback or "")
    assert hil_out.executed_action == {"teleop": "gamepad_override"}
    assert obs0.step_index == 0


def test_stdio_json_rpc_server_isolates_noisy_stdout(tmp_path: Path) -> None:
    worker_script = tmp_path / "noisy_sim_worker.py"
    worker_script.write_text(
        """
import os, sys
from wmllm.env.mock import MockEnvBackend
from wmllm.env.rpc.server import StdioJsonRpcServer, isolate_stdout_for_rpc

class NoisyMockEnv(MockEnvBackend):
    def reset(self, task):
        print("SAPIEN C++ init banner on Python stdout")
        os.write(1, b"Raw fd=1 printf noise during reset\\n")
        return super().reset(task)

    def step(self, action):
        print("step: 1 / 400", end="\\r")
        os.write(1, b"Raw fd=1 printf noise during step\\n")
        return super().step(action)

if __name__ == "__main__":
    rpc_out = isolate_stdout_for_rpc()
    StdioJsonRpcServer(NoisyMockEnv, out_stream=rpc_out, redirect_stdout=False).serve_forever()
""".lstrip(),
        encoding="utf-8",
    )

    proto = FineARTEeDeltaProtocol(position_unit="cm")
    wm_root = str(Path(__file__).resolve().parents[1])
    rpc_env = SubprocessRpcEnvBackend(
        [sys.executable, str(worker_script)],
        env={"PYTHONPATH": wm_root, "PATH": "/usr/bin:/bin"},
        timeout_s=10.0,
    )
    try:
        obs = rpc_env.reset(TaskSpec(task_id="noisy", instruction="Pick and place"))
        assert obs.step_index == 0
        chunk = ActionChunk.from_batch(
            proto.parse_response(
                '{"progress":"reach","steps":['
                '{"left":["wait"],"right":["move x +10.0","move z -8.0"]},'
                '{"left":["wait"],"right":["grip -30.0"]}'
                "]}"
            )
        )
        outcome = rpc_env.step(chunk)
        assert outcome.executed_steps == 2
        assert rpc_env.privileged_state()["grasped"] is True
    finally:
        rpc_env.close()


def test_remote_websocket_env_and_closed_loop_evaluator(tmp_path: Path) -> None:
    class _SnapMockEnv(MockEnvBackend):
        def snapshot(self) -> tuple[list[float], int]:
            return (list(self._right), self._step_index)

        def restore(self, snap: tuple[list[float], int]) -> None:
            self._right = list(snap[0])
            self._step_index = snap[1]

    env_server = WebsocketEnvServer(_SnapMockEnv, host="127.0.0.1", port=0)
    env_uri = env_server.start_background()

    try:
        remote_env = create_env("remote", uri=env_uri)
        try:
            mock_client = MockPolicyClient(
                [
                    # 1st turn triggers guard OOB -> tests feedback_adaptation_rate
                    '{"progress":"oob","steps":[{"left":["wait"],"right":["grip +20.0"]}]}',
                    # 2nd-4th turns adapt to feedback and complete pick-and-place
                    '{"progress":"grasp","steps":['
                    '{"left":["wait"],"right":["move x +10.0","move z -8.0"]},'
                    '{"left":["wait"],"right":["grip -30.0"]}'
                    "]}",
                    '{"progress":"carry","steps":['
                    '{"left":["wait"],"right":["move z +8.0"]},'
                    '{"left":["wait"],"right":["move y +10.0","move z -8.0"]}'
                    "]}",
                    '{"progress":"place","steps":[{"left":["wait"],"right":["grip +25.0"]}]}',
                ]
            )
            agent = EmbodiedAgent(mock_client, mode=AgentMode.DIRECT)
            task = TaskSpec(task_id="remote_pick", instruction="Place object in bin")

            summary, records = evaluate_sim_closed_loop(
                env=remote_env,
                agent=agent,
                tasks=[task],
                max_turns=6,
                use_guard=True,
                out_dir=tmp_path / "sim_eval_out",
            )
            assert summary["num_episodes"] == 1
            assert summary["success_rate"] == 1.0
            assert summary["episodes_with_feedback"] == 1
            assert summary["feedback_adaptation_rate"] == 1.0
            assert len(records) == 1 and records[0].success is True
            assert (tmp_path / "sim_eval_out" / "summary.json").is_file()
            assert (tmp_path / "sim_eval_out" / "trajectories.jsonl").is_file()

            # Verify remote snapshot/restore works symmetrically over WebSocket
            remote_env.reset(task)
            sim_lookahead = ShadowSimFutureSimulator(EnvGuard(remote_env))
            cand = agent.protocol.parse_response(
                '{"progress":"trial","steps":[{"left":["wait"],"right":["move x +2.0"]}]}'
            )
            pred = sim_lookahead.simulate(task, records[0].turns[0].action and env_server and remote_env.reset(task), ActionChunk.from_batch(cand))
            assert pred.acceptable is True
        finally:
            remote_env.close()
    finally:
        env_server.shutdown()

    # Also verify CLI baseline entrypoint (`--env mock --agent all_wait`)
    cli_out = tmp_path / "cli_wait_out"
    rc = sim_eval_main(
        [
            "--env",
            "mock",
            "--tasks",
            "mock_pick",
            "--agent",
            "all_wait",
            "--max-turns",
            "2",
            "--out-dir",
            str(cli_out),
        ]
    )
    assert rc == 0
    cli_summary = json.loads((cli_out / "summary.json").read_text(encoding="utf-8"))
    assert cli_summary["success_rate"] == 0.0
    assert cli_summary["num_episodes"] == 1


def test_context_window_unpaired_turn_cleanup_and_run_task_dry_run() -> None:
    """Ensure ContextWindow discards pending turn if generation fails on both attempts."""
    env = MockEnvBackend()
    task = TaskSpec(task_id="parse_retry_check", instruction="Move right arm")
    obs = env.reset(task)

    mock_client = MockPolicyClient(
        [
            "invalid_turn_1_first",
            "invalid_turn_1_second",
            '{"progress":"turn2_ok","steps":[{"left":["wait"],"right":["move x +2.0"]}]}',
        ]
    )
    custom_budget = ContextBudget(max_turns=6, max_history_turns=2, think_mode=ThinkMode.SLOW_SHORT)
    agent = EmbodiedAgent(
        mock_client,
        mode=AgentMode.DIRECT,
        think_mode=ThinkMode.FAST,
        budget=custom_budget,
        retry_on_parse_error=True,
    )
    with pytest.raises(ParseError):
        agent.act(task, obs)

    # Next turn MUST NOT raise RuntimeError("Cannot push a new observation...")
    chunk2 = agent.act(task, obs, feedback="Previous output was invalid JSON.")
    assert chunk2.progress == "turn2_ok"

    # Verify run_task.sh --dry-run with --MODEL_DIR
    wm_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [
            "bash",
            str(wm_root / "scripts" / "run" / "run_task.sh"),
            "--dry-run",
            "--ENV=robotwin",
            "--TASKS=click_bell",
            "--MODEL_DIR=/tmp/fake_ckpt",
            "--MODE=lookahead",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "sglang.launch_server" in res.stdout
    assert "sim-closed-loop" in res.stdout

