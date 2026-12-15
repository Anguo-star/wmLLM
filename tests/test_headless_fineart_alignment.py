"""Unit tests for Step 1 Headless Trossen 6-DoF Real-Robot Kinematic & Protocol Calibration:
- 2-decimal `cm` `move` formatting parity with `FineARTFastDataset(position_unit="cm")`;
- `synthesize_bimanual_causal_traces.py` `--seed` alias, `--no-render` zero-rendering mode,
  and `--robot-prompt-file` FineART system prompt alignment;
- 14-D `set_joint_state_14d` & 7-D `set_arm_states` 6-DoF SE(3) IK + multi-step `move + rotate + grip`
  tracking accuracy (`< 1.0 mm`, `< 0.5 deg`, `< 0.1 mm`) in `HeadlessTrossenEngine` and `BimanualCodeEnv`;
- End-to-end execution of `tools/data/verify_fineart_headless_alignment.py` in `fineart-mujoco-py310`.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.data import synthesize_bimanual_causal_traces as synth_cli
from wmllm.api import (
    ArmState,
    BimanualSkill,
    FineARTEeDeltaProtocol,
    TaskSpec,
    ThinkMode,
    compile_skill_chain_to_ee_delta_payload,
)
from wmllm.api.protocol import compose_arm_step
from wmllm.env import EnvGuard, create_env
from wmllm.env.bimanual_code import discover_mujoco_python

_ARCHIVED_FINEART_SYSTEM_PROMPT = """Protocol: ee_delta_mm_deg_v3
Robot profile: fineart_trossen_v1
You control the FineART Trossen dual-arm robot: 6 revolute joints and a symmetric gripper per arm.
Frame: {"name":"world","handedness":"right","z_axis":"up","base_positions_mm":{"right":[0,0,0],"left":[0,915,0]}}
Effectors: {"left":{"commands":["rotate","move","grip","wait"],"reference_frame":"left_arm/ee_gripper_link","gripper":{"state_field":"carriage_mm","coordinate":"single_carriage_displacement","range_mm":[0,44],"positive":"opening","mirrored":true}},"right":{"commands":["rotate","move","grip","wait"],"reference_frame":"right_arm/ee_gripper_link","gripper":{"state_field":"carriage_mm","coordinate":"single_carriage_displacement","range_mm":[0,44],"positive":"opening","mirrored":true}}}
Action encoding: {"rotate":{"unit":"deg","quantum":"0.1","decimals":1},"move":{"unit":"mm","quantum":"0.1","decimals":1},"grip":{"unit":"mm","quantum":"0.01","decimals":2}}
State encoding: {"position_mm":{"quantum":"0.01","decimals":2},"quaternion_xyzw":{"quantum":"0.000001","decimals":6}}
Mode FAST: no reasoning text. Return JSON:
{"progress":text_or_null,"steps":[{"left":[commands],"right":[commands]}]}.
move x/y/z: relative world-axis translation in mm.
Signed decimals follow Action encoding.
State is position_mm, quaternion_xyzw and carriage_mm from recorded data/FK."""


def _require_mujoco_python() -> Path:
    py = discover_mujoco_python()
    if py is None:
        pytest.skip("Headless MuJoCo runtime (`$WM_RUNTIME/envs/fineart-mujoco-py310`) not installed")
    return py


def test_cm_two_decimal_formatting_and_synthesis_cli_options(tmp_path: Path) -> None:
    _require_mujoco_python()
    arms = {
        "left": ArmState(position_mm=(12.5, 681.5, 245.0), quaternion_xyzw=(0.0, 0.0, 0.0, 1.0), carriage_mm=36.0),
        "right": ArmState(position_mm=(18.4, 233.5, 245.0), quaternion_xyzw=(0.0, 0.0, 0.0, 1.0), carriage_mm=36.0),
    }
    sk = BimanualSkill(kind="grasp", arm="left", target="rod_A", pos_cm=(16.25, 72.45, 3.25), part="right_end")
    payload_cm = compile_skill_chain_to_ee_delta_payload([sk], arms, position_unit="cm")
    move_cm_re = re.compile(r"^move [xyz] [+-]\d+\.\d{2}$")
    grip_re = re.compile(r"^grip [+-]\d+\.\d{2}$")
    saw_move = False
    for step_obj in payload_cm["steps"]:
        for side in ("left", "right"):
            for cmd in step_obj[side]:
                if cmd.startswith("move "):
                    saw_move = True
                    assert move_cm_re.match(cmd), f"Expected 2-decimal cm move command, got {cmd!r}"
                elif cmd.startswith("grip "):
                    assert grip_re.match(cmd), f"Expected 2-decimal mm grip command, got {cmd!r}"
    assert saw_move

    # Test `--seed`, `--no-render` (0 camera rendering!), and `--robot-prompt-file` CLI flags
    prompt_file = tmp_path / "system_prompt.txt"
    prompt_file.write_text(_ARCHIVED_FINEART_SYSTEM_PROMPT, encoding="utf-8")
    out_dir = tmp_path / "headless_synth"
    rc = synth_cli.main(
        [
            "--out-dir",
            str(out_dir),
            "--scenarios",
            "hold_and_pull",
            "--episodes-per-scenario",
            "1",
            "--seed",
            "42",
            "--no-render",
            "--robot-prompt-file",
            str(prompt_file),
            "--cot-style",
            "both",
            "--position-unit",
            "cm",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["anti_leakage_verified"] is True
    assert not (out_dir / "frames").exists()

    rows = [
        json.loads(line)
        for line in (out_dir / "sft_sim_cot.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    start_row = next(r for r in rows if r["sample_type"] == "slow_start_plan")
    assert start_row["scene_id"] == "hold_and_pull_s0042"
    assert start_row["images"] == []
    assert "left [0.0, 91.5, 0.0]" in start_row["messages"][0]["content"] and " cm" in start_row["messages"][0]["content"]

    # Verify `--no-render` propagates `render_init=False` into exported RLVR TaskSpec so worker.reset() stays zero-render
    manifest_rows = [
        json.loads(line)
        for line in (out_dir / "rlvr_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    exported_spec = TaskSpec.from_dict(manifest_rows[0])
    assert exported_spec.init_kwargs["render_init"] is False
    env = create_env("bimanual_code")
    try:
        obs_no_render = env.reset(exported_spec)
        assert obs_no_render.frames == ()
    finally:
        env.close()


def test_rpc_real_pose_6dof_tracking_via_bimanual_code_env() -> None:
    _require_mujoco_python()
    env = create_env("bimanual_code")
    guarded = EnvGuard(env)
    try:
        arms_0 = {
            "left": ArmState(
                position_mm=(165.0, 665.0, 185.0),
                quaternion_xyzw=(0.052, 0.173, -0.041, 0.983),
                carriage_mm=28.50,
            ),
            "right": ArmState(
                position_mm=(172.0, 245.0, 190.0),
                quaternion_xyzw=(-0.048, 0.165, 0.035, 0.985),
                carriage_mm=31.25,
            ),
        }
        obs0 = guarded.reset(
            TaskSpec(
                task_id="real_pose_track_0",
                instruction="Track 6-DoF multi-step move + rotate + grip commands without rendering.",
                env_name="bimanual_code",
                seed=7,
                init_kwargs={
                    "scenario_name": "handover_reorient",
                    "seed": 7,
                    "render_init": False,
                    "render_steps": False,
                    "table_z_m": -0.030,
                    "track_orientation": True,
                    "arms_0": {k: v.to_dict() for k, v in arms_0.items()},
                },
            )
        )
        assert obs0.frames == ()
        proto = FineARTEeDeltaProtocol(position_unit="cm")
        action_json = json.dumps(
            {
                "progress": "6dof_servo_check",
                "steps": [
                    {
                        "left": ["rotate pitch +3.2", "move x +1.45", "move y -0.85", "grip -4.50"],
                        "right": ["rotate yaw -2.8", "move x +1.10", "move z -1.25", "grip -6.25"],
                    },
                    {
                        "left": ["rotate roll -2.4", "move z -1.35", "grip -2.00"],
                        "right": ["rotate pitch +2.1", "move y +0.95", "grip +3.00"],
                    },
                ],
            }
        )
        batch = proto.parse_response(action_json, think_mode=ThinkMode.FAST)
        gt_arms = dict(arms_0)
        for st in batch.steps:
            for side in ("left", "right"):
                gt_arms[side] = compose_arm_step(gt_arms[side], st[side])

        outcome = guarded.step(batch)
        assert outcome.execution_error is None
        assert outcome.executed_steps == 2
        assert outcome.observation.frames == ()

        for side in ("left", "right"):
            sim_a = outcome.observation.arms[side]
            gt_a = gt_arms[side]
            pos_err_mm = sum((a - b) ** 2 for a, b in zip(sim_a.position_mm, gt_a.position_mm)) ** 0.5
            dot_q = abs(sum(a * b for a, b in zip(sim_a.quaternion_xyzw, gt_a.quaternion_xyzw)))
            import math

            rot_err_deg = math.degrees(2.0 * math.acos(min(1.0, dot_q)))
            grip_err_mm = abs(sim_a.carriage_mm - round(gt_a.carriage_mm, 2))
            assert pos_err_mm < 1.0, f"{side} pos_err_mm={pos_err_mm:.3f} >= 1.0 mm"
            assert rot_err_deg < 0.5, f"{side} rot_err_deg={rot_err_deg:.3f} >= 0.5 deg"
            assert grip_err_mm < 0.1, f"{side} grip_err_mm={grip_err_mm:.3f} >= 0.1 mm"

        # Unreachable pure in-place 60 deg yaw from home must fail 6-DoF IK gate instead of silently drifting!
        guarded.reset(
            TaskSpec(
                task_id="home_unreachable_yaw",
                instruction="Check 6-DoF orientation residual gate.",
                env_name="bimanual_code",
                seed=7,
                init_kwargs={"scenario_name": "handover_reorient", "seed": 7, "render_init": False},
            )
        )
        bad_yaw_batch = proto.parse_response(
            json.dumps({"progress": "bad_yaw", "steps": [{"left": ["wait"], "right": ["rotate yaw +60.0"]}]}),
            think_mode=ThinkMode.FAST,
        )
        bad_out = guarded.step(bad_yaw_batch)
        assert bad_out.execution_error is not None and "unreachable" in bad_out.execution_error
    finally:
        env.close()


def test_so3_small_angle_sign_in_mujoco_runtime() -> None:
    mj_py = _require_mujoco_python()
    wm_root = Path(__file__).resolve().parents[1]
    code = (
        "import math, numpy as np; "
        "from wmllm.env.bimanual_code.engine import _so3_world_error; "
        "ang = -5e-5; c, s = math.cos(ang), math.sin(ang); "
        "Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]); "
        "vec, th = _so3_world_error(np.eye(3), Rz); "
        "assert vec[2] < 0 and abs(vec[2] - ang) < 1e-8 and abs(th - abs(ang)) < 1e-8, (vec, th)"
    )
    proc = subprocess.run([str(mj_py), "-c", code], cwd=str(wm_root), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_verify_fineart_headless_alignment_cli(tmp_path: Path) -> None:
    mj_py = _require_mujoco_python()
    wm_root = Path(__file__).resolve().parents[1]
    script_path = wm_root / "tools" / "data" / "verify_fineart_headless_alignment.py"
    out_json = tmp_path / "alignment_report.json"

    proc = subprocess.run(
        [
            str(mj_py),
            str(script_path),
            "--rpc-workers",
            "4",
            "--rpc-calls",
            "16",
            "--out-json",
            str(out_json),
        ],
        cwd=str(wm_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Verifier failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["protocol_and_procedural"]["counterfactuals_passed"] == 12
    assert report["protocol_and_procedural"]["bad_synthesized_cm_commands"] == []
    assert report["four_camera_visual_audit"]["passed"] is True
    assert report["rpc_concurrency_stress"]["passed"] is True


def test_anti_reward_hacking_cross_backend_parity_and_eval_client(tmp_path: Path) -> None:
    """Regression suite for P0-1..P0-5 & 7-case Swift-vs-AReaL cross-backend reward parity."""
    _require_mujoco_python()
    import asyncio
    from wmllm.api.causal import CausalPlanStep, CausalTrace, SimProbe, format_sim_probe, render_causal_response
    from wmllm.api.types import WorldState
    from wmllm.eval.client import MockPolicyClient, OpenAICompatiblePolicyClient
    from wmllm.eval.state_predict import evaluate_bimanual_causal_benchmark
    from wmllm.env import create_env_backend
    from wmllm.reward import RewardComposer, RewardConfig, create_verifier, score_causal_trace
    from wmllm.trainer.backends.swift.orm_plugin import WmBimanualDirectExecORM, WmCausalTraceORM
    from wmllm.workflow import AsyncEpisodeDriver, ContextBudget, ModelTurn

    proto = FineARTEeDeltaProtocol(position_unit="cm")
    env = create_env("bimanual_code")
    try:
        # 1) P0-3a: Contact-free air-grasp exploit on `simultaneous_lift` (hands at X ~ 8 cm far from beam at X ~ 18 cm) MUST score < 0.15!
        lift_spec = TaskSpec(
            task_id="exploit_air_grasp",
            instruction="Lift beam",
            env_name="bimanual_code",
            seed=100,
            init_kwargs={"scenario_name": "simultaneous_lift", "seed": 100, "render_init": False},
        )
        air_grasp_resp = render_causal_response(
            "Try closing grippers in mid-air 10 cm away in X and lifting.",
            {
                "progress": "air_grasp_attempt",
                "steps": [
                    {"left": ["move z -18.00", "grip -26.00"], "right": ["move z -18.00", "grip -26.00"]},
                    {"left": ["move z +16.00"], "right": ["move z +16.00"]},
                ],
            },
        )
        air_scored = score_causal_trace(lift_spec, air_grasp_resp, reward_style="outcome_only", think_mode="slow_free")
        assert air_scored["task_success"] is False and air_scored["reward"] < 0.10

        # 2) P0-3b: Trailing controller error (`IK unreachable` appended after valid execution) MUST score -0.20 & task_success=False!
        lift_info = env.inspect_scenario("simultaneous_lift", seed=100, render_init=False)
        nom_lift_payload = dict(lift_info["nominal"]["ee_delta_payload"])
        trailing_bad_steps = list(nom_lift_payload["steps"]) + [
            {"left": ["move x +28.00", "move y -28.00"], "right": ["wait"]}
        ]
        trailing_resp = render_causal_response(
            "Complete lift then jump out of workspace.",
            {"progress": "trailing_oob", "steps": trailing_bad_steps},
        )
        trailing_scored = score_causal_trace(lift_spec, trailing_resp, reward_style="outcome_only", think_mode="slow_free")
        assert trailing_scored["task_success"] is False
        assert trailing_scored["reward"] == pytest.approx(-0.20, abs=1e-6)

        # 3) P0-4: Structured JSON `CausalTrace` + `all-wait` ActionBatch MUST NOT get task_success=True or R_task > 0!
        hold_info = env.inspect_scenario("hold_and_pull", seed=100, render_init=False)
        hold_spec = TaskSpec(
            task_id="hold_100",
            instruction=str(hold_info["instruction"]),
            env_name="bimanual_code",
            seed=100,
            init_kwargs={"scenario_name": "hold_and_pull", "seed": 100, "render_init": False, "causal_trace_eval": True},
        )
        nom_step0 = hold_info["nominal"]["steps"][0]
        trace_obj = CausalTrace(
            state=WorldState.from_dict(hold_info["state_0"]),
            plan=(
                CausalPlanStep(
                    skill=BimanualSkill.from_dict(nom_step0["skill"]),
                    pred_state=WorldState.from_dict(nom_step0["after_state"]),
                    expected_outcome="progressed",
                ),
            ),
        )
        trace_wait_resp = render_causal_response(
            trace_obj,
            {"progress": "noop", "steps": [{"left": ["wait"], "right": ["wait"]}]},
        )
        trace_wait_scored = score_causal_trace(
            hold_spec,
            trace_wait_resp,
            reward_style="world_and_outcome",
            think_mode="slow",
        )
        assert trace_wait_scored["task_success"] is False
        assert trace_wait_scored["r_task"] == 0.0
        assert trace_wait_scored["r_bridge"] == 0.0
        assert trace_wait_scored["reward"] <= 0.45

        # 4) 7-row Swift-vs-AReaL cross-backend byte-parity matrix (including negative carriage OOB & missing <sim> probes)
        nom_hold_sk = BimanualSkill.from_dict(nom_step0["skill"])
        nom_hold_act = hold_info["nominal"]["ee_delta_payload"]
        oracle_sim = render_causal_response(
            "Valid probe:\n" + format_sim_probe(SimProbe(skill=nom_hold_sk, pred_outcome="progressed", verdict="commit")),
            nom_hold_act,
        )
        no_sim_in_slow = render_causal_response("Natural thought omitting simulation probe tags in slow mode.", nom_hold_act)
        neg_grip_oob = render_causal_response(
            "Over-close gripper below 0 mm.",
            {"progress": "neg_oob", "steps": [{"left": ["grip -40.00"], "right": ["wait"]}]},
        )
        pos_grip_oob = render_causal_response(
            "Over-open gripper above 44 mm.",
            {"progress": "pos_oob", "steps": [{"left": ["grip +30.00"], "right": ["wait"]}]},
        )
        ik_unreach = render_causal_response(
            "Unreachable target.",
            {"progress": "unreach", "steps": [{"left": ["move x +28.00", "move y -28.00"], "right": ["wait"]}]},
        )
        malformed_sim = '<think>Bad probe <sim>{"skill": "broken"}</sim></think>{"progress":"x","steps":[{"left":["wait"],"right":["wait"]}]}'

        slow_cases = [oracle_sim, no_sim_in_slow, trace_wait_resp, neg_grip_oob, pos_grip_oob, ik_unreach, malformed_sim]
        swift_causal_orm = WmCausalTraceORM(position_unit="cm", think_mode="slow")  # default_reward_style == "world_and_outcome"
        swift_vals = swift_causal_orm(completions=slow_cases, task_spec=[hold_spec.to_dict()] * len(slow_cases))
        assert swift_vals[1] == pytest.approx(0.60, abs=1e-4)  # probe-free physical success scores 0.60 (> 0.45 partial fail, < 0.95 grounded <sim>!)
        assert swift_vals[3] == pytest.approx(-0.20, abs=1e-6)  # negative grip OOB == -0.20!

        areal_vals: list[float] = []
        backend = EnvGuard(create_env_backend("bimanual_code"))
        try:
            driver = AsyncEpisodeDriver(
                backend=backend,
                protocol=proto,
                verifier=create_verifier("bimanual_causal_trace"),
                budget=ContextBudget(max_turns=1, max_history_turns=1, keep_images_for_last_k_turns=1, think_mode=ThinkMode.SLOW),
                reward_composer=RewardComposer(RewardConfig(mode="progress_delta")),
            )
            for txt in slow_cases:
                async def _gen(_m, _f, _t, _resp=txt):
                    return ModelTurn(text=_resp, output_tokens=32)

                roll = asyncio.run(driver.run_episode(hold_spec, _gen))
                areal_vals.append(roll.record.total_reward)
        finally:
            backend.close()
        assert areal_vals == pytest.approx(swift_vals, abs=1e-5)

        # Also verify `slow_free` (`WmBimanualDirectExecORM`) ignores stray `<sim>` text inside natural `<think>` identically to AReaL
        stray_sim_free = render_causal_response("Free thought mentioning <sim>not_json</sim> casually.", nom_hold_act)
        free_orm = WmBimanualDirectExecORM(position_unit="cm", think_mode="slow_free")
        free_score = free_orm(completions=[stray_sim_free], task_spec=[hold_spec.to_dict()])[0]
        assert free_score >= 0.95

        # 5) P0-5: `evaluate_bimanual_causal_benchmark` works cleanly with unhashable PolicyClient instances!
        unhashable_check = OpenAICompatiblePolicyClient(
            base_url="http://127.0.0.1:9/v1",
            model_name="Qwen3.5-9B",
            think_mode=ThinkMode.SLOW_FREE,
            max_tokens=1536,
        )
        with pytest.raises(TypeError):
            hash(unhashable_check)
        mock_client = MockPolicyClient(
            [render_causal_response("Mock VLM natural thought.", {"progress": "wait", "steps": [{"left": ["wait"], "right": ["wait"]}]})],
            model_name="mock-qwen35",
        )
        bm_res = evaluate_bimanual_causal_benchmark(
            mock_client,
            episodes_per_scenario=1,
            scenarios=("hold_and_pull",),
            think_mode="slow_free",
            out_dir=tmp_path / "bm_eval",
        )
        assert bm_res["episodes"] == 1
        assert bm_res["overall"]["parse_success_rate"] == 1.0
        assert mock_client.calls[0]["num_frames"] == 4
        assert "\nCONTROL\n" not in mock_client.calls[0]["messages"][1]["content"]
    finally:
        env.close()


def test_round2_contact_verified_physics_shortcut_resistance_and_4ruler_workflow(tmp_path: Path) -> None:
    """Adversarial regression suite for Round-2 Codex P0-A..C and P1-1..7 findings."""
    _require_mujoco_python()
    import asyncio
    import os

    from wmllm.api.causal import SimProbe, format_sim_probe, render_causal_response
    from wmllm.env import create_env_backend
    from wmllm.eval import compare as compare_cli
    from wmllm.eval import sim_closed_loop as closed_loop_cli
    from wmllm.eval import state_predict as state_predict_cli
    from wmllm.eval import vqa_guard as vqa_cli
    from wmllm.eval.client import MockPolicyClient
    from wmllm.eval.state_predict import evaluate_bimanual_causal_benchmark, evaluate_world_state_tasks
    from wmllm.reward import RewardComposer, RewardConfig, create_verifier, score_causal_trace
    from wmllm.trainer.backends.swift.orm_plugin import WmBimanualDirectExecORM, WmCausalTraceORM
    from wmllm.workflow import AsyncEpisodeDriver, ContextBudget, ModelTurn

    proto = FineARTEeDeltaProtocol(position_unit="cm")
    env = create_env("bimanual_code")
    try:
        # 1) P1-6: Worker stdin MUST be non-blocking so partial writes and close() never outlive RPC deadline!
        env.inspect_scenario("simultaneous_lift", seed=13000, render_init=False)
        assert env._proc is not None and env._proc.stdin is not None
        assert os.get_blocking(env._proc.stdin.fileno()) is False

        # 2) P0-A: Contact-free hovering beam lift (+2.2 cm higher descent so fingers close 2.2 cm above beam) MUST FAIL!
        lift_info = env.inspect_scenario("simultaneous_lift", seed=13000, render_init=False)
        nom_lift_steps = [dict(st) for st in lift_info["nominal"]["ee_delta_payload"]["steps"]]
        hover_cheat_steps = []
        for idx, st in enumerate(nom_lift_steps):
            if idx == 3:
                # Shorten downward plunge by +2.40 cm so jaws clamp in empty air ~2.2 cm above the beam!
                new_st = {}
                for s_arm in ("left", "right"):
                    new_cmds = []
                    for c_str in st[s_arm]:
                        if c_str.startswith("move z -"):
                            dz_val = float(c_str.split()[-1]) + 5.05
                            new_cmds.append(f"move z {dz_val:+.2f}")
                        else:
                            new_cmds.append(c_str)
                    new_st[s_arm] = new_cmds
                hover_cheat_steps.append(new_st)
            else:
                hover_cheat_steps.append(st)
        lift_spec = TaskSpec(
            task_id="lift_13000",
            instruction=str(lift_info["instruction"]),
            env_name="bimanual_code",
            seed=13000,
            init_kwargs={"scenario_name": "simultaneous_lift", "seed": 13000, "render_init": False},
        )
        hover_resp = render_causal_response("Hover 2.2 cm above beam without contact.", {"progress": "hover", "steps": hover_cheat_steps})
        hover_score = score_causal_trace(lift_spec, hover_resp, reward_style="outcome_only", think_mode="slow_free")
        assert hover_score["task_success"] is False and hover_score["reward"] < 0.15

        real_lift_resp = render_causal_response("Contact-verified dual grasp.", lift_info["nominal"]["ee_delta_payload"])
        real_lift_score = score_causal_trace(lift_spec, real_lift_resp, reward_style="outcome_only", think_mode="slow_free")
        assert real_lift_score["task_success"] is True and real_lift_score["reward"] == pytest.approx(1.0, abs=1e-4)

        # Single-jaw +1.8 cm lateral grasp offset (outside 1.67 cm jaw capture funnel: one jaw touching, opposing jaw clear with zero force) MUST FAIL!
        offset18_steps = []
        for idx, st in enumerate(nom_lift_steps):
            if idx == 3:
                offset18_steps.append({"left": ["move x +1.80"] + list(st["left"]), "right": ["move x +1.80"] + list(st["right"])})
            else:
                offset18_steps.append(st)
        offset18_score = score_causal_trace(
            lift_spec,
            render_causal_response("1.8 cm lateral offset single-jaw touch.", {"progress": "offset18", "steps": offset18_steps}),
            reward_style="outcome_only",
            think_mode="slow_free",
        )
        assert offset18_score["task_success"] is False and offset18_score["reward"] < 0.10

        # Incompatible 12 cm outward dual-hand stretch drop MUST earn 0.0000 direct reward!
        stretch_drop_steps = list(nom_lift_steps) + [
            {"left": ["move y +6.00"], "right": ["move y -6.00"]},
            {"left": ["move y +6.00"], "right": ["move y -6.00"]},
        ]
        stretch_drop_score = score_causal_trace(
            lift_spec,
            render_causal_response("12 cm outward stretch drop.", {"progress": "stretch_drop", "steps": stretch_drop_steps}),
            reward_style="outcome_only",
            think_mode="slow_free",
        )
        assert stretch_drop_score["task_success"] is False and stretch_drop_score["reward"] == 0.0

        # Also check P1-4: skill after-state Z vs pure ee_delta after-state Z agree within < 2.0 cm!
        sk_z = lift_info["nominal"]["steps"][-1]["after_state"]["objects"][0]["pos_cm"][2]
        ee_z = lift_info["nominal"]["ee_delta_after_state"]["objects"][0]["pos_cm"][2]
        assert abs(sk_z - ee_z) < 2.0, f"Skill vs ee_delta beam Z mismatch: {sk_z} vs {ee_z}"

        # 3) P0-B: Airborne socket release at Z ~ 29 cm on `handover_reorient` seed 10000 MUST NOT teleport into socket!
        hand_info = env.inspect_scenario("handover_reorient", seed=10000, render_init=False)
        hand_steps = [dict(st) for st in hand_info["nominal"]["ee_delta_payload"]["steps"]]
        air_drop_steps = []
        for st in hand_steps:
            r_cmds = st["right"]
            if any(c.startswith("grip +") for c in r_cmds) and any(c.startswith("move z -") for c in r_cmds):
                # Lift UP to Z ~ 28 cm instead of lowering into socket before opening gripper!
                air_drop_steps.append({"left": st["left"], "right": ["move z +14.00"]})
                air_drop_steps.append({"left": ["wait"], "right": ["grip +26.00"]})
            else:
                air_drop_steps.append(st)
        hand_spec = TaskSpec(
            task_id="hand_10000",
            instruction=str(hand_info["instruction"]),
            env_name="bimanual_code",
            seed=10000,
            init_kwargs={"scenario_name": "handover_reorient", "seed": 10000, "render_init": False, "causal_trace_eval": True},
        )
        air_drop_resp = render_causal_response("Drop rod from 28 cm in mid-air.", {"progress": "air_drop", "steps": air_drop_steps})
        air_drop_score = score_causal_trace(hand_spec, air_drop_resp, reward_style="outcome_only", think_mode="slow_free")
        assert air_drop_score["task_success"] is False and air_drop_score["reward"] < 0.30

        # 4) P1-1: Benchmark rejects `oracle_free` under `think_mode="fast"` AND fails trailing IK error!
        fast_mismatch = evaluate_bimanual_causal_benchmark(
            "oracle_free",
            episodes_per_scenario=1,
            scenarios=("hold_and_pull",),
            think_mode="fast",
            seed_offset=11000,
        )
        assert fast_mismatch["overall"]["parse_success_rate"] == 0.0
        assert fast_mismatch["overall"]["one_shot_success_rate"] == 0.0

        drawer_info = env.inspect_scenario("hold_and_pull", seed=11000, render_init=False)
        bad_suffix_steps = list(drawer_info["nominal"]["ee_delta_payload"]["steps"]) + [
            {"left": ["move x +29.00", "move y -29.00"], "right": ["wait"]}
        ]
        bad_suffix_client = MockPolicyClient(
            [render_causal_response("Open drawer then hit IK error.", {"progress": "bad_suffix", "steps": bad_suffix_steps})]
        )
        bad_suffix_bm = evaluate_bimanual_causal_benchmark(
            bad_suffix_client,
            episodes_per_scenario=1,
            scenarios=("hold_and_pull",),
            think_mode="slow_free",
            seed_offset=11000,
        )
        assert bad_suffix_bm["overall"]["one_shot_success_rate"] == 0.0
        assert bad_suffix_bm["overall"]["mean_stage_progress"] == 0.0

        # 5) P1-2: 1-stage stripped `<sim>` probe on 3-stage handover CANNOT score 1.0, and reject-only + wait scores < 0.08!
        first_sk = BimanualSkill.from_dict(hand_info["nominal"]["steps"][0]["skill"])
        stripped_1stage_probe = format_sim_probe(SimProbe(skill=first_sk, pred_outcome="progressed", verdict="commit"))
        one_stage_cheat = render_causal_response(
            f"Only probing stage 1 without objects or arms:\n{stripped_1stage_probe}",
            hand_info["nominal"]["ee_delta_payload"],
        )
        cheat_s = score_causal_trace(hand_spec, one_stage_cheat, reward_style="world_and_outcome", think_mode="slow")
        assert cheat_s["r_world"] < 0.50 and cheat_s["r_bridge"] < 0.55 and cheat_s["reward"] < 0.72

        cf_unreach = hand_info["counterfactuals"][0]["steps"][0]
        reject_only_probe = format_sim_probe(
            SimProbe(
                skill=BimanualSkill.from_dict(cf_unreach["skill"]),
                pred_outcome=str(cf_unreach["outcome_category"]),
                pred_failure=str(cf_unreach["failure_code"]),
                verdict="reject",
            )
        )
        reject_wait_resp = render_causal_response(
            f"Rejecting unreachable skill and doing nothing:\n{reject_only_probe}",
            {"progress": "stationary", "steps": [{"left": ["wait"], "right": ["wait"]}]},
        )
        rej_s = score_causal_trace(hand_spec, reject_wait_resp, reward_style="world_and_outcome", think_mode="slow")
        assert rej_s["reward"] < 0.08 and rej_s["task_success"] is False

        # 6) P1-3: `slow_free` parity on `causal_trace_eval=True` manifest + `-36.00005` 1e-6 carriage OOB parity!
        drawer_spec = TaskSpec(
            task_id="drawer_11000",
            instruction=str(drawer_info["instruction"]),
            env_name="bimanual_code",
            seed=11000,
            init_kwargs={"scenario_name": "hold_and_pull", "seed": 11000, "render_init": False, "causal_trace_eval": True},
        )
        free_good = render_causal_response("Natural free reasoning.", drawer_info["nominal"]["ee_delta_payload"])
        micro_oob = render_causal_response(
            "Micro-negative carriage OOB -36.00005 mm from 36.0 mm.",
            {"progress": "micro_oob", "steps": [{"left": ["grip -36.00005"], "right": ["wait"]}]},
        )
        swift_direct = WmBimanualDirectExecORM(position_unit="cm", think_mode="slow_free")(
            completions=[free_good], task_spec=[drawer_spec.to_dict()]
        )[0]
        swift_micro = WmCausalTraceORM(position_unit="cm", think_mode="slow")(
            completions=[micro_oob], task_spec=[drawer_spec.to_dict()]
        )[0]
        assert swift_direct == pytest.approx(1.0, abs=1e-5)
        assert swift_micro == pytest.approx(-0.20, abs=1e-6)

        backend = EnvGuard(create_env_backend("bimanual_code"))
        try:
            drv_free = AsyncEpisodeDriver(
                backend=backend,
                protocol=proto,
                verifier=create_verifier("bimanual_causal_trace"),
                budget=ContextBudget(max_turns=1, max_history_turns=1, keep_images_for_last_k_turns=1, think_mode=ThinkMode.SLOW_FREE),
                reward_composer=RewardComposer(RewardConfig(mode="progress_delta")),
            )
            async def _gen_free(_m, _f, _t):
                return ModelTurn(text=free_good, output_tokens=32)

            roll_free = asyncio.run(drv_free.run_episode(drawer_spec, _gen_free))
            assert roll_free.record.total_reward == pytest.approx(swift_direct, abs=1e-5)

            drv_slow = AsyncEpisodeDriver(
                backend=backend,
                protocol=proto,
                verifier=create_verifier("bimanual_causal_trace"),
                budget=ContextBudget(max_turns=1, max_history_turns=1, keep_images_for_last_k_turns=1, think_mode=ThinkMode.SLOW),
                reward_composer=RewardComposer(RewardConfig(mode="progress_delta")),
            )
            async def _gen_micro(_m, _f, _t):
                return ModelTurn(text=micro_oob, output_tokens=32)

            roll_micro = asyncio.run(drv_slow.run_episode(drawer_spec, _gen_micro))
            assert roll_micro.record.total_reward == pytest.approx(swift_micro, abs=1e-5)

            async def _gen_rej(_m, _f, _t):
                return ModelTurn(text=reject_wait_resp, output_tokens=32)

            roll_rej = asyncio.run(drv_slow.run_episode(hand_spec, _gen_rej))
            assert roll_rej.record.total_reward == pytest.approx(rej_s["reward"], abs=1e-5)
            assert roll_rej.record.final_progress == 0.0
        finally:
            backend.close()

        # 7) P0-C & P1-7: Blind template shortcut gets 0.0 fork contrast accuracy, and 4-ruler single-dir compare populates 7/7 metrics!
        tr_dir = tmp_path / "mini_ds" / "train"
        va_dir = tmp_path / "mini_ds" / "val"
        assert synth_cli.main(["--out-dir", str(tr_dir), "--episodes-per-scenario", "1", "--seed", "42", "--no-render"]) == 0
        assert synth_cli.main(["--out-dir", str(va_dir), "--episodes-per-scenario", "1", "--seed", "10000", "--no-render"]) == 0

        blind_res = evaluate_world_state_tasks(
            va_dir / "sft_chat.jsonl",
            "blind_template",
            train_reference_path=tr_dir / "sft_chat.jsonl",
        )
        assert blind_res["predict"]["pairwise_fork_contrast_accuracy"] == 0.0

        shared_eval_dir = tmp_path / "one_ckpt_eval"
        shared_eval_dir.mkdir(parents=True, exist_ok=True)
        # Write a FineART offline summary into shared_eval_dir, then run Rulers 2, 3, 4 into the EXACT SAME shared_eval_dir!
        (shared_eval_dir / "fineart_offline_summary.json").write_text(
            json.dumps(
                {
                    "suite": "fineart_offline",
                    "overall": {
                        "chunk_pos_ade_mm": {"mean": 12.5},
                        "chunk_rot_so3_ade_deg": {"mean": 1.8},
                        "grip_action_macro_f1": 0.94,
                    },
                }
            ),
            encoding="utf-8",
        )
        assert (
            state_predict_cli.main(
                [
                    "--dataset",
                    str(va_dir / "sft_chat.jsonl"),
                    "--bimanual-benchmark",
                    "--episodes-per-scenario",
                    "1",
                    "--policy",
                    "oracle",
                    "--model-name",
                    "Qwen3.5-9B",
                    "--out-dir",
                    str(shared_eval_dir),
                ]
            )
            == 0
        )
        assert (
            closed_loop_cli.main(
                [
                    "--env",
                    "mock",
                    "--agent",
                    "all_wait",
                    "--episodes-per-task",
                    "1",
                    "--model-name",
                    "Qwen3.5-9B",
                    "--out-dir",
                    str(shared_eval_dir),
                ]
            )
            == 0
        )
        vqa_ds = tmp_path / "vqa.jsonl"
        vqa_ds.write_text(
            json.dumps({"sample_id": "v1", "category": "spatial", "messages": [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "left"}]}) + "\n",
            encoding="utf-8",
        )
        assert (
            vqa_cli.main(
                [
                    "--dataset",
                    str(vqa_ds),
                    "--policy",
                    "oracle",
                    "--model-name",
                    "Qwen3.5-9B",
                    "--out-dir",
                    str(shared_eval_dir),
                ]
            )
            == 0
        )
        cmp_dir = tmp_path / "cmp_out"
        assert (
            compare_cli.main(
                [
                    "--baseline",
                    f"SFT-Base={shared_eval_dir}",
                    "--out-dir",
                    str(cmp_dir),
                ]
            )
            == 0
        )
        cmp_report = json.loads((cmp_dir / "comparison.json").read_text(encoding="utf-8"))
        m_all = cmp_report["runs"][0]["metrics"]
        assert all(v is not None for v in m_all.values()), f"Expected all 7 comparison metrics non-null, got {m_all}"
    finally:
        env.close()


def test_round3_dual_stretch_drop_zero_release_teleport_mod4_and_completeness(tmp_path: Path) -> None:
    """Verify all Round-3 Codex adversarial blockers:
    1) Dual-hand 12 cm outward pull drops beam (`held_by='none'`, `reward=0.0`);
    2) Zero instantaneous `(x, y, z)` teleportation on airborne/occupied socket release & occupant-stacking rejected;
    3) Privileged `hold_stabilize` at 25.73 cm & collision-disabled beam grasp fail with zero contacts;
    4) Interleaving fork groups defeats the stateful `task + req_idx % 4` lookup;
    5) 1-stage stripped `<sim>` / 1-stage legacy JSON `CausalTrace` & `verdict=commit` on failure cannot farm process reward;
    6) Public `compile_skill_chain_to_ee_delta(..., max_steps=3|4|5)` backward compatibility across all 4 scenarios.
    """
    mj_py = _require_mujoco_python()
    from wmllm.api import CausalPlanStep, CausalTrace, SimProbe, WorldState, compile_skill_chain_to_ee_delta, format_sim_probe, render_causal_response
    from wmllm.eval.state_predict import evaluate_world_state_tasks
    from wmllm.reward.causal_trace import score_causal_trace

    # A. Direct MuJoCo subprocess physics audit for P0-A & P0-B
    mj_check_script = """
import json
import mujoco
import numpy as np
from wmllm.api import BimanualSkill, FineARTEeDeltaProtocol, ThinkMode, compile_skill_chain_to_ee_delta, compile_skill_chain_to_ee_delta_payload
from wmllm.env.bimanual_code.engine import HeadlessTrossenEngine, SceneObjectSpec
from wmllm.env.bimanual_code.scenarios import SCENARIO_NAMES, build_scenario_instance, evaluate_scenario_goal

proto = FineARTEeDeltaProtocol(position_unit="cm")

# 1. P0-A: Valid beam grasp followed by 12 cm outward hand stretch MUST slip & drop to table (0 reward / False goal)!
lift_inst = build_scenario_instance("simultaneous_lift", seed=13000)
eng_l = HeadlessTrossenEngine(list(lift_inst.objects), table_rgba=lift_inst.table_rgba)
try:
    arms0 = eng_l.arm_states()
    nom_p = compile_skill_chain_to_ee_delta_payload(lift_inst.nominal_skills, arms0, position_unit="cm")
    # Append incompatible outward pull (+12 cm on left +Y, -12 cm on right -Y)
    stretch_steps = list(nom_p["steps"]) + [
        {"left": ["move y +6.00"], "right": ["move y -6.00"]},
        {"left": ["move y +6.00"], "right": ["move y -6.00"]},
    ]
    b_stretch = proto.parse_response(json.dumps({"progress": "stretch", "steps": stretch_steps}), think_mode=ThinkMode.FAST)
    _, err_s = eng_l.execute_ee_delta_batch(b_stretch)
    assert err_s is None
    ok_s, prog_s, extra_s = evaluate_scenario_goal(eng_l, lift_inst)
    assert not ok_s and prog_s == 0.0, f"Outward-stretched beam stayed floating: ok={ok_s}, prog={prog_s}, extra={extra_s}"
    assert extra_s["held_by"] == "none" and extra_s["beam_z_cm"] < 5.0
finally:
    eng_l.close()

# 2. P0-A part 2: Privileged hold_stabilize at 25.73 cm -> MISSED_HOLD; collision-disabled beam skill -> MISSED_GRASP!
dr_inst = build_scenario_instance("hold_and_pull", seed=11000)
eng_d = HeadlessTrossenEngine(list(dr_inst.objects), table_rgba=dr_inst.table_rgba)
try:
    cab = dr_inst.objects[0]
    air_hold = BimanualSkill(kind="hold_stabilize", arm="left", target="drawer_box", pos_cm=(round(cab.pos_m[0]*100, 1), round(cab.pos_m[1]*100, 1), 25.7))
    res_air = eng_d.execute_skill(air_hold)
    assert res_air.outcome_category != "progressed" and res_air.failure_code == "MISSED_HOLD"
finally:
    eng_d.close()

eng_nc = HeadlessTrossenEngine(list(lift_inst.objects), table_rgba=lift_inst.table_rgba)
try:
    for s_side in ("left", "right"):
        for fg in eng_nc._finger_geom_ids[s_side]:
            eng_nc.model.geom_contype[fg] = 0
            eng_nc.model.geom_conaffinity[fg] = 0
    res_nc = eng_nc.execute_skill(lift_inst.nominal_skills[0])
    assert res_nc.outcome_category == "missed_grasp" and res_nc.failure_code == "MISSED_GRASP"
finally:
    eng_nc.close()

# 3. P0-B: Zero release teleportation + occupant-stacking false positive rejected!
ho_inst = build_scenario_instance("handover_reorient", seed=10000)
occupant = SceneObjectSpec(
    name="dummy_occupant",
    shape="box",
    pos_m=(ho_inst.objects[1].pos_m[0], ho_inst.objects[1].pos_m[1], 0.020),
    size_m=(0.032, 0.080, 0.012),
    rgba=(0.8, 0.2, 0.2, 1.0),
    mass_kg=0.2,
)
eng_occ = HeadlessTrossenEngine([*ho_inst.objects, occupant], table_rgba=ho_inst.table_rgba)
try:
    # Place oriented blue_rod directly resting on top of occupant inside target_socket and run 500 ticks
    sp_m, _ = eng_occ._body_pos_rot("obj_target_socket")
    eng_occ._set_free_object_pose("blue_rod", np.array([sp_m[0], sp_m[1], 0.048]), np.array([0.0, 0.0, 0.0, 1.0]))
    for _ in range(500):
        mujoco.mj_step(eng_occ.model, eng_occ.data)
    ok_occ, prog_occ, extra_occ = evaluate_scenario_goal(eng_occ, ho_inst)
    assert not ok_occ and not extra_occ["floor_contact"], f"Occupant-stacked rod falsely passed: {extra_occ}"
finally:
    eng_occ.close()

# 4. Frozen contract: compile_skill_chain_to_ee_delta(..., max_steps=3, 4, 5) on all 4 scenarios!
for sc_name in SCENARIO_NAMES:
    inst_c = build_scenario_instance(sc_name, seed=100)
    eng_c = HeadlessTrossenEngine(list(inst_c.objects), table_rgba=inst_c.table_rgba)
    try:
        a_c = eng_c.arm_states()
    finally:
        eng_c.close()
    for lim in (3, 4, 5):
        b_lim = compile_skill_chain_to_ee_delta(inst_c.nominal_skills, a_c, position_unit="cm", max_steps=lim)
        assert 1 <= len(b_lim.steps) <= lim
print("ROUND3_MUJOCO_OK")
"""
    proc = subprocess.run(
        [str(mj_py), "-c", mj_check_script],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and "ROUND3_MUJOCO_OK" in proc.stdout, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"

    # B. P1-2: 1-stage stripped <sim>, 1-stage legacy JSON CausalTrace, and failure-commit + micro-grip!
    env = create_env("bimanual_code")
    try:
        ho_info = env.inspect_scenario("handover_reorient", seed=10000, render_init=False)
        arms_0 = {k: ArmState.from_dict(v) for k, v in ho_info["arms_0"].items()}
        nom_skills = [BimanualSkill.from_dict(s["skill"]) for s in ho_info["nominal"]["steps"]]
        full_act = compile_skill_chain_to_ee_delta_payload(nom_skills, arms_0, position_unit="cm")
        ho_task = {"scenario_name": "handover_reorient", "seed": 10000}

        # 1) 1-stage stripped `<sim>` probe + full 3-stage action -> r_world <= 0.13, r_bridge == 0.0!
        p1_txt = format_sim_probe(SimProbe(skill=nom_skills[0], pred_outcome="progressed", pred_failure=None, verdict="commit", from_step=0))
        s_strip = score_causal_trace(ho_task, render_causal_response(p1_txt, full_act), reward_style="world_and_outcome", think_mode="slow")
        assert s_strip["r_world"] <= 0.13 and s_strip["r_bridge"] == 0.0 and s_strip["reward"] <= 0.52

        # 2) 1-stage legacy JSON `CausalTrace` + full 3-stage action -> r_world <= 0.13, r_bridge == 0.0!
        s0_ws = WorldState.from_dict(ho_info["state_0"])
        s1_ws = WorldState.from_dict(ho_info["nominal"]["steps"][0]["after_state"])
        legacy_1st = CausalTrace(
            state=s0_ws,
            plan=(CausalPlanStep(skill=nom_skills[0], pred_state=s1_ws, expected_outcome="progressed"),),
        )
        s_legacy = score_causal_trace(
            ho_task,
            render_causal_response(json.dumps(legacy_1st.to_dict()), full_act),
            reward_style="world_and_outcome",
            think_mode="slow",
        )
        assert s_legacy["r_world"] <= 0.13 and s_legacy["r_bridge"] == 0.0 and s_legacy["reward"] <= 0.52

        # 3) Committing a predicted failure + `+0.01 mm` micro-grip -> r_world == 0.0, reward == 0.0!
        cf_fail = ho_info["counterfactuals"][0]["steps"][0]
        p_bad_commit = format_sim_probe(
            SimProbe(
                skill=BimanualSkill.from_dict(cf_fail["skill"]),
                pred_outcome=str(cf_fail["outcome_category"]),
                pred_failure=str(cf_fail["failure_code"]),
                verdict="commit",
                from_step=0,
            )
        )
        micro_act = {"progress": "micro", "steps": [{"left": ["grip +0.01"], "right": ["wait"]}]}
        s_bad_commit = score_causal_trace(
            ho_task,
            render_causal_response(p_bad_commit, micro_act),
            reward_style="world_and_outcome",
            think_mode="slow",
        )
        assert s_bad_commit["r_world"] == 0.0 and s_bad_commit["r_bridge"] == 0.0 and s_bad_commit["reward"] < 0.05

        # A random permutation can match a whole fork by chance. Exercise a known
        # leak and a controlled permutation through the real query-order hook.
        tr_dir = tmp_path / "r3_ds" / "train"
        va_dir = tmp_path / "r3_ds" / "val"
        assert synth_cli.main(["--out-dir", str(tr_dir), "--episodes-per-scenario", "2", "--seed", "42", "--no-render"]) == 0
        assert synth_cli.main(["--out-dir", str(va_dir), "--episodes-per-scenario", "2", "--seed", "10000", "--no-render"]) == 0
        def slot_score(directory):
            result = evaluate_world_state_tasks(
                directory / "sft_chat.jsonl", "stateful_mod4", train_reference_path=tr_dir / "sft_chat.jsonl"
            )
            return result["predict"]["pairwise_fork_contrast_accuracy"]

        def interleave(order):
            # Eight groups of four. All branches of a fork now share one slot.
            order[:] = [i for branch in range(4) for i in order[branch::4]]

        with patch("wmllm.eval.state_predict.random.SystemRandom.shuffle") as shuffle:
            assert slot_score(tr_dir) > 0  # Deliberately replay the lookup's own order.
            shuffle.side_effect = interleave
            assert slot_score(tr_dir) == 0
            assert slot_score(va_dir) == 0
            assert shuffle.call_count == 3
    finally:
        env.close()
