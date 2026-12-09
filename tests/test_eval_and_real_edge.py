"""End-to-end tests for:
1. Line 2 real-data `world_state_v1` state/primitive annotation (`annotate_fineart_world_states.py`)
   and anti-leakage multi-task Slow SFT compilation (`compile_slow_sft_jsonl.py`);
2. Four-dimension objective evaluation suite (`state_predict`, `vqa_guard`, `compare`) and its
   zero-`torch` / zero-`wmllm.reward` import boundary;
3. Real-robot edge `WebsocketEnvServer` templates (`trossen_edge_server.py` stall interruption
   and `lerobot_edge_server.py` human leader-arm intervention passthrough).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from examples.real_robot.lerobot_edge_server import DryRunLeRobotAdapter, LeRobotEdgeEnvBackend
from examples.real_robot.trossen_edge_server import DryRunTrossenDriver, TrossenEdgeEnvBackend
from tools.data.annotate_fineart_world_states import annotate_evidence_files
from tools.data.compile_slow_sft_jsonl import compile_world_state_records
from wmllm.agent.backends.openai_api import OpenAICompatiblePolicyClient
from wmllm.agent.registry import create_agent
from wmllm.agent.serve import build_argparser as build_serve_argparser
from wmllm.api import FineARTEeDeltaProtocol, TaskSpec, ThinkMode, parse_causal_response
from wmllm.env import EnvGuard, WebsocketEnvServer, create_env
from wmllm.env.bimanual_code import discover_mujoco_python
from wmllm.eval import (
    compare_checkpoints,
    evaluate_bimanual_causal_benchmark,
    evaluate_vqa_guard,
    evaluate_world_state_tasks,
    score_vqa_answer,
)
from wmllm.eval import __main__ as eval_cli
from wmllm.eval.fineart_offline import build_arg_parser as build_fineart_eval_argparser
from wmllm.eval.sim_closed_loop import build_argparser as build_sim_eval_argparser


def _write_dummy_frames(folder: Path, prefix: str) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for cam in ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"):
        p = folder / f"{prefix}_{cam}.jpg"
        p.write_bytes(b"\xff\xd8\xff\xd9")
        paths.append(str(p))
    return paths


def test_eval_suite_preserves_zero_torch_and_zero_reward_boundary() -> None:
    wm_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys, wmllm.eval, wmllm.eval.state_predict, wmllm.eval.vqa_guard, wmllm.eval.compare\n"
        "assert 'torch' not in sys.modules, 'wmllm.eval must not import torch'\n"
        "assert not any(m == 'wmllm.reward' or m.startswith('wmllm.reward.') for m in sys.modules), "
        "'wmllm.eval must not import wmllm.reward'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(wm_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Boundary check failed:\n{proc.stdout}\n{proc.stderr}"


def test_line2_real_world_state_annotation_and_multitask_slow_sft_compilation(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    ep1_bef = _write_dummy_frames(frames_dir, "ep101_bef")
    ep1_aft = _write_dummy_frames(frames_dir, "ep101_aft")
    ep2_bef = _write_dummy_frames(frames_dir, "ep202_bef")
    ep2_aft = _write_dummy_frames(frames_dir, "ep202_aft")

    # Episode 101: genuine right-arm move + grasp closure; Episode 202: stationary pseudo-decision point!
    evidence_rows = [
        {
            "sample_id": "ep00101_f000120",
            "episode_index": 101,
            "task": "Sort & place blocks by color",
            "subtask": "Grasp the right blue block",
            "steps": [
                {
                    "step_index": 0,
                    "action": {"left": ["wait"], "right": ["move x +4.2", "move z -3.5", "grip -14.00"]},
                    "before": {
                        "frame_index": 120,
                        "images": ep1_bef,
                        "robot_state": {
                            "left": {"position_mm": [0.0, 680.0, 420.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0], "carriage_mm": 36.0},
                            "right": {"position_mm": [180.0, 220.0, 140.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0], "carriage_mm": 36.0},
                        },
                    },
                    "after": {
                        "frame_index": 126,
                        "images": ep1_aft,
                        "robot_state": {
                            "left": {"position_mm": [0.0, 680.0, 420.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0], "carriage_mm": 36.0},
                            "right": {"position_mm": [222.0, 220.0, 105.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0], "carriage_mm": 22.0},
                        },
                    },
                }
            ],
        },
        {
            "sample_id": "ep00202_f000010",
            "episode_index": 202,
            "task": "Sort & place blocks by color",
            "subtask": "Idle before start",
            "steps": [
                {
                    "step_index": 0,
                    "action": {"left": ["wait"], "right": ["wait"]},
                    "before": {
                        "frame_index": 10,
                        "images": ep2_bef,
                        "robot_state": {
                            "left": {"position_mm": [0.0, 680.0, 420.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0], "carriage_mm": 36.0},
                            "right": {"position_mm": [180.0, 220.0, 140.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0], "carriage_mm": 36.0},
                        },
                    },
                    "after": {
                        "frame_index": 12,
                        "images": ep2_aft,
                        "robot_state": {
                            "left": {"position_mm": [0.0, 680.0, 420.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0], "carriage_mm": 36.0},
                            "right": {"position_mm": [180.2, 220.0, 140.1], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0], "carriage_mm": 36.0},
                        },
                    },
                }
            ],
        },
    ]
    evidence_path = tmp_path / "fineart_evidence.jsonl"
    evidence_path.write_text("\n".join(json.dumps(r) for r in evidence_rows) + "\n", encoding="utf-8")

    ann_dir = tmp_path / "real_annotated"
    ann_summary = annotate_evidence_files([evidence_path], ann_dir, annotator="kinematics")
    assert ann_summary["total_records"] == 2
    assert ann_summary["meaningful_decision_points"] == 1
    assert ann_summary["filtered_pseudo_decision_points"] == 1

    real_ws_path = ann_dir / "world_state_records.jsonl"
    real_records = [json.loads(line) for line in real_ws_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    active_rec = next(r for r in real_records if r["episode_index"] == 101)
    pseudo_rec = next(r for r in real_records if r["episode_index"] == 202)
    # Ground-truth numerical action commands must NEVER be altered!
    assert active_rec["action_payload"]["steps"] == [evidence_rows[0]["steps"][0]["action"]]
    assert active_rec["transition"]["outcome_category"] == "progressed"
    assert pseudo_rec["transition"]["outcome_category"] == "no_visible_change"
    assert pseudo_rec["transition"]["phase_transition"]["is_meaningful_decision_point"] is False

    # Pair with a same-domain contrastive `fork_group_id` simulation pair (nominal + counterfactual)
    sim_imgs = _write_dummy_frames(frames_dir, "sim_s0")
    sim_records = [
        {
            "schema_version": "world_state_v1",
            "sample_id": "sim_hold_s1_nominal",
            "scene_id": "sim_hold_s1",
            "visual_domain": "sim",
            "fork_group_id": "sim_hold_s1_fork0",
            "branch_id": "nominal",
            "branch_type": "nominal",
            "task": "Open the lightweight cabinet drawer without base slip",
            "images_before": sim_imgs,
            "arms_before": evidence_rows[0]["steps"][0]["before"]["robot_state"],
            "candidate_skills": [
                {
                    "kind": "simultaneous",
                    "left": {"kind": "hold_stabilize", "arm": "left", "target": "cabinet", "pos_cm": [28.0, 52.0, 12.0], "part": "top_rim"},
                    "right": {"kind": "articulate", "arm": "right", "target": "drawer", "pos_cm": [18.0, 39.0, 5.5], "part": "handle", "delta_cm": [-11.0, 0.0, 0.0]},
                }
            ],
            "action_payload": {
                "progress": "stabilize_and_pull",
                "steps": [{"left": ["move x +2.0", "move z -8.0"], "right": ["move x -11.0", "grip -12.00"]}],
            },
            "before_state": {
                "subtask": "open_drawer",
                "objects": [{"name": "drawer_box", "zone": "center_transfer", "pos_cm": [28.0, 45.0, 6.0], "major_axis": "closed", "held_by": "none", "grasp_part": None, "stabilized_by": "none"}],
                "relations": [["drawer_box", "on_top_of", "table"]],
                "held_by": {"left": None, "right": None},
            },
            "after_state": {
                "subtask": "open_drawer",
                "objects": [{"name": "drawer_box", "zone": "center_transfer", "pos_cm": [28.0, 45.0, 6.0], "major_axis": "open", "held_by": "right", "grasp_part": "handle", "stabilized_by": "left"}],
                "relations": [["left_gripper", "stabilizing", "drawer_box"]],
                "held_by": {"left": None, "right": "drawer_box"},
            },
            "transition": {
                "outcome_category": "progressed",
                "failure_code": None,
                "intent_achieved": True,
                "phase_transition": {"is_meaningful_decision_point": True, "should_switch_action": False},
            },
        },
        {
            "schema_version": "world_state_v1",
            "sample_id": "sim_hold_s1_cf_unheld",
            "scene_id": "sim_hold_s1",
            "visual_domain": "sim",
            "fork_group_id": "sim_hold_s1_fork0",
            "branch_id": "cf_unheld",
            "branch_type": "counterfactual",
            "task": "Open the lightweight cabinet drawer without base slip",
            "images_before": sim_imgs,
            "arms_before": evidence_rows[0]["steps"][0]["before"]["robot_state"],
            "candidate_skills": [
                {"kind": "articulate", "arm": "right", "target": "drawer", "pos_cm": [18.0, 39.0, 5.5], "part": "handle", "delta_cm": [-11.0, 0.0, 0.0]}
            ],
            "action_payload": None,
            "before_state": {
                "subtask": "open_drawer",
                "objects": [{"name": "drawer_box", "zone": "center_transfer", "pos_cm": [28.0, 45.0, 6.0], "major_axis": "closed", "held_by": "none", "grasp_part": None, "stabilized_by": "none"}],
                "relations": [["drawer_box", "on_top_of", "table"]],
                "held_by": {"left": None, "right": None},
            },
            "after_state": {
                "subtask": "open_drawer",
                "objects": [{"name": "drawer_box", "zone": "center_transfer", "pos_cm": [19.0, 45.0, 6.0], "major_axis": "closed", "held_by": "none", "grasp_part": None, "stabilized_by": "none"}],
                "relations": [["drawer_box", "on_top_of", "table"]],
                "held_by": {"left": None, "right": None},
            },
            "transition": {
                "outcome_category": "misaligned",
                "failure_code": "BASE_SLIPPED",
                "intent_achieved": False,
                "phase_transition": {"is_meaningful_decision_point": True, "should_switch_action": True},
            },
        },
    ]
    sim_ws_path = tmp_path / "sim_world_states.jsonl"
    sim_ws_path.write_text("\n".join(json.dumps(r) for r in sim_records) + "\n", encoding="utf-8")

    compiled_dir = tmp_path / "compiled_slow_sft"
    comp_summary = compile_world_state_records(
        [real_ws_path, sim_ws_path],
        compiled_dir,
        cot_style="both",
        val_ratio=0.5,
    )
    assert comp_summary["anti_leakage_verified"] is True
    assert comp_summary["scene_overlap"] == 0

    all_compiled = [
        json.loads(line)
        for p in (compiled_dir / "train_sft.jsonl", compiled_dir / "val_sft.jsonl")
        if p.is_file()
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    proto = FineARTEeDeltaProtocol(position_unit="cm")
    slow_act_rows = [r for r in all_compiled if r["task_type"] == "slow_act"]
    assert len(slow_act_rows) == 4  # 2 meaningful nominal records (ep101 + sim_hold_s1) x 2 styles (free + sim)
    for row in slow_act_rows:
        assert "ep00202" not in row["sample_id"], "Stationary pseudo-decision point leaked into SLOW ACT!"
        assert row.get("branch_type") != "counterfactual", "Counterfactual leaked into SLOW ACT!"
        assert all("_aft_" not in img for img in row["images"]), "Future frame leaked into SLOW ACT!"
        parsed = parse_causal_response(row["messages"][2]["content"], protocol=proto, require_reasoning=True)
        assert "Past -> Now:" in parsed.reasoning
        assert "Horizon & delta anchor:" in parsed.reasoning
        if row["cot_style"] == "sim" and "sim_hold_s1" in row["sample_id"]:
            # 1 counterfactual reject probe (from sibling fork_group_id) + 1 committed forward probe
            assert len(parsed.sim_probes) == 2
            assert parsed.sim_probes[0].verdict == "reject"
            assert parsed.sim_probes[1].verdict == "commit"

    # Objective single-step DESCRIBE / COMPARE / contrastive PREDICT evaluation
    merged_eval_jsonl = tmp_path / "merged_eval.jsonl"
    merged_eval_jsonl.write_text("\n".join(json.dumps(r) for r in all_compiled) + "\n", encoding="utf-8")

    oracle_eval = evaluate_world_state_tasks(merged_eval_jsonl, "oracle", out_dir=tmp_path / "eval_oracle")
    assert oracle_eval["describe"]["held_by_accuracy"] == 1.0
    assert oracle_eval["compare"]["outcome_accuracy"] == 1.0
    assert oracle_eval["predict"]["outcome_accuracy"] == 1.0
    assert oracle_eval["predict"]["pairwise_fork_contrast_accuracy"] == 1.0

    # Shortcut baseline blindly predicting `"progressed"` must fail `pairwise_fork_contrast_accuracy` (0.0)!
    shortcut_eval = evaluate_world_state_tasks(merged_eval_jsonl, "majority_progressed")
    assert shortcut_eval["predict"]["pairwise_fork_contrast_accuracy"] == 0.0


def test_bimanual_oneshot_benchmark_vqa_guard_and_four_dimension_compare(tmp_path: Path) -> None:
    # 1) VQA anti-forgetting scorer & evaluator
    assert score_vqa_answer("<think>Count blocks</think>3", "3") is True
    assert score_vqa_answer("The answer is (B).", "B") is True
    assert score_vqa_answer("Estimated distance: 12.2 cm", "12.0", numeric_rel_tol=0.05) is True
    assert score_vqa_answer("Estimated distance: 18.0 cm", "12.0", numeric_rel_tol=0.05) is False

    img = tmp_path / "vqa.jpg"
    img.write_bytes(b"\xff\xd8\xff\xd9")
    vqa_jsonl = tmp_path / "vqa_guard.jsonl"
    vqa_rows = [
        {"question": "Which option shows the left gripper open? (A) closed (B) open", "answer": "B", "images": [str(img)], "category": "spatial_choice"},
        {"question": "How many blocks are stacked?", "answer": "4", "images": [str(img)], "category": "counting"},
    ]
    vqa_jsonl.write_text("\n".join(json.dumps(r) for r in vqa_rows) + "\n", encoding="utf-8")
    vqa_oracle = evaluate_vqa_guard(vqa_jsonl, "oracle", out_dir=tmp_path / "run_causal" / "vqa")
    vqa_empty = evaluate_vqa_guard(vqa_jsonl, "empty", out_dir=tmp_path / "run_base" / "vqa")
    assert vqa_oracle["overall"]["accuracy"] == 1.0
    assert vqa_empty["overall"]["accuracy"] == 0.0

    # 2) Headless 4-scenario `I_0`-only benchmark (if MuJoCo venv installed)
    if discover_mujoco_python() is not None:
        bm_sim = evaluate_bimanual_causal_benchmark(
            "oracle_sim",
            episodes_per_scenario=1,
            think_mode="slow",
            out_dir=tmp_path / "run_causal" / "bimanual",
        )
        bm_free = evaluate_bimanual_causal_benchmark(
            "oracle_free",
            episodes_per_scenario=1,
            think_mode="slow_free",
        )
        bm_wait = evaluate_bimanual_causal_benchmark(
            "all_wait",
            episodes_per_scenario=1,
            think_mode="fast",
            out_dir=tmp_path / "run_base" / "bimanual",
        )
        assert bm_sim["overall"]["one_shot_success_rate"] == 1.0
        assert bm_sim["overall"]["probe_outcome_accuracy"] == 1.0
        assert bm_free["overall"]["one_shot_success_rate"] == 1.0
        assert bm_wait["overall"]["one_shot_success_rate"] == 0.0
    else:
        for sub, sr in (("run_causal", 1.0), ("run_base", 0.0)):
            d = tmp_path / sub / "bimanual"
            d.mkdir(parents=True, exist_ok=True)
            (d / "summary.json").write_text(
                json.dumps({"suite": "bimanual_causal_benchmark", "overall": {"one_shot_success_rate": sr}}),
                encoding="utf-8",
            )

    # 3) Write synthetic FineART & RoboTwin summaries and test 4-dimension `wmllm.eval compare` CLI
    for sub, ade, rot, gf1, cf_acc, sim_sr in (
        ("run_base", 24.5, 6.2, 0.62, 0.25, 0.40),
        ("run_causal", 14.2, 3.8, 0.86, 0.90, 0.75),
    ):
        (tmp_path / sub / "fineart").mkdir(parents=True, exist_ok=True)
        (tmp_path / sub / "fineart" / "summary.json").write_text(
            json.dumps(
                {
                    "overall": {
                        "chunk_pos_ade_mm": {"mean": ade},
                        "chunk_rot_so3_ade_deg": {"mean": rot},
                        "grip_action_macro_f1": gf1,
                    }
                }
            ),
            encoding="utf-8",
        )
        (tmp_path / sub / "state").mkdir(parents=True, exist_ok=True)
        (tmp_path / sub / "state" / "summary.json").write_text(
            json.dumps({"suite": "state_predict", "predict": {"pairwise_fork_contrast_accuracy": cf_acc}}),
            encoding="utf-8",
        )
        (tmp_path / sub / "robotwin").mkdir(parents=True, exist_ok=True)
        (tmp_path / sub / "robotwin" / "summary.json").write_text(
            json.dumps({"overall": {"success_rate": sim_sr, "turn_error_rate": 0.02}}),
            encoding="utf-8",
        )

    cmp_out = tmp_path / "comparison_out"
    rc = eval_cli.main(
        [
            "compare",
            f"--run=Base-FAST={tmp_path / 'run_base'}",
            f"--run=Line2+3-CausalRL={tmp_path / 'run_causal'}",
            "--baseline=Base-FAST",
            f"--out-dir={cmp_out}",
        ]
    )
    assert rc == 0
    cmp_json = json.loads((cmp_out / "comparison.json").read_text(encoding="utf-8"))
    assert cmp_json["baseline"] == "Base-FAST"
    causal_row = next(r for r in cmp_json["runs"] if r["label"] == "Line2+3-CausalRL")
    assert causal_row["deltas_vs_baseline"]["fineart_ade_mm"] == pytest.approx(-10.3, abs=1e-3)
    assert causal_row["deltas_vs_baseline"]["predict_contrast_acc"] == pytest.approx(+0.65, abs=1e-3)
    assert causal_row["deltas_vs_baseline"]["bimanual_oneshot_sr"] == pytest.approx(+1.0, abs=1e-3)
    assert causal_row["deltas_vs_baseline"]["sim_closed_loop_sr"] == pytest.approx(+0.35, abs=1e-3)
    assert causal_row["deltas_vs_baseline"]["vqa_guard_acc"] == pytest.approx(+1.0, abs=1e-3)
    assert (cmp_out / "comparison.md").is_file()
    assert (cmp_out / "comparison.html").is_file()

    # 4) Cross-CLI `--think-mode` & `OpenAICompatiblePolicyClient` slow reasoning reassembly parity
    for mode_name in ("fast", "slow_short", "slow_free", "slow"):
        assert build_fineart_eval_argparser().parse_args(["--manifest", "x.jsonl", "--think-mode", mode_name]).think_mode == mode_name
        assert build_sim_eval_argparser().parse_args(["--env", "bimanual_code", "--think-mode", mode_name]).think_mode == mode_name
        assert build_serve_argparser().parse_args(["--think-mode", mode_name]).think_mode == mode_name

    for slow_mode in (ThinkMode.SLOW_FREE, ThinkMode.SLOW):
        cli_client = OpenAICompatiblePolicyClient(base_url="http://127.0.0.1:30000/v1", model_name="Qwen3.5-9B", think_mode=slow_mode)
        assembled = cli_client._assemble_text('{"progress":"ok","steps":[{"left":["wait"],"right":["wait"]}]}', "Check Past -> Now")
        assert assembled.startswith("<think>Check Past -> Now</think>")
        ag = create_agent("vlm", base_url="http://127.0.0.1:30000/v1", model_name="Qwen3.5-9B", think_mode=slow_mode)
        assert ag.client.max_tokens >= 1024


def test_real_robot_trossen_stall_and_lerobot_teleop_edge_servers() -> None:
    proto = FineARTEeDeltaProtocol(position_unit="cm")
    three_step_chain = proto.parse_response(
        json.dumps(
            {
                "progress": "reach_and_grasp",
                "steps": [
                    {"left": ["wait"], "right": ["move x +3.0"]},
                    {"left": ["wait"], "right": ["move z -4.0"]},
                    {"left": ["wait"], "right": ["grip -12.00"]},
                ],
            }
        ),
        think_mode=ThinkMode.FAST,
    )

    # 1) FineART Trossen edge server: physical jam at substep 2 must abort step 3 and return `[STALL_DETECTED]`
    trossen_backend = TrossenEdgeEnvBackend(DryRunTrossenDriver(inject_stall_at_step=2), stall_threshold_mm=18.0)
    trossen_server = WebsocketEnvServer(trossen_backend, host="127.0.0.1", port=0)
    trossen_uri = trossen_server.start_background()
    remote_trossen = EnvGuard(create_env("remote", uri=trossen_uri))
    try:
        obs0 = remote_trossen.reset(TaskSpec(task_id="real_trossen_0", instruction="Grasp cup", env_name="remote"))
        assert len(obs0.frames) == 4
        out_stall = remote_trossen.step(three_step_chain)
        assert out_stall.executed_steps == 2
        assert out_stall.feedback is not None and "[STALL_DETECTED]" in out_stall.feedback
        assert out_stall.info["stalled_arm"] == "right"
    finally:
        remote_trossen.close()
        trossen_server.shutdown()

    # 2) HuggingFace LeRobot edge server: leader-arm human takeover must propagate `intervened=True` & `executed_action`
    lerobot_backend = LeRobotEdgeEnvBackend(DryRunLeRobotAdapter(intervene_on_call=1))
    lerobot_server = WebsocketEnvServer(lerobot_backend, host="127.0.0.1", port=0)
    lerobot_uri = lerobot_server.start_background()
    remote_lerobot = EnvGuard(create_env("remote", uri=lerobot_uri))
    try:
        remote_lerobot.reset(TaskSpec(task_id="real_lerobot_0", instruction="Insert peg", env_name="remote"))
        out_hil = remote_lerobot.step(three_step_chain)
        assert out_hil.intervened is True
        assert out_hil.executed_steps == 1
        assert out_hil.feedback is not None and "[HUMAN_INTERVENED]" in out_hil.feedback
        assert out_hil.executed_action is not None
        assert out_hil.executed_action.arm_targets[0]["right"]["position_mm"][2] == pytest.approx(260.0)
    finally:
        remote_lerobot.close()
        lerobot_server.shutdown()
