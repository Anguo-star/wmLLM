"""End-to-end tests for headless bimanual rigid-body causal engine (`bimanual_code`),
elastic 1..24-step pure `ee_delta` long action chains, paired `free_cot` / `sim_cot` (`<sim>` probe)
dataset synthesis, Direct Free-CoT RL (`outcome_only`), and dual causal RLVR
(`R_world + R_task + R_bridge`) across `ms-swift` GRPO and `AReaL`.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from tools.data.synthesize_bimanual_causal_traces import synthesize_dataset
from wmllm.api import (
    ActionChunk,
    ArmState,
    BimanualSkill,
    CausalPlanStep,
    CausalTrace,
    FineARTEeDeltaProtocol,
    ObjectAnchor,
    ParseError,
    SimProbe,
    TaskSpec,
    ThinkMode,
    WorldState,
    build_arm_delta_anchors,
    compile_skill_chain_to_ee_delta,
    compile_skill_chain_to_ee_delta_payload,
    compile_skill_to_ee_delta,
    compile_skill_to_ee_delta_payload,
    extract_sim_probes,
    format_sim_probe,
    parse_causal_response,
    render_causal_response,
    workspace_zone_from_pos_cm,
)
from wmllm.dataset import create_dataset_source, parse_datasets_config
from wmllm.env import EnvGuard, create_env, create_env_backend
from wmllm.env.bimanual_code import SCENARIO_NAMES, discover_mujoco_python
from wmllm.reward import (
    RewardComposer,
    RewardConfig,
    create_verifier,
    score_causal_trace,
    score_causal_trace_group,
)
from wmllm.trainer import rl as rl_trainer
from wmllm.trainer.backends.areal.task_dataset import default_smoke_tasks
from wmllm.trainer.backends.swift.orm_plugin import (
    WmActionFormatORM,
    WmBimanualDirectExecORM,
    WmCausalTraceORM,
    prepare_swift_grpo_dataset,
)
from wmllm.workflow import AsyncEpisodeDriver, ContextBudget, ModelTurn


def _require_mujoco() -> None:
    if discover_mujoco_python() is None:
        pytest.skip("Headless MuJoCo runtime (`$WM_RUNTIME/envs/fineart-mujoco-py310`) not installed")


def test_world_state_object_anchor_contract_and_roundtrip() -> None:
    wm_root = Path(__file__).resolve().parents[1]
    schema_path = wm_root / "configs" / "protocols" / "state" / "world_state_v1" / "schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["schema_id"] == "world_state_v1"
    assert schema["version"] == "1.1.0"
    assert "object_anchor_fields" in schema

    assert workspace_zone_from_pos_cm((2.0, 14.0, 3.0)) == "far_right"
    assert workspace_zone_from_pos_cm((2.0, 45.5, 3.0)) == "center_transfer"
    assert workspace_zone_from_pos_cm((2.0, 77.0, 3.0)) == "far_left"

    ws = WorldState(
        subtask="handover_rod",
        objects=(
            ObjectAnchor(
                name="rod_A",
                pos_cm=(2.0, 45.5, 4.0),
                major_axis="-y",
                held_by="left",
                grasp_part="left_end",
            ),
            ObjectAnchor(
                name="slot_B",
                pos_cm=(2.0, 15.0, 3.0),
                major_axis="z",
                held_by="none",
            ),
        ),
        relations=(("left_gripper", "carrying", "rod_A"),),
        held_by={"left": "rod_A", "right": None},
    )
    restored = WorldState.from_dict(ws.to_dict())
    assert restored == ws
    assert restored.objects[0].zone == "center_transfer"
    assert restored.objects[1].zone == "far_right"
    assert "rod_A:zone=center_transfer@" in restored.to_prompt_summary()

    compact_ws = WorldState.from_dict(
        {
            "subtask": "pick_cup",
            "objects": ["cup", "plate"],
            "relations": ["on(cup,table)"],
            "held_by": {"left": None, "right": "cup"},
        }
    )
    assert [o.name for o in compact_ws.objects] == ["cup", "plate"]
    assert compact_ws.held_by["right"] == "cup"


def test_grounded_skills_long_chain_compilation_and_dual_cot_protocol() -> None:
    arms = {
        "left": ArmState(position_mm=(0.0, 681.5, 608.4), quaternion_xyzw=(0.0, 0.0, 0.0, 1.0), carriage_mm=36.0),
        "right": ArmState(position_mm=(0.0, 233.5, 608.4), quaternion_xyzw=(0.0, 0.0, 0.0, 1.0), carriage_mm=36.0),
    }

    skills = [
        BimanualSkill(kind="grasp", arm="left", target="rod_A", pos_cm=(2.0, 77.0, 2.5), part="right_end"),
        BimanualSkill(kind="handover", arm="left", to_arm="right", target="rod_A", pos_cm=(2.0, 45.8, 17.0), part="center"),
        BimanualSkill(kind="place", arm="right", target="slot_B", pos_cm=(2.0, 15.0, 5.0), axis="z"),
        BimanualSkill(kind="hold_stabilize", arm="left", target="cabinet_base", pos_cm=(3.0, 48.5, 9.0), part="top_rim"),
        BimanualSkill(
            kind="articulate",
            arm="right",
            target="drawer_handle",
            pos_cm=(3.0, 39.2, 5.4),
            part="handle",
            delta_cm=(0.0, -11.0, 0.0),
        ),
        BimanualSkill(
            kind="push_clear",
            arm="right",
            target="obstacle_block",
            pos_cm=(2.0, 45.5, 3.5),
            delta_cm=(13.0, -4.0, 0.0),
        ),
        BimanualSkill(
            kind="simultaneous",
            left=BimanualSkill(kind="grasp", arm="left", target="wide_beam", pos_cm=(2.0, 59.8, 3.0), part="left_end"),
            right=BimanualSkill(kind="grasp", arm="right", target="wide_beam", pos_cm=(2.0, 31.8, 3.0), part="right_end"),
        ),
    ]
    proto = FineARTEeDeltaProtocol(position_unit="cm")
    assert proto.max_steps_per_turn == 24
    for sk in skills:
        assert BimanualSkill.from_dict(sk.to_dict()) == sk
        anchors = build_arm_delta_anchors(sk, arms)
        assert len(anchors) >= 1
        batch = compile_skill_to_ee_delta(sk, arms, position_unit="cm")
        assert len(batch.steps) >= 1

    # Multi-stage long action chain compilation (> 6 steps rolled forward across 3 bimanual stages)
    long_chain = compile_skill_chain_to_ee_delta(skills[:3], arms, position_unit="cm")
    assert 8 <= len(long_chain.steps) <= 24

    # Invalid skills must raise ParseError
    with pytest.raises(ParseError):
        BimanualSkill(kind="handover", arm="left", to_arm="left", pos_cm=(0.0, 45.0, 15.0))
    with pytest.raises(ParseError):
        BimanualSkill(kind="articulate", arm="right", pos_cm=(0.0, 39.0, 5.0))
    with pytest.raises(ParseError):
        BimanualSkill(kind="simultaneous", left=skills[-1])

    # Unified VLM output contract across FAST, SLOW_FREE (`free_cot`), and SLOW (`sim_cot` + structured `CausalTrace`)
    act_payload = compile_skill_chain_to_ee_delta_payload(skills[:3], arms, position_unit="cm")
    fast_text = render_causal_response(None, act_payload)
    free_cot_text = render_causal_response(
        "Past/Now: rod_A is in far_left; right arm cannot reach across midline. "
        "Future: grasp right_end with left arm, handover at center, and insert into far_right socket in one 11-step chain.",
        act_payload,
    )
    probe_reject = SimProbe(
        skill=BimanualSkill(kind="grasp", arm="right", target="rod_A", pos_cm=(2.0, 77.0, 2.5), part="right_end"),
        pred_outcome="out_of_bounds",
        pred_failure="IK_UNREACHABLE",
        verdict="reject",
    )
    probe_commit = SimProbe(
        skill=skills[0],
        pred_outcome="progressed",
        pred_objects={"rod_A": {"held_by": "left"}},
        verdict="commit",
    )
    sim_cot_text = render_causal_response(
        f"Check direct right-arm reach:\n{format_sim_probe(probe_reject)}\n"
        f"Switch to left-arm grasp:\n{format_sim_probe(probe_commit)}\nEmit full long chain.",
        act_payload,
    )

    assert len(proto.parse_response(fast_text, think_mode=ThinkMode.FAST).steps) == len(long_chain.steps)
    assert len(proto.parse_response(free_cot_text, think_mode=ThinkMode.SLOW_FREE).steps) == len(long_chain.steps)
    assert len(proto.parse_response(sim_cot_text, think_mode=ThinkMode.SLOW).steps) == len(long_chain.steps)

    extracted = extract_sim_probes(sim_cot_text)
    assert len(extracted) == 2
    assert extracted[0].verdict == "reject" and extracted[0].pred_failure == "IK_UNREACHABLE"
    assert extracted[1].verdict == "commit" and extracted[1].skill == skills[0]

    parsed_free = parse_causal_response(free_cot_text, protocol=proto, require_reasoning=True)
    assert parsed_free.sim_probes == () and parsed_free.trace is None and "far_left" in parsed_free.reasoning

    parsed_sim = parse_causal_response(sim_cot_text, protocol=proto, require_reasoning=True)
    assert len(parsed_sim.sim_probes) == 2

    # Empty `<think>` must fail when reasoning is required (`SLOW_FREE` / `SLOW`)
    with pytest.raises(ParseError):
        proto.parse_response(fast_text, think_mode=ThinkMode.SLOW_FREE)
    with pytest.raises(ParseError):
        proto.parse_response(fast_text, think_mode=ThinkMode.SLOW)
    with pytest.raises(ParseError):
        proto.parse_response(free_cot_text, think_mode=ThinkMode.FAST)

    # Structured JSON `CausalTrace` format check
    ws0 = WorldState(
        objects=(ObjectAnchor(name="rod_A", pos_cm=(2.0, 77.0, 2.5)),),
        held_by={"left": None, "right": None},
    )
    trace = CausalTrace(
        state=ws0,
        plan=(CausalPlanStep(skill=skills[0], pred_state=ws0, expected_outcome="progressed"),),
        delta_anchor=build_arm_delta_anchors(skills[0], arms),
    )
    structured_slow = render_causal_response(trace, act_payload)
    assert parse_causal_response(structured_slow, protocol=proto, require_trace=True).trace == trace


def test_headless_mujoco_pure_ee_delta_long_chains_and_counterfactuals() -> None:
    _require_mujoco()
    env = create_env("bimanual_code")
    guarded = EnvGuard(env)
    try:
        assert len(SCENARIO_NAMES) == 4
        total_cf = 0
        for sc_name in SCENARIO_NAMES:
            info = env.inspect_scenario(sc_name, seed=100, render_init=True, render_perturbation=False)
            assert len(info["frames_0"]) == 4
            assert info["nominal"]["task_success"] is True, f"Nominal skill rollout failed on {sc_name}"
            for cf in info["counterfactuals"]:
                total_cf += 1
                assert cf["task_success"] is False, f"Counterfactual unexpectedly succeeded: {sc_name}/{cf['branch_id']}"
                fail_codes = [s["failure_code"] for s in cf["steps"] if s.get("failure_code")]
                assert cf["expected_failure_code"] in fail_codes

            # Execute ZERO-PRIVILEGED pure `ee_delta` multi-stage long action chain (4..11 steps) in MuJoCo!
            obs0 = guarded.reset(
                TaskSpec(
                    task_id=f"pure_ee_{sc_name}",
                    instruction=f"Complete {sc_name} via pure ee_delta",
                    env_name="bimanual_code",
                    seed=100,
                    init_kwargs={"scenario_name": sc_name, "seed": 100, "render_init": False, "render_steps": False},
                )
            )
            nom_skills = [BimanualSkill.from_dict(s["skill"]) for s in info["nominal"]["steps"]]
            long_batch = compile_skill_chain_to_ee_delta(nom_skills, obs0.arms, position_unit="cm")
            assert 4 <= len(long_batch.steps) <= 16
            out_ee = guarded.step(long_batch)
            assert out_ee.execution_error is None, f"Pure ee_delta error on {sc_name}: {out_ee.execution_error}"
            assert out_ee.success is True, f"Pure ee_delta chain failed physical goal on {sc_name}: {out_ee.info}"

        assert total_cf == 12

        # Snapshot / restore roundtrip check
        guarded.reset(
            TaskSpec(
                task_id="snap_check",
                instruction="Snapshot test",
                env_name="bimanual_code",
                seed=100,
                init_kwargs={"scenario_name": "simultaneous_lift", "seed": 100, "render_init": False},
            )
        )
        snap_id = env.snapshot()
        nom_lift = env.inspect_scenario("simultaneous_lift", seed=100, render_init=False)
        chunk = ActionChunk.from_vectors(((0.0,),), metadata={"skill": nom_lift["nominal"]["steps"][0]["skill"]})
        assert guarded.step(chunk).success is True
        env.restore(snap_id)
        assert guarded.privileged_state()["task_success"] is False
    finally:
        env.close()


def test_paired_cot_synthesis_direct_free_rl_and_dual_backend_causal_parity(tmp_path: Path, capsys) -> None:
    _require_mujoco()
    synth_dir = tmp_path / "synth_bimanual"
    summary = synthesize_dataset(
        synth_dir,
        episodes_per_scenario=1,
        scenarios=("handover_reorient", "hold_and_pull"),
        seed_offset=200,
        render_outcomes=True,
        include_perturbation=True,
        cot_style="both",
    )
    assert summary["anti_leakage_verified"] is True
    assert summary["num_scenes"] == 2
    assert (synth_dir / "sft_free_cot.jsonl").is_file()
    assert (synth_dir / "sft_sim_cot.jsonl").is_file()
    assert (synth_dir / "sft_chat.jsonl").is_file()
    assert summary["num_sft_free_cot_rows"] == summary["num_sft_sim_cot_rows"]
    assert summary["sample_type_counts"]["slow_start_plan"] == 2
    assert summary["sample_type_counts"]["slow_perturbation_replan"] == 2
    assert summary["sample_type_counts"]["counterfactual_predict"] == 8
    for training_file in synth_dir.glob("sft_*.jsonl"):
        assert "/result_" not in training_file.read_text()
    records = (synth_dir / "world_state_records.jsonl").read_text().splitlines()
    assert len(records) == 8
    for record in map(json.loads, records):
        replay = record["ee_delta_execution"]
        assert len(replay["images_after"]) == len(record["images_before"]) == 4
        assert set(replay["images_after"]).isdisjoint(record["images_before"])
        assert all((synth_dir / path).stat().st_size for path in replay["images_after"])
        assert replay["position_unit"] == "cm" and replay["requested_action"]["steps"]
        assert 0 <= replay["executed_steps"] <= len(replay["requested_action"]["steps"])
        if record["branch_type"] == "counterfactual":
            assert record["action_payload"] is None
            assert not replay["task_success"]
        else:
            assert replay["requested_action"] == record["action_payload"]

    # Verify SFT JSONL loads directly through wmLLM's `chat_files` dataset registry
    sft_sim_jsonl = synth_dir / "sft_sim_cot.jsonl"
    train_specs, _, _ = parse_datasets_config(
        {"train": [{"name": "chat_files", "path": str(sft_sim_jsonl)}]}, {}
    )
    src = create_dataset_source(train_specs[0])
    src.validate()
    gen_fn, gen_kw = src.generator_and_kwargs()
    loaded_rows = list(gen_fn(**gen_kw))
    assert len(loaded_rows) == summary["num_sft_sim_cot_rows"]
    for row in loaded_rows:
        assert len(row["images"]) == 4
        assert row["messages"][1]["content"].count("<image>") == 4

    manifest_jsonl = synth_dir / "rlvr_manifest.jsonl"
    compiled_grpo = tmp_path / "swift_grpo.jsonl"
    assert prepare_swift_grpo_dataset(manifest_jsonl, compiled_grpo, position_unit="cm", think_mode="slow") == 2

    sim_rows = [json.loads(line) for line in sft_sim_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    free_rows = [
        json.loads(line)
        for line in (synth_dir / "sft_free_cot.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sim_hold = next(r for r in sim_rows if r["sample_type"] == "slow_start_plan" and r["scenario_name"] == "hold_and_pull")
    free_hold = next(r for r in free_rows if r["sample_type"] == "slow_start_plan" and r["scenario_name"] == "hold_and_pull")
    grpo_rows = [json.loads(line) for line in compiled_grpo.read_text(encoding="utf-8").splitlines() if line.strip()]
    grpo_hold = next(r for r in grpo_rows if "hold_and_pull" in r["task_spec"])
    assert grpo_hold["messages"][0]["content"] == sim_hold["messages"][0]["content"]
    assert grpo_hold["messages"][1]["content"] == sim_hold["messages"][1]["content"]

    hold_spec = TaskSpec.from_dict(json.loads(grpo_hold["task_spec"]))
    proto = FineARTEeDeltaProtocol(position_unit="cm")

    # --- Part A: Line 1 Direct Free-CoT RL (`reward_style="outcome_only"` / `WmBimanualDirectExecORM`) ---
    free_oracle_resp = free_hold["messages"][2]["content"]
    free_wait_resp = render_causal_response(
        "Natural thought: cabinet is ahead, waiting cautiously.",
        {"progress": "idle", "steps": [{"left": ["wait"], "right": ["wait"]}]},
    )
    free_oob_resp = render_causal_response(
        "Natural thought: over-opening gripper beyond 44 mm limit.",
        {"progress": "oob", "steps": [{"left": ["wait"], "right": ["grip +30.00"]}]},
    )
    empty_think_resp = '{"progress":"missing_think","steps":[{"left":["wait"],"right":["wait"]}]}'

    direct_orm = WmBimanualDirectExecORM(position_unit="cm", think_mode="slow_free")
    direct_scores = direct_orm(
        completions=[free_oracle_resp, free_wait_resp, free_oob_resp, empty_think_resp],
        task_spec=[hold_spec.to_dict()] * 4,
    )
    assert direct_scores[0] >= 0.95
    assert direct_scores[1] == pytest.approx(0.0, abs=1e-6)
    assert direct_scores[2] == pytest.approx(-0.20, abs=1e-6)
    assert -0.50 <= direct_scores[3] <= -0.25

    # --- Part B: Line 3 `<sim>` Probe + Outcome Causal RLVR (`ms-swift` ORM vs `AReaL` AsyncEpisodeDriver parity) ---
    oracle_sim_resp = sim_hold["messages"][2]["content"]
    parsed_sim_oracle = parse_causal_response(oracle_sim_resp, protocol=proto, require_reasoning=True)
    assert len(parsed_sim_oracle.sim_probes) >= 2

    env = create_env("bimanual_code")
    try:
        hold_info = env.inspect_scenario("hold_and_pull", seed=hold_spec.seed, render_init=False)
    finally:
        env.close()
    cf_slip = next(c for c in hold_info["counterfactuals"] if c["expected_failure_code"] == "BASE_SLIPPED")
    cf_step_raw = cf_slip["steps"][0]
    bad_skill = BimanualSkill.from_dict(cf_step_raw["skill"])
    arms_0 = {k: ArmState.from_dict(v) for k, v in hold_info["arms_0"].items()}
    bad_act_payload = compile_skill_to_ee_delta_payload(bad_skill, arms_0, position_unit="cm")

    honest_probe = SimProbe(
        skill=bad_skill,
        pred_outcome=cf_step_raw["outcome_category"],
        pred_failure=cf_step_raw["failure_code"],
        verdict="reject",
    )
    honest_fail_resp = render_causal_response(
        f"Testing single-arm drawer pull:\n{format_sim_probe(honest_probe)}\nCabinet slips as predicted.",
        bad_act_payload,
    )

    halluc_probe = SimProbe(
        skill=bad_skill,
        pred_outcome="progressed",
        pred_failure=None,
        verdict="commit",
    )
    hallucinated_resp = render_causal_response(
        f"Wishfully assuming single-arm pull succeeds:\n{format_sim_probe(halluc_probe)}",
        bad_act_payload,
    )

    lazy_bridge_resp = render_causal_response(
        parsed_sim_oracle.reasoning,
        {"progress": "lazy", "steps": [{"left": ["wait"], "right": ["wait"]}]},
    )
    oob_resp = render_causal_response(
        parsed_sim_oracle.reasoning,
        {"progress": "oob", "steps": [{"left": ["wait"], "right": ["grip +30.00"]}]},
    )

    candidates = [
        oracle_sim_resp,
        honest_fail_resp,
        lazy_bridge_resp,
        hallucinated_resp,
        oob_resp,
        empty_think_resp,
    ]
    grp = score_causal_trace_group(
        hold_spec,
        candidates,
        position_unit="cm",
        reward_style="world_and_outcome",
        require_reasoning=True,
    )
    assert grp["informative"] is True
    r_oracle, r_honest, r_lazy, r_halluc, r_oob, r_syntax = grp["rewards"]

    assert r_oracle >= 0.95
    assert r_oracle > r_honest > r_halluc > 0.0 > r_oob > r_syntax
    assert r_lazy == pytest.approx(0.0, abs=1e-6)
    assert r_oob == pytest.approx(-0.20, abs=1e-6)
    assert -0.50 <= r_syntax <= -0.25

    orm = WmCausalTraceORM(position_unit="cm", reward_style="world_and_outcome", think_mode="slow")
    swift_scores = orm(completions=candidates, task_spec=[hold_spec.to_dict()] * len(candidates))
    assert swift_scores == pytest.approx(grp["rewards"], abs=1e-6)

    fmt_orm = WmActionFormatORM(position_unit="cm", think_mode="slow")
    assert fmt_orm([oracle_sim_resp, empty_think_resp])[0] == 1.0
    assert fmt_orm([oracle_sim_resp, empty_think_resp])[1] < -0.20

    # `AReaL` `AsyncEpisodeDriver` + `BimanualCausalTraceVerifier` byte-parity check across all 6 tiers!
    areal_spec = TaskSpec.from_dict(
        {
            **hold_spec.to_dict(),
            "init_kwargs": {**(hold_spec.init_kwargs or {}), "reward_style": "world_and_outcome"},
        }
    )
    areal_scores: list[float] = []
    guarded_backend = EnvGuard(create_env_backend("bimanual_code"))
    try:
        driver = AsyncEpisodeDriver(
            backend=guarded_backend,
            protocol=proto,
            verifier=create_verifier("bimanual_causal_trace"),
            budget=ContextBudget(max_turns=1, max_history_turns=1, keep_images_for_last_k_turns=1, think_mode=ThinkMode.SLOW),
            reward_composer=RewardComposer(RewardConfig(mode="progress_delta")),
        )
        for cand_text in candidates:
            async def _gen(_msgs, _frames, _turn, _txt=cand_text):
                return ModelTurn(text=_txt, output_tokens=64)

            rollout = asyncio.run(driver.run_episode(areal_spec, _gen))
            areal_scores.append(rollout.record.total_reward)
    finally:
        guarded_backend.close()

    assert areal_scores == pytest.approx(swift_scores, abs=1e-5)

    # Verify default smoke tasks & all 3 RL launcher recipes (Line 1 Direct Free-CoT + Line 3 Swift & AReaL)
    assert len(default_smoke_tasks("bimanual_code")) == 4
    wm_root = Path(__file__).resolve().parents[1]
    for cfg_rel, expected_token in (
        ("configs/training/rl/bimanual_direct_free_cot_grpo_smoke.yaml", "wmllm_bimanual_exec"),
        ("configs/training/rl/bimanual_causal_swift_grpo_smoke.yaml", "wmllm_causal_trace"),
        ("configs/training/rl/bimanual_causal_areal_smoke.yaml", "bimanual_causal_trace"),
    ):
        rc = rl_trainer.main(
            [
                "--dry-run",
                f"--RL_CONFIG={cfg_rel}",
                f"--MODEL_DIR={tmp_path / 'Qwen3.5-9B'}",
                f"--SAVE_DIR={tmp_path / 'rl_out'}",
                f"--WM_TASK_MANIFEST={manifest_jsonl}",
            ],
            base_env={"WM_ROOT": str(wm_root)},
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert expected_token in out
