"""Synthesize paired `free_cot` & `sim_cot` bimanual causal SFT + RLVR datasets.

Implements the "Code-First, Sparse Render" pipeline on the headless Trossen MuJoCo engine:
- Renders the initial, checkpoint and perturbation views. Optional --render-outcomes also saves
  the last observed views of each physical replay, exclusively for offline inspection.
- Emits strictly paired, anti-leakage-verified files in `--out-dir`:
  1. `sft_free_cot.jsonl`       : Natural-language reasoning `<think>` (past/now -> what-if consequence -> horizon)
                                  + long-horizon or checkpointed `ee_delta` action chains (Track Free-CoT).
  2. `sft_sim_cot.jsonl`        : Same natural-language reasoning `<think>` interwoven with inline
                                  `<sim>{skill, pred, verdict}</sim>` probes + identical `ee_delta` chains (Track Sim-CoT).
  3. `sft_chat.jsonl`           : Primary `chat_files` SFT source (`--cot-style sim|free|both`, default `sim`).
  4. `rlvr_manifest.jsonl`      : `TaskSpec` JSONL shared by Direct Free-CoT RLVR & Sim-Anchored RLVR.
  5. `world_state_records.jsonl`: `world_state_v1` records with `fork_group_id` for `compile_slow_sft_jsonl.py` & `state_predict`.
  6. `summary.json`             : Counts, split audit, and anti-leakage verification stats.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import logging
import queue
import random
from collections import Counter
from pathlib import Path
from typing import Any

_WM_ROOT = Path(__file__).resolve().parents[3]

from wmllm.api import (
    ArmState,
    BimanualSkill,
    CameraFrame,
    FineARTEeDeltaProtocol,
    Observation,
    SimProbe,
    TaskSpec,
    ThinkMode,
    WorldState,
    compile_skill_chain_to_ee_delta_payload,
    format_sim_probe,
    parse_causal_response,
    render_causal_response,
)
from wmllm.api.forks import ForkSegment
from wmllm.api.physical_facts import (
    FACTS_PROMPT,
    FACTS_VERSION,
    LABEL_PROFILES,
    resolve_outcome,
)
from wmllm.dataset.cot.forks import summarize_continuations, write_fork_segments

PREDICT_SYSTEM_PROMPT = (
    "Protocol: world_state_v1 (Action-Conditioned Causal Outcome Prediction)\n"
    "Robot profile: fineart_trossen_v1 (right base [0, 0, 0] cm, left base [0, 91.5, 0] cm, gripper [0, 44] mm).\n"
    "Given the current 4-camera observation, proprioceptive arm state, and one candidate bimanual skill sequence, "
    "predict the resulting physical outcome JSON: "
    '{"outcome_category": ..., "failure_code": ..., "after_state": ...} without observing future frames.'
)


def _save_frames(
    frames_raw: list[dict[str, Any]],
    dest_dir: Path,
    prefix: str,
    *,
    base_dir: Path | None = None,
) -> list[str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for item in frames_raw:
        cam = str(item["camera"])
        img_path = (dest_dir / f"{prefix}_{cam}.jpg").resolve()
        img_path.write_bytes(base64.b64decode(item["data_b64"]))
        if base_dir is not None:
            paths.append(img_path.relative_to(base_dir.resolve()).as_posix())
        else:
            paths.append(str(img_path))
    return paths


def _obs_from_saved(paths: list[str], arms_raw: dict[str, Any], step_index: int = 0) -> Observation:
    fixed_frames: list[CameraFrame] = []
    for i, p in enumerate(paths):
        stem = Path(p).stem
        raw_cam = stem.split("_cam_", 1)[-1] if "_cam_" in stem else f"cam_{i}"
        cname = raw_cam if raw_cam.startswith("cam_") else f"cam_{raw_cam}"
        fixed_frames.append(CameraFrame(camera=cname, path=p))
    arms = {k: ArmState.from_dict(v) for k, v in arms_raw.items()}
    return Observation(
        step_index=step_index,
        frames=tuple(fixed_frames),
        arms=arms,
        control=None,
    )


def _with_image_tags(user_text: str, image_paths: list[str]) -> str:
    if not image_paths:
        while user_text.startswith("<image>"):
            user_text = user_text.removeprefix("<image>").lstrip("\n")
        return user_text
    if "<image>" in user_text:
        if user_text.count("<image>") != len(image_paths):
            raise ValueError(
                f"Expected {len(image_paths)} <image> tags in rendered user prompt, got {user_text.count('<image>')}"
            )
        return user_text
    return "\n".join("<image>" for _ in image_paths) + "\n\n" + user_text


def _shift_skill_for_perturbation(
    skill: BimanualSkill,
    perturbed_obj: str,
    delta_cm: tuple[float, float, float],
) -> BimanualSkill:
    if skill.kind == "simultaneous":
        return BimanualSkill(
            kind="simultaneous",
            left=None if skill.left is None else _shift_skill_for_perturbation(skill.left, perturbed_obj, delta_cm),
            right=None if skill.right is None else _shift_skill_for_perturbation(skill.right, perturbed_obj, delta_cm),
        )
    if skill.target in {perturbed_obj, "drawer_handle"} and skill.pos_cm is not None:
        nx = round(skill.pos_cm[0] + delta_cm[0], 1)
        ny = round(skill.pos_cm[1] + delta_cm[1], 1)
        nz = round(skill.pos_cm[2] + delta_cm[2], 1)
        return BimanualSkill(
            kind=skill.kind,
            arm=skill.arm,
            target=skill.target,
            pos_cm=(nx, ny, nz),
            part=skill.part,
            axis=skill.axis,
            delta_cm=skill.delta_cm,
            to_arm=skill.to_arm,
        )
    return skill


def _summarize_state_line(ws: WorldState, arms: dict[str, ArmState]) -> str:
    l_cm = [round(v / 10.0, 1) for v in arms["left"].position_mm]
    r_cm = [round(v / 10.0, 1) for v in arms["right"].position_mm]
    obj_bits = []
    for o in ws.objects:
        p_str = f"@{list(o.pos_cm)}" if o.pos_cm is not None else ""
        h_str = f", held={o.held_by}({o.grasp_part})" if o.held_by != "none" else ""
        s_str = f", stab={o.stabilized_by}" if o.stabilized_by != "none" else ""
        obj_bits.append(f"{o.name}({o.zone}{p_str}{h_str}{s_str})")
    return f"Left EE {l_cm} cm, Right EE {r_cm} cm; objects: " + ", ".join(obj_bits)


def _describe_skill_natural(sk: BimanualSkill) -> str:
    if sk.kind == "simultaneous":
        parts = []
        if sk.left is not None:
            parts.append(_describe_skill_natural(sk.left))
        if sk.right is not None:
            parts.append(_describe_skill_natural(sk.right))
        return "simultaneously " + " while ".join(parts)
    if sk.kind == "handover":
        return f"handover {sk.target} from {sk.arm}_arm to {sk.to_arm}_arm at {list(sk.pos_cm or ())} ({sk.part})"
    if sk.kind in {"articulate", "push_clear"}:
        return f"{sk.arm}_arm {sk.kind} {sk.target} from {list(sk.pos_cm or ())} by delta={list(sk.delta_cm or ())}"
    part_note = f" ({sk.part})" if sk.part else ""
    return f"{sk.arm}_arm {sk.kind} {sk.target}{part_note} at {list(sk.pos_cm or ())}"


def _build_paired_cot_texts(
    *,
    past_note: str,
    state_now: WorldState,
    arms_now: dict[str, ArmState],
    rejected_cf: dict[str, Any] | None,
    committed_steps: list[tuple[BimanualSkill, WorldState, str, dict[str, tuple[float, float, float]]]],
    horizon_note: str,
) -> tuple[str, str]:
    """Build strictly paired `(free_cot_think, sim_cot_think)` texts for the exact same reasoning process."""
    free_lines: list[str] = [
        f"Past -> Now: {past_note} Current state: {_summarize_state_line(state_now, arms_now)}.",
    ]
    sim_lines: list[str] = list(free_lines)

    if rejected_cf is not None:
        cf_fail = next((s for s in rejected_cf["steps"] if s.get("failure_code")), rejected_cf["steps"][-1])
        bad_sk = BimanualSkill.from_dict(cf_fail["skill"])
        fail_code = str(cf_fail.get("failure_code") or rejected_cf["expected_failure_code"])
        fail_out = str(cf_fail.get("outcome_category") or "misaligned")
        detail = str(cf_fail.get("failure_detail") or rejected_cf["branch_id"])
        why_line = (
            f"What-if check: trying `{_describe_skill_natural(bad_sk)}` directly will fail with "
            f"{fail_code} ({detail}) -> reject this branch."
        )
        free_lines.append(why_line)
        sim_lines.append(why_line)
        rej_probe = SimProbe(
            skill=bad_sk,
            pred_outcome=fail_out,
            pred_failure=fail_code,
            verdict="reject",
            from_step=0,
        )
        sim_lines.append(format_sim_probe(rej_probe))

    free_lines.append("Validated forward rollout:")
    sim_lines.append("Validated forward rollout:")
    for idx, (sk, after_ws, out_cat, arms_after_cm) in enumerate(committed_steps):
        obj_summary: dict[str, dict[str, Any]] = {}
        compact_bits: list[str] = []
        for o in after_ws.objects:
            entry: dict[str, Any] = {"zone": o.zone, "held_by": o.held_by}
            if o.pos_cm is not None:
                entry["pos_cm"] = list(o.pos_cm)
            if o.stabilized_by != "none":
                entry["stabilized_by"] = o.stabilized_by
            obj_summary[o.name] = entry
            p_bit = f"@{list(o.pos_cm)}" if o.pos_cm is not None else ""
            h_bit = f",held={o.held_by}" if o.held_by != "none" else ""
            compact_bits.append(f"{o.name}({o.zone}{p_bit}{h_bit})")
        step_line = (
            f"{idx + 1}) {_describe_skill_natural(sk)} -> outcome={out_cat} "
            f"[{'; '.join(compact_bits)}]."
        )
        free_lines.append(step_line)
        sim_lines.append(step_line)
        com_probe = SimProbe(
            skill=sk,
            pred_outcome=out_cat,
            pred_failure=None,
            pred_objects=obj_summary,
            pred_arms_cm=dict(arms_after_cm),
            verdict="commit",
            from_step=idx,
        )
        sim_lines.append(format_sim_probe(com_probe))

    free_lines.append(f"Execution horizon: {horizon_note}")
    sim_lines.append(f"Execution horizon: {horizon_note}")
    return "\n".join(free_lines), "\n".join(sim_lines)


def synthesize_dataset(
    out_dir: Path,
    *,
    episodes_per_scenario: int = 4,
    scenarios: tuple[str, ...] | None = None,
    seed_offset: int = 100,
    include_perturbation: bool = True,
    cot_style: str = "sim",
    position_unit: str = "cm",
    robot_prompt_file: Path | None = None,
    render_frames: bool = True,
    render_outcomes: bool = False,
    render_width: int = 640,
    render_height: int = 360,
    workers: int = 1,
    predict_ratio: float = 1.0,
    relative_image_paths: bool = True,
    continuation: dict[str, Any] | None = None,
    label_profile: str = "legacy",
    blind_gate_policy: Path | None = None,
    formal_release: bool = False,
) -> dict[str, Any]:
    from wmllm.env import create_env
    from wmllm.env.bimanual_code import SCENARIO_NAMES
    from wmllm.env.offline_fineart import discover_fineart_robot_prompt

    if scenarios is None:
        scenarios = SCENARIO_NAMES
    if label_profile not in LABEL_PROFILES:
        raise ValueError(f"Unknown label_profile {label_profile!r}")
    physical = label_profile == FACTS_VERSION
    segments = []
    quarantined = []
    if render_outcomes and not render_frames:
        raise ValueError("--render-outcomes requires rendering. Remove --no-render.")
    if cot_style not in {"sim", "free", "both"}:
        raise ValueError(f"cot_style must be 'sim', 'free', or 'both', got {cot_style!r}")
    if not (0.0 <= float(predict_ratio) <= 1.0):
        raise ValueError(f"predict_ratio must be in [0.0, 1.0], got {predict_ratio!r}")

    out_dir = out_dir.resolve()
    frames_root = out_dir / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_prompt_path: Path | None = None
    if robot_prompt_file is not None:
        resolved_prompt_path = Path(robot_prompt_file).expanduser().resolve()
        robot_prompt: str | None = resolved_prompt_path.read_text(encoding="utf-8")
    else:
        canonical_cand = (_WM_ROOT / "configs" / "protocols" / "action" / "ee_delta_mm_deg_v3" / "fineart_trossen" / "system_prompt.txt").resolve()
        if canonical_cand.is_file():
            resolved_prompt_path = canonical_cand
        robot_prompt = discover_fineart_robot_prompt(fallback_canonical=True)
    prompt_sha256 = hashlib.sha256((robot_prompt or "").encode("utf-8")).hexdigest() if robot_prompt else None
    proto = FineARTEeDeltaProtocol(position_unit=position_unit, robot_prompt=robot_prompt)
    fast_sys = proto.render_system(think_mode=ThinkMode.FAST)
    free_sys = proto.render_system(think_mode=ThinkMode.SLOW_FREE)
    sim_sys = proto.render_system(think_mode=ThinkMode.SLOW)

    free_rows: list[dict[str, Any]] = []
    sim_rows: list[dict[str, Any]] = []
    shared_predict_rows: list[dict[str, Any]] = []
    all_predict_rows: list[dict[str, Any]] = []
    rlvr_tasks: list[dict[str, Any]] = []
    ws_records: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    replay_verified_counts: Counter[str] = Counter()

    n_jobs = len(scenarios) * episodes_per_scenario
    n_workers = max(1, min(32, int(workers), max(1, n_jobs)))
    env_pool = [create_env("bimanual_code") for _ in range(n_workers)]
    try:
        job_specs = [
            (sc_idx, sc_name, ep_i, seed_offset + sc_idx * 1000 + ep_i)
            for sc_idx, sc_name in enumerate(scenarios)
            for ep_i in range(episodes_per_scenario)
        ]
        frame_base = out_dir if relative_image_paths else None

        def inspect(env: Any, name: str, seed: int) -> dict[str, Any]:
            info = env.inspect_scenario(
                name,
                seed=seed,
                render_init=render_frames,
                render_perturbation=bool(include_perturbation and render_frames),
                render_checkpoint=render_frames,
                render_outcomes=render_outcomes,
                render_width=render_width,
                render_height=render_height,
                **({"continuation": continuation} if continuation is not None else {}),
                **({"label_profile": label_profile} if physical else {}),
            )
            if render_outcomes:
                # Flush evidence per scene instead of retaining every replay's images in memory.
                branches = [info["nominal"], *info["counterfactuals"]]
                random.Random(seed * 104729 + 37).shuffle(branches)
                for index, branch in enumerate(branches):
                    frames = branch.pop("ee_delta_frames_after")
                    if not frames or [f["camera"] for f in frames] != [f["camera"] for f in info["frames_0"]]:
                        raise RuntimeError(f"Missing replay views for {name} seed {seed}")
                    branch["images_after"] = _save_frames(
                        frames, frames_root / f"{name}_s{seed:04d}", f"result_{index}", base_dir=frame_base
                    )
            return info

        inspected_by_key: dict[tuple[int, int], dict[str, Any]] = {}
        if n_workers == 1:
            for sc_idx, sc_name, ep_i, seed in job_specs:
                inspected_by_key[(sc_idx, ep_i)] = inspect(env_pool[0], sc_name, seed)
        else:
            avail_q: queue.Queue[Any] = queue.Queue()
            for e_inst in env_pool:
                avail_q.put(e_inst)

            def _run_inspect(job: tuple[int, str, int, int]) -> tuple[tuple[int, int], dict[str, Any]]:
                s_idx, s_name, e_idx, sd_val = job
                worker_env = avail_q.get()
                try:
                    res_info = inspect(worker_env, s_name, sd_val)
                    return (s_idx, e_idx), res_info
                finally:
                    avail_q.put(worker_env)

            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                for key_pair, res_info in pool.map(_run_inspect, job_specs):
                    inspected_by_key[key_pair] = res_info

        for sc_idx, sc_name in enumerate(scenarios):
            for ep_i in range(episodes_per_scenario):
                seed = seed_offset + sc_idx * 1000 + ep_i
                scene_id = f"{sc_name}_s{seed:04d}"
                info = inspected_by_key[(sc_idx, ep_i)]
                if continuation is not None:
                    result = info["continuation"]
                    if continuation.get("capture_evidence"):
                        evidence_dir = out_dir / "continuation"
                        evidence_dir.mkdir(exist_ok=True)
                        (evidence_dir / f"{scene_id}.json").write_text(
                            json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
                        )
                    evidence = (
                        {c["comparison_id"]: c["physical_facts"] for c in result["comparisons"]} if physical else {}
                    )
                    for row in result["segments"]:
                        if physical:
                            facts = evidence[row["comparison_id"]][row["branch_id"]]
                            row = dict(row, physical_facts=facts)
                        segments.append(ForkSegment.from_dict(row))
                    quarantined.extend(dict(item, scene_id=scene_id) for item in result["quarantined"])

                # Hard physical replay gate #1: nominal pure `ee_delta` must succeed with 0 controller errors!
                if not bool(info["nominal"].get("ee_delta_verified")):
                    raise RuntimeError(
                        f"Physical replay gate failed for nominal {scene_id}: "
                        f"err={info['nominal'].get('ee_delta_error')}, prog={info['nominal'].get('ee_delta_progress')}"
                    )
                replay_verified_counts["slow_start_plan"] += 1

                # Hard physical replay gate #2: every counterfactual branch must fail in BOTH skill & pure `ee_delta`
                # AND match its intended causal failure stage (`intended_failure_matched`)!
                for cf_chk in info["counterfactuals"]:
                    if bool(cf_chk.get("task_success")) or bool(cf_chk.get("ee_delta_task_success")):
                        raise RuntimeError(
                            f"Counterfactual physical gate failed on {scene_id}/{cf_chk['branch_id']}: "
                            f"skill_ok={cf_chk.get('task_success')}, ee_delta_ok={cf_chk.get('ee_delta_task_success')}"
                        )
                    if "intended_failure_matched" in cf_chk and not bool(cf_chk.get("intended_failure_matched")):
                        raise RuntimeError(
                            f"Counterfactual causal attribution mismatch on {scene_id}/{cf_chk['branch_id']}: "
                            f"expected={cf_chk.get('expected_failure_code')}, got_first={cf_chk.get('first_failure_code')}"
                        )
                    replay_verified_counts["counterfactual_rejected"] += 1

                ep_frame_dir = frames_root / scene_id
                i0_paths = _save_frames(info["frames_0"], ep_frame_dir, "t0", base_dir=frame_base) if render_frames else []
                obs0 = _obs_from_saved(i0_paths, info["arms_0"], step_index=0)
                state_0 = WorldState.from_dict(info["state_0"])
                instruction = str(info["instruction"])

                nom_steps_raw = info["nominal"]["steps"]
                nom_skills = [BimanualSkill.from_dict(s["skill"]) for s in nom_steps_raw]
                committed_tuples = [
                    (
                        BimanualSkill.from_dict(s["skill"]),
                        WorldState.from_dict(s["after_state"]),
                        str(s["outcome_category"]),
                        {
                            ak: (float(av[0]), float(av[1]), float(av[2]))
                            for ak, av in (s.get("arms_after_cm") or {}).items()
                        },
                    )
                    for s in nom_steps_raw
                ]

                task_meta: dict[str, Any] = {
                    "scene_id": scene_id,
                    "scenario_name": sc_name,
                    "visual_domain": "sim_trossen_mujoco",
                    "max_turns": max(2, len(nom_steps_raw) + 1),
                }
                if resolved_prompt_path is not None:
                    task_meta["robot_prompt_file"] = str(resolved_prompt_path)
                task_spec = TaskSpec(
                    task_id=scene_id,
                    instruction=instruction,
                    env_name="bimanual_code",
                    seed=seed,
                    layout_index=ep_i,
                    init_kwargs={
                        "scenario_name": sc_name,
                        "seed": seed,
                        "images": i0_paths,
                        "render_init": render_frames,
                        "render_steps": False,
                        "arms_0": info["arms_0"],
                        "state_0": info["state_0"],
                        "nominal_horizon": len(nom_steps_raw),
                        "causal_trace_eval": True,
                    },
                    metadata=task_meta,
                )
                rlvr_tasks.append(task_spec.to_dict())

                # 1) One-shot full multi-stage long action chain (`slow_start_plan`: 5..16 steps in one turn!)
                long_act_payload = info["nominal"].get("ee_delta_payload") or compile_skill_chain_to_ee_delta_payload(
                    nom_skills,
                    obs0.arms,
                    position_unit=position_unit,
                )
                if position_unit != "cm":
                    long_act_payload = compile_skill_chain_to_ee_delta_payload(
                        nom_skills,
                        obs0.arms,
                        position_unit=position_unit,
                    )
                step0_cf = next(
                    (c for c in info["counterfactuals"] if c["steps"] and c["steps"][0].get("failure_code")),
                    info["counterfactuals"][0],
                )
                free_think_0, sim_think_0 = _build_paired_cot_texts(
                    past_note="Episode start, no prior action executed.",
                    state_now=state_0,
                    arms_now=obs0.arms,
                    rejected_cf=step0_cf,
                    committed_steps=committed_tuples,
                    horizon_note=(
                        f"All {len(nom_skills)} stages are fully observable; emit the complete "
                        f"{len(long_act_payload['steps'])}-step dual-arm action chain in one turn."
                    ),
                )
                ans_free_0 = render_causal_response(free_think_0, long_act_payload)
                ans_sim_0 = render_causal_response(sim_think_0, long_act_payload)
                assert len(parse_causal_response(ans_free_0, protocol=proto, require_reasoning=True).action.steps) >= 3
                parsed_sim_0 = parse_causal_response(ans_sim_0, protocol=proto, require_reasoning=True)
                assert len(parsed_sim_0.sim_probes) == len(nom_skills) + 1

                user_0 = _with_image_tags(proto.render_user(task_spec, obs0, turn=1), i0_paths)
                free_rows.append(
                    {
                        "sample_id": f"{scene_id}_slow_start_free",
                        "scene_id": scene_id,
                        "scenario_name": sc_name,
                        "cot_style": "free",
                        "sample_type": "slow_start_plan",
                        "messages": [
                            {"role": "system", "content": free_sys},
                            {"role": "user", "content": user_0},
                            {"role": "assistant", "content": ans_free_0},
                        ],
                        "images": i0_paths,
                    }
                )
                sim_rows.append(
                    {
                        "sample_id": f"{scene_id}_slow_start",
                        "scene_id": scene_id,
                        "scenario_name": sc_name,
                        "cot_style": "sim",
                        "sample_type": "slow_start_plan",
                        "messages": [
                            {"role": "system", "content": sim_sys},
                            {"role": "user", "content": user_0},
                            {"role": "assistant", "content": ans_sim_0},
                        ],
                        "images": i0_paths,
                    }
                )
                counts["slow_start_plan"] += 1

                # 2) Multi-turn checkpointed continuation (`fast_continuation` after completing stages 1..K-1)
                chk = info.get("checkpoint")
                if len(committed_tuples) >= 2 and isinstance(chk, dict):
                    if not bool(chk.get("ee_delta_verified")):
                        raise RuntimeError(
                            f"Physical replay gate failed for checkpoint {scene_id}: "
                            f"err={chk.get('ee_delta_error')}, prog={chk.get('ee_delta_progress')}"
                        )
                    replay_verified_counts["fast_continuation"] += 1
                    chk_paths = (
                        _save_frames(chk["frames"], ep_frame_dir, "t_chk", base_dir=frame_base)
                        if (render_frames and chk.get("frames"))
                        else []
                    )
                    prev_state = WorldState.from_dict(chk["state"])
                    obs_chk = _obs_from_saved(chk_paths, chk["arms"], step_index=int(chk["step_idx"]))
                    fb_ok = f"[CHECKPOINT_VERIFIED] {prev_state.to_prompt_summary()}"
                    user_fast = _with_image_tags(
                        proto.render_user(task_spec, obs_chk, turn=2, feedback=fb_ok),
                        chk_paths,
                    )
                    act_rem = (
                        chk["ee_delta_payload"]
                        if (position_unit == "cm" and isinstance(chk.get("ee_delta_payload"), dict))
                        else compile_skill_chain_to_ee_delta_payload(
                            [committed_tuples[-1][0]],
                            obs_chk.arms,
                            position_unit=position_unit,
                        )
                    )
                    ans_fast = render_causal_response(None, act_rem)
                    parse_causal_response(ans_fast, protocol=proto)
                    fast_record = {
                        "sample_id": f"{scene_id}_fast_cont",
                        "scene_id": scene_id,
                        "scenario_name": sc_name,
                        "cot_style": "fast",
                        "sample_type": "fast_continuation",
                        "messages": [
                            {"role": "system", "content": fast_sys},
                            {"role": "user", "content": user_fast},
                            {"role": "assistant", "content": ans_fast},
                        ],
                        "images": chk_paths,
                    }
                    free_rows.append(fast_record)
                    sim_rows.append(fast_record)
                    counts["fast_continuation"] += 1

                # 3) Closed-loop mid-episode perturbation replan (Event-Triggered Sparse Render I_t + Settled Physics Gate!)
                pert = info.get("perturbation")
                if include_perturbation and isinstance(pert, dict) and (pert.get("frames") or not render_frames):
                    if not bool(pert.get("recovery_ee_delta_verified")):
                        raise RuntimeError(
                            f"Physical replay gate failed for perturbation replan {scene_id}: "
                            f"err={pert.get('recovery_ee_delta_error')}, prog={pert.get('recovery_ee_delta_progress')}"
                        )
                    replay_verified_counts["slow_perturbation_replan"] += 1
                    it_paths = (
                        _save_frames(pert["frames"], ep_frame_dir, "t_perturb", base_dir=frame_base)
                        if (render_frames and pert.get("frames"))
                        else []
                    )
                    after_idx = int(pert["after_step_idx"])
                    obs_pert = _obs_from_saved(it_paths, pert["arms"], step_index=after_idx + 1)
                    actual_st = WorldState.from_dict(pert["actual_state"])
                    p_obj = str(pert["perturbed_object"])
                    d_cm = tuple(float(x) for x in pert["delta_cm"])
                    rem_tuples = [
                        (
                            BimanualSkill.from_dict(rs["skill"]),
                            WorldState.from_dict(rs["after_state"]),
                            str(rs["outcome_category"]),
                            {
                                ak: (float(av[0]), float(av[1]), float(av[2]))
                                for ak, av in (rs.get("arms_after_cm") or {}).items()
                            },
                        )
                        for rs in pert["recovery_steps"]
                    ]
                    if position_unit == "cm" and isinstance(pert.get("recovery_ee_delta_payload"), dict):
                        replan_act = dict(pert["recovery_ee_delta_payload"])
                        replan_act["progress"] = f"realign_{p_obj}_and_complete"
                    else:
                        replan_act = compile_skill_chain_to_ee_delta_payload(
                            [t[0] for t in rem_tuples],
                            obs_pert.arms,
                            progress=f"realign_{p_obj}_and_complete",
                            position_unit=position_unit,
                        )
                    free_rep, sim_rep = _build_paired_cot_texts(
                        past_note=(
                            f"Unexpected slip/nudge after stage {after_idx + 1}: "
                            f"{p_obj} settled on table at shifted delta_cm={list(d_cm)}."
                        ),
                        state_now=actual_st,
                        arms_now=obs_pert.arms,
                        rejected_cf=None,
                        committed_steps=rem_tuples,
                        horizon_note=(
                            f"Re-anchored full {len(rem_tuples)}-stage recovery plan from settled pose; "
                            f"emit {len(replan_act['steps'])}-step corrective action chain."
                        ),
                    )
                    ans_rep_free = render_causal_response(free_rep, replan_act)
                    ans_rep_sim = render_causal_response(sim_rep, replan_act)
                    parse_causal_response(ans_rep_free, protocol=proto, require_reasoning=True)
                    parse_causal_response(ans_rep_sim, protocol=proto, require_reasoning=True)
                    fb_slip = f"[UNEXPECTED_STATE_DRIFT] {p_obj} shifted during execution; verify current frames and replan."
                    user_replan = _with_image_tags(
                        proto.render_user(task_spec, obs_pert, turn=obs_pert.step_index + 1, feedback=fb_slip),
                        it_paths,
                    )
                    free_rows.append(
                        {
                            "sample_id": f"{scene_id}_slow_replan_free",
                            "scene_id": scene_id,
                            "scenario_name": sc_name,
                            "cot_style": "free",
                            "sample_type": "slow_perturbation_replan",
                            "messages": [
                                {"role": "system", "content": free_sys},
                                {"role": "user", "content": user_replan},
                                {"role": "assistant", "content": ans_rep_free},
                            ],
                            "images": it_paths,
                        }
                    )
                    sim_rows.append(
                        {
                            "sample_id": f"{scene_id}_slow_replan",
                            "scene_id": scene_id,
                            "scenario_name": sc_name,
                            "cot_style": "sim",
                            "sample_type": "slow_perturbation_replan",
                            "messages": [
                                {"role": "system", "content": sim_sys},
                                {"role": "user", "content": user_replan},
                                {"role": "assistant", "content": ans_rep_sim},
                            ],
                            "images": it_paths,
                        }
                    )
                    counts["slow_perturbation_replan"] += 1

                # 4) Same-domain contrastive `PREDICT` pairs sharing `fork_group_id`
                fork_id = f"{scene_id}_fork0"
                nom_last = nom_steps_raw[-1]
                label_steps = {"nominal": nom_last}
                branches_for_predict = [
                    (
                        "nominal",
                        "nominal",
                        None,
                        [s["skill"] for s in nom_steps_raw],
                        "progressed",
                        None,
                        nom_last["after_state"],
                        long_act_payload,
                        {
                            # Replay uses cm, even if the exported training template uses mm.
                            "position_unit": "cm",
                            "requested_action": info["nominal"]["ee_delta_payload"],
                            "images_after": info["nominal"].get("images_after", []),
                            "task_success": bool(info["nominal"].get("ee_delta_verified")),
                            "progress": float(info["nominal"].get("ee_delta_progress", 0.0)),
                            "error": info["nominal"].get("ee_delta_error"),
                            "executed_steps": int(info["nominal"].get("ee_delta_executed_steps", 0)),
                            "after_state": info["nominal"].get("ee_delta_after_state"),
                            "start_state_hash": info["nominal"].get("start_state_hash"),
                            "end_state_hash": info["nominal"].get("end_state_hash"),
                        },
                    )
                ]
                for cf in info["counterfactuals"]:
                    cf_fail = next((s for s in cf["steps"] if s.get("failure_code")), cf["steps"][-1])
                    label_steps[cf["branch_id"]] = cf_fail
                    branches_for_predict.append(
                        (
                            cf["branch_id"],
                            "counterfactual",
                            {"category": cf["category"], "expected_failure_code": cf["expected_failure_code"]},
                            [s["skill"] for s in cf["steps"]],
                            cf_fail["outcome_category"],
                            cf_fail["failure_code"],
                            cf_fail["after_state"],
                            None,
                            {
                                # Evidence only. Keep failed commands out of imitation targets.
                                "position_unit": "cm",
                                "requested_action": cf["ee_delta_payload"],
                                "images_after": cf.get("images_after", []),
                                "executed_steps": cf["ee_delta_executed_steps"],
                                "task_success": bool(cf.get("ee_delta_task_success", False)),
                                "progress": float(cf.get("ee_delta_progress", 0.0)),
                                "error": cf.get("ee_delta_error"),
                                "after_state": cf.get("ee_delta_after_state"),
                                "start_state_hash": cf.get("start_state_hash"),
                                "end_state_hash": cf.get("end_state_hash"),
                            },
                        )
                    )

                include_fork_in_sft = (
                    float(predict_ratio) >= 1.0
                    or (float(predict_ratio) > 0.0 and random.Random(seed * 7919 + 13).random() < float(predict_ratio))
                )
                random.Random(seed * 104729 + 37).shuffle(branches_for_predict)
                for (
                    b_id,
                    b_type,
                    pert_meta,
                    sk_seq,
                    out_cat,
                    fail_code,
                    after_st,
                    act_for_ws,
                    ee_outcome_meta,
                ) in branches_for_predict:
                    pred_query = {
                        "task": instruction,
                        "arms_cm": {arm: obs0.arms[arm].to_payload_dict("cm") for arm in ("left", "right")},
                        "candidate_skills": sk_seq,
                    }
                    labels = {}
                    if physical:
                        step = label_steps[b_id]
                        labels = {"stage_id": step["stage_id"], "physical_facts": step["physical_facts"]}
                        out_cat = resolve_outcome(
                            fail_code,
                            stage=labels["stage_id"],
                            measured_outcome=out_cat,
                            facts=labels["physical_facts"],
                        )
                    pred_target = {
                        **labels,
                        "outcome_category": out_cat,
                        "failure_code": fail_code,
                        "after_state": after_st,
                    }
                    pred_row = {
                        "sample_id": f"{scene_id}_predict_{b_id}",
                        "scene_id": scene_id,
                        "fork_group_id": fork_id,
                        "branch_type": b_type,
                        "scenario_name": sc_name,
                        "sample_type": "counterfactual_predict",
                        "messages": [
                            {"role": "system", "content": PREDICT_SYSTEM_PROMPT + (FACTS_PROMPT if physical else "")},
                            {
                                "role": "user",
                                "content": _with_image_tags(
                                    json.dumps(pred_query, ensure_ascii=False),
                                    i0_paths,
                                ),
                            },
                            {
                                "role": "assistant",
                                "content": json.dumps(pred_target, ensure_ascii=False, separators=(",", ":")),
                            },
                        ],
                        "images": i0_paths,
                    }
                    all_predict_rows.append(pred_row)
                    if include_fork_in_sft:
                        shared_predict_rows.append(pred_row)
                        counts["counterfactual_predict"] += 1

                    ws_records.append(
                        {
                            "schema_version": "world_state_v1",
                            **labels,
                            "sample_id": f"{scene_id}_{b_id}",
                            "scene_id": scene_id,
                            "visual_domain": "sim",
                            "fork_group_id": fork_id,
                            "branch_id": b_id,
                            "branch_type": b_type,
                            "perturbation": pert_meta,
                            "label_source": "sim_privileged",
                            "scenario_name": sc_name,
                            "task": instruction,
                            "images_before": i0_paths,
                            "arms_before": info["arms_0"],
                            "candidate_skills": sk_seq,
                            "action_payload": act_for_ws,
                            "before_state": info["state_0"],
                            "after_state": after_st,
                            "skill_after_state": after_st,
                            "ee_delta_after_state": ee_outcome_meta.get("after_state"),
                            "ee_delta_execution": ee_outcome_meta,
                            "transition": {
                                "outcome_category": out_cat,
                                "failure_code": fail_code,
                                "intent_achieved": b_type == "nominal",
                                "phase_transition": {
                                    "is_meaningful_decision_point": True,
                                    "should_switch_action": b_type != "nominal",
                                },
                            },
                        }
                    )
    finally:
        for e_inst in env_pool:
            try:
                e_inst.close()
            except Exception:  # Finish closing the other workers
                logging.getLogger(__name__).exception("Failed to close a simulation worker")

    full_free = free_rows + shared_predict_rows
    full_sim = sim_rows + shared_predict_rows
    if cot_style == "free":
        primary_rows = full_free
    elif cot_style == "sim":
        primary_rows = full_sim
    else:
        primary_rows = sim_rows + [r for r in free_rows if r["cot_style"] == "free"] + shared_predict_rows

    for collection in (free_rows, sim_rows, full_free, full_sim, primary_rows, all_predict_rows):
        for row in collection:
            raw_row_txt = json.dumps(row, ensure_ascii=False)
            assert "np.float" not in raw_row_txt and "numpy" not in raw_row_txt, (
                f"Numpy scalar representation leaked into {row['sample_id']}"
            )
            img_tag_count = row["messages"][1]["content"].count("<image>")
            assert img_tag_count == len(row["images"]), (
                f"<image> count mismatch in {row['sample_id']}: {img_tag_count} vs {len(row['images'])}"
            )
            if row["sample_type"] in {"slow_start_plan", "counterfactual_predict"}:
                assert all(
                    ("t_perturb" not in img and "t_chk" not in img) for img in row["images"]
                ), f"Future frame leaked in {row['sample_id']}"
            if row["sample_type"] == "fast_continuation":
                assert all("t_perturb" not in img for img in row["images"]), f"Perturb frame leaked in {row['sample_id']}"
            if row.get("branch_type") == "counterfactual":
                assert row["sample_type"] == "counterfactual_predict", "Counterfactual action leaked into ACT supervision!"

    def _write_jsonl(target_p: Path, rows_list: list[dict[str, Any]]) -> None:
        txt = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_list) + "\n") if rows_list else ""
        assert "np.float" not in txt, f"Numpy leak detected while writing {target_p}"
        target_p.write_text(txt, encoding="utf-8")

    _write_jsonl(out_dir / "world_state_records.jsonl", ws_records)
    if formal_release or blind_gate_policy is not None:
        from wmllm.eval.blind_shortcut import BlindShortcutGate

        selected_forks = {r["fork_group_id"] for r in shared_predict_rows}
        BlindShortcutGate(blind_gate_policy).check(
            ws_records, out_dir, selected=[r for r in ws_records if r["fork_group_id"] in selected_forks],
            formal_release=formal_release,
        )
    _write_jsonl(out_dir / "sft_action_free_cot.jsonl", free_rows)
    _write_jsonl(out_dir / "sft_action_sim_cot.jsonl", sim_rows)
    _write_jsonl(out_dir / "sft_predict.jsonl", all_predict_rows)
    _write_jsonl(out_dir / "sft_free_cot.jsonl", full_free)
    _write_jsonl(out_dir / "sft_sim_cot.jsonl", full_sim)
    _write_jsonl(out_dir / "sft_chat.jsonl", primary_rows)
    _write_jsonl(out_dir / "rlvr_manifest.jsonl", rlvr_tasks)

    summary = {
        "scenarios": list(scenarios),
        "episodes_per_scenario": episodes_per_scenario,
        "seed_offset": seed_offset,
        "position_unit": position_unit,
        "cot_style": cot_style,
        "predict_ratio": float(predict_ratio),
        "relative_image_paths": bool(relative_image_paths),
        "system_prompt_path": None if resolved_prompt_path is None else str(resolved_prompt_path),
        "system_prompt_sha256": prompt_sha256,
        "num_scenes": len(rlvr_tasks),
        "num_sft_action_free_cot_rows": len(free_rows),
        "num_sft_action_sim_cot_rows": len(sim_rows),
        "num_sft_predict_rows": len(all_predict_rows),
        "num_sft_free_cot_rows": len(full_free),
        "num_sft_sim_cot_rows": len(full_sim),
        "num_sft_primary_rows": len(primary_rows),
        "num_sft_rows": len(primary_rows),
        "num_world_state_records": len(ws_records),
        "sample_type_counts": dict(counts),
        "physical_replay_verified_counts": dict(replay_verified_counts),
        "physical_replay_gate_passed": True,
        "anti_leakage_verified": True,
        "zero_numpy_scalar_leak_verified": True,
    }
    if physical:
        summary["label_profile"] = label_profile
    if continuation is not None:
        write_fork_segments(out_dir / "fork_segments.jsonl", segments)
        summary["continuation"] = {**summarize_continuations(segments), "quarantined": quarantined}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    from wmllm.env.bimanual_code import ALL_SCENARIO_NAMES, SCENARIO_NAMES

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for SFT/RLVR JSONL & sparse frames")
    ap.add_argument("--episodes-per-scenario", type=int, default=4)
    ap.add_argument("--scenarios", default=",".join(SCENARIO_NAMES), help="Comma-separated scenarios or 'all'")
    ap.add_argument("--seed-offset", "--seed", dest="seed_offset", type=int, default=100)
    ap.add_argument("--no-perturbation", action="store_true")
    ap.add_argument("--render-outcomes", action="store_true", help="Save replay end views as offline evidence")
    ap.add_argument("--no-render", action="store_true", help="Pure headless synthesis without camera rendering")
    ap.add_argument("--render-width", type=int, default=640)
    ap.add_argument("--render-height", type=int, default=360)
    ap.add_argument("--robot-prompt-file", type=Path, default=None, help="Optional FineART system_prompt.txt path")
    ap.add_argument("--cot-style", choices=("sim", "free", "both"), default="sim")
    ap.add_argument("--position-unit", choices=("cm", "mm"), default="cm")
    ap.add_argument("--predict-ratio", type=float, default=1.0, help="Fork-group sampling ratio [0..1] for PREDICT rows in multitask sft_*.jsonl")
    ap.add_argument("--absolute-image-paths", action="store_true", help="Write absolute image paths instead of portable relative 'frames/...' paths")
    ap.add_argument("--workers", type=int, default=1, help="Number of single-thread RPC workers for parallel synthesis (1..32)")
    ap.add_argument("--formal-release", action="store_true")
    ap.add_argument("--blind-gate-policy", type=Path)
    ap.add_argument("--label-profile", choices=LABEL_PROFILES, default="legacy")
    ap.add_argument("--continuation", type=json.loads, help='JSON options for dual_bin_sort, e.g. {"recovery_budget":2}')
    args = ap.parse_args(argv)

    if args.scenarios.strip().lower() == "all":
        sc_tuple = ALL_SCENARIO_NAMES
    else:
        sc_tuple = tuple(s.strip() for s in args.scenarios.split(",") if s.strip())
    summary = synthesize_dataset(
        args.out_dir,
        episodes_per_scenario=args.episodes_per_scenario,
        scenarios=sc_tuple,
        seed_offset=args.seed_offset,
        include_perturbation=not args.no_perturbation,
        cot_style=args.cot_style,
        position_unit=args.position_unit,
        robot_prompt_file=args.robot_prompt_file,
        render_frames=not args.no_render,
        render_outcomes=args.render_outcomes,
        render_width=args.render_width,
        render_height=args.render_height,
        workers=args.workers,
        predict_ratio=args.predict_ratio,
        relative_image_paths=not args.absolute_image_paths,
        label_profile=args.label_profile,
        formal_release=args.formal_release,
        blind_gate_policy=args.blind_gate_policy,
        continuation=args.continuation,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0
