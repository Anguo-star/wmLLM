#!/usr/bin/env python3
"""Compile unified `world_state_v1` records (real Line 2 & headless-sim Line 3) into multi-task Slow SFT JSONL.

Compiles `DESCRIBE`, `COMPARE`, `PREDICT`, and `SLOW ACT` (`--cot-style free|sim|both`)
while strictly enforcing all 5 anti-leakage & split-integrity red lines:
1. Future-frame isolation: `after` frames NEVER enter `DESCRIBE(before)`, `PREDICT`, or `SLOW ACT` inputs.
2. Counterfactual isolation: `branch_type == "counterfactual"` actions NEVER enter `ACT` supervision labels.
3. Pseudo-decision-point cleaning: `is_meaningful_decision_point == false` windows are excluded from `SLOW ACT`.
4. Task-specific System Prompts: distinct headers for `DESCRIBE`, `COMPARE`, `PREDICT`, and `SLOW ACT`.
5. Atomic Episode / Scene Split: all variants & forks sharing `scene_id` / `episode_index` stay in the same split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_WM_ROOT = Path(__file__).resolve().parents[2]
if str(_WM_ROOT) not in sys.path:
    sys.path.insert(0, str(_WM_ROOT))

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
    compose_arm_step,
    format_sim_probe,
    render_causal_response,
)
from wmllm.api.physical_facts import (
    FACTS_PROMPT,
    FACTS_VERSION,
    LABEL_PROFILES,
    PhysicalFacts,
    placement_failure,
    resolve_outcome,
)

DESCRIBE_SYSTEM_PROMPT = (
    "Protocol: world_state_v1 (Current Scene & Manipulation State Description)\n"
    "Robot profile: fineart_trossen_v1 (right base [0, 0, 0] cm, left base [0, 91.5, 0] cm, gripper [0, 44] mm).\n"
    "Given the current 4-camera observation, proprioceptive arm state, and task instruction, "
    "return one JSON object describing `world_state_v1` (`subtask`, `objects`, `relations`, `held_by`). "
    "Use null when occluded or uncertain."
)

COMPARE_SYSTEM_PROMPT = (
    "Protocol: world_state_v1 (Post-Action Transition & Boundary Verification)\n"
    "Robot profile: fineart_trossen_v1.\n"
    "Given 4 BEFORE camera views, the executed action, and 4 AFTER camera views, "
    "return one JSON object summarizing `outcome_category`, `intent_achieved`, `after_state`, "
    "and `phase_transition`."
)

PREDICT_SYSTEM_PROMPT = (
    "Protocol: world_state_v1 (Action-Conditioned Causal Outcome Prediction)\n"
    "Robot profile: fineart_trossen_v1 (right base [0, 0, 0] cm, left base [0, 91.5, 0] cm, gripper [0, 44] mm).\n"
    "Given the current 4-camera observation, proprioceptive arm state, and candidate action/skills, "
    "predict the resulting physical outcome JSON: "
    '{"outcome_category": ..., "failure_code": ..., "after_state": ...} without observing future frames.'
)


def _img_placeholders(paths: list[str]) -> str:
    return "\n".join("<image>" for _ in paths)


def _coerce_arms(arms_raw: dict[str, Any] | None) -> dict[str, ArmState]:
    default_arm = ArmState(position_mm=(0.0, 450.0, 300.0), quaternion_xyzw=(0.0, 0.0, 0.0, 1.0), carriage_mm=36.0)
    if not isinstance(arms_raw, dict):
        return {"left": default_arm, "right": default_arm}
    out: dict[str, ArmState] = {}
    for side in ("left", "right"):
        st = arms_raw.get(side)
        if not isinstance(st, dict):
            out[side] = default_arm
            continue
        if "position_mm" in st:
            out[side] = ArmState.from_dict(st)
        elif "position_cm" in st:
            pcm = st["position_cm"]
            out[side] = ArmState(
                position_mm=(float(pcm[0]) * 10.0, float(pcm[1]) * 10.0, float(pcm[2]) * 10.0),
                quaternion_xyzw=tuple(float(x) for x in st.get("quaternion_xyzw", (0.0, 0.0, 0.0, 1.0))),  # type: ignore[arg-type]
                carriage_mm=float(st.get("carriage_mm", 36.0)),
            )
        else:
            out[side] = default_arm
    return out


def _atomic_split_is_val(group_key: str, val_ratio: float) -> bool:
    if val_ratio <= 0.0:
        return False
    if val_ratio >= 1.0:
        return True
    digest = hashlib.sha256(group_key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / float(2**32)
    return bucket < val_ratio


def _summarize_net_delta(
    proto: FineARTEeDeltaProtocol,
    arms_bef: dict[str, ArmState],
    act_payload: dict[str, Any],
) -> tuple[int, str]:
    raw_json = json.dumps(act_payload, ensure_ascii=False, separators=(",", ":"))
    try:
        batch = proto.parse_response(raw_json, think_mode=ThinkMode.FAST)
    except (TypeError, ValueError, OverflowError):
        steps = act_payload.get("steps") or []
        return len(steps), f"emit {len(steps)}-step action sequence"

    curr = dict(arms_bef)
    active_sides: list[str] = []
    for st in batch.steps:
        for side in ("left", "right"):
            cmds = st.get(side, ())
            if any(c.kind != "wait" for c in cmds) and side not in active_sides:
                active_sides.append(side)
            if side in curr:
                curr[side] = compose_arm_step(curr[side], cmds)
    parts: list[str] = []
    for side in (active_sides or ["left", "right"]):
        if side not in arms_bef or side not in curr:
            continue
        dx = (curr[side].position_mm[0] - arms_bef[side].position_mm[0]) / 10.0
        dy = (curr[side].position_mm[1] - arms_bef[side].position_mm[1]) / 10.0
        dz = (curr[side].position_mm[2] - arms_bef[side].position_mm[2]) / 10.0
        dg = curr[side].carriage_mm - arms_bef[side].carriage_mm
        parts.append(f"{side}_arm net delta=({dx:+.1f}, {dy:+.1f}, {dz:+.1f}) cm, grip={dg:+.2f} mm")
    return len(batch.steps), "; ".join(parts)


def _build_slow_act_think(
    rec: dict[str, Any],
    *,
    proto: FineARTEeDeltaProtocol,
    arms_bef: dict[str, ArmState],
    sibling_cfs: list[dict[str, Any]],
    with_sim_probes: bool,
) -> str:
    bef_ws = WorldState.from_dict(rec["before_state"])
    aft_ws = WorldState.from_dict(rec["after_state"])
    trans = rec.get("transition") or {}
    out_cat = str(trans.get("outcome_category") or "progressed")
    prim = rec.get("primitive_summary")
    cand_skills = rec.get("candidate_skills") or []
    subtask = rec.get("subtask") or bef_ws.subtask or rec.get("task") or "current stage"

    l_pos = [round(v / 10.0, 1) for v in arms_bef["left"].position_mm]
    r_pos = [round(v / 10.0, 1) for v in arms_bef["right"].position_mm]
    lines = [
        (
            f"Past -> Now: Subtask focus is '{subtask}'. "
            f"Left EE at {l_pos} cm (grip {arms_bef['left'].carriage_mm:.1f} mm), "
            f"Right EE at {r_pos} cm (grip {arms_bef['right'].carriage_mm:.1f} mm); "
            f"scene state: {bef_ws.to_prompt_summary()}."
        ),
    ]

    # What-if counterfactual check (from sibling counterfactual fork when available, or workspace/gripper safety check)
    step0_cf = next(
        (
            cf
            for cf in sibling_cfs
            if (cf.get("candidate_skills") or [])
            and (cf.get("transition") or {}).get("failure_code")
        ),
        None,
    )
    if step0_cf is not None:
        cf_tr = step0_cf.get("transition") or {}
        cf_sk = BimanualSkill.from_dict(step0_cf["candidate_skills"][0])
        cf_fail = str(cf_tr.get("failure_code") or "CONSTRAINT_VIOLATION")
        cf_out = str(cf_tr.get("outcome_category") or "misaligned")
        lines.append(
            f"Counterfactual check: attempting {cf_sk.kind} with {cf_sk.arm or 'single'}_arm without satisfying "
            f"bimanual workspace/stabilization constraints triggers {cf_fail} ({cf_out}) -> reject."
        )
        if with_sim_probes:
            lines.append(
                format_sim_probe(
                    SimProbe(
                        skill=cf_sk,
                        pred_outcome=cf_out,
                        pred_failure=cf_fail,
                        verdict="reject",
                        from_step=0,
                    )
                )
            )
    else:
        lines.append(
            "Consequence check: premature gripper closure or moving the idle arm would cause missed_grasp or "
            "workspace interference; keep non-active axes steady while aligning to target affordance."
        )

    if prim:
        lines.append(f"Forward rollout: {prim} -> expected outcome={out_cat}, resulting state: {aft_ws.to_prompt_summary()}.")
    elif cand_skills:
        lines.append(
            f"Forward rollout ({len(cand_skills)} stage(s)) -> expected outcome={out_cat}, "
            f"resulting state: {aft_ws.to_prompt_summary()}."
        )
    else:
        lines.append(f"Forward rollout -> expected post-action state: {aft_ws.to_prompt_summary()} (outcome={out_cat}).")

    if with_sim_probes and cand_skills:
        for idx, sk_d in enumerate(cand_skills):
            sk = BimanualSkill.from_dict(sk_d)
            probe = SimProbe(
                skill=sk,
                pred_outcome=out_cat if idx == len(cand_skills) - 1 else "progressed",
                pred_failure=None,
                verdict="commit",
                from_step=idx,
            )
            lines.append(format_sim_probe(probe))

    n_steps, delta_summary = _summarize_net_delta(proto, arms_bef, rec["action_payload"])
    horizon_kind = "multi-stage long chain" if n_steps >= 4 else "checkpointed segment"
    next_focus = ((trans.get("phase_transition") or {}).get("next_focus")) or subtask
    lines.append(
        f"Horizon & delta anchor: emit {n_steps}-step {horizon_kind} ({delta_summary}), "
        f"then verify '{next_focus}' on the next observation."
    )
    return "\n".join(lines)


_COMMAND_KEYS = {"kind", "arm", "to_arm", "target", "pos_cm", "part", "axis", "delta_cm", "left", "right", "steps"}
_LABEL_KEYS = {
    "failure_code",
    "expected_failure_code",
    "failure_reason",
    "intent_achieved",
    "outcome_category",
    "after_state",
    "images_after",
    "physical_facts",
    "stage_goal_met",
    "continuation_success",
    "recovery_result",
    "recovery_success",
    "termination_reason",
    "task_success",
    "transition",
    "feedback",
}


def _public_action(value, *, strict):
    """Select command fields only, even when a producer attached privileged annotations."""
    if isinstance(value, list):
        return [_public_action(item, strict=strict) for item in value]
    if isinstance(value, dict):
        keys = _COMMAND_KEYS if strict else value.keys() - _LABEL_KEYS
        return {key: _public_action(item, strict=strict) for key, item in value.items() if key in keys}
    return value


def compile_world_state_records(
    inputs: list[Path],
    out_dir: Path,
    *,
    tasks: tuple[str, ...] = ("describe", "compare", "predict", "slow_act"),
    cot_style: str = "both",
    val_ratio: float = 0.2,
    position_unit: str = "cm",
    label_profile: str = "legacy",
    blind_gate_policy: Path | None = None,
    formal_release: bool = False,
) -> dict[str, Any]:
    if label_profile not in LABEL_PROFILES:
        raise ValueError(f"Unsupported label_profile {label_profile!r}")
    if cot_style not in {"free", "sim", "both"}:
        raise ValueError(f"Unsupported cot_style: {cot_style!r}")

    records: list[dict[str, Any]] = []
    for p in inputs:
        files = sorted(p.rglob("world_state_records.jsonl")) if p.is_dir() else [p]
        for fpath in files:
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
    if not records:
        raise ValueError(f"No world_state_v1 records found in {inputs}")

    proto = FineARTEeDeltaProtocol(position_unit=position_unit)
    free_sys = proto.render_system(think_mode=ThinkMode.SLOW_FREE)
    sim_sys = proto.render_system(think_mode=ThinkMode.SLOW)

    cfs_by_fork: dict[str, list[dict[str, Any]]] = {}
    for r_item in records:
        if r_item.get("fork_group_id") and r_item.get("branch_type") == "counterfactual":
            cfs_by_fork.setdefault(str(r_item["fork_group_id"]), []).append(r_item)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    train_groups: set[str] = set()
    val_groups: set[str] = set()
    counts: Counter[str] = Counter()
    dropped_pseudo = 0
    gate_train, gate_val = [], []

    for rec in records:
        sid = str(rec["sample_id"])
        group_key = str(rec.get("scene_id") or (f"ep_{rec['episode_index']}" if rec.get("episode_index") is not None else sid))
        is_val = _atomic_split_is_val(group_key, val_ratio)
        target_list = val_rows if is_val else train_rows
        (val_groups if is_val else train_groups).add(group_key)

        bef_imgs = [str(x) for x in (rec.get("images_before") or [])]
        aft_imgs = [str(x) for x in (rec.get("images_after") or [])]
        aft_set = set(aft_imgs) - set(bef_imgs)
        branch_type = str(rec.get("branch_type") or "nominal")
        trans = rec.get("transition") or {}
        labels = {}
        facts = rec.get("physical_facts", trans.get("physical_facts"))
        if label_profile == FACTS_VERSION and facts is not None:
            observed = PhysicalFacts.from_dict(facts)
            labels["physical_facts"] = observed.to_dict()
            stage = rec.get("stage_id") or trans.get("stage_id")
            if stage:
                labels["stage_id"] = stage
            if (
                stage in ("place", "release") and observed.stage_goal_met is False
                and len(observed.objects) == 1 and not trans.get("failure_code")
                and trans.get("outcome_category") not in ("collision_or_knocked", "slipped_or_dropped", "wrong_target")
            ):
                code = placement_failure(next(iter(observed.objects.values())))
                if code:
                    trans = dict(trans, failure_code=code)
            trans = dict(
                trans,
                outcome_category=resolve_outcome(
                    trans.get("failure_code"), stage=stage, measured_outcome=trans.get("outcome_category"), facts=facts
                ),
            )
        prompt_suffix = FACTS_PROMPT if labels else ""
        strict = label_profile == FACTS_VERSION
        failure_label = {} if strict and "failure_code" not in trans else {"failure_code": trans.get("failure_code")}
        meaningful = bool((trans.get("phase_transition") or {}).get("is_meaningful_decision_point", True))
        arms_bef = _coerce_arms(rec.get("arms_before"))
        task_text = str(rec.get("task") or "")

        # 1) DESCRIBE (current observation -> before_state)
        if "describe" in tasks and bef_imgs and branch_type == "nominal":
            desc_q = {
                "task": task_text,
                "arms_cm": {a: arms_bef[a].to_payload_dict("cm") for a in ("left", "right")},
            }
            desc_row = {
                "sample_id": f"{sid}_describe",
                "scene_id": group_key,
                "task_type": "describe",
                "visual_domain": rec.get("visual_domain", "real"),
                "messages": [
                    {"role": "system", "content": DESCRIBE_SYSTEM_PROMPT},
                    {"role": "user", "content": _img_placeholders(bef_imgs) + "\n\n" + json.dumps(desc_q, ensure_ascii=False)},
                    {"role": "assistant", "content": json.dumps(rec["before_state"], ensure_ascii=False, separators=(",", ":"))},
                ],
                "images": bef_imgs,
            }
            assert aft_set.isdisjoint(desc_row["images"]), f"Future frame leaked into DESCRIBE {sid}"
            target_list.append(desc_row)
            counts["describe"] += 1

        # 2) COMPARE (before + action + after -> transition)
        if "compare" in tasks and bef_imgs and aft_imgs:
            cmp_imgs = bef_imgs + aft_imgs
            cmp_q = {
                "task": task_text,
                "executed_action": _public_action(rec.get("action_payload") or rec.get("candidate_skills"), strict=strict),
            }
            cmp_ans = {
                **labels,
                "outcome_category": trans.get("outcome_category", "progressed"),
                **failure_label,
                "intent_achieved": trans.get("intent_achieved", True),
                "after_state": rec["after_state"],
                "phase_transition": trans.get("phase_transition"),
            }
            target_list.append(
                {
                    "sample_id": f"{sid}_compare",
                    "scene_id": group_key,
                    "task_type": "compare",
                    "visual_domain": rec.get("visual_domain", "real"),
                    "messages": [
                        {"role": "system", "content": COMPARE_SYSTEM_PROMPT + prompt_suffix},
                        {"role": "user", "content": _img_placeholders(cmp_imgs) + "\n\n" + json.dumps(cmp_q, ensure_ascii=False)},
                        {"role": "assistant", "content": json.dumps(cmp_ans, ensure_ascii=False, separators=(",", ":"))},
                    ],
                    "images": cmp_imgs,
                }
            )
            counts["compare"] += 1

        # 3) PREDICT (before + candidate action/skills -> outcome & after_state; ZERO after frames!)
        if (
            "predict" in tasks and bef_imgs and (rec.get("candidate_skills") or rec.get("action_payload"))
            and (meaningful or branch_type == "counterfactual")
        ):
            pred_q = {
                "task": task_text,
                "arms_cm": {a: arms_bef[a].to_payload_dict("cm") for a in ("left", "right")},
            }
            if rec.get("candidate_skills"):
                pred_q["candidate_skills"] = _public_action(rec["candidate_skills"], strict=strict)
            else:
                pred_q["candidate_action"] = _public_action(rec["action_payload"], strict=strict)
            pred_ans = {
                **labels,
                "outcome_category": trans.get("outcome_category", "progressed"),
                **failure_label,
                "after_state": rec["after_state"],
            }
            pred_row = {
                "sample_id": f"{sid}_predict",
                "scene_id": group_key,
                "fork_group_id": rec.get("fork_group_id"),
                "branch_type": branch_type,
                "task_type": "predict",
                "visual_domain": rec.get("visual_domain", "real"),
                "messages": [
                    {"role": "system", "content": PREDICT_SYSTEM_PROMPT + prompt_suffix},
                    {"role": "user", "content": _img_placeholders(bef_imgs) + "\n\n" + json.dumps(pred_q, ensure_ascii=False)},
                    {"role": "assistant", "content": json.dumps(pred_ans, ensure_ascii=False, separators=(",", ":"))},
                ],
                "images": bef_imgs,
            }
            assert aft_set.isdisjoint(pred_row["images"]), f"Future frame leaked into PREDICT {sid}"
            if formal_release or blind_gate_policy is not None:
                # Preserve grouping metadata outside the exported chat. The legacy
                # "progressed" default must never supply a missing ground truth.
                gate_rows = gate_val if is_val else gate_train
                gate_rows.append({**rec, **pred_row, "transition": trans, "ground_truth": trans})
            target_list.append(pred_row)
            counts["predict"] += 1

        # 4) SLOW ACT (nominal/meaningful ONLY — counterfactual bad actions NEVER enter ACT labels!)
        if "slow_act" in tasks and bef_imgs and rec.get("action_payload"):
            if branch_type == "counterfactual":
                continue
            if not meaningful:
                dropped_pseudo += 1
                continue
            frames = tuple(CameraFrame(camera=f"cam_{i}", path=p) for i, p in enumerate(bef_imgs))
            obs = Observation(
                step_index=0,
                frames=frames,
                arms=arms_bef,
                control={"source_fps": 30, "step_ticks": [2, 2, 2]},
            )
            spec = TaskSpec(task_id=sid, instruction=task_text)
            user_txt = proto.render_user(spec, obs, turn=1)
            if user_txt.count("<image>") != len(bef_imgs):
                user_txt = _img_placeholders(bef_imgs) + "\n\n" + user_txt
            act_payload = rec["action_payload"]

            styles_to_emit = ("free", "sim") if cot_style == "both" else (cot_style,)
            sibling_cfs = cfs_by_fork.get(str(rec.get("fork_group_id") or ""), [])
            for st_mode in styles_to_emit:
                use_probes = st_mode == "sim" and bool(rec.get("candidate_skills"))
                think_txt = _build_slow_act_think(
                    rec,
                    proto=proto,
                    arms_bef=arms_bef,
                    sibling_cfs=sibling_cfs,
                    with_sim_probes=use_probes,
                )
                sys_txt = sim_sys if use_probes else free_sys
                ans_txt = render_causal_response(think_txt, act_payload)
                act_row = {
                    "sample_id": f"{sid}_slow_act_{st_mode}",
                    "scene_id": group_key,
                    "task_type": "slow_act",
                    "cot_style": "sim" if use_probes else "free",
                    "visual_domain": rec.get("visual_domain", "real"),
                    "messages": [
                        {"role": "system", "content": sys_txt},
                        {"role": "user", "content": user_txt},
                        {"role": "assistant", "content": ans_txt},
                    ],
                    "images": bef_imgs,
                }
                assert aft_set.isdisjoint(act_row["images"]), f"Future frame leaked into SLOW ACT {sid}"
                assert act_row["messages"][1]["content"].count("<image>") == len(bef_imgs)
                target_list.append(act_row)
                counts[f"slow_act_{act_row['cot_style']}"] += 1

    # Red Line 5 check: zero scene/episode overlap between train and val!
    assert train_groups.isdisjoint(val_groups), "Episode/Scene leakage detected between train and val splits!"

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if formal_release or blind_gate_policy is not None:
        from wmllm.eval.blind_shortcut import BlindShortcutGate

        BlindShortcutGate(blind_gate_policy).check(
            gate_train or gate_val, out_dir, validation=gate_val if gate_train and gate_val else None,
            formal_release=formal_release,
        )
    (out_dir / "train_sft.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + ("\n" if train_rows else ""),
        encoding="utf-8",
    )
    (out_dir / "val_sft.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + ("\n" if val_rows else ""),
        encoding="utf-8",
    )
    audit = {
        "input_records": len(records),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_scenes": len(train_groups),
        "val_scenes": len(val_groups),
        "scene_overlap": 0,
        "dropped_pseudo_decision_points": dropped_pseudo,
        "task_counts": dict(counts),
        "anti_leakage_verified": True,
    }
    (out_dir / "compile_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", type=Path, required=True, help="world_state_records.jsonl file(s) or dirs")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tasks", default="describe,compare,predict,slow_act")
    ap.add_argument("--cot-style", choices=("free", "sim", "both"), default="both")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--position-unit", choices=("cm", "mm"), default="cm")
    ap.add_argument("--formal-release", action="store_true")
    ap.add_argument("--blind-gate-policy", type=Path)
    ap.add_argument("--label-profile", choices=LABEL_PROFILES, default="legacy")
    args = ap.parse_args(argv)

    task_tuple = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    audit = compile_world_state_records(
        args.inputs,
        args.out_dir,
        tasks=task_tuple,
        cot_style=args.cot_style,
        val_ratio=args.val_ratio,
        position_unit=args.position_unit,
        label_profile=args.label_profile,
        formal_release=args.formal_release,
        blind_gate_policy=args.blind_gate_policy,
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
