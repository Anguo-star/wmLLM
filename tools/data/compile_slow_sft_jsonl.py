#!/usr/bin/env python3
"""Compile unified `world_state_v1` records (real Line 2 & headless-sim Line 3) into multi-task Slow SFT JSONL.

Compiles `DESCRIBE`, `COMPARE`, `PREDICT`, and `SLOW ACT` (`--cot-style free|sim|both`)
while strictly enforcing all 5 anti-leakage & split-integrity red lines:
1. Future-frame isolation: `after` frames NEVER enter `DESCRIBE(before)`, `PREDICT`, or `SLOW ACT` inputs.
2. Counterfactual isolation: `branch_type == "counterfactual"` actions NEVER enter `ACT` supervision labels.
3. Pseudo-decision-point cleaning: exclude stationary commands from SLOW ACT using only the proposed action.
4. Task-specific System Prompts: distinct headers for `DESCRIBE`, `COMPARE`, `PREDICT`, and `SLOW ACT`.
5. Atomic Episode / Scene Split: all variants & forks sharing `scene_id` / `episode_index` stay in the same split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from wmllm.dataset.cot.audit.projection import (
    forward_safe_label,
    project_forward,
    public_action,
)
from wmllm.dataset.cot.core.contracts import thaw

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


def _coerce_arms(arms_raw: Any) -> dict[str, ArmState]:
    if not isinstance(arms_raw, dict) or set(arms_raw) != {"left", "right"}:
        raise ValueError("FineART requires measured left and right arms_before")
    out = {}
    for side, arm in arms_raw.items():
        if not isinstance(arm, dict):
            raise TypeError(f"Missing measured arm {side}")
        pos = arm.get("position_mm", arm.get("position_cm"))
        gap = arm.get("carriage_mm")
        if (not isinstance(pos, (list, tuple)) or len(pos) != 3 or
                any(type(x) not in (float, int) or not math.isfinite(x) for x in (*pos, gap))):
            raise ValueError(f"Missing or invalid measured position or carriage_mm for {side}")
        scale = 1 if "position_mm" in arm else 10
        out[side] = ArmState.from_dict({**arm, "position_mm": [v * scale for v in pos]})
    return out


def _atomic_split_is_val(group_key: str, val_ratio: float) -> bool:
    if val_ratio <= 0.0:
        return False
    if val_ratio >= 1.0:
        return True
    digest = hashlib.sha256(group_key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / float(2**32)
    return bucket < val_ratio


def _command_projection(
    proto: FineARTEeDeltaProtocol,
    arms_bef: dict[str, ArmState],
    act_payload: dict[str, Any],
) -> tuple[int, str, BimanualSkill | None]:
    """Project public commands from the measured start, without observing execution."""
    raw_json = json.dumps(act_payload, ensure_ascii=False, separators=(",", ":"))
    batch = proto.parse_response(raw_json, think_mode=ThinkMode.FAST)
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
    skills = {}
    for side in active_sides:
        dx = (curr[side].position_mm[0] - arms_bef[side].position_mm[0]) / 10.0
        dy = (curr[side].position_mm[1] - arms_bef[side].position_mm[1]) / 10.0
        dz = (curr[side].position_mm[2] - arms_bef[side].position_mm[2]) / 10.0
        dg = curr[side].carriage_mm - arms_bef[side].carriage_mm
        parts.append(f"{side}_arm net delta=({dx:+.1f}, {dy:+.1f}, {dz:+.1f}) cm, grip={dg:+.2f} mm")
        # Grasp/place use an absolute target. Articulate uses start + delta.
        kind = "grasp" if dg < 0 else "place" if dg > 0 else "articulate"
        anchor = curr[side] if dg else arms_bef[side]
        skills[side] = BimanualSkill(
            kind=kind, arm=side, pos_cm=tuple(v / 10 for v in anchor.position_mm),
            delta_cm=(dx, dy, dz),
        )
    skill = (BimanualSkill(kind="simultaneous", **skills)
             if len(skills) == 2 else next(iter(skills.values()), None))
    return len(batch.steps), "; ".join(parts), skill


def _build_slow_act_think(
    before: WorldState, steps: int, delta: str, probes: tuple[SimProbe, ...] = (),
) -> str:
    return "\n".join([
        f"Past -> Now: {before.to_prompt_summary()}.",
        *(format_sim_probe(probe) for probe in probes),
        (f"Horizon & delta anchor: emit {steps} steps ({delta}). "
         "Verify the effect at the next observation."),
    ])


def _scene_key(rec: dict[str, Any]) -> str:
    if rec.get("scene_id"):
        return str(rec["scene_id"])
    if rec.get("episode_index") is not None:
        return f"ep_{rec['episode_index']}"
    return str(rec.get("fork_group_id") or rec["sample_id"])


def _sim_rejections(records: list[dict[str, Any]]) -> dict[tuple[str, str], SimProbe]:
    """Keep one failed simulated alternative per scene and planning fork."""
    rejects = {}
    for sibling in records:
        fork = sibling.get("fork_group_id")
        if (not fork or sibling.get("visual_domain") != "sim"
                or sibling.get("branch_type") != "counterfactual"):
            continue
        skills = sibling.get("candidate_skills")
        transition = sibling.get("transition") or {}
        failure = transition.get("failure_code")
        key = (_scene_key(sibling), fork)
        if skills and failure and key not in rejects:
            rejects[key] = SimProbe(
                skill=BimanualSkill.from_dict(public_action(skills[0])),
                pred_outcome=transition.get("outcome_category") or "uncertain",
                pred_failure=failure, verdict="reject", from_step=0,
            )
    return rejects


def compile_world_state_records(
    inputs: list[Path],
    out_dir: Path,
    *,
    tasks: tuple[str, ...] = ("describe", "compare", "predict", "slow_act"),
    cot_style: str = "both",
    val_ratio: float = 0.2,
    position_unit: str = "cm",
    label_profile: str = FACTS_VERSION,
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
    forward = bool({"describe", "slow_act"}.intersection(tasks))
    needs_outcomes = bool({"compare", "predict"}.intersection(tasks))
    styles = ("free", "sim") if cot_style == "both" else (cot_style,)
    # The protocol's SLOW mode is the one that parses inline simulation probes.
    systems = {
        style: proto.render_system(think_mode=ThinkMode.SLOW if style == "sim" else ThinkMode.SLOW_FREE)
        for style in styles
    }
    rejects = _sim_rejections(records) if "slow_act" in tasks and "sim" in styles else {}
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    train_groups: set[str] = set()
    val_groups: set[str] = set()
    counts: Counter[str] = Counter()
    dropped_pseudo = 0
    gate_train, gate_val = [], []

    for rec in records:
        sid = str(rec["sample_id"])
        group_key = _scene_key(rec)
        is_val = _atomic_split_is_val(group_key, val_ratio)
        target_list = val_rows if is_val else train_rows
        (val_groups if is_val else train_groups).add(group_key)

        cut = rec.get("start_frame", rec.get("state_before", {}).get("frame", 0))
        prefix = project_forward(rec, cut, "slow_act" if "slow_act" in tasks else "describe")
        bef_imgs = list(prefix.images)
        aft_imgs = [str(x) for x in (rec.get("images_after") or [])]
        aft_set = set(aft_imgs)
        if aft_set.intersection(bef_imgs) and {"describe", "slow_act", "predict"}.intersection(tasks):
            raise ValueError(f"Ambiguous before/after image alias for {sid}")
        if forward and not forward_safe_label(rec):
            raise ValueError(f"Record {sid!r} has posthoc_2A or unverified pre-state provenance for DESCRIBE/SLOW_ACT")
        branch_type = str(rec.get("branch_type") or "nominal")
        trans = (rec.get("transition") or {}) if needs_outcomes else {}
        labels = {}
        facts = rec.get("physical_facts", trans.get("physical_facts")) if needs_outcomes else None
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
        task_text = prefix.payload["task"]
        arms_bef = _coerce_arms(thaw(prefix.payload["arms"])) if forward or prefix.payload["arms"] else {}

        # 1) DESCRIBE (current observation -> before_state)
        if "describe" in tasks and bef_imgs and branch_type == "nominal":
            desc_q = {
                "task": task_text,
                "arms_cm": {a: arms_bef[a].to_payload_dict("cm") for a in arms_bef},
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
                "executed_action": public_action(rec.get("action_payload") or rec.get("candidate_skills")),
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
        ):
            pred_q = {
                "task": task_text,
                "arms_cm": {a: arms_bef[a].to_payload_dict("cm") for a in arms_bef},
            }
            prediction = project_forward(rec, cut, "predict")
            key = "candidate_skills" if rec.get("candidate_skills") else "candidate_action"
            pred_q[key] = thaw(prediction.payload[key])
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
                    {"role": "system", "content": PREDICT_SYSTEM_PROMPT + (FACTS_PROMPT if strict else "")},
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
        if "slow_act" in tasks and bef_imgs and rec.get("action_payload") and branch_type == "nominal":
            act_payload = public_action(rec["action_payload"])
            act_payload["progress"] = None
            steps, delta, projected = _command_projection(proto, arms_bef, act_payload)
            if projected is None:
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
            assert user_txt.count("<image>") == len(bef_imgs)
            before = WorldState.from_dict(rec["before_state"])
            for style in styles:
                probes = ()
                if style == "sim":
                    reject = rejects.get((group_key, rec.get("fork_group_id")))
                    if reject and rec.get("visual_domain") == "sim":
                        probes = (reject,)
                    skills = rec.get("candidate_skills")
                    skill = BimanualSkill.from_dict(public_action(skills[0])) if skills else projected
                    probes += (SimProbe(
                        skill=skill, pred_outcome="progressed", pred_failure=None, verdict="commit", from_step=0,
                    ),)
                think_txt = _build_slow_act_think(before, steps, delta, probes)
                target_list.append({
                    "sample_id": f"{sid}_slow_act_{style}",
                    "scene_id": group_key,
                    "task_type": "slow_act",
                    "cot_style": style,
                    "visual_domain": rec.get("visual_domain", "real"),
                    "messages": [
                        {"role": "system", "content": systems[style]},
                        {"role": "user", "content": user_txt},
                        {"role": "assistant", "content": render_causal_response(think_txt, act_payload)},
                    ],
                    "images": bef_imgs,
                })
                counts[f"slow_act_{style}"] += 1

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
    ap.add_argument("--label-profile", choices=LABEL_PROFILES, default=FACTS_VERSION)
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
