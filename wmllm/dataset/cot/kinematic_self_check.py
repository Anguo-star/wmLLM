"""L1 zero-image compact kinematic self-check and bounded text-slot local repair.

Generalizes `ljx/cot-data/tools/gpt_self_check.py` and `gpt_repair.py` across all
`configs/data/cot/motion.yaml` embodiments:
1. Extracts 1D zigzag turning-point pivots (`phases`) and 50%-travel onset frames
   (`half_travel`) per active effector axis + gripper without decoding any images (0 image tokens).
2. Evaluates whether a kinematic warning (`z_direction_conflict`, `jaw_direction_conflict`)
   is a harmless multi-phase compression/false alarm (`keep`) or an actual contradiction /
   physical-contact claim requiring visual verification (`review`).
3. Only a validated review can trigger one bounded multimodal repair.
   Unverified findings stay in the audit queue.
"""

from __future__ import annotations

import copy
import itertools
import json
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from wmllm.agent.backends import InvokeRequest, ModelInvoker
from wmllm.agent.backends.invoke import InvalidUsageError
from wmllm.api.types import CameraFrame
from wmllm.dataset.cot.annotate.model_io import (
    prepare_isolated_harness_workdir,
    scoped_causal_invoker,
)
from wmllm.dataset.cot.core.budget import BudgetedInvokerProxy, TokenBudgetTracker
from wmllm.dataset.cot.core.contracts import BudgetExceededError
from wmllm.dataset.cot.ingest.kinematics import extract_prominent_gripper_pivots
from wmllm.dataset.cot.ingest.profiles import guard_droid_prompt
from wmllm.dataset.cot.plan_checkpoint import rotating_invoker
from wmllm.dataset.cot.validation.action_rules import collect_cot_issues
from wmllm.dataset.cot.validation.citations import analyze_frame_citations

ELIGIBLE_COMPACT_KINEMATIC_CODES: frozenset[str] = frozenset(
    {
        "z_direction_conflict",
        "jaw_direction_conflict",
        "major_trajectory_reversal_omitted",
    }
)
_PHYSICAL_INTERACTION_CLAIM_RE = re.compile(
    r"\b(?:contact\w*|touch\w*|pinch\w*|grasp\w*|regrasp\w*|releas\w*|"
    r"load\w*|support\w*|slip\w*|transfer\w*|handoff|hand[- ]?over|catch\w*|carr(?:y|ies|ying)|"
    r"push\w*|pull\w*|press\w*|squeez\w*|clamp\w*|collid\w*|"
    r"uncertain|possibly|appears?)\b",
    re.IGNORECASE,
)
COMPACT_SELF_CHECK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["checks"],
    "properties": {
        "checks": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["action_index", "arm", "decision", "frames", "evidence"],
                "properties": {
                    "action_index": {"type": "integer", "minimum": 0},
                    "arm": {"type": "string", "minLength": 1},
                    "decision": {
                        "type": "string",
                        "enum": ["keep", "review", "unverifiable"],
                    },
                    "frames": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {"type": "integer", "minimum": 0},
                    },
                    "evidence": {"type": "string", "minLength": 4},
                },
            },
        }
    },
}
BOUNDED_REPAIR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["edits"],
    "properties": {
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["slot_index", "replacement"],
                "properties": {
                    "slot_index": {"type": "integer", "minimum": 0},
                    "replacement": {"type": "string", "minLength": 3},
                },
            },
        }
    },
}


def extract_1d_zigzag_pivots(
    values: Sequence[float] | np.ndarray, prominence: float
) -> list[int]:
    """Return local turning-point indices `0 <= k <= len(values)-1` with prominence >= `prominence`."""
    arr = np.asarray(values, dtype=np.float64)
    m = len(arr)
    if m == 0:
        return []
    if (
        arr.ndim != 1
        or not np.isfinite(arr).all()
        or not np.isfinite(prominence)
        or prominence <= 0
    ):
        raise ValueError("Expected finite 1D values and positive prominence")
    return sorted({0, m - 1, *extract_prominent_gripper_pivots(arr, prominence)})


def build_compact_kinematic_evidence(
    record: dict[str, Any],
    issues: Sequence[dict[str, Any]],
    *,
    kin: dict[str, Any],
    embodiment_cfg: dict[str, Any],
    fps: float,
) -> list[dict[str, Any]] | None:
    """Build 0-image turning-point & half-travel evidence if ALL issues on `record` are eligible kinematic warnings.

    Returns `None` when any issue is structural, non-kinematic, non-succeeded, or makes physical-contact claims
    that require visual frames to adjudicate safely.
    """
    if not issues:
        return None
    if record.get("result", {}).get("outcome") != "succeeded":
        return None
    act_name = str(record.get("action", {}).get("name") or "")
    act_desc = str(record.get("action", {}).get("description") or "")
    if re.search(r"\b(?:handoff|hand[- ]?over|transfer)\b", act_name, re.IGNORECASE):
        return None
    if _PHYSICAL_INTERACTION_CLAIM_RE.search(act_desc):
        return None

    arms = list(embodiment_cfg.get("arms") or ["left", "right"])
    targeted_arms: dict[str, set[str]] = {}
    for iss in issues:
        code = str(iss.get("code") or "")
        if code not in ELIGIBLE_COMPACT_KINEMATIC_CODES:
            return None
        detail = str(iss.get("detail") or "")
        m_arm = re.match(r"^\[([A-Za-z0-9_]+)\]", detail)
        if m_arm and m_arm.group(1) not in arms:
            return None
        if m_arm:
            targeted_arms.setdefault(m_arm.group(1), set()).add(code)
        elif len(arms) == 1:
            targeted_arms.setdefault(arms[0], set()).add(code)
        else:
            for a in arms:
                targeted_arms.setdefault(a, set()).add(code)

    start_f = int(record["action"]["start_frame"])
    end_f = int(record["result"]["action_end_frame"])
    if not kin or kin.get("grip") is None:
        return None
    n_total = len(kin["grip"])
    lo, hi = start_f, end_f
    if (
        not 0 <= lo < hi < n_total
        or not kin.get("pos_mm_is_exact_fk")
        or kin.get("pos_mm") is None
    ):
        return None

    thresholds = embodiment_cfg.get("thresholds") or {}
    if (
        not np.isfinite(fps)
        or fps <= 0
        or kin["grip"].shape != (n_total, len(arms))
        or kin["pos_mm"].shape != (n_total, len(arms), 3)
    ):
        return None
    pos_prom = 4.0
    grip_prom = max(1e-4, float(thresholds.get("gripper_event_delta", 0.08)) * 0.35)
    stride = max(1, round(0.20 * float(fps)))

    items: list[dict[str, Any]] = []
    for arm_name, rules in sorted(targeted_arms.items()):
        arm_idx = arms.index(arm_name)
        pos_source = kin["pos_mm"][lo : hi + 1, arm_idx, :]
        grip_source = kin["grip"][lo : hi + 1, arm_idx]
        cols = [
            ("x", pos_source[:, 0], pos_prom),
            ("y", pos_source[:, 1], pos_prom),
            ("z", pos_source[:, 2], pos_prom),
            ("grip", grip_source, grip_prom),
        ]
        selected_rel: set[int] = {0, hi - lo, *range(0, hi - lo + 1, stride)}
        phases: dict[str, list[list[float | int]]] = {}
        half_travel: dict[str, list[list[float | int]]] = {}
        for axis_name, col_arr, prom in cols:
            pivs = extract_1d_zigzag_pivots(col_arr, prom)
            phases[axis_name] = [
                [int(lo + p), round(float(col_arr[p]), 4)] for p in pivs
            ]
            selected_rel.update(pivs)
            ht_list: list[list[float | int]] = []
            for p_a, p_b in itertools.pairwise(pivs):
                delta = float(col_arr[p_b] - col_arr[p_a])
                if abs(delta) < prom:
                    continue
                cross_rel = next(
                    (
                        k
                        for k in range(p_a + 1, p_b + 1)
                        if (float(col_arr[k] - col_arr[p_a]) / delta) >= 0.5
                    ),
                    p_b,
                )
                ht_list.append([int(lo + cross_rel), round(delta, 4)])
                selected_rel.add(cross_rel)
            half_travel[axis_name] = ht_list

        samples = [
            [
                int(lo + r),
                round(float(pos_source[r, 0]), 3),
                round(float(pos_source[r, 1]), 3),
                round(float(pos_source[r, 2]), 3),
                round(float(grip_source[r]), 4),
            ]
            for r in sorted(selected_rel)
        ]
        items.append(
            {
                "action_index": int(record["action_index"]),
                "arm": arm_name,
                "rules": sorted(rules),
                "action_description": act_desc,
                "position_unit": "mm",
                "grip_unit": str(embodiment_cfg.get("aperture_unit") or "raw"),
                "phases": phases,
                "half_travel": half_travel,
                "samples": samples,
            }
        )
    return items


def validate_compact_self_check_reply(
    items: Sequence[dict[str, Any]], answer: Any
) -> str:
    """Validate reply citations strictly against supplied `samples`; returns `'keep'`, `'review'`, or `'invalid'`."""
    if not items or not isinstance(answer, dict) or set(answer) != {"checks"}:
        return "invalid"
    checks = answer["checks"]
    if not isinstance(checks, list) or len(checks) != len(items):
        return "invalid"
    verdict = "keep"
    for item, chk in zip(items, checks, strict=True):
        if not isinstance(chk, dict) or set(chk) != {
            "action_index",
            "arm",
            "decision",
            "frames",
            "evidence",
        }:
            return "invalid"
        valid_frames = {int(row[0]) for row in item["samples"]}
        frames = chk["frames"]
        if not isinstance(chk["evidence"], str):
            return "invalid"
        cited, incomplete = analyze_frame_citations(chk["evidence"])
        if incomplete or not set(cited) <= valid_frames:
            return "invalid"
        if (
            type(chk["action_index"]) is not int
            or chk["action_index"] != item["action_index"]
            or chk["arm"] != item["arm"]
            or chk["decision"] not in ("keep", "review")
            or len(chk["evidence"].strip()) < 4
            or any(
                int(n) not in valid_frames
                for n in re.findall(
                    r"\b(?:frames?|f)[= :#]+(\d+)", chk["evidence"], re.IGNORECASE
                )
            )
            or not isinstance(frames, list)
            or len(frames) != 2
            or any(
                isinstance(t, bool) or not isinstance(t, int) or t not in valid_frames
                for t in frames
            )
            or frames[0] >= frames[1]
        ):
            return "invalid"
        if chk["decision"] == "review":
            verdict = "review"
    return verdict


def run_compact_kinematic_self_check(
    items: Sequence[dict[str, Any]],
    invoker: ModelInvoker,
    *,
    server_max_calls: int = 6,
    budget_tracker: TokenBudgetTracker | None = None,
) -> dict[str, Any]:
    """Run 0-image text-only kinematic triage; escalates only on a valid review."""
    sys_msg = (
        "You verify robot arm kinematic prose against measured turning points (`phases`), "
        "50%-travel onset frames (`half_travel`), and `[frame, x, y, z, grip]` samples. "
        "Automated warnings may be false positives on multi-phase motions. "
        "Return `keep` ONLY if the main directional sequence and jaw timing are supported without contradiction. "
        "Return `review` if there is an actual directional/timing contradiction, missing major reversal, or any need for images. "
        "Use unverifiable if a new issue lies outside the supplied rules or cannot be checked. "
        "Return one check per item in input order. Explain the targeted rules and cite two distinct supplied frame indices."
    )
    if not items:
        raise ValueError("No eligible kinematic items")
    guard_droid_prompt("droid", items)
    invoker = BudgetedInvokerProxy(
        rotating_invoker(invoker, server_max_calls),
        budget_tracker or TokenBudgetTracker(None),
    )
    user_msg = json.dumps(list(items), ensure_ascii=False, separators=(",", ":"))
    res = invoker.invoke(
        InvokeRequest(
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            frames=(),
            effort="low",
            schema=COMPACT_SELF_CHECK_SCHEMA,
            schema_name="compact_kinematic_self_check_v1",
        )
    )
    disposition = validate_compact_self_check_reply(items, res.data)
    return {
        "disposition": disposition,
        "escalate_to_multimodal": disposition == "review",
        "request_id": res.request_id,
        "response": res.data,
        "usage": res.usage.to_dict(),
    }


def extract_editable_prose_slots(
    record: dict[str, Any],
) -> list[tuple[tuple[str | int, ...], str]]:
    """List strictly bounded prose slots eligible for local text repair (never IDs, timestamps, outcomes, or measurements)."""
    slots: list[tuple[tuple[str | int, ...], str]] = []
    act = record.get("action")
    if isinstance(act, dict):
        for k in ("name", "description"):
            if isinstance(act.get(k), str):
                slots.append((("action", k), act[k]))
    res = record.get("result")
    if isinstance(res, dict):
        for k in ("summary", "transition_reasoning"):
            if isinstance(res.get(k), str):
                slots.append((("result", k), res[k]))
        scs = res.get("state_changes")
        if isinstance(scs, list):
            for idx, val in enumerate(scs):
                if isinstance(val, str):
                    slots.append((("result", "state_changes", idx), val))
        mem = res.get("memory_update")
        if isinstance(mem, dict) and isinstance(mem.get("text"), str):
            slots.append((("result", "memory_update", "text"), mem["text"]))
    return slots


def apply_bounded_prose_edits(
    record: dict[str, Any],
    edits: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Apply zero-based `editable_prose_slots` replacements without mutating any structural, ID, or numeric fields."""
    patched = copy.deepcopy(record)
    slots = extract_editable_prose_slots(patched)
    seen_indices: set[int] = set()
    for item in edits:
        if not isinstance(item, dict):
            raise TypeError("Each edit must be an object")
        if set(item) != {"slot_index", "replacement"}:
            raise ValueError("Edits can only replace one text slot")
        idx = item.get("slot_index")
        repl = item.get("replacement")
        if (
            isinstance(idx, bool)
            or not isinstance(idx, int)
            or not (0 <= idx < len(slots))
            or idx in seen_indices
        ):
            raise ValueError(f"Invalid or duplicate editable slot_index={idx!r}")
        if not isinstance(repl, str) or len(repl.strip()) < 3:
            raise ValueError(f"Empty replacement string at slot_index={idx}")
        seen_indices.add(idx)
        path, old_val = slots[idx]
        if len(repl) > max(256, 2 * len(old_val)) or "\n" in repl:
            raise ValueError("Unbounded prose replacement")
        ids = {obj["id"] for obj in record["state_before"]["objects"]}
        for key in ("objects", "supports"):
            ids.update((record.get("object_inventory") or {}).get(key, ()))

        def references(text, ids=ids):
            return [
                word
                for word in re.findall(r"\b[\w-]+\b", text)
                if word in ids or "_" in word
            ]

        if references(old_val) != references(repl):
            raise ValueError("Object identifiers may not change")
        if repl.strip() == old_val.strip():
            continue
        cursor: Any = patched
        for key in path[:-1]:
            cursor = cursor[key]
        cursor[path[-1]] = repl.strip()
    return patched


def run_bounded_multimodal_slot_repair(
    record: dict[str, Any],
    issues: Sequence[dict[str, Any]],
    frames: Sequence[CameraFrame],
    frame_tags: Sequence[str],
    invoker: ModelInvoker,
    *,
    embodiment_cfg: dict[str, Any],
    measured_kinematics: dict[str, Any],
    locked_supports: set[str] | None = None,
    checks: Sequence[dict[str, Any]] = (),
    kinematic_items: Sequence[dict[str, Any]] = (),
    session_ids: list[str] | None = None,
    server_max_calls: int = 6,
    budget_tracker: TokenBudgetTracker | None = None,
) -> dict[str, Any]:
    """Request minimal bounded prose edits against visual + kinematic evidence and apply safely."""
    if not frames or len(frames) != len(frame_tags) or not measured_kinematics:
        raise ValueError("Missing repair evidence or measurements")
    if (checks or kinematic_items) and validate_compact_self_check_reply(
        kinematic_items, {"checks": list(checks)}
    ) != "review":
        raise ValueError("Invalid L1 diagnostic")
    for tag in frame_tags:
        indices = re.findall(r"frame[= :]+(\d+)", tag, re.IGNORECASE)
        if not indices or any(
            not record["action"]["start_frame"]
            <= int(n)
            <= record["result"]["confirmed_frame"]
            for n in indices
        ):
            raise ValueError("Missing or future repair frame")
    invoker = BudgetedInvokerProxy(
        rotating_invoker(invoker, server_max_calls),
        budget_tracker or TokenBudgetTracker(None),
    )
    slots = extract_editable_prose_slots(record)
    payload = {
        "editable_slots": [
            {"slot_index": i, "path": ".".join(map(str, p)), "current": val}
            for i, (p, val) in enumerate(slots)
        ],
        "flagged_issues": list(issues),
        "checks": list(checks),
        "measured_turning_points": list(kinematic_items),
        "action_kinematics": measured_kinematics,
        "start_frame": record.get("action", {}).get("start_frame"),
        "action_end_frame": record.get("result", {}).get("action_end_frame"),
        "confirmed_frame": record.get("result", {}).get("confirmed_frame"),
    }
    sys_msg = (
        "Repair ONLY confirmed factual/kinematic errors in `editable_slots` against the supplied frames and measurements. "
        "Automated flags may be false positives; return empty `edits` if the current prose is accurate. "
        "Address the review checks in the flagged slots only. Preserve all IDs, measurements, outcome and contact facts. "
        "Never include frame numbers, reviewer meta-language, camera names, or raw coordinate arrays in replacements."
    )
    guard_droid_prompt(
        record["source"]["dataset_id"], payload, frame_tags, [f.path for f in frames]
    )
    user_msg = "\n".join(frame_tags) + "\n\n" + json.dumps(payload, ensure_ascii=False)
    res = invoker.invoke(
        InvokeRequest(
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            frames=tuple(frames),
            schema=BOUNDED_REPAIR_SCHEMA,
            schema_name="bounded_cot_slot_repair_v1",
        )
    )
    if session_ids is not None and res.request_id:
        session_ids.append(res.request_id)
    if (
        not isinstance(res.data, dict)
        or set(res.data) != {"edits"}
        or not isinstance(res.data["edits"], list)
    ):
        raise ValueError("Invalid repair reply")
    edits = res.data["edits"]
    patched = apply_bounded_prose_edits(record, edits)
    if not edits or patched == record:
        raise ValueError("No effective edits")
    target_fields = {issue.get("field", "action.description") for issue in issues}
    if any(
        ".".join(map(str, slots[item["slot_index"]][0])) not in target_fields
        for item in edits
    ):
        raise ValueError("Non-targeted edit")
    for (_, old), (_, new) in zip(
        extract_editable_prose_slots(record),
        extract_editable_prose_slots(patched),
        strict=True,
    ):
        if old == new:
            continue
        measure = (
            r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*(?:mm|cm|m|rad|degrees?|°|%|s)\b)?"
        )
        if re.findall(measure, old) != re.findall(
            measure, new
        ) or analyze_frame_citations(old) != analyze_frame_citations(new):
            raise ValueError("Repair cannot change measured values or frame references")
        if checks and _PHYSICAL_INTERACTION_CLAIM_RE.search(new):
            raise ValueError("Repair cannot introduce contact claims")
    old_claims: dict[str, set[str]] = {}
    new_claims: dict[str, set[str]] = {}
    before = collect_cot_issues(
        record,
        embodiment_cfg=embodiment_cfg,
        measured_kinematics=measured_kinematics,
        locked_supports=locked_supports,
        action_claims=old_claims,
    )
    remaining = collect_cot_issues(
        patched,
        embodiment_cfg=embodiment_cfg,
        measured_kinematics=measured_kinematics,
        locked_supports=locked_supports,
        action_claims=new_claims,
    )

    def targeted(issue):
        return any(
            issue.code == item["code"]
            and issue.field == item.get("field", issue.field)
            and issue.detail == item.get("detail", issue.detail)
            for item in issues
        )

    def signature(issue):
        return (issue.code, issue.severity, issue.field, issue.detail)

    allowed = Counter(
        signature(i) for i in before if i.severity == "warning" and not targeted(i)
    )
    actual_targets = [i for i in before if targeted(i)]
    if (
        not actual_targets
        or any(i.severity == "error" for i in remaining)
        or Counter(map(signature, remaining)) - allowed
    ):
        raise ValueError(
            f"Repair failed deterministic validation: {[i.code for i in remaining]}"
        )
    # A predicate deleted or moved to another effector is not a correction.
    # Verify a positive claim for the same arm and preserve non-target motions.
    editable = {}
    arms = list(embodiment_cfg.get("arms") or ["left", "right"])
    for issue in actual_targets:
        if (
            issue.field != "action.description"
            or issue.code not in ELIGIBLE_COMPACT_KINEMATIC_CODES
        ):
            raise ValueError("Unverifiable repair target")
        match = re.match(r"^\[(\w+)\]", issue.detail)
        arm = match.group(1) if match else arms[0] if len(arms) == 1 else None
        if arm not in arms:
            raise ValueError("Ambiguous repair arm")
        if issue.code == "jaw_direction_conflict":
            axis = {"open", "close"}
            delta = measured_kinematics["grip_delta"][arms.index(arm)]
            required = {"open" if delta > 0 else "close"}
        else:
            axis = {"up", "down"}
            if issue.code == "major_trajectory_reversal_omitted":
                required = axis
            else:
                required = axis - old_claims.get(arm, set())
        claims = new_claims.get(arm, set()) & axis
        if (
            not claims
            or not required <= claims
            or claims == (old_claims.get(arm, set()) & axis)
        ):
            raise ValueError("Missing evidence of targeted improvement")
        editable.setdefault(arm, set()).update(axis)
    for arm in arms:
        changed = old_claims.get(arm, set()) ^ new_claims.get(arm, set())
        if changed - editable.get(arm, set()):
            raise ValueError("Changed an unrelated effector or axis")
    return {
        "request_id": res.request_id,
        "patched_record": patched,
        "remaining_issues": remaining,
        "edits_applied": len(edits),
        "edits": edits,
        "usage": res.usage.to_dict(),
    }


def review_kinematic_issues(
    record,
    issues,
    invoker,
    *,
    kin,
    fps,
    embodiment_cfg,
    measured_kinematics,
    locked_supports,
    frames,
    tags,
    budget_tracker,
    prepare_workdir=prepare_isolated_harness_workdir,
):
    """L1 operates on a private candidate. Only a fully rechecked edit can escape."""
    audit = {"status": "ineligible", "l1_cleared": False, "session_ids": []}
    original = (record, issues, audit)
    targets = [
        i.to_dict()
        for i in issues
        if i.code in ELIGIBLE_COMPACT_KINEMATIC_CODES
        and i.field == "action.description"
    ]
    if not targets or any(
        i.severity == "error" and i.to_dict() not in targets for i in issues
    ):
        return original
    items = build_compact_kinematic_evidence(
        record,
        targets,
        kin=kin,
        fps=fps,
        embodiment_cfg=embodiment_cfg,
    )
    if not items:
        return original
    audit["targets"] = targets
    try:
        scope = {
            "prepare_workdir": prepare_workdir,
            "start_frame": record["action"]["start_frame"],
            "action_end_frame": record["result"]["action_end_frame"],
            "hop_visible_until": record["result"]["confirmed_frame"],
        }
        with scoped_causal_invoker(invoker, {}, **scope):
            answer = run_compact_kinematic_self_check(
                items, invoker, budget_tracker=budget_tracker
            )
        if answer["request_id"]:
            audit["session_ids"].append(answer["request_id"])
        verdict = validate_compact_self_check_reply(items, answer["response"])
        audit["status"] = verdict
        if verdict == "invalid":
            return original
        checks = answer["response"]["checks"]
        audit["checks"] = checks
        if verdict == "keep":
            audit["l1_cleared"] = len(targets) == len(issues) and all(
                i.severity == "warning" for i in issues
            )
            return original
        review_arms = {c["arm"] for c in checks if c["decision"] == "review"}
        flagged = [
            i
            for i in targets
            if any(i["detail"].startswith(f"[{a}]") for a in review_arms)
            or not i["detail"].startswith("[")
        ]
        visible = {}
        for frame, tag in zip(frames, tags, strict=True):
            match = re.search(r"frame[= :]+(\d+)", tag, re.IGNORECASE)
            if (
                not match
                or not scope["start_frame"]
                <= int(match[1])
                <= scope["hop_visible_until"]
            ):
                raise ValueError("Missing or future repair frame")
            visible.setdefault(int(match[1]), []).append(frame)
        with scoped_causal_invoker(invoker, visible, **scope):
            response = run_bounded_multimodal_slot_repair(
                record,
                flagged,
                frames,
                tags,
                invoker,
                embodiment_cfg=embodiment_cfg,
                measured_kinematics=measured_kinematics,
                locked_supports=locked_supports,
                checks=checks,
                kinematic_items=items,
                budget_tracker=budget_tracker,
                session_ids=audit["session_ids"],
            )
        candidate = response["patched_record"]
        remaining = response["remaining_issues"]
        audit.update(status="repaired", edits=response["edits"])
        return candidate, remaining, audit
    except (BudgetExceededError, InvalidUsageError):
        raise
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        if budget_tracker.stopped:
            raise BudgetExceededError(budget_tracker.stop_reason) from exc
        audit.update(status="rolled_back", reason=str(exc))
        return original
