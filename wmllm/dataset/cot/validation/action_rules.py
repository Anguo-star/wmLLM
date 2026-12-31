"""Collect deterministic structural, physical and causal issues for one action."""

from __future__ import annotations

import math
import re
from typing import Any

from wmllm.dataset.cot.core.codec import (
    contains_nonfinite_number,
    contains_unpaired_surrogate,
)
from wmllm.dataset.cot.core.contracts import (
    CotIssue,
    classify_fineart_aperture_grade,
    classify_fineart_opening_state,
)
from wmllm.dataset.cot.records import public
from wmllm.dataset.cot.validation.causality import (
    ACTION_OUTCOME_SPOILER_RE,
    CAMERA_NARRATION_RE,
    MULTI_FRAME_KEY_RE,
    SINGLE_FRAME_KEY_RE,
    STATE_BEFORE_SPOILER_RE,
    as_list_or_empty,
    is_spatial_coord_frame_id_field,
    iter_text_leaves_with_local_cutoff,
    prose_with_deunderscored_tokens,
    resolve_dict_local_frame_cutoff,
    structural_token_text_for_causal_scan,
    valid_evidence_item,
)
from wmllm.dataset.cot.validation.citations import (
    analyze_frame_citations_with_spans,
    has_non_frame_raw_coord_array,
)
from wmllm.dataset.cot.validation.jaw_grammar import (
    BOTH_ARMS_SUBJECT_RE,
    LEFT_ARM_SUBJECT_RE,
    RIGHT_ARM_SUBJECT_RE,
    WORD_TOKEN_RE,
    Z_DOWN_TEXT_RE,
    Z_UP_TEXT_RE,
    find_valid_jaw_close_matches,
    find_valid_jaw_open_matches,
    mask_nominal_jaw_objects,
    split_into_arm_clauses,
    strip_negated_jaw_claims,
    vertical_motion_text,
)

_MM_MEASUREMENT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mm|millimet(?:er|re)s?)\b|毫米", re.IGNORECASE
)
_OPAQUE_OBJ_ID_RE = re.compile(
    r"^(?:obj|object|item|thing|target|piece|part|prop|entity|unknown)(?:[_-]?\d+|[_-]?[a-z])?$",
    re.IGNORECASE,
)
_STRUCTURAL_OBJ_IDS: frozenset[str] = frozenset(
    {
        "table",
        "desk",
        "workspace",
        "counter",
        "countertop",
        "floor",
        "background",
        "robot",
        "arm",
        "left_arm",
        "right_arm",
        "gripper",
        "left_gripper",
        "right_gripper",
        "base",
    }
)
_TRANSIENT_ID_TOKENS: tuple[str, ...] = (
    "_in_hand",
    "_in_gripper",
    "_held",
    "_grasped",
    "_picked",
    "_lifted",
    "_dropped",
    "_moved",
    "grasped_",
    "picked_",
    "held_",
    "lifted_",
)
GRAMMAR_CORRUPTION_RE = re.compile(
    r"\b(?:the|a|an|its|this|that|to|of|in|on|at|for|with|from|toward|into|onto)\s+"
    r"(?:adjusts|rises|descends|lowers|lifts|holds|shifts)\b",
    re.IGNORECASE,
)
_SUBJECTLESS_GRIPPER_MEMORY_RE = re.compile(
    r"^\s*(?:the\s+)?(?:(?:left|right)\s+)?(?:gripper|jaw|arm)\s+(?:is\s+)?(?:open|closed|opened|closes|opens|moved|stationary)\.?\s*$",
    re.IGNORECASE,
)


def _meaningful_token_count(text: str) -> int:
    tokens = WORD_TOKEN_RE.findall(text)
    cjk = sum(1 for t in tokens if "\u4e00" <= t <= "\u9fff")
    latin = len(tokens) - cjk
    return latin + (cjk // 2)


def _token_jaccard(a: str, b: str) -> float:
    sa = {
        t.lower()
        for t in WORD_TOKEN_RE.findall(a)
        if len(t) > 1 or "\u4e00" <= t <= "\u9fff"
    }
    sb = {
        t.lower()
        for t in WORD_TOKEN_RE.findall(b)
        if len(t) > 1 or "\u4e00" <= t <= "\u9fff"
    }
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def validate_object_id(obj_id: str) -> str | None:
    """Return an error detail if `obj_id` violates `ljx` object-naming hygiene, else None."""
    if not isinstance(obj_id, str) or not obj_id.strip():
        return "empty object ID"
    cleaned = obj_id.strip()
    lower = cleaned.lower()
    if lower.startswith("remaining_") and len(lower) > len("remaining_") + 1:
        return None
    if _OPAQUE_OBJ_ID_RE.fullmatch(lower):
        return f"opaque placeholder object ID {cleaned!r}"
    if lower in _STRUCTURAL_OBJ_IDS:
        return f"structural workspace/robot token {cleaned!r} used as movable object ID"
    if any(tok in lower for tok in _TRANSIENT_ID_TOKENS):
        return f"transient holding/motion state baked into object ID {cleaned!r}"
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,48}", lower):
        return f"non-canonical object ID format {cleaned!r}"
    return None


def arm_kinematic_scalar(
    raw_val: Any,
    expected_arms: tuple[str, ...],
    arm_name: str | None,
) -> float | None:
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        return float(raw_val)
    if isinstance(raw_val, (list, tuple)) and raw_val:
        if arm_name in expected_arms:
            idx = expected_arms.index(arm_name)
            if idx < len(raw_val) and raw_val[idx] is not None:
                return float(raw_val[idx])
        non_null = [float(x) for x in raw_val if x is not None]
        if non_null:
            return float(max(non_null, key=abs))
    return None


def fold_z_legs(trajectory: dict[str, Any]) -> list[tuple[int, int, float]]:
    """Merge contiguous co-directional Cartesian legs, retaining temporal order."""
    if trajectory.get("active") is not True or trajectory.get("unit") != "cartesian_mm":
        return []
    folds: list[tuple[int, int, float]] = []
    for leg in trajectory.get("legs", ()):
        a, b = leg.get("from_frame"), leg.get("to_frame")
        xyz = leg.get("dxyz_mm")
        if (
            type(a) is not int
            or type(b) is not int
            or a >= b
            or (folds and folds[-1][1] != a)
            or not xyz
            or len(xyz) != 3
        ):
            return []
        dz = xyz[2]
        if type(dz) not in (int, float) or not math.isfinite(dz):
            return []
        if folds and folds[-1][2] * dz >= 0:
            a, _, prev = folds.pop()
            dz += prev
        folds.append((a, b, dz))
    return folds


def collect_cot_issues(
    record: dict[str, Any],
    *,
    embodiment_cfg: dict[str, Any],
    include_rationale: bool = False,
    locked_supports: set[str] | None = None,
    measured_kinematics: dict[str, Any] | None = None,
    object_inventory_cutoff: int | None = None,
    action_claims: dict[str, set[str]] | None = None,
) -> list[CotIssue]:
    """Run deterministic `ljx` v1.3 causal, physical-state, and anti-template validation on one Action CoT record."""
    issues: list[CotIssue] = []
    if contains_unpaired_surrogate(record):
        issues.append(
            CotIssue(
                "invalid_utf8_surrogate",
                "error",
                "root",
                "record contains unpaired UTF-16 surrogate code point",
            )
        )
    if contains_nonfinite_number(record):
        issues.append(
            CotIssue(
                "nonfinite_numeric_value",
                "error",
                "root",
                "record contains non-finite float (NaN or Infinity)",
            )
        )
    expected_arms = tuple(embodiment_cfg.get("arms") or ("left", "right"))
    calibrated = bool(embodiment_cfg.get("calibrated_aperture", False))

    state_before = record.get("state_before")
    action = record.get("action")
    result = record.get("result")
    if (
        not isinstance(state_before, dict)
        or not isinstance(action, dict)
        or not isinstance(result, dict)
    ):
        return [
            CotIssue(
                "missing_core_sections",
                "error",
                "root",
                "record requires object sections state_before, action, and result",
            )
        ]

    start_f = action.get("start_frame")
    sb_f = state_before.get("frame")
    end_f = result.get("action_end_frame")
    conf_f = result.get("confirmed_frame")
    if (
        any(
            isinstance(v, bool) or not isinstance(v, int)
            for v in (start_f, sb_f, end_f, conf_f)
        )
        or sb_f != start_f
        or start_f < 0
        or end_f <= start_f
        or conf_f < end_f
    ):
        issues.append(
            CotIssue(
                "time_order_invalid",
                "error",
                "action/result",
                f"invalid frame order state_before={sb_f}, start={start_f}, end={end_f}, confirmed={conf_f}",
            )
        )
        return issues

    is_wmllm_schema = str(record.get("schema_version") or "").startswith(
        "wmllm_action_cot"
    )
    # 1. Causal `prior_memory` check (`confirmed_frame <= start_frame` and explicit `confirmed` status)
    prior_mem = (
        []
        if state_before.get("prior_memory") is None
        else state_before.get("prior_memory")
    )
    if not isinstance(prior_mem, list):
        issues.append(
            CotIssue(
                "invalid_prior_memory",
                "error",
                "state_before.prior_memory",
                "must be a list",
            )
        )
    else:
        for idx, mem in enumerate(prior_mem):
            if not isinstance(mem, dict):
                issues.append(
                    CotIssue(
                        "invalid_prior_memory",
                        "error",
                        f"state_before.prior_memory[{idx}]",
                        "must be dict",
                    )
                )
                continue
            mc = mem.get("confirmed_frame")
            if isinstance(mc, bool) or not isinstance(mc, int) or mc > start_f:
                issues.append(
                    CotIssue(
                        "future_prior_memory",
                        "error",
                        f"state_before.prior_memory[{idx}]",
                        f"prior_memory confirmed_frame={mc} > start_frame={start_f}",
                    )
                )
            if ("memory_status" in mem and mem.get("memory_status") != "confirmed") or (
                is_wmllm_schema and mem.get("memory_status") != "confirmed"
            ):
                issues.append(
                    CotIssue(
                        "uncertain_prior_memory_leaked",
                        "error",
                        f"state_before.prior_memory[{idx}]",
                        "non-confirmed memory entries must not be compiled into prior_memory",
                    )
                )

    # 2. Resolvable causal evidence check
    for sec_name, sec_obj, cutoff, exact in (
        ("state_before.evidence", state_before.get("evidence"), start_f, start_f),
        ("result.evidence", result.get("evidence"), conf_f, conf_f),
    ):
        if not isinstance(sec_obj, list) or not sec_obj:
            issues.append(
                CotIssue(
                    "mistimed_or_missing_evidence",
                    "error",
                    sec_name,
                    "non-empty evidence list required",
                )
            )
        else:
            for idx, ev in enumerate(sec_obj):
                ok, why = valid_evidence_item(ev, max_frame=cutoff, exact_frame=exact)
                if not ok:
                    issues.append(
                        CotIssue(
                            "mistimed_or_missing_evidence",
                            "error",
                            f"{sec_name}[{idx}]",
                            why,
                        )
                    )

    if isinstance(action.get("evidence"), list):
        for idx, ev in enumerate(action["evidence"]):
            ok, why = valid_evidence_item(ev, max_frame=end_f)
            if not ok:
                issues.append(
                    CotIssue(
                        "mistimed_or_missing_evidence",
                        "error",
                        f"action.evidence[{idx}]",
                        why,
                    )
                )

    # 3. `v1.3` post-hoc rationale omission rule
    if not include_rationale and (action.get("rationale") or record.get("rationale")):
        issues.append(
            CotIssue(
                "unexpected_rationale_field",
                "error",
                "action.rationale",
                "v1.3 global post-hoc records omit rationale to prevent retrospective intent fabrication",
            )
        )

    # 4. Dynamic effectors & ground-truth calibrated vs uncalibrated gripper checks
    meas_grip_start = (
        measured_kinematics.get("grip_start") if measured_kinematics else None
    )
    meas_grip_end = measured_kinematics.get("grip_end") if measured_kinematics else None

    def _check_grippers_section(
        g_map: Any, sec_path: str, meas_vec: Any, *, required_map: bool
    ) -> None:
        if g_map is None and not required_map:
            return
        if not isinstance(g_map, dict):
            issues.append(
                CotIssue(
                    "effector_set_mismatch",
                    "error",
                    sec_path,
                    f"expected arms {list(expected_arms)}, got {type(g_map).__name__}",
                )
            )
            return
        if tuple(sorted(g_map)) != tuple(sorted(expected_arms)):
            issues.append(
                CotIssue(
                    "effector_set_mismatch",
                    "error",
                    sec_path,
                    f"expected arms {list(expected_arms)}, got {list(g_map)}",
                )
            )
        for arm_id, g_obj in g_map.items():
            if not isinstance(g_obj, dict):
                issues.append(
                    CotIssue(
                        "invalid_gripper_state",
                        "error",
                        f"{sec_path}.{arm_id}",
                        "must be object",
                    )
                )
                continue
            if is_wmllm_schema and required_map:
                if g_obj.get("opening_state") not in (
                    "closed",
                    "partially_open",
                    "open",
                    "uncertain",
                ):
                    issues.append(
                        CotIssue(
                            "invalid_gripper_state",
                            "error",
                            f"{sec_path}.{arm_id}.opening_state",
                            "opening_state must be one of closed, partially_open, open, uncertain",
                        )
                    )
                if "holding" not in g_obj or (
                    g_obj["holding"] is not None
                    and not isinstance(g_obj["holding"], str)
                ):
                    issues.append(
                        CotIssue(
                            "invalid_gripper_state",
                            "error",
                            f"{sec_path}.{arm_id}.holding",
                            "holding is required and must be string or null",
                        )
                    )
                if g_obj.get("contact_state") not in (
                    "no_contact",
                    "part_contact",
                    "stable_grasp",
                    "slipping",
                    "uncertain",
                ):
                    issues.append(
                        CotIssue(
                            "invalid_gripper_state",
                            "error",
                            f"{sec_path}.{arm_id}.contact_state",
                            "contact_state must be one of no_contact, part_contact, stable_grasp, slipping, uncertain",
                        )
                    )
            if calibrated:
                c_mm = g_obj.get("carriage_mm")
                meas_mm: float | None = None
                if (
                    isinstance(meas_vec, (list, tuple))
                    and arm_id in expected_arms
                    and expected_arms.index(arm_id) < len(meas_vec)
                    and meas_vec[expected_arms.index(arm_id)] is not None
                ):
                    meas_mm = float(meas_vec[expected_arms.index(arm_id)])
                if isinstance(c_mm, (int, float)) and not isinstance(c_mm, bool):
                    if meas_mm is not None and abs(float(c_mm) - meas_mm) > 0.5:
                        issues.append(
                            CotIssue(
                                "measured_aperture_mismatch",
                                "warning",
                                f"{sec_path}.{arm_id}.carriage_mm",
                                f"reported carriage_mm={float(c_mm):.2f} differs from measured {meas_mm:.2f} mm",
                            )
                        )
                    ref_mm = meas_mm if meas_mm is not None else float(c_mm)
                    expected_grade = classify_fineart_aperture_grade(ref_mm)
                    if (
                        g_obj.get("aperture_grade")
                        and g_obj["aperture_grade"] != expected_grade
                    ):
                        issues.append(
                            CotIssue(
                                "aperture_grade_mismatch",
                                "warning",
                                f"{sec_path}.{arm_id}.aperture_grade",
                                f"grade {g_obj['aperture_grade']!r} != measured {expected_grade!r} ({ref_mm:.2f} mm)",
                            )
                        )
                    raw_open_st = g_obj.get("opening_state")
                    if isinstance(raw_open_st, str) and raw_open_st not in (
                        "",
                        "uncertain",
                    ):
                        expected_open_st = classify_fineart_opening_state(ref_mm)
                        if raw_open_st != expected_open_st:
                            issues.append(
                                CotIssue(
                                    "aperture_grade_mismatch",
                                    "warning",
                                    f"{sec_path}.{arm_id}.opening_state",
                                    f"opening_state {raw_open_st!r} != measured {expected_open_st!r} ({ref_mm:.2f} mm)",
                                )
                            )
                elif meas_mm is not None:
                    issues.append(
                        CotIssue(
                            "measured_aperture_mismatch",
                            "warning",
                            f"{sec_path}.{arm_id}.carriage_mm",
                            f"missing numeric carriage_mm (measured {meas_mm:.2f} mm)",
                        )
                    )
            elif "carriage_mm" in g_obj and g_obj["carriage_mm"] is not None:
                issues.append(
                    CotIssue(
                        "uncalibrated_millimeter_claim",
                        "error",
                        f"{sec_path}.{arm_id}.carriage_mm",
                        "uncalibrated embodiment must not fabricate carriage_mm",
                    )
                )

    grippers_before = state_before.get("grippers")
    _check_grippers_section(
        grippers_before, "state_before.grippers", meas_grip_start, required_map=True
    )
    _check_grippers_section(
        result.get("grippers_after"),
        "result.grippers_after",
        meas_grip_end,
        required_map=False,
    )
    _check_grippers_section(
        result.get("grippers"),
        "result.grippers",
        meas_grip_end,
        required_map=False,
    )

    effectors = action.get("effectors")
    expected_effectors = (*expected_arms, "mobile_base") if embodiment_cfg.get("has_mobile_base") else expected_arms
    if not isinstance(effectors, list) or tuple(
        sorted(e.get("id", "") for e in effectors if isinstance(e, dict))
    ) != tuple(sorted(expected_effectors)):
        issues.append(
            CotIssue(
                "effector_set_mismatch",
                "error",
                "action.effectors",
                f"action.effectors must match {list(expected_effectors)}",
            )
        )

    # 5. Object ID hygiene, `support_alias_drift`, and `gripper_object_holding_conflict`
    objects_before = state_before.get("objects")
    object_states_map = (
        state_before.get("object_states")
        if isinstance(state_before.get("object_states"), dict)
        else None
    )

    def _normalize_support_tier(raw_s: str) -> tuple[str, bool]:
        slug = re.sub(r"[\s-]+", "_", raw_s.strip().lower())
        if not slug or slug in ("none", "null", "uncertain"):
            return "", True
        arm_aliases = {str(a).lower() for a in expected_arms}
        effector_aliases = (
            arm_aliases
            | {f"{a}_gripper" for a in arm_aliases}
            | {f"{a}_hand" for a in arm_aliases}
            | {f"{a}_arm" for a in arm_aliases}
            | {f"{a}_jaws" for a in arm_aliases}
            | {
                "gripper",
                "grippers",
                "both_grippers",
                "both_hands",
                "both_arms",
                "left_and_right",
                "right_and_left",
                "left_and_right_grippers",
                "right_and_left_grippers",
            }
        )
        if slug in effector_aliases:
            return "__effector_hold__", True
        if slug in {
            "table",
            "tabletop",
            "wooden_table",
            "wooden_tabletop",
            "work_table",
            "worktable",
            "workbench",
            "desk",
            "desktop",
            "table_surface",
        }:
            return "__tier_tabletop__", False
        if slug in {"green_platform", "green_perforated_platform"}:
            return "green_platform", False
        if slug in {
            "black_perforated_platform",
            "black_perforated_shelf",
            "raised_perforated_platform",
            "raised_perforated_shelf",
            "raised_black_platform",
            "raised_black_shelf",
            "perforated_platform",
            "perforated_shelf",
        }:
            return "__tier_perforated_platform__", False
        return slug, False

    def _resolve_held_by_arms(hb_val: Any) -> tuple[set[str], bool]:
        if not isinstance(hb_val, str):
            return set(), False
        slug = re.sub(r"[\s-]+", "_", hb_val.strip().lower())
        if not slug or slug in ("none", "null", "empty"):
            return set(), False
        if slug == "uncertain":
            return set(), True
        arm_set = {str(a) for a in expected_arms}
        for a in arm_set:
            a_low = a.lower()
            if slug in (a_low, f"{a_low}_gripper", f"{a_low}_hand", f"{a_low}_arm"):
                return {a}, False
        if len(arm_set) == 2 and slug in {
            "both",
            "both_grippers",
            "both_hands",
            "both_arms",
            "left_and_right",
            "right_and_left",
            "left_right",
            "left_and_right_grippers",
            "right_and_left_grippers",
        }:
            return set(arm_set), False
        return {hb_val}, False

    locked_support_tiers: set[str] | None = None
    if locked_supports is not None:
        locked_support_tiers = set()
        for ls in locked_supports:
            norm_ls, is_eff = _normalize_support_tier(str(ls))
            if norm_ls and not is_eff:
                locked_support_tiers.add(norm_ls)

    held_by_map: dict[str, list[str]] = {}
    uncertain_held_objs: set[str] = set()
    if isinstance(objects_before, list):
        for idx, obj in enumerate(objects_before):
            if not isinstance(obj, dict):
                continue
            oid = str(obj.get("id") or "")
            id_err = validate_object_id(oid)
            if id_err:
                issues.append(
                    CotIssue(
                        "opaque_or_transient_object_id",
                        "error",
                        f"state_before.objects[{idx}].id",
                        id_err,
                    )
                )
            hb = obj.get("held_by")
            supp = obj.get("supported_by")
            hb_arms, hb_is_uncertain = _resolve_held_by_arms(hb)
            if hb_is_uncertain and oid:
                uncertain_held_objs.add(oid)
            if hb_arms - set(expected_arms):
                issues.append(CotIssue("gripper_object_holding_conflict", "error",
                    f"state_before.objects[{idx}].held_by", f"Unknown holding effector {hb!r}"))
            for resolved_arm in hb_arms:
                held_by_map.setdefault(resolved_arm, []).append(oid)
            if hb_arms and (
                isinstance(supp, str)
                and supp in ("table", "desk", "counter")
                and not obj.get("contact_note")
            ):
                issues.append(
                    CotIssue(
                        "gripper_object_holding_conflict",
                        "warning",
                        f"state_before.objects[{idx}]",
                        f"object {oid!r} marked held_by={hb!r} and supported_by={supp!r} without contact_note",
                    )
                )
            if locked_support_tiers and isinstance(supp, str) and supp:
                norm_supp, is_effector_supp = _normalize_support_tier(supp)
                if (
                    norm_supp
                    and not is_effector_supp
                    and norm_supp not in locked_support_tiers
                ):
                    issues.append(
                        CotIssue(
                            "support_alias_drift",
                            "warning",
                            f"state_before.objects[{idx}].supported_by",
                            f"support {supp!r} drifted outside locked episode supports {sorted(locked_supports or ())}",
                        )
                    )
    elif object_states_map is not None:
        for oid in object_states_map:
            id_err = validate_object_id(str(oid))
            if id_err:
                issues.append(
                    CotIssue(
                        "opaque_or_transient_object_id",
                        "error",
                        f"state_before.object_states.{oid}",
                        id_err,
                    )
                )

    if isinstance(grippers_before, dict):
        for arm_id, g_obj in grippers_before.items():
            if not isinstance(g_obj, dict):
                continue
            holding = g_obj.get("holding")
            arm_held_objs = held_by_map.get(arm_id, [])
            if arm_held_objs and holding != "uncertain" and any(oid != holding for oid in arm_held_objs):
                issues.append(
                    CotIssue(
                        "gripper_object_holding_conflict",
                        "error",
                        f"state_before.grippers.{arm_id}.holding",
                        f"gripper {arm_id!r} marked {holding!r} while objects {arm_held_objs} claim held_by={arm_id!r}",
                    )
                )
            elif (
                isinstance(holding, str)
                and holding not in ("", "none", "empty", "uncertain")
                and holding not in arm_held_objs
                and holding not in uncertain_held_objs
            ):
                issues.append(
                    CotIssue(
                        "gripper_object_holding_conflict",
                        "error",
                        f"state_before.grippers.{arm_id}.holding",
                        f"gripper {arm_id!r} claims holding={holding!r} but no object declares held_by={arm_id!r}",
                    )
                )

    # 6. Full recursive prose checks across ALL top-level and nested natural-language fields
    raw_mem = (
        result.get("memory_update")
        if "memory_update" in result
        else record.get("memory_update")
    )
    if isinstance(raw_mem, dict):
        mem_text_val = str(raw_mem.get("text") or "")
    elif isinstance(raw_mem, list):
        mem_text_val = " ".join(str(x) for x in raw_mem if x)
    else:
        mem_text_val = ""

    if is_wmllm_schema:
        if not isinstance(state_before.get("summary"), str):
            issues.append(
                CotIssue(
                    "malformed_state_before",
                    "error",
                    "state_before.summary",
                    "state_before.summary must be a string",
                )
            )
        if not isinstance(state_before.get("objects"), list) or any(
            not isinstance(o, dict) for o in state_before["objects"]
        ):
            issues.append(
                CotIssue(
                    "malformed_state_before",
                    "error",
                    "state_before.objects",
                    "state_before.objects must be a list of objects",
                )
            )
        else:
            for obj_i, obj_d in enumerate(state_before["objects"]):
                for req_obj_k in ("id", "state", "held_by", "supported_by"):
                    if req_obj_k not in obj_d:
                        issues.append(
                            CotIssue(
                                "malformed_state_before",
                                "error",
                                f"state_before.objects[{obj_i}].{req_obj_k}",
                                f"missing required object field {req_obj_k!r}",
                            )
                        )
                if "id" in obj_d and not isinstance(obj_d.get("id"), str):
                    issues.append(
                        CotIssue(
                            "malformed_state_before",
                            "error",
                            f"state_before.objects[{obj_i}].id",
                            "object id must be a string",
                        )
                    )
                if "state" in obj_d and not isinstance(obj_d.get("state"), str):
                    issues.append(
                        CotIssue(
                            "malformed_state_before",
                            "error",
                            f"state_before.objects[{obj_i}].state",
                            "object state must be a string",
                        )
                    )
                for nullable_k in ("held_by", "supported_by", "contact_note"):
                    if (
                        nullable_k in obj_d
                        and obj_d[nullable_k] is not None
                        and not isinstance(obj_d[nullable_k], str)
                    ):
                        issues.append(
                            CotIssue(
                                "malformed_state_before",
                                "error",
                                f"state_before.objects[{obj_i}].{nullable_k}",
                                f"object {nullable_k} must be string or null",
                            )
                        )
        if not isinstance(state_before.get("relations"), list) or any(
            not isinstance(r, str) for r in state_before["relations"]
        ):
            issues.append(
                CotIssue(
                    "malformed_state_before",
                    "error",
                    "state_before.relations",
                    "state_before.relations must be a list of strings",
                )
            )
        for act_req_k in ("name", "phase", "description"):
            if not isinstance(action.get(act_req_k), str):
                issues.append(
                    CotIssue(
                        "malformed_action",
                        "error",
                        f"action.{act_req_k}",
                        f"action.{act_req_k} must be a string",
                    )
                )
        if isinstance(action.get("phase"), str) and action.get("phase") not in (
            "goal_directed_transition",
            "physical_interaction",
        ):
            issues.append(
                CotIssue(
                    "malformed_action",
                    "error",
                    "action.phase",
                    "action.phase must be goal_directed_transition or physical_interaction",
                )
            )
        for res_req_k in ("summary", "outcome", "transition_reasoning"):
            if not isinstance(result.get(res_req_k), str):
                issues.append(
                    CotIssue(
                        "malformed_result",
                        "error",
                        f"result.{res_req_k}",
                        f"result.{res_req_k} must be a string",
                    )
                )
        if isinstance(result.get("outcome"), str) and result.get("outcome") not in (
            "succeeded",
            "failed",
            "partial",
            "uncertain",
        ):
            issues.append(
                CotIssue(
                    "malformed_result",
                    "error",
                    "result.outcome",
                    "result.outcome must be succeeded, failed, partial, or uncertain",
                )
            )
        if not isinstance(result.get("state_changes"), list) or any(
            not isinstance(sc, str) for sc in result["state_changes"]
        ):
            issues.append(
                CotIssue(
                    "malformed_result",
                    "error",
                    "result.state_changes",
                    "result.state_changes must be a list of strings",
                )
            )
        if (
            not isinstance(raw_mem, dict)
            or not isinstance(raw_mem.get("text"), str)
            or raw_mem.get("memory_status") not in ("confirmed", "uncertain")
        ):
            issues.append(
                CotIssue(
                    "malformed_result",
                    "error",
                    "result.memory_update",
                    "result.memory_update must be an object with memory_status in {confirmed, uncertain} and string text",
                )
            )

    sb_summary_val = (
        str(state_before.get("summary") or "")
        if is_wmllm_schema
        else str(
            state_before.get("summary")
            or " ".join(
                str(x) for x in as_list_or_empty(state_before.get("relations"))
            )
            or (
                " ".join(str(v) for v in object_states_map.values())
                if object_states_map
                else ""
            )
        )
    )
    res_summary_val = (
        str(result.get("summary") or "")
        if is_wmllm_schema
        else str(
            result.get("summary")
            or " ".join(
                str(x) for x in as_list_or_empty(result.get("related_object_changes"))
            )
            or " ".join(str(x) for x in as_list_or_empty(result.get("relations")))
        )
    )
    trans_val = str(
        result.get("transition_reasoning") or record.get("transition_reasoning") or ""
    )

    # `(field_name, text, causal_frame_cutoff, is_required, check_min_words)`
    prose_fields: list[tuple[str, str, int, bool, bool]] = [
        ("state_before.summary", sb_summary_val, start_f, True, True),
        ("action.name", str(action.get("name") or ""), start_f, True, False),
        (
            "action.description",
            str(action.get("description") or ""),
            end_f,
            True,
            True,
        ),
        ("result.summary", res_summary_val, conf_f, True, True),
        ("result.transition_reasoning", trans_val, conf_f, True, True),
    ]
    if mem_text_val:
        prose_fields.append(
            ("result.memory_update.text", mem_text_val, conf_f, False, True)
        )
    if include_rationale:
        rat_txt = str(action.get("rationale") or record.get("rationale") or "")
        if rat_txt:
            prose_fields.append(("action.rationale", rat_txt, start_f, False, True))

    # Nested `state_before` text fields (cutoff = `start_f`)
    sb_nested_texts: list[str] = [str(state_before.get("summary") or "")]
    if isinstance(objects_before, list):
        for idx, obj in enumerate(objects_before):
            if isinstance(obj, dict):
                st_txt = str(obj.get("state") or "")
                cn_txt = str(obj.get("contact_note") or "")
                sb_nested_texts.extend([st_txt, cn_txt])
                prose_fields.append(
                    (
                        f"state_before.objects[{idx}].state",
                        st_txt,
                        start_f,
                        True,
                        False,
                    )
                )
                if cn_txt:
                    prose_fields.append(
                        (
                            f"state_before.objects[{idx}].contact_note",
                            cn_txt,
                            start_f,
                            False,
                            False,
                        )
                    )
    if object_states_map is not None:
        for oid, odesc in object_states_map.items():
            oid_causal = structural_token_text_for_causal_scan(str(oid))
            if oid_causal is not None:
                sb_nested_texts.append(oid_causal)
                prose_fields.append(
                    (
                        f"state_before.object_states.{oid}.__key__",
                        oid_causal,
                        start_f,
                        False,
                        False,
                    )
                )
            otxt = str(odesc or "")
            sb_nested_texts.append(otxt)
            prose_fields.append(
                (
                    f"state_before.object_states.{oid}",
                    otxt,
                    start_f,
                    True,
                    False,
                )
            )
    for idx, r_item in enumerate(as_list_or_empty(state_before.get("relations"))):
        rtxt = str(r_item or "")
        sb_nested_texts.append(rtxt)
        if rtxt:
            prose_fields.append(
                (
                    f"state_before.relations[{idx}]",
                    rtxt,
                    start_f,
                    False,
                    False,
                )
            )
    if isinstance(grippers_before, dict):
        for arm_id, g_obj in grippers_before.items():
            if isinstance(g_obj, dict):
                for g_txt_key in ("contact_note", "description"):
                    if g_obj.get(g_txt_key):
                        gtxt = str(g_obj[g_txt_key])
                        sb_nested_texts.append(gtxt)
                        prose_fields.append(
                            (
                                f"state_before.grippers.{arm_id}.{g_txt_key}",
                                gtxt,
                                start_f,
                                False,
                                False,
                            )
                        )
    # `state_before.prior_memory[*].*` (both `.text` and `.memory[*]`) is scanned uniformly below using `min(start_f, confirmed_frame)`!

    # Nested `action` per-arm motion fields (cutoff = `end_f`)
    action_motion_map = (
        action.get("motion") if isinstance(action.get("motion"), dict) else None
    )
    if action_motion_map is not None:
        for arm_id, m_txt in action_motion_map.items():
            if m_txt:
                prose_fields.append(
                    (f"action.motion.{arm_id}", str(m_txt), end_f, False, False)
                )
    if isinstance(effectors, list):
        for idx, eff in enumerate(effectors):
            if isinstance(eff, dict) and eff.get("motion"):
                prose_fields.append(
                    (
                        f"action.effectors[{idx}].motion",
                        str(eff["motion"]),
                        end_f,
                        False,
                        False,
                    )
                )

    # Nested `result` text fields (cutoff = `conf_f`)
    for list_key in ("state_changes", "related_object_changes", "relations"):
        for idx, c_item in enumerate(as_list_or_empty(result.get(list_key))):
            ctxt = str(c_item or "")
            if ctxt:
                prose_fields.append(
                    (f"result.{list_key}[{idx}]", ctxt, conf_f, False, False)
                )
    if result.get("scene_description"):
        prose_fields.append(
            (
                "result.scene_description",
                str(result["scene_description"]),
                conf_f,
                False,
                False,
            )
        )
    res_obj_states = (
        result.get("object_states")
        if isinstance(result.get("object_states"), dict)
        else None
    )
    if res_obj_states is not None:
        for oid, odesc in res_obj_states.items():
            id_err = validate_object_id(str(oid))
            if id_err:
                issues.append(
                    CotIssue(
                        "opaque_or_transient_object_id",
                        "error",
                        f"result.object_states.{oid}",
                        id_err,
                    )
                )
            oid_res_causal = structural_token_text_for_causal_scan(str(oid))
            if oid_res_causal is not None:
                prose_fields.append(
                    (
                        f"result.object_states.{oid}.__key__",
                        oid_res_causal,
                        conf_f,
                        False,
                        False,
                    )
                )
            prose_fields.append(
                (
                    f"result.object_states.{oid}",
                    str(odesc or ""),
                    conf_f,
                    True,
                    False,
                )
            )
    if isinstance(result.get("objects"), list):
        for idx, obj in enumerate(result["objects"]):
            if isinstance(obj, dict):
                if obj.get("state"):
                    prose_fields.append(
                        (
                            f"result.objects[{idx}].state",
                            str(obj["state"]),
                            conf_f,
                            False,
                            False,
                        )
                    )
                if obj.get("contact_note"):
                    prose_fields.append(
                        (
                            f"result.objects[{idx}].contact_note",
                            str(obj["contact_note"]),
                            conf_f,
                            False,
                            False,
                        )
                    )
    for res_g_key in ("grippers_after", "grippers"):
        g_after_map = result.get(res_g_key)
        if isinstance(g_after_map, dict):
            for arm_id, g_obj in g_after_map.items():
                if isinstance(g_obj, dict):
                    for g_txt_key in ("contact_note", "description"):
                        if g_obj.get(g_txt_key):
                            prose_fields.append(
                                (
                                    f"result.{res_g_key}.{arm_id}.{g_txt_key}",
                                    str(g_obj[g_txt_key]),
                                    conf_f,
                                    False,
                                    False,
                                )
                            )

    is_legacy_fineart_schema = str(record.get("schema_version") or "").startswith(
        "fineart_action_cot"
    )

    # Catch-all recursive scan across ALL nested strings in `state_before`, `action`, `result`, and root `pending_actions` / `window_handoff`, tightening pre-registered business field cutoffs whenever a subtree establishes a stricter local ceiling!
    prose_idx_by_path: dict[str, int] = {
        p_entry[0]: idx_p for idx_p, p_entry in enumerate(prose_fields)
    }

    def _merge_or_append_prose_leaf(
        leaf_path: str, leaf_txt: str, leaf_cutoff: int, *, add_to_sb: bool = False
    ) -> None:
        if not leaf_txt.strip():
            return
        if add_to_sb:
            sb_nested_texts.append(leaf_txt)
        ex_idx = prose_idx_by_path.get(leaf_path)
        if ex_idx is not None:
            p_name, p_txt, p_cut, p_req, p_min_w = prose_fields[ex_idx]
            prose_fields[ex_idx] = (
                p_name,
                p_txt,
                min(p_cut, leaf_cutoff),
                p_req,
                p_min_w,
            )
            return
        prose_idx_by_path[leaf_path] = len(prose_fields)
        prose_fields.append((leaf_path, leaf_txt, leaf_cutoff, False, False))

    for leaf_path, leaf_txt, leaf_cutoff in iter_text_leaves_with_local_cutoff(
        state_before,
        "state_before",
        start_f,
        skip_top_evidence_prefix=None,
        skip_structural_tokens=True,
        is_legacy_fineart_schema=is_legacy_fineart_schema,
    ):
        _merge_or_append_prose_leaf(leaf_path, leaf_txt, leaf_cutoff, add_to_sb=True)

    for leaf_path, leaf_txt, leaf_cutoff in iter_text_leaves_with_local_cutoff(
        action,
        "action",
        end_f,
        skip_top_evidence_prefix=None,
        skip_structural_tokens=True,
        is_legacy_fineart_schema=is_legacy_fineart_schema,
    ):
        act_cutoff = (
            min(start_f, leaf_cutoff)
            if leaf_path in ("action.name", "action.rationale")
            or leaf_path.startswith("action.pending_actions")
            else leaf_cutoff
        )
        _merge_or_append_prose_leaf(leaf_path, leaf_txt, act_cutoff)

    for leaf_path, leaf_txt, leaf_cutoff in iter_text_leaves_with_local_cutoff(
        result,
        "result",
        conf_f,
        skip_top_evidence_prefix=None,
        skip_structural_tokens=True,
        is_legacy_fineart_schema=is_legacy_fineart_schema,
    ):
        _merge_or_append_prose_leaf(leaf_path, leaf_txt, leaf_cutoff)

    if record.get("pending_actions") is not None:
        for leaf_path, leaf_txt, leaf_cut in iter_text_leaves_with_local_cutoff(
            record["pending_actions"],
            "pending_actions",
            start_f,
            skip_top_evidence_prefix=None,
            skip_structural_tokens=True,
            is_legacy_fineart_schema=is_legacy_fineart_schema,
        ):
            _merge_or_append_prose_leaf(leaf_path, leaf_txt, leaf_cut, add_to_sb=True)

    def _check_structural_frame_fields(
        node: Any, path_prefix: str, cur_cutoff: int
    ) -> None:
        if isinstance(node, dict):
            is_legacy_awaiting_pending = (
                is_legacy_fineart_schema
                and path_prefix.startswith(
                    (
                        "state_before.pending_actions[",
                        "pending_actions[",
                        "action.pending_actions[",
                    )
                )
                and node.get("status_at_start")
                in ("awaiting_confirmation", "in_progress")
            )
            local_cut = resolve_dict_local_frame_cutoff(
                node,
                cur_cutoff,
                prefix=path_prefix,
                skip_legacy_pending_end=is_legacy_awaiting_pending,
            )
            for k, v in node.items():
                k_str = str(k)
                if is_legacy_awaiting_pending and k_str in (
                    "confirmed_frame",
                    "end_frame",
                    "action_end_frame",
                ):
                    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                        issues.append(
                            CotIssue(
                                "future_frame_citation",
                                "error",
                                f"{path_prefix}.{k_str}",
                                f"invalid structural frame field {v!r}",
                            )
                        )
                    continue
                child_p = f"{path_prefix}.{k_str}" if path_prefix else k_str
                child_cut = (
                    min(start_f, local_cut)
                    if child_p == "action.pending_actions"
                    else local_cut
                )
                if SINGLE_FRAME_KEY_RE.fullmatch(k_str):
                    if is_spatial_coord_frame_id_field(k_str, v):
                        continue
                    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                        issues.append(
                            CotIssue(
                                "future_frame_citation",
                                "error",
                                child_p,
                                f"invalid structural frame field {v!r}",
                            )
                        )
                    elif int(v) > child_cut:
                        issues.append(
                            CotIssue(
                                "future_frame_citation",
                                "error",
                                child_p,
                                f"structural frame {int(v)} exceeds causal cutoff {child_cut}",
                            )
                        )
                elif MULTI_FRAME_KEY_RE.fullmatch(k_str):
                    if not isinstance(v, (list, tuple)):
                        issues.append(
                            CotIssue(
                                "future_frame_citation",
                                "error",
                                child_p,
                                f"invalid structural frames list {v!r}",
                            )
                        )
                    else:
                        for f_idx, fv in enumerate(v):
                            if (
                                isinstance(fv, bool)
                                or not isinstance(fv, int)
                                or fv < 0
                                or int(fv) > child_cut
                            ):
                                issues.append(
                                    CotIssue(
                                        "future_frame_citation",
                                        "error",
                                        f"{child_p}[{f_idx}]",
                                        f"structural frame {fv!r} exceeds causal cutoff {child_cut}",
                                    )
                                )
                elif isinstance(v, (dict, list, tuple)):
                    _check_structural_frame_fields(v, child_p, child_cut)
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _check_structural_frame_fields(
                    item, f"{path_prefix}[{idx}]", cur_cutoff
                )

    _check_structural_frame_fields(state_before, "state_before", start_f)
    _check_structural_frame_fields(action, "action", end_f)
    _check_structural_frame_fields(result, "result", conf_f)
    if record.get("pending_actions") is not None:
        _check_structural_frame_fields(
            record["pending_actions"], "pending_actions", start_f
        )

    if record.get("window_handoff") is not None:
        _check_structural_frame_fields(
            record["window_handoff"], "window_handoff", conf_f
        )
        for leaf_path, leaf_txt, leaf_cut in iter_text_leaves_with_local_cutoff(
            record["window_handoff"],
            "window_handoff",
            conf_f,
            skip_top_evidence_prefix=None,
            skip_structural_tokens=False,
            is_legacy_fineart_schema=is_legacy_fineart_schema,
        ):
            _merge_or_append_prose_leaf(leaf_path, leaf_txt, leaf_cut, add_to_sb=True)

    if str(record.get("schema_version") or "").startswith("wmllm_action_cot"):
        raw_inv = record.get("object_inventory")
        if not isinstance(raw_inv, dict):
            issues.append(
                CotIssue(
                    "malformed_object_inventory",
                    "error",
                    "object_inventory",
                    f"object_inventory must be an object, got {type(raw_inv).__name__}",
                )
            )
        else:
            for req_inv_k in ("objects", "supports", "ignored_background"):
                inv_arr = raw_inv.get(req_inv_k)
                if not isinstance(inv_arr, list) or any(
                    not isinstance(el, str) for el in inv_arr
                ):
                    issues.append(
                        CotIssue(
                            "malformed_object_inventory",
                            "error",
                            f"object_inventory.{req_inv_k}",
                            f"object_inventory.{req_inv_k} must be a list of strings",
                        )
                    )

    if record.get("object_inventory") is not None:
        inv_cut = (
            int(object_inventory_cutoff)
            if object_inventory_cutoff is not None
            else conf_f
        )
        _check_structural_frame_fields(
            record["object_inventory"], "object_inventory", inv_cut
        )
        for leaf_path, leaf_txt, leaf_cut in iter_text_leaves_with_local_cutoff(
            record["object_inventory"],
            "object_inventory",
            inv_cut,
            skip_top_evidence_prefix=None,
            skip_structural_tokens=False,
            is_legacy_fineart_schema=is_legacy_fineart_schema,
        ):
            _merge_or_append_prose_leaf(
                leaf_path,
                leaf_txt,
                leaf_cut,
                add_to_sb=(object_inventory_cutoff is not None),
            )

    for fname, txt, cutoff, is_req, check_min_w in prose_fields:
        if not txt.strip():
            if is_req:
                issues.append(
                    CotIssue(
                        "empty_required_prose",
                        "error",
                        fname,
                        "field must be non-empty",
                    )
                )
            continue
        try:
            public(txt)
        except ValueError:
            issues.append(
                CotIssue(
                    "non_public_tags_in_prose",
                    "error",
                    fname,
                    "hidden <think>/<image> tag leaked",
                )
            )
        if check_min_w and _meaningful_token_count(txt) < 3:
            issues.append(
                CotIssue(
                    "degenerate_short_phrase",
                    "error",
                    fname,
                    f"fewer than 3 meaningful words: {txt!r}",
                )
            )
        cited_list, has_incomplete_frames, frame_container_spans = (
            analyze_frame_citations_with_spans(txt)
        )
        for cited in cited_list:
            if cited > cutoff:
                issues.append(
                    CotIssue(
                        "future_frame_citation",
                        "error",
                        fname,
                        f"cited frame {cited} exceeds causal cutoff {cutoff}",
                    )
                )
        if has_incomplete_frames:
            issues.append(
                CotIssue(
                    "future_frame_citation",
                    "error",
                    fname,
                    "explicit multi-frame range or list has unresolved endpoint(s)",
                )
            )
        if CAMERA_NARRATION_RE.search(prose_with_deunderscored_tokens(txt)):
            issues.append(
                CotIssue(
                    "camera_narration",
                    "error",
                    fname,
                    "narrates camera names instead of workspace physics",
                )
            )
        if has_non_frame_raw_coord_array(txt, frame_container_spans):
            issues.append(
                CotIssue(
                    "raw_coordinate_array",
                    "error",
                    fname,
                    "dumps raw coordinate tuple/array into prose",
                )
            )
        if not calibrated and _MM_MEASUREMENT_RE.search(txt):
            issues.append(
                CotIssue(
                    "uncalibrated_millimeter_claim",
                    "error",
                    fname,
                    "mentions millimeter measurements on an uncalibrated embodiment",
                )
            )

    sb_all_text = " ".join(t for t in sb_nested_texts if t)
    if STATE_BEFORE_SPOILER_RE.search(prose_with_deunderscored_tokens(sb_all_text)):
        issues.append(
            CotIssue(
                "state_before_future_spoiler",
                "error",
                "state_before",
                "state_before leaks future intent, retry, or upcoming action",
            )
        )

    if (
        isinstance(raw_mem, dict)
        and raw_mem.get("memory_status", "confirmed") != "uncertain"
        and mem_text_val
        and STATE_BEFORE_SPOILER_RE.search(
            prose_with_deunderscored_tokens(mem_text_val)
        )
    ):
        issues.append(
            CotIssue(
                "memory_update_future_spoiler",
                "error",
                "result.memory_update.text",
                "confirmed memory_update leaks future intent, retry, or upcoming action into downstream prior_memory",
            )
        )

    for act_f in ("name", "description"):
        act_txt = str(action.get(act_f) or "")
        if ACTION_OUTCOME_SPOILER_RE.search(prose_with_deunderscored_tokens(act_txt)):
            issues.append(
                CotIssue(
                    "action_outcome_spoiler",
                    "error",
                    f"action.{act_f}",
                    "action name/description leaks attempt failure or post-action outcome",
                )
            )

    # 7. Anti-template cross-field repetition gates
    if isinstance(objects_before, list):
        obj_states_txt = " ".join(
            str(o.get("state") or "") for o in objects_before if isinstance(o, dict)
        )
    elif object_states_map is not None:
        obj_states_txt = " ".join(str(v) for v in object_states_map.values())
    else:
        obj_states_txt = ""
    rel_txt = " ".join(str(r) for r in as_list_or_empty(state_before.get("relations")))
    if obj_states_txt and rel_txt and _token_jaccard(obj_states_txt, rel_txt) >= 0.85:
        issues.append(
            CotIssue(
                "relations_repeats_objects",
                "warning",
                "state_before.relations",
                "relations verbatim-echoes object state descriptions",
            )
        )
    changes_list = as_list_or_empty(
        result.get("state_changes")
        if "state_changes" in result
        else result.get("related_object_changes")
    )
    changes_txt = " ".join(str(c) for c in changes_list)
    if (
        obj_states_txt
        and changes_txt
        and _token_jaccard(obj_states_txt, changes_txt) >= 0.85
    ):
        issues.append(
            CotIssue(
                "changes_copies_static_objects",
                "warning",
                "result.state_changes",
                "state_changes copies static pre-action object descriptions",
            )
        )
    act_desc = str(action.get("description") or "")
    trans_txt = trans_val
    if act_desc and trans_txt and _token_jaccard(act_desc, trans_txt) >= 0.85:
        issues.append(
            CotIssue(
                "transition_copies_motion",
                "warning",
                "result.transition_reasoning",
                "transition_reasoning repeats action.description instead of explaining physical cause -> effect",
            )
        )
    mem_txt = mem_text_val
    if mem_txt and _SUBJECTLESS_GRIPPER_MEMORY_RE.match(mem_txt):
        issues.append(
            CotIssue(
                "memory_copies_subjectless_gripper",
                "warning",
                "result.memory_update.text",
                "memory_update records subjectless gripper posture without object/task state",
            )
        )

    # 8. Kinematic consistency checks (`jaw_direction_conflict` & per-arm full-excursion `z_direction_conflict` with 5 mm tolerance)
    if measured_kinematics:
        grip_delta = measured_kinematics.get("grip_delta")
        grip_thr = float(measured_kinematics.get("gripper_event_delta", 0.06))
        dom_arm = measured_kinematics.get("dominant_arm")
        explicit_attr_arm = measured_kinematics.get("attributed_arm")
        if explicit_attr_arm not in expected_arms:
            pe = action.get("principal_effectors")
            if (
                isinstance(pe, list)
                and len(pe) == 1
                and isinstance(pe[0], str)
                and pe[0] in expected_arms
            ):
                explicit_attr_arm = pe[0]
            else:
                explicit_attr_arm = None

        # Build `(field_name, prose_text, fixed_arm_or_none)` entries covering unified `action.description` AND per-arm `action.motion.<arm>` / `action.effectors[i].motion`
        arm_prose_entries: list[tuple[str, str, str | None]] = [
            ("action.description", act_desc, explicit_attr_arm)
        ]
        if action_motion_map is not None:
            for arm_id, m_txt in action_motion_map.items():
                if arm_id in expected_arms and isinstance(m_txt, str) and m_txt.strip():
                    arm_prose_entries.append(
                        (f"action.motion.{arm_id}", m_txt, str(arm_id))
                    )
        if isinstance(effectors, list):
            for idx, eff in enumerate(effectors):
                if (
                    isinstance(eff, dict)
                    and eff.get("id") in expected_arms
                    and isinstance(eff.get("motion"), str)
                    and eff["motion"].strip()
                ):
                    arm_prose_entries.append(
                        (
                            f"action.effectors[{idx}].motion",
                            str(eff["motion"]),
                            str(eff["id"]),
                        )
                    )

        grip_range = measured_kinematics.get("grip_range")

        def _arm_has_jaw_reversal(arm_label: str, dg_val: float) -> bool:
            low, high, span = (
                arm_kinematic_scalar(measured_kinematics.get(k), expected_arms, arm_label)
                for k in ("grip_min", "grip_max", "grip_range")
            )
            if low is not None and high is not None:
                span = high - low
            tolerance = max(grip_thr * 0.25, 1e-5)
            if span is not None and span >= abs(dg_val) + tolerance:
                return True
            legs = (measured_kinematics.get("trajectory_knots") or {}).get(arm_label, {}).get("legs", [])
            return any(float(leg.get("dgrip", 0)) * (1 if dg_val > 0 else -1) <= -tolerance for leg in legs)

        if isinstance(grip_delta, (list, tuple)) and grip_delta:
            if set(expected_arms) == {"left", "right"} and len(grip_delta) == 2:
                for fld_name, p_txt, fixed_arm in [
                    *arm_prose_entries,
                    ("result.transition_reasoning", trans_txt, explicit_attr_arm),
                ]:
                    if not p_txt.strip():
                        continue
                    j_clauses = split_into_arm_clauses(
                        mask_nominal_jaw_objects(p_txt)
                    )
                    last_j_arm: str | None = fixed_arm
                    field_arm_claims: dict[str, set[str]] = {
                        "left": set(),
                        "right": set(),
                    }
                    for jc in j_clauses:
                        jc_pos = strip_negated_jaw_claims(jc)
                        close_matches = find_valid_jaw_close_matches(jc_pos)
                        open_matches = find_valid_jaw_open_matches(jc_pos)
                        c_close = bool(close_matches)
                        c_open = bool(open_matches)
                        if not (c_close or c_open):
                            if BOTH_ARMS_SUBJECT_RE.search(jc):
                                last_j_arm = None
                            elif LEFT_ARM_SUBJECT_RE.search(
                                jc
                            ) and not RIGHT_ARM_SUBJECT_RE.search(jc):
                                last_j_arm = "left"
                            elif RIGHT_ARM_SUBJECT_RE.search(
                                jc
                            ) and not LEFT_ARM_SUBJECT_RE.search(jc):
                                last_j_arm = "right"
                            continue
                        has_both = bool(BOTH_ARMS_SUBJECT_RE.search(jc))
                        has_l = bool(LEFT_ARM_SUBJECT_RE.search(jc))
                        has_r = bool(RIGHT_ARM_SUBJECT_RE.search(jc))
                        if fixed_arm in expected_arms and not (
                            has_l or has_r or has_both
                        ):
                            j_targets = [fixed_arm]
                        elif has_both or (has_l and has_r):
                            j_targets = ["left", "right"]
                            last_j_arm = None
                        elif has_l:
                            j_targets = ["left"]
                            last_j_arm = "left"
                        elif has_r:
                            j_targets = ["right"]
                            last_j_arm = "right"
                        elif last_j_arm is not None:
                            j_targets = [last_j_arm]
                        else:
                            l_dg = float(grip_delta[expected_arms.index("left")])
                            r_dg = float(grip_delta[expected_arms.index("right")])
                            if abs(l_dg) >= grip_thr and abs(r_dg) < grip_thr:
                                j_targets = ["left"]
                            elif abs(r_dg) >= grip_thr and abs(l_dg) < grip_thr:
                                j_targets = ["right"]
                            elif (
                                abs(l_dg) >= grip_thr
                                and abs(r_dg) >= grip_thr
                                and (l_dg * r_dg) < 0.0
                            ):
                                j_targets = []
                            else:
                                dom_label = (
                                    dom_arm
                                    if dom_arm in expected_arms
                                    else expected_arms[int(abs(r_dg) > abs(l_dg))]
                                )
                                j_targets = [dom_label]
                        if has_l and has_r and c_close and c_open:
                            arm_spans: list[tuple[int, str]] = [
                                *(
                                    (m.start(), "left")
                                    for m in LEFT_ARM_SUBJECT_RE.finditer(jc_pos)
                                ),
                                *(
                                    (m.start(), "right")
                                    for m in RIGHT_ARM_SUBJECT_RE.finditer(jc_pos)
                                ),
                            ]
                            arm_spans.sort(key=lambda pair: pair[0])
                            for dir_tag, dir_matches in (
                                ("close", close_matches),
                                ("open", open_matches),
                            ):
                                for dm in dir_matches:
                                    prior_arms = [
                                        a for pos, a in arm_spans if pos <= dm.start()
                                    ]
                                    chosen_arm = (
                                        prior_arms[-1]
                                        if prior_arms
                                        else (arm_spans[0][1] if arm_spans else None)
                                    )
                                    if chosen_arm in field_arm_claims:
                                        field_arm_claims[chosen_arm].add(dir_tag)
                            last_j_arm = None
                            continue

                        for t_arm in j_targets:
                            if t_arm in field_arm_claims:
                                if c_close:
                                    field_arm_claims[t_arm].add("close")
                                if c_open:
                                    field_arm_claims[t_arm].add("open")

                    for t_arm in ("left", "right"):
                        if t_arm not in expected_arms:
                            continue
                        claims = field_arm_claims[t_arm]
                        if action_claims is not None and fld_name == "action.description":
                            action_claims.setdefault(t_arm, set()).update(claims)
                        if not claims:
                            continue
                        dg_arm = float(grip_delta[expected_arms.index(t_arm)])
                        has_rev = _arm_has_jaw_reversal(t_arm, dg_arm)
                        if dg_arm >= grip_thr and (
                            "close" in claims and not has_rev and (len(claims) == 1 or grip_range is not None or measured_kinematics.get("grip_min") is not None)
                        ):
                            issues.append(
                                CotIssue(
                                    "jaw_direction_conflict",
                                    "error",
                                    fld_name,
                                    f"[{t_arm}] prose claims gripper closing while measured opening delta is +{dg_arm:.4f}",
                                )
                            )
                        elif dg_arm <= -grip_thr and (
                            "open" in claims and not has_rev and (len(claims) == 1 or grip_range is not None or measured_kinematics.get("grip_min") is not None)
                        ):
                            issues.append(
                                CotIssue(
                                    "jaw_direction_conflict",
                                    "error",
                                    fld_name,
                                    f"[{t_arm}] prose claims gripper opening while measured opening delta is {dg_arm:.4f}",
                                )
                            )
            else:
                combined_motion_prose = strip_negated_jaw_claims(
                    f"{act_desc} {trans_txt}"
                )
                has_single_close = bool(
                    find_valid_jaw_close_matches(combined_motion_prose)
                )
                has_single_open = bool(
                    find_valid_jaw_open_matches(combined_motion_prose)
                )
                if action_claims is not None and len(expected_arms) == 1:
                    prose = strip_negated_jaw_claims(act_desc)
                    claims = action_claims.setdefault(expected_arms[0], set())
                    if find_valid_jaw_close_matches(prose):
                        claims.add("close")
                    if find_valid_jaw_open_matches(prose):
                        claims.add("open")
                dom_dg = max(grip_delta, key=lambda x: abs(float(x)))
                if (
                    float(dom_dg) >= grip_thr
                    and has_single_close
                    and (not has_single_open or grip_range is not None)
                    and not _arm_has_jaw_reversal(expected_arms[0], float(dom_dg))
                ):
                    issues.append(
                        CotIssue(
                            "jaw_direction_conflict",
                            "error",
                            "action.description",
                            f"prose claims gripper closing while measured opening delta is +{float(dom_dg):.4f}",
                        )
                    )
                elif (
                    float(dom_dg) <= -grip_thr
                    and has_single_open
                    and (not has_single_close or grip_range is not None)
                    and not _arm_has_jaw_reversal(expected_arms[0], float(dom_dg))
                ):
                    issues.append(
                        CotIssue(
                            "jaw_direction_conflict",
                            "error",
                            "action.description",
                            f"prose claims gripper opening while measured opening delta is {float(dom_dg):.4f}",
                        )
                    )

        def check_reversal(arm: str, field: str, claims: set[str]) -> None:
            if action_claims is not None and field == "action.description":
                action_claims.setdefault(arm, set()).update(claims)
            if (
                len(claims) == 2
                or measured_kinematics.get("exact_cartesian_mm") is False
            ):
                return
            trajectory = (measured_kinematics.get("trajectory_knots") or {}).get(
                arm, {}
            )
            folds = fold_z_legs(trajectory)
            if any(z >= 45 for _, _, z in folds) and any(z <= -45 for _, _, z in folds):
                missing = "/".join(sorted({"up", "down"} - claims))
                issues.append(
                    CotIssue(
                        "major_trajectory_reversal_omitted",
                        "warning",
                        field,
                        f"[{arm}] missing {missing} motion in ordered Z legs (from, to, mm): {folds}",
                    )
                )

        def _arm_z_conflict(
            arm_label: str | None, *, has_up: bool, has_down: bool, fine_directions: set[str] | None = None
        ) -> str | None:
            z_delta_val = arm_kinematic_scalar(
                measured_kinematics.get("z_delta_mm"), expected_arms, arm_label
            )
            z_rise_val = arm_kinematic_scalar(
                measured_kinematics.get("z_max_rise_mm"), expected_arms, arm_label
            )
            z_drop_val = arm_kinematic_scalar(
                measured_kinematics.get("z_max_drop_mm"), expected_arms, arm_label
            )
            tag = f"[{arm_label}] " if arm_label else ""
            if z_rise_val is not None and z_drop_val is not None:
                # Only waive sub-threshold motion when a measured, ordered
                # Cartesian leg independently supports the minor direction.
                legs = (measured_kinematics.get("trajectory_knots") or {}).get(arm_label, {}).get("legs", [])
                dz = [leg["dxyz_mm"][2] for leg in legs if leg.get("dxyz_mm")]
                # Consecutive legs may subdivide one small adjustment.
                minor = "down" if z_drop_val < z_rise_val else "up"
                if (
                    has_up and has_down and fine_directions and minor in fine_directions
                    and min(z_rise_val, z_drop_val) >= 2
                    and sum(v for v in dz if v < 0) <= -2
                    and sum(v for v in dz if v > 0) >= 2
                ):
                    return None
                if (
                    z_drop_val >= 5.0
                    and z_rise_val < 5.0
                    and has_up
                ):
                    return f"{tag}prose claims upward movement in descends_only regime (drop={z_drop_val:.1f} mm, max_rise={z_rise_val:.1f} mm < 5.0 mm)"
                if (
                    z_rise_val >= 5.0
                    and z_drop_val < 5.0
                    and has_down
                ):
                    return f"{tag}prose claims downward movement in rises_only regime (rise={z_rise_val:.1f} mm, max_drop={z_drop_val:.1f} mm < 5.0 mm)"
                if z_delta_val is not None and abs(z_delta_val) >= 15.0:
                    if z_delta_val >= 15.0 and has_down and not has_up:
                        return f"{tag}prose omits primary upward motion while net Z delta is +{z_delta_val:.1f} mm"
                    if z_delta_val <= -15.0 and has_up and not has_down:
                        return f"{tag}prose omits primary downward motion while net Z delta is {z_delta_val:.1f} mm"
            elif z_delta_val is not None and abs(z_delta_val) >= 5.0:
                if z_delta_val >= 5.0 and has_down and not has_up:
                    return f"{tag}prose claims downward motion while measured Z delta is +{z_delta_val:.1f} mm"
                if z_delta_val <= -5.0 and has_up and not has_down:
                    return f"{tag}prose claims upward lift while measured Z delta is {z_delta_val:.1f} mm"
            return None

        if set(expected_arms) == {"left", "right"}:
            l_rise = arm_kinematic_scalar(
                measured_kinematics.get("z_max_rise_mm"), expected_arms, "left"
            )
            l_drop = arm_kinematic_scalar(
                measured_kinematics.get("z_max_drop_mm"), expected_arms, "left"
            )
            r_rise = arm_kinematic_scalar(
                measured_kinematics.get("z_max_rise_mm"), expected_arms, "right"
            )
            r_drop = arm_kinematic_scalar(
                measured_kinematics.get("z_max_drop_mm"), expected_arms, "right"
            )
            l_dz = arm_kinematic_scalar(
                measured_kinematics.get("z_delta_mm"), expected_arms, "left"
            )
            r_dz = arm_kinematic_scalar(
                measured_kinematics.get("z_delta_mm"), expected_arms, "right"
            )
            l_vert = max(l_rise or 0.0, l_drop or 0.0) >= 5.0 or abs(l_dz or 0.0) >= 5.0
            r_vert = max(r_rise or 0.0, r_drop or 0.0) >= 5.0 or abs(r_dz or 0.0) >= 5.0
            both_vert_active = l_vert and r_vert

            for fld_name, raw_p_txt, fixed_arm in arm_prose_entries:
                if not raw_p_txt.strip():
                    continue
                v_prose = vertical_motion_text(raw_p_txt)
                # Coordinated imperative verbs may share a trailing object.
                # Bind both before clause splitting loses the conjunction.
                v_prose = re.sub(
                    r"(?i)\b((?:lower|raise|lift)\s+and\s+(?:then\s+)?(?:slightly\s+)?"
                    r"(?:lower|raise|lift)\s+(?:the\s+)?(left|right)\s+(?:gripper|arm))",
                    r"\2 arm \1",
                    v_prose,
                )
                # Bind coordinated subjects before splitting on "and". A plural
                # continuation may follow intervening left/right jaw clauses.
                v_prose = re.sub(
                    r"(?i)\b(?:the )?(?:left|right)(?: (?:arm|gripper|hand|wrist))? and "
                    r"(?:the )?(?:right|left) (?:arms?|grippers?|hands?|wrists?)\b",
                    "both arms", v_prose,
                )
                v_prose = re.sub(
                    r"(?i)\b((?:lower|raise|lift),\s*(?:lower|raise|lift) and reposition "
                    r"(?:the )?(left|right) (?:gripper|arm))", r"\2 arm \1", v_prose,
                )
                clauses = split_into_arm_clauses(v_prose)
                plural_context = shared_subject = False
                last_explicit_arm: str | None = fixed_arm
                fine_directions: dict[str, set[str]] = {"left": set(), "right": set()}
                arm_z_claims: dict[str, set[str]] = {"left": set(), "right": set()}
                unattributed_both_active_clauses: list[tuple[bool, bool]] = []
                for clause in clauses:
                    c_up = bool(Z_UP_TEXT_RE.search(clause))
                    c_down = bool(Z_DOWN_TEXT_RE.search(clause))
                    has_both = bool(re.search(
                        r"(?i)\bthe (?:arms|grippers|hands|wrists)\b", clause
                    ) or BOTH_ARMS_SUBJECT_RE.search(clause))
                    has_l = bool(LEFT_ARM_SUBJECT_RE.search(clause))
                    has_r = bool(RIGHT_ARM_SUBJECT_RE.search(clause))
                    plural_context |= has_both or (has_l and has_r)
                    if not (has_l or has_r) and (shared_subject or (
                        plural_context and re.search(r"(?i)\b(?:they|them)\b", clause)
                    )):
                        has_both = True
                    shared_subject = has_both or (has_l and has_r)
                    if fixed_arm in expected_arms and not (has_l or has_r or has_both):
                        target_arms: list[str | None] = [fixed_arm]
                    elif has_both or (has_l and has_r):
                        target_arms = ["left", "right"]
                        last_explicit_arm = None
                    elif has_l:
                        target_arms = ["left"]
                        last_explicit_arm = "left"
                    elif has_r:
                        target_arms = ["right"]
                        last_explicit_arm = "right"
                    elif last_explicit_arm is not None:
                        target_arms = [last_explicit_arm]
                    elif both_vert_active:
                        if c_up or c_down:
                            unattributed_both_active_clauses.append((c_up, c_down))
                        continue
                    elif l_vert and not r_vert:
                        target_arms = ["left"]
                    elif r_vert and not l_vert:
                        target_arms = ["right"]
                    else:
                        target_arms = [dom_arm]

                    if not (c_up or c_down):
                        continue
                    for t_arm in target_arms:
                        if t_arm in arm_z_claims:
                            if re.search(r"(?i)\b(?:(?:small|slight(?:ly)?) downward|lowers? slightly)\b", clause):
                                fine_directions[t_arm].add("down")
                            if re.search(r"(?i)\b(?:(?:small|slight(?:ly)?) upward|raises? slightly)\b", clause):
                                fine_directions[t_arm].add("up")
                            if c_up:
                                arm_z_claims[t_arm].add("up")
                            if c_down:
                                arm_z_claims[t_arm].add("down")

                z_conflict_detail: str | None = None
                ordered_check_arms = (
                    ("right", "left") if dom_arm == "right" else ("left", "right")
                )
                if not unattributed_both_active_clauses:
                    for arm, claims in arm_z_claims.items():
                        if fixed_arm is None or arm == fixed_arm:
                            check_reversal(arm, fld_name, claims)
                for t_arm in ordered_check_arms:
                    claims_z = arm_z_claims[t_arm]
                    if not claims_z:
                        continue
                    detail = _arm_z_conflict(
                        t_arm,
                        has_up=("up" in claims_z),
                        has_down=("down" in claims_z),
                        fine_directions=fine_directions[t_arm],
                    )
                    if detail is not None:
                        z_conflict_detail = detail
                        break
                if z_conflict_detail is None and unattributed_both_active_clauses:
                    u_up = any(u for u, _ in unattributed_both_active_clauses)
                    u_dn = any(d for _, d in unattributed_both_active_clauses)
                    l_err = _arm_z_conflict("left", has_up=u_up, has_down=u_dn)
                    r_err = _arm_z_conflict("right", has_up=u_up, has_down=u_dn)
                    if l_err is not None or r_err is not None:
                        z_conflict_detail = (
                            l_err or r_err if dom_arm != "right" else (r_err or l_err)
                        )
                if z_conflict_detail is not None:
                    issues.append(
                        CotIssue(
                            "z_direction_conflict",
                            "warning",
                            fld_name,
                            z_conflict_detail,
                        )
                    )
        else:
            v_prose = vertical_motion_text(act_desc)
            has_up_claim = bool(Z_UP_TEXT_RE.search(v_prose))
            has_down_claim = bool(Z_DOWN_TEXT_RE.search(v_prose))
            if len(expected_arms) == 1:
                check_reversal(expected_arms[0], "action.description", {
                    d for d, flag in (("up", has_up_claim), ("down", has_down_claim)) if flag
                })
            detail = _arm_z_conflict(
                dom_arm, has_up=has_up_claim, has_down=has_down_claim
            )
            if detail is not None:
                issues.append(
                    CotIssue(
                        "z_direction_conflict",
                        "warning",
                        "action.description",
                        detail,
                    )
                )

    return issues
