"""Apply deterministic action repairs with atomic rollback on validation failure."""

from __future__ import annotations

import copy
import re
from collections import Counter
from typing import Any

from wmllm.dataset.cot.core.contracts import (
    CotIssue,
    classify_fineart_aperture_grade,
    classify_fineart_opening_state,
)
from wmllm.dataset.cot.validation.action_rules import (
    GRAMMAR_CORRUPTION_RE,
    arm_kinematic_scalar,
    collect_cot_issues,
)
from wmllm.dataset.cot.validation.jaw_grammar import (
    AFTER_SLIGHTLY_FOLLOW_RE,
    ANY_IT_WORD_RE,
    BOTH_ARMS_SUBJECT_RE,
    CLAUSE_INITIAL_SUBJECT_IT_RE,
    EFFECTOR_NOUN_IN_CLAUSE_RE,
    EFFECTOR_VERB_PREFIX_RE,
    ENGLISH_WORD_RE,
    LEFT_ARM_SUBJECT_RE,
    MAJOR_Z_CLAUSE_SEP_RE,
    NEGATION_GUARD_RE,
    PURE_EFFECTOR_KINEMATIC_WORDS,
    RELATIVE_PRONOUN_GUARD_RE,
    RIGHT_ARM_SUBJECT_RE,
    STRICT_INTRANSITIVE_Z_TAIL_RE,
    STRICT_POST_Z_PHRASE_FOLLOW_RE,
    TRANSITIVE_EFFECTOR_OBJECT_RE,
    Z_DOWN_TEXT_RE,
    Z_UP_TEXT_RE,
    has_non_effector_motion_subject,
    normalize_apostrophes,
    vertical_motion_text,
)


def _clause_allows_pure_effector_words_and_subject_it(clause: str) -> tuple[bool, bool]:
    """Verify every word in `clause` is in `_PURE_EFFECTOR_KINEMATIC_WORDS`, allowing `'it'` ONLY as a clause-initial subject before an intransitive effector verb."""
    if TRANSITIVE_EFFECTOR_OBJECT_RE.search(clause):
        return False, False
    it_matches = list(ANY_IT_WORD_RE.finditer(clause))
    if not it_matches:
        words = [w.lower() for w in ENGLISH_WORD_RE.findall(clause)]
        return (
            bool(words) and all(w in PURE_EFFECTOR_KINEMATIC_WORDS for w in words),
            False,
        )
    # Every `it` in `clause` MUST be the single clause-initial subject (`^\s*it\s+<intransitive_verb>`)!
    if len(it_matches) > 1 or CLAUSE_INITIAL_SUBJECT_IT_RE.search(clause) is None:
        return False, True
    first_it = it_matches[0]
    if clause[: first_it.start()].strip():
        return False, True
    rest_words = [w.lower() for w in ENGLISH_WORD_RE.findall(clause[first_it.end() :])]
    return (
        bool(rest_words)
        and all(w in PURE_EFFECTOR_KINEMATIC_WORDS for w in rest_words),
        True,
    )


def _has_any_object_position_it(full_text: str) -> bool:
    """Return True if ANY `'it'` anywhere in `full_text` appears outside clause-initial subject position (e.g. `'moves it'`, `'holds it'`, `'above it'`)."""
    cursor = 0
    spans: list[str] = []
    for sep_m in MAJOR_Z_CLAUSE_SEP_RE.finditer(full_text):
        spans.append(full_text[cursor : sep_m.start()])
        cursor = sep_m.end()
    spans.append(full_text[cursor:])
    for sp in spans:
        its = list(ANY_IT_WORD_RE.finditer(sp))
        if not its:
            continue
        if (
            len(its) > 1
            or sp[: its[0].start()].strip()
            or CLAUSE_INITIAL_SUBJECT_IT_RE.search(sp) is None
        ):
            return True
    return False


def _is_pure_effector_kinematic_clause(
    full_text: str, start_idx: int, end_idx: int
) -> bool:
    """Return True iff the major clause containing `[start_idx, end_idx]` uses exclusively closed pure-effector intransitive kinematic vocabulary and unambiguous effector antecedents."""
    if _has_any_object_position_it(full_text):
        return False
    c_start = 0
    for sep_m in MAJOR_Z_CLAUSE_SEP_RE.finditer(full_text, 0, start_idx):
        c_start = sep_m.end()
    next_sep = MAJOR_Z_CLAUSE_SEP_RE.search(full_text, end_idx)
    c_end = next_sep.start() if next_sep is not None else len(full_text)
    clause = full_text[c_start:c_end]
    ok_clause, has_subject_it = _clause_allows_pure_effector_words_and_subject_it(
        clause
    )
    if not ok_clause:
        return False
    has_explicit_effector = bool(EFFECTOR_NOUN_IN_CLAUSE_RE.search(clause))
    if has_subject_it or not has_explicit_effector:
        prefix = full_text[:c_start]
        if TRANSITIVE_EFFECTOR_OBJECT_RE.search(prefix):
            return False
        if has_subject_it and not EFFECTOR_NOUN_IN_CLAUSE_RE.search(prefix):
            return False
        p_cursor = 0
        for p_sep in MAJOR_Z_CLAUSE_SEP_RE.finditer(prefix):
            sub_p = prefix[p_cursor : p_sep.start()]
            if sub_p.strip():
                ok_p, _ = _clause_allows_pure_effector_words_and_subject_it(sub_p)
                if not ok_p:
                    return False
            p_cursor = p_sep.end()
        tail_p = prefix[p_cursor:]
        if tail_p.strip():
            ok_tp, _ = _clause_allows_pure_effector_words_and_subject_it(tail_p)
            if not ok_tp:
                return False
    return True


def _sub_pure_effector_z_clauses(
    pattern: str,
    repl: Any,
    text: str,
    *,
    flags: int = 0,
) -> str:
    """Apply `re.sub` ONLY to matches located inside provably pure-effector intransitive kinematic clauses."""
    rx = re.compile(pattern, flags)
    norm_full = normalize_apostrophes(text)
    pieces: list[str] = []
    cursor = 0
    for m in rx.finditer(text):
        pieces.append(text[cursor : m.start()])
        if _is_pure_effector_kinematic_clause(norm_full, m.start(), m.end()):
            pieces.append(m.expand(repl) if isinstance(repl, str) else repl(m))
        else:
            pieces.append(m.group(0))
        cursor = m.end()
    if cursor == 0:
        return text
    pieces.append(text[cursor:])
    return "".join(pieces)


def _rewrite_single_arm_z_prose(
    desc: str, *, descends_only: bool, rises_only: bool
) -> str:
    """Apply strictly bounded single-arm Z micro-fixes; returns `desc` unchanged on negations, relative clauses, non-effector subjects, or transitive/object motions."""
    if not desc:
        return desc
    norm_desc = normalize_apostrophes(desc)
    if NEGATION_GUARD_RE.search(norm_desc) or RELATIVE_PRONOUN_GUARD_RE.search(
        norm_desc
    ):
        return desc
    if has_non_effector_motion_subject(norm_desc):
        return desc
    cleaned = desc
    if descends_only:
        cleaned = _sub_pure_effector_z_clauses(
            r",\s*easing\s+up(?:ward)?\s+(?:a\s+little"
            + STRICT_POST_Z_PHRASE_FOLLOW_RE
            + r"|slightly\b"
            + AFTER_SLIGHTLY_FOLLOW_RE
            + r")",
            ", holding height nearly level",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = _sub_pure_effector_z_clauses(
            r"\b([Ii]t)\s+rises\s+(?:slightly\b"
            + AFTER_SLIGHTLY_FOLLOW_RE
            + r"|a\s+little"
            + STRICT_POST_Z_PHRASE_FOLLOW_RE
            + r")",
            r"\1 holds height nearly level",
            cleaned,
        )
        cleaned = _sub_pure_effector_z_clauses(
            r"\bthen\s+rises\s+(?:slightly\b"
            + AFTER_SLIGHTLY_FOLLOW_RE
            + r"|a\s+little"
            + STRICT_POST_Z_PHRASE_FOLLOW_RE
            + r")",
            "then holds height nearly level",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = _sub_pure_effector_z_clauses(
            r"\bthrough\s+most\s+of\s+the\s+lift\b",
            "through most of the motion",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = _sub_pure_effector_z_clauses(
            r",\s*(left|right|forward|back(?:ward)?|nearer|farther|inward|outward)\s+and\s+up(?:ward)?\b"
            + STRICT_POST_Z_PHRASE_FOLLOW_RE,
            r" and \1",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = _sub_pure_effector_z_clauses(
            r"\b(left|right|forward|back(?:ward)?|nearer|farther|inward|outward)\s+and\s+up(?:ward)?\b"
            + STRICT_POST_Z_PHRASE_FOLLOW_RE,
            r"\1",
            cleaned,
            flags=re.IGNORECASE,
        )
        if Z_UP_TEXT_RE.search(vertical_motion_text(cleaned)):
            cleaned = _sub_pure_effector_z_clauses(
                EFFECTOR_VERB_PREFIX_RE
                + r"(?:rises|ascends|lifts)\s+straight\s+up(?:ward)?\b"
                + STRICT_POST_Z_PHRASE_FOLLOW_RE,
                r"\1lowers straight downward",
                cleaned,
                flags=re.IGNORECASE,
            )
            cleaned = _sub_pure_effector_z_clauses(
                EFFECTOR_VERB_PREFIX_RE
                + r"(?:rising|ascending|lifting)\s+straight\s+up(?:ward)?\b"
                + STRICT_POST_Z_PHRASE_FOLLOW_RE,
                r"\1lowering straight downward",
                cleaned,
                flags=re.IGNORECASE,
            )
            cleaned = _sub_pure_effector_z_clauses(
                EFFECTOR_VERB_PREFIX_RE
                + r"(?:rise|ascend|lift)\s+straight\s+up(?:ward)?\b"
                + STRICT_POST_Z_PHRASE_FOLLOW_RE,
                r"\1lower straight downward",
                cleaned,
                flags=re.IGNORECASE,
            )
            cleaned = _sub_pure_effector_z_clauses(
                EFFECTOR_VERB_PREFIX_RE
                + r"(?:rises|ascends)"
                + STRICT_INTRANSITIVE_Z_TAIL_RE,
                r"\1lowers",
                cleaned,
                flags=re.IGNORECASE,
            )
            cleaned = _sub_pure_effector_z_clauses(
                EFFECTOR_VERB_PREFIX_RE
                + r"(?:rising|ascending)"
                + STRICT_INTRANSITIVE_Z_TAIL_RE,
                r"\1lowering",
                cleaned,
                flags=re.IGNORECASE,
            )
    elif rises_only:
        cleaned = _sub_pure_effector_z_clauses(
            r"^\s*Dips\s+(?:slightly\b"
            + AFTER_SLIGHTLY_FOLLOW_RE
            + r"|a\s+little"
            + STRICT_POST_Z_PHRASE_FOLLOW_RE
            + r")",
            "Shifts slightly",
            cleaned,
        )
        cleaned = _sub_pure_effector_z_clauses(
            r"\bdips\s+(?:slightly\b"
            + AFTER_SLIGHTLY_FOLLOW_RE
            + r"|a\s+little"
            + STRICT_POST_Z_PHRASE_FOLLOW_RE
            + r")",
            "shifts slightly",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = _sub_pure_effector_z_clauses(
            r",\s*(left|right|forward|back(?:ward)?|nearer|farther|inward|outward)\s+and\s+down(?:ward)?\b"
            + STRICT_POST_Z_PHRASE_FOLLOW_RE,
            r" and \1",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = _sub_pure_effector_z_clauses(
            r"\b(left|right|forward|back(?:ward)?|nearer|farther|inward|outward)\s+and\s+down(?:ward)?\b"
            + STRICT_POST_Z_PHRASE_FOLLOW_RE,
            r"\1",
            cleaned,
            flags=re.IGNORECASE,
        )
        if Z_DOWN_TEXT_RE.search(vertical_motion_text(cleaned)):
            cleaned = _sub_pure_effector_z_clauses(
                EFFECTOR_VERB_PREFIX_RE
                + r"(?:lowers|descends)\s+straight\s+down(?:ward)?\b"
                + STRICT_POST_Z_PHRASE_FOLLOW_RE,
                r"\1rises straight upward",
                cleaned,
                flags=re.IGNORECASE,
            )
            cleaned = _sub_pure_effector_z_clauses(
                EFFECTOR_VERB_PREFIX_RE
                + r"(?:lowering|descending)\s+straight\s+down(?:ward)?\b"
                + STRICT_POST_Z_PHRASE_FOLLOW_RE,
                r"\1rising straight upward",
                cleaned,
                flags=re.IGNORECASE,
            )
            cleaned = _sub_pure_effector_z_clauses(
                EFFECTOR_VERB_PREFIX_RE
                + r"(?:lower|descend)\s+straight\s+down(?:ward)?\b"
                + STRICT_POST_Z_PHRASE_FOLLOW_RE,
                r"\1rise straight upward",
                cleaned,
                flags=re.IGNORECASE,
            )
            cleaned = _sub_pure_effector_z_clauses(
                EFFECTOR_VERB_PREFIX_RE
                + r"(?:lowers|descends)"
                + STRICT_INTRANSITIVE_Z_TAIL_RE,
                r"\1rises",
                cleaned,
                flags=re.IGNORECASE,
            )
            cleaned = _sub_pure_effector_z_clauses(
                EFFECTOR_VERB_PREFIX_RE
                + r"(?:lowering|descending)"
                + STRICT_INTRANSITIVE_Z_TAIL_RE,
                r"\1rising",
                cleaned,
                flags=re.IGNORECASE,
            )
    return cleaned


def _default_z_micro_rewriter(
    measured_kinematics: dict[str, Any] | None,
    expected_arms: tuple[str, ...],
) -> Any:
    """Grammar-safe 0-token Z-direction micro-rewriter; strictly refuses multi-arm, unattributed opposite-arm, negated, object-subject, or transitive rewrites."""
    if not measured_kinematics:
        return None

    def _arm_regime(arm_label: str | None) -> tuple[bool, bool]:
        z_val = arm_kinematic_scalar(
            measured_kinematics.get("z_delta_mm"), expected_arms, arm_label
        )
        z_rise = arm_kinematic_scalar(
            measured_kinematics.get("z_max_rise_mm"), expected_arms, arm_label
        )
        z_drop = arm_kinematic_scalar(
            measured_kinematics.get("z_max_drop_mm"), expected_arms, arm_label
        )
        desc_only = (
            z_drop is not None and z_rise is not None and z_drop >= 5.0 and z_rise < 5.0
        ) or (z_drop is None and z_val is not None and z_val <= -5.0)
        rise_only = (
            z_rise is not None and z_drop is not None and z_rise >= 5.0 and z_drop < 5.0
        ) or (z_rise is None and z_val is not None and z_val >= 5.0)
        return desc_only, rise_only

    def _rewrite(cand: dict[str, Any], cur_issues: list[CotIssue]) -> None:
        codes = {i.code for i in cur_issues}
        if codes != {"z_direction_conflict"}:
            return
        act_obj = cand.get("action")
        if not isinstance(act_obj, dict):
            return
        is_dual = set(expected_arms) == {"left", "right"}
        dom = measured_kinematics.get("dominant_arm")
        explicit_arm = measured_kinematics.get("attributed_arm")
        if explicit_arm not in expected_arms:
            pe = act_obj.get("principal_effectors")
            if (
                isinstance(pe, list)
                and len(pe) == 1
                and isinstance(pe[0], str)
                and pe[0] in expected_arms
            ):
                explicit_arm = pe[0]
            else:
                explicit_arm = None

        # 1) Rewrite explicitly arm-keyed `action.motion.<arm>` or `action.effectors[i].motion` if flagged
        flagged_fields = {
            i.field for i in cur_issues if i.code == "z_direction_conflict"
        }
        if isinstance(act_obj.get("motion"), dict):
            for arm_id in list(act_obj["motion"]):
                fld = f"action.motion.{arm_id}"
                if fld in flagged_fields and arm_id in expected_arms:
                    d_only, r_only = _arm_regime(arm_id)
                    if d_only or r_only:
                        old_m = str(act_obj["motion"].get(arm_id) or "").strip()
                        new_m = _rewrite_single_arm_z_prose(
                            old_m, descends_only=d_only, rises_only=r_only
                        )
                        if new_m != old_m and not GRAMMAR_CORRUPTION_RE.search(new_m):
                            act_obj["motion"][arm_id] = new_m

        if isinstance(act_obj.get("effectors"), list):
            for idx, eff in enumerate(act_obj["effectors"]):
                fld = f"action.effectors[{idx}].motion"
                if (
                    fld in flagged_fields
                    and isinstance(eff, dict)
                    and eff.get("id") in expected_arms
                ):
                    d_only, r_only = _arm_regime(str(eff["id"]))
                    if d_only or r_only:
                        old_m = str(eff.get("motion") or "").strip()
                        new_m = _rewrite_single_arm_z_prose(
                            old_m, descends_only=d_only, rises_only=r_only
                        )
                        if new_m != old_m and not GRAMMAR_CORRUPTION_RE.search(new_m):
                            eff["motion"] = new_m

        if "action.description" not in flagged_fields:
            return
        desc = str(act_obj.get("description") or "").strip()
        if not desc:
            return

        target_arm = explicit_arm
        if is_dual:
            has_both = bool(BOTH_ARMS_SUBJECT_RE.search(desc))
            has_l = bool(LEFT_ARM_SUBJECT_RE.search(desc))
            has_r = bool(RIGHT_ARM_SUBJECT_RE.search(desc))
            if has_both or (has_l and has_r):
                return
            if has_l:
                if target_arm == "right":
                    return
                target_arm = "left"
            elif has_r:
                if target_arm == "left":
                    return
                target_arm = "right"
            elif target_arm is None:
                # No explicit arm in prose and no explicit `attributed_arm` / `principal_effectors`:
                # refuse to guess if both arms moved >= 5 mm vertically!
                l_r = arm_kinematic_scalar(
                    measured_kinematics.get("z_max_rise_mm"), expected_arms, "left"
                )
                l_d = arm_kinematic_scalar(
                    measured_kinematics.get("z_max_drop_mm"), expected_arms, "left"
                )
                r_r = arm_kinematic_scalar(
                    measured_kinematics.get("z_max_rise_mm"), expected_arms, "right"
                )
                r_d = arm_kinematic_scalar(
                    measured_kinematics.get("z_max_drop_mm"), expected_arms, "right"
                )
                l_v = arm_kinematic_scalar(
                    measured_kinematics.get("z_delta_mm"), expected_arms, "left"
                )
                r_v = arm_kinematic_scalar(
                    measured_kinematics.get("z_delta_mm"), expected_arms, "right"
                )
                l_act = max(l_r or 0.0, l_d or 0.0, abs(l_v or 0.0)) >= 5.0
                r_act = max(r_r or 0.0, r_d or 0.0, abs(r_v or 0.0)) >= 5.0
                if l_act and r_act:
                    return
                target_arm = "left" if l_act else ("right" if r_act else dom)
        else:
            target_arm = target_arm or dom

        descends_only, rises_only = _arm_regime(target_arm)
        if not (descends_only or rises_only):
            return
        cleaned = _rewrite_single_arm_z_prose(
            desc, descends_only=descends_only, rises_only=rises_only
        )
        if cleaned != desc and not GRAMMAR_CORRUPTION_RE.search(cleaned):
            act_obj["description"] = cleaned

    return _rewrite


def atomic_repair_action_record(
    record: dict[str, Any],
    *,
    embodiment_cfg: dict[str, Any],
    locked_supports: set[str] | None = None,
    measured_kinematics: dict[str, Any] | None = None,
    single_field_rewriter: Any = None,
) -> tuple[dict[str, Any], list[CotIssue], bool]:
    """Apply deterministic measured-aperture sync and grammar-safe 1-field Z micro-rewrite with strict atomic rollback."""
    baseline_issues = collect_cot_issues(
        record,
        embodiment_cfg=embodiment_cfg,
        locked_supports=locked_supports,
        measured_kinematics=measured_kinematics,
    )
    if not baseline_issues:
        return record, [], False

    candidate = copy.deepcopy(record)
    modified = False
    expected_arms = tuple(embodiment_cfg.get("arms") or ("left", "right"))

    # Tier-1 deterministic repair: sync calibrated FineART `carriage_mm`, `position_mm`, and `aperture_grade` to ground-truth measurements
    if embodiment_cfg.get("calibrated_aperture"):
        for sec, g_key, meas_g_key, meas_pos_key in (
            ("state_before", "grippers", "grip_start", "eef_start_mm"),
            ("result", "grippers_after", "grip_end", "eef_end_mm"),
            ("result", "grippers", "grip_end", "eef_end_mm"),
        ):
            sec_obj = candidate.get(sec)
            g_map = sec_obj.get(g_key) if isinstance(sec_obj, dict) else None
            if not isinstance(g_map, dict):
                continue
            meas_g = (
                measured_kinematics.get(meas_g_key) if measured_kinematics else None
            )
            meas_pos = (
                measured_kinematics.get(meas_pos_key) if measured_kinematics else None
            )
            for arm_id, g_obj in g_map.items():
                if not isinstance(g_obj, dict):
                    continue
                if (
                    isinstance(meas_g, (list, tuple))
                    and arm_id in expected_arms
                    and expected_arms.index(arm_id) < len(meas_g)
                    and meas_g[expected_arms.index(arm_id)] is not None
                ):
                    gt_mm = round(float(meas_g[expected_arms.index(arm_id)]), 4)
                    if g_obj.get("carriage_mm") != gt_mm:
                        g_obj["carriage_mm"] = gt_mm
                        modified = True
                if (
                    isinstance(meas_pos, (list, tuple))
                    and arm_id in expected_arms
                    and expected_arms.index(arm_id) < len(meas_pos)
                    and meas_pos[expected_arms.index(arm_id)] is not None
                ):
                    gt_pos = [
                        round(float(c), 2)
                        for c in meas_pos[expected_arms.index(arm_id)]
                    ]
                    if g_obj.get("position_mm") != gt_pos:
                        g_obj["position_mm"] = gt_pos
                        modified = True
                if isinstance(
                    g_obj.get("carriage_mm"), (int, float)
                ) and not isinstance(g_obj.get("carriage_mm"), bool):
                    mm_val = float(g_obj["carriage_mm"])
                    grade = classify_fineart_aperture_grade(mm_val)
                    if g_obj.get("aperture_grade") != grade:
                        g_obj["aperture_grade"] = grade
                        modified = True
                    if (
                        "opening_state" in g_obj
                        and g_obj.get("opening_state") != "uncertain"
                    ):
                        open_st = classify_fineart_opening_state(mm_val)
                        if g_obj.get("opening_state") != open_st:
                            g_obj["opening_state"] = open_st
                            modified = True

    post_det_issues = collect_cot_issues(
        candidate,
        embodiment_cfg=embodiment_cfg,
        locked_supports=locked_supports,
        measured_kinematics=measured_kinematics,
    )
    baseline_codes = Counter(i.code for i in baseline_issues)
    post_det_codes = Counter(i.code for i in post_det_issues)
    if any(post_det_codes[c] > baseline_codes[c] for c in post_det_codes):
        candidate = copy.deepcopy(record)
        post_det_issues = baseline_issues
        modified = False
        post_det_codes = baseline_codes

    # Tier-2 single-field rewrite (uses grammar-safe 0-token Z normalizer if none supplied) with strict atomic rollback
    effective_rewriter = single_field_rewriter
    if effective_rewriter is None and post_det_issues:
        effective_rewriter = _default_z_micro_rewriter(
            measured_kinematics, expected_arms
        )
    if effective_rewriter is not None and post_det_issues:
        rewritten = copy.deepcopy(candidate)
        effective_rewriter(rewritten, post_det_issues)
        new_desc = str(rewritten.get("action", {}).get("description") or "")
        if not GRAMMAR_CORRUPTION_RE.search(new_desc):
            rewritten_issues = collect_cot_issues(
                rewritten,
                embodiment_cfg=embodiment_cfg,
                locked_supports=locked_supports,
                measured_kinematics=measured_kinematics,
            )
            new_errors = [i for i in rewritten_issues if i.severity == "error"]
            old_errors = [i for i in post_det_issues if i.severity == "error"]
            rewritten_codes = Counter(i.code for i in rewritten_issues)
            introduced_new_code = any(
                rewritten_codes[c] > post_det_codes[c] for c in rewritten_codes
            )
            if (
                not introduced_new_code
                and len(new_errors) <= len(old_errors)
                and len(rewritten_issues) < len(post_det_issues)
            ):
                return rewritten, rewritten_issues, True

    return candidate, post_det_issues, modified
