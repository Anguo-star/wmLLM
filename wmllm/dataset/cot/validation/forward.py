"""Shared public v4 evidence, robot protocol and forward reasoning gates."""

from __future__ import annotations

import json
import math
import re
import unicodedata

from wmllm.api.protocol import EefDeltaProtocol, validate_execution_feedback
from wmllm.api.types import ThinkMode
from wmllm.protocols.robot_profile import source_part_keys

HOLDOUT = (*range(61008, 61012), *range(10000, 10050), *range(13000, 13060))
STARTS = ("autonomous", "checkpoint_takeover", "failure_recovery", "feedback_self_correction")
CHECKPOINTS = {
    "dual_bin_sort": ("first_skill", "before_grasp"),
    "simultaneous_lift": ("close_pre_grasp", "before_grasp"),
    "hold_and_pull": ("braced_pre_pull", "before_grasp"),
    "obstacle_deconfliction": ("second_skill", "before_place", "first_skill"),
    "handover_reorient": ("second_skill", "before_place", "first_skill"),
}
INTERVENTIONS = {
    "dual_bin_sort": ("retained_grasp", "unsupported_placement"),
    "simultaneous_lift": ("underclosed_grasp",),
    "hold_and_pull": ("unbraced_handle_grasp",),
    "obstacle_deconfliction": ("underclosed_green_grasp",),
    "handover_reorient": ("retained_socket_grasp",),
}
CATEGORIES = (
    "clean_autonomous_success",
    "checkpoint_takeover_success",
    "self_corrected_success",
    "failed_or_quarantined",
)
RECOVERIES = ("failure_recovery_success", "feedback_self_correction_success")
VERSION = "generate_v2"
LEGACY_V1 = "generate_v1"
LEGACY_DISTILL = "distill_v1"
LEGACY = LEGACY_DISTILL
REASONING_VERSION = "natural_v2"

# Exact historical bytes for replay only. Keep these out of the shared protocol.
_LEGACY_SYSTEM = (
    "\nInside <think> reason in English through the entire current subtask. Ground the "
    "measured poses and widths in all views and diagnose discrepancies with prior execution. "
    "Starting at S0, quantify each target and expected physical state S1 through SK, "
    "test a risky alternative against contact, slip and clearance constraints, then check "
    "signs and units. Plan through completion within the requested horizon. Split only "
    "when occlusion or a genuine need for new observations requires it."
)


GRASP_GUIDANCE = (
    " Match the target full aperture to the thickness of a block, beam, rod or drawer handle "
    "(typically 1.8 to 2.8 cm). Do not command 0.0 cm for an enclosing grasp. Reserve fully "
    "closed pads (<=1.2 cm) for sweeping an obstacle or pressing on a cabinet top. Lift a long "
    "heavy beam evenly with both arms in synchronized 4 to 6 cm stages to avoid tilt and loss "
    "of one end. When taking over or recovering, preserve the current measured wrist attitudes. "
    "Omit roll, pitch and yaw or limit adjustments to +-0.10 rad. Forcing the initial attitude "
    "at low height can cause IK rejection. After a descent error, realign x and y or descend "
    "in smaller steps before closing."
)
_ENUMS = sorted(
    {
        *CHECKPOINTS,
        *STARTS[1:],
        *CATEGORIES,
        *RECOVERIES,
        *(v for group in (*CHECKPOINTS.values(), *INTERVENTIONS.values()) for v in group),
    }
)
PRIVATE = re.compile(
    r"(?<![a-z0-9])seed(?:\s*[=:_-]\s*|\s+)\d+|(?<![a-z0-9])s\d{4,6}(?!\d)|"
    r"(?<![.\da-z])(?:61[0-9]|62[0-9]|130|100)\d\d(?![\da-z]|\.\d|\s*(?:cm|rad)\b)|"
    r"(?-i:(?<![A-Za-z0-9])(?!ROBOT_CONTROL\])[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)(?![a-z0-9])|"
    r"cf_[a-z0-9_]+|" + "|".join(map(re.escape, _ENUMS)) + "|"
    r"layout_id|layout_hash|split_group_id|job_id|scenario_name|source_task_family|trajectory_category|"
    r"nominal_skills|reference_steps|reference_plan|reference_actions|stage_progress|stage_goal_met|task_success|"
    r"task_id|episode_id|comparison_id|branch_id|state_hash|teacher_reply|step_records|failure_scene|"
    r"assisted_v[0-9]+|_commanded_arms|carriage_mm|physical_facts|world_state|failure_code|failure_reason|"
    r"held_by|inside_target|supported_by_bin_floor|canonical_snapshot|f_hash|remaining_plan_id|injected_fault|"
    r"privileged_state|measured_outcomes|predicted_outcomes|prefix_steps|drawer_open_cm|cabinet_slip_cm|"
    r"beam_z_cm|tilt_deg|stabilized_by|grasp_part|obstacle_cleared|cube_inside|tip_oriented|seated_depth_ok|"
    r"paired_recovery|teacher_end_to_end|execute_suffix|c_observation|stop_observation|final_observation|"
    r"grasp_offset|not_holding|qpos|qvel|<\||<image>|</?sim>|[a-f0-9]{64}|/(?:opt|tmp|home)/",
    re.IGNORECASE,
)


def _visible(text):
    normalized = unicodedata.normalize("NFKC", text)
    return "".join(c for c in normalized if unicodedata.category(c) != "Cf" and c not in "\u034f\ufe0f")


def contains_private(text):
    return PRIVATE.search(_visible(text)) is not None


_TEMPLATE = {
    "state numbering": re.compile(r"\bS_?(?:[0-9]+|K)\b|\bState\s*\d+\b|\bStep\s*\d+\s*:", re.IGNORECASE),
    "camera narration": re.compile(
        r"\bexterior views?\b|\bcam_(?:high|low|left_wrist|right_wrist)\b|"
        r"\b(?:overhead|front|high|low|wrist|exterior)(?:,?\s+(?:and\s+)?"
        r"(?:(?:left|right)\s+)?(?:low|high|front|wrist|overhead))*"
        r"\s+(?:views?|cameras?|images?)\s+(?:shows?|reveals?|indicates?|confirms?)\b|"
        r"\b(?:left|right) wrist (?:still )?shows?\b",
        re.IGNORECASE,
    ),
    "transport or protocol language": re.compile(
        r"state_and_feedback_check|counterfactual_risk_analysis|step_by_step_rollout|horizon_decision|"
        r"\b(?:prior_memory|state_before|contact_note|transition_reasoning|supported_by|feedback_in|"
        r"fixed_action_json|action_json)\b|(?:positive|negative)\s+(?:width|aperture)\s+increments?|"
        r"omitted (?:coordinates|fields|parts|apertures)|compact (?:control )?JSON|markdown fences|"
        r"within the requested horizon",
        re.IGNORECASE,
    ),
    "stock observation ending": re.compile(
        r"\b(?:fresh|subsequent|new|next|final)\s+observations?\s+(?:is|are|will be)\s+"
        r"(?:needed|necessary|required)\b",
        re.IGNORECASE,
    ),
}
_EMPTY_RECEIPT = re.compile(
    r"\b(?:no|without)\s+(?:a |any )?(?:previous |prior )?(?:reported )?"
    r"(?:(?:execution|stall|controller|reported)\s+)*(?:faults?|errors?|feedback|stalls?|receipt)\b",
    re.IGNORECASE,
)
_DIAGNOSIS = re.compile(
    r"\b(?:stall\w*|reject\w*|block(?:ed|age)|fail\w*|halt\w*|stopp?ed|skipp?ed|stuck|"
    r"partial (?:movement|execution|motion|completion)|abort\w*|interrupted|timed out|error|fault|did not (?:move|advance|execute|finish)|"
    r"could not (?:move|advance|execute|reach)|never (?:ran|moved|executed)|only \d+ of \d+)\b",
    re.IGNORECASE,
)
_WRIST_RULE = re.compile(
    r"preserve the (?:current )?measured wrist attitudes?|wrist attitudes? remain near their initial values",
    re.IGNORECASE,
)
_PHYSICAL = re.compile(
    r"\b(?:gripp?ers?|grip|grasp\w*|wrists?|arms?|pads?|hands?|jaws?|fingers?|fingertips?|"
    r"contact|hold\w*|support\w*|press\w*|clamp\w*|table(?:top)?|blocks?|cubes?|bins?|rims?|"
    r"tray|rack|tubes?|slot|socket|rod|drawer|handle|cabinet|beam|obstacle|load|object|box|container)\b",
    re.IGNORECASE,
)
_QUANTITY = re.compile(
    r"(?<![\w.])(?:\d+(?:\.\d+)?|\.\d+)\s*(?:cm|mm|rad|centimeters?|radians?)\b", re.IGNORECASE
)


def template_violations(text):
    visible = _visible(text)
    return [name for name, pattern in _TEMPLATE.items() if pattern.search(visible)]


def contains_template_jargon(text):
    return bool(template_violations(text))


def empty_receipt_claim(text, *, has_history, has_feedback):
    return not has_history and not has_feedback and bool(_EMPTY_RECEIPT.search(_visible(text)))


def validate_forward_think(text, *, has_history, has_feedback, actions):
    """Deterministic structural checks. Visual evidence still needs independent review."""
    if contains_private(text):
        raise ValueError("Remove private identifiers or invalid tags")
    if violations := template_violations(text):
        raise ValueError("Describe the physical situation directly. Remove " + ", ".join(violations))
    visible = _visible(text).strip()
    if len(re.split(r"\n\s*\n", visible)) > 3:
        raise ValueError("Use one to three natural paragraphs")
    if empty_receipt_claim(visible, has_history=has_history, has_feedback=has_feedback):
        raise ValueError("No history or Feedback was provided. Omit the fault or receipt claim")
    if has_feedback and (not _DIAGNOSIS.search(visible) or _EMPTY_RECEIPT.search(visible)):
        raise ValueError("Diagnose the failed, stalled or interrupted motion in Feedback")
    rotates = any(
        {"roll", "pitch", "yaw"}.intersection(part) for action in actions for part in action.values()
    )
    if not rotates and _WRIST_RULE.search(visible):
        raise ValueError("Omit the wrist attitude rule when no rotation is commanded")
    if not _PHYSICAL.search(visible) or not _QUANTITY.search(visible):
        raise ValueError("Ground the object or contact in a numeric measurement with units (cm or rad)")


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


TROSSEN_CAMERAS = {
    "cam_high": "fixed high front-overhead camera; +x points toward the top/depth of the image, "
    "+y (left arm side) points toward image-left, -y (right arm side) points toward image-right",
    "cam_low": "fixed low front camera looking along +x; +y (left arm side) points toward image-left, "
    "-y (right arm side) points toward image-right, +z points image-up",
    "cam_left_wrist": "moving wrist camera mounted on the left gripper",
    "cam_right_wrist": "moving wrist camera mounted on the right gripper",
}


def protocol_for(mode, limit, include_subtask=True, *, version=VERSION, profile=None):
    if isinstance(profile, EefDeltaProtocol):
        return profile
    if profile is not None:
        return profile.protocol(mode, limit, include_subtask, version=version)
    if version not in (LEGACY_DISTILL, LEGACY_V1, VERSION):
        raise ValueError("Unknown generation version")
    return EefDeltaProtocol(
        embodiment="FineART Trossen dual-arm robot",
        frame=(
            "Both arms share a right-handed world frame in cm with +z up and the tabletop at z=0. "
            "The right arm base is at (0, 0, 0) cm and the left arm base is at (0, 91.5, 0) cm. "
            "+x points forward into the workspace away from the front cameras; +y points left across "
            "the table from the right base (y=0) toward the left base (y=91.5)."
        ),
        reference_point=(
            "Each pose is measured at the arm's ee_gripper_link near the jaw grasp center. "
            "Each arm has 62.5 cm radial reach from its base."
        )
        if version == VERSION
        else (
            "Each pose is measured at the arm's ee_gripper_link near the jaw grasp center "
            "(tabletop grasps are typically around z=2.2 to 2.8 cm; safe clearance above bin/tray rims "
            "is z>=14 cm). Full jaw aperture width is 0 (closed) to 8.8 cm (open). Keep per-step arm "
            "translations moderate (typically <=10 cm per axis) within each base's 62.5 cm radial reach. "
            "At the initial wrist attitude (roll near 0, pitch near 0.23, yaw near -1.31 left / +1.31 right), "
            "both 6-DoF grippers already point inward-downward ready for tabletop grasping, cabinet bracing, "
            "and bin placement. Omit roll, pitch, and yaw (or keep total rotation adjustments within "
            "+-0.10 rad), because large world-axis pitch/roll rotations exceed the 6-DoF wrist kinematic "
            "manifold and trigger IK rejection." + (GRASP_GUIDANCE if version == LEGACY_V1 else "")
        ),
        cameras=TROSSEN_CAMERAS,
        action_mode="fast" if mode == "action" else mode,
        max_steps_per_turn=limit,
        include_subtask=include_subtask,
    )


_SLOW_START = (
    "\nUse substantive multi-step English reasoning (at least 120 characters). Align both exterior "
    "and wrist views with measured cm and rad. If there is a receipt, compare the executed prefix "
    "with the new poses and widths, diagnose what stopped or slipped and change the next action. "
    "Consider collision at the midline, clearance above rims, synchronized level lifting and bracing "
    "before pulling when relevant. Reject unsafe alternatives. Trace each step numerically from the "
    "previous physical state through completion of the current subtask. Check positive opening and "
    "negative closing and distinguish commands from measured changes. A hold takes one cycle. "
    "Per axis use at most 30 cm or pi/2 rad. Preserve grip by omitting unchanged parts. "
)
_LEGACY_WRIST = (
    "Keep the initial inward-downward 6-DoF wrist attitude. Omit roll, pitch, and yaw or check "
    "that total rotation adjustments stay within +-0.10 rad to avoid IK rejection. "
)
SLOW_END = (
    "Round predicted changes to tenths of a cm, half away from zero. Never include angles in outcomes. "
    "Do not stop automatically at contact if the remaining geometry is clear."
)


LEGACY_SLOW = _SLOW_START + _LEGACY_WRIST + SLOW_END
SLOW = _SLOW_START + GRASP_GUIDANCE.strip() + " " + SLOW_END


def public_measurement(state, *, arms=("left", "right"), width_cm=8.8, profile=None):
    if profile is not None:
        arms, width_cm = profile.arms, profile.width_cm
    result = {}
    for side in arms:
        arm, gripper = source_part_keys(side)
        for part, keys in (
            (arm, ("x", "y", "z", "roll", "pitch", "yaw")),
            (gripper, ("width",)),
        ):
            result[part] = {}
            for axis in keys:
                value = state[part][axis]
                if type(value) not in (float, int) or not math.isfinite(value):
                    raise ValueError("Invalid physical measurement")
                if axis == "width" and not 0 <= value <= width_cm:
                    raise ValueError("Width outside physical range")
                result[part][axis] = round(value, 2 if axis in ("roll", "pitch", "yaw") else 1)
    return result


def public_user(instruction, state, history, feedback, *, profile=None):
    if (
        not instruction.strip()
        or contains_private(instruction)
        or "<" in instruction
        or "Feedback:" in instruction
    ):
        raise ValueError("Invalid public task")
    user = f"TASK\n{instruction}\n"
    if history:
        user += "\nExecuted prefix (oldest first)\n" + compact(history) + "\n"
    user += "\n" + compact(public_measurement(state, profile=profile))
    if receipt := feedback_for_next_turn(feedback, profile=profile):
        user += "\nFeedback: " + compact(receipt)
    return user


def messages(
    instruction,
    state,
    history,
    feedback,
    mode,
    limit,
    *,
    slow=True,
    include_subtask=True,
    version=VERSION,
    profile=None,
):
    protocol = protocol_for(mode, limit, include_subtask, version=version, profile=profile)
    system = protocol.render_system(think_mode=ThinkMode.SLOW_FREE if slow else ThinkMode.FAST)
    if slow and version != VERSION:
        system += _LEGACY_SYSTEM + (LEGACY_SLOW if version == LEGACY_DISTILL else SLOW)
    user = public_user(instruction, state, history, feedback, profile=protocol)
    user += "\n\nThe current camera frames follow. " + protocol.instruction
    if mode == "adaptive":
        user += " Use action for exactly one step and actions for two or more."
    user += "".join(f"[{name}]<image>" for name in protocol.cameras)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def validate_feedback(receipt, *, profile=None):
    return validate_execution_feedback(receipt, arms=profile.arms if profile else ("left", "right"))


def feedback_for_next_turn(receipt, *, profile=None):
    receipt = validate_feedback(receipt, profile=profile)
    return receipt if receipt.get("status") in ("partial", "stalled", "error") else {}


def parse_teacher_reply(
    text,
    *,
    request_mode="adaptive",
    max_steps_per_turn=24,
    include_subtask=True,
    version=VERSION,
    has_history=False,
    has_feedback=False,
    profile=None,
):
    """Validate original bytes, never canonicalize a teacher's numeric literals."""
    protocol = protocol_for(
        request_mode, max_steps_per_turn, include_subtask, version=version, profile=profile
    )
    if not isinstance(text, str) or not re.fullmatch(r"<think>.+?</think>\n\n\{[^\r\n]+\}", text, re.DOTALL):
        raise ValueError("Expected one thinking block, blank line and single-line JSON")
    batch = protocol.parse_response(text, think_mode=ThinkMode.SLOW_FREE)
    reason = batch.reasoning
    if (
        contains_private(text)
        or contains_private(batch.progress or "")
        or re.search(r"</?think\b", reason, re.IGNORECASE)
    ):
        raise ValueError("Private information or invalid tags")
    # A structural floor, not a claim to judge the correctness of a physical argument.
    words = set(re.findall("[a-z]+", reason.lower()))
    grounded = re.search(
        r"cm\b|rad\b|\b(?:left|right|grip|gripper|wrist|arm|height|clearance|width|jaw|pose|contact|"
        r"reach|rotation|lift|slip|collision|distance|position|aperture|finger|x|y|z)\b",
        reason,
        re.IGNORECASE,
    )
    if not grounded or len(reason) < 120 or len(words) < 15:
        raise ValueError("Expected substantive English geometric and causal reasoning")
    body = text.split("</think>\n\n", 1)[1]
    obj = json.loads(body)
    kind = next(reversed(obj))
    actions, predicted = [obj[kind]], None
    if kind == "actions":
        actions = obj[kind]
        if request_mode == "adaptive" and len(actions) == 1:
            raise ValueError("Adaptive single steps must use action")
    elif kind == "rollout":
        actions = [p["action"] for p in obj[kind]]
        predicted = [p["outcome"] for p in obj[kind]]
    if version == VERSION:
        if contains_template_jargon(batch.progress or ""):
            raise ValueError("Use a natural subtask without template language")
        validate_forward_think(reason, has_history=has_history, has_feedback=has_feedback, actions=actions)
    if any(not fields or 0 in fields.values() for action in actions for fields in action.values()):
        raise ValueError("Omit zero increments and unchanged parts")
    return {
        "raw_text": text,
        "subtask": batch.progress,
        "kind": kind,
        "actions": actions,
        "predicted_outcomes": predicted,
    }
