"""Forward-only v4 generation contracts. Shared public request format, without a simulator or live client."""

from __future__ import annotations

import base64
import re
from decimal import ROUND_HALF_UP, Decimal

from wmllm.agent.backends import InvokeRequest
from wmllm.api.types import CameraFrame, ThinkMode

from ..core.codec import sha256_hex
from ..sft_assembly import assemble_posthoc_sft_example, posthoc_examples
from ..sim_adapters import DEFAULT_ENV, adapter_for, check_layouts, get_sim_adapter
from .forward import (
    CATEGORIES,
    CHECKPOINTS,
    GRASP_GUIDANCE,
    HOLDOUT,
    INTERVENTIONS,
    LEGACY,
    LEGACY_DISTILL,
    LEGACY_SLOW,
    LEGACY_V1,
    REASONING_VERSION,
    RECOVERIES,
    SLOW,
    SLOW_END,
    STARTS,
    VERSION,
    compact,
    contains_private,
    contains_template_jargon,
    empty_receipt_claim,
    feedback_for_next_turn,
    messages,
    parse_teacher_reply,
    protocol_for,
    public_measurement,
    public_user,
    template_violations,
    validate_feedback,
    validate_forward_think,
)

# Stable import surface for workers, offline readers and historical generation clients.
__all__ = [
    "CATEGORIES",
    "CHECKPOINTS",
    "GRASP_GUIDANCE",
    "HOLDOUT",
    "INTERVENTIONS",
    "LEGACY",
    "LEGACY_DISTILL",
    "LEGACY_SCHEMA",
    "LEGACY_SLOW",
    "LEGACY_TRANSPORT",
    "LEGACY_V1",
    "REASONING_VERSION",
    "RECOVERIES",
    "REPLY_SCHEMA",
    "RETHINK_SCHEMA",
    "RETHINK_TRANSPORT",
    "SLOW",
    "STARTS",
    "TEACHER_GUIDANCE",
    "THINK_FIELDS",
    "TRANSPORT",
    "VERSION",
    "assemble_posthoc_sft_example",
    "build_rethink_request",
    "check_layouts",
    "classify_trajectory",
    "compact",
    "contains_private",
    "contains_template_jargon",
    "correction_request",
    "empty_receipt_claim",
    "executed_prefix",
    "feedback_for_next_turn",
    "frame_hashes",
    "manifest_version",
    "measured_outcome",
    "messages",
    "natural_reply",
    "paired_success",
    "parse_teacher_reply",
    "posthoc_examples",
    "prediction_metrics",
    "protocol_for",
    "public_measurement",
    "public_request",
    "public_user",
    "request_identity",
    "rethink_inputs",
    "revision_identity",
    "template_violations",
    "validate_feedback",
    "validate_forward_think",
]


def manifest_version(manifest):
    # The original pilot predates an explicit version field.
    version = manifest.get("version", manifest.get("request_version", LEGACY))
    if version not in (VERSION, LEGACY_V1, LEGACY_DISTILL):
        raise ValueError("Unknown generation manifest version")
    return version


def request_identity(settings, layout, episode_id, version):
    identity = version, settings["model"], settings["effort"], settings.get("endpoint"), layout, episode_id
    return identity + _profile_identity(settings)


def _profile_identity(record):
    profile = adapter_for(record)
    if profile.env_id == DEFAULT_ENV:
        return ()
    return profile.env_id, profile.fingerprint(record)


THINK_FIELDS = (
    "state_and_feedback_check",
    "counterfactual_risk_analysis",
    "step_by_step_rollout",
    "horizon_decision",
)
TEACHER_GUIDANCE = """
Write substantive natural English physical reasoning (at least 120 characters) in one to three
paragraphs shaped by this scene. Weave together the relevant evidence without headings, a fixed
sequence of fields, numbered states or steps, camera narration, protocol commentary or stock endings.
Only when there is an executed prefix or abnormal Feedback, briefly reconcile actual progress with
the measurement. Diagnose any rejected or stalled motion, including the affected arm or step count.
Otherwise say nothing about receipts or lack of errors.
Describe the objects, their relative positions and what supports them directly. Relate both hands'
measured poses and apertures to alignment, contact, grip or bracing. Respect occlusion and uncertainty
about seating depth. A jaw closing on the table alone does not establish load-bearing retention.
Explain the intent and coordinated motion using relevant numbers in cm or rad, accumulated travel,
clearance or target opening. Group repeated increments. Skip wrist rules for pure translations.
Explain the physical constraint behind the order and what change would show it worked, such as
continuous pressure preventing cabinet slip, release before withdrawal, balanced lifting or height
above a rim before crossing. Never claim unobserved success or recite a need for another observation.
"""
TRANSPORT = (
    '\nReturn exactly {"think": string, "action_json": string}. '
    'Write 1 to 3 paragraphs (at least 120 characters) of grounded English physical reasoning '
    'inside "think". Omit only the <think> and </think> XML tags. Never leave "think" empty. '
    "Use the requested single-line compact control JSON as the second string."
)
RETHINK_TRANSPORT = (
    "\nThe supplied control is fixed. Explain its intended physical effects from current evidence. "
    'Any predicted changes are hypotheses. Return only {"think": string}, without tags or control JSON.'
)


def _schema(*keys):
    return {
        "type": "object",
        "properties": {key: {"type": "string"} for key in keys},
        "required": list(keys),
        "additionalProperties": False,
    }


REPLY_SCHEMA = _schema("think", "action_json")
RETHINK_SCHEMA = _schema("think")
LEGACY_SCHEMA = _schema(*THINK_FIELDS, "action_json")


LEGACY_TRANSPORT = (
    "\nFor transport return one JSON object with exactly five nonempty string fields in this order. "
    "Write one English paragraph in each of the first four fields. Omit <think> and </think> tags.\n"
    '1. "state_and_feedback_check" Align all four views with measured arm poses (cm, rad) and jaw '
    "widths (cm). If an executed prefix or Feedback is present, diagnose discrepancies between "
    "expected and measured motion.\n"
    '2. "counterfactual_risk_analysis" Test and rule out at least one physical failure, such as '
    "sliding the cabinet by pulling without bracing it, striking a rim during low travel, tipping "
    "a load with an uneven lift, or dragging a block by withdrawing before release.\n"
    '3. "step_by_step_rollout" Starting at S0, compute coordinates and jaw widths for S1 through SK '
    "from each preceding state. Check the signs and units of every change.\n"
    '4. "horizon_decision" Explain why these K steps complete the current subtask or why a new '
    "observation is necessary at this point.\n"
    '5. "action_json" Encode only the requested single-line compact control JSON object as a string. '
    "Use no code fences or extra text."
)


def executed_prefix(turns, *, profile=None):
    """Never echo a rejected target, an unexecuted suffix, reasoning or a prediction."""
    history = []
    protocol = (profile or get_sim_adapter()).protocol("actions", 24, False)
    for row in turns:
        actions = [r["action"] for r in row["execution"]["step_records"] if r["advanced"] is True]
        if actions:
            obj = {"actions": actions}
            protocol.parse_response(compact(obj))
            history.append(obj)
    return history


def _wire_messages(user, limit, include_subtask, developer, profile):
    system = profile.protocol("actions", limit, include_subtask).render_system(think_mode=ThinkMode.SLOW_FREE)
    guidance = TEACHER_GUIDANCE
    if profile.env_id == DEFAULT_ENV:
        guidance += GRASP_GUIDANCE
    elif len(profile.arms) == 1:
        guidance = guidance.replace(
            "both hands'\nmeasured poses and apertures", "the measured wrist pose and aperture"
        )
    return [
        {"role": "system", "content": system + guidance},
        {"role": "developer", "content": developer},
        {"role": "user", "content": user},
    ]


def _camera_frames(frames, profile):
    if frames.keys() != profile.cameras.keys():
        raise ValueError("Missing camera evidence or unexpected camera")
    for name in profile.cameras:
        data = frames[name]
        if not isinstance(data, str) or not data:
            raise ValueError("Missing camera evidence")
        mime = "image/png" if data.startswith("iVBORw0KGgo") else "image/jpeg"
        yield CameraFrame(name, image_base64=data, mime_type=mime)


def public_request(
    instruction,
    observation,
    history,
    feedback,
    *,
    mode,
    limit,
    effort,
    include_subtask=True,
    version=VERSION,
    profile=None,
):
    """Single source for generation and independent, byte-exact audit reconstruction."""
    profile = profile or get_sim_adapter()
    args = (instruction, observation["state"], history, feedback)
    prompt = messages(
        *args,
        mode,
        limit,
        include_subtask=include_subtask,
        version=version,
        profile=profile,
    )
    fast = messages(
        *args,
        "rollout",
        limit,
        slow=False,
        include_subtask=include_subtask,
        version=version,
        profile=profile,
    )
    frames = tuple(_camera_frames(observation["frames"], profile))
    if version == VERSION:
        wire = _wire_messages(
            prompt[1]["content"], limit, include_subtask, SLOW_END.strip() + TRANSPORT, profile
        )
    else:
        wire = [dict(prompt[0], content=prompt[0]["content"] + LEGACY_TRANSPORT), prompt[1].copy()]
    request = InvokeRequest(
        messages=wire,
        frames=frames,
        schema=REPLY_SCHEMA if version == VERSION else LEGACY_SCHEMA,
        schema_name="distill_control" if version == LEGACY_DISTILL else "generate_control",
        effort=effort,
    )
    return request, prompt, fast


def revision_identity(settings, row):
    return (
        REASONING_VERSION,
        settings["model"],
        settings["effort"],
        settings.get("endpoint"),
        row["episode_id"],
        row["turn"],
    ) + _profile_identity(row)


def frame_hashes(frames, *, profile=None):
    profile = profile or get_sim_adapter()
    return [sha256_hex(base64.b64decode(frames[name], validate=True)) for name in profile.cameras]


def rethink_inputs(rows):
    """Only expose the causal prefix, current public evidence and original control bytes."""
    prior = []
    for row in rows:
        if prior and row["episode_id"] != prior[-1]["episode_id"]:
            prior = []
        if row["supervision"]["loss"] is True:
            observation = row["observation"]
            profile = adapter_for(row)
            yield (
                row,
                {
                    "instruction": row["instruction"],
                    "state": public_measurement(observation["state"], profile=profile),
                    "profile": profile,
                    "frames": {name: observation["frames"][name] for name in profile.cameras},
                    "history": executed_prefix(prior, profile=profile),
                    "feedback": feedback_for_next_turn(row["feedback_in"], profile=profile),
                    "fixed_action_json": row["teacher_reply"]["raw_text"].partition("</think>\n\n")[2],
                    "mode": row["request_mode"],
                    "limit": row["max_steps_per_turn"],
                    "include_subtask": row["include_subtask"],
                },
            )
        prior.append(row)


def build_rethink_request(
    instruction,
    state,
    frames,
    history,
    feedback,
    fixed_action_json,
    *,
    mode,
    limit,
    effort,
    include_subtask=True,
    profile=None,
):
    """Never accept a ledger row or a source answer as a request argument."""
    from wmllm.agent.backends.invoke import validate_request_messages_and_frames

    profile = profile or get_sim_adapter()
    protocol = profile.protocol(mode, limit, include_subtask)
    protocol.parse_response(fixed_action_json)
    if contains_private(fixed_action_json):
        raise ValueError("Private control")
    for prefix in history:
        profile.protocol("actions", 24, False).parse_response(compact(prefix))
    user = public_user(instruction, state, history, feedback, profile=profile)
    user += "\n\nFixed control (explain only)\n" + fixed_action_json + "\n"
    user += "".join(f"[{name}]<image>" for name in profile.cameras)
    request = InvokeRequest(
        messages=_wire_messages(user, limit, include_subtask, RETHINK_TRANSPORT.strip(), profile),
        frames=tuple(_camera_frames(frames, profile)),
        schema=RETHINK_SCHEMA,
        schema_name="rethink_control",
        effort=effort,
    )
    validate_request_messages_and_frames(request)
    return request


def correction_request(request, rejection, retry):
    from dataclasses import replace

    if rejection == "Empty think field":
        rejection = (
            'The "think" JSON string was empty; write 1 to 3 paragraphs (at least 120 characters) '
            'of grounded English physical reasoning inside "think" (without <think> tags)'
        )
    correction = (
        f"\nCorrection {retry} from this identical observation. {rejection}. Follow the response schema."
    )
    return replace(
        request,
        messages=[
            dict(msg, content=msg["content"] + correction) if msg["role"] == "user" else msg
            for msg in request.messages
        ],
    )


def natural_reply(
    data, *, mode, limit, include_subtask, has_history, has_feedback, fixed_action_json=None, profile=None
):
    fields = {"think"} if fixed_action_json is not None else {"think", "action_json"}
    if (
        not isinstance(data, dict)
        or data.keys() != fields
        or not all(isinstance(v, str) for v in data.values())
    ):
        raise ValueError("Expected only string fields " + ", ".join(sorted(fields)))
    reason = data["think"].strip().removeprefix("<think>").removesuffix("</think>").strip()
    if not reason:
        raise ValueError("Empty think field")
    control = fixed_action_json if fixed_action_json is not None else data["action_json"].strip()
    return parse_teacher_reply(
        f"<think>\n{reason}\n</think>\n\n{control}",
        request_mode=mode,
        max_steps_per_turn=limit,
        include_subtask=include_subtask,
        has_history=has_history,
        has_feedback=has_feedback,
        profile=profile,
    )


def measured_outcome(before, after):
    """Difference of unrounded adjacent measurements, including contact residuals."""
    result = {}
    for part, fields in before.items():
        for axis in ("width",) if part == "gripper" or part.endswith("_gripper") else ("x", "y", "z"):
            delta = Decimal(str(after[part][axis])) - Decimal(str(fields[axis]))
            value = delta.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
            if value:
                result.setdefault(part, {})[axis] = float(value)
    return result


def prediction_metrics(predicted, measured, *, profile=None):
    if predicted is None:
        return None
    if not predicted or len(predicted) != len(measured):
        raise ValueError("Missing paired prediction or measurement")
    errors, directions = [], []
    tolerant = True
    for pred, actual in zip(predicted, measured):
        for point in (pred, actual):
            validate_feedback(
                {
                    "status": "ok",
                    "planned_steps": 1,
                    "executed_steps": 1,
                    "skipped_steps": 0,
                    "measured_outcome": point,
                },
                profile=profile,
            )
        for part in pred.keys() | actual.keys():
            a, b = pred.get(part, {}), actual.get(part, {})
            for key in a.keys() | b.keys():
                x, y = a.get(key, 0), b.get(key, 0)
                error = round(abs(x - y), 10)
                errors.append(error)
                small, large = sorted((abs(x), abs(y)))
                reversal = small >= 0.3 and x * y < 0
                if large >= 0.3:
                    missed = small == 0 and large >= 0.5
                    directions.append(not reversal and not missed)
                # A missed direction is diagnostic. Only a significant reversal vetoes
                # a small residual. Extra contact tolerance requires same-sign jaw travel.
                limit = 1.0
                if key == "width":
                    limit = 2.0 if x * y > 0 else 1.2
                if reversal or error > limit:
                    tolerant = False
    maximum = max(errors, default=0.0)
    return {
        "exact_0p1cm_match": predicted == measured,
        "tolerant_match": tolerant,
        "max_abs_error_cm": maximum,
        "direction_match_rate": sum(directions) / len(directions) if directions else 1.0,
    }


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def paired_success(pair):
    from wmllm.dataset.cot.forks import trossen_snapshot_hash

    if not isinstance(pair, dict) or not all(isinstance(pair.get(k), dict) for k in "ABRC"):
        return False
    a, b, r, c = (pair[k] for k in "ABRC")
    try:
        f_hash = trossen_snapshot_hash(pair["canonical_snapshot"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    stop = r.get("end_state_hash")
    if not (
        a.get("task_success") is True
        and a.get("error_code", False) is None
        and _hash(a.get("start_state_hash"))
        and _hash(a.get("end_state_hash"))
        and a["start_state_hash"] != a["end_state_hash"]
        and f_hash == pair.get("f_hash") == b.get("start_state_hash") == r.get("start_state_hash")
        and b.get("task_success") is False
        and b.get("error_code", False) is None
        and _hash(b.get("end_state_hash"))
        and b["end_state_hash"] != f_hash
        and _hash(b.get("remaining_plan_id"))
        and r.get("stage_goal_met") is True
        and _hash(stop)
        and stop != f_hash
        and c.get("task_success") is True
        and c.get("error_code", False) is None
        and stop == c.get("start_state_hash")
        and _hash(c.get("end_state_hash"))
    ):
        return False
    if c.get("mode") == "teacher_end_to_end":
        return c.get("remaining_plan_id", False) is None and c["end_state_hash"] == stop
    return (
        c.get("mode") == "paired_recovery"
        and b["remaining_plan_id"] == c.get("remaining_plan_id")
        and c["end_state_hash"] != stop
    )


def classify_trajectory(turns):
    """Set loss masks only after the terminal verdict. Failed prefixes remain context."""
    first, last = turns[0], turns[-1]
    profile = adapter_for(first)
    start = first["start"]
    success = last["execution"].get("task_success") is True
    reasons = []
    if not success:
        reasons.append("task_failed")
    if start == "failure_recovery":
        pair = last["execution"].get("pair")
        if not paired_success(pair) or pair["f_hash"] != first.get("start_state_hash"):
            reasons.append("unverified_recovery")
    corrected = False
    expected_feedback = {}
    for index, row in enumerate(turns):
        run, teacher = row["execution"], row.get("teacher_reply")
        receipt = validate_feedback(run.get("feedback"), profile=profile)
        incoming = validate_feedback(row.get("feedback_in"), profile=profile)
        if incoming != expected_feedback:
            reasons.append("feedback_mismatch")
        expected_feedback = feedback_for_next_turn(receipt, profile=profile)
        complete = bool(receipt and receipt["status"] == "ok" and teacher and not row.get("injected_fault"))
        if complete and incoming and incoming["status"] != "ok" and index:
            corrected = True
        if row.get("error"):
            reasons.append(row["error"])
        metrics = None
        if (
            complete
            and teacher["predicted_outcomes"] is not None
            and (len(run.get("measured_outcomes", [])) != len(teacher["predicted_outcomes"]))
        ):
            reasons.append("missing_measurements")
        elif teacher and teacher["predicted_outcomes"] is not None and run.get("measured_outcomes"):
            actual = run["measured_outcomes"]
            metrics = prediction_metrics(
                teacher["predicted_outcomes"][: len(actual)], actual, profile=profile
            )
            if not metrics["tolerant_match"]:
                reasons.append("prediction_deviation")
        row["prediction_metrics"] = metrics
        row["eligibility"] = {
            "strict_rollout_pass": bool(complete and metrics and metrics["exact_0p1cm_match"]),
            "tolerant_rollout_pass": bool(complete and metrics and metrics["tolerant_match"]),
        }
        row["supervision"] = {"loss": complete}
    if not last["supervision"]["loss"]:
        reasons.append("no_complete_final_turn")
    if start == "feedback_self_correction" and not (first.get("injected_fault") and corrected):
        reasons.append("missing_correction")
    subtype = None
    if reasons:
        category = CATEGORIES[3]
    elif start == "failure_recovery":
        category, subtype = CATEGORIES[2], RECOVERIES[0]
    elif corrected:
        category, subtype = CATEGORIES[2], RECOVERIES[1]
    else:
        category = CATEGORIES[int(start == "checkpoint_takeover")]
    for row in turns:
        row.update(
            source_task_family=first["scenario"], trajectory_category=category, trajectory_subcategory=subtype
        )
        row["eligibility"].update(accepted=not reasons, reasons=sorted(set(reasons)))
        row["supervision"]["loss"] &= not reasons
    return category
