"""Post-action measurements and review routing. Never used to build prompts or labels.

Covered records have an existing source annotation, comparable simulator
states or an attributable later observation. None implies approval, physical
success or a verified cause.
"""

import math

from wmllm.workflow.native.motion import displacement, residual, waypoints

from .records import public


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def vector(values, length):
    return isinstance(values, list) and len(values) == length and all(map(number, values))


def valid_pose(actual):
    return (isinstance(actual, dict) and actual.keys() == {"left", "right"}
            and all(vector(v, 7) for v in actual.values()))


def complete_views(row):
    expected = row.get("expected_views")
    return (isinstance(expected, list) and all(isinstance(x, str) for x in expected)
            and sorted(expected) == sorted(row["before"]["images"]))


def retrospective(value):
    """Only count usable public text as an existing retrospective."""
    try:
        text = public(value)
    except ValueError:
        return None
    if text.casefold() not in {"unknown", "none", "null", "n/a", "-", "未知", "无", "未标注"}:
        return text


def source_annotation(row):
    """A retrospective written with access to later frames, never a blind label."""
    raw_retro = row.get("transition_reasoning")
    if not raw_retro and isinstance(row.get("result"), dict):
        raw_retro = row["result"].get("transition_reasoning")
    present = bool(retrospective(raw_retro))
    outcome = row["result"].get("outcome")
    return {"has_retrospective": present, "outcome": outcome if isinstance(outcome, str) else None}


def positions(state):
    objects = state.get("objects") if isinstance(state, dict) else None
    if not isinstance(objects, list) or not objects:
        return None
    result = {}
    for obj in objects:
        name = obj.get("name") if isinstance(obj, dict) else None
        if not isinstance(name, str) or not name or name in result or not vector(obj.get("pos_cm"), 3):
            return None
        result[name] = obj["pos_cm"]
    return result


def sim_evidence(row, record, facts, reasons):
    # The skill rollout in row["after_state"] can differ from the executed EE replay.
    before, after = row["before_state"], record["measured_state"]
    for field in ("requested_steps", "executed_steps", "task_success", "error"):
        facts[field] = record[field]
    if record["error"]:
        error = str(record["error"]).lower()
        reasons.append("collision" if "collision" in error else "execution_error")
    if record["executed_steps"] < record["requested_steps"]:
        reasons.append("partial_execution")
    success = record["task_success"]
    if type(success) is not bool:
        reasons.append("missing_simulator_result")
    elif (record["branch_type"], success) in (("nominal", False), ("counterfactual", True)):
        reasons.append("unexpected_result")

    start, end = positions(before), positions(after)
    if not start or not end or start.keys() != end.keys():
        reasons.append("unmatched_object_positions")
    else:
        facts["object_delta_cm"] = {
            name: [round(b - a, 6) for a, b in zip(pos, end[name])] for name, pos in start.items()
        }
    for when, state in (("before", before), ("after", after)):
        if not isinstance(state, dict) or not isinstance(state.get("relations"), list):
            reasons.append(f"missing_relations_{when}")
        else:
            facts[f"relations_{when}"] = state["relations"]


def online_evidence(row, record, facts, reasons):
    before, after, receipt = row["before"], row["after"], row["feedback"]
    for field in ("error", "warning", "failure_evidence", "calibration_alert"):
        if receipt.get(field):
            reasons.append("execution_error" if field == "error" else field)
    if not complete_views(row):
        reasons.append("missing_views")
    opening = row.get("opening_mm")
    if not valid_pose(before.get("actual")) or not valid_pose(after.get("actual")):
        reasons.append("missing_pose")
    else:
        facts["delta_mm"] = displacement(before["actual"], after["actual"])
        if number(opening) and opening > 0:
            action = row["decision"]["action"].strip()
            try:
                points = waypoints(action.removeprefix("ptp ").removeprefix("line "), before["grip"], opening)
            except ValueError:
                reasons.append("unknown_target")
            else:
                # Compare only specified final xyz targets. A tolerance for triage,
                # never a task grading rule. Even small requested changes can stall.
                errors = facts["target_error_mm"] = residual(points, after["actual"])
                if any(e and (e > 2 or not d) for side in errors
                       for e, d in zip(errors[side], facts["delta_mm"][side])):
                    reasons.append("target_mismatch")
    grip = after.get("grip")
    if (not number(opening) or opening <= 0 or row.get("gripper_measurement") not in ("single_finger", "total_opening")
            or not isinstance(grip, dict) or grip.keys() != before["grip"].keys()
            or not all(map(number, grip.values()))):
        reasons.append("missing_gripper_readings")

    contacts = receipt.get("contacts")
    if not isinstance(contacts, dict):
        if grip != before["grip"]:
            reasons.append("missing_contacts")
        return
    # The bounds do not imply continuous contact. Keep full intervals in the receipt.
    first = facts["first_contact_step"] = {}
    last = facts["last_contact_step"] = {}
    for name, spans in contacts.items():
        if not spans:
            continue
        if (not isinstance(spans, list) or any(
                not vector(span, 2) or not before["step"] < span[0] <= span[1] <= after["step"]
                for span in spans)):
            reasons.append("invalid_contact_interval")
            continue
        first[name] = min(span[0] for span in spans)
        last[name] = max(span[1] for span in spans)
    if any(name.startswith("arm_") for name in last):
        reasons.append("arm_contact")
    if any(name.endswith(("_both_pads", "_pad_item")) and step < after["step"]
           for name, step in last.items()):
        reasons.append("contact_ended")


def evidence(row, record, following=None):
    """One row per source record, even if two records share the same question."""
    source = record["source"]
    facts, reasons = {}, []
    item = {"source": source, "row_sha256": record["row_sha256"],
            "input_id": record["inputs"]["posthoc"], "facts": facts, "reasons": reasons}
    if source == "real":
        facts.update(start_frame=record["frame"], action_end_frame=row["result"]["action_end_frame"],
                     confirmed_frame=record["confirmed_frame"])
        facts["observed_delta_mm"] = {
            e["id"]: v for e in row["action"]["effectors"]
            if vector(v := e["parameters"].get("observed_translation_delta_mm"), 3)
        }
        annotation = item["source_annotation"] = source_annotation(row)
        if not annotation["has_retrospective"]:
            reasons.append("language_gap")
        elif annotation["outcome"] != "succeeded":
            reasons.append("source_outcome_review")
    elif source == "trajectory":
        for key in ("environment", "start_step", "end_step", "executed"):
            if key in record:
                facts[key] = record[key]
        feedback = record.get("feedback", {})
        if "ticks" in feedback:
            facts["ticks"] = feedback["ticks"]
        item["source_annotation"] = {"has_retrospective": "retrospective" in record}
        if record["start_step"] == record["end_step"]:
            return dict(item, status="nonmotion", reasons=["not_executed"])
        if "retrospective" not in record:
            reasons.append("language_gap")
        if feedback.get("error"):
            reasons.append("execution_error")
    elif source == "sim":
        if not record["executed_steps"]:
            return dict(item, status="nonmotion", reasons=["not_executed"], facts={"executed_steps": 0})
        sim_evidence(row, record, facts, reasons)
    else:
        facts.update(start_step=row["before"]["step"], end_step=record["end_step"], ticks=row["feedback"]["ticks"])
        if not row["executed"]:
            reason = ("preview" if record["preview"] else "stop" if row["decision"]["action"].strip() == "stop"
                      else "rejected" if row["feedback"]["error"] else "not_executed")
            return dict(item, status="nonmotion", reasons=[reason])
        # online_packet has checked continuity and that the next model request
        # includes the exact end views. Only reference its public observation.
        if following and following.get("captured_request_id") and "posthoc" in following["inputs"]:
            item["next_row_sha256"] = following["row_sha256"]
        else:
            reasons.append("missing_next_observation")
        online_evidence(row, record, facts, reasons)
    return dict(item, status="review" if reasons else "covered")
