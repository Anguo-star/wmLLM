"""Action, observation and shared boundary request schemas and prompts."""

from __future__ import annotations

import copy
from typing import Any

from wmllm.dataset.cot.core.contracts import FINEART_APERTURE_GRADES


def build_action_cot_schema(
    embodiment_cfg: dict[str, Any], *, include_rationale: bool = False
) -> dict[str, Any]:
    """Build dynamic cross-embodiment JSON Schema matching `ljx` v1.3 without hardcoded dual-arm or millimeter assumptions."""
    arms = list(embodiment_cfg.get("arms") or ["left", "right"])
    calibrated = bool(embodiment_cfg.get("calibrated_aperture", False))

    gripper_props: dict[str, Any] = {
        "opening_state": {
            "type": "string",
            "enum": ["closed", "partially_open", "open", "uncertain"],
        },
        "holding": {"type": ["string", "null"]},
        "contact_state": {
            "type": "string",
            "enum": [
                "no_contact",
                "part_contact",
                "stable_grasp",
                "slipping",
                "uncertain",
            ],
        },
    }
    gripper_req = ["opening_state", "holding", "contact_state"]
    if calibrated:
        gripper_props["carriage_mm"] = {"type": "number"}
        gripper_props["aperture_grade"] = {
            "type": "string",
            "enum": list(FINEART_APERTURE_GRADES),
        }
        gripper_req.extend(["carriage_mm", "aperture_grade"])

    gripper_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": gripper_req,
        "properties": gripper_props,
    }
    grippers_map_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": arms,
        "properties": {arm: gripper_schema for arm in arms},
    }
    object_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["id", "state", "held_by", "supported_by", "contact_note"],
        "properties": {
            "id": {"type": "string", "minLength": 2},
            "state": {"type": "string", "minLength": 3},
            "held_by": {"type": ["string", "null"]},
            "supported_by": {"type": ["string", "null"]},
            "contact_note": {"type": ["string", "null"]},
        },
    }
    action_props: dict[str, Any] = {
        "name": {"type": "string", "minLength": 3},
        "phase": {
            "type": "string",
            "enum": ["goal_directed_transition", "physical_interaction"],
        },
        "description": {"type": "string", "minLength": 8},
    }
    action_req = ["name", "phase", "description"]
    if include_rationale:
        action_props["rationale"] = {"type": "string", "minLength": 8}
        action_req.append("rationale")

    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["state_before", "action", "result", "object_inventory"],
        "properties": {
            "state_before": {
                "type": "object",
                "additionalProperties": False,
                "required": ["summary", "grippers", "objects", "relations"],
                "properties": {
                    "summary": {"type": "string", "minLength": 8},
                    "grippers": grippers_map_schema,
                    "objects": {"type": "array", "items": object_schema},
                    "relations": {"type": "array", "items": {"type": "string"}},
                },
            },
            "action": {
                "type": "object",
                "additionalProperties": False,
                "required": action_req,
                "properties": action_props,
            },
            "result": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "summary",
                    "outcome",
                    "state_changes",
                    "transition_reasoning",
                    "memory_update",
                ],
                "properties": {
                    "summary": {"type": "string", "minLength": 8},
                    "outcome": {
                        "type": "string",
                        "enum": ["succeeded", "failed", "partial", "uncertain"],
                    },
                    "state_changes": {"type": "array", "items": {"type": "string"}},
                    "transition_reasoning": {"type": "string", "minLength": 10},
                    "memory_update": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["memory_status", "text"],
                        "properties": {
                            "memory_status": {
                                "type": "string",
                                "enum": ["confirmed", "uncertain"],
                            },
                            "text": {"type": "string", "minLength": 6},
                        },
                    },
                },
            },
            "object_inventory": {
                "type": "object",
                "additionalProperties": False,
                "required": ["objects", "supports", "ignored_background"],
                "properties": {
                    "objects": {"type": "array", "items": {"type": "string"}},
                    "supports": {"type": "array", "items": {"type": "string"}},
                    "ignored_background": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
            },
        },
    }


OBSERVATION_STAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "pre_contact_summary",
        "process_contact_evolution",
        "post_action_observable_facts",
        "occluded_or_uncertain_aspects",
    ],
    "properties": {
        "pre_contact_summary": {"type": "string", "minLength": 6},
        "process_contact_evolution": {"type": "string", "minLength": 6},
        "post_action_observable_facts": {"type": "string", "minLength": 6},
        "occluded_or_uncertain_aspects": {"type": "array", "items": {"type": "string"}},
    },
}


def build_cot_system_prompt(embodiment_cfg: dict[str, Any]) -> str:
    """System prompt embedding `ljx` physical-state separation, wrist-parallax, anti-spoiler, and sub-goal outcome invariants."""
    arms = ", ".join(embodiment_cfg.get("arms") or ["left", "right"])
    calibrated = bool(embodiment_cfg.get("calibrated_aperture", False))
    wrist_cams = embodiment_cfg.get("wrist_cameras") or []
    aperture_rule = (
        "Use measured `carriage_mm` and 5-grade aperture (`nearly_closed`<2, `slightly_open`[2,10), `partly_open`[10,28), `widely_open`[28,38), `nearly_fully_open`>=38 mm)."
        if calibrated
        else "Un-calibrated gripper: report qualitative opening state/direction only; NEVER invent mm readings."
    )
    parallax_rule = (
        "WRIST PARALLAX: Moving wrist cameras shift background during roll/pitch; confirm object-to-table motion via fixed exterior views or landmarks."
        if wrist_cams
        else "Confirm object motion against fixed workspace landmarks."
    )
    return (
        f"Annotate causal physical Action CoT records for arms [{arms}]. Invariants:\n"
        "1. Separate jaw opening, part contact, stable holding, support, clearance, and outcome. Jaw closure or arm lift alone never proves stable grasp.\n"
        f"2. {aperture_rule}\n"
        f"3. {parallax_rule}\n"
        "4. ANTI-SPOILER: `state_before` uses ONLY facts at `start_frame` (no 'will'/'about to'/'retry'). `action.name`/`description` cover motion up to `action_end_frame` without outcome spoilers ('Try to', 'fail to', ', causing it to').\n"
        "5. Never name cameras ('cam_high shows'), never dump raw `[x, y, z]` arrays in prose, and use canonical descriptive IDs (`red_mug`, `remaining_cans`; never `obj_1` or `cup_in_hand`).\n"
        "6. Mark occluded contacts or low-FPS transient events as `uncertain`.\n"
        "7. SUB-GOAL OUTCOME: Score `result.outcome` against THIS action's immediate sub-goal (not full episode completion). Clean reach/align or terminal empty-gripper retract without unintended disturbance is `succeeded`."
    )


def build_compact_post_frozen_cot_schema(
    embodiment_cfg: dict[str, Any],
    *,
    emit_shared_boundary: bool = False,
    include_rationale: bool = False,
) -> dict[str, Any]:
    """Compact Stage-2 schema omitting `state_before` & `object_inventory` when `frozen_pre_state` is already sealed."""
    base = (
        build_shared_boundary_cot_schema(
            embodiment_cfg, include_rationale=include_rationale
        )
        if emit_shared_boundary
        else build_action_cot_schema(
            embodiment_cfg, include_rationale=include_rationale
        )
    )
    req = [k for k in base["required"] if k not in ("state_before", "object_inventory")]
    props = {
        k: copy.deepcopy(v)
        for k, v in base["properties"].items()
        if k not in ("state_before", "object_inventory")
    }
    if emit_shared_boundary:
        boundary = props["boundary_state_after"]
        fields = boundary["properties"]
        del fields["object_inventory_after"]
        for key in ("new_objects", "new_supports"):
            fields[key] = {"type": "array", "items": {"type": "string", "minLength": 1}}
        boundary["required"] = list(fields)
        if embodiment_cfg.get("calibrated_aperture"):
            for grip in fields["state_after"]["properties"]["grippers"][
                "properties"
            ].values():
                for key in ("carriage_mm", "aperture_grade"):
                    grip["properties"].pop(key, None)
                grip["required"] = list(grip["properties"])
    return {
        "type": "object",
        "additionalProperties": False,
        "required": req,
        "properties": props,
    }


def build_pre_state_stage_schema(embodiment_cfg: dict[str, Any]) -> dict[str, Any]:
    """Strict input-blind Stage-1 schema (`<= start_frame` ONLY) so `state_before` never sees post-start frames."""
    full = build_action_cot_schema(embodiment_cfg, include_rationale=False)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["state_before", "object_inventory"],
        "properties": {
            "state_before": full["properties"]["state_before"],
            "object_inventory": full["properties"]["object_inventory"],
        },
    }


def build_shared_boundary_cot_schema(
    embodiment_cfg: dict[str, Any], *, include_rationale: bool = False
) -> dict[str, Any]:
    """Schema for `2S` (`shared_boundary`) when `confirmed_frame == action_end_frame`, emitting structured `boundary_state_after` strictly at `action_end_frame`."""
    base = build_action_cot_schema(embodiment_cfg, include_rationale=include_rationale)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [*base["required"], "boundary_state_after"],
        "properties": {
            **base["properties"],
            "boundary_state_after": {
                "type": "object",
                "additionalProperties": False,
                "required": ["state_after", "object_inventory_after"],
                "properties": {
                    "state_after": copy.deepcopy(base["properties"]["state_before"]),
                    "object_inventory_after": copy.deepcopy(
                        base["properties"]["object_inventory"]
                    ),
                },
            },
        },
    }


EPISODE_OUTCOMES = ("succeeded", "failed", "partial", "in_progress", "uncertain")
_TEXT = {"type": "string", "pattern": r"\S"}
_FRAME = {"type": "integer", "minimum": 0}
_NUMBER = {"type": "number"}
_OBJECT_ID = {"type": "string", "pattern": "^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$"}


def record_schema(**fields):
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(fields),
        "properties": fields,
    }


def array_schema(item, minimum=1, maximum=None):
    schema = {"type": "array", "items": item, "minItems": minimum}
    if maximum is not None:
        schema["maxItems"] = maximum
    return schema


def build_episode_plan_schema(*, window=False):
    identity = record_schema(
        id=_OBJECT_ID,
        appearance=_TEXT,
        first_visible_frame=_FRAME,
        role={"enum": ["object", "support"]},
    )
    span = record_schema(
        start=_FRAME,
        end=_FRAME,
        confirm={"type": ["integer", "null"]},
        hint=_TEXT,
        object_ids={**array_schema(_OBJECT_ID, 0), "uniqueItems": True},
    )
    idle = record_schema(start=_FRAME, end=_FRAME, reason=_TEXT)
    fields = {
        "inventory": array_schema(identity, 0),
        "spans": array_schema(span, 0),
        "other_ranges": array_schema(idle, 0),
    }
    if window:
        fields.update(
            seam=record_schema(
                frame=_FRAME,
                continuation={"type": "boolean"},
                aliases=array_schema(
                    record_schema(local_id=_OBJECT_ID, canonical_id=_OBJECT_ID), 0
                ),
            )
        )
    return copy.deepcopy(record_schema(**fields))


def build_episode_draft_schema(profile, required_states, action_count):
    """Only the semantic portion of a unit is writable. No measured fields."""
    hands = {name: _TEXT for name in profile.effectors}
    state = record_schema(
        **hands,
        objects={"type": "object", "additionalProperties": _TEXT},
        relations=array_schema(_TEXT),
    )
    action = record_schema(
        name=_TEXT,
        actors={**array_schema({"enum": list(hands)}), "uniqueItems": True},
        description=_TEXT,
        motion=record_schema(**hands),
        outcome={"enum": list(EPISODE_OUTCOMES)},
        changes=array_schema(_TEXT),
        transition_reasoning=_TEXT,
        memory_update=array_schema(_TEXT),
    )
    return copy.deepcopy(
        record_schema(
            states=record_schema(**{str(t): state for t in required_states}),
            actions=array_schema(action, action_count, action_count),
        )
    )


def build_episode_action_schema(profile):
    """Closed v1.3 training row. The base never acquires a gripper channel."""
    xyz = array_schema(_NUMBER, 3, 3)
    poses = {}
    parameters = []
    for name in profile.effectors:
        pose = {"position_mm": xyz}
        params = {
            "observed_end_frame": _FRAME,
            "frame_id": _TEXT,
            "control_frame": _FRAME,
        }
        if name == "mobile_base":
            pose.update(yaw_rad=_NUMBER)
            params.update(
                observed_translation_delta_mm=xyz, observed_yaw_delta_rad=_NUMBER
            )
        else:
            if profile.config["position_field"] == "joints_rad":
                pose = {"joints_rad": array_schema(_NUMBER)}
                params.update(observed_joint_delta_rad=array_schema(_NUMBER))
            else:
                params.update(
                    observed_end_position_mm=xyz,
                    observed_translation_delta_mm=xyz,
                    target_translation_delta_mm={"anyOf": [xyz, {"type": "null"}]},
                )
            if profile.embodiment["calibrated_aperture"]:
                pose.update(
                    carriage_mm=_NUMBER,
                    aperture_grade={"enum": list(FINEART_APERTURE_GRADES)},
                )
                params.update(
                    observed_carriage_start_end_mm=array_schema(_NUMBER, 2, 2),
                    observed_carriage_min_max_mm=array_schema(_NUMBER, 2, 2),
                )
            else:
                pose.update(relative_opening=_NUMBER)
                params.update(
                    observed_opening_start_end=array_schema(_NUMBER, 2, 2),
                    observed_opening_min_max=array_schema(_NUMBER, 2, 2),
                    opening_unit=_TEXT,
                )
        poses[name] = pose
        parameters.append(
            record_schema(
                id={"const": name}, motion=_TEXT, parameters=record_schema(**params)
            )
        )
    evidence = array_schema(
        record_schema(
            frame=_FRAME,
            time_s=_NUMBER,
            camera_ids=array_schema({"enum": list(profile.cameras)}),
        )
    )

    def measurements(described):
        return {
            k: record_schema(**v, **({"description": _TEXT} if described else {}))
            for k, v in poses.items()
            if k != "mobile_base"
        }

    common = {
        "grippers": record_schema(**measurements(True)),
        "object_states": {"type": "object", "additionalProperties": _TEXT},
        "relations": array_schema(_TEXT),
        "evidence": evidence,
    }
    end = {"grippers_at_action_end": record_schema(**measurements(False))}
    if "mobile_base" in poses:
        common.update(
            mobile_base=record_schema(**poses["mobile_base"], description=_TEXT)
        )
        end.update(mobile_base_at_action_end=record_schema(**poses["mobile_base"]))
    memory = record_schema(
        record_id=_TEXT,
        confirmed_frame=_FRAME,
        confirmed_at_s=_NUMBER,
        memory=array_schema(_TEXT),
    )
    count = len(parameters)
    return copy.deepcopy(
        record_schema(
            schema_version={
                "const": "fineart_action_cot_tool/1.3"
                if profile.source == "fineart"
                else "action_cot_tool/1.3"
            },
            record_id=_TEXT,
            provenance=record_schema(
                pre_state_mode={"const": "posthoc_2A"},
                forward_safe_pre_state={"const": False},
            ),
            source=record_schema(
                dataset_id=_TEXT,
                episode_id=_FRAME,
                revision={"type": "string"},
                source_sample_ids=array_schema(_TEXT, 0),
            ),
            annotation_language={"const": "en"},
            task={"type": "string"},
            subtask={"type": ["object", "null"]},
            overlapping_subtask_ids=array_schema(_TEXT, 0),
            state_before=record_schema(
                frame=_FRAME,
                time_s=_NUMBER,
                prior_memory=array_schema(memory, 0),
                **common,
            ),
            action=record_schema(
                start_frame=_FRAME,
                end_frame_exclusive=_FRAME,
                start_s=_NUMBER,
                end_s=_NUMBER,
                name=_TEXT,
                description=_TEXT,
                principal_effectors={
                    **array_schema({"enum": list(poses)}),
                    "uniqueItems": True,
                },
                effectors=array_schema({"oneOf": parameters}, count, count),
                evidence={**evidence, "minItems": 0},
            ),
            result=record_schema(
                **common,
                **end,
                action_end_frame=_FRAME,
                action_end_at_s=_NUMBER,
                confirmed_frame=_FRAME,
                confirmed_at_s=_NUMBER,
                outcome={"enum": list(EPISODE_OUTCOMES)},
                related_object_changes=array_schema(_TEXT),
            ),
            transition_reasoning=_TEXT,
            memory_update=array_schema(_TEXT),
        )
    )


def build_edit_schema(profile, unit):
    """Optional edits by absolute action index or owned state timestamp."""
    full = build_episode_draft_schema(profile, unit.required_states, len(unit.spans))[
        "properties"
    ]

    def sparse(fields):
        return {**record_schema(**fields), "required": []}

    return record_schema(
        states=sparse(
            {
                t: sparse(state["properties"])
                for t, state in full["states"]["properties"].items()
            }
        ),
        actions=sparse(
            {
                str(unit.start_action + i): sparse(
                    full["actions"]["items"]["properties"]
                )
                for i in range(len(unit.spans))
            }
        ),
    )
