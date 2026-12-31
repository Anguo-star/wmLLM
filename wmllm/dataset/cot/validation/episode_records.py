"""Canonical reconstruction and validation of sealed episode rows."""

from wmllm.agent.backends.invoke import validate_stdlib_schema

from ..core.contracts import (
    action_indices,
    classify_fineart_aperture_grade,
    require,
    thaw,
)
from ..core.schema import build_episode_action_schema
from ..validation.episode_rules import validate_plan


def _parameters(packet, name, s, e, o):
    tr = packet.trajectory
    start, end = tr[s]["state"][name], tr[o]["state"][name]
    params = {
        "control_frame": e - 1,
        "observed_end_frame": o,
        "frame_id": "world" if packet.profile.source == "fineart" else "source",
    }

    def delta(measured, key="position_mm"):
        return [
            round(b - a, 2 if key == "position_mm" else 6)
            for a, b in zip(start[key], measured[key], strict=True)
        ]

    if name == "mobile_base":
        return {
            **params,
            "observed_translation_delta_mm": delta(end),
            "observed_yaw_delta_rad": end["yaw_rad"] - start["yaw_rad"],
        }
    if "joints_rad" in start:
        params.update(observed_joint_delta_rad=delta(end, "joints_rad"))
    else:
        target = tr[e - 1].get("target")
        params.update(
            observed_end_position_mm=end["position_mm"],
            observed_translation_delta_mm=delta(end),
            target_translation_delta_mm=delta(target[name])
            if target is not None
            else None,
        )
    calibrated = packet.profile.embodiment["calibrated_aperture"]
    key = "carriage_mm" if calibrated else "relative_opening"
    opening = [r["state"][name][key] for r in tr[s : o + 1]]
    edges = [opening[0], opening[-1]]
    bounds = [min(opening), max(opening)]
    if calibrated:
        params.update(
            observed_carriage_start_end_mm=edges, observed_carriage_min_max_mm=bounds
        )
    else:
        params.update(
            observed_opening_start_end=edges,
            observed_opening_min_max=bounds,
            opening_unit=packet.profile.embodiment["aperture_unit"],
        )
    return params


def prior_memory(rows, start):
    """Canonical order uses the confirmation time, breaking ties in action order."""
    return [
        {
            "record_id": row["record_id"],
            "confirmed_frame": row["result"]["confirmed_frame"],
            "confirmed_at_s": row["result"]["confirmed_at_s"],
            "memory": list(row["memory_update"]),
        }
        for row in sorted(rows, key=lambda r: r["result"]["confirmed_frame"])
        if row["action"]["start_frame"] < start
        and row["result"]["confirmed_frame"] <= start
        and row["result"]["outcome"] != "uncertain"
        and row.get("memory_status") != "uncertain"
    ]


def _time_at(packet, t):
    tr = packet.trajectory
    return round(
        tr[t]["timestamp"] if t < packet.n else tr[-1]["timestamp"] + 1 / packet.fps, 6
    )


def _evidence(packet, t):
    return {
        "frame": t,
        "time_s": _time_at(packet, t),
        "camera_ids": list(packet.profile.cameras),
    }


def _pose(packet, t, arm):
    measured = packet.trajectory[t]["state"][arm]
    if "carriage_mm" in measured:
        return {
            **measured,
            "aperture_grade": classify_fineart_aperture_grade(measured["carriage_mm"]),
        }
    return measured


def validate_episode_records(packet, rows):
    schema = build_episode_action_schema(packet.profile)
    shared = {}
    seen = set()
    for i, row in enumerate(rows):
        validate_stdlib_schema(row, schema, root=schema)
        action, result = row["action"], row["result"]
        s, e = action["start_frame"], action["end_frame_exclusive"]
        _, o, c = action_indices(packet.n, s, e, result["confirmed_frame"])
        require(
            row["record_id"] not in seen
            and row["source"]["episode_id"] == packet.episode,
            "Duplicate record or wrong episode",
        )
        seen.add(row["record_id"])
        require(
            action["start_s"] == row["state_before"]["time_s"] == _time_at(packet, s)
            and action["end_s"] == _time_at(packet, e)
            and result["action_end_at_s"] == _time_at(packet, o)
            and result["confirmed_at_s"] == _time_at(packet, c),
            "Altered record timestamp",
        )
        frames = [v["frame"] for v in action["evidence"]]
        require(
            frames == sorted(set(frames))
            and all(s < t < e for t in frames)
            and action["evidence"] == [_evidence(packet, t) for t in frames],
            "Invalid process evidence",
        )
        for state, t in ((row["state_before"], s), (result, c)):
            facts = {
                k: state[k]
                for k in ("grippers", "object_states", "relations", "mobile_base")
                if k in state
            }
            require(shared.setdefault(t, facts) == facts, "Divergent shared state")
            require(
                state["evidence"] == [_evidence(packet, t)], "Invalid state evidence"
            )
            for name in packet.profile.effectors:
                observed = (
                    state[name] if name == "mobile_base" else state["grippers"][name]
                )
                require(
                    {k: v for k, v in observed.items() if k != "description"}
                    == thaw(_pose(packet, t, name)),
                    "Altered measured pose",
                )
        for effector in action["effectors"]:
            name = effector["id"]
            end_pose = (
                result["mobile_base_at_action_end"]
                if name == "mobile_base"
                else result["grippers_at_action_end"][name]
            )
            require(
                end_pose == thaw(_pose(packet, o, name))
                and effector["parameters"] == thaw(_parameters(packet, name, s, e, o)),
                "Altered measured action",
            )

        require(
            result["action_end_frame"] == o
            and row["state_before"]["frame"] == s
            and (not i or rows[i - 1]["action"]["end_frame_exclusive"] <= s),
            "Inconsistent action clock",
        )
        require(
            [item["id"] for item in action["effectors"]]
            == list(packet.profile.effectors),
            "Wrong effector order",
        )
        require(
            row["state_before"]["prior_memory"] == prior_memory(rows[:i], s),
            "Unsafe or altered prior_memory",
        )


def compile_episode_records(packet, plan, draft):
    """Build v1.3 rows by allowlist, with no editor inventory, rationale or pending actions."""
    profile = packet.profile
    validate_plan(plan, packet.n)
    dataset = "FineART" if profile.source == "fineart" else profile.source
    if dataset.startswith("droid_"):
        dataset = "droid"
    if packet.table:
        dataset += "/" + packet.table
    rows = []

    def time_at(t):
        return _time_at(packet, t)

    def evidence(t):
        return _evidence(packet, t)

    def pose(t, arm):
        return _pose(packet, t, arm)

    def decision(t):
        state = draft["states"][str(t)]
        fields = {
            "grippers": {
                arm: {**pose(t, arm), "description": state[arm]}
                for arm in profile.embodiment["arms"]
            },
            "object_states": state["objects"],
            "relations": state["relations"],
            "evidence": [evidence(t)],
        }
        if profile.embodiment["has_mobile_base"]:
            fields["mobile_base"] = {
                **pose(t, "mobile_base"),
                "description": state["mobile_base"],
            }
        return fields

    for i, (a, span) in enumerate(zip(draft["actions"], plan["spans"], strict=True)):
        s, e = span["start"], span["end"]
        _, o, c = action_indices(packet.n, s, e, span["confirm"])
        require(
            all(type(a[k]) is int for k in ("start", "end", "confirm"))
            and (a["start"], a["end"], a["confirm"]) == (s, e, c),
            "Edited action boundaries",
        )
        require(
            "prior_memory" not in a and "prior_memory" not in draft,
            "Misplaced prior_memory",
        )
        history = prior_memory(rows, s)
        if "prior_memory" in draft["states"][str(s)]:
            require(
                thaw(draft["states"][str(s)]["prior_memory"]) == history,
                "Unverified prior_memory",
            )
        before = {
            **decision(s),
            "frame": s,
            "time_s": time_at(s),
            "prior_memory": history,
        }
        result = {
            **decision(c),
            "action_end_frame": o,
            "action_end_at_s": time_at(o),
            "grippers_at_action_end": {
                k: pose(o, k) for k in profile.embodiment["arms"]
            },
            "confirmed_frame": c,
            "confirmed_at_s": time_at(c),
            "outcome": a["outcome"],
            "related_object_changes": a["changes"],
        }
        if profile.embodiment["has_mobile_base"]:
            result["mobile_base_at_action_end"] = pose(o, "mobile_base")
        overlap = [
            v
            for v in packet.subtasks
            if v["start_frame"] < e and v["end_frame_exclusive"] > s
        ]
        row = {
            "schema_version": "fineart_action_cot_tool/1.3"
            if profile.source == "fineart"
            else "action_cot_tool/1.3",
            "record_id": f"{dataset}/ep{packet.episode:05}/A{i + 1:02}",
            "source": {
                "dataset_id": dataset,
                "episode_id": packet.episode,
                "revision": packet.revision,
                "source_sample_ids": [
                    str(ev["sample_id"])
                    for ev in packet.events
                    if s <= ev["frame"] < e and "sample_id" in ev
                ],
            },
            "task": packet.task,
            "annotation_language": "en",
            "provenance": {
                "pre_state_mode": "posthoc_2A",
                "forward_safe_pre_state": False,
            },
            "subtask": next((v for v in overlap if v["start_frame"] <= s), None),
            "overlapping_subtask_ids": [str(v["id"]) for v in overlap],
            "state_before": before,
            "action": {
                "start_frame": s,
                "end_frame_exclusive": e,
                "start_s": time_at(s),
                "end_s": time_at(e),
                "name": a["name"],
                "description": a["description"],
                "principal_effectors": a["actors"],
                "effectors": [
                    {
                        "id": k,
                        "motion": a["motion"][k],
                        "parameters": _parameters(packet, k, s, e, o),
                    }
                    for k in profile.effectors
                ],
                "evidence": [evidence(f) for f in a["process_frames"]],
            },
            "transition_reasoning": a["transition_reasoning"],
            "result": result,
            "memory_update": a["memory_update"],
        }
        rows.append(thaw(row))
    validate_episode_records(packet, rows)
    return rows
