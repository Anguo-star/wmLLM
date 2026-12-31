"""Grouped action descriptions over native pilot steps and frozen pre-observations."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from wmllm.agent.backends import InvokeRequest
from wmllm.agent.backends.invoke import validate_stdlib_schema
from wmllm.dataset.cot.core.budget import reduction_checkpoint
from wmllm.dataset.cot.core.contracts import require
from wmllm.dataset.cot.core.scheduling import timed_out
from wmllm.dataset.cot.core.schema import (
    array_schema,
    build_action_cot_schema,
    record_schema,
)
from wmllm.dataset.cot.plan_checkpoint import PlanCheckpoint

FLAGS = {
    "no_pre_image",
    "no_post_image",
    "masked",
    "split_motion_item",
    "missing_feedback",
    "feedback_mismatch",
    "uncertain_span",
    "unindexed_capture",
    "outcome_without_post_image",
    "unknown_command",
    "target_unavailable",
}


def grouped_request(items):
    """Only the post-observation leg may see adjacent spans."""
    frames, prompts, rules = [], [], []
    for i, req in items:
        require(req.schema == items[0][1].schema, "Mixed embodiment in unit")
        frames.extend(req.frames)
        if req.messages[0]["content"] not in rules:
            rules.append(req.messages[0]["content"])
        prompts.append(f"Action index {i}\n" + req.messages[-1]["content"])
    rules.append(
        "Return one record per given action index in order. Each record has its own frozen "
        "pre-observation. Use only evidence in the corresponding block for its result. "
        "Do not infer success from any later action. No tool use."
    )
    item = record_schema(action_index={"type": "integer"}, fields=items[0][1].schema)
    return InvokeRequest(
        messages=[
            {"role": "system", "content": "\n".join(rules)},
            {"role": "user", "content": "\n\n".join(prompts)},
        ],
        frames=tuple(frames),
        schema=record_schema(records=array_schema(item, len(items), len(items))),
        schema_name="discrete_episode_unit_v1",
    )


def plan_windows(path, planner):
    """Verify the native timeline after each window. Only retry the broken window."""
    from discrete import planning
    from discrete.actions import physical

    spec = json.loads((path / "planning.json").read_bytes())
    steps = json.loads((path / "episode.json").read_bytes())["steps"]

    def validate(prefix, result):
        planning.join(prefix, replies + [result])
        for action in result["actions"]:
            if action["rough_phase"] == "context_only":
                for step in range(action["start_step"], action["end_step_exclusive"]):
                    require(
                        not physical(steps[step]),
                        f"Physical command at step {step} cannot be context_only",
                    )

    replies = []
    for index, request in enumerate(planning.requests(path)):
        start, end = spec["windows"][index]["core"]
        prefix = dict(spec, windows=spec["windows"][: index + 1], total_steps=end)
        result = planner.invoke(request).data
        try:
            validate(prefix, result)
        except ValueError as exc:
            if str(exc) not in (
                "invalid continuation",
                "invalid step span",
                "uncovered steps",
            ) and not str(exc).startswith("Physical command at step "):
                raise
            previous = replies[-1]["actions"][-1]["rough_phase"] if replies else None
            note = (
                f"\nFix the invalid window ({exc}). Cover [{start}, {end}) exactly "
                "without overlaps or gaps. Only the first span may continue an earlier "
                "window, only when the same physical action crosses the boundary and "
                f"its rough_phase matches the preceding phase {json.dumps(previous)}. "
                "If there is no previous window, continues_previous must be false."
            )
            messages = [dict(m) for m in request.messages]
            messages[0]["content"] += note
            result = planner.invoke(replace(request, messages=messages)).data
            validate(prefix, result)
        replies.append(result)
    return planning.join(spec, replies)


def draft_items(items, cached):
    """Keep each frozen pre-observation unchanged, even on a split retry."""
    request = grouped_request(items)
    try:
        reply = (
            cached(f"units/{items[0][0]:05d}")
            .invoke(request, shrinkable=len(items) > 1)
            .data
        )
    except (TimeoutError, RuntimeError) as exc:
        if len(items) == 1 or not timed_out(exc):
            raise
    else:
        validate_stdlib_schema(reply, request.schema, root=request.schema)
        return reply["records"]
    mid = len(items) // 2
    return draft_items(items[:mid], cached) + draft_items(items[mid:], cached)


def discrete_episode(row, folder, client, previous):
    from discrete.actions import ActionInputs, physical
    from discrete.storage import atomic, compact, save
    from pilot_runtime import MODEL, TIMEOUT
    from pilot_tasks import visible_history, with_history

    path = Path(row["path"])
    episode = json.loads((path / "episode.json").read_bytes())
    case = row["id"]

    class Cached:
        def __init__(self, stage):
            self.stage = stage

        def invoke(self, request, *, shrinkable=False):
            directory = folder / "cache" / self.stage
            identity = (MODEL, case, self.stage)
            ck = PlanCheckpoint(client, directory, directory, identity, TIMEOUT)
            hit = ck.try_replay(request)
            if hit is None and self.stage == "planning":
                # Reuse only a digest-checked reply for the identical planning request.
                prior = previous / case / "cache" / self.stage
                hit = PlanCheckpoint(
                    client, directory, prior, identity, TIMEOUT
                ).try_replay(request)
            if hit is not None:
                client.replay(request, hit)
                return hit
            with reduction_checkpoint(ck, request, shrinkable):
                return ck.invoke(request)

    plan = plan_windows(path, Cached("planning"))
    require(plan["uid"] == row["uid"], "Wrong discrete plan")
    save(folder / "planning_audit.json", plan)
    data = ActionInputs.from_plan(path, plan)
    require(len(data) > 0, "No physical actions")
    save(folder / "inputs.json", data.inputs)
    schema = build_action_cot_schema(data.inputs["embodiment"])
    actions = folder / "cot_actions.jsonl"
    history, review, covered = [], [], []
    with atomic(actions) as stream:
        for lo in range(0, len(data), 4):
            items, frozen = [], {}
            for i in range(lo, min(len(data), lo + 4)):
                p = data.inputs["actions"][i]
                first = p["physical_steps"][0]
                require(
                    all(x["step_id"] <= first for x in p["before"]["observations"]),
                    "Future pre-state",
                )
                prior = visible_history(history, p)
                before = with_history(data.before_request(i), prior)
                frozen[i] = Cached(f"pre/{i:05d}").invoke(before).data
                items.append(
                    (i, with_history(data.action_request(i, frozen[i]), prior))
                )
            entries = draft_items(items, Cached)
            for (i, _), entry in zip(items, entries, strict=True):
                require(entry["action_index"] == i, "Wrong action owner")
                p = data.inputs["actions"][i]
                fields = {**frozen[i], **entry["fields"]}
                validate_stdlib_schema(fields, schema, root=schema)
                post = p["execution"]
                after = [x["step_id"] for x in post["post_observations"]]
                require(
                    all(t > p["physical_steps"][-1] for t in after),
                    "Post-observation mismatch",
                )
                flags = set(p["flags"]) & FLAGS
                if (
                    not post["post_image_available"]
                    and fields["result"]["outcome"] != "uncertain"
                ):
                    flags.add("outcome_without_post_image")
                record_id = f"{case}-{i:05d}"
                record = dict(
                    schema_version="wmllm_discrete_action_cot/1",
                    record_id=record_id,
                    source={
                        "dataset_id": row["source"],
                        "episode_id": row["key"],
                        "uid": row["uid"],
                        "group": row["groupid"],
                    },
                    task=episode["task"],
                    action_index=i,
                    start_step=p["start_step"],
                    end_step_exclusive=p["end_step_exclusive"],
                    physical_steps=p["physical_steps"],
                    masked_steps=p["masked_steps"],
                    evidence={
                        "pre_image_steps": p["before"]["image_steps"],
                        "image_steps": post["image_steps"],
                        "post_observation_steps": after,
                    },
                    prior_memory=visible_history(history, p),
                    **fields,
                )
                stream.write(compact(record) + "\n")
                if flags:
                    review.append({"record_id": record_id, "flags": sorted(flags)})
                memory = fields["result"]["memory_update"]
                if (
                    not flags
                    and after
                    and memory["memory_status"] == "confirmed"
                    and memory["text"].strip()
                ):
                    history.append(
                        {
                            "action_index": i,
                            "visible_step": max(after),
                            "text": memory["text"],
                        }
                    )
                covered.extend(p["physical_steps"])
        require(
            covered == [i for i, t in enumerate(episode["steps"]) if physical(t)],
            "Missing physical steps",
        )
    with atomic(folder / "needs_human_review.jsonl") as stream:
        for item in review:
            stream.write(compact(item) + "\n")
    return actions, len(data), len(review)
