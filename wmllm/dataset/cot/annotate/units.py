"""Post-hoc annotation units. Only the coordinator resolves shared state references."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from ..core.contracts import (
    UnitPatch,
    UnitPlanSnapshot,
    action_indices,
    freeze,
    require,
)
from ..core.scheduling import timed_out
from ..core.schema import build_episode_draft_schema
from ..ingest.requests import episode_request, unit_context, unit_images
from ..ingest.sampling import (
    action_frames,
    boundary_frames,
    candidate_cues,
    state_routing,
    unit_frames,
)
from ..validation.episode_rules import validate_plan, validate_unit_patch


def plan_units(packet, plan, *, cues=None, events=(), drafting=True):
    """Reserve boundaries before assigning any additional delayed confirmations."""
    plan = validate_plan(plan, packet.n)
    if cues is None:
        cues = candidate_cues(packet)
    policy = packet.profile.config["evidence_sampling"]
    size = packet.profile.config["actions_per_unit"]
    items, owners = [], {}
    for i, span in enumerate(plan["spans"]):
        s, e = span["start"], span["end"]
        last, o, c = action_indices(packet.n, s, e, span["confirm"])
        # A final one-sample span can start and end on the same observation.
        for f in (s, o):
            owners.setdefault(f, i // size)
        items.append(
            {
                "span": [s, e],
                "frames": action_frames(packet, s, e, cues, policy),
                "last_control": last,
                "observed_end": o,
                "confirm": c,
                "object_ids": span["object_ids"],
                "hint": span["hint"],
            }
        )
    for i, item in enumerate(items):
        owners.setdefault(item["confirm"], i // size)
    routes = {r["frame"]: r for r in state_routing(packet, owners)}
    units = []
    for j in range(0, len(items), size):
        block = items[j : j + size]
        writes = sorted(t for t, owner in owners.items() if owner == j // size)
        frames, details, protected = unit_frames(
            block, packet.fps, routes, events, policy, drafting=drafting
        )
        units.append(UnitPlanSnapshot(j, block, writes, frames, details, protected))
    return tuple(units), freeze(routes)


EPISODE_DRAFT_RULES = """Write English post-hoc action annotations from the evidence. Only write requested state keys.
Each hand and object state has at least three words, each relation and description at least four,
each transition at least six, each change and memory entry at least three. Use the exact inventory IDs. Describe the visible hands, object pose, contact and support only as
established by that timestamp. State relations add geometry. Do not predict, cite frame numbers,
narrate cameras or copy measurements into prose. Read a shared start from its evidence without
writing it again. Actions follow span order. Use neutral names and motion descriptions without
outcomes, include all effector motions, reversals, retries, concurrent activity and residual motion.
A brief pause can be omitted if no material change is lost. Never infer intent from a pause.
Preserve retries, loss of support, slip or rolling even when a hand stops. Do not imply continuous
movement over a stop or change any idle intervals.
Distinguish aperture, contact, retention, environmental support and clearance. Wrist parallax and
mobile exterior views cannot prove displacement. Score the immediate subgoal. Explain physical
changes and collateral effects in transition_reasoning. Memory contains self-contained confirmed
facts only. Use uncertain for obscured evidence. Delayed confirmation changes the result at c only.
Images are row-major in camera order. Detail panels group fixed views first, then wrist views."""


def split_unit(packet, unit):
    """Bisect an existing unit without reallocating any state to a different writer."""
    mid = len(unit.spans) // 2
    require(mid > 0, "Cannot split one action")
    blocks = unit.spans[:mid], unit.spans[mid:]
    boundaries = [
        {t for item in block for t in (item["span"][0], item["observed_end"])}
        for block in blocks
    ]
    owners = {}
    for k, times in enumerate(boundaries):
        for t in times:
            owners.setdefault(t, k)
    for k, block in enumerate(blocks):
        for item in block:
            t = item["confirm"]
            owners.setdefault(t, k)
            boundaries[k].add(t)
    routes = {r["frame"]: r for r in state_routing(packet, owners)}
    parts = []
    for k, block in enumerate(blocks):
        states = [t for t in unit.required_states if owners[t] == k]
        details = [
            t
            for t in unit.details
            if any(item["span"][0] <= t <= item["span"][1] for item in block)
        ]
        frames = {t for item in block for t in item["frames"]} | set(details)
        for t in boundaries[k]:
            frames.update(
                boundary_frames(
                    t,
                    packet.fps,
                    routes[t]["risk"],
                    packet.profile.config["evidence_sampling"],
                    drafting=True,
                    protected=unit.protected,
                )
            )
        parts.append(
            UnitPlanSnapshot(
                unit.start_action + k * mid,
                block,
                states,
                sorted(frames),
                details,
                unit.protected,
            )
        )
    return parts


def draft_unit(packet, plan, unit, read_views, invoker, model):
    try:
        return request_unit(packet, plan, unit, read_views, invoker, model)
    except (TimeoutError, RuntimeError) as exc:
        if len(unit.spans) == 1 or not timed_out(exc):
            raise
    patches = []
    for part in split_unit(packet, unit):
        patch = draft_unit(packet, plan, part, read_views, invoker, model)
        validate_unit_patch(packet.profile, part, patch)
        patches.append(patch)
    first, second = patches
    return UnitPatch(
        unit.start_action,
        {**first.states, **second.states},
        first.actions + second.actions,
    )


def request_unit(packet, plan, unit, read_views, invoker, model):
    schema = build_episode_draft_schema(
        packet.profile, unit.required_states, len(unit.spans)
    )
    data = episode_request(
        packet,
        invoker,
        model,
        "episode_unit",
        EPISODE_DRAFT_RULES,
        unit_context(packet, plan, unit),
        schema,
        unit_images(packet, unit, read_views),
        shrinkable=len(unit.spans) > 1,
    )
    return UnitPatch(unit.start_action, data["states"], data["actions"])


def merge_patches(packet, units, patches):
    by_index = {p.start_action: p for p in patches}
    require(
        len(patches) == len(units) == len(by_index)
        and set(by_index) == {u.start_action for u in units},
        "Missing, duplicate or unknown unit",
    )
    states, actions = {}, []
    for unit in sorted(units, key=lambda u: u.start_action):
        require(unit.start_action == len(actions), "Nonconsecutive action indices")
        patch = by_index[unit.start_action]
        validate_unit_patch(packet.profile, unit, patch)
        require(not states.keys() & patch.states.keys(), "Conflicting state writers")
        states.update(patch.states)
        for span, action in zip(unit.spans, patch.actions, strict=True):
            s, e = span["span"]
            actions.append(
                {
                    **action,
                    "start": s,
                    "end": e,
                    "confirm": span["confirm"],
                    "process_frames": [t for t in span["frames"] if s < t < e],
                }
            )
    return freeze(
        {
            "states": dict(sorted(states.items(), key=lambda pair: int(pair[0]))),
            "actions": actions,
        }
    )


def annotate_units(
    packet, plan, units, read_views, invoker, model, *, workers=1, unit_limit=None
):
    require(type(workers) is int and workers > 0, "Invalid worker count")
    pending = iter(units)
    futures, patches = set(), []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            width = min(workers, unit_limit()) if unit_limit else workers
            while len(futures) < width:
                unit = next(pending, None)
                if unit is None:
                    break
                futures.add(
                    pool.submit(
                        draft_unit, packet, plan, unit, read_views, invoker, model
                    )
                )
            if not futures:
                break
            done, futures = wait(futures, return_when=FIRST_COMPLETED)
            patches.extend(f.result() for f in done)
    return merge_patches(packet, units, patches)
