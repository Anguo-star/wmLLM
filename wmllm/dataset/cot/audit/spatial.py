"""Full-unit independent spatial review. Checks stay in the call archive."""

from wmllm.agent.backends.invoke import validate_stdlib_schema

from ..core.contracts import SessionConflict, require
from ..core.schema import array_schema, build_edit_schema, record_schema
from ..ingest.requests import episode_request, unit_context, unit_images
from ..validation.episode_rules import apply_edits, unit_candidate, unit_notes
from .facts import FRAME, TEXT, valid_frames

_CHECK = record_schema(
    object=TEXT,
    part=TEXT,
    reference=TEXT,
    camera=TEXT,
    frames=array_schema(FRAME, 2),
    finding=TEXT,
    confidence={"enum": ["observed", "uncertain"]},
)


def validate_spatial(profile, unit, inventory, checks):
    allowed = {
        str(unit.start_action + i): span["frames"] for i, span in enumerate(unit.spans)
    }
    schema = record_schema(**{k: array_schema(_CHECK, 0) for k in allowed})
    validate_stdlib_schema(checks, schema, root=schema)
    emb = profile.embodiment
    ids = {v["id"] for v in inventory}
    for k, rows in checks.items():
        for row in rows:
            require(
                not emb["has_mobile_base"]
                and row["camera"] in emb["fixed_cameras"]
                and row["camera"] not in emb["wrist_cameras"],
                "Expected static external camera",
            )
            if row["object"] == "unidentified":
                require(
                    row["confidence"] == "uncertain",
                    "Unidentified object must be uncertain",
                )
            else:
                require(row["object"] in ids, "Unknown spatial object")
            require(valid_frames(row["frames"], allowed[k], 2), "Invalid action frames")


def review_units(packet, plan, units, draft, scan, facts, read_views, invoker, model):
    patches = []
    for unit in units:
        context = unit_context(packet, plan, unit)
        candidate = unit_candidate(unit, draft)
        context.update(
            candidate=candidate,
            notes=unit_notes(unit, scan["findings"]),
            facts=[
                r
                for r in facts["results"]
                if str(r["route"]["frame"]) in candidate["states"]
            ],
        )
        allowed = {
            str(unit.start_action + i): span["frames"]
            for i, span in enumerate(unit.spans)
        }
        schema = build_edit_schema(packet.profile, unit)
        schema["properties"]["spatial_checks"] = record_schema(
            **{k: array_schema(_CHECK, 0) for k in allowed}
        )
        schema["required"].append("spatial_checks")
        for attempt in range(3):
            try:
                reply = episode_request(
                    packet,
                    invoker,
                    model,
                    "spatial",
                    "Review every action independently against the supplied images. Check slip, support, "
                    "clearance and passive motion with stationary landmarks. Evaluate each state only "
                    "up to its timestamp. Facts are fallible. Return only necessary edits by original "
                    "index. States outside required_states are read-only. Empty actions/states allowed. "
                    "Supply spatial_checks for every action, [] if routine. Cite increasing image frames "
                    "from that action and a static fixed camera only. Unidentified objects must be "
                    "uncertain. Do not place check metadata in edits.",
                    context,
                    schema,
                    unit_images(packet, unit, read_views),
                    scope=(unit.start_action, attempt),
                )
                validate_spatial(
                    packet.profile, unit, plan["inventory"], reply["spatial_checks"]
                )
                patches.append((unit, {k: reply[k] for k in ("states", "actions")}))
                break
            except SessionConflict:
                raise
            except ValueError:
                if attempt == 2:
                    raise
                context["retry"] = {
                    "allowed_frames": allowed,
                    "static_cameras": []
                    if packet.profile.embodiment["has_mobile_base"]
                    else packet.profile.embodiment["fixed_cameras"],
                }
    return apply_edits(packet.profile, draft, patches)
