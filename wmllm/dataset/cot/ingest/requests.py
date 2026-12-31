"""Stateless single-call evidence packing shared by authors and independent reviewers."""

import base64
import io

from wmllm.agent.backends import InvokeRequest
from wmllm.agent.backends.invoke import validate_stdlib_schema
from wmllm.api.types import CameraFrame

from ..core.codec import canonical_json
from ..core.contracts import require, thaw
from ..core.request_size import OversizedPlan, estimate_input
from .profiles import guard_droid_prompt
from .sampling import duration_frames
from .spans import confirmation, prefix, segment
from .video_cache import prefetch
from .vision import detail_panels, encode_png, full_panel


def _strict_episode_schema(schema, inventory):
    """Encode episode maps and sparse patches for Codex strict structured output."""
    result = dict(schema)
    # These constraints remain enforced locally against the original schema.
    result.pop("uniqueItems", None)
    if (
        "enum" in schema
        and "type" not in schema
        and all(isinstance(v, str) for v in schema["enum"])
    ):
        result["type"] = "string"
    if schema.get("type") == "array":
        result["items"] = _strict_episode_schema(schema["items"], inventory)
    if schema.get("type") == "object":
        fields = schema.get("properties", {})
        extra = schema.get("additionalProperties")
        if isinstance(extra, dict):
            # Object descriptions are keyed by the episode's inventory IDs.
            fields = {item["id"]: extra for item in inventory}
        required = schema.get("required", ())
        props = {}
        for key, child in fields.items():
            encoded = _strict_episode_schema(child, inventory)
            if key not in required:
                encoded = {"anyOf": [encoded, {"type": "null"}]}
            props[key] = encoded
        result.update(
            properties=props, required=list(props), additionalProperties=False
        )
    return result


def _restore_episode_fields(value, schema):
    """Drop null placeholders for optional keys only. Keep explicit null confirms."""
    if isinstance(value, list) and "items" in schema:
        return [_restore_episode_fields(item, schema["items"]) for item in value]
    if isinstance(value, dict) and schema.get("type") == "object":
        fields = schema.get("properties", {})
        extra = schema.get("additionalProperties")
        required = schema.get("required", ())
        return {
            k: _restore_episode_fields(v, fields.get(k, extra))
            if k in fields or isinstance(extra, dict)
            else v
            for k, v in value.items()
            if v is not None
            or k in required
            or (k not in fields and not isinstance(extra, dict))
        }
    return value


def encode_sheet(image):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=88, subsampling=0)
    return buf.getvalue()


def episode_request(
    packet,
    invoker,
    model,
    stage,
    rules,
    context,
    schema,
    images=(),
    *,
    effort="medium",
    scope=(),
    token_limit=None,
    shrinkable=False,
    cache_only=False,
):
    """One stable instruction prefix followed by observation JSON and ordered native panels."""
    frames = tuple(
        CameraFrame(
            camera=f"{kind}_{f}",
            timestamp_s=packet.trajectory[f]["timestamp"],
            image_base64=base64.b64encode(
                encode_sheet(image) if kind == "sheet" else encode_png(image)
            ).decode("ascii"),
            mime_type="image/jpeg" if kind == "sheet" else "image/png",
            width=image.width,
            height=image.height,
        )
        for kind, f, image in images
    )
    require(frames or effort == "low", "No episode evidence")
    dynamic = canonical_json(
        thaw(
            {
                **context,
                "images": [f.camera for f in frames],
                "cameras": packet.profile.cameras,
                "static_reference": not packet.profile.embodiment["has_mobile_base"],
                "fps": packet.fps,
                "effectors": packet.profile.effectors,
            }
        )
    )
    guard_droid_prompt(packet.profile.source, dynamic)
    transport = getattr(invoker, "transport", invoker)
    strict = getattr(transport, "backend", None) == "codex_app_server"
    wire_schema = schema
    if strict:
        wire_schema = _strict_episode_schema(schema, context.get("inventory", ()))
        if stage == "episode_plan":
            rules += " List each object ID at most once per span."
        if "states" in schema.get("properties", {}):
            rules += (
                " Use null for absent object IDs and for every unchanged optional"
                " field or entry in an edit. List each actor at most once."
            )
    request = InvokeRequest(
        model=model,
        effort=effort,
        schema_name=stage,
        schema=wire_schema,
        frames=frames,
        messages=(
            {"role": "system", "content": rules},
            {"role": "user", "content": dynamic},
        ),
    )
    if token_limit is not None and estimate_input(request) > token_limit:
        raise OversizedPlan("Planning request exceeds estimated input budget")
    if cache_only or (shrinkable and hasattr(invoker, "invoke_scoped")):
        result = invoker.invoke_scoped(
            request, scope, shrinkable=shrinkable, cache_only=cache_only
        )
    elif scope and hasattr(invoker, "invoke_scoped"):
        result = invoker.invoke_scoped(request, scope)
    else:
        result = invoker.invoke(request)
    data = _restore_episode_fields(result.data, schema) if strict else result.data
    validate_stdlib_schema(data, schema, root=schema)
    return data


def unit_observations(packet, unit):
    observations = []
    for item in unit.spans:
        s, e = item["span"]
        observations.append(
            {
                **item,
                "prefix": prefix(packet, s),
                "segment": segment(packet, s, e),
                "measured": {
                    str(t): packet.trajectory[t]["state"]
                    for t in sorted(
                        {
                            *item["frames"],
                            e - 1,
                            *range(
                                s,
                                e,
                                max(
                                    1,
                                    min(duration_frames(packet.fps, 10), (e - s) // 12),
                                ),
                            ),
                        }
                    )
                },
                "confirmation": confirmation(packet, e - 1, item["confirm"]),
            }
        )
    return observations


def unit_images(packet, unit, read_views):
    delta = duration_frames(packet.fps, 6)
    prefetch(
        read_views,
        set(unit.frames)
        | set(unit.details)
        | {max(0, t - delta) for t in unit.details},
    )
    for t in unit.frames:
        yield "full", t, full_panel(read_views(t), packet.profile)
    for t in unit.details:
        past = max(0, t - delta)
        (panel,) = detail_panels(
            {f: read_views(f) for f in {t, past}}, t, packet.profile, packet.fps
        )
        yield "detail", t, panel["image"]


def unit_context(packet, plan, unit):
    return {
        "inventory": plan["inventory"],
        "task": packet.task,
        "start_action": unit.start_action,
        "spans": unit_observations(packet, unit),
        "required_states": unit.required_states,
        "measured": {str(t): packet.trajectory[t]["state"] for t in unit.frames},
    }
