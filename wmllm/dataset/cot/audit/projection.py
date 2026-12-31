"""Construct requests from timestamped observations, never from a retrospective prompt."""

import base64
import re
from collections.abc import Mapping

from wmllm.agent.backends import InvokeRequest
from wmllm.api.types import CameraFrame

from ..core.codec import canonical_json
from ..core.contracts import CausalForwardView, require, thaw
from ..ingest.profiles import guard_droid_prompt, strip_annotations
from ..ingest.vision import encode_png, native_views
from ..validation.causality import ACTION_OUTCOME_SPOILER_RE

FORWARD = {"describe", "decide", "slow_act", "predict"}
RETROSPECTIVE = {"compare", "posthoc"}
_COMMAND_KEYS = {
    "kind",
    "arm",
    "to_arm",
    "target",
    "pos_cm",
    "part",
    "axis",
    "delta_cm",
    "left",
    "right",
    "steps",
    "move_unit",
    "rotate_unit",
    "grip_delta_unit",
    "description",
    "control",
}
_MEASUREMENTS = {
    "position_mm",
    "position_cm",
    "joints_rad",
    "quaternion_xyzw",
    "carriage_mm",
    "relative_opening",
    "yaw_rad",
    "qpos",
    "grip_start",
}
_RESULT = re.compile(
    r"success|fail(?:ure|ed|s|ing)?|succeed|outcome|verdict|result(?:ed|ing)?|slipped|dropped|unsuccessful|成功|失败|滑落",
    re.IGNORECASE,
)


def public_action(value):
    """Recursively remove execution fields, including nested progress and outcome labels."""
    if isinstance(value, (list, tuple)):
        return [public_action(item) for item in value]
    if isinstance(value, Mapping):
        return {
            key: public_action(item)
            for key, item in value.items()
            if key in _COMMAND_KEYS
        }
    if isinstance(value, str):
        guard_droid_prompt("", value)
        require(
            not _RESULT.search(value) and not ACTION_OUTCOME_SPOILER_RE.search(value),
            "Outcome in candidate action",
        )
    else:
        require(value is None or type(value) in (float, int), "Invalid command scalar")
    return value


def forward_safe_label(record):
    """Only separately witnessed pre-states or simulator truth may supervise forward labels."""
    prov = record.get("provenance", {})
    if (
        not isinstance(prov, Mapping)
        or prov.get("pre_state_mode") == "posthoc_2A"
        or prov.get("forward_safe_pre_state") is False
        or prov.get("strategy") == "2A"
        or record.get("pre_state_provenance") == "posthoc_2A"
        or record.get("schema_version", "").endswith("action_cot_tool/1.3")
    ):
        return False
    return record.get("visual_domain") == "sim" or (
        prov.get("pre_state_mode") == "blind_pre_state"
        and prov.get("forward_safe_pre_state") is True
        and prov.get("strategy") in (None, "2C", "2S")
    )


def _numeric(value):
    return type(value) in (int, float) or (
        isinstance(value, (list, tuple)) and all(type(v) in (int, float) for v in value)
    )


def _measured(arms, extra_units, effectors):
    result = {}
    for name, measurement in arms.items():
        if name not in effectors or not isinstance(measurement, Mapping):
            continue
        fields = {
            k: v
            for k, v in strip_annotations(dict(measurement)).items()
            if k in _MEASUREMENTS | extra_units and _numeric(v)
        }
        if fields:
            result[name] = fields
    return result


def _images(items):
    if isinstance(items, Mapping):
        items = list(strip_annotations(dict(items)).values())
    require(isinstance(items, (list, tuple)), "Expected ordered observations")
    for item in items:
        if isinstance(item, bytes):
            mime = "image/png" if item.startswith(b"\x89PNG") else "image/jpeg"
            yield f"data:{mime};base64," + base64.b64encode(item).decode("ascii")
        else:
            require(isinstance(item, str) and item.strip(), "Invalid image")
            guard_droid_prompt("", item)
            yield item


def project_forward(
    record,
    cut,
    kind="describe",
    *,
    extra_units=(),
    effectors=("arm", "left", "right", "mobile_base"),
):
    """Clip first. Raw observations carry frame, state and images. No paths from source metadata."""
    require(
        kind in FORWARD | RETROSPECTIVE and type(cut) is int and cut >= 0,
        "Invalid projection",
    )
    retrospective = kind in RETROSPECTIVE
    frames = []
    if "observations" in record:
        for row in record["observations"]:
            t = row["frame"]
            require(type(t) is int and t >= 0, "Invalid observation time")
            if retrospective or t <= cut:
                frames.append(row)
        times = [row["frame"] for row in frames]
        require(times and times == sorted(set(times)), "No ordered prefix")
    task = record.get("task", "")
    require(isinstance(task, str), "Task must be text")
    payload = {"task": task}
    images = []
    if frames:
        observations = []
        for row in frames:
            current = list(_images(row.get("images", [])))
            observations.append(
                {
                    "frame": row["frame"],
                    "state": _measured(
                        row.get("state", {}), set(extra_units), effectors
                    ),
                    "image_count": len(current),
                }
            )
            images.extend(current)
        payload["observations"] = observations
        payload["arms"] = observations[-1]["state"]
    else:
        before = record.get("state_before", {})
        t = before.get("frame", record.get("start_frame", cut))
        require(type(t) is int and 0 <= t <= cut, "Future snapshot")
        arms = record.get("arms_before", before.get("grippers", {}))
        payload["arms"] = _measured(arms, set(extra_units), effectors)
        if "mobile_base" in before:
            payload["arms"].update(
                _measured({"mobile_base": before["mobile_base"]}, set(), effectors)
            )
        images.extend(_images(record.get("images_before", [])))
        if retrospective:
            images.extend(_images(record.get("images_after", [])))
    if kind == "predict" or retrospective:
        for key in (
            "candidate_skills",
            "candidate_action",
            "action_payload",
            "command",
        ):
            if record.get(key):
                payload[
                    "candidate_skills"
                    if key == "candidate_skills"
                    else "candidate_action"
                ] = public_action(record[key])
                break
    guard_droid_prompt("", payload)
    if retrospective:
        for key in ("result", "transition", "after_state"):
            if key in record:
                payload[key] = record[key]
    return CausalForwardView(
        kind,
        cut,
        payload,
        tuple(images),
        "posthoc" if retrospective else "observations_only",
    )


def project_discrete(turn, kind="describe"):
    """Open just the detached pre-call prefix, even when a post-image has the same step."""
    require(kind in FORWARD, "Expected a forward view")
    cut = turn["step"]
    prefix = [obs for obs in turn["observations"] if obs["frame"] <= cut]
    inputs = {"observations": prefix, "task": turn.get("task", "")}
    if kind == "predict":
        inputs["command"] = turn["command"]
    view = project_forward(inputs, cut, kind)
    payload = thaw(view.payload)
    for row, obs in zip(payload["observations"], prefix, strict=True):
        if "text" in obs:
            require(isinstance(obs["text"], str), "Invalid observation text")
            guard_droid_prompt("", obs["text"])
            row["text"] = obs["text"]
    return CausalForwardView(kind, cut, payload, view.images, view.provenance)


def project_packet(
    packet, read_views, cut, kind="describe", *, frames=None, candidate_action=None
):
    """Choose observation times before opening any camera. Use no event or editor cues."""
    require(
        kind in FORWARD and type(cut) is int and 0 <= cut < packet.n,
        "Invalid forward cutoff",
    )
    times = (
        [cut]
        if frames is None
        else sorted({t for t in frames if type(t) is int and 0 <= t <= cut})
    )
    require(times and times[-1] == cut, "Include the current observation")
    rows = []
    for t in times:
        images = native_views(read_views(t), packet.profile)
        rows.append(
            {
                "frame": t,
                "state": packet.trajectory[t]["state"],
                "images": [encode_png(images[k]) for k in packet.profile.cameras],
            }
        )
    return project_forward(
        {
            "observations": rows,
            "task": packet.task,
            "candidate_action": candidate_action,
        },
        cut,
        kind,
        effectors=packet.profile.effectors,
    )


def forward_request(view, model):
    require(
        view.kind in FORWARD and view.provenance == "observations_only",
        "Retrospective request",
    )
    frames = []
    for i, image in enumerate(view.images):
        if image.startswith("data:image/"):
            mime, data = image[5:].split(";base64,", 1)
            frame = CameraFrame(camera=f"view_{i}", image_base64=data, mime_type=mime)
        else:
            frame = CameraFrame(camera=f"view_{i}", path=image)
        frames.append(frame)
    instructions = {
        "describe": "Describe the visible state now.",
        "decide": "Choose the next action.",
        "slow_act": "Plan the next control sequence.",
        "predict": "Predict the effect of the proposed action.",
    }
    return InvokeRequest(
        model=model,
        schema_name=view.kind,
        frames=tuple(frames),
        messages=(
            {"role": "system", "content": instructions[view.kind]},
            {"role": "user", "content": canonical_json(thaw(view.payload))},
        ),
    )
