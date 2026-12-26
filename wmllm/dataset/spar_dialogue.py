"""Render wmLLM instructions for the original SPAR cm/rad incremental targets."""

import re

from wmllm.protocols.eef_delta import compact_delta_reply, render_delta_system
from wmllm.protocols.robot_profile import (
    checked_profile,
    robot_profiles,
    source_embodiment_policy,
)

from .spar import V3_TASK_TAGS

_PREFIX = "<think>\n"
_VIEWS = {"subtask_multiturn": "control", "rot_multiturn": "control", "multistep_waypoints": "future_action",
          "idm": "idm", "grounding_2d3d": "grounding_2d3d"}
_MEDIA = re.compile(r"\[([^\[\]]+)\]<image>")


def delta_system_prompt(*, view, embodiment, width, cameras, task, camera=None):
    return render_delta_system(
        view=view, tag=V3_TASK_TAGS[view], robot=checked_profile(embodiment, width, cameras),
        width=width, cameras=cameras, task=task, camera=camera,
    )


def v4_sample(doc):
    """Keep measured inputs and reasoning, omitting only exact zeros in action deltas."""
    kind, tag = doc["task_type"], doc["embodiment"]
    view = _VIEWS[kind]
    allowed = source_embodiment_policy(doc["source"], tag)
    if ("subtask_multiturn" if view == "future_action" else kind) not in allowed:
        raise ValueError("Unsupported source task")
    system, *body = doc["messages"]
    if (system["role"] != "system" or not body or len(body) % 2
            or (view != "control" and len(body) != 2)):
        raise ValueError("Malformed SPAR dialogue")
    environment, _, task = system["content"].partition("## TASK\n")
    header, _, cameras = environment.partition("Cameras:\n")
    width = re.search(r"0 closed, ([0-9.]+) open", header)
    if not width or "with +z pointing upward" not in header:
        raise ValueError("Unknown SPAR measurement conventions")
    cameras = cameras.partition("\n\n")[0].strip()
    names = [line[2:].split(":", 1)[0] for line in cameras.splitlines()]
    camera = None
    if view == "grounding_2d3d":
        camera, = names = _MEDIA.findall(body[0]["content"])
    elif view == "idm":
        names = [f"{phase}:{name}" for phase in ("before", "after") for name in names]
    if len(doc["images"]) != len(names) * (len(body) // 2):
        raise ValueError("Unexpected SPAR image count")
    prompt = delta_system_prompt(view=view, embodiment=tag, width=float(width[1]), cameras=cameras,
                                 task=task.strip(), camera=camera)
    messages = [{"role": "system", "content": prompt}]
    for user, answer in zip(body[::2], body[1::2], strict=True):
        if user["role"] != "user" or _MEDIA.findall(user["content"]) != names:
            raise ValueError("SPAR camera order mismatch")
        if (answer["role"] != "assistant" or not answer["content"].startswith(_PREFIX)
                or answer["supervised_from"] != len(_PREFIX) or answer["supervise_end"] is not True):
            raise ValueError("Unsupported SPAR supervision boundary")
        reply = compact_delta_reply(answer["content"], view=view, arms=robot_profiles()[tag]["arms"])
        messages.extend((dict(user), {"role": "assistant", "content": reply}))
    return messages, doc["images"]


def encoded_dialogue(template, row):
    """Encode images and conversation with Swift, applying the SPAR answer boundaries."""
    tokenizer = template.tokenizer
    prefix = tokenizer.encode(_PREFIX, add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    messages = [dict(message) for message in row["messages"]]
    replies = messages[2::2]
    for reply in replies:
        text = reply["content"]
        if reply["role"] != "assistant" or not text.startswith(_PREFIX):
            raise ValueError("Expected a SPAR assistant reply")
        # Swift accepts pretokenized replies. Keep the two newlines of an empty
        # thought separate since the first is context and the second is a target.
        reply["content"] = prefix + tokenizer.encode(text[len(_PREFIX):], add_special_tokens=False)
    encoded = template.encode(dict(row, messages=messages), return_length=True)
    ids = encoded["input_ids"]
    labels = [-100] * len(ids)
    cursor = 0
    for reply in replies:
        start = ids.index(prefix[0], cursor)
        body = reply["content"]
        cursor = start + len(body) + 1
        if ids[start:cursor] != body + [end]:
            raise ValueError("Swift changed or truncated a SPAR assistant reply")
        if reply.get("loss") is not False:
            first = start + len(prefix)
            labels[first:cursor] = ids[first:cursor]
    encoded["labels"] = labels
    if "loss_scale" in encoded:
        encoded["loss_scale"] = [float(label != -100) for label in labels]
    return encoded
