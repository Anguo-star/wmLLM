"""Lazy, model-free projection of verified turns and reviewed annotation/control pairs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from wmllm.api.protocol import EefDeltaProtocol
from wmllm.protocols.robot_profile import robot_profiles, source_part_keys

from .sim_adapters import SimEnvAdapter, adapter_for
from .validation.forward import (
    LEGACY_DISTILL,
    LEGACY_V1,
    VERSION,
    compact,
    contains_private,
    messages,
    parse_teacher_reply,
    protocol_for,
    public_measurement,
)


@dataclass(frozen=True)
class SFTSpec:
    task: str
    state: dict
    raw_text: str
    mode: str
    images: tuple
    metadata: dict
    history: tuple = ()
    feedback: dict | None = None
    measured_outcomes: list | None = None
    robot: str = "fineart"
    limit: int = 16
    include_subtask: bool = True
    has_memory: bool = False
    version: str = VERSION


def _protocol(robot, mode, limit, include_subtask, version=VERSION):
    if isinstance(robot, SimEnvAdapter):
        return robot.protocol(mode, limit, include_subtask, version=version)
    if robot == "fineart":
        return protocol_for(mode, limit, include_subtask, version=version)
    options = {
        "action_mode": "fast" if mode == "action" else mode,
        "max_steps_per_turn": limit,
        "include_subtask": include_subtask,
    }
    if robot == "robodojo":
        return EefDeltaProtocol(
            embodiment="RoboDojo ARX-X5 bimanual",
            frame="Shared frame at the mounting midpoint with +x forward, +y left and +z up.",
            reference_point="Recorded ARX-X5 end-effector reference point.",
            cameras={
                "head": "Fixed overhead camera. Image up is +x and image left is +y.",
                "left_wrist": "Moving camera on the left gripper.",
                "right_wrist": "Moving camera on the right gripper.",
            },
            **options,
        )
    profile = robot_profiles().get(robot)
    if profile is None:
        raise ValueError("Unknown robot profile")
    return EefDeltaProtocol(
        embodiment=robot,
        frame=profile["frame"],
        reference_point=profile["reference_point"],
        arms=tuple(profile["arms"]),
        width_cm=profile["gripper"]["max_width_mm"] / 10,
        cameras={c["name"]: c["type"] + " camera" for c in profile["cameras"]},
        **options,
    )


def _start_times(record):
    cutoffs = {}
    for unit in ("step", "frame"):
        key = "start_" + unit
        starts = [obj[key] for obj in (record, record["action"]) if key in obj]
        if starts:
            if any(type(t) is not int or t < 0 or t != starts[0] for t in starts):
                raise ValueError("Invalid or conflicting start time")
            cutoffs[unit] = starts[0]
    if not cutoffs:
        raise ValueError("Missing start time")
    return cutoffs


def _confirmed_memory(record, cutoffs):
    for entry in record.get("prior_memory", record["state_before"].get("prior_memory", ())):
        # Discrete visibility alone does not establish confirmation. Sealed frame
        # entries encode it in confirmed_frame without a separate status field.
        if not entry.keys() & {"confirmed", "status", "memory_status", "confirmed_frame", "confirmed_step"}:
            continue
        if entry.get("confirmed", True) is not True or any(
            entry.get(k, "confirmed") != "confirmed" for k in ("status", "memory_status")
        ):
            continue
        times = [
            (unit, entry[key])
            for unit in ("step", "frame")
            for key in ("visible_" + unit, "confirmed_" + unit)
            if key in entry
        ]
        if not times or any(type(t) is not int or not 0 <= t <= cutoffs.get(unit, -1) for unit, t in times):
            continue
        if "memory" in entry:
            if "confirmed_frame" not in entry or not isinstance(entry["memory"], list):
                continue
            texts = entry["memory"]
        else:
            texts = [entry.get("text")]
        if texts and all(isinstance(t, str) and t.strip() for t in texts):
            yield " ".join(texts)


def _prose(sentence, names):
    sentence = re.sub(r"^At step \d+, ", "", sentence.strip(), flags=re.IGNORECASE)
    for key, label in names.items():
        sentence = sentence.replace(key, label)
    return sentence[:1].upper() + sentence[1:].replace("_", " ")


def adapt_posthoc(
    record,
    *,
    state,
    action_json,
    forward,
    history=(),
    robot="fineart",
    limit=16,
    images=(),
    measured_outcomes=None,
    include_subtask=True,
    forward_state=None,
):
    """Pair a continuous v4 slice with reviewed forward prose. Never infer a plan from results.

    For posthoc_2A, forward_state must independently describe the scene at the slice start.
    The annotation's state, action description and transition reasoning are then off limits.
    """
    provenance = record.get("provenance", {})
    unsafe = (
        provenance.get("pre_state_mode") == "posthoc_2A"
        or record.get("pre_state_mode") == "posthoc_2A"
        or provenance.get("forward_safe_pre_state") is False
    )
    if unsafe and (not forward_state or forward_state is record["state_before"]):
        raise ValueError("posthoc_2A requires independent forward_state")
    before = forward_state if forward_state is not None else record["state_before"]
    cutoffs = _start_times(record)
    for unit in ("frame", "step"):
        if unit in before and (
            type(before[unit]) is not int or not 0 <= before[unit] <= cutoffs.get(unit, -1)
        ):
            raise ValueError("Scene outside forward time cutoff")
    memory = list(_confirmed_memory(record, cutoffs))
    evidence = memory[-1:]
    if not memory or forward.get("include_summary") or unsafe:
        evidence.append(before.get("summary"))
    for i in forward.get("relations", ()):
        evidence.append(before["relations"][i])
    for obj in before.get("objects", ()):
        if obj["id"] == forward.get("focus") and obj.get("contact_note"):
            evidence.append(obj["contact_note"])
    mode = next(reversed(json.loads(action_json)), None)
    if mode not in ("action", "actions", "rollout"):
        raise ValueError("Expected v4 control")
    profile = _protocol(robot, mode, limit, include_subtask)
    state = public_measurement(state, arms=profile.arms, width_cm=profile.width_cm)
    intent = forward.get("motion")
    if (
        not isinstance(intent, str)
        or not intent.strip()
        or not all(isinstance(s, str) and s.strip() for s in evidence)
    ):
        raise ValueError("Expected independent evidence and reviewed motion")
    for side in profile.arms:
        arm, gripper = source_part_keys(side)
        for key, value in (("width", state[gripper]["width"]), ("z", state[arm]["z"])):
            intent = intent.replace("{" + side + "_" + key + "}", f"{value:.1f}")
    plan = (intent, forward.get("mechanism"), forward.get("criterion"))
    if not all(isinstance(s, str) and s.strip() for s in plan):
        raise ValueError("Expected forward motion, mechanism and criterion")
    names = forward.get("object_names", {})
    reason = "\n\n".join(" ".join(_prose(s, names) for s in block) for block in (evidence, plan))
    return SFTSpec(
        task=record["task"],
        state=state,
        raw_text=f"<think>\n{reason}\n</think>\n\n{action_json}",
        mode=mode,
        images=tuple(images),
        metadata={"record_id": record.get("record_id"), "robot": robot},
        history=tuple(history),
        measured_outcomes=measured_outcomes,
        robot=robot,
        limit=limit,
        include_subtask=include_subtask,
        has_memory=bool(memory),
    )


def adapt_generated(row, images=None, *, history=None):
    """Use verified public history and current frames only. Outcomes are fast targets only."""
    if row["supervision"]["loss"] is not True:
        raise ValueError("Unsupervised turn")
    observation = row["observation"]
    adapter = adapter_for(row)
    if (images is None or "frames" in observation) and observation.get(
        "frames", {}
    ).keys() != adapter.cameras.keys():
        raise ValueError("Unexpected generated camera views")
    if images is None:
        images = [observation["frames"][name] for name in adapter.cameras]
    if len(images) != len(adapter.cameras):
        raise ValueError("Image count differs from simulator camera count")
    if history is None:
        # The verified ledger stores its executed prefix inside the public user message.
        user = row["messages"][-1]["content"]
        prefix = user.partition("\nExecuted prefix (oldest first)\n")[2]
        history = json.loads(prefix.splitlines()[0]) if prefix else ()
    version = row.get("reasoning_version")
    return SFTSpec(
        task=row["instruction"],
        state=public_measurement(observation["state"], profile=adapter),
        robot=adapter.metadata.get("env_id", "fineart"),
        raw_text=row["teacher_reply"]["raw_text"],
        mode=row["request_mode"],
        images=tuple(images),
        history=tuple(history),
        feedback=row["feedback_in"],
        measured_outcomes=row["execution"].get("measured_outcomes"),
        limit=row["max_steps_per_turn"],
        include_subtask=row["include_subtask"],
        version=version if version in (LEGACY_V1, LEGACY_DISTILL) else VERSION,
        metadata={
            **adapter.metadata,
            "episode_id": row["episode_id"],
            "turn": row["turn"],
            "split_group_id": row["layout_hash"],
        },
    )


def assemble_sft(spec, *, think_mode="cot"):
    if think_mode not in ("cot", "fast"):
        raise ValueError("Expected cot or fast")
    slow = think_mode == "cot"
    mode = spec.mode if slow else "rollout"
    robot = adapter_for(spec.metadata) if "env_id" in spec.metadata else spec.robot
    profile = _protocol(robot, spec.mode, spec.limit, spec.include_subtask, spec.version)
    if spec.images and len(spec.images) != len(profile.cameras):
        raise ValueError("Image count differs from robot camera count")
    if spec.history:
        history_protocol = _protocol(robot, "actions", 24, False)
        for item in spec.history:
            history_protocol.parse_response(compact(item))
    reply = parse_teacher_reply(
        spec.raw_text,
        request_mode=spec.mode,
        max_steps_per_turn=spec.limit,
        include_subtask=spec.include_subtask,
        version=spec.version,
        profile=profile,
        has_history=bool(spec.history or spec.has_memory),
        has_feedback=bool(spec.feedback),
    )
    content = spec.raw_text
    if not slow:
        if spec.measured_outcomes is None:
            raise ValueError("Fast supervision requires measured outcomes")
        obj = {"subtask": reply["subtask"]} if spec.include_subtask else {}
        obj["rollout"] = [
            {"action": a, "outcome": o} for a, o in zip(reply["actions"], spec.measured_outcomes, strict=True)
        ]
        content = compact(obj)
        profile = _protocol(robot, mode, spec.limit, spec.include_subtask, spec.version)
        profile.parse_response(content)
    prompt = messages(
        spec.task,
        spec.state,
        spec.history,
        spec.feedback,
        mode,
        spec.limit,
        slow=slow,
        include_subtask=spec.include_subtask,
        version=spec.version,
        profile=profile,
    )
    if contains_private(prompt[-1]["content"].replace("<image>", "")) or contains_private(content):
        raise ValueError("Private SFT content")
    return {
        "messages": [*prompt, {"role": "assistant", "content": content}],
        "images": list(spec.images),
        "metadata": dict(spec.metadata),
    }


class CoTSFTDataset:
    """Index specs or raw records paired with a lazy adapter, without materializing messages."""

    def __init__(self, records, *, think_mode="cot", adapter=None):
        self.records = records
        self.think_mode = think_mode
        self.adapter = adapter

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        item = self.records[index]
        return assemble_sft(self.adapter(item) if self.adapter else item, think_mode=self.think_mode)


def assemble_posthoc_sft_example(record, **kwargs):
    return {"messages": assemble_sft(adapt_posthoc(record, **kwargs))["messages"]}


def posthoc_examples():
    path = Path(__file__).parent / "validation/posthoc_examples.json"
    for example in json.loads(path.read_bytes()):
        label, source = example.pop("label"), example.pop("source")
        yield label, source, example["record"], assemble_posthoc_sft_example(**example)
