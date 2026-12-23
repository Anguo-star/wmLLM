"""Only these projections may cross the model boundary. No judge or environment objects."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from wmllm.api.physical_facts import FACTS_PROMPT
from wmllm.dataset.spar import compact
from wmllm.protocols.action_primitives import describe_primitives
from wmllm.protocols.robot_profile import read_config
from wmllm.protocols.robot_system_prompt import (
    PROTOCOL,
    render_system_prompt,
    task_config,
)

from .action_adapter import decode_action, profile_config, validate_state


def _text(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or any(t in value for t in ("<image>", "<|", "<think>"))
    ):
        raise ValueError("invalid public text")
    if re.search(
        r"\b(answer|ground_truth|after_state|command|reward|success|judge_ref|seed|trajectory_id|"
        r'future\w*|stage_goal_met|receipt|feedback|task|after_images|state_after|execution|end_state|physical_facts)\b["\s]*[:=]',
        value,
        re.IGNORECASE,
    ):
        raise ValueError("private field in public text")


def check_images(images, profile):
    if type(images) is not dict or list(images) != profile_config(profile)["cameras"]:
        raise ValueError("camera order mismatch")
    for image in images.values():
        # SPAR byte spans are permitted for alignment. Runtime prompts use encoded image bytes.
        if isinstance(image, bytes) and image:
            continue
        if (
            type(image) in (tuple, list)
            and len(image) == 3
            and type(image[0]) is int
            and type(image[1]) is int
            and image[0] >= 0
            and image[1] > 0
            and isinstance(image[2], str)
            and re.fullmatch("[a-f0-9]{64}", image[2])
        ):
            continue
        raise ValueError("invalid image")


@dataclass(frozen=True, slots=True)
class PublicObservation:
    profile: str
    images: dict
    state: dict
    cameras: str | None = None

    def __post_init__(self):
        check_images(self.images, self.profile)
        validate_state(self.state)
        if self.cameras is not None:
            if self.profile != "agibot":
                raise ValueError("unexpected camera override")
            _text(self.cameras)


@dataclass(frozen=True, slots=True)
class ControlPromptInput:
    before: PublicObservation
    task: str
    horizon: int = 1


@dataclass(frozen=True, slots=True)
class NextStatePromptInput:
    before: PublicObservation
    task: str
    step: dict


@dataclass(frozen=True, slots=True)
class IdmPromptInput:
    before: PublicObservation
    after_images: dict


@dataclass(frozen=True, slots=True)
class CounterfactualPromptInput:
    before: PublicObservation
    task: str
    candidates: tuple[list, list]  # already shuffled, no index or seed


@dataclass(frozen=True, slots=True)
class Prompt:
    system: str
    user: str
    images: tuple
    history: tuple[tuple[Prompt, str], ...] = ()

    def __post_init__(self):
        if self.user.count("<image>") != len(self.images) or "<image>" in self.system:
            raise ValueError("image slot mismatch")


@lru_cache(maxsize=1)
def _sources():
    return (PROTOCOL / "system.template.txt").read_text().strip(), read_config(PROTOCOL / "actions.yaml")


def _system(obs, view, horizon):
    cfg = profile_config(obs.profile)
    cameras = obs.cameras or "\n".join(f"- {name}: raw RGB" for name in cfg["cameras"])
    if obs.profile == "agibot":
        doc = {
            "embodiment": cfg["embodiment"],
            "width_cm": cfg["gripper"]["sensor_mm"] / 10,
            "cameras": cameras,
        }
        return render_system_prompt(doc, view, horizon=horizon)
    task = task_config(view)
    template, actions = _sources()
    template = re.sub(r"(?m)^measured_opening is .*?$", cfg["opening"], template)
    return template.format(
        embodiment=cfg["embodiment"],
        arms="left and right arms", control_arm="each arm", state_arm="Each arm",
        pose_dof=6,
        frame=cfg["frame"],
        reference_point=cfg["reference_point"],
        feedback="Measurements may lag commands.",
        cameras=cameras,
        camera_rules="Wrist cameras move with their arms.",
        primitives=describe_primitives(actions["primitives"]),
        execution=actions["execution"],
        history=task["history"],
        instruction=task["instruction"].format(steps=horizon),
        response=actions["responses"][task["output"]].format(steps=horizon),
    )


def render_prompt(data, *, blind=False) -> Prompt:
    """transition_idm and idm have exactly the same public projection."""
    if type(data) not in (
        ControlPromptInput,
        NextStatePromptInput,
        IdmPromptInput,
        CounterfactualPromptInput,
    ):
        raise TypeError("expected a public prompt input")
    obs = data.before
    if type(obs) is not PublicObservation:
        raise TypeError("expected PublicObservation")
    obs.__post_init__()  # recheck mutable payloads immediately before rendering
    horizon = 1
    frames = list(obs.images.items())
    if isinstance(data, IdmPromptInput):
        view = "idm"
        check_images(data.after_images, obs.profile)
        frames = [("before:" + k, v) for k, v in frames]
        if not blind:
            frames += [("after:" + k, v) for k, v in data.after_images.items()]
    else:
        _text(data.task)
        if isinstance(data, ControlPromptInput):
            horizon = data.horizon
            if type(horizon) is not int or horizon not in (1, 2, 3, 4):
                raise ValueError("invalid horizon")
            view = "control" if horizon == 1 else "future_action"
        else:
            view = "next_state"
        if blind:
            if not isinstance(data, CounterfactualPromptInput):
                raise ValueError("unexpected blind view")
            frames = []
    system = _system(obs, view, horizon)
    user = "".join(f"[{name}]<image>" for name, _ in frames) + "\n"
    if task_config(view)["include_task"]:
        user += f"TASK: {data.task}\n"
    user += "CURRENT STATE: " + compact(obs.state)
    if isinstance(data, NextStatePromptInput):
        action = compact({"steps": [data.step]})
        decode_action(action)
        user += "\nCOMMAND: " + action
    elif isinstance(data, CounterfactualPromptInput):
        system = system.split("## HISTORY")[0] + (
            "## PREDICTION\nPredict both independent continuations from the same start. "
            "Return JSON with keys A and B. Each value is an object."
            + FACTS_PROMPT
            + " Optionally include probability (0..1 for stage_goal_met) and "
            "events (boolean slipped and released) beside physical_facts."
        )
        if type(data.candidates) is not tuple or len(data.candidates) != 2:
            raise ValueError("expected two candidates")
        for label, steps in zip("AB", data.candidates):
            action = compact({"steps": steps})
            decode_action(action, horizon=len(steps))
            user += f"\n{label}: " + action
    elif view == "future_action":
        user += f"\nPredict {horizon} steps."
    elif blind:
        system = system.split("## HISTORY")[0] + (
            "## HISTORY\nOnly BEFORE is available. Predict one command from the initial observation.\n\n"
            "## RESPONSE" + system.split("## RESPONSE")[-1]
        )
    return Prompt(system, user, tuple(v for _, v in frames))
