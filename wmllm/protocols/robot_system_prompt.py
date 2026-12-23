"""Render the same EEF protocol for streaming, template checks and HTML review."""

import hashlib
from functools import lru_cache
from pathlib import Path

from .action_primitives import describe_primitives
from .robot_profile import (
    ROOT,
    SINGLE,
    checked_profile,
    read_config,
    source_embodiment_policy,
)

PROTOCOL = ROOT / "action" / "eef_primitives_v1"


def prompt_revision():
    """Include prompt sources in the dataset snapshot and review cache keys."""
    digest = hashlib.sha256()
    sources = [PROTOCOL / name for name in ("system.template.txt", "actions.yaml", "tasks.yaml")]
    sources += sorted((ROOT / "robots").glob("*.yaml"))
    sources += sorted(Path(__file__).parent.glob("*.py"))
    for path in sources:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _protocol():
    template = (PROTOCOL / "system.template.txt").read_text(encoding="utf-8").strip()
    actions = read_config(PROTOCOL / "actions.yaml")
    tasks = read_config(PROTOCOL / "tasks.yaml")
    # These are invariants of the sample builder. Fail on a leaking or inconsistent recipe.
    for view, steps in (("control", 1), ("future_action", "horizon"), ("next_state", None), ("idm", 1),
                        ("grounding_2d3d", 1)):
        task = tasks[view]
        output = {"next_state": "state", "grounding_2d3d": "grounding_2d3d"}.get(view, "action")
        if (task["include_task"] is not (view != "idm") or task.get("steps") != steps
                or task["output"] != output):
            raise ValueError(f"Task settings disagree with the {view} training target")
    return template, actions, tasks


def task_config(view):
    return _protocol()[2][view]


def render_system_prompt(doc, view, *, horizon=None, camera=None):
    template, actions, tasks = _protocol()
    task = tasks[view]
    robot = checked_profile(doc["embodiment"], doc["width_cm"], doc["cameras"])
    single = tuple(robot["arms"]) == SINGLE
    wording = actions["single"] if single else actions
    cameras, rules = doc["cameras"], robot["camera_rules"]
    if view == "grounding_2d3d":
        if (view not in source_embodiment_policy(doc.get("source"), doc["embodiment"])
                or camera not in ("ext1", "ext2")):
            raise ValueError("invalid_grounding_camera")
        cameras = next(line for line in cameras.splitlines() if line.startswith(f"- {camera}:"))
        rules = "Both points are normalized to the single fixed exterior image shown."
    elif camera is not None:
        raise ValueError("Unexpected single camera")
    steps = task.get("steps")
    if steps == "horizon":
        if horizon not in (2, 3, 4):
            raise ValueError("Expected a future action horizon of 2, 3 or 4")
        steps = horizon
    width_cm = robot["gripper"]["max_width_mm"] / 10
    return template.format(
        embodiment=robot["embodiment"], arms="one arm" if single else "left and right arms",
        control_arm="the arm" if single else "each arm", state_arm="The arm" if single else "Each arm",
        pose_dof=robot["controllable_pose_dof"], frame=robot["frame"], reference_point=robot["reference_point"],
        max_width_cm=width_cm,
        feedback=robot["feedback"], cameras=cameras, camera_rules=rules,
        primitives=describe_primitives(actions["primitives"]), execution=wording["execution"],
        history=task["history"], instruction=task["instruction"].format(steps=steps),
        response=wording["responses"][task["output"]].format(steps=steps),
    )
