"""Render the same EEF protocol for streaming, template checks and HTML review."""

import hashlib
from functools import lru_cache
from pathlib import Path

from .action_primitives import describe_primitives
from .robot_profile import ROOT, checked_profile, read_config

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
    for view, steps in (("control", 1), ("future_action", "horizon"), ("next_state", None), ("idm", 1)):
        task = tasks[view]
        if (task["include_task"] is not (view != "idm") or task.get("steps") != steps
                or task["output"] != ("state" if view == "next_state" else "action")):
            raise ValueError(f"Task settings disagree with the {view} training target")
    return template, actions, tasks


def task_config(view):
    return _protocol()[2][view]


def render_system_prompt(doc, view, *, horizon=None):
    template, actions, tasks = _protocol()
    task = tasks[view]
    robot = checked_profile(doc["embodiment"], doc["width_cm"], doc["cameras"])
    steps = task.get("steps")
    if steps == "horizon":
        if horizon not in (2, 3, 4):
            raise ValueError("Expected a future action horizon of 2, 3 or 4")
        steps = horizon
    width_cm = robot["gripper"]["max_width_mm"] / 10
    return template.format(
        embodiment=robot["embodiment"], arms=" and ".join(robot["arms"]),
        pose_dof=robot["controllable_pose_dof"], frame=robot["frame"], reference_point=robot["reference_point"],
        max_width_cm=width_cm,
        feedback=robot["feedback"], cameras=doc["cameras"], camera_rules=robot["camera_rules"],
        primitives=describe_primitives(actions["primitives"]), execution=actions["execution"],
        history=task["history"], instruction=task["instruction"].format(steps=steps),
        response=actions["responses"][task["output"]].format(steps=steps),
    )
