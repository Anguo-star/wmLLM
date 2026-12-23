"""Load physical facts and check them against each source document."""

import re
from functools import lru_cache
from pathlib import Path

import yaml

from wmllm._yaml import UniqueKeyLoader

ROOT = Path(__file__).resolve().parents[2] / "configs" / "protocols"
ARMS = ("left", "right")


def read_config(path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)


@lru_cache(maxsize=1)
def robot_profiles():
    profiles = {}
    for path in sorted((ROOT / "robots").glob("*.yaml")):
        profile = read_config(path)
        tag = profile["embodiment"]
        if tag in profiles:
            raise ValueError(f"Duplicate robot profile: {tag}")
        names = [c["name"] for c in profile["cameras"]]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"Invalid camera list in {path}")
        profiles[tag] = profile
    return profiles


def checked_profile(embodiment, width_cm, cameras):
    """Validate the shared-frame SPAR adapter, preserving its per-window projections."""
    profile = robot_profiles().get(embodiment)
    if profile is None:
        raise ValueError("unknown_embodiment")
    if tuple(profile["arms"]) != ARMS or profile["controllable_pose_dof"] != 6:
        raise ValueError("unsupported_control_space")
    if width_cm <= 0 or width_cm != profile["gripper"]["max_width_mm"] / 10:
        raise ValueError("gripper_width_mismatch")
    names = [c["name"] for c in profile["cameras"]]
    lines = cameras.splitlines()
    if len(lines) != len(names) or any(
        not re.fullmatch(r"- " + re.escape(name) + r": +\S.*", line)
        for name, line in zip(names, lines)
    ) or any(token in cameras for token in ("<|", "<image>", "<think>")):
        raise ValueError("camera_profile_mismatch")
    return profile
