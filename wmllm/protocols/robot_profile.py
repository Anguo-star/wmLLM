"""Load physical facts and check them against each source document."""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import yaml

from wmllm._yaml import UniqueKeyLoader

ROOT = Path(__file__).resolve().parents[2] / "configs" / "protocols"
ARMS = ("left", "right")
SINGLE = ("arm",)
TASK_KINDS = {"subtask_multiturn": "control", "rot_multiturn": "rotation",
              "idm": "idm", "grounding_2d3d": "grounding_2d3d"}


def read_config(path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)


@lru_cache(maxsize=1)
def _spar():
    return read_config(ROOT / "robots/spar.yaml")


@lru_cache(maxsize=1)
def robot_profiles():
    base = {"frame_kind": "shared_base", **read_config(ROOT / "robots/agibot.yaml")}
    config = _spar()
    profiles = {base["embodiment"]: base}
    for tag, overrides in config["embodiments"].items():
        if tag in profiles or "embodiment" in overrides:
            raise ValueError(f"Duplicate robot profile: {tag}")
        defaults = config["defaults"].get(overrides.get("frame_kind"), {})
        profiles[tag] = {**base, **defaults, **overrides, "embodiment": tag}
    for tag, profile in profiles.items():
        arms = tuple(profile["arms"])
        frame = profile["frame_kind"]
        if (arms not in (ARMS, SINGLE) or profile["controllable_pose_dof"] != 6
                or frame not in ("shared_base", "parallel_bases", "single_base")
                or (frame == "single_base") != (arms == SINGLE)):
            raise ValueError(f"Invalid control space for {tag}")
        names = [c["name"] for c in profile["cameras"]]
        if not names or not all(names) or len(set(names)) != len(names):
            raise ValueError(f"Invalid camera list for {tag}")
    for entries in config["sources"].values():
        for tag, tasks in entries.items():
            if tag not in profiles or not tasks or set(tasks) - TASK_KINDS.keys() or len(set(tasks)) != len(tasks):
                raise ValueError(f"Invalid SPAR task policy for {tag}")
    return profiles


def source_embodiment_policy(source, embodiment):
    """Return allowed source task types for exactly this pair."""
    robot_profiles()
    try:
        return tuple(_spar()["sources"][source][embodiment])
    except KeyError as exc:
        raise ValueError(f"Unsupported SPAR source/embodiment: {source}/{embodiment}") from exc


def source_part_keys(arm):
    if arm == "arm":
        return "arm", "gripper"
    if arm in ARMS:
        return arm + "_arm", arm + "_gripper"
    raise ValueError("unsupported_arm")


def quality_policy(source, embodiment, shard=None):
    source_embodiment_policy(source, embodiment)
    rules = _spar()["quality"]
    return {
        "rotation": rules["rotation"].get(source, {}).get(embodiment),
        "audited_rotation_artifact": rules["audited_rotation_artifact"].get(shard, []),
    }


def conversion_signature(source, embodiment, shard):
    """Fingerprint conversion inputs for one shard, independently of prompt-only edits."""
    tasks = source_embodiment_policy(source, embodiment)
    profile = robot_profiles()[embodiment]
    inputs = {
        "version": 1, "source": source, "embodiment": embodiment,
        "tasks": {t: TASK_KINDS[t] for t in tasks},
        "profile": {k: profile[k] for k in ("arms", "frame_kind", "cameras", "gripper")},
        "quality": quality_policy(source, embodiment, shard),
    }
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def conversion_matches(report, source, embodiment, shard):
    if "conversion" in report:
        return (report.get("source") == source and report.get("embodiment") == embodiment
                and report["conversion"] == conversion_signature(source, embodiment, shard))
    # Pre-policy summaries had no source fields. Their canonical chunk names carry both.
    return (source == "agibotworld-beta" and embodiment == "dualarm3cam_agibot"
            and re.fullmatch(r"chunk_00[0-8][0-9]_" + re.escape(f"{source}__{embodiment}"), shard) is not None
            and "source" not in report and "embodiment" not in report
            and not quality_policy(source, embodiment, shard)["audited_rotation_artifact"])


def checked_profile(embodiment, width_cm, cameras):
    """Validate the SPAR adapter, preserving its per-window projections."""
    profile = robot_profiles().get(embodiment)
    if profile is None:
        raise ValueError("unknown_embodiment")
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
