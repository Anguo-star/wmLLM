"""Editable offline scenes. Keep unit conversion out of reset, step and dataset readers."""

from __future__ import annotations

import math
from decimal import Decimal
from pathlib import Path

import yaml

from wmllm.env import kinematics

ROBOT_FIELDS = (
    "profile_id",
    "dof",
    "controller_mode",
    "physics_profile",
    "gripper_range_mm",
    "urdf_sha256",
    "intrinsics_sha256",
)
_LENGTHS = ("wall_thickness", "floor_thickness", "hinge_travel")


class _SceneLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError(f"Duplicate YAML key in mapping at line {node.start_mark.line + 1}")
        return result


def _fields(mapping, required, optional=()):
    if not isinstance(mapping, dict):
        raise TypeError(f"Expected mapping with {sorted(required)}")
    missing = set(required) - mapping.keys()
    extra = mapping.keys() - required - set(optional)
    if missing or extra:
        raise ValueError(f"Missing fields {sorted(missing)}, unexpected fields {sorted(extra)}")


def _metres(mm, scale=1000):
    if type(mm) not in (float, int) or not math.isfinite(mm):
        raise ValueError(f"Expected a finite length in mm, got {mm!r}")
    return mm / scale


def _object(item):
    obj = dict(item)
    if "pos_m" in obj or "size_m" in obj:
        raise ValueError("Use dimensions_mm and center_mm in scene YAML")
    for key in _LENGTHS:
        if key + "_m" in obj:
            raise ValueError(f"Use {key}_mm in scene YAML")
        if key + "_mm" in obj:
            obj[key + "_m"] = _metres(obj.pop(key + "_mm"))
    obj["size_m"] = [_metres(v, 2000) for v in obj.pop("dimensions_mm")]
    if obj.get("static"):
        obj["pos_m"] = [_metres(v) for v in obj.pop("center_mm")]
    elif "center_mm" in obj or "yaw_rad" in obj:
        raise ValueError(f"Supply the movable pose of {obj['name']} in the observation")
    return obj


def _calibration_key(config):
    """A pixel map is tied to the camera setup, table and target heights."""
    scene = config["scene"]
    heights = {o["name"]: o["dimensions_mm"][2] for o in scene["objects"] if not o.get("static")}
    return kinematics.digest(
        [
            config["robot"],
            scene["cameras"],
            scene["render_resolution"],
            scene["table_z_mm"],
            heights,
            config["planes"],
        ]
    )


def read_scene(path: Path):
    try:
        config = yaml.load(path.read_text(encoding="utf-8"), Loader=_SceneLoader)
    except yaml.YAMLError as exc:
        raise ValueError(str(exc)) from exc
    if not isinstance(config, dict):
        raise TypeError("Expected a scene mapping")
    if config.get("program") == "inspatio_mujoco":
        fields = {"program", "scene_ref", "package", "contract_sha256", "backend_sha256",
                  "split", "views", "task"}
        _fields(config, fields, {"batch", "policy_sha256"})
        if "batch" in config:
            if "policy_sha256" not in config:
                raise ValueError("Batch preparation requires a pinned reference policy")
            _fields(config["batch"], {
                "seed", "x_mm", "y_mm", "validation_every", "contact_time_ms",
                "yaw_deg", "mass_scale", "friction_scale",
            })
        views = config["views"]
        cameras = {"front", "left_wrist", "right_wrist"}
        if not isinstance(views, list) or not set(views) <= cameras or len(views) != len(set(views)):
            raise ValueError("Invalid camera list")
        _fields(config["task"], {"instruction", "goal", "judge_ref"})
        if config["split"] != "dev" or config["scene_ref"].partition("@")[0] != path.stem:
            raise ValueError("Expected the public dev split and a scene_ref matching the YAML filename")
        if config["task"]["goal"] != {"object": "active_product", "container": "basket"}:
            raise ValueError("The PiPER judge only supports placing the active product in the basket")
        if config["task"]["judge_ref"] != "retail_lift_release_park@v1":
            raise ValueError("Unsupported PiPER judge")
        return config
    if config.get("program") == kinematics.PROGRAM:
        _fields(config, {"program", "robot", "fps"})
        if type(config["fps"]) not in (int, float) or not math.isfinite(config["fps"]) or config["fps"] <= 0:
            raise ValueError("Expected positive fps")
        return config
    if config.get("program") != "trossen_tabletop_v1":
        raise ValueError("Expected trossen_tabletop_v1, robot_kinematics_v1 or inspatio_mujoco")
    _fields(config, {"program", "robot", "scene", "task"}, {"parent", "planes", "calibration_sha256"})
    _fields(config["robot"], ROBOT_FIELDS)
    _fields(config["task"], {"instruction", "goal"})
    _fields(config["task"]["goal"], {"type", "object", "socket"})
    if not isinstance(config["task"]["instruction"], str) or not config["task"]["instruction"].strip():
        raise ValueError("Expected a nonempty task instruction")
    scene = config["scene"]
    _fields(scene, {"table_z_mm", "cameras", "render_resolution", "objects"}, {"table_rgba"})
    if ("planes" in config or "calibration_sha256" in config) and (
        config.get("calibration_sha256") != _calibration_key(config)
    ):
        raise ValueError("Calibration mismatch. Remove planes and calibration_sha256 and recalibrate")
    scene["table_z_m"] = _metres(scene.pop("table_z_mm"))
    scene["objects"] = [_object(obj) for obj in scene["objects"]]
    return config


def _tabletop_config(model):
    def mm(value, scale=1000):
        # Avoid turning e.g. 0.0071 m into 7.1000000000000005 mm in editable files.
        length = Decimal(str(value)) * scale
        return int(length) if length == int(length) else float(length)

    template = model["template"]
    scene = dict(template["scene"])
    scene["table_z_mm"] = mm(scene.pop("table_z_m"))
    scene["objects"] = [dict(obj) for obj in scene["objects"]]
    for obj in scene["objects"]:
        obj["dimensions_mm"] = [mm(v, 2000) for v in obj.pop("size_m")]
        if obj.get("static"):
            obj["center_mm"] = [mm(v) for v in obj.pop("pos_m")]
        for key in _LENGTHS:
            if key + "_m" in obj:
                obj[key + "_mm"] = mm(obj.pop(key + "_m"))
    task = {"instruction": model["instruction"], "goal": template["goal"]}
    config = {"program": model["program"], "task": task, "scene": scene, "robot": template["robot"]}
    if "parent" in model:
        config["parent"] = model["parent"]
    if model["planes"]:
        config["planes"] = model["planes"]
        config["calibration_sha256"] = _calibration_key(config)
    return config


def write_scene(model, path: Path):
    """Keep custom robot mappings and asset pins, never the recording or episode state."""
    if model["program"] == kinematics.PROGRAM:
        config = {key: model[key] for key in ("program", "fps", "robot")}
    else:
        config = _tabletop_config(model)
    path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False, default_flow_style=None, width=110),
        encoding="utf-8",
    )
