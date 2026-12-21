"""Versioned tabletop geometry and observation binding for the Trossen backend.

Bind measured poses, calibrated detections or synchronous images before reset.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path

import numpy as np

from wmllm.api.types import TaskSpec
from wmllm.env import kinematics
from wmllm.env.bimanual_code.replay import (
    FineARTReplayWorker,
    asset_fields,
    validate_asset,
    validate_q14,
    validate_scene,
)
from wmllm.env.kinematics import digest


def split_initial_state(task: TaskSpec):
    """A reusable model never stores the original positions of movable objects."""
    kw = copy.deepcopy(task.init_kwargs)
    obs = {
        "id": task.task_id,
        "q14": kw.pop("q14_start"),
        "objects": {},
        "source": "recorded_q14_and_spec_layout",
    }
    for obj in kw["scene"]["objects"]:
        if not obj.get("static", False):
            obs["objects"][obj["name"]] = {"pos_m": obj.pop("pos_m"), "yaw_rad": obj.pop("yaw_rad", 0.0)}
    obs["cameras"] = list(kw["scene"]["cameras"])
    return _tabletop_model(task.instruction, task.env_name, kw), obs


def _tabletop_model(instruction, env_name, template, *, parent=None, planes=None):
    model = {
        "program": "trossen_tabletop_v1",
        "instruction": instruction,
        "env_name": env_name,
        "template": template,
        "planes": planes or {},
    }
    if parent is not None:
        model["parent"] = parent
    model["version"] = digest(model)
    return model


def load_model(path: Path):
    """Resolve an editable scene once. Frozen JSON keeps its original version for validation."""
    if path.suffix.lower() not in (".yaml", ".yml"):
        return json.loads(path.read_text())
    from wmllm.env.scene import read_scene

    config = read_scene(path)
    if config["program"] == kinematics.PROGRAM:
        robot = config["robot"]
        if isinstance(robot, str):
            path = Path(os.environ.get("WM_REAL2SIM_PROFILES") or kinematics.PROFILES)
            profiles = json.loads(path.read_text(encoding="utf-8"))["robots"]
            if robot not in profiles:
                raise ValueError(f"Unknown robot profile: {robot}")
            return kinematics.make_model(robot, profiles[robot], config["fps"])
        return kinematics.make_model(robot["profile_id"], robot, config["fps"])
    if config["program"] != "trossen_tabletop_v1":
        raise ValueError("This backend cannot bind the supplied scene program")
    task = config["task"]
    template = {"schema": 1, "robot": config["robot"], "scene": config["scene"], "goal": task["goal"]}
    return _tabletop_model(
        task["instruction"],
        FineARTReplayWorker.name,
        template,
        parent=config.get("parent"),
        planes=config.get("planes"),
    )


def check_model(model):
    body = {k: v for k, v in model.items() if k != "version"}
    if model.get("version") != digest(body):
        raise ValueError("Model contents do not match version")
    if model.get("program") != "trossen_tabletop_v1":
        raise ValueError("Expected a Trossen tabletop scene model for this operation")
    kw = model["template"]
    if model["env_name"] != FineARTReplayWorker.name or kw["schema"] != 1:
        raise ValueError("Unsupported robot or scene schema")
    validate_scene(kw["robot"], kw["scene"], kw["goal"])


def _project(h, uv):
    uv = np.asarray(uv, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
        raise ValueError("Expected finite rectified pixel pairs")
    p = np.column_stack((uv, np.ones(len(uv)))) @ np.asarray(h).T
    if np.any(np.abs(p[:, 2]) < 1e-9):
        raise ValueError("Point on projection horizon")
    return p[:, :2] / p[:, 2:]


def calibrate(model, samples):
    """Fit one fixed camera at one known target-center height. Preserve the parent."""
    check_model(model)
    camera = samples["camera"]
    scene = model["template"]["scene"]
    if camera not in ("cam_high", "cam_low") or camera not in scene["cameras"]:
        raise ValueError("Planar calibration requires a declared fixed camera")
    if samples["resolution"] != scene["render_resolution"] or not math.isfinite(samples["z_m"]):
        raise ValueError("Invalid calibration height or resolution")

    def pairs(rows):
        a = np.asarray(rows, dtype=float)
        if a.ndim != 2 or a.shape[1] != 4 or not np.isfinite(a).all():
            raise ValueError("Expected rows of rectified u, v and measured world x_m, y_m")
        if np.any(a[:, :2] < 0) or np.any(a[:, :2] >= samples["resolution"]):
            raise ValueError("Pixel outside calibrated image")
        return a[:, :2], a[:, 2:]

    uv, xy = pairs(samples["fit"])
    if len(uv) < 4:
        raise ValueError("Need four or more non-collinear correspondences")
    p = np.column_stack((uv, np.ones(len(uv))))
    zeros = np.zeros_like(p)
    a = np.vstack(
        (np.column_stack((p, zeros, -xy[:, 0:1] * uv)), np.column_stack((zeros, p, -xy[:, 1:2] * uv)))
    )
    params, _, rank, _ = np.linalg.lstsq(a, xy.T.flatten(), rcond=None)
    h = np.append(params, 1.0).reshape(3, 3)
    if rank < 8 or np.linalg.matrix_rank(h) < 3:
        raise ValueError("Degenerate calibration geometry")

    def errors(u, targets):
        mm = 1000 * np.linalg.norm(_project(h, u) - targets, axis=1)
        return {"n": len(mm), "p95_mm": float(np.percentile(mm, 95)), "max_mm": float(max(mm))}

    plane = {
        "z_m": samples["z_m"],
        "matrix": h.tolist(),
        "fit": errors(uv, xy),
        "holdout": None,
        "samples_sha256": digest(samples),
        "bounds_px": [uv.min(axis=0).tolist(), uv.max(axis=0).tolist()],
    }
    if samples.get("holdout"):
        test_uv, test_xy = pairs(samples["holdout"])
        if set(map(tuple, uv)) & set(map(tuple, test_uv)):
            raise ValueError("Holdout points overlap calibration")
        plane["holdout"] = errors(test_uv, test_xy)
    result = copy.deepcopy(model)
    result["parent"] = result.pop("version")
    result["planes"][camera] = plane
    result["version"] = digest(result)
    return result


def variant(model, changes):
    """Derive a new asset version without reading a recording or changing the parent."""
    check_model(model)
    result = copy.deepcopy(model)
    objects = {obj["name"]: obj for obj in result["template"]["scene"]["objects"]}
    if not isinstance(changes, dict) or not changes or changes.keys() - objects.keys():
        raise ValueError("Specify changes for known objects")
    for name, updates in changes.items():
        obj = objects[name]
        if not isinstance(updates, dict) or not updates or None in updates.values():
            raise ValueError(f"Expected explicit properties for {name}")
        if updates.keys() - asset_fields(obj["shape"]):
            raise ValueError(f"Unsupported properties for {name}: {list(updates)}")
        validate_asset(obj | updates)
        if "size_m" in updates:
            dz = updates["size_m"][2] - obj["size_m"][2]
            if obj.get("static"):
                obj["pos_m"][2] += dz  # Preserve the support surface.
            elif dz:
                result["planes"].clear()  # Old target-center height is no longer reliable.
        obj.update(updates)
    result["parent"] = result.pop("version")
    result["version"] = digest(result)
    check_model(result)
    return result


def observe(model, obs, *, root=Path("."), diagnostics=None):
    """Bind one observation using the model's declared backend, never the state length."""
    if model["program"] == kinematics.PROGRAM:
        return kinematics.bind(model, obs)
    check_model(model)
    return _observe_tabletop(model, obs, root, diagnostics)


def _observe_tabletop(model, obs, root, diagnostics):
    # q14 is the legacy storage format for this backend only.
    if ("arms" in obs or "profile_id" in obs) and obs.get("profile_id") != model["template"]["robot"][
        "profile_id"
    ]:
        raise ValueError("Observation and robot profiles differ")
    if "arms" in obs:
        arms = obs["arms"]
        if (
            "q14" in obs
            or set(arms) != {"left", "right"}
            or any(set(a) != {"joints_rad", "gripper"} or len(a["joints_rad"]) != 6 for a in arms.values())
        ):
            raise ValueError("Expected one six-joint state and carriage per Trossen arm")
        obs = dict(
            obs, q14=[v for s in ("left", "right") for v in (*arms[s]["joints_rad"], arms[s]["gripper"])]
        )
    if isinstance(obs.get("q14"), np.ndarray):
        obs = dict(obs, q14=obs["q14"].tolist())
    validate_q14(obs.get("q14"))
    estimated = []
    if "images" in obs or "masks" in obs:
        from .vision import localize

        poses, cameras, hashes, evidence = localize(model, obs, root)
        estimated.extend(poses)
        obs = {k: v for k, v in obs.items() if k not in ("images", "masks")}
        obs.setdefault("cameras", cameras)
        obs["image_sha256"] = hashes
        obs["objects"] = {**obs.get("objects", {}), **poses}
        if diagnostics is not None:
            diagnostics.update(objects=evidence, image_sha256=hashes, model_version=model["version"])
    kw = copy.deepcopy(model["template"])
    kw["q14_start"] = obs["q14"]
    kw["cameras"] = obs.get("cameras", [])
    cameras = kw["cameras"]
    if (
        not isinstance(cameras, list)
        or any(not isinstance(cam, str) for cam in cameras)
        or len(cameras) != len(set(cameras))
        or not set(cameras).issubset(kw["scene"]["cameras"])
    ):
        raise ValueError("Expected a unique subset of the scene cameras")
    for flag in ("render_init", "render_steps"):
        if flag in obs:
            if not isinstance(obs[flag], bool):
                raise ValueError(f"{flag} must be boolean")
            kw[flag] = obs[flag]
    objects = {o["name"]: o for o in kw["scene"]["objects"]}
    if obs.get("objects", {}).keys() - objects.keys():
        raise ValueError("Unmodeled object in observation")
    for name, obj in objects.items():
        pose = obs.get("objects", {}).get(name)
        if pose is None:
            if obj.get("static"):
                continue
            raise ValueError(f"Missing current pose for {name}")
        if ("pos_m" in pose) == ("center_px" in pose):
            raise ValueError("Provide either pos_m or a rectified center_px")
        if "pos_m" in pose:
            pos = pose["pos_m"]
        else:
            cam = pose["camera"]
            plane = model["planes"].get(cam)
            if not plane or cam not in kw["cameras"]:
                raise ValueError("Detection requires an available calibrated fixed camera")
            uv = np.asarray(pose["center_px"], dtype=float)
            lo, hi = plane["bounds_px"]
            if np.any(uv < lo) or np.any(uv > hi):
                raise ValueError("Outside calibration bounds")
            pos = [*_project(plane["matrix"], [uv])[0].tolist(), plane["z_m"]]
            estimated.append(name)
        yaw = pose.get("yaw_rad", obj.get("yaw_rad", 0.0))
        if len(pos) != 3 or not all(type(v) in (int, float) and math.isfinite(v) for v in (*pos, yaw)):
            raise ValueError("Nonfinite pose")
        obj.update(pos_m=pos, yaw_rad=yaw)
    return TaskSpec(
        task_id=str(obs["id"]),
        instruction=model["instruction"],
        env_name=model["env_name"],
        init_kwargs=kw,
        metadata={
            "model_version": model["version"],
            "observation_sha256": digest(obs),
            "estimated_objects": estimated,
            "real_fidelity": "unverified",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("calibrate", "variant", "observe"))
    parser.add_argument(
        "--model", "--scene", type=Path, required=True, help="Scene YAML or frozen model JSON"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--samples", type=Path)
    source.add_argument("--properties", type=Path, help="JSON overrides keyed by object name")
    source.add_argument("--observation", type=Path)
    args = parser.parse_args()
    try:
        model = load_model(args.model)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        parser.error(f"{args.model}: {exc}")
    diagnostics = {}
    if args.command == "variant":
        if not args.properties:
            parser.error("variant needs --properties")
        model = variant(model, json.loads(args.properties.read_text()))
        data, name = model, "model.json"
    elif args.command == "calibrate":
        if not args.samples:
            parser.error("calibrate needs --samples")
        model = calibrate(model, json.loads(args.samples.read_text()))
        data, name = model, "model.json"
        print(json.dumps(model["planes"], indent=2))
    else:
        if not args.observation:
            parser.error("observe needs --observation")
        task = observe(
            model,
            json.loads(args.observation.read_text()),
            root=args.observation.parent,
            diagnostics=diagnostics,
        )
        worker = kinematics.KinematicWorker() if task.env_name == kinematics.ENV else FineARTReplayWorker()
        try:
            worker.reset(task)
            initial = worker.initial_contacts() if isinstance(worker, FineARTReplayWorker) else None
        finally:
            worker.close()
        data, name = task.to_dict(), "task.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / name).write_text(json.dumps(data, allow_nan=False) + "\n")
    if args.command != "observe":
        from wmllm.env.scene import write_scene

        write_scene(model, args.out_dir / "scene.yaml")
    elif args.model.suffix.lower() in (".yaml", ".yml"):
        (args.out_dir / "model.json").write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
    if args.command == "observe" and initial is not None:
        (args.out_dir / "initial_contacts.json").write_text(json.dumps(initial, allow_nan=False) + "\n")
    if diagnostics:
        (args.out_dir / "localization.json").write_text(
            json.dumps(diagnostics, indent=2, allow_nan=False) + "\n"
        )
    print(
        json.dumps(
            {
                "output": str(args.out_dir / name),
                "model_version": model["version"],
                "real_fidelity": "unverified",
            }
        )
    )


if __name__ == "__main__":
    main()
