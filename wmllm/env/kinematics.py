"""Absolute joint / end-effector replay. No contact dynamics or task scoring."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

from wmllm.api.types import (
    ActionChunk,
    ActionSpace,
    ArmState,
    Observation,
    StepOutcome,
    TaskSpec,
)

PROGRAM = "robot_kinematics_v1"
ENV = "kinematic_replay"
PROFILES = Path(__file__).resolve().parents[2] / "configs/real2sim/profiles.json"


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def asset_sha256(path: Path) -> str:
    stat = path.stat()
    return _asset_sha(path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=16)
def _asset_sha(path: Path, *_identity) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _urdf(path):
    if path == "builtin/nero_dual.urdf":
        return PROFILES.parent / "robots/nero_dual.urdf"
    base = Path(os.getenv("WM_AG_DATA", Path(__file__).resolve().parents[4]))
    assets = (Path(os.getenv("WM_RUNTIME", base / "wm_runtime")) / "assets").resolve()
    file = (assets / path).resolve()
    if not file.is_relative_to(assets) or file.suffix != ".urdf":
        raise ValueError("Expected a URDF under WM_RUNTIME/assets")
    return file


def _validate_robot(robot, fps):
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive finite fps")
    arms = robot.get("arms")
    if not isinstance(arms, dict) or not arms or any(
        not isinstance(name, str) or not name.strip() or not isinstance(arm, dict)
        for name, arm in arms.items()
    ):
        raise ValueError("Expected named robot arms")


def make_model(profile_id, robot, fps):
    robot = dict(robot, profile_id=profile_id)
    _validate_robot(robot, fps)
    if "urdf" in robot:
        checksum = asset_sha256(_urdf(robot["urdf"]))
        if robot.setdefault("urdf_sha256", checksum) != checksum:
            raise ValueError("Robot URDF differs from the scene")
    model = {"program": PROGRAM, "env_name": ENV, "robot": robot, "fps": fps}
    return dict(model, version=digest(model))


def bind(model, obs):
    if (
        model["program"] != PROGRAM
        or model["env_name"] != ENV
        or model["version"] != digest({k: v for k, v in model.items() if k != "version"})
    ):
        raise ValueError("Invalid kinematics model or version")
    if obs["profile_id"] != model["robot"]["profile_id"]:
        raise ValueError("Observation and robot profiles differ")
    if obs.keys() - {"id", "profile_id", "arms", "timestamp_s", "source"}:
        raise ValueError("Kinematic replay accepts robot state only")
    return TaskSpec(
        task_id=str(obs["id"]),
        instruction="Replay measured robot states",
        env_name=ENV,
        init_kwargs={
            "robot": copy.deepcopy(model["robot"]),
            "fps": model["fps"],
            "arms": copy.deepcopy(obs["arms"]),
        },
        metadata={
            "model_version": model["version"],
            "observation_sha256": digest(obs),
            "real_fidelity": "unverified",
            "contact_dynamics": False,
        },
    )


def _load_chain(robot):
    import mujoco

    raw = _urdf(robot["urdf"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != robot["urdf_sha256"]:
        raise ValueError("Robot URDF differs from the model")
    root = ET.fromstring(raw)
    # FK only. Drop visuals and collision meshes, including missing vendor assets.
    for link in root.findall("link"):
        for element in list(link):
            if element.tag in ("visual", "collision"):
                link.remove(element)
    for extension in root.findall("mujoco"):
        root.remove(extension)
    ET.SubElement(
        ET.SubElement(root, "mujoco"),
        "compiler",
        fusestatic="false",
        boundmass="0.001",
        boundinertia="0.0001",
        balanceinertia="true",
    )
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(m)
    assigned = set()
    chain = {}
    for name, arm in robot["arms"].items():
        indices = []
        if not arm.get("joints") or (arm.get("fingers") and "gripper" not in robot):
            raise ValueError(f"Missing joints or gripper mapping for {name}")
        for key in arm["joints"] + arm.get("fingers", []):
            joint = m.joint(key)
            kind = mujoco.mjtJoint.mjJNT_HINGE if key in arm["joints"] else mujoco.mjtJoint.mjJNT_SLIDE
            if joint.type[0] != kind or key in assigned:
                raise ValueError(f"Invalid or duplicate joint {key}")
            assigned.add(key)
            indices.append(int(joint.qposadr[0]))
        chain[name] = (indices, data.body(arm["tip"]))
    if len(assigned) != m.nq:
        raise ValueError("Every movable URDF joint must be mapped")
    return m, data, chain


def _without_nulls(value):
    """Arrow fills absent arms and their fields with null in mixed robot manifests."""
    if isinstance(value, dict):
        return {k: _without_nulls(v) for k, v in value.items() if v is not None}
    return value


def _numbers(values, count):
    if (
        not isinstance(values, (list, tuple))
        or len(values) != count
        or not all(type(v) in (float, int) and math.isfinite(v) for v in values)
    ):
        raise ValueError(f"Expected {count} finite robot state values")
    return tuple(values)


class KinematicWorker:
    """Resident, deterministic forward kinematics or measured end-effector playback."""

    name = ENV

    def __init__(self):
        self.robot = None
        self.snapshots = {}
        self.serial = 0

    def reset(self, task):
        self.current = None
        self.snapshots.clear()
        kw = _without_nulls(task.init_kwargs)
        robot = kw["robot"]
        if task.env_name != ENV:
            raise ValueError("Invalid kinematic replay task")
        _validate_robot(robot, kw["fps"])
        expected = {"program": PROGRAM, "env_name": ENV, "robot": robot, "fps": kw["fps"]}
        if digest(expected) != task.metadata.get("model_version"):
            raise ValueError("Robot configuration differs from the bound model")
        if self.robot != robot:
            self.fk = _load_chain(robot) if "urdf" in robot else None
            self.robot = copy.deepcopy(robot)
        elif "urdf" in robot and asset_sha256(_urdf(robot["urdf"])) != robot["urdf_sha256"]:
            raise ValueError("Robot URDF differs from the model")
        self.space = ActionSpace.JOINT_POS if self.fk else ActionSpace.EE_POSE
        self.fps = kw["fps"]
        self.current = self._observe(kw["arms"], 0)
        return self.current

    def _observe(self, targets, index):
        if targets.keys() != self.robot["arms"].keys():
            raise ValueError("Expected exactly the configured arm names")
        result = {}
        raw = {}
        for name, arm in self.robot["arms"].items():
            target = targets[name]
            fields = {"joints_rad"} if self.fk else {"position_m", "quaternion_xyzw"}
            if "gripper" in self.robot:
                fields.add("gripper")
                (raw[name],) = _numbers([target.get("gripper")], 1)
                if self.robot["gripper"] == "closed_fraction" and not 0 <= raw[name] <= 1:
                    raise ValueError("Expected gripper closed fraction in [0,1]")
            if target.keys() != fields:
                raise ValueError(f"Expected {sorted(fields)} for {name}")
            if self.fk:
                m, data, chain = self.fk
                indices, _ = chain[name]
                q = _numbers(target["joints_rad"], len(arm["joints"]))
                data.qpos[indices[: len(q)]] = q
                for idx in indices[len(q) :]:
                    lo, hi = m.jnt_range[idx]
                    value = raw[name]
                    if self.robot["gripper"] == "closed_fraction":
                        value = hi - (hi - lo) * value
                    elif self.robot["gripper"] != "carriage_m":
                        raise ValueError("Unknown finger units")
                    if not lo <= value <= hi:
                        raise ValueError("Finger outside URDF range")
                    data.qpos[idx] = value
            else:
                pos = _numbers(target["position_m"], 3)
                quat = _numbers(target["quaternion_xyzw"], 4)
                norm = math.hypot(*quat)
                if abs(norm - 1) > 1e-3:
                    raise ValueError("Expected a unit quaternion in xyzw order")
                result[name] = ArmState(tuple(v * 1000 for v in pos), tuple(v / norm for v in quat), None)
        if self.fk:
            import mujoco

            mujoco.mj_kinematics(m, data)
            for name, (indices, tip) in chain.items():
                n = len(self.robot["arms"][name]["joints"])
                mm = float(data.qpos[indices[n]] * 1000) if len(indices) > n else None
                result[name] = ArmState(
                    tuple(tip.xpos * 1000), tuple(tip.xquat[[1, 2, 3, 0]]), mm, tuple(data.qpos[indices[:n]])
                )
        return Observation(
            index,
            (),
            result,
            index / self.fps,
            extra={"gripper": raw, "gripper_unit": self.robot.get("gripper")},
        )

    def step(self, action):
        if self.robot is None or self.current is None:
            raise RuntimeError("Call reset first")
        if (
            not isinstance(action, ActionChunk)
            or action.space != self.space
            or not action.arm_targets
            or action.batch
            or action.vectors
        ):
            raise ValueError(f"Expected absolute {self.space.value} arm_targets")
        start = self.current.step_index
        for i, targets in enumerate(action.arm_targets, 1):
            result = self._observe(targets, start + i)
        self.current = result
        return StepOutcome(result, len(action.arm_targets))

    def privileged_state(self):
        return {"contact_dynamics": False, "task_success": None}

    def rpc_snapshot(self):
        self.serial += 1
        self.snapshots[str(self.serial)] = self.current
        return {"snapshot_id": str(self.serial)}

    def rpc_restore(self, snapshot_id):
        self.current = self.snapshots.pop(snapshot_id)
        return {"restored": True}

    def close(self):
        self.snapshots.clear()
        self.robot = self.fk = None


if __name__ == "__main__":
    from .rpc.server import StdioJsonRpcServer

    StdioJsonRpcServer(KinematicWorker).serve_forever()
