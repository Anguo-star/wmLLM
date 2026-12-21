"""Trossen replay worker shared by offline checks and interactive EnvBackend clients."""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from typing import Any

import mujoco

from wmllm.api.types import ActionBatch, ActionChunk, Observation, StepOutcome, TaskSpec
from wmllm.env.kinematics import asset_sha256 as _sha256_file
from wmllm.env.rpc.server import StdioJsonRpcServer

from .engine import (
    CAMERA_ORDER,
    HeadlessTrossenEngine,
    SceneObjectSpec,
    discover_trossen_urdf,
)


def asset_fields(shape: str) -> set[str]:
    common = {"size_m", "rgba", "friction"}
    specific = {
        "box": {"mass_kg"},
        "beam": {"mass_kg"},
        "rod": {"mass_kg", "tip_rgba"},
        "socket": {"wall_thickness_m", "floor_thickness_m"},
        "drawer_cabinet": {"mass_kg", "hinge_travel_m", "hinge_damping"},
    }
    if shape not in specific:
        raise ValueError(f"Unsupported shape: {shape}")
    return common | specific[shape]


def _scene_objects_from_spec(spec: dict[str, Any]) -> list[SceneObjectSpec]:
    objects = []
    for item in spec["scene"]["objects"]:
        # Arrow unifies heterogeneous object structs, inserting nulls for absent optional fields.
        raw = {k: v for k, v in item.items() if v is not None}
        raw.setdefault("rgba", (0.8, 0.8, 0.8, 1.0))
        for key in ("size_m", "pos_m", "rgba", "tip_rgba", "friction"):
            if key in raw:
                raw[key] = tuple(map(float, raw[key]))
        objects.append(SceneObjectSpec(**raw))
    return objects


def validate_asset(item: dict) -> None:
    raw = {k: v for k, v in item.items() if v is not None}
    shape = raw["shape"]
    unknown = raw.keys() - asset_fields(shape) - {"name", "shape", "static", "pos_m", "yaw_rad"}
    if unknown:
        raise ValueError(f"Unsupported {shape} attributes: {sorted(unknown)}")

    def number(value):
        return type(value) in (int, float) and math.isfinite(value)

    if (
        "size_m" not in raw
        or not number(raw.get("yaw_rad", 0))
        or not isinstance(raw.get("static", False), bool)
    ):
        raise ValueError("Invalid size, orientation or static flag")
    for key in ("size_m", "pos_m", "rgba", "tip_rgba", "friction"):
        if key in raw:
            values = raw[key]
            length = 4 if key.endswith("rgba") else 3
            if not isinstance(values, (list, tuple)) or len(values) != length or not all(map(number, values)):
                raise ValueError(f"Invalid {key}")
            if key.endswith("rgba") and not all(0 <= v <= 1 for v in values):
                raise ValueError("RGBA must be in [0,1]")
    if min(raw["size_m"]) <= 0 or min(raw.get("friction", (0,))) < 0:
        raise ValueError("Expected positive half-extents and nonnegative friction")
    for key in ("mass_kg", "hinge_travel_m", "wall_thickness_m", "floor_thickness_m"):
        if key in raw and (not number(raw[key]) or raw[key] <= 0):
            raise ValueError(f"Invalid {key}")
    if not number(raw.get("hinge_damping", 0)) or raw.get("hinge_damping", 0) < 0:
        raise ValueError("Invalid damping")
    x, y, z = raw["size_m"]
    if shape == "socket" and (
        min(x, y) <= raw.get("wall_thickness_m", 0.016) or 2 * z <= raw.get("floor_thickness_m", 0.008)
    ):
        raise ValueError("Container walls or floor leave no opening")
    if shape == "drawer_cabinet" and (x <= 0.024 or min(y, z) <= 0.012):
        raise ValueError("Drawer housing too small")


def validate_scene(robot: dict, scene: dict, goal: dict) -> None:
    """Fail closed on incompatible scenes before stepping the simulator."""
    expected = {
        "profile_id": "fineart_trossen_v1",
        "dof": 14,
        "controller_mode": "pose_6dof",
        "gripper_range_mm": [0, 44],
    }
    if robot.get("physics_profile") not in ("assisted_v1", "assisted_v2", "assisted_v3"):
        raise ValueError("Unsupported physics_profile")
    for key, val in expected.items():
        if robot.get(key) != val:
            raise ValueError(f"Unsupported robot setting {key}: {robot.get(key)}")
    urdf = discover_trossen_urdf()
    if _sha256_file(urdf) != robot["urdf_sha256"]:
        raise ValueError("Engine robot asset differs from task")
    calibration = urdf.parent / "cameras/intrinsics.json"
    if calibration.is_file() and _sha256_file(calibration) != robot["intrinsics_sha256"]:
        raise ValueError("Engine camera calibration differs from task")
    cams = scene["cameras"]
    if len(cams) != len(set(cams)) or not set(cams).issubset(CAMERA_ORDER):
        raise ValueError("Unknown or duplicate camera")
    width, height = scene["render_resolution"]
    if not all(isinstance(n, int) and n > 0 for n in (width, height)):
        raise ValueError("Expected positive render width and height")
    if not math.isfinite(scene["table_z_m"]):
        raise ValueError("Invalid table height")
    for obj in scene["objects"]:
        validate_asset(obj)
    objects = {o["name"]: o for o in scene["objects"]}
    if len(objects) != len(scene["objects"]) or goal["type"] != "object_in_socket":
        raise ValueError("Expected unique objects and an object_in_socket goal")
    target, socket = objects.get(goal["object"]), objects.get(goal["socket"])
    if not target or target.get("static") or not socket or socket["shape"] != "socket" or target is socket:
        raise ValueError("Expected a movable target and a separate socket")


def validate_q14(q):
    if (
        not isinstance(q, (list, tuple))
        or len(q) != 14
        or not all(type(v) in (int, float) and math.isfinite(v) for v in q)
        or not all(0 <= q[i] <= 0.044 for i in (6, 13))
    ):
        raise ValueError("Invalid 14-D initial state or gripper range")


class FineARTReplayWorker:
    """Only initial state is accepted at reset. No demonstration or future frame access."""

    name = "fineart_replay"

    def __init__(self) -> None:
        self.engine = None
        self._snapshots = {}
        self._serial = 0

    def close(self) -> None:
        self._snapshots.clear()
        self._initial = None
        self._initial_frames = ()
        self._key = None
        self._layout = None
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    def _load(self, robot, scene, goal, empty_scene):
        # Compile the same geometry regardless of which observation arrives first.
        objects = _scene_objects_from_spec({"scene": scene})
        fixed = [o if o.static else replace(o, pos_m=(0.0, 0.0, 0.0), yaw_rad=0.0) for o in objects]
        free = () if empty_scene else tuple(o for o in objects if not o.static)
        layout = (robot, dict(scene, objects=fixed), goal, empty_scene)
        if self.engine is not None and layout == self._layout:
            self.engine.reset_home(free_objects=free)
            return
        self.close()
        w, h = scene["render_resolution"]
        self.engine = HeadlessTrossenEngine(
            [] if empty_scene else fixed,
            free_objects=free,
            table_z_m=scene["table_z_m"],
            table_rgba=tuple(scene.get("table_rgba", [0.77, 0.64, 0.48, 1])),
            controller_mode=robot["controller_mode"],
            physics_profile=robot["physics_profile"],
            render_width=w,
            render_height=h,
        )
        self._layout = copy.deepcopy(layout)

    def reset(self, task: TaskSpec, *, empty_scene: bool = False) -> Observation:
        self._snapshots.clear()
        kw = task.init_kwargs
        if task.env_name != self.name or kw.get("schema") != 1:
            raise ValueError("Expected fineart_replay task v1")
        robot, scene, goal = kw["robot"], kw["scene"], kw["goal"]
        q = kw["q14_start"]
        validate_q14(q)
        # Check before both caches. A changed local asset invalidates the binding.
        validate_scene(robot, scene, goal)
        self.cameras = tuple(kw.get("cameras", scene["cameras"]))
        if len(set(self.cameras)) != len(self.cameras) or not set(self.cameras).issubset(scene["cameras"]):
            raise ValueError("Expected a unique subset of the scene cameras")
        self.render_steps = bool(kw.get("render_steps", False))
        key = (robot, scene, goal, q, empty_scene)
        if self.engine is not None and self._key == key:
            self.engine.restore(self._initial)
        else:
            self._load(robot, scene, goal, empty_scene)
            self.engine.set_joint_state_14d(q)
            self._initial = self.engine.snapshot()
            self._initial_frames = ()
            self._key = copy.deepcopy(key)
        self.t0 = self.engine.data.time
        self.goal = None if empty_scene else goal
        self._error = None
        obs = self._observe(False)
        if kw.get("render_init", False):
            if tuple(frame.camera for frame in self._initial_frames) != self.cameras:
                self._initial_frames = self.engine.render_cameras(self.cameras)
            obs = replace(obs, frames=self._initial_frames)
        return obs

    def initial_contacts(self):
        """Measured depth at reset, not a claim about grasp or task accuracy."""
        data, model = self.engine.data, self.engine.model
        deepest = min(data.contact, key=lambda c: c.dist, default=None)
        if deepest is None or deepest.dist >= 0:
            return {"overlap_mm": 0.0, "pair": []}
        return {
            "overlap_mm": round(-1000 * float(deepest.dist), 5),
            "pair": [model.geom(i).name or model.body(model.geom_bodyid[i]).name for i in deepest.geom],
        }

    def _observe(self, render: bool) -> Observation:
        e = self.engine
        return replace(
            e.observation(),
            timestamp_s=e.data.time - self.t0,
            frames=e.render_cameras(self.cameras) if render else (),
        )

    def privileged_state(self) -> dict[str, Any]:
        e = self.engine
        if not self.goal:
            return {"task_success": False}
        obj, sock = self.goal["object"], self.goal["socket"]
        floor = e.model.geom("geom_" + sock + "_floor").id
        body = e.model.body("obj_" + obj).id
        contact = any(
            c.dist <= 0.0015
            and any(g == floor and e.model.geom_bodyid[h] == body for g, h in (c.geom, c.geom[::-1]))
            for c in e.data.contact
        )
        state = e.build_world_state()
        inside = (obj, "inside", sock) in state.relations
        violated = (obj, sock) in e._invalid_socket_releases
        success = bool(not self._error and inside and not violated and e.has_socket_floor_contact(obj, sock))
        return {
            "task_success": success,
            "stage_progress": float(success),
            "inside": inside,
            "floor_contact": contact,
            "release_rule_violated": violated,
            "world_state": state.to_dict(),
        }

    def step(self, action: ActionBatch | ActionChunk, *, waypoint_ticks: int | None = None) -> StepOutcome:
        if self.engine is None:
            raise RuntimeError("Call reset first")
        batch = action.batch if isinstance(action, ActionChunk) else action
        # Both input protocols normalize parsed translations to millimetres.
        if batch is None or batch.position_unit not in ("cm", "mm") or not batch.steps:
            raise ValueError("Expected nonempty FineART ee_delta actions in cm or mm")
        if any(c.kind == "move" and c.unit != "mm" for step in batch.steps for cmds in step.values() for c in cmds):
            raise ValueError("Expected parsed translations in mm")
        start = self.engine.data.time
        warnings = self.engine.data.warning.number[mujoco.mjtWarning.mjWARN_BADQPOS :]
        before = warnings.copy()
        n, self._error = self.engine.execute_ee_delta_batch(batch, waypoint_ticks=waypoint_ticks)
        if not self._error and ((warnings != before).any() or (n and not self.engine.data.time > start)):
            self._error = "Numerical instability or simulator clock reset during replay"
        success = self.privileged_state()["task_success"]
        return StepOutcome(
            observation=self._observe(self.render_steps),
            executed_steps=n,
            execution_error=self._error,
            success=success,
            terminated=success or bool(self._error),
        )

    def rpc_snapshot(self) -> dict:
        self._serial += 1
        sid = str(self._serial)
        self._snapshots[sid] = (self.engine.snapshot(), self._error)
        return {"snapshot_id": sid}

    def rpc_restore(self, snapshot_id: str) -> dict:
        snap, self._error = self._snapshots.pop(snapshot_id)
        self.engine.restore(snap)
        return {"restored": True, "privileged_state": self.privileged_state()}


if __name__ == "__main__":
    StdioJsonRpcServer(FineARTReplayWorker).serve_forever()
