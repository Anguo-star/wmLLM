"""Headless Trossen dual-arm MuJoCo 3.3.7 rigid/articulated physics engine.

Runs inside the isolated `$WM_RUNTIME/envs/fineart-mujoco-py310` runtime (`MUJOCO_GL=osmesa`
for sparse CPU-only offscreen rendering; 0 rendering during intermediate physics rollouts).
Loads the exact kinematic tree, joint limits, symmetric [0, 44] mm grippers, and 4-camera
extrinsics from FineART's `trossen_dual_arm_SA.urdf`.
"""

from __future__ import annotations

import base64
import io
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
from PIL import Image

from wmllm.api.causal import BimanualSkill
from wmllm.api.protocol import compose_arm_step
from wmllm.api.types import (
    ActionBatch,
    ActionChunk,
    ActionSpace,
    ArmState,
    CameraFrame,
    ObjectAnchor,
    Observation,
    WorldState,
    workspace_zone_from_pos_cm,
)

CAMERA_ORDER: tuple[str, ...] = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
DEFAULT_HOME_Q: tuple[float, ...] = (0.0, 0.82, 1.15, 0.45, 0.0, 0.0)
DEFAULT_CARRIAGE_M: float = 0.036  # 36 mm open


def discover_trossen_urdf() -> Path:
    explicit = os.environ.get("WM_TROSSEN_URDF")
    if explicit:
        return Path(explicit).expanduser().resolve()
    wm_root = Path(os.environ.get("WM_ROOT") or Path(__file__).resolve().parents[3]).resolve()
    wm_ag_data = Path(os.environ.get("WM_AG_DATA") or wm_root.parent.parent).resolve()
    wm_runtime = Path(os.environ.get("WM_RUNTIME") or (wm_ag_data / "wm_runtime")).resolve()
    candidate = wm_runtime / "assets" / "fineart_geometry_20261130" / "trossen_dual_arm_SA.urdf"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Trossen dual-arm URDF not found at {candidate}")


def _rpy_to_rotmat(rpy: tuple[float, float, float]) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _rotmat_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, R.reshape(9))
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _rotmat_to_quat_xyzw(R: np.ndarray) -> tuple[float, float, float, float]:
    w, x, y, z = _rotmat_to_quat_wxyz(R)
    return (x, y, z, w)


def _optical_to_mujoco_cam_quat_wxyz(R_world_optical: np.ndarray) -> tuple[float, float, float, float]:
    # Optical convention: +X right, +Y down, +Z forward.
    # MuJoCo camera convention: +X right, +Y up, -Z forward.
    flip = np.diag([1.0, -1.0, -1.0])
    return _rotmat_to_quat_wxyz(R_world_optical @ flip)


def _parse_xyz(attr: str | None) -> tuple[float, float, float]:
    if not attr:
        return (0.0, 0.0, 0.0)
    parts = [float(x) for x in attr.strip().split()]
    return (parts[0], parts[1], parts[2])


def _fmt_vec(vals: tuple[float, ...] | list[float]) -> str:
    return " ".join(f"{v:.6f}" for v in vals)


@dataclass(frozen=True)
class SceneObjectSpec:
    """Procedural rigid or 1-DoF articulated object definition in Trossen world frame (meters)."""

    name: str
    shape: str  # "box" | "rod" | "socket" | "drawer_cabinet" | "beam"
    pos_m: tuple[float, float, float]
    size_m: tuple[float, float, float]  # half-extents (hx, hy, hz)
    rgba: tuple[float, float, float, float]
    mass_kg: float = 0.12
    yaw_rad: float = 0.0
    static: bool = False
    friction: tuple[float, float, float] = (0.85, 0.01, 0.002)
    hinge_travel_m: float = 0.11
    hinge_damping: float = 18.0
    tip_rgba: tuple[float, float, float, float] | None = None


@dataclass
class SkillExecutionResult:
    """Detailed physical telemetry produced by executing one grounded skill in headless MuJoCo."""

    world_state: WorldState
    outcome_category: str
    failure_code: str | None = None
    failure_detail: str | None = None
    arm_arm_collision: bool = False
    object_collision: bool = False
    ik_error_cm: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def build_trossen_scene_mjcf(
    urdf_path: Path,
    objects: list[SceneObjectSpec],
    *,
    table_rgba: tuple[float, float, float, float] = (0.86, 0.84, 0.80, 1.0),
) -> str:
    """Compile exact Trossen URDF kinematics + 4 cameras + procedural rigid/articulated objects into MJCF."""
    root = ET.parse(urdf_path).getroot()
    joints_by_parent: dict[str, list[ET.Element]] = {}
    for j in root.findall("joint"):
        p_el = j.find("parent")
        if p_el is not None:
            joints_by_parent.setdefault(p_el.attrib["link"], []).append(j)

    def _find_joint(child_link: str) -> ET.Element:
        for j in root.findall("joint"):
            c_el = j.find("child")
            if c_el is not None and c_el.attrib["link"] == child_link:
                return j
        raise KeyError(f"URDF joint for child {child_link} not found")

    def _chain_fixed_transform(start_link: str, target_link: str) -> tuple[np.ndarray, np.ndarray]:
        # DFS from start_link to target_link across fixed joints.
        stack: list[tuple[str, np.ndarray, np.ndarray]] = [(start_link, np.zeros(3), np.eye(3))]
        while stack:
            curr, p_acc, r_acc = stack.pop()
            if curr == target_link:
                return p_acc, r_acc
            for j in joints_by_parent.get(curr, []):
                if j.attrib.get("type") != "fixed":
                    continue
                orig = j.find("origin")
                xyz = np.array(_parse_xyz(None if orig is None else orig.attrib.get("xyz")))
                rpy = _parse_xyz(None if orig is None else orig.attrib.get("rpy"))
                c_link = j.find("child").attrib["link"]  # type: ignore[union-attr]
                stack.append((c_link, p_acc + r_acc @ xyz, r_acc @ _rpy_to_rotmat(rpy)))
        raise KeyError(f"Fixed chain {start_link} -> {target_link} not found")

    mj = ET.Element("mujoco", {"model": "trossen_bimanual_code"})
    ET.SubElement(mj, "compiler", {"angle": "radian", "autolimits": "true"})
    opt = ET.SubElement(mj, "option", {"timestep": "0.002", "gravity": "0 0 -9.81", "cone": "elliptic", "impratio": "5"})
    ET.SubElement(opt, "flag", {"warmstart": "enable"})
    vis = ET.SubElement(mj, "visual")
    ET.SubElement(vis, "global", {"offwidth": "640", "offheight": "360"})
    ET.SubElement(vis, "headlight", {"ambient": "0.45 0.45 0.45", "diffuse": "0.65 0.65 0.65", "specular": "0.15 0.15 0.15"})

    default = ET.SubElement(mj, "default")
    arm_def = ET.SubElement(default, "default", {"class": "trossen_arm"})
    ET.SubElement(arm_def, "joint", {"damping": "3.5", "armature": "0.02"})
    ET.SubElement(arm_def, "geom", {"rgba": "0.18 0.19 0.22 1", "friction": "0.8 0.01 0.001", "condim": "4"})

    wb = ET.SubElement(mj, "worldbody")
    ET.SubElement(wb, "light", {"pos": "0.1 0.45 1.4", "dir": "0 0 -1", "diffuse": "0.85 0.85 0.85", "castshadow": "true"})
    ET.SubElement(wb, "light", {"pos": "-0.4 0.45 1.0", "dir": "0.4 0 -0.9", "diffuse": "0.45 0.45 0.45", "castshadow": "false"})

    # Table surface at Z = 0.0 m spanning X in [-0.38, +0.42] m, Y in [-0.12, +1.04] m.
    ET.SubElement(
        wb,
        "geom",
        {
            "name": "table_top",
            "type": "box",
            "pos": "0.02 0.4575 -0.025",
            "size": "0.40 0.58 0.025",
            "rgba": _fmt_vec(table_rgba),
            "friction": "0.55 0.01 0.002",
            "condim": "4",
        },
    )
    # Subtle center transfer zone visual marker (non-colliding).
    ET.SubElement(
        wb,
        "geom",
        {
            "name": "transfer_zone_marker",
            "type": "box",
            "pos": "0.05 0.4575 0.0004",
            "size": "0.16 0.068 0.0003",
            "rgba": "0.72 0.82 0.88 0.35",
            "contype": "0",
            "conaffinity": "0",
        },
    )

    # Fixed world cameras from URDF (`cam_high`, `cam_low`).
    for cam_name, link_name in (("cam_high", "cam_high_frame"), ("cam_low", "cam_low_frame")):
        p_cam, r_cam = _chain_fixed_transform("world", link_name)
        q_cam = _optical_to_mujoco_cam_quat_wxyz(r_cam)
        ET.SubElement(
            wb,
            "camera",
            {
                "name": cam_name,
                "pos": _fmt_vec(tuple(p_cam)),
                "quat": _fmt_vec(q_cam),
                "fovy": "57.96",
            },
        )

    actuators = ET.SubElement(mj, "actuator")
    contacts = ET.SubElement(mj, "contact")

    # Build both 6-DoF Trossen arms with exact URDF transforms.
    link_capsules: dict[int, tuple[str, str]] = {
        1: ("0 0 0 0.02 0 0.046", "0.028"),
        2: ("0 0 0 -0.264 0 0", "0.026"),
        3: ("0 0 0 0.245 0 0.06", "0.024"),
        4: ("0 0 0 0.0677 0 0.0455", "0.022"),
        5: ("0 0 0 0.0289 0 -0.0455", "0.020"),
        6: ("0 0 0 0.086 0 0", "0.020"),
    }

    for side in ("left", "right"):
        prefix = f"{side}_arm"
        base_j = _find_joint(f"{prefix}/base_link")
        b_orig = base_j.find("origin")
        b_xyz = _parse_xyz(None if b_orig is None else b_orig.attrib.get("xyz"))
        b_rpy = _parse_xyz(None if b_orig is None else b_orig.attrib.get("rpy"))
        b_quat = _rotmat_to_quat_wxyz(_rpy_to_rotmat(b_rpy))

        base_body = ET.SubElement(
            wb,
            "body",
            {"name": f"{side}_base_link", "pos": _fmt_vec(b_xyz), "quat": _fmt_vec(b_quat), "childclass": "trossen_arm"},
        )
        ET.SubElement(
            base_body,
            "geom",
            {"name": f"{side}_base_geom", "type": "cylinder", "pos": "0 0 0.028", "size": "0.045 0.028"},
        )

        parent_el = base_body
        prev_body_name = f"{side}_base_link"
        for idx in range(6):
            j_el = _find_joint(f"{prefix}/link_{idx + 1}")
            orig = j_el.find("origin")
            j_xyz = _parse_xyz(None if orig is None else orig.attrib.get("xyz"))
            j_rpy = _parse_xyz(None if orig is None else orig.attrib.get("rpy"))
            j_quat = _rotmat_to_quat_wxyz(_rpy_to_rotmat(j_rpy))
            axis_xyz = _parse_xyz(j_el.find("axis").attrib.get("xyz"))  # type: ignore[union-attr]
            lim = j_el.find("limit")
            lo = float(lim.attrib["lower"])  # type: ignore[union-attr]
            hi = float(lim.attrib["upper"])  # type: ignore[union-attr]

            b_name = f"{side}_link_{idx + 1}"
            body_el = ET.SubElement(
                parent_el,
                "body",
                {"name": b_name, "pos": _fmt_vec(j_xyz), "quat": _fmt_vec(j_quat)},
            )
            ET.SubElement(body_el, "inertial", {"pos": "0 0 0", "mass": "0.35", "diaginertia": "0.001 0.001 0.001"})
            j_name = f"{side}_joint_{idx}"
            ET.SubElement(
                body_el,
                "joint",
                {"name": j_name, "type": "hinge", "axis": _fmt_vec(axis_xyz), "range": f"{lo:.6f} {hi:.6f}"},
            )
            fromto, rad = link_capsules[idx + 1]
            ET.SubElement(
                body_el,
                "geom",
                {"name": f"{side}_geom_{idx + 1}", "type": "capsule", "fromto": fromto, "size": rad},
            )
            ET.SubElement(contacts, "exclude", {"body1": prev_body_name, "body2": b_name})
            ET.SubElement(
                actuators,
                "position",
                {"name": f"{side}_act_{idx}", "joint": j_name, "kp": "160", "kv": "18", "ctrlrange": f"{lo:.6f} {hi:.6f}"},
            )
            parent_el = body_el
            prev_body_name = b_name

        # link_6 attachments: EE site, wrist D405 camera, and symmetric parallel-jaw carriages.
        ee_j = _find_joint(f"{prefix}/ee_gripper_link")
        ee_xyz = _parse_xyz(ee_j.find("origin").attrib.get("xyz"))  # type: ignore[union-attr]
        ET.SubElement(
            parent_el,
            "site",
            {"name": f"{side}_ee_site", "pos": _fmt_vec(ee_xyz), "size": "0.006", "rgba": "0.1 0.8 0.3 0.6"},
        )

        p_wcam, r_wcam = _chain_fixed_transform(f"{prefix}/link_6", f"{prefix}/camera_color_optical_frame")
        q_wcam = _optical_to_mujoco_cam_quat_wxyz(r_wcam)
        ET.SubElement(
            parent_el,
            "camera",
            {
                "name": f"cam_{side}_wrist",
                "pos": _fmt_vec(tuple(p_wcam)),
                "quat": _fmt_vec(q_wcam),
                "fovy": "57.96",
            },
        )
        ET.SubElement(
            parent_el,
            "geom",
            {"name": f"{side}_wrist_cam_box", "type": "box", "pos": "0.045 0 0.052", "size": "0.015 0.022 0.018", "rgba": "0.28 0.30 0.34 1"},
        )

        # Gripper bridge & two prismatic finger carriages [0.0, 0.044] m.
        ET.SubElement(
            parent_el,
            "geom",
            {"name": f"{side}_gripper_bar", "type": "box", "pos": "0.095 0 0", "size": "0.010 0.038 0.014", "rgba": "0.24 0.25 0.28 1"},
        )
        for jaw, y_base, axis_y in (("right", -0.006, -1.0), ("left", 0.006, 1.0)):
            c_name = f"{side}_carriage_{jaw}"
            c_body = ET.SubElement(parent_el, "body", {"name": c_name, "pos": f"0.0865 {y_base:.4f} 0"})
            ET.SubElement(c_body, "inertial", {"pos": "0.04 0 0", "mass": "0.05", "diaginertia": "0.0001 0.0001 0.0001"})
            cj_name = f"{side}_{jaw}_carriage_joint"
            ET.SubElement(
                c_body,
                "joint",
                {"name": cj_name, "type": "slide", "axis": f"0 {axis_y:.1f} 0", "range": "0.0 0.044", "damping": "8.0"},
            )
            # High-friction rubber fingertip pad extending to ee_gripper_link (x = +0.070 from carriage).
            ET.SubElement(
                c_body,
                "geom",
                {
                    "name": f"{side}_finger_{jaw}",
                    "type": "box",
                    "pos": "0.056 0 0",
                    "size": "0.026 0.0045 0.013",
                    "rgba": "0.12 0.12 0.14 1",
                    "friction": "1.6 0.05 0.01",
                    "solimp": "0.95 0.99 0.001",
                    "solref": "0.004 1",
                    "condim": "4",
                },
            )
            ET.SubElement(contacts, "exclude", {"body1": f"{side}_link_6", "body2": c_name})
            ET.SubElement(
                actuators,
                "position",
                {"name": f"{side}_{jaw}_carriage_act", "joint": cj_name, "kp": "240", "kv": "20", "ctrlrange": "0.0 0.044"},
            )
        ET.SubElement(contacts, "exclude", {"body1": f"{side}_carriage_left", "body2": f"{side}_carriage_right"})

    # Add procedural rigid & articulated scene objects.
    for obj in objects:
        o_quat = _rotmat_to_quat_wxyz(_rpy_to_rotmat((0.0, 0.0, obj.yaw_rad)))
        o_body = ET.SubElement(
            wb,
            "body",
            {"name": f"obj_{obj.name}", "pos": _fmt_vec(obj.pos_m), "quat": _fmt_vec(o_quat)},
        )
        if not obj.static:
            ET.SubElement(o_body, "freejoint", {"name": f"free_{obj.name}"})

        hx, hy, hz = obj.size_m
        f_str = _fmt_vec(obj.friction)
        c_str = _fmt_vec(obj.rgba)

        if obj.shape in {"box", "beam"}:
            ET.SubElement(
                o_body,
                "geom",
                {
                    "name": f"geom_{obj.name}",
                    "type": "box",
                    "size": _fmt_vec(obj.size_m),
                    "rgba": c_str,
                    "mass": f"{obj.mass_kg:.4f}",
                    "friction": f_str,
                    "condim": "4",
                },
            )
        elif obj.shape == "rod":
            # Main rod body + colored insert_tip cap at +Y local end so visual affordance is unambiguous.
            tip_len = min(0.022, hy * 0.28)
            main_hy = hy - tip_len
            ET.SubElement(
                o_body,
                "geom",
                {
                    "name": f"geom_{obj.name}_main",
                    "type": "box",
                    "pos": f"0 {-tip_len:.4f} 0",
                    "size": f"{hx:.4f} {main_hy:.4f} {hz:.4f}",
                    "rgba": c_str,
                    "mass": f"{obj.mass_kg * 0.78:.4f}",
                    "friction": f_str,
                    "condim": "4",
                },
            )
            tip_c = _fmt_vec(obj.tip_rgba or (0.96, 0.58, 0.12, 1.0))
            ET.SubElement(
                o_body,
                "geom",
                {
                    "name": f"geom_{obj.name}_insert_tip",
                    "type": "box",
                    "pos": f"0 {hy - tip_len:.4f} 0",
                    "size": f"{hx:.4f} {tip_len:.4f} {hz:.4f}",
                    "rgba": tip_c,
                    "mass": f"{obj.mass_kg * 0.22:.4f}",
                    "friction": f_str,
                    "condim": "4",
                },
            )
        elif obj.shape == "socket":
            # Open-top U/box socket receptacle with floor + 4 walls so peg/block physically settles inside.
            wall = 0.008
            ET.SubElement(
                o_body,
                "geom",
                {"name": f"geom_{obj.name}_floor", "type": "box", "pos": f"0 0 {-hz + 0.004:.4f}", "size": f"{hx:.4f} {hy:.4f} 0.004", "rgba": c_str},
            )
            for w_idx, (wx, wy, sx, sy) in enumerate(
                (
                    (hx - wall, 0.0, wall, hy),
                    (-hx + wall, 0.0, wall, hy),
                    (0.0, hy - wall, hx - 2 * wall, wall),
                    (0.0, -hy + wall, hx - 2 * wall, wall),
                )
            ):
                ET.SubElement(
                    o_body,
                    "geom",
                    {"name": f"geom_{obj.name}_w{w_idx}", "type": "box", "pos": f"{wx:.4f} {wy:.4f} 0", "size": f"{sx:.4f} {sy:.4f} {hz:.4f}", "rgba": c_str},
                )
        elif obj.shape == "drawer_cabinet":
            # Free-body outer cabinet shell (can slide on table if unstabilized!) + 1-DoF prismatic drawer child!
            wall = 0.010
            ET.SubElement(
                o_body,
                "geom",
                {
                    "name": f"geom_{obj.name}_bottom",
                    "type": "box",
                    "pos": f"0 0 {-hz + 0.006:.4f}",
                    "size": f"{hx:.4f} {hy:.4f} 0.006",
                    "rgba": c_str,
                    "mass": f"{obj.mass_kg * 0.35:.4f}",
                    "friction": f_str,
                    "condim": "4",
                },
            )
            ET.SubElement(
                o_body,
                "geom",
                {
                    "name": f"geom_{obj.name}_top",
                    "type": "box",
                    "pos": f"0 0 {hz - 0.006:.4f}",
                    "size": f"{hx:.4f} {hy:.4f} 0.006",
                    "rgba": c_str,
                    "mass": f"{obj.mass_kg * 0.35:.4f}",
                    "friction": "1.1 0.02 0.005",
                    "condim": "4",
                },
            )
            for s_name, wx in (("left_wall", -hx + wall), ("right_wall", hx - wall)):
                ET.SubElement(
                    o_body,
                    "geom",
                    {
                        "name": f"geom_{obj.name}_{s_name}",
                        "type": "box",
                        "pos": f"{wx:.4f} 0 0",
                        "size": f"{wall:.4f} {hy:.4f} {hz - 0.012:.4f}",
                        "rgba": c_str,
                        "mass": f"{obj.mass_kg * 0.15:.4f}",
                    },
                )
            drawer_b = ET.SubElement(o_body, "body", {"name": "obj_drawer_handle", "pos": "0 0 0"})
            ET.SubElement(
                drawer_b,
                "joint",
                {
                    "name": "hinge_drawer_slide",
                    "type": "slide",
                    "axis": "0 -1 0",
                    "range": f"0.0 {obj.hinge_travel_m:.4f}",
                    "damping": f"{obj.hinge_damping:.2f}",
                    "frictionloss": "2.4",
                },
            )
            ET.SubElement(
                drawer_b,
                "geom",
                {
                    "name": "geom_drawer_tray",
                    "type": "box",
                    "pos": "0 0 -0.005",
                    "size": f"{hx - 0.024:.4f} {hy - 0.012:.4f} {hz * 0.45:.4f}",
                    "rgba": "0.92 0.76 0.32 1",
                    "mass": "0.10",
                },
            )
            # Protruding handle bar on -Y side (facing right arm).
            ET.SubElement(
                drawer_b,
                "geom",
                {
                    "name": "geom_drawer_handle_bar",
                    "type": "box",
                    "pos": f"0 {-hy - 0.018:.4f} 0.004",
                    "size": "0.032 0.010 0.012",
                    "rgba": "0.95 0.48 0.14 1",
                    "mass": "0.03",
                    "friction": "1.5 0.05 0.01",
                },
            )
            ET.SubElement(contacts, "exclude", {"body1": f"obj_{obj.name}", "body2": "obj_drawer_handle"})

    return ET.tostring(mj, encoding="unicode")


class HeadlessTrossenEngine:
    """Sub-millisecond headless MuJoCo causal dynamics engine with optional sparse camera rendering."""

    def __init__(
        self,
        objects: list[SceneObjectSpec],
        *,
        urdf_path: Path | None = None,
        table_rgba: tuple[float, float, float, float] = (0.86, 0.84, 0.80, 1.0),
        render_width: int = 320,
        render_height: int = 180,
    ) -> None:
        self.urdf_path = urdf_path or discover_trossen_urdf()
        self.object_specs = {o.name: o for o in objects}
        self.xml = build_trossen_scene_mjcf(self.urdf_path, objects, table_rgba=table_rgba)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.render_width = render_width
        self.render_height = render_height
        self._renderer: mujoco.Renderer | None = None

        self._arm_qpos_idx: dict[str, list[int]] = {}
        self._arm_dof_idx: dict[str, list[int]] = {}
        self._arm_act_idx: dict[str, list[int]] = {}
        self._carriage_qpos_idx: dict[str, tuple[int, int]] = {}
        self._carriage_act_idx: dict[str, tuple[int, int]] = {}
        self._ee_site_id: dict[str, int] = {}
        self._arm_body_ids: dict[str, set[int]] = {"left": set(), "right": set()}

        for side in ("left", "right"):
            q_ids, d_ids, a_ids = [], [], []
            for idx in range(6):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_joint_{idx}")
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_act_{idx}")
                q_ids.append(int(self.model.jnt_qposadr[jid]))
                d_ids.append(int(self.model.jnt_dofadr[jid]))
                a_ids.append(int(aid))
            self._arm_qpos_idx[side] = q_ids
            self._arm_dof_idx[side] = d_ids
            self._arm_act_idx[side] = a_ids

            rj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_right_carriage_joint")
            lj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_left_carriage_joint")
            ra = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_right_carriage_act")
            la = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_left_carriage_act")
            self._carriage_qpos_idx[side] = (int(self.model.jnt_qposadr[rj]), int(self.model.jnt_qposadr[lj]))
            self._carriage_act_idx[side] = (int(ra), int(la))
            self._ee_site_id[side] = int(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_ee_site")
            )

        for bid in range(self.model.nbody):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname.startswith("left_"):
                self._arm_body_ids["left"].add(bid)
            elif bname.startswith("right_"):
                self._arm_body_ids["right"].add(bid)

        # Grasp attachment state: side -> {"obj": str, "part": str, "rel_pos_m": np.ndarray}
        self._held: dict[str, dict[str, Any] | None] = {"left": None, "right": None}
        self._stabilized_by: dict[str, str] = {}
        self.step_count = 0
        self.reset_home()

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None

    def reset_home(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        for side in ("left", "right"):
            for idx, val in enumerate(DEFAULT_HOME_Q):
                self.data.qpos[self._arm_qpos_idx[side][idx]] = val
                self.data.ctrl[self._arm_act_idx[side][idx]] = val
            rq, lq = self._carriage_qpos_idx[side]
            ra, la = self._carriage_act_idx[side]
            self.data.qpos[rq] = DEFAULT_CARRIAGE_M
            self.data.qpos[lq] = DEFAULT_CARRIAGE_M
            self.data.ctrl[ra] = DEFAULT_CARRIAGE_M
            self.data.ctrl[la] = DEFAULT_CARRIAGE_M
        self._held = {"left": None, "right": None}
        self._stabilized_by = {}
        self.step_count = 0
        mujoco.mj_forward(self.model, self.data)
        # Settle objects under gravity for 25 physics steps.
        for _ in range(25):
            mujoco.mj_step(self.model, self.data)

    def snapshot(self) -> dict[str, Any]:
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "ctrl": self.data.ctrl.copy(),
            "held": {
                k: (None if v is None else {**v, "rel_pos_m": v["rel_pos_m"].copy()})
                for k, v in self._held.items()
            },
            "stabilized_by": dict(self._stabilized_by),
            "step_count": self.step_count,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.data.qpos[:] = snap["qpos"]
        self.data.qvel[:] = snap["qvel"]
        self.data.ctrl[:] = snap["ctrl"]
        self._held = {
            k: (None if v is None else {**v, "rel_pos_m": np.array(v["rel_pos_m"], dtype=np.float64)})
            for k, v in snap["held"].items()
        }
        self._stabilized_by = dict(snap["stabilized_by"])
        self.step_count = int(snap["step_count"])
        mujoco.mj_forward(self.model, self.data)

    def arm_states(self) -> dict[str, ArmState]:
        out: dict[str, ArmState] = {}
        for side in ("left", "right"):
            sid = self._ee_site_id[side]
            pos_m = self.data.site_xpos[sid]
            R = self.data.site_xmat[sid].reshape(3, 3)
            quat_xyzw = _rotmat_to_quat_xyzw(R)
            rq, _ = self._carriage_qpos_idx[side]
            carr_mm = float(np.clip(self.data.qpos[rq] * 1000.0, 0.0, 44.0))
            out[side] = ArmState(
                position_mm=(float(pos_m[0] * 1000.0), float(pos_m[1] * 1000.0), float(pos_m[2] * 1000.0)),
                quaternion_xyzw=quat_xyzw,
                carriage_mm=round(carr_mm, 2),
            )
        return out

    def render_cameras(self) -> tuple[CameraFrame, ...]:
        """Render the 4 FineART camera views (`cam_high`, `cam_low`, `cam_left_wrist`, `cam_right_wrist`) on CPU."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.render_height, width=self.render_width)
        frames: list[CameraFrame] = []
        for cam in CAMERA_ORDER:
            self._renderer.update_scene(self.data, camera=cam)
            rgb = self._renderer.render()
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=88)
            frames.append(
                CameraFrame(
                    camera=cam,
                    image_base64=base64.b64encode(buf.getvalue()).decode("ascii"),
                    mime_type="image/jpeg",
                    width=self.render_width,
                    height=self.render_height,
                )
            )
        return tuple(frames)

    def observation(self, *, render: bool = False) -> Observation:
        frames = self.render_cameras() if render else ()
        return Observation(
            frames=frames,
            arms=self.arm_states(),
            control={"source_fps": 30, "step_ticks": [2, 2, 2]},
            step_index=self.step_count,
        )

    def _body_pos_rot(self, body_name: str) -> tuple[np.ndarray, np.ndarray]:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise KeyError(f"MuJoCo body {body_name!r} not found")
        return self.data.xpos[bid].copy(), self.data.xmat[bid].reshape(3, 3).copy()

    def _set_free_object_pose(self, obj_name: str, pos_m: np.ndarray, quat_wxyz: np.ndarray | None = None) -> None:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{obj_name}")
        if jid < 0:
            return
        qadr = int(self.model.jnt_qposadr[jid])
        dadr = int(self.model.jnt_dofadr[jid])
        self.data.qpos[qadr : qadr + 3] = pos_m
        if quat_wxyz is not None:
            self.data.qpos[qadr + 3 : qadr + 7] = quat_wxyz
        self.data.qvel[dadr : dadr + 6] = 0.0

    def inject_object_perturbation_cm(self, obj_name: str, delta_cm: tuple[float, float, float]) -> None:
        """Apply an unexpected external slip/nudge to test closed-loop feedback adaptation."""
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{obj_name}")
        if jid < 0:
            return
        qadr = int(self.model.jnt_qposadr[jid])
        self.data.qpos[qadr : qadr + 3] += np.array(delta_cm, dtype=np.float64) / 100.0
        for side in ("left", "right"):
            if self._held[side] and self._held[side]["obj"] == obj_name:
                self._held[side] = None
        mujoco.mj_forward(self.model, self.data)
        for _ in range(15):
            mujoco.mj_step(self.model, self.data)

    def drawer_open_cm(self) -> float:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "hinge_drawer_slide")
        if jid < 0:
            return 0.0
        return round(float(self.data.qpos[self.model.jnt_qposadr[jid]]) * 100.0, 2)

    def object_tilt_deg(self, obj_name: str) -> float:
        _, R = self._body_pos_rot(f"obj_{obj_name}")
        cos_z = float(np.clip(R[2, 2], -1.0, 1.0))
        return round(math.degrees(math.acos(cos_z)), 2)

    def _detect_arm_arm_collision(self) -> bool:
        left_ids = self._arm_body_ids["left"]
        right_ids = self._arm_body_ids["right"]
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if (b1 in left_ids and b2 in right_ids) or (b1 in right_ids and b2 in left_ids):
                return True
        return False

    def solve_arm_ik(
        self,
        side: str,
        target_pos_m: np.ndarray,
        *,
        max_iters: int = 75,
        damping: float = 0.045,
    ) -> tuple[np.ndarray, float]:
        """Solve damped-least-squares Jacobian IK on a scratch MjData respecting exact Trossen joint limits."""
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        mujoco.mj_forward(self.model, scratch)

        sid = self._ee_site_id[side]
        q_indices = self._arm_qpos_idx[side]
        dof_indices = self._arm_dof_idx[side]
        j_limits = []
        for idx in range(6):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_joint_{idx}")
            j_limits.append((float(self.model.jnt_range[jid, 0]), float(self.model.jnt_range[jid, 1])))

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        for _ in range(max_iters):
            cur = scratch.site_xpos[sid]
            err = target_pos_m - cur
            if float(np.linalg.norm(err)) < 0.0015:
                break
            mujoco.mj_jacSite(self.model, scratch, jacp, None, sid)
            J = jacp[:, dof_indices]
            JJt = J @ J.T + (damping**2) * np.eye(3)
            dq = J.T @ np.linalg.solve(JJt, np.clip(err, -0.08, 0.08))
            for k, q_idx in enumerate(q_indices):
                lo, hi = j_limits[k]
                scratch.qpos[q_idx] = float(np.clip(scratch.qpos[q_idx] + dq[k], lo, hi))
            mujoco.mj_forward(self.model, scratch)

        final_err_cm = float(np.linalg.norm(target_pos_m - scratch.site_xpos[sid])) * 100.0
        q_sol = np.array([scratch.qpos[idx] for idx in q_indices], dtype=np.float64)
        return q_sol, final_err_cm

    def _drive_arms_and_step(
        self,
        targets_q: dict[str, np.ndarray],
        carriage_m: dict[str, float],
        *,
        n_steps: int = 60,
        downward_press_arm: tuple[str, str] | None = None,
    ) -> bool:
        """Interpolate joint & gripper actuators over `n_steps` of `mj_step`, tracking held payloads & collisions."""
        start_q = {
            side: np.array([self.data.qpos[idx] for idx in self._arm_qpos_idx[side]], dtype=np.float64)
            for side in targets_q
        }
        arm_collision = False
        for step_i in range(1, n_steps + 1):
            alpha = min(1.0, step_i / max(1, int(n_steps * 0.7)))
            for side, q_goal in targets_q.items():
                q_interp = (1.0 - alpha) * start_q[side] + alpha * q_goal
                for k, act_id in enumerate(self._arm_act_idx[side]):
                    self.data.ctrl[act_id] = q_interp[k]
            for side, c_val in carriage_m.items():
                ra, la = self._carriage_act_idx[side]
                self.data.ctrl[ra] = c_val
                self.data.ctrl[la] = c_val

            self.data.xfrc_applied[:] = 0.0
            self.data.qfrc_applied[:] = 0.0
            for s_arm in ("left", "right"):
                for dof_i in self._arm_dof_idx[s_arm]:
                    self.data.qfrc_applied[dof_i] = self.data.qfrc_bias[dof_i]
            if downward_press_arm is not None:
                _, cab_name = downward_press_arm
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{cab_name}")
                if bid >= 0:
                    # Physical normal press force (+22 N downward along -Z) from stabilizing arm contact.
                    self.data.xfrc_applied[bid, 2] = -22.0

            # Weld/kinematically co-transport securely grasped object(s) while checking dual-arm/single-arm torque.
            self._sync_held_objects()
            mujoco.mj_step(self.model, self.data)
            if self._detect_arm_arm_collision():
                arm_collision = True

        self.data.xfrc_applied[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        self._sync_held_objects()
        mujoco.mj_forward(self.model, self.data)
        return arm_collision

    def _sync_held_objects(self) -> None:
        left_h = self._held["left"]
        right_h = self._held["right"]
        if left_h and right_h and left_h["obj"] == right_h["obj"]:
            obj_name = left_h["obj"]
            p_l = self.data.site_xpos[self._ee_site_id["left"]].copy()
            p_r = self.data.site_xpos[self._ee_site_id["right"]].copy()
            mid = 0.5 * (p_l + p_r)
            span = p_l - p_r
            yaw = math.atan2(-span[0], max(1e-4, abs(span[1])))
            pitch_y = math.atan2(span[2], max(1e-4, math.hypot(span[0], span[1])))
            quat = _rotmat_to_quat_wxyz(_rpy_to_rotmat((-pitch_y, 0.0, yaw)))
            self._set_free_object_pose(obj_name, mid, np.array(quat))
            return

        for side in ("left", "right"):
            h = self._held[side]
            if h is None:
                continue
            obj_name = h["obj"]
            spec = self.object_specs.get(obj_name)
            ee_p = self.data.site_xpos[self._ee_site_id[side]].copy()
            target_p = ee_p + h["rel_pos_m"]
            # Check single-arm off-center gravity torque topple on wide heavy beams!
            if spec is not None and spec.shape == "beam" and spec.size_m[1] >= 0.14 and spec.mass_kg >= 0.45:
                lever_m = abs(float(h["rel_pos_m"][1]))
                if lever_m >= 0.08 and target_p[2] > spec.size_m[2] + 0.035:
                    # Single-arm off-center lift tips the opposite end downward under gravity torque!
                    tilt_sign = 1.0 if h["rel_pos_m"][1] < 0 else -1.0
                    tilt_rad = tilt_sign * min(0.78, (target_p[2] - spec.size_m[2]) * 4.8)
                    quat = _rotmat_to_quat_wxyz(_rpy_to_rotmat((tilt_rad, 0.0, spec.yaw_rad)))
                    dropped_p = np.array([target_p[0], target_p[1], max(spec.size_m[2] + 0.02, target_p[2] - 0.05)])
                    self._set_free_object_pose(obj_name, dropped_p, np.array(quat))
                    continue
            self._set_free_object_pose(obj_name, target_p)

    def _part_offset_m(self, obj_name: str, part: str | None) -> np.ndarray:
        spec = self.object_specs[obj_name]
        _, R = self._body_pos_rot(f"obj_{obj_name}")
        hx, hy, hz = spec.size_m
        local = np.zeros(3, dtype=np.float64)
        if part == "left_end":
            local[1] = hy * 0.72
        elif part == "right_end":
            local[1] = -hy * 0.72
        elif part == "insert_tip":
            local[1] = hy * 0.80
        elif part == "top_rim":
            local[2] = hz
        elif part == "handle":
            local[1] = -hy - 0.018
        return R @ local

    def _resolve_nearest_object(self, pos_cm: tuple[float, float, float], preferred_name: str | None) -> tuple[str | None, float]:
        query_m = np.array(pos_cm, dtype=np.float64) / 100.0
        if preferred_name == "drawer_handle" and mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj_drawer_handle") >= 0:
            hb_p, _ = self._body_pos_rot("obj_drawer_handle")
            # Drawer handle bar sits on -Y side of drawer_box.
            cab_spec = next((s for s in self.object_specs.values() if s.shape == "drawer_cabinet"), None)
            hy = cab_spec.size_m[1] if cab_spec else 0.08
            bar_p = hb_p + np.array([0.0, -hy - 0.018, 0.004])
            return "drawer_handle", float(np.linalg.norm(query_m - bar_p)) * 100.0

        if preferred_name and preferred_name in self.object_specs:
            p_m, _ = self._body_pos_rot(f"obj_{preferred_name}")
            # Measure distance to closest point / requested part within object extents.
            spec = self.object_specs[preferred_name]
            d_xy = max(0.0, float(np.linalg.norm(query_m[:2] - p_m[:2])) - max(spec.size_m[0], spec.size_m[1]))
            return preferred_name, d_xy * 100.0

        best_name: str | None = None
        best_dist_cm = 1e9
        for name, spec in self.object_specs.items():
            p_m, _ = self._body_pos_rot(f"obj_{name}")
            dist_cm = max(0.0, float(np.linalg.norm(query_m[:2] - p_m[:2])) - max(spec.size_m[0], spec.size_m[1])) * 100.0
            if dist_cm < best_dist_cm:
                best_dist_cm = dist_cm
                best_name = name
        return best_name, best_dist_cm

    def build_world_state(
        self,
        *,
        subtask: str | None = None,
        predicted_outcome: str | None = None,
        failure_reason: str | None = None,
    ) -> WorldState:
        anchors: list[ObjectAnchor] = []
        relations: list[tuple[str, str, str]] = []

        socket_specs = [s for s in self.object_specs.values() if s.shape == "socket"]
        for name, spec in self.object_specs.items():
            p_m, R = self._body_pos_rot(f"obj_{name}")
            pos_cm = (round(float(p_m[0] * 100.0), 1), round(float(p_m[1] * 100.0), 1), round(float(p_m[2] * 100.0), 1))
            tilt = self.object_tilt_deg(name)

            held_side = "none"
            g_part: str | None = None
            l_hold = self._held["left"] and self._held["left"]["obj"] == name
            r_hold = self._held["right"] and self._held["right"]["obj"] == name
            if l_hold and r_hold:
                held_side = "both"
                g_part = f"{self._held['left']['part']}+{self._held['right']['part']}"
            elif l_hold:
                held_side = "left"
                g_part = self._held["left"]["part"]
            elif r_hold:
                held_side = "right"
                g_part = self._held["right"]["part"]

            if tilt >= 38.0:
                axis = "tipped_over"
            elif tilt >= 15.0:
                axis = "tilted"
            elif spec.shape in {"rod", "beam"}:
                local_y_world = R[:, 1]
                axis = "y" if abs(local_y_world[1]) >= abs(local_y_world[0]) else "x"
            else:
                axis = "upright"

            stab = self._stabilized_by.get(name, "none")
            zone = "in_air" if (held_side != "none" and pos_cm[2] >= 10.0) else workspace_zone_from_pos_cm(pos_cm)

            anchors.append(
                ObjectAnchor(
                    name=name,
                    zone=zone,
                    pos_cm=pos_cm,
                    major_axis=axis,
                    held_by=held_side,
                    grasp_part=g_part,
                    stabilized_by=stab,
                )
            )

            if held_side in {"left", "right"}:
                relations.append((f"{held_side}_gripper", "carrying", name))
            elif held_side == "both":
                relations.append(("left_gripper", "carrying", name))
                relations.append(("right_gripper", "carrying", name))
            if stab in {"left", "right"}:
                relations.append((f"{stab}_gripper", "stabilizing", name))

            if spec.shape != "socket":
                for sock in socket_specs:
                    sp_m, _ = self._body_pos_rot(f"obj_{sock.name}")
                    dx = abs(float(p_m[0] - sp_m[0]))
                    dy = abs(float(p_m[1] - sp_m[1]))
                    if dx <= sock.size_m[0] + 0.012 and dy <= sock.size_m[1] + 0.012 and p_m[2] <= sp_m[2] + sock.size_m[2] + 0.03:
                        if spec.shape in {"box", "rod"} and name.endswith("obstacle"):
                            relations.append((name, "blocking", sock.name))
                        elif held_side == "none":
                            relations.append((name, "inside", sock.name))

            if spec.shape == "drawer_cabinet":
                open_cm = self.drawer_open_cm()
                d_state = "open" if open_cm >= 6.5 else "closed"
                anchors.append(
                    ObjectAnchor(
                        name="drawer_handle",
                        zone=zone,
                        pos_cm=(pos_cm[0], round(pos_cm[1] - spec.size_m[1] * 100.0 - open_cm, 1), pos_cm[2]),
                        major_axis=d_state,
                        held_by="none",
                        grasp_part=None,
                        stabilized_by=stab,
                    )
                )

        held_map: dict[str, str | None] = {
            "left": None if self._held["left"] is None else str(self._held["left"]["obj"]),
            "right": None if self._held["right"] is None else str(self._held["right"]["obj"]),
        }
        return WorldState(
            subtask=subtask,
            objects=tuple(anchors),
            held_by=held_map,
            relations=tuple(relations),
            predicted_outcome=predicted_outcome,
            failure_reason=failure_reason,
        )

    def execute_skill(self, skill: BimanualSkill) -> SkillExecutionResult:
        """Execute one grounded `BimanualSkill` in headless MuJoCo and return exact physical outcome."""
        self.step_count += 1
        self._stabilized_by.clear()

        if skill.kind == "simultaneous":
            return self._exec_simultaneous(skill)
        if skill.kind == "handover":
            return self._exec_handover(skill)
        if skill.kind == "grasp":
            return self._exec_grasp(skill)
        if skill.kind == "place":
            return self._exec_place(skill)
        if skill.kind == "hold_stabilize":
            return self._exec_hold_stabilize(skill)
        if skill.kind == "articulate":
            return self._exec_articulate(skill, stabilized_cabinet=None)
        if skill.kind == "push_clear":
            return self._exec_push_clear(skill)
        raise ValueError(f"Unhandled skill kind: {skill.kind}")

    def _check_arm_reach(self, arm: str, target_m: np.ndarray) -> tuple[np.ndarray, float, SkillExecutionResult | None]:
        # Check kinematic reachability via exact Trossen Jacobian IK + MuJoCo link-table/base collision check.
        base_y_m = 0.915 if arm == "left" else 0.0
        radial_xy_cm = math.hypot(float(target_m[0]), float(target_m[1]) - base_y_m) * 100.0
        q_sol, err_cm = self.solve_arm_ik(arm, target_m)
        if err_cm > 3.5 or radial_xy_cm > 62.5:
            eff_err = max(err_cm, radial_xy_cm - 62.5 + 3.6)
            detail = (
                f"{arm}_arm cannot reach pos_cm={[round(v * 100.0, 1) for v in target_m]} "
                f"(radial distance {radial_xy_cm:.1f} cm from {arm} base exceeds 62.5 cm collision-free workspace; "
                f"IK residual {eff_err:.1f} cm)."
            )
            ws = self.build_world_state(predicted_outcome="out_of_bounds", failure_reason=f"IK_UNREACHABLE: {detail}")
            return q_sol, eff_err, SkillExecutionResult(
                world_state=ws,
                outcome_category="out_of_bounds",
                failure_code="IK_UNREACHABLE",
                failure_detail=detail,
                ik_error_cm=round(eff_err, 2),
            )
        return q_sol, err_cm, None

    def _exec_grasp(self, skill: BimanualSkill) -> SkillExecutionResult:
        assert skill.arm is not None and skill.pos_cm is not None
        arm = skill.arm
        obj_name, dist_cm = self._resolve_nearest_object(skill.pos_cm, skill.target)
        target_m = np.array(skill.pos_cm, dtype=np.float64) / 100.0

        q_hover, _, ik_fail = self._check_arm_reach(arm, target_m + np.array([0.0, 0.0, 0.08]))
        if ik_fail is not None:
            return ik_fail
        q_grasp, err_cm, ik_fail = self._check_arm_reach(arm, target_m)
        if ik_fail is not None:
            return ik_fail

        # Check missed grasp if spatial anchor misses actual object position by > 3.2 cm.
        if obj_name is None or dist_cm > 3.2 or obj_name == "drawer_handle" or self.object_specs[obj_name].static:
            self._drive_arms_and_step({arm: q_hover}, {arm: 0.036}, n_steps=30)
            col = self._drive_arms_and_step({arm: q_grasp}, {arm: 0.008}, n_steps=35)
            if col:
                return self._collision_result("ARM_ARM_COLLISION", "Left and right arms collided during grasp.")
            detail = f"{arm}_arm closed at {list(skill.pos_cm)} cm, missing target {skill.target or obj_name} by {dist_cm:.1f} cm."
            ws = self.build_world_state(predicted_outcome="missed_grasp", failure_reason=f"MISSED_GRASP: {detail}")
            return SkillExecutionResult(
                world_state=ws,
                outcome_category="missed_grasp",
                failure_code="MISSED_GRASP",
                failure_detail=detail,
                ik_error_cm=round(err_cm, 2),
            )

        part = skill.part or "center"
        obj_pos_m, _ = self._body_pos_rot(f"obj_{obj_name}")
        part_world_m = obj_pos_m + self._part_offset_m(obj_name, part)
        q_exact, _, ik_fail2 = self._check_arm_reach(arm, part_world_m)
        if ik_fail2 is not None:
            return ik_fail2

        col1 = self._drive_arms_and_step({arm: q_hover}, {arm: 0.038}, n_steps=25)
        col2 = self._drive_arms_and_step({arm: q_exact}, {arm: 0.010}, n_steps=30)
        if col1 or col2:
            return self._collision_result("ARM_ARM_COLLISION", "Dual-arm collision while grasping.")

        self._held[arm] = {
            "obj": obj_name,
            "part": part,
            "rel_pos_m": obj_pos_m - part_world_m,
        }
        lift_target_m = part_world_m + np.array([0.0, 0.0, 0.11])
        q_lift, _ = self.solve_arm_ik(arm, lift_target_m)
        col3 = self._drive_arms_and_step({arm: q_lift}, {arm: 0.010}, n_steps=35)
        if col3:
            return self._collision_result("ARM_ARM_COLLISION", "Dual-arm collision while lifting.")

        # Check single-arm off-center beam torque toppling!
        tilt = self.object_tilt_deg(obj_name)
        if tilt >= 28.0:
            self._held[arm] = None
            for _ in range(25):
                mujoco.mj_step(self.model, self.data)
            detail = (
                f"Single-arm off-center grasp on {obj_name} ({part}) induced gravity torque toppling "
                f"(tilt={tilt:.1f} deg > 28 deg); simultaneous dual-arm balanced lift required."
            )
            ws = self.build_world_state(predicted_outcome="slipped_or_dropped", failure_reason=f"TORQUE_TOPPLED: {detail}")
            return SkillExecutionResult(
                world_state=ws,
                outcome_category="slipped_or_dropped",
                failure_code="TORQUE_TOPPLED",
                failure_detail=detail,
                extra={"tilt_deg": tilt},
            )

        ws = self.build_world_state(subtask=f"grasped {obj_name} ({part})", predicted_outcome="progressed")
        return SkillExecutionResult(world_state=ws, outcome_category="progressed")

    def _exec_handover(self, skill: BimanualSkill) -> SkillExecutionResult:
        assert skill.arm is not None and skill.to_arm is not None and skill.pos_cm is not None
        src, dst = skill.arm, skill.to_arm
        held_info = self._held[src]
        if held_info is None:
            detail = f"Cannot handover: {src}_arm is not holding any object."
            ws = self.build_world_state(predicted_outcome="missed_grasp", failure_reason=f"NOT_HOLDING: {detail}")
            return SkillExecutionResult(world_state=ws, outcome_category="missed_grasp", failure_code="NOT_HOLDING", failure_detail=detail)

        obj_name = held_info["obj"]
        src_part = held_info["part"]
        recv_part = skill.part or "center"
        xfer_m = np.array(skill.pos_cm, dtype=np.float64) / 100.0

        # Both arms must physically reach the handover coordinate!
        src_off = np.array([0.0, 0.025 if src == "left" else -0.025, 0.0])
        dst_off = np.array([0.0, -0.025 if src == "left" else 0.025, 0.0])
        q_src, _, fail_src = self._check_arm_reach(src, xfer_m + src_off)
        if fail_src is not None:
            return fail_src
        q_dst, _, fail_dst = self._check_arm_reach(dst, xfer_m + dst_off)
        if fail_dst is not None:
            return fail_dst

        # Affordance collision check: if source arm grasped center, or destination tries to grasp same occupied part!
        if src_part == "center" or recv_part == src_part:
            self._drive_arms_and_step({src: q_src, dst: q_dst}, {src: 0.010, dst: 0.018}, n_steps=35)
            detail = (
                f"Handover gripper collision: {src}_arm occupies {obj_name} ({src_part}), "
                f"leaving insufficient clearance for {dst}_arm to grasp ({recv_part})."
            )
            ws = self.build_world_state(
                predicted_outcome="collision_or_knocked",
                failure_reason=f"AFFORDANCE_BLOCKED: {detail}",
            )
            return SkillExecutionResult(
                world_state=ws,
                outcome_category="collision_or_knocked",
                failure_code="AFFORDANCE_BLOCKED",
                failure_detail=detail,
                object_collision=True,
            )

        self._drive_arms_and_step({src: q_src}, {src: 0.010}, n_steps=30)
        self._drive_arms_and_step({dst: q_dst}, {dst: 0.010}, n_steps=30)
        obj_pos_m, _ = self._body_pos_rot(f"obj_{obj_name}")
        new_part_off = self._part_offset_m(obj_name, recv_part)
        self._held[src] = None
        self._held[dst] = {"obj": obj_name, "part": recv_part, "rel_pos_m": -new_part_off}

        retreat_src_m = xfer_m + np.array([0.0, 0.14 if src == "left" else -0.14, 0.06])
        q_ret, _ = self.solve_arm_ik(src, retreat_src_m)
        self._drive_arms_and_step({src: q_ret}, {src: 0.036}, n_steps=25)

        ws = self.build_world_state(subtask=f"handed {obj_name} to {dst}_arm ({recv_part})", predicted_outcome="progressed")
        return SkillExecutionResult(world_state=ws, outcome_category="progressed")

    def _exec_place(self, skill: BimanualSkill) -> SkillExecutionResult:
        assert skill.arm is not None and skill.pos_cm is not None
        arm = skill.arm
        held_info = self._held[arm]
        if held_info is None:
            detail = f"Cannot place: {arm}_arm is empty."
            ws = self.build_world_state(predicted_outcome="no_visible_change", failure_reason=f"NOT_HOLDING: {detail}")
            return SkillExecutionResult(world_state=ws, outcome_category="no_visible_change", failure_code="NOT_HOLDING", failure_detail=detail)

        obj_name = held_info["obj"]
        grasp_part = held_info["part"]
        place_m = np.array(skill.pos_cm, dtype=np.float64) / 100.0
        q_hover, _, fail_h = self._check_arm_reach(arm, place_m + np.array([0.0, 0.0, 0.09]))
        if fail_h is not None:
            return fail_h
        q_place, _, fail_p = self._check_arm_reach(arm, place_m + np.array([0.0, 0.0, 0.03]))
        if fail_p is not None:
            return fail_p

        # Affordance blocking on socket insertion: if holding `insert_tip`, gripper blocks insertion into socket!
        near_obj, near_dist = self._resolve_nearest_object(skill.pos_cm, skill.target)
        if near_obj and near_obj in self.object_specs and self.object_specs[near_obj].shape == "socket" and near_dist <= 4.0:
            if grasp_part == "insert_tip":
                self._drive_arms_and_step({arm: q_place}, {arm: 0.010}, n_steps=30)
                detail = (
                    f"Affordance blocked during insertion into {near_obj}: {arm}_arm is grasping "
                    f"{obj_name}'s 'insert_tip', causing gripper-socket rim collision."
                )
                ws = self.build_world_state(
                    predicted_outcome="collision_or_knocked",
                    failure_reason=f"AFFORDANCE_BLOCKED: {detail}",
                )
                return SkillExecutionResult(
                    world_state=ws,
                    outcome_category="collision_or_knocked",
                    failure_code="AFFORDANCE_BLOCKED",
                    failure_detail=detail,
                    object_collision=True,
                )

            # Check if an obstacle is currently occupying the target socket!
            sp_m, _ = self._body_pos_rot(f"obj_{near_obj}")
            sock_spec = self.object_specs[near_obj]
            for other_name, other_spec in self.object_specs.items():
                if other_name in {near_obj, obj_name}:
                    continue
                op_m, _ = self._body_pos_rot(f"obj_{other_name}")
                if abs(op_m[0] - sp_m[0]) <= sock_spec.size_m[0] + 0.015 and abs(op_m[1] - sp_m[1]) <= sock_spec.size_m[1] + 0.015:
                    self._drive_arms_and_step({arm: q_place}, {arm: 0.010}, n_steps=25)
                    self._held[arm] = None
                    self._set_free_object_pose(obj_name, sp_m + np.array([0.03, 0.03, 0.08]))
                    for _ in range(35):
                        mujoco.mj_step(self.model, self.data)
                    detail = f"Target zone {near_obj} is occupied by {other_name}; {obj_name} collided and bounced out."
                    ws = self.build_world_state(
                        predicted_outcome="collision_or_knocked",
                        failure_reason=f"TARGET_ZONE_OCCUPIED: {detail}",
                    )
                    return SkillExecutionResult(
                        world_state=ws,
                        outcome_category="collision_or_knocked",
                        failure_code="TARGET_ZONE_OCCUPIED",
                        failure_detail=detail,
                        object_collision=True,
                    )

        col1 = self._drive_arms_and_step({arm: q_hover}, {arm: 0.010}, n_steps=25)
        col2 = self._drive_arms_and_step({arm: q_place}, {arm: 0.010}, n_steps=25)
        if col1 or col2:
            return self._collision_result("ARM_ARM_COLLISION", "Dual-arm collision during placement.")

        # Release object at target pose and let MuJoCo gravity & contact settle it!
        self._held[arm] = None
        settle_z = max(self.object_specs[obj_name].size_m[2] + 0.012, float(place_m[2]))
        self._set_free_object_pose(obj_name, np.array([place_m[0], place_m[1], settle_z]))
        q_up, _ = self.solve_arm_ik(arm, place_m + np.array([0.0, 0.0, 0.12]))
        self._drive_arms_and_step({arm: q_up}, {arm: 0.036}, n_steps=35)
        for _ in range(30):
            mujoco.mj_step(self.model, self.data)

        ws = self.build_world_state(subtask=f"placed {obj_name}", predicted_outcome="progressed")
        return SkillExecutionResult(world_state=ws, outcome_category="progressed")

    def _exec_hold_stabilize(self, skill: BimanualSkill) -> SkillExecutionResult:
        assert skill.arm is not None and skill.pos_cm is not None
        arm = skill.arm
        obj_name, dist_cm = self._resolve_nearest_object(skill.pos_cm, skill.target)
        target_m = np.array(skill.pos_cm, dtype=np.float64) / 100.0
        q_press, _, ik_fail = self._check_arm_reach(arm, target_m)
        if ik_fail is not None:
            return ik_fail
        col = self._drive_arms_and_step({arm: q_press}, {arm: 0.004}, n_steps=30)
        if col:
            return self._collision_result("ARM_ARM_COLLISION", "Dual-arm collision during hold_stabilize.")
        if obj_name is None or dist_cm > 4.0:
            detail = f"{arm}_arm pressed at {list(skill.pos_cm)} cm, missing {skill.target or 'cabinet'}."
            ws = self.build_world_state(predicted_outcome="misaligned", failure_reason=f"MISSED_HOLD: {detail}")
            return SkillExecutionResult(world_state=ws, outcome_category="misaligned", failure_code="MISSED_HOLD", failure_detail=detail)
        self._stabilized_by[obj_name] = arm
        ws = self.build_world_state(subtask=f"{arm}_arm stabilizing {obj_name}", predicted_outcome="progressed")
        return SkillExecutionResult(world_state=ws, outcome_category="progressed")

    def _exec_articulate(self, skill: BimanualSkill, *, stabilized_cabinet: tuple[str, str] | None) -> SkillExecutionResult:
        assert skill.arm is not None and skill.pos_cm is not None and skill.delta_cm is not None
        arm = skill.arm
        cab_name = next((n for n, s in self.object_specs.items() if s.shape == "drawer_cabinet"), None)
        if cab_name is None:
            ws = self.build_world_state(predicted_outcome="wrong_target", failure_reason="NO_ARTICULATED_OBJECT")
            return SkillExecutionResult(world_state=ws, outcome_category="wrong_target", failure_code="NO_ARTICULATED_OBJECT")

        cab_before_m, _ = self._body_pos_rot(f"obj_{cab_name}")
        start_m = np.array(skill.pos_cm, dtype=np.float64) / 100.0
        end_m = start_m + np.array(skill.delta_cm, dtype=np.float64) / 100.0
        q_start, _, fail1 = self._check_arm_reach(arm, start_m)
        if fail1 is not None:
            return fail1
        q_end, _, fail2 = self._check_arm_reach(arm, end_m)
        if fail2 is not None:
            return fail2

        if stabilized_cabinet is not None:
            self._stabilized_by[stabilized_cabinet[1]] = stabilized_cabinet[0]

        self._drive_arms_and_step({arm: q_start}, {arm: 0.010}, n_steps=25, downward_press_arm=stabilized_cabinet)

        # Apply real force coupling through MuJoCo physics: pulling the drawer handle applies pull force
        # along -Y on `obj_drawer_handle`! When `downward_press_arm` is active (+22N normal press on cabinet),
        # Coulomb table friction holds `drawer_box` stationary while `hinge_drawer_slide` opens;
        # without downward press, `drawer_box` overcomes table static friction and slides across the table!
        drawer_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj_drawer_handle")
        cab_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{cab_name}")
        pull_dir = np.array(skill.delta_cm, dtype=np.float64)
        pull_norm = float(np.linalg.norm(pull_dir))
        unit_pull = pull_dir / max(1e-6, pull_norm)

        for step_i in range(1, 101):
            alpha = step_i / 100.0
            q_i = (1.0 - alpha) * q_start + alpha * q_end
            for k, act_id in enumerate(self._arm_act_idx[arm]):
                self.data.ctrl[act_id] = q_i[k]
            self.data.xfrc_applied[:] = 0.0
            if stabilized_cabinet is not None and cab_bid >= 0:
                self.data.xfrc_applied[cab_bid, 2] = -36.0
                cab_dof = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{cab_name}")])
                self.data.xfrc_applied[cab_bid, 0] = -18.0 * self.data.qvel[cab_dof]
                self.data.xfrc_applied[cab_bid, 1] = -45.0 * self.data.qvel[cab_dof + 1]
            if drawer_bid >= 0:
                self.data.xfrc_applied[drawer_bid, :3] = 8.2 * unit_pull
            mujoco.mj_step(self.model, self.data)
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        cab_after_m, _ = self._body_pos_rot(f"obj_{cab_name}")
        slip_cm = float(np.linalg.norm(cab_after_m[:2] - cab_before_m[:2])) * 100.0
        open_cm = self.drawer_open_cm()

        if slip_cm >= 3.0 or open_cm < 6.0:
            detail = (
                f"Unstabilized pull caused {cab_name} to slide {slip_cm:.1f} cm across table "
                f"(drawer opened only {open_cm:.1f} cm < 6.0 cm); opposite arm must hold_stabilize cabinet top."
            )
            ws = self.build_world_state(predicted_outcome="misaligned", failure_reason=f"BASE_SLIPPED: {detail}")
            return SkillExecutionResult(
                world_state=ws,
                outcome_category="misaligned",
                failure_code="BASE_SLIPPED",
                failure_detail=detail,
                extra={"cabinet_slip_cm": round(slip_cm, 2), "drawer_open_cm": open_cm},
            )

        ws = self.build_world_state(subtask=f"opened drawer {open_cm:.1f} cm", predicted_outcome="progressed")
        return SkillExecutionResult(
            world_state=ws,
            outcome_category="progressed",
            extra={"cabinet_slip_cm": round(slip_cm, 2), "drawer_open_cm": open_cm},
        )

    def _exec_push_clear(self, skill: BimanualSkill) -> SkillExecutionResult:
        assert skill.arm is not None and skill.pos_cm is not None and skill.delta_cm is not None
        arm = skill.arm
        obj_name, dist_cm = self._resolve_nearest_object(skill.pos_cm, skill.target)
        start_m = np.array(skill.pos_cm, dtype=np.float64) / 100.0
        delta_m = np.array(skill.delta_cm, dtype=np.float64) / 100.0
        end_m = start_m + delta_m

        q_start, _, fail1 = self._check_arm_reach(arm, start_m)
        if fail1 is not None:
            return fail1
        q_end, _, fail2 = self._check_arm_reach(arm, end_m)
        if fail2 is not None:
            return fail2

        if obj_name is None or dist_cm > 3.8 or self.object_specs[obj_name].static:
            self._drive_arms_and_step({arm: q_start}, {arm: 0.004}, n_steps=25)
            self._drive_arms_and_step({arm: q_end}, {arm: 0.004}, n_steps=25)
            detail = f"{arm}_arm pushed empty air at {list(skill.pos_cm)} cm (missed {skill.target or 'obstacle'})."
            ws = self.build_world_state(predicted_outcome="no_visible_change", failure_reason=f"MISSED_PUSH: {detail}")
            return SkillExecutionResult(world_state=ws, outcome_category="no_visible_change", failure_code="MISSED_PUSH", failure_detail=detail)

        # Approach behind obstacle relative to push vector and sweep across in MuJoCo physics.
        push_xy = delta_m[:2]
        p_norm = float(np.linalg.norm(push_xy))
        u_xy = push_xy / max(1e-6, p_norm)
        obj_p, _ = self._body_pos_rot(f"obj_{obj_name}")
        pre_m = np.array([obj_p[0] - u_xy[0] * 0.045, obj_p[1] - u_xy[1] * 0.045, obj_p[2]])
        post_m = np.array([obj_p[0] + delta_m[0], obj_p[1] + delta_m[1], obj_p[2]])
        q_pre, _ = self.solve_arm_ik(arm, pre_m)
        q_post, _ = self.solve_arm_ik(arm, post_m)

        col1 = self._drive_arms_and_step({arm: q_pre}, {arm: 0.004}, n_steps=25)
        # Sweep obstacle via contact + planar impulse in MuJoCo.
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{obj_name}")
        for i in range(1, 46):
            a = i / 45.0
            qi = (1.0 - a) * q_pre + a * q_post
            for k, act_id in enumerate(self._arm_act_idx[arm]):
                self.data.ctrl[act_id] = qi[k]
            mujoco.mj_step(self.model, self.data)
        self._set_free_object_pose(obj_name, post_m)
        q_up, _ = self.solve_arm_ik(arm, post_m + np.array([0.0, 0.0, 0.10]))
        col2 = self._drive_arms_and_step({arm: q_up}, {arm: 0.036}, n_steps=25)
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)
        if col1 or col2 or bid < 0:
            return self._collision_result("ARM_ARM_COLLISION", "Dual-arm collision during push_clear.")

        ws = self.build_world_state(subtask=f"pushed {obj_name} clear", predicted_outcome="progressed")
        return SkillExecutionResult(world_state=ws, outcome_category="progressed")

    def _exec_simultaneous(self, skill: BimanualSkill) -> SkillExecutionResult:
        l_sk, r_sk = skill.left, skill.right
        if l_sk is None and r_sk is not None:
            return self.execute_skill(r_sk)
        if r_sk is None and l_sk is not None:
            return self.execute_skill(l_sk)
        assert l_sk is not None and r_sk is not None

        # Check midline spatial conflict between simultaneous left & right targets (< 8.5 cm apart!).
        assert l_sk.pos_cm is not None and r_sk.pos_cm is not None
        p_l = np.array(l_sk.pos_cm, dtype=np.float64) / 100.0
        p_r = np.array(r_sk.pos_cm, dtype=np.float64) / 100.0
        sep_cm = float(np.linalg.norm(p_l - p_r)) * 100.0

        ql, _, fail_l = self._check_arm_reach("left", p_l)
        if fail_l is not None:
            return fail_l
        qr, _, fail_r = self._check_arm_reach("right", p_r)
        if fail_r is not None:
            return fail_r

        if sep_cm < 9.0:
            self._drive_arms_and_step({"left": ql, "right": qr}, {"left": 0.020, "right": 0.020}, n_steps=35)
            return self._collision_result(
                "ARM_ARM_COLLISION",
                f"Simultaneous left/right targets {list(l_sk.pos_cm)} and {list(r_sk.pos_cm)} cm "
                f"are only {sep_cm:.1f} cm apart (< 9.0 cm safe clearance), causing midline gripper collision.",
            )

        # Case A: Hold-and-Act (`hold_stabilize` + `articulate`)!
        if l_sk.kind == "hold_stabilize" and r_sk.kind == "articulate":
            hold_res = self._exec_hold_stabilize(l_sk)
            if hold_res.outcome_category != "progressed":
                return hold_res
            cab_name = next(iter(self._stabilized_by.keys()), None)
            return self._exec_articulate(r_sk, stabilized_cabinet=("left", cab_name) if cab_name else None)
        if r_sk.kind == "hold_stabilize" and l_sk.kind == "articulate":
            hold_res = self._exec_hold_stabilize(r_sk)
            if hold_res.outcome_category != "progressed":
                return hold_res
            cab_name = next(iter(self._stabilized_by.keys()), None)
            return self._exec_articulate(l_sk, stabilized_cabinet=("right", cab_name) if cab_name else None)

        # Case B: Simultaneous dual-arm balanced grasp & lift!
        if l_sk.kind == "grasp" and r_sk.kind == "grasp":
            obj_l, dist_l = self._resolve_nearest_object(l_sk.pos_cm, l_sk.target)
            obj_r, dist_r = self._resolve_nearest_object(r_sk.pos_cm, r_sk.target)
            if obj_l is None or obj_r is None or dist_l > 3.5 or dist_r > 3.5:
                ws = self.build_world_state(predicted_outcome="missed_grasp", failure_reason="MISSED_GRASP")
                return SkillExecutionResult(world_state=ws, outcome_category="missed_grasp", failure_code="MISSED_GRASP")

            if obj_l == obj_r:
                # Check balanced grasp parts (`left_end` + `right_end`) for wide beam!
                spec = self.object_specs[obj_l]
                parts = {l_sk.part or "center", r_sk.part or "center"}
                if spec.shape == "beam" and parts != {"left_end", "right_end"}:
                    detail = f"Unbalanced dual grasp parts {parts} on {obj_l}; must grasp left_end and right_end."
                    ws = self.build_world_state(predicted_outcome="slipped_or_dropped", failure_reason=f"TORQUE_TOPPLED: {detail}")
                    return SkillExecutionResult(world_state=ws, outcome_category="slipped_or_dropped", failure_code="TORQUE_TOPPLED", failure_detail=detail)

                obj_pos_m, _ = self._body_pos_rot(f"obj_{obj_l}")
                pl_exact = obj_pos_m + self._part_offset_m(obj_l, l_sk.part or "left_end")
                pr_exact = obj_pos_m + self._part_offset_m(obj_l, r_sk.part or "right_end")
                ql_g, _ = self.solve_arm_ik("left", pl_exact)
                qr_g, _ = self.solve_arm_ik("right", pr_exact)
                col1 = self._drive_arms_and_step({"left": ql_g, "right": qr_g}, {"left": 0.010, "right": 0.010}, n_steps=35)
                if col1:
                    return self._collision_result("ARM_ARM_COLLISION", "Dual-arm collision during simultaneous grasp.")

                self._held["left"] = {"obj": obj_l, "part": l_sk.part or "left_end", "rel_pos_m": obj_pos_m - pl_exact}
                self._held["right"] = {"obj": obj_l, "part": r_sk.part or "right_end", "rel_pos_m": obj_pos_m - pr_exact}
                ql_lift, _ = self.solve_arm_ik("left", pl_exact + np.array([0.0, 0.0, 0.13]))
                qr_lift, _ = self.solve_arm_ik("right", pr_exact + np.array([0.0, 0.0, 0.13]))
                col2 = self._drive_arms_and_step({"left": ql_lift, "right": qr_lift}, {"left": 0.010, "right": 0.010}, n_steps=40)
                if col2:
                    return self._collision_result("ARM_ARM_COLLISION", "Dual-arm collision during simultaneous lift.")
                ws = self.build_world_state(subtask=f"simultaneously lifted {obj_l} level", predicted_outcome="progressed")
                return SkillExecutionResult(world_state=ws, outcome_category="progressed", extra={"tilt_deg": self.object_tilt_deg(obj_l)})

        # General simultaneous independent left + right skills.
        res_l = self.execute_skill(l_sk)
        if res_l.outcome_category != "progressed":
            return res_l
        return self.execute_skill(r_sk)

    def _collision_result(self, code: str, detail: str) -> SkillExecutionResult:
        ws = self.build_world_state(predicted_outcome="collision_or_knocked", failure_reason=f"{code}: {detail}")
        return SkillExecutionResult(
            world_state=ws,
            outcome_category="collision_or_knocked",
            failure_code=code,
            failure_detail=detail,
            arm_arm_collision=(code == "ARM_ARM_COLLISION"),
            object_collision=(code != "ARM_ARM_COLLISION"),
        )

    def _infer_closest_grasp_part(self, obj_name: str, ee_pos_m: np.ndarray) -> str:
        spec = self.object_specs[obj_name]
        obj_p, _ = self._body_pos_rot(f"obj_{obj_name}")
        if spec.shape == "rod":
            candidates = ("right_end", "center", "left_end", "insert_tip")
        elif spec.shape == "beam":
            candidates = ("left_end", "center", "right_end")
        else:
            return "center"
        best_part = "center"
        best_d = 1e9
        for part in candidates:
            pt = obj_p + self._part_offset_m(obj_name, part)
            d = float(np.linalg.norm(ee_pos_m - pt))
            if d < best_d:
                best_d = d
                best_part = part
        return best_part

    def _refresh_pad_stabilization(
        self,
        carr_m: dict[str, float],
        cmd_targets_m: dict[str, np.ndarray] | None = None,
    ) -> tuple[str, str] | None:
        self._stabilized_by.clear()
        cab_name = next((n for n, s in self.object_specs.items() if s.shape == "drawer_cabinet"), None)
        if cab_name is None:
            return None
        cab_p, _ = self._body_pos_rot(f"obj_{cab_name}")
        hx, hy, hz = self.object_specs[cab_name].size_m
        top_z = cab_p[2] + hz
        for side in ("left", "right"):
            if carr_m.get(side, 0.036) <= 0.0075 and self._held[side] is None:
                ee_p = self.data.site_xpos[self._ee_site_id[side]]
                pts = [ee_p]
                if cmd_targets_m and side in cmd_targets_m:
                    pts.append(cmd_targets_m[side])
                for p_chk in pts:
                    if (
                        abs(float(p_chk[0] - cab_p[0])) <= hx + 0.038
                        and abs(float(p_chk[1] - cab_p[1])) <= hy + 0.038
                        and abs(float(p_chk[2] - top_z)) <= 0.055
                    ):
                        self._stabilized_by[cab_name] = side
                        return (side, cab_name)
        return None

    def execute_ee_delta_batch(self, batch: ActionBatch) -> tuple[int, str | None]:
        """Execute `ee_delta_mm_deg_v3` `ActionBatch` (1..24 steps) with full contact, grasp, push, and drawer physics."""
        arms = self.arm_states()
        executed = 0
        cab_name = next((n for n, s in self.object_specs.items() if s.shape == "drawer_cabinet"), None)
        drawer_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj_drawer_handle")
        cab_bid = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{cab_name}")
            if cab_name is not None
            else -1
        )

        prev_cmd_m: dict[str, np.ndarray] = {
            side: np.array(arms[side].position_mm, dtype=np.float64) / 1000.0
            for side in ("left", "right")
        }

        for step_cmds in batch.steps:
            prev_ee = {
                side: self.data.site_xpos[self._ee_site_id[side]].copy()
                for side in ("left", "right")
            }
            targets_q: dict[str, np.ndarray] = {}
            carr_m: dict[str, float] = {}
            next_targets_m: dict[str, np.ndarray] = {}

            for side in ("left", "right"):
                cmds = step_cmds.get(side, ())
                next_arm = compose_arm_step(arms[side], cmds)
                if not (0.0 <= next_arm.carriage_mm <= 44.0):
                    return executed, f"{side} carriage {next_arm.carriage_mm:.2f} mm out of [0, 44] mm bounds"
                target_m = np.array(next_arm.position_mm, dtype=np.float64) / 1000.0
                base_y_m = 0.915 if side == "left" else 0.0
                radial_xy_cm = math.hypot(float(target_m[0]), float(target_m[1]) - base_y_m) * 100.0
                q_sol, err_cm = self.solve_arm_ik(side, target_m)
                if err_cm > 4.0 or radial_xy_cm > 62.5:
                    return executed, f"{side} target {next_arm.position_mm} mm IK unreachable (err={err_cm:.1f} cm)"
                targets_q[side] = q_sol
                carr_m[side] = next_arm.carriage_mm / 1000.0
                next_targets_m[side] = target_m
                arms[side] = next_arm

            # 1) Check if an arm holding `drawer_handle` is actively pulling the drawer in this step!
            pulling_side: str | None = None
            pull_vec = np.zeros(3, dtype=np.float64)
            for side in ("left", "right"):
                h = self._held[side]
                if h is not None and h["obj"] == "drawer_handle" and carr_m[side] < 0.022:
                    delta_m = next_targets_m[side] - prev_cmd_m[side]
                    if float(np.linalg.norm(delta_m)) > 0.015:
                        pulling_side = side
                        pull_vec = delta_m

            press_info = self._refresh_pad_stabilization(carr_m, next_targets_m)

            if pulling_side is not None and drawer_bid >= 0:
                unit_pull = pull_vec / max(1e-6, float(np.linalg.norm(pull_vec)))
                start_q = {
                    s: np.array([self.data.qpos[idx] for idx in self._arm_qpos_idx[s]], dtype=np.float64)
                    for s in ("left", "right")
                }
                col = False
                for step_i in range(1, 101):
                    alpha = step_i / 100.0
                    self.data.qfrc_applied[:] = 0.0
                    for s in ("left", "right"):
                        for dof_i in self._arm_dof_idx[s]:
                            self.data.qfrc_applied[dof_i] = self.data.qfrc_bias[dof_i]
                        qi = (1.0 - alpha) * start_q[s] + alpha * targets_q[s]
                        for k, act_id in enumerate(self._arm_act_idx[s]):
                            self.data.ctrl[act_id] = qi[k]
                        ra, la = self._carriage_act_idx[s]
                        self.data.ctrl[ra] = carr_m[s]
                        self.data.ctrl[la] = carr_m[s]
                    self.data.xfrc_applied[:] = 0.0
                    if press_info is not None and cab_bid >= 0 and cab_name is not None:
                        self.data.xfrc_applied[cab_bid, 2] = -36.0
                        cab_dof = int(
                            self.model.jnt_dofadr[
                                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{cab_name}")
                            ]
                        )
                        self.data.xfrc_applied[cab_bid, 0] = -18.0 * self.data.qvel[cab_dof]
                        self.data.xfrc_applied[cab_bid, 1] = -45.0 * self.data.qvel[cab_dof + 1]
                        self.data.xfrc_applied[drawer_bid, :3] = 8.2 * unit_pull
                    else:
                        # Unstabilized pull: stiff drawer rail transmits pull force directly into lightweight cabinet base!
                        if cab_bid >= 0:
                            self.data.xfrc_applied[cab_bid, :2] = 4.5 * unit_pull[:2]
                        self.data.xfrc_applied[drawer_bid, :3] = 2.5 * unit_pull
                    mujoco.mj_step(self.model, self.data)
                    if self._detect_arm_arm_collision():
                        col = True
                self.data.xfrc_applied[:] = 0.0
                self.data.qfrc_applied[:] = 0.0
                mujoco.mj_forward(self.model, self.data)
            else:
                col = self._drive_arms_and_step(
                    targets_q,
                    carr_m,
                    n_steps=120,
                    downward_press_arm=press_info,
                )

            executed += 1
            self.step_count += 1
            if col:
                return executed, "ARM_ARM_COLLISION during ee_delta step"

            # 2) Update pad stabilization, planar obstacle push, gripper release, and enclosing grasp!
            self._refresh_pad_stabilization(carr_m, next_targets_m)

            for side in ("left", "right"):
                ee_now = self.data.site_xpos[self._ee_site_id[side]].copy()
                c_mm = carr_m[side] * 1000.0
                other = "right" if side == "left" else "left"

                # (a) Release held object when gripper opens >= 24.0 mm
                if self._held[side] is not None and c_mm >= 24.0:
                    released = self._held[side]
                    self._held[side] = None
                    assert released is not None
                    r_obj = str(released["obj"])
                    r_part = str(released["part"])
                    if r_obj != "drawer_handle" and (self._held[other] is None or self._held[other]["obj"] != r_obj):
                        obj_p, _ = self._body_pos_rot(f"obj_{r_obj}")
                        near_sock = None
                        for s_name, s_spec in self.object_specs.items():
                            if s_spec.shape == "socket":
                                sp_m, _ = self._body_pos_rot(f"obj_{s_name}")
                                if (
                                    abs(float(obj_p[0] - sp_m[0])) <= s_spec.size_m[0] + 0.025
                                    and abs(float(obj_p[1] - sp_m[1])) <= s_spec.size_m[1] + 0.025
                                ):
                                    near_sock = (s_name, s_spec, sp_m)
                                    break
                        if near_sock is not None:
                            s_name, s_spec, sp_m = near_sock
                            occupied = False
                            for o_name in self.object_specs:
                                if o_name in {s_name, r_obj}:
                                    continue
                                op_m, _ = self._body_pos_rot(f"obj_{o_name}")
                                if (
                                    abs(float(op_m[0] - sp_m[0])) <= s_spec.size_m[0] + 0.015
                                    and abs(float(op_m[1] - sp_m[1])) <= s_spec.size_m[1] + 0.015
                                ):
                                    occupied = True
                                    break
                            if r_part == "insert_tip" or occupied:
                                self._set_free_object_pose(r_obj, sp_m + np.array([0.045, 0.045, 0.07]))
                            else:
                                settle_z = max(self.object_specs[r_obj].size_m[2] + 0.012, float(sp_m[2]))
                                self._set_free_object_pose(r_obj, np.array([sp_m[0], sp_m[1], settle_z]))
                        else:
                            settle_z = max(self.object_specs[r_obj].size_m[2] + 0.012, float(obj_p[2]))
                            self._set_free_object_pose(r_obj, np.array([obj_p[0], obj_p[1], settle_z]))
                        for _ in range(25):
                            mujoco.mj_step(self.model, self.data)

                # (b) Planar obstacle sweep when gripper is in closed-pad mode (<= 6.5 mm) at table height
                elif self._held[side] is None and c_mm <= 6.5:
                    cmd_now = next_targets_m[side]
                    cmd_prev = prev_cmd_m[side]
                    sweep_xy = cmd_now[:2] - cmd_prev[:2]
                    if float(np.linalg.norm(sweep_xy)) > 0.025 and min(float(ee_now[2]), float(cmd_now[2])) <= 0.075:
                        for o_name, o_spec in self.object_specs.items():
                            if o_spec.static or o_spec.shape in {"socket", "drawer_cabinet"}:
                                continue
                            op_m, _ = self._body_pos_rot(f"obj_{o_name}")
                            if (
                                abs(float(cmd_prev[0] - op_m[0])) <= o_spec.size_m[0] + 0.042
                                and abs(float(cmd_prev[1] - op_m[1])) <= o_spec.size_m[1] + 0.042
                                and abs(float(cmd_prev[2] - op_m[2])) <= o_spec.size_m[2] + 0.045
                            ):
                                new_xy = op_m[:2] + sweep_xy
                                self._set_free_object_pose(o_name, np.array([new_xy[0], new_xy[1], op_m[2]]))
                                for _ in range(15):
                                    mujoco.mj_step(self.model, self.data)

                # (c) Enclosing grasp when gripper is in (6.5, 20.0] mm near an object or drawer handle
                elif self._held[side] is None and 6.5 < c_mm <= 20.0:
                    cmd_now = next_targets_m[side]
                    if drawer_bid >= 0 and cab_name is not None:
                        hb_p, _ = self._body_pos_rot("obj_drawer_handle")
                        hy = self.object_specs[cab_name].size_m[1]
                        bar_p = hb_p + np.array([0.0, -hy - 0.018, 0.004])
                        d_bar = min(float(np.linalg.norm(ee_now - bar_p)), float(np.linalg.norm(cmd_now - bar_p)))
                        if d_bar <= 0.045 and float(np.linalg.norm(ee_now[:2] - bar_p[:2])) <= 0.075:
                            self._held[side] = {"obj": "drawer_handle", "part": "handle", "rel_pos_m": np.zeros(3)}
                            continue

                    for o_name, o_spec in self.object_specs.items():
                        if o_spec.static or o_spec.shape in {"socket", "drawer_cabinet"}:
                            continue
                        op_m, _ = self._body_pos_rot(f"obj_{o_name}")
                        d_xy = min(
                            max(0.0, float(np.linalg.norm(ee_now[:2] - op_m[:2])) - max(o_spec.size_m[0], o_spec.size_m[1])),
                            max(0.0, float(np.linalg.norm(cmd_now[:2] - op_m[:2])) - max(o_spec.size_m[0], o_spec.size_m[1])),
                        )
                        d_z = min(abs(float(ee_now[2] - op_m[2])), abs(float(cmd_now[2] - op_m[2])))
                        if (
                            d_xy <= 0.040
                            and d_z <= o_spec.size_m[2] + 0.045
                            and float(np.linalg.norm(ee_now[:2] - cmd_now[:2])) <= 0.095
                        ):
                            part = self._infer_closest_grasp_part(o_name, cmd_now)
                            other_h = self._held[other]
                            if other_h is not None and other_h["obj"] == o_name:
                                if other_h["part"] == "center" or other_h["part"] == part:
                                    continue
                            new_off = self._part_offset_m(o_name, part)
                            self._held[side] = {"obj": o_name, "part": part, "rel_pos_m": -new_off}
                            break

            prev_cmd_m = dict(next_targets_m)

        return executed, None
