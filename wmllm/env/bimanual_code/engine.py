"""Headless Trossen dual-arm MuJoCo 3.3.7 rigid/articulated physics engine.

Runs inside the isolated `$WM_RUNTIME/envs/fineart-mujoco-py310` runtime (`MUJOCO_GL=osmesa`
for sparse CPU-only offscreen rendering; 0 rendering during intermediate physics rollouts).
Loads the exact kinematic tree, joint limits, symmetric [0, 44] mm grippers, and 4-camera
extrinsics from FineART's `trossen_dual_arm_SA.urdf`.
"""

from __future__ import annotations

import base64
import copy
import ctypes
import ctypes.util
import functools
import io
import math
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

for _thr_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LP_NUM_THREADS",
):
    os.environ.setdefault(_thr_var, "1")
os.environ.setdefault("MUJOCO_GL", "osmesa")


def _bootstrap_bundled_osmesa() -> None:
    """Preload persistent `$MUJOCO_VENV/native` OSMesa/GL libraries when system `/usr/lib` lacks them."""
    if os.environ.get("MUJOCO_GL", "osmesa").lower() != "osmesa":
        return
    if ctypes.util.find_library("OSMesa") and ctypes.util.find_library("GL"):
        return
    candidates = [
        Path(sys.prefix) / "native" / "usr" / "lib" / "x86_64-linux-gnu",
        (
            Path(os.environ.get("WM_RUNTIME") or (Path(__file__).resolve().parents[5] / "wm_runtime"))
            / "envs"
            / "fineart-mujoco-py310"
            / "native"
            / "usr"
            / "lib"
            / "x86_64-linux-gnu"
        ),
    ]
    native_dir = next((d for d in candidates if (d / "libOSMesa.so.8").is_file()), None)
    if native_dir is None:
        return
    preload_order = (
        "libglvnd.so.0",
        "libGLdispatch.so.0",
        "libGLX.so.0",
        "libOpenGL.so.0",
        "libGL.so.1",
        "libdrm.so.2",
        "libglapi.so.0",
        "libicudata.so.70",
        "libicuuc.so.70",
        "libxml2.so.2",
        "libLLVM-15.so.1",
        "libOSMesa.so.8",
    )
    for so_name in preload_order:
        so_path = native_dir / so_name
        if so_path.is_file():
            ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
    orig_find = ctypes.util.find_library

    def _patched_find_library(name: str) -> str | None:
        found = orig_find(name)
        if found:
            return found
        alias = {"OSMesa": "libOSMesa.so.8", "GL": "libGL.so.1"}.get(name)
        if alias and (native_dir / alias).is_file():
            return str(native_dir / alias)
        return None

    ctypes.util.find_library = _patched_find_library  # type: ignore[assignment]


_bootstrap_bundled_osmesa()

import mujoco
import numpy as np
from PIL import Image

from wmllm.api.causal import BimanualSkill
from wmllm.api.protocol import compose_arm_step
from wmllm.api.types import (
    ActionBatch,
    ArmState,
    CameraFrame,
    ObjectAnchor,
    Observation,
    WorldState,
    workspace_zone_from_pos_cm,
)

CAMERA_ORDER: tuple[str, ...] = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
RELEASE_MM = 24.0
CAMERA_FOVY_DEG: dict[str, str] = {
    "cam_high": "57.99",
    "cam_low": "57.90",
    "cam_left_wrist": "57.88",
    "cam_right_wrist": "57.94",
}
DEFAULT_HOME_Q: tuple[float, ...] = (0.0, 0.82, 1.15, 0.45, 0.0, 0.0)
DEFAULT_HOME_Q_LEFT: tuple[float, ...] = (0.26, 0.62, 0.88, -0.48, 0.0, 0.0)
DEFAULT_HOME_Q_RIGHT: tuple[float, ...] = (-0.26, 0.62, 0.88, -0.48, 0.0, 0.0)
DEFAULT_HOME_Q_BY_SIDE: dict[str, tuple[float, ...]] = {
    "left": DEFAULT_HOME_Q_LEFT,
    "right": DEFAULT_HOME_Q_RIGHT,
}
DEFAULT_CARRIAGE_M: float = 0.036  # 36 mm open


@functools.lru_cache(maxsize=64)
def _compile_cached_mjmodel(xml: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(xml)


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


def _quat_xyzw_to_rotmat(quat_xyzw: tuple[float, float, float, float] | np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = (
        float(quat_xyzw[0]),
        float(quat_xyzw[1]),
        float(quat_xyzw[2]),
        float(quat_xyzw[3]),
    )
    q_wxyz = np.array([qw, qx, qy, qz], dtype=np.float64)
    nrm = float(np.linalg.norm(q_wxyz))
    if nrm > 1e-9:
        q_wxyz /= nrm
    else:
        q_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, q_wxyz)
    return mat.reshape(3, 3)


def _so3_world_error(R_cur: np.ndarray, R_tgt: np.ndarray) -> tuple[np.ndarray, float]:
    """Return world-frame rotation error vector `Log(R_tgt @ R_cur.T)` (rad) and geodesic angle (rad)."""
    R_err = R_tgt @ R_cur.T
    cos_theta = float(np.clip((float(np.trace(R_err)) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta < 1e-9:
        return np.zeros(3, dtype=np.float64), 0.0
    sin_theta = math.sin(theta)
    axis_vec = np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ],
        dtype=np.float64,
    )
    # Near theta = 0 (cos_theta >= 0), theta / (2 * sin(theta)) -> 0.5 smoothly and preserves sign!
    if cos_theta >= 0.0 or abs(sin_theta) >= 1e-4:
        scale = 0.5 if theta < 1e-4 else (theta / (2.0 * sin_theta))
        return scale * axis_vec, theta
    # Near theta = pi (cos_theta < 0 and sin_theta ~ 0): extract axis from (R + I) / 2
    diag = np.maximum(0.0, (np.diag(R_err) + 1.0) * 0.5)
    k = int(np.argmax(diag))
    u = np.zeros(3, dtype=np.float64)
    u[k] = math.sqrt(float(diag[k]))
    if u[k] > 1e-7:
        for j in range(3):
            if j != k:
                u[j] = float(R_err[k, j] + R_err[j, k]) / (4.0 * u[k])
    if float(np.dot(u, axis_vec)) < 0.0:
        u = -u
    nrm = float(np.linalg.norm(u))
    if nrm > 1e-7:
        u /= nrm
    return theta * u, theta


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
    wall_thickness_m: float = 0.016
    floor_thickness_m: float = 0.008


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
    table_z_m: float = 0.0,
    station_gripper: bool = False,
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
    opt = ET.SubElement(
        mj,
        "option",
        {
            "timestep": "0.002",
            "integrator": "implicitfast",
            "gravity": "0 0 -9.81",
            "cone": "elliptic",
            "impratio": "5",
        },
    )
    ET.SubElement(opt, "flag", {"warmstart": "enable"})
    ET.SubElement(mj, "statistic", {"extent": "1.0", "center": "0.15 0.45 0.20"})
    vis = ET.SubElement(mj, "visual")
    ET.SubElement(vis, "global", {"offwidth": "640", "offheight": "360"})
    ET.SubElement(vis, "map", {"znear": "0.005", "zfar": "10.0"})
    ET.SubElement(
        vis,
        "headlight",
        {"ambient": "0.24 0.24 0.25", "diffuse": "0.28 0.28 0.28", "specular": "0.08 0.08 0.08"},
    )

    asset = ET.SubElement(mj, "asset")
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "lab_sky",
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.22 0.25 0.29",
            "rgb2": "0.13 0.15 0.18",
            "width": "128",
            "height": "128",
        },
    )

    default = ET.SubElement(mj, "default")
    arm_def = ET.SubElement(default, "default", {"class": "trossen_arm"})
    ET.SubElement(arm_def, "joint", {"damping": "3.5", "armature": "0.02"})
    ET.SubElement(arm_def, "geom", {"rgba": "0.18 0.19 0.22 1", "friction": "0.8 0.01 0.001", "condim": "4"})

    wb = ET.SubElement(mj, "worldbody")
    ET.SubElement(
        wb,
        "light",
        {
            "pos": "0.12 0.46 1.45",
            "dir": "0 0 -1",
            "diffuse": "0.48 0.48 0.47",
            "specular": "0.10 0.10 0.10",
            "castshadow": "true",
        },
    )
    ET.SubElement(
        wb,
        "light",
        {
            "pos": "-0.38 0.46 1.05",
            "dir": "0.38 0 -0.92",
            "diffuse": "0.20 0.21 0.23",
            "specular": "0.04 0.04 0.04",
            "castshadow": "false",
        },
    )

    # Non-colliding matte lab floor and backdrop walls so camera background is realistic (zero pure-black void).
    ET.SubElement(
        wb,
        "geom",
        {
            "name": "lab_floor",
            "type": "box",
            "pos": f"0.20 0.4575 {table_z_m - 0.76:.4f}",
            "size": "2.40 2.40 0.02",
            "rgba": "0.18 0.20 0.23 1",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    ET.SubElement(
        wb,
        "geom",
        {
            "name": "lab_front_wall",
            "type": "box",
            "pos": f"1.55 0.4575 {table_z_m + 0.35:.4f}",
            "size": "0.02 2.40 1.25",
            "rgba": "0.21 0.23 0.26 1",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    for w_side, wy in (("left", 1.85), ("right", -0.94)):
        ET.SubElement(
            wb,
            "geom",
            {
                "name": f"lab_{w_side}_wall",
                "type": "box",
                "pos": f"0.20 {wy:.4f} {table_z_m + 0.35:.4f}",
                "size": "2.00 0.02 1.25",
                "rgba": "0.19 0.21 0.24 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )

    # Table surface at Z = `table_z_m` (default 0.0 m) spanning X in [-0.38, +0.42] m, Y in [-0.12, +1.04] m.
    ET.SubElement(
        wb,
        "geom",
        {
            "name": "table_top",
            "type": "box",
            "pos": f"0.02 0.4575 {table_z_m - 0.025:.4f}",
            "size": "0.40 0.58 0.025",
            "rgba": _fmt_vec(table_rgba),
            "friction": "0.55 0.01 0.002",
            "condim": "4",
        },
    )
    # Non-colliding dark anodized T-slot frame rails bordering the tabletop (matching real FineART rig framing).
    for r_name, r_pos, r_size in (
        ("table_rail_front", f"0.432 0.4575 {table_z_m - 0.018:.4f}", "0.012 0.592 0.019"),
        ("table_rail_back", f"-0.392 0.4575 {table_z_m - 0.018:.4f}", "0.012 0.592 0.019"),
        ("table_rail_left", f"0.02 1.0495 {table_z_m - 0.018:.4f}", "0.400 0.012 0.019"),
        ("table_rail_right", f"0.02 -0.1345 {table_z_m - 0.018:.4f}", "0.400 0.012 0.019"),
    ):
        ET.SubElement(
            wb,
            "geom",
            {
                "name": r_name,
                "type": "box",
                "pos": r_pos,
                "size": r_size,
                "rgba": "0.22 0.24 0.27 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )
    # Subtle center transfer zone visual marker (non-colliding).
    ET.SubElement(
        wb,
        "geom",
        {
            "name": "transfer_zone_marker",
            "type": "box",
            "pos": f"0.05 0.4575 {table_z_m + 0.0004:.4f}",
            "size": "0.16 0.068 0.0003",
            "rgba": "0.52 0.62 0.68 0.25",
            "contype": "0",
            "conaffinity": "0",
        },
    )

    # Fixed world cameras from URDF (`cam_high`, `cam_low`) with exact calibrated vertical FoV.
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
                "fovy": CAMERA_FOVY_DEG[cam_name],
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

        # link_6 attachments: non-rendered EE site, wrist D405 camera, and symmetric parallel-jaw carriages.
        ee_j = _find_joint(f"{prefix}/ee_gripper_link")
        ee_xyz = _parse_xyz(ee_j.find("origin").attrib.get("xyz"))  # type: ignore[union-attr]
        ET.SubElement(
            parent_el,
            "site",
            {"name": f"{side}_ee_site", "pos": _fmt_vec(ee_xyz), "size": "0.004", "group": "3", "rgba": "0 0 0 0"},
        )

        p_wcam, r_wcam = _chain_fixed_transform(f"{prefix}/link_6", f"{prefix}/camera_color_optical_frame")
        q_wcam = _optical_to_mujoco_cam_quat_wxyz(r_wcam)
        wcam_name = f"cam_{side}_wrist"
        ET.SubElement(
            parent_el,
            "camera",
            {
                "name": wcam_name,
                "pos": _fmt_vec(tuple(p_wcam)),
                "quat": _fmt_vec(q_cam := q_wcam),
                "fovy": CAMERA_FOVY_DEG[wcam_name],
            },
        )
        ET.SubElement(
            parent_el,
            "geom",
            {"name": f"{side}_wrist_cam_box", "type": "box", "pos": "0.045 0 0.052", "size": "0.015 0.022 0.018", "rgba": "0.28 0.30 0.34 1"},
        )

        # Gripper bridge & two URDF-slimmed prismatic finger carriages [0.0, 0.044] m.
        ET.SubElement(
            parent_el,
            "geom",
            {"name": f"{side}_gripper_bar", "type": "box", "pos": "0.095 0 0", "size": "0.010 0.032 0.013", "rgba": "0.24 0.25 0.28 1"},
        )
        for jaw, y_base, axis_y in (("right", -0.0015, -1.0), ("left", 0.0015, 1.0)):
            c_name = f"{side}_carriage_{jaw}"
            c_body = ET.SubElement(parent_el, "body", {"name": c_name, "pos": f"0.0865 {y_base:.4f} 0"})
            ET.SubElement(c_body, "inertial", {"pos": "0.04 0 0", "mass": "0.05", "diaginertia": "0.0001 0.0001 0.0001"})
            cj_name = f"{side}_{jaw}_carriage_joint"
            ET.SubElement(
                c_body,
                "joint",
                {"name": cj_name, "type": "slide", "axis": f"0 {axis_y:.1f} 0", "range": "0.0 0.044", "damping": "3.0"},
            )
            # High-friction rubber fingertip pad aligned with Trossen finger tip width.
            ET.SubElement(
                c_body,
                "geom",
                {
                    "name": f"{side}_finger_{jaw}",
                    "type": "box",
                    "pos": "0.056 0 0",
                    "size": "0.026 0.0028 0.012",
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
                {"name": f"{side}_{jaw}_carriage_act", "joint": cj_name, "kp": "360", "kv": "16", "ctrlrange": "0.0 0.044"},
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
            wall = obj.wall_thickness_m / 2
            floor = obj.floor_thickness_m / 2
            ET.SubElement(
                o_body,
                "geom",
                {
                    "name": f"geom_{obj.name}_floor",
                    "type": "box",
                    "pos": f"0 0 {-hz + floor:.4f}",
                    "size": f"{hx:.4f} {hy:.4f} {floor:.4f}",
                    "rgba": c_str,
                    "friction": f_str,
                    "solimp": "0.95 0.99 0.001",
                    "solref": "0.006 1",
                    "condim": "4",
                },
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
                    {
                        "name": f"geom_{obj.name}_w{w_idx}",
                        "type": "box",
                        "pos": f"{wx:.4f} {wy:.4f} 0",
                        "size": f"{sx:.4f} {sy:.4f} {hz:.4f}",
                        "rgba": c_str,
                        "friction": f_str,
                        "solimp": "0.95 0.99 0.001",
                        "solref": "0.006 1",
                        "condim": "4",
                    },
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
            # Protruding U-pull handle bar on -Y side (slimmed along X jaw-squeeze axis so opposing pads clamp cleanly at ~12 mm).
            ET.SubElement(
                drawer_b,
                "geom",
                {
                    "name": "geom_drawer_handle_bar",
                    "type": "box",
                    "pos": f"0 {-hy - 0.028:.4f} 0.004",
                    "size": "0.011 0.014 0.014",
                    "rgba": "0.95 0.48 0.14 1",
                    "mass": "0.03",
                    "friction": "1.5 0.05 0.01",
                },
            )
            ET.SubElement(contacts, "exclude", {"body1": f"obj_{obj.name}", "body2": "obj_drawer_handle"})

    if station_gripper:
        from .stationary_ai import apply_gripper_geometry

        apply_gripper_geometry(mj, urdf_path)
    return ET.tostring(mj, encoding="unicode")


class HeadlessTrossenEngine:
    """Sub-millisecond headless MuJoCo causal dynamics engine with optional sparse camera rendering.

    Physics profile `assisted_v1`: combines exact Trossen URDF kinematics, 6-DoF SE(3) Jacobian IK,
    2 ms Newton contact dynamics, and narrowphase bilateral jaw-clamp acquisition with local-SE(3)
    post-grasp payload transport (plus explicit torque-topple, dual-arm stretch-slip, and obstacle checks).
    """

    def __init__(
        self,
        objects: list[SceneObjectSpec],
        *,
        urdf_path: Path | None = None,
        table_rgba: tuple[float, float, float, float] = (0.86, 0.84, 0.80, 1.0),
        table_z_m: float = 0.0,
        render_width: int = 640,
        render_height: int = 360,
        controller_mode: str = "pose_6dof",
        physics_profile: str = "assisted_v1",
        free_objects: tuple[SceneObjectSpec, ...] = (),
    ) -> None:
        if controller_mode not in {"pose_6dof", "xyz_nullspace"}:
            raise ValueError(f"Unsupported controller_mode {controller_mode!r}; expected 'pose_6dof' or 'xyz_nullspace'")
        self.controller_mode = controller_mode
        self.physics_profile = physics_profile
        self.urdf_path = urdf_path or discover_trossen_urdf()
        self.object_specs = {o.name: o for o in objects}
        self.table_z_m = float(table_z_m)
        self.xml = build_trossen_scene_mjcf(
            self.urdf_path,
            objects,
            table_rgba=table_rgba,
            table_z_m=self.table_z_m,
            station_gripper=self.physics_profile == "assisted_v3",
        )
        try:
            self.model = copy.copy(_compile_cached_mjmodel(self.xml))
        except Exception:  # noqa: BLE001 - retry without a cached native model
            self.model = mujoco.MjModel.from_xml_string(self.xml)
        if self.physics_profile in ("assisted_v2", "assisted_v3"):
            # The procedural handover marker is not present in the recorded workcell.
            self.model.geom("transfer_zone_marker").rgba[3] = 0
        self.data = mujoco.MjData(self.model)
        self._table_id = self.model.geom("table_top").id
        self._step_finger_depth_m = 0.0
        self.render_width = render_width
        self.render_height = render_height
        self._renderer: mujoco.Renderer | None = None

        self._arm_qpos_idx: dict[str, list[int]] = {}
        self._arm_dof_idx: dict[str, list[int]] = {}
        self._arm_act_idx: dict[str, list[int]] = {}
        self._carriage_qpos_idx: dict[str, tuple[int, int]] = {}
        self._carriage_dof_idx: dict[str, tuple[int, int]] = {}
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
            self._carriage_dof_idx[side] = (int(self.model.jnt_dofadr[rj]), int(self.model.jnt_dofadr[lj]))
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

        self._obj_body_to_name: dict[int, str] = {}
        for o_name in self.object_specs:
            obid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{o_name}")
            if obid >= 0:
                self._obj_body_to_name[int(obid)] = o_name
        dh_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj_drawer_handle")
        if dh_bid >= 0:
            self._obj_body_to_name[int(dh_bid)] = "drawer_handle"

        self._finger_geom_to_side_jaw: dict[int, tuple[str, str]] = {}
        self._finger_geom_ids: dict[str, tuple[int, int]] = {}
        for side in ("left", "right"):
            gid_l = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_finger_left"))
            gid_r = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_finger_right"))
            self._finger_geom_ids[side] = (gid_l, gid_r)
            if gid_l >= 0:
                self._finger_geom_to_side_jaw[gid_l] = (side, "left")
            if gid_r >= 0:
                self._finger_geom_to_side_jaw[gid_r] = (side, "right")
            if self.physics_profile == "assisted_v3":
                for jaw in ("left", "right"):
                    for pad in ("upper", "lower"):
                        gid = self.model.geom(f"follower_{side}_gripper_{jaw}_pad_{pad}").id
                        self._finger_geom_to_side_jaw[gid] = (side, jaw)

        self._step_arm_obj_contacts: dict[str, set[str]] = {"left": set(), "right": set()}
        self._step_jaw_contacts: dict[str, dict[str, set[str]]] = {"left": {}, "right": {}}

        # Grasp attachment state: side -> {"obj", "part", "rel_pos_m", "local_pos_m", "local_rot_mat", "quat_wxyz"}
        self._held: dict[str, dict[str, Any] | None] = {"left": None, "right": None}
        self._stabilized_by: dict[str, str] = {}
        self._track_orientation: bool = self.controller_mode == "pose_6dof"
        self._cabinet_anchor_xy_m: dict[str, tuple[float, float]] = {}
        self._initial_arm_pos_cm: dict[str, tuple[float, float, float]] = {}
        self._home_rot_mat: dict[str, np.ndarray] = {}
        self._commanded_arms: dict[str, ArmState] = {}
        self.step_count = 0
        self.reset_home(free_objects=free_objects)

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:  # noqa: BLE001, S110 - best-effort native renderer teardown
                pass
            self._renderer = None

    def _capture_arm_reference(self) -> None:
        for side in ("left", "right"):
            sid = self._ee_site_id[side]
            pos_m = self.data.site_xpos[sid]
            self._initial_arm_pos_cm[side] = (
                float(pos_m[0] * 100.0),
                float(pos_m[1] * 100.0),
                float(pos_m[2] * 100.0),
            )
            self._home_rot_mat[side] = self.data.site_xmat[sid].reshape(3, 3).copy()
        self._commanded_arms = self.arm_states()

    def initial_arm_positions_cm(self) -> dict[str, tuple[float, float, float]]:
        return dict(self._initial_arm_pos_cm)

    def cabinet_anchor_xy_m(self, name: str) -> tuple[float, float] | None:
        return self._cabinet_anchor_xy_m.get(name)

    def reset_home(self, *, free_objects: tuple[SceneObjectSpec, ...] = ()) -> None:
        mujoco.mj_resetData(self.model, self.data)
        # Apply the new observation before the same gravity settling pass as a cold reset.
        for obj in free_objects:
            half = obj.yaw_rad / 2
            self.data.joint(f"free_{obj.name}").qpos[:] = (*obj.pos_m, math.cos(half), 0, 0, math.sin(half))
            self.object_specs[obj.name] = obj
        for side in ("left", "right"):
            home_q = DEFAULT_HOME_Q_BY_SIDE[side]
            for idx, val in enumerate(home_q):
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
        self._step_arm_obj_contacts = {"left": set(), "right": set()}
        self._step_jaw_contacts = {"left": {}, "right": {}}
        self._invalid_socket_releases: set[tuple[str, str]] = set()
        self._stretch_dropped_objects: set[str] = set()
        self._last_batch_step_ticks: list[int] = []
        self._track_orientation = self.controller_mode == "pose_6dof"
        self._set_servo_profile(high_precision=self._track_orientation)
        self.step_count = 0
        mujoco.mj_forward(self.model, self.data)
        # Settle objects under gravity for 25 physics steps.
        for _ in range(25):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._cabinet_anchor_xy_m = {}
        for o_name, o_spec in self.object_specs.items():
            if o_spec.shape == "drawer_cabinet":
                p_m, _ = self._body_pos_rot(f"obj_{o_name}")
                self._cabinet_anchor_xy_m[o_name] = (float(p_m[0]), float(p_m[1]))
        self._capture_arm_reference()

    def set_joint_state_14d(self, q14: list[float] | tuple[float, ...] | np.ndarray) -> None:
        """Initialize dual-arm joints & mirrored grippers from a FineART 14-D `observation.state` vector."""
        if len(q14) != 14:
            raise ValueError(f"Expected 14-D FineART state vector, got length {len(q14)}")
        for side, offset in (("left", 0), ("right", 7)):
            for idx in range(6):
                val = float(q14[offset + idx])
                q_adr = self._arm_qpos_idx[side][idx]
                d_adr = self._arm_dof_idx[side][idx]
                self.data.qpos[q_adr] = val
                self.data.qvel[d_adr] = 0.0
                self.data.ctrl[self._arm_act_idx[side][idx]] = val
            carr_m = float(np.clip(float(q14[offset + 6]), 0.0, 0.044))
            rq, lq = self._carriage_qpos_idx[side]
            ra, la = self._carriage_act_idx[side]
            self.data.qpos[rq] = carr_m
            self.data.qpos[lq] = carr_m
            self.data.ctrl[ra] = carr_m
            self.data.ctrl[la] = carr_m
        self.controller_mode = "pose_6dof"
        self._track_orientation = True
        self._set_servo_profile(high_precision=True)
        mujoco.mj_forward(self.model, self.data)
        self._capture_arm_reference()

    def set_arm_states(
        self,
        arms: dict[str, ArmState | dict[str, Any]],
        *,
        track_orientation: bool = True,
    ) -> dict[str, dict[str, float]]:
        """Synchronize engine joint/carriage states to real-robot `ArmState`s via `qpos` or 6-DoF SE(3) IK."""
        residuals: dict[str, dict[str, float]] = {}
        for side in ("left", "right"):
            if side not in arms:
                continue
            raw = arms[side]
            st = raw if isinstance(raw, ArmState) else ArmState.from_dict(raw)
            if st.qpos is not None and len(st.qpos) >= 6:
                q_sol = np.array([float(v) for v in st.qpos[:6]], dtype=np.float64)
            else:
                target_m = np.array(st.position_mm, dtype=np.float64) / 1000.0
                q_sol, _, _ = self.solve_arm_pose_ik(side, target_m, st.quaternion_xyzw)
            for idx in range(6):
                q_adr = self._arm_qpos_idx[side][idx]
                d_adr = self._arm_dof_idx[side][idx]
                self.data.qpos[q_adr] = float(q_sol[idx])
                self.data.qvel[d_adr] = 0.0
                self.data.ctrl[self._arm_act_idx[side][idx]] = float(q_sol[idx])
            carr_m = float(np.clip(st.carriage_mm / 1000.0, 0.0, 0.044))
            rq, lq = self._carriage_qpos_idx[side]
            ra, la = self._carriage_act_idx[side]
            self.data.qpos[rq] = carr_m
            self.data.qpos[lq] = carr_m
            self.data.ctrl[ra] = carr_m
            self.data.ctrl[la] = carr_m

        self.controller_mode = "pose_6dof" if track_orientation else "xyz_nullspace"
        self._track_orientation = track_orientation
        self._set_servo_profile(high_precision=track_orientation)
        mujoco.mj_forward(self.model, self.data)
        self._capture_arm_reference()
        actual = self.arm_states()
        for side in ("left", "right"):
            if side not in arms:
                continue
            raw = arms[side]
            st = raw if isinstance(raw, ArmState) else ArmState.from_dict(raw)
            pos_err_mm = float(
                np.linalg.norm(np.array(actual[side].position_mm) - np.array(st.position_mm))
            )
            _, rot_rad = _so3_world_error(
                _quat_xyzw_to_rotmat(actual[side].quaternion_xyzw),
                _quat_xyzw_to_rotmat(st.quaternion_xyzw),
            )
            grip_err_mm = abs(actual[side].carriage_mm - round(float(np.clip(st.carriage_mm, 0.0, 44.0)), 2))
            residuals[side] = {
                "pos_err_mm": round(pos_err_mm, 4),
                "rot_err_deg": round(math.degrees(rot_rad), 4),
                "grip_err_mm": round(grip_err_mm, 4),
            }
        return residuals

    def _attach_object(self, side: str, obj_name: str, part: str) -> None:
        """Record gripper-local SE(3) transform at grasp acquisition (or re-anchor on dual->single transition)."""
        if obj_name == "drawer_handle":
            self._held[side] = {
                "obj": "drawer_handle",
                "part": part,
                "rel_pos_m": np.zeros(3, dtype=np.float64),
                "local_pos_m": np.zeros(3, dtype=np.float64),
                "local_rot_mat": np.eye(3, dtype=np.float64),
                "quat_wxyz": None,
            }
            return
        sid = self._ee_site_id[side]
        ee_p = self.data.site_xpos[sid].copy()
        R_ee = self.data.site_xmat[sid].reshape(3, 3).copy()
        op_m, R_obj = self._body_pos_rot(f"obj_{obj_name}")
        rel_world = op_m - ee_p
        self._held[side] = {
            "obj": obj_name,
            "part": part,
            "rel_pos_m": rel_world,
            "local_pos_m": R_ee.T @ rel_world,
            "local_rot_mat": R_ee.T @ R_obj,
            "quat_wxyz": self._get_free_object_quat(obj_name),
        }

    def snapshot(self) -> dict[str, Any]:
        def _copy_held_entry(v: dict[str, Any] | None) -> dict[str, Any] | None:
            if v is None:
                return None
            out = dict(v)
            for arr_k in ("rel_pos_m", "local_pos_m", "local_rot_mat", "quat_wxyz"):
                if out.get(arr_k) is not None:
                    out[arr_k] = np.array(out[arr_k], dtype=np.float64).copy()
            return out

        return {
            "time": float(self.data.time),
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "qacc_warmstart": self.data.qacc_warmstart.copy(),
            "act": self.data.act.copy() if self.model.na > 0 else np.empty(0, dtype=np.float64),
            "ctrl": self.data.ctrl.copy(),
            "held": {k: _copy_held_entry(v) for k, v in self._held.items()},
            "stabilized_by": dict(self._stabilized_by),
            "invalid_socket_releases": sorted(self._invalid_socket_releases),
            "stretch_dropped_objects": sorted(self._stretch_dropped_objects),
            "controller_mode": self.controller_mode,
            "physics_profile": self.physics_profile,
            "track_orientation": self._track_orientation,
            "cabinet_anchor_xy_m": dict(self._cabinet_anchor_xy_m),
            "initial_arm_pos_cm": dict(self._initial_arm_pos_cm),
            "home_rot_mat": {k: v.copy() for k, v in self._home_rot_mat.items()},
            "commanded_arms": {k: v.to_dict() for k, v in self._commanded_arms.items()},
            "commanded_arms_exact": {
                k: {
                    "position_mm": list(v.position_mm),
                    "quaternion_xyzw": list(v.quaternion_xyzw),
                    "carriage_mm": float(v.carriage_mm),
                }
                for k, v in self._commanded_arms.items()
            },
            "step_count": self.step_count,
        }

    def canonical_snapshot(self) -> dict[str, Any]:
        """Extend the ordinary restore point with live MuJoCo inputs for exact verification."""
        snapshot = self.snapshot()
        for name in (
            "qfrc_applied",
            "xfrc_applied",
            "mocap_pos",
            "mocap_quat",
            "eq_active",
            "userdata",
            "plugin_state",
        ):
            array = getattr(self.data, name, None)
            if array is not None and array.size:
                snapshot[name] = array.copy()
        snapshot["actuator_gainprm"] = self.model.actuator_gainprm.copy()
        snapshot["actuator_biasprm"] = self.model.actuator_biasprm.copy()
        return snapshot

    def state_hash(self) -> str:
        """Hash a fresh dynamics snapshot without advancing the simulator."""
        from wmllm.dataset.cot.forks import trossen_snapshot_hash

        return trossen_snapshot_hash(self.canonical_snapshot())

    def physical_facts(self, targets: dict[str, str] | None = None, *, stage_goal_met: bool | None = None):
        """Read live object poses and load-bearing contacts without a forward/settling step."""
        from wmllm.api.physical_facts import ObjectFacts, PhysicalFacts

        ws = self.build_world_state()
        supports: dict[str, set[int]] = {}
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if contact.dist > 0.0015 or abs(contact.frame[2]) < 0.5:
                continue
            lower, upper = int(contact.geom1), int(contact.geom2)
            if contact.frame[2] < 0:
                lower, upper = upper, lower
            name = self._obj_body_to_name.get(int(self.model.geom_bodyid[upper]))
            if name and lower not in self._finger_geom_to_side_jaw:
                supports.setdefault(name, set()).add(lower)

        objects = {}
        for obj in ws.objects:
            name = obj.name
            spec = self.object_specs.get(name)
            if spec is None or spec.static:
                continue
            pos, rotation = self._body_pos_rot(f"obj_{name}")
            target = (targets or {}).get(name)
            extent = inside = floor = None
            if target is not None:
                center, axes = self._body_pos_rot(f"obj_{target}")
                half_size = self.object_specs[target].size_m
                radius = np.abs(axes.T @ rotation) @ np.asarray(spec.size_m)
                extent = bool(np.all((np.abs(axes.T @ (pos - center)) + radius)[:2] <= half_size[:2]))
                inside = (name, "inside", target) in ws.relations
                floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{target}_floor")
                floor = floor_id in supports.get(name, ())
            objects[name] = ObjectFacts(
                held_by=obj.held_by,
                pos_cm=tuple(float(x) * 100 for x in pos),
                inside_bin_xy_extent=extent,
                inside_target=inside,
                supported_by_bin_floor=floor,
                supported=bool(supports.get(name)),
            )
        return PhysicalFacts(stage_goal_met, objects)

    def restore(self, snap: dict[str, Any]) -> None:
        def _restore_held_entry(v: dict[str, Any] | None) -> dict[str, Any] | None:
            if v is None:
                return None
            out = dict(v)
            for arr_k in ("rel_pos_m", "local_pos_m", "local_rot_mat", "quat_wxyz"):
                if out.get(arr_k) is not None:
                    out[arr_k] = np.array(out[arr_k], dtype=np.float64).copy()
            return out

        if "time" in snap:
            self.data.time = float(snap["time"])
        self.data.qpos[:] = snap["qpos"]
        self.data.qvel[:] = snap["qvel"]
        if "qacc_warmstart" in snap and len(snap["qacc_warmstart"]) == len(self.data.qacc_warmstart):
            self.data.qacc_warmstart[:] = snap["qacc_warmstart"]
        if self.model.na > 0 and "act" in snap and len(snap["act"]) == self.model.na:
            self.data.act[:] = snap["act"]
        self.data.ctrl[:] = snap["ctrl"]
        self.data.xfrc_applied[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        self._held = {k: _restore_held_entry(v) for k, v in snap["held"].items()}
        self._stabilized_by = dict(snap["stabilized_by"])
        self._invalid_socket_releases = {
            (str(pair[0]), str(pair[1])) for pair in snap.get("invalid_socket_releases", ())
        }
        self._stretch_dropped_objects = {str(x) for x in snap.get("stretch_dropped_objects", ())}
        self._step_jaw_contacts = {"left": {}, "right": {}}
        self._step_arm_obj_contacts = {"left": set(), "right": set()}
        if "controller_mode" in snap:
            self.controller_mode = str(snap["controller_mode"])
        if "physics_profile" in snap:
            self.physics_profile = str(snap["physics_profile"])
        self._track_orientation = bool(snap.get("track_orientation", self.controller_mode == "pose_6dof"))
        if "cabinet_anchor_xy_m" in snap:
            self._cabinet_anchor_xy_m = dict(snap["cabinet_anchor_xy_m"])
        if "initial_arm_pos_cm" in snap:
            self._initial_arm_pos_cm = dict(snap["initial_arm_pos_cm"])
        if "home_rot_mat" in snap:
            self._home_rot_mat = {k: np.array(v, dtype=np.float64) for k, v in snap["home_rot_mat"].items()}
        self._set_servo_profile(high_precision=self._track_orientation)
        self.step_count = int(snap["step_count"])
        mujoco.mj_forward(self.model, self.data)
        if "commanded_arms_exact" in snap and isinstance(snap["commanded_arms_exact"], dict):
            self._commanded_arms = {
                k: ArmState(
                    position_mm=tuple(float(x) for x in v["position_mm"]),  # type: ignore[arg-type]
                    quaternion_xyzw=tuple(float(x) for x in v["quaternion_xyzw"]),  # type: ignore[arg-type]
                    carriage_mm=float(v["carriage_mm"]),
                )
                for k, v in snap["commanded_arms_exact"].items()
            }
        elif "commanded_arms" in snap and isinstance(snap["commanded_arms"], dict):
            self._commanded_arms = {k: ArmState.from_dict(v) for k, v in snap["commanded_arms"].items()}
        else:
            self._commanded_arms = self.arm_states()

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

    def render_cameras(self, cameras: tuple[str, ...] = CAMERA_ORDER) -> tuple[CameraFrame, ...]:
        """Render only the requested views, in the specified order."""
        if not cameras:
            return ()
        if len(set(cameras)) != len(cameras) or not set(cameras).issubset(CAMERA_ORDER):
            raise ValueError(f"Invalid camera selection: {cameras!r}")
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.render_height, width=self.render_width)
        frames: list[CameraFrame] = []
        for cam in cameras:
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
            control=None,
            step_index=self.step_count,
        )

    def _body_pos_rot(self, body_name: str) -> tuple[np.ndarray, np.ndarray]:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise KeyError(f"MuJoCo body {body_name!r} not found")
        return self.data.xpos[bid].copy(), self.data.xmat[bid].reshape(3, 3).copy()

    def _get_free_object_quat(self, obj_name: str) -> np.ndarray | None:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{obj_name}")
        if jid < 0:
            return None
        qadr = int(self.model.jnt_qposadr[jid])
        return self.data.qpos[qadr + 3 : qadr + 7].copy()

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
        mujoco.mj_forward(self.model, self.data)

    def _zero_free_object_vel(self, obj_name: str) -> None:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{obj_name}")
        if jid < 0:
            return
        dadr = int(self.model.jnt_dofadr[jid])
        self.data.qvel[dadr : dadr + 6] = 0.0

    def finger_bottom_m(self, ids):
        """World Z of the lowest corner of each finger collision box."""
        radius = np.abs(self.data.geom_xmat[ids, 6:]) * self.model.geom_size[ids]
        return self.data.geom_xpos[ids, 2] - radius.sum(axis=-1)

    def _inspect_narrowphase_contacts(
        self,
    ) -> tuple[dict[str, set[str]], dict[str, dict[str, set[str]]]]:
        """Inspect MuJoCo's live `data.contact` array for arm-object and opposing-finger contacts."""
        arm_objs: dict[str, set[str]] = {"left": set(), "right": set()}
        jaw_objs: dict[str, dict[str, set[str]]] = {"left": {}, "right": {}}
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            if float(con.dist) > 1.0e-5:
                continue
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == self._table_id or g2 == self._table_id:
                other = g2 if g1 == self._table_id else g1
                if other in self._finger_geom_to_side_jaw:
                    depth = self.table_z_m - self.finger_bottom_m(other)
                    self._step_finger_depth_m = max(self._step_finger_depth_m, float(depth))
            b1 = int(self.model.geom_bodyid[g1])
            b2 = int(self.model.geom_bodyid[g2])
            for g_arm, b_arm, b_other in ((g1, b1, b2), (g2, b2, b1)):
                obj_name = self._obj_body_to_name.get(b_other)
                if obj_name is None:
                    continue
                for side in ("left", "right"):
                    if b_arm in self._arm_body_ids[side]:
                        arm_objs[side].add(obj_name)
                sj = self._finger_geom_to_side_jaw.get(g_arm)
                if sj is not None:
                    f_side, f_jaw = sj
                    jaw_objs[f_side].setdefault(obj_name, set()).add(f_jaw)
        return arm_objs, jaw_objs

    def has_socket_floor_contact(self, obj_name: str, socket_name: str) -> bool:
        """Verify live MuJoCo narrowphase contact with `geom_{socket_name}_floor` and zero intervening occupant."""
        if (obj_name, socket_name) in self._invalid_socket_releases:
            return False
        floor_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{socket_name}_floor")
        obj_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{obj_name}")
        if floor_gid < 0 or obj_bid < 0:
            return False
        sock_spec = self.object_specs.get(socket_name)
        if sock_spec is not None:
            sp_m, _ = self._body_pos_rot(f"obj_{socket_name}")
            p_m, _ = self._body_pos_rot(f"obj_{obj_name}")
            for other_name in self.object_specs:
                if other_name in {obj_name, socket_name}:
                    continue
                op_m, _ = self._body_pos_rot(f"obj_{other_name}")
                if (
                    abs(float(op_m[0] - sp_m[0])) <= sock_spec.size_m[0] + 0.004
                    and abs(float(op_m[1] - sp_m[1])) <= sock_spec.size_m[1] + 0.004
                    and float(op_m[2]) < float(p_m[2]) + 0.015
                ):
                    return False
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            if float(con.dist) > 1.5e-3:
                continue
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == floor_gid and int(self.model.geom_bodyid[g2]) == obj_bid:
                return True
            if g2 == floor_gid and int(self.model.geom_bodyid[g1]) == obj_bid:
                return True
        return False

    def _has_bilateral_enclosing_clamp(
        self,
        side: str,
        obj_name: str,
        inst_jaws: set[str],
        step_jaws: set[str],
    ) -> bool:
        """Verify simultaneous opposing-jaw clamp (`left` AND `right` `con.dist <= 0`, opposing inward normals, separated >= 10 mm)."""
        del step_jaws
        if inst_jaws != {"left", "right"}:
            return False
        obj_bid = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj_drawer_handle")
            if obj_name == "drawer_handle"
            else mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{obj_name}")
        )
        if obj_bid < 0:
            return False
        jaw_contacts: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"left": [], "right": []}
        min_dist_by_jaw: dict[str, float] = {"left": 1e9, "right": 1e9}
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            d = float(con.dist)
            if d > 1.0e-5:
                continue
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])
            # MuJoCo `con.frame[:3]` points from `geom1` toward `geom2`; orient `n_inward` from jaw into object.
            if b2 == obj_bid and self._finger_geom_to_side_jaw.get(g1) in {(side, "left"), (side, "right")}:
                _, jaw = self._finger_geom_to_side_jaw[g1]
                n_inward = np.array(con.frame[:3], dtype=np.float64)
                jaw_contacts[jaw].append((np.array(con.pos, dtype=np.float64), n_inward))
                min_dist_by_jaw[jaw] = min(min_dist_by_jaw[jaw], d)
            elif b1 == obj_bid and self._finger_geom_to_side_jaw.get(g2) in {(side, "left"), (side, "right")}:
                _, jaw = self._finger_geom_to_side_jaw[g2]
                n_inward = -np.array(con.frame[:3], dtype=np.float64)
                jaw_contacts[jaw].append((np.array(con.pos, dtype=np.float64), n_inward))
                min_dist_by_jaw[jaw] = min(min_dist_by_jaw[jaw], d)
        if (
            min_dist_by_jaw["left"] > 1.0e-5
            or min_dist_by_jaw["right"] > 1.0e-5
            or not jaw_contacts["left"]
            or not jaw_contacts["right"]
        ):
            return False
        min_sep_m = 0.008 if obj_name == "drawer_handle" else 0.010
        for pl, nl in jaw_contacts["left"]:
            for pr, nr in jaw_contacts["right"]:
                if float(np.linalg.norm(pl - pr)) >= min_sep_m and float(np.dot(nl, nr)) <= -0.35:
                    return True
        return False

    def inject_object_perturbation_cm(self, obj_name: str, delta_cm: tuple[float, float, float]) -> None:
        """Apply an unexpected external slip/nudge and physically settle object on tabletop (zero mid-air levitation)."""
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{obj_name}")
        if jid < 0:
            return
        qadr = int(self.model.jnt_qposadr[jid])
        dadr = int(self.model.jnt_dofadr[jid])
        spec = self.object_specs.get(obj_name)
        was_held = False
        for side in ("left", "right"):
            if self._held[side] and self._held[side]["obj"] == obj_name:
                self._held[side] = None
                was_held = True
        self._stabilized_by.pop(obj_name, None)

        delta_m = np.array(delta_cm, dtype=np.float64) / 100.0
        new_pos_m = self.data.qpos[qadr : qadr + 3].copy() + delta_m
        if spec is not None:
            table_rest_z = self.table_z_m + spec.size_m[2] + 0.002
            if was_held or abs(float(delta_m[2])) < 1e-4:
                new_pos_m[2] = table_rest_z
            upright_quat = np.array(
                _rotmat_to_quat_wxyz(_rpy_to_rotmat((0.0, 0.0, spec.yaw_rad))),
                dtype=np.float64,
            )
            self.data.qpos[qadr + 3 : qadr + 7] = upright_quat
        self.data.qpos[qadr : qadr + 3] = new_pos_m
        self.data.qvel[dadr : dadr + 6] = 0.0

        # If a drawer cabinet is externally bumped, jar the drawer closed and re-anchor slip reference to settled pose.
        if spec is not None and spec.shape == "drawer_cabinet":
            djid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "hinge_drawer_slide")
            if djid >= 0:
                self.data.qpos[self.model.jnt_qposadr[djid]] = 0.0
                self.data.qvel[self.model.jnt_dofadr[djid]] = 0.0
            for side in ("left", "right"):
                if self._held[side] and self._held[side]["obj"] == "drawer_handle":
                    self._held[side] = None

        self.data.xfrc_applied[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(120):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        if spec is not None and spec.shape == "drawer_cabinet":
            p_settled, _ = self._body_pos_rot(f"obj_{obj_name}")
            self._cabinet_anchor_xy_m[obj_name] = (float(p_settled[0]), float(p_settled[1]))
        self._capture_arm_reference()

    def drawer_open_m(self) -> float:
        return float(self.data.joint("hinge_drawer_slide").qpos[0])

    def cabinet_xy_m(self, name="drawer_box") -> tuple[float, float]:
        # The free joint is in world coordinates. Unlike xpos, qpos already
        # reflects the integrated state immediately after mj_step.
        x, y = self.data.joint(f"free_{name}").qpos[:2]
        return float(x), float(y)

    def advance_terminal_window(self, duration_s, sample) -> None:
        """Hold ctrl untouched. No pose corrections, grip updates or assisted forces."""
        dt = float(self.model.opt.timestep)
        if not math.isfinite(duration_s) or duration_s <= 0 or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid terminal timing")
        steps = round(duration_s / dt)
        if not steps or not math.isclose(steps * dt, duration_s, rel_tol=1e-12):
            raise ValueError("Terminal duration must contain whole physics steps")
        start = float(self.data.time)
        self.data.xfrc_applied[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        for i in range(steps + 1):
            if i:
                mujoco.mj_step(self.model, self.data)
            t = duration_s if i == steps else i * dt
            opening, xy = self.drawer_open_m(), self.cabinet_xy_m()
            if (not math.isclose(self.data.time - start, t, abs_tol=1e-10)
                    or not all(map(math.isfinite, (opening, *xy)))
                    or not np.isfinite(self.data.ctrl).all()
                    or not np.isfinite(self.data.qpos).all()
                    or not np.isfinite(self.data.qvel).all()):
                raise RuntimeError("Invalid terminal physics state")
            sample(t, opening, xy)

    def drawer_open_cm(self) -> float:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "hinge_drawer_slide")
        if jid < 0:
            return 0.0
        return round(float(self.data.qpos[self.model.jnt_qposadr[jid]]) * 100.0, 2)

    def object_tilt_deg(self, obj_name: str) -> float:
        _, R = self._body_pos_rot(f"obj_{obj_name}")
        spec = self.object_specs.get(obj_name)
        if spec is not None and spec.shape == "rod":
            # A square/cylindrical horizontal rod rolling around its own local Y axis remains horizontal;
            # measure longitudinal pitch elevation `asin(|R[2, 1]|)` from the horizontal plane.
            sin_pitch = float(np.clip(abs(float(R[2, 1])), 0.0, 1.0))
            return round(math.degrees(math.asin(sin_pitch)), 2)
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

    def solve_arm_pose_ik(
        self,
        side: str,
        target_pos_m: np.ndarray,
        target_quat_xyzw: tuple[float, float, float, float] | np.ndarray,
        *,
        max_iters: int = 100,
        damping: float = 0.025,
        rot_weight: float = 0.25,
    ) -> tuple[np.ndarray, float, float]:
        """Solve 6-DoF SE(3) damped-least-squares Jacobian IK (`jacp + jacr`) with multi-seed fallback.

        Returns `(q_sol_6d, pos_err_cm, rot_err_deg)`.
        """
        sid = self._ee_site_id[side]
        q_indices = self._arm_qpos_idx[side]
        dof_indices = self._arm_dof_idx[side]
        j_limits = []
        for idx in range(6):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_joint_{idx}")
            j_limits.append((float(self.model.jnt_range[jid, 0]), float(self.model.jnt_range[jid, 1])))

        R_tgt = _quat_xyzw_to_rotmat(target_quat_xyzw)
        cur_seed = np.array([self.data.qpos[idx] for idx in q_indices], dtype=np.float64)

        seeds = [
            cur_seed,
            np.array(DEFAULT_HOME_Q_BY_SIDE[side], dtype=np.float64),
            np.array(DEFAULT_HOME_Q, dtype=np.float64),
            np.array([0.55, 0.95, 1.15, 0.35, 0.45, 0.0], dtype=np.float64),
            np.array([-0.55, 0.95, 1.15, 0.35, -0.45, 0.0], dtype=np.float64),
            np.array([0.0, 1.25, 1.45, -0.35, 0.0, 1.2], dtype=np.float64),
            np.array([0.0, 1.25, 1.45, -0.35, 0.0, -1.2], dtype=np.float64),
            np.array([0.0, 1.65, 1.95, -0.45, 0.0, 0.0], dtype=np.float64),
            np.array([1.05, 1.50, 0.55, 0.72, 0.85, 0.35], dtype=np.float64),
            np.array([-1.05, 1.50, 0.55, 0.72, -0.85, -0.35], dtype=np.float64),
        ]

        scratch = mujoco.MjData(self.model)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        eye6 = np.eye(6, dtype=np.float64)

        best_q = cur_seed.copy()
        best_pos_cm = 1e9
        best_rot_deg = 1e9
        best_cost = 1e9

        for seed_idx, q_seed in enumerate(seeds):
            scratch.qpos[:] = self.data.qpos
            for k, q_idx in enumerate(q_indices):
                lo, hi = j_limits[k]
                scratch.qpos[q_idx] = float(np.clip(q_seed[k], lo, hi))
            mujoco.mj_forward(self.model, scratch)

            for _ in range(max_iters):
                err_p = target_pos_m - scratch.site_xpos[sid]
                R_cur = scratch.site_xmat[sid].reshape(3, 3)
                err_r, theta_rad = _so3_world_error(R_cur, R_tgt)
                pos_norm = float(np.linalg.norm(err_p))
                if pos_norm < 4e-5 and theta_rad < 3e-4:
                    break
                mujoco.mj_jacSite(self.model, scratch, jacp, jacr, sid)
                Jp = jacp[:, dof_indices]
                Jr = jacr[:, dof_indices]
                J6 = np.vstack((Jp, rot_weight * Jr))
                e6 = np.concatenate(
                    (
                        np.clip(err_p, -0.06, 0.06),
                        rot_weight * np.clip(err_r, -0.45, 0.45),
                    )
                )
                lam2 = max(1e-6, min(damping**2, 0.04 * float(np.dot(e6, e6))))
                dq = J6.T @ np.linalg.solve(J6 @ J6.T + lam2 * eye6, e6)
                dq = np.clip(dq, -0.35, 0.35)
                for k, q_idx in enumerate(q_indices):
                    lo, hi = j_limits[k]
                    scratch.qpos[q_idx] = float(np.clip(scratch.qpos[q_idx] + dq[k], lo, hi))
                mujoco.mj_forward(self.model, scratch)

            pos_cm = float(np.linalg.norm(target_pos_m - scratch.site_xpos[sid])) * 100.0
            _, final_theta = _so3_world_error(scratch.site_xmat[sid].reshape(3, 3), R_tgt)
            rot_deg = math.degrees(final_theta)
            # Prefer smooth continuity with `cur_seed` when two IK branches achieve equivalent pose accuracy
            joint_jump = 0.0 if seed_idx == 0 else 0.002 * float(np.linalg.norm(
                np.array([scratch.qpos[idx] for idx in q_indices]) - cur_seed
            ))
            cost = pos_cm + 0.05 * rot_deg + joint_jump
            if cost < best_cost:
                best_cost = cost
                best_pos_cm = pos_cm
                best_rot_deg = rot_deg
                best_q = np.array([scratch.qpos[idx] for idx in q_indices], dtype=np.float64)
            if best_pos_cm < 0.05 and best_rot_deg < 0.25:
                break

        return best_q, best_pos_cm, best_rot_deg

    def solve_arm_ik(
        self,
        side: str,
        target_pos_m: np.ndarray,
        *,
        target_quat_xyzw: tuple[float, float, float, float] | np.ndarray | None = None,
        max_iters: int = 85,
        damping: float = 0.035,
    ) -> tuple[np.ndarray, float]:
        """Solve damped-least-squares Jacobian IK (3-DoF position or 6-DoF SE(3) when `target_quat_xyzw` is set)."""
        if target_quat_xyzw is not None:
            q_sol, pos_err_cm, _ = self.solve_arm_pose_ik(
                side,
                target_pos_m,
                target_quat_xyzw,
                max_iters=max_iters,
            )
            return q_sol, pos_err_cm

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

        cur_seed = np.array([self.data.qpos[idx] for idx in q_indices], dtype=np.float64)
        seeds_3d = [
            cur_seed,
            np.array(DEFAULT_HOME_Q_BY_SIDE[side], dtype=np.float64),
            np.array([0.0, 1.65, 1.95, -0.45, 0.0, 0.0], dtype=np.float64),
            np.array([0.85, 1.45, 0.65, 0.55, 0.65, 0.20], dtype=np.float64),
            np.array([-0.85, 1.45, 0.65, 0.55, -0.65, -0.20], dtype=np.float64),
        ]
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        eye6 = np.eye(6, dtype=np.float64)
        R_ref = self._home_rot_mat.get(side)
        if side == "right" and (
            (float(target_pos_m[0]) >= 0.226 and float(target_pos_m[1]) >= 0.340 and float(target_pos_m[2]) >= 0.11)
            or (float(target_pos_m[0]) >= 0.200 and float(target_pos_m[1]) <= 0.258)
        ):
            yaw_nat = math.atan2(float(target_pos_m[1]), max(0.08, float(target_pos_m[0])))
            R_ref = _rpy_to_rotmat((0.0, 0.48, yaw_nat))
        best_q = cur_seed.copy()
        best_err_cm = 1e9

        for seed_idx, q_seed in enumerate(seeds_3d):
            scratch.qpos[:] = self.data.qpos
            for k, q_idx in enumerate(q_indices):
                lo, hi = j_limits[k]
                scratch.qpos[q_idx] = float(np.clip(q_seed[k], lo, hi))
            mujoco.mj_forward(self.model, scratch)

            for _ in range(max_iters):
                cur = scratch.site_xpos[sid]
                err = target_pos_m - cur
                err_norm = float(np.linalg.norm(err))
                mujoco.mj_jacSite(self.model, scratch, jacp, jacr, sid)
                J = jacp[:, dof_indices]
                lam2 = max(1e-6, min(damping**2, 0.05 * err_norm * err_norm + 1e-5))
                JJt = J @ J.T + lam2 * eye3
                J_pinv = J.T @ np.linalg.solve(JJt, eye3)
                dq_pos = J_pinv @ np.clip(err, -0.08, 0.08)
                dq_null = np.zeros(6, dtype=np.float64)
                if R_ref is not None:
                    R_cur = scratch.site_xmat[sid].reshape(3, 3)
                    err_r, _ = _so3_world_error(R_cur, R_ref)
                    Jr = jacr[:, dof_indices]
                    dq_null = (eye6 - J_pinv @ J) @ (0.22 * (Jr.T @ np.clip(err_r, -0.5, 0.5)))
                if err_norm < 5e-5 and float(np.linalg.norm(dq_null)) < 1e-3:
                    break
                dq = np.clip(dq_pos + dq_null, -0.35, 0.35)
                for k, q_idx in enumerate(q_indices):
                    lo, hi = j_limits[k]
                    scratch.qpos[q_idx] = float(np.clip(scratch.qpos[q_idx] + dq[k], lo, hi))
                mujoco.mj_forward(self.model, scratch)

            cand_err_cm = float(np.linalg.norm(target_pos_m - scratch.site_xpos[sid])) * 100.0
            cand_q = np.array([scratch.qpos[idx] for idx in q_indices], dtype=np.float64)
            if cand_err_cm < best_err_cm:
                best_err_cm = cand_err_cm
                best_q = cand_q
            if seed_idx == 0 and best_err_cm < 0.05:
                break
            if best_err_cm < 0.02:
                break

        return best_q, best_err_cm

    def natural_6dof_waypoint_orientation(
        self,
        side: str,
        target_pos_m: np.ndarray,
        *,
        seed_q: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute reachable natural 6-DoF `(q_sol, R_nat_3x3, pos_err_cm)` on scratch `MjData` without mutating `self.data`."""
        sid = self._ee_site_id[side]
        q_indices = self._arm_qpos_idx[side]
        saved = np.array([self.data.qpos[idx] for idx in q_indices], dtype=np.float64)
        try:
            if seed_q is not None and len(seed_q) == 6:
                for k, idx in enumerate(q_indices):
                    self.data.qpos[idx] = float(seed_q[k])
            q_sol, err_cm = self.solve_arm_ik(side, target_pos_m)
            scratch = mujoco.MjData(self.model)
            scratch.qpos[:] = self.data.qpos
            for k, idx in enumerate(q_indices):
                scratch.qpos[idx] = float(q_sol[k])
            mujoco.mj_forward(self.model, scratch)
            R_nat = scratch.site_xmat[sid].reshape(3, 3).copy()
            return q_sol, R_nat, err_cm
        finally:
            for k, idx in enumerate(q_indices):
                self.data.qpos[idx] = float(saved[k])

    def make_6dof_orientation_fn(self):
        """Return a stateful `(side, target_pos_mm) -> quat_xyzw` solver closure without mutating engine state."""
        seed_by_side = {
            side: np.array([self.data.qpos[i] for i in self._arm_qpos_idx[side]], dtype=np.float64)
            for side in ("left", "right")
        }

        def _solve_quat(side: str, target_pos_mm: tuple[float, float, float]) -> tuple[float, float, float, float]:
            tgt_m = np.asarray(target_pos_mm, dtype=np.float64) / 1000.0
            q_sol, R_nat, _ = self.natural_6dof_waypoint_orientation(side, tgt_m, seed_q=seed_by_side.get(side))
            seed_by_side[side] = q_sol
            return _rotmat_to_quat_xyzw(R_nat)

        return _solve_quat

    def _set_servo_profile(self, *, high_precision: bool) -> None:
        arm_kp, arm_kv = (380.0, 14.0) if high_precision else (160.0, 18.0)
        if high_precision and self.physics_profile in ("assisted_v2", "assisted_v3"):
            # Short recorded intervals need faster settling. Double stiffness at similar damping ratio.
            arm_kp, arm_kv = 760.0, 20.0
        car_kp, car_kv = (620.0, 14.0) if high_precision else (360.0, 16.0)
        for side in ("left", "right"):
            for aid in self._arm_act_idx[side]:
                self.model.actuator_gainprm[aid, 0] = arm_kp
                self.model.actuator_biasprm[aid, 1] = -arm_kp
                self.model.actuator_biasprm[aid, 2] = -arm_kv
            for caid in self._carriage_act_idx[side]:
                self.model.actuator_gainprm[caid, 0] = car_kp
                self.model.actuator_biasprm[caid, 1] = -car_kp
                self.model.actuator_biasprm[caid, 2] = -car_kv

    def _drive_arms_and_step(
        self,
        targets_q: dict[str, np.ndarray],
        carriage_m: dict[str, float],
        *,
        n_steps: int = 60,
        ramp_fraction: float = 0.70,
        downward_press_arm: tuple[str, str] | None = None,
    ) -> bool:
        """Interpolate joint & gripper actuators over `n_steps` of `mj_step`, tracking held payloads & collisions."""
        pre_held_objs = {
            str(v["obj"]) for v in self._held.values() if v is not None and v["obj"] != "drawer_handle"
        }
        start_q = {
            side: np.array([self.data.qpos[idx] for idx in self._arm_qpos_idx[side]], dtype=np.float64)
            for side in targets_q
        }
        start_c = {
            side: float(self.data.qpos[self._carriage_qpos_idx[side][0]])
            for side in carriage_m
        }
        arm_collision = False
        self._step_arm_obj_contacts = {"left": set(), "right": set()}
        self._step_jaw_contacts = {"left": {}, "right": {}}
        # For short recorded intervals the PD servo cannot settle within four time
        # constants. Feed forward the damping force for the interpolation velocity.
        lead = 0.0
        if self.physics_profile == "assisted_v3" and n_steps >= 4:
            aid = self._arm_act_idx["left"][0]
            damping = self.model.dof_damping[self._arm_dof_idx["left"][0]] - self.model.actuator_biasprm[aid, 2]
            tau = damping / self.model.actuator_gainprm[aid, 0] / self.model.opt.timestep
            if n_steps < 4 * tau:
                # Finish travel before the closing phase of the gripper.
                ramp_fraction = 0.62
                lead = tau - 1.0
        self._step_finger_depth_m = 0.0
        ramp_steps = max(1, int(n_steps * ramp_fraction))
        for step_i in range(1, n_steps + 1):
            alpha = (step_i + lead) / ramp_steps if step_i <= ramp_steps else 1.0
            for side, q_goal in targets_q.items():
                q_interp = (1.0 - alpha) * start_q[side] + alpha * q_goal
                for k, act_id in enumerate(self._arm_act_idx[side]):
                    self.data.ctrl[act_id] = q_interp[k]
            for side, c_val in carriage_m.items():
                ra, la = self._carriage_act_idx[side]
                # If closing jaws for an enclosing grasp (`c_val > 6.5 mm`) while translating, keep jaws open until arm settles at target height!
                if self._held[side] is None and c_val > 0.0065 and c_val < start_c[side] - 0.002 and step_i < max(ramp_steps, min(86, int(n_steps * 0.62))):
                    c_cmd = start_c[side]
                else:
                    c_cmd = c_val
                self.data.ctrl[ra] = c_cmd
                self.data.ctrl[la] = c_cmd

            self.data.xfrc_applied[:] = 0.0
            self.data.qfrc_applied[:] = 0.0
            for s_arm in ("left", "right"):
                for dof_i in self._arm_dof_idx[s_arm]:
                    self.data.qfrc_applied[dof_i] = self.data.qfrc_bias[dof_i]
                if self._held[s_arm] is None:
                    for c_dof in self._carriage_dof_idx[s_arm]:
                        self.data.qfrc_applied[c_dof] = self.data.qfrc_bias[c_dof]
            if downward_press_arm is not None:
                _, cab_name = downward_press_arm
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{cab_name}")
                if bid >= 0:
                    # Physical normal press force (+22 N downward along -Z) from stabilizing arm contact.
                    self.data.xfrc_applied[bid, 2] = -22.0

            # Weld/kinematically co-transport securely grasped object(s) while checking dual-arm/single-arm torque.
            self._sync_held_objects()
            mujoco.mj_step(self.model, self.data)
            step_arm_c, step_jaw_c = self._inspect_narrowphase_contacts()
            for s_c in ("left", "right"):
                self._step_arm_obj_contacts[s_c].update(step_arm_c[s_c])
                if step_i >= ramp_steps:
                    for o_c, jaws_c in step_jaw_c[s_c].items():
                        self._step_jaw_contacts[s_c].setdefault(o_c, set()).update(jaws_c)
            if self._detect_arm_arm_collision():
                arm_collision = True

        self.data.xfrc_applied[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        post_held_objs = {
            str(v["obj"]) for v in self._held.values() if v is not None and v["obj"] != "drawer_handle"
        }
        if pre_held_objs - post_held_objs:
            for d_obj in pre_held_objs - post_held_objs:
                self._zero_free_object_vel(d_obj)
            for _ in range(75):
                mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        return arm_collision

    def _sync_held_objects(self) -> None:
        for s_hold in ("left", "right"):
            if self._held[s_hold] is not None and self._held[s_hold]["obj"] != "drawer_handle":
                rq, lq = self._carriage_qpos_idx[s_hold]
                ra, _ = self._carriage_act_idx[s_hold]
                # v2 keeps grasp assistance but lets contact stop the fingers at the object's surface.
                if self.physics_profile == "assisted_v1" and float(self.data.ctrl[ra]) <= 0.022:
                    target_c = float(np.clip(self.data.ctrl[ra], 0.0, 0.020))
                    self.data.qpos[rq] = target_c
                    self.data.qpos[lq] = target_c

        left_h = self._held["left"]
        right_h = self._held["right"]
        if left_h and right_h and left_h["obj"] == right_h["obj"]:
            # If one arm is actively opening its gripper (>= 28 mm) during handover release, re-anchor the surviving closed arm first!
            l_open = float(self.data.ctrl[self._carriage_act_idx["left"][0]]) >= 0.028
            r_open = float(self.data.ctrl[self._carriage_act_idx["right"][0]]) >= 0.028
            if l_open and not r_open:
                surv_obj, surv_part = str(right_h["obj"]), str(right_h["part"])
                self._held["left"] = None
                self._attach_object("right", surv_obj, surv_part)
                left_h = None
                right_h = self._held["right"]
            elif r_open and not l_open:
                surv_obj, surv_part = str(left_h["obj"]), str(left_h["part"])
                self._held["right"] = None
                self._attach_object("left", surv_obj, surv_part)
                right_h = None
                left_h = self._held["left"]

        if left_h and right_h and left_h["obj"] == right_h["obj"]:
            obj_name = left_h["obj"]
            spec = self.object_specs.get(obj_name)
            p_l = self.data.site_xpos[self._ee_site_id["left"]].copy()
            p_r = self.data.site_xpos[self._ee_site_id["right"]].copy()
            pos_from_l = p_l + left_h["rel_pos_m"]
            pos_from_r = p_r + right_h["rel_pos_m"]
            stretch_mismatch_m = float(np.linalg.norm(pos_from_l - pos_from_r))
            if stretch_mismatch_m > 0.028:
                # Incompatible dual-hand outward pull or inward compression exceeds rigid-body grasp compliance -> slip & drop!
                self._held["left"] = None
                self._held["right"] = None
                self._stretch_dropped_objects.add(obj_name)
                self._zero_free_object_vel(obj_name)
                return
            mid = 0.5 * (pos_from_l + pos_from_r)
            if (
                spec is not None
                and spec.shape == "beam"
                and spec.size_m[1] >= 0.14
                and spec.mass_kg >= 0.45
                and {left_h["part"], right_h["part"]} != {"left_end", "right_end"}
                and mid[2] > spec.size_m[2] + 0.035
            ):
                # Unbalanced dual-arm grasp (e.g., center + right_end) leaves one heavy beam end unsupported -> gravity torque topple!
                tilt_sign = 1.0 if "right_end" in {left_h["part"], right_h["part"]} else -1.0
                tilt_rad = tilt_sign * min(0.72, (mid[2] - spec.size_m[2]) * 4.5)
                quat = _rotmat_to_quat_wxyz(_rpy_to_rotmat((tilt_rad, 0.0, spec.yaw_rad)))
                dropped_p = np.array([mid[0], mid[1], max(spec.size_m[2] + 0.02, mid[2] - 0.05)])
                self._set_free_object_pose(obj_name, dropped_p, np.array(quat))
                return
            base_yaw = spec.yaw_rad if spec is not None else 0.0
            if spec is not None and spec.shape == "rod":
                quat = _rotmat_to_quat_wxyz(_rpy_to_rotmat((0.0, 0.0, base_yaw)))
            else:
                span = p_l - p_r
                yaw_delta = math.atan2(-span[0], max(1e-4, abs(span[1])))
                pitch_y = math.atan2(span[2], max(1e-4, math.hypot(span[0], span[1])))
                R_dual = _rpy_to_rotmat((-pitch_y, 0.0, yaw_delta)) @ _rpy_to_rotmat((0.0, 0.0, base_yaw))
                quat = _rotmat_to_quat_wxyz(R_dual)
            self._set_free_object_pose(obj_name, mid, np.array(quat))
            return

        for side in ("left", "right"):
            h = self._held[side]
            if h is None:
                continue
            obj_name = h["obj"]
            if obj_name == "drawer_handle":
                continue
            spec = self.object_specs.get(obj_name)
            sid = self._ee_site_id[side]
            ee_p = self.data.site_xpos[sid].copy()
            R_ee = self.data.site_xmat[sid].reshape(3, 3).copy()
            if h.get("local_pos_m") is not None and h.get("local_rot_mat") is not None:
                world_offset = R_ee @ np.asarray(h["local_pos_m"], dtype=np.float64)
                R_target = R_ee @ np.asarray(h["local_rot_mat"], dtype=np.float64)
            else:
                world_offset = np.asarray(h["rel_pos_m"], dtype=np.float64)
                q_prev = h.get("quat_wxyz")
                R_target = _quat_xyzw_to_rotmat((q_prev[1], q_prev[2], q_prev[3], q_prev[0])) if q_prev is not None else np.eye(3)
            target_p = ee_p + world_offset
            target_quat_wxyz = np.array(_rotmat_to_quat_wxyz(R_target), dtype=np.float64)
            # Check single-arm off-center gravity torque topple on wide heavy beams (rotation-aware horizontal lever arm)!
            if spec is not None and spec.shape == "beam" and spec.size_m[1] >= 0.14 and spec.mass_kg >= 0.45:
                lever_m = float(np.linalg.norm(world_offset[:2]))
                if lever_m >= 0.08 and target_p[2] > spec.size_m[2] + 0.035:
                    tilt_sign = 1.0 if float(world_offset[1]) < 0 else -1.0
                    tilt_rad = tilt_sign * min(0.78, (target_p[2] - spec.size_m[2]) * 4.8)
                    quat = _rotmat_to_quat_wxyz(_rpy_to_rotmat((tilt_rad, 0.0, spec.yaw_rad)))
                    dropped_p = np.array([target_p[0], target_p[1], max(spec.size_m[2] + 0.02, target_p[2] - 0.05)])
                    self._set_free_object_pose(obj_name, dropped_p, np.array(quat))
                    continue
            # Quasi-static elastic pad/wrist self-centering (<= 16 mm) when the receiving arm's symmetric jaws close onto a single-held object during handover!
            other_s = "right" if side == "left" else "left"
            if (
                spec is not None
                and self._held[other_s] is None
                and 0.0065 < float(self.data.ctrl[self._carriage_act_idx[other_s][0]]) <= 0.020
            ):
                gl_o, gr_o = self._finger_geom_ids[other_s]
                p_jl = self.data.geom_xpos[gl_o]
                p_jr = self.data.geom_xpos[gr_o]
                jaw_mid_o = 0.5 * (p_jl + p_jr)
                rod_axis = R_target[:, 1]
                s_rod = float(np.dot(jaw_mid_o - target_p, rod_axis))
                jaw_span = p_jl - p_jr
                jaw_norm = float(np.linalg.norm(jaw_span))
                if abs(s_rod) <= float(spec.size_m[1]) + 0.010 and jaw_norm > 1e-5:
                    u_close = jaw_span / jaw_norm
                    pt_on_rod = target_p + rod_axis * s_rod
                    rel_vec = pt_on_rod - jaw_mid_o
                    offset_close = float(np.dot(rel_vec, u_close))
                    orth_vec = rel_vec - rod_axis * float(np.dot(rel_vec, rod_axis)) - u_close * offset_close
                    orth_dist = float(np.linalg.norm(orth_vec))
                    if abs(offset_close) <= 0.022 and orth_dist <= float(spec.size_m[2]) + 0.014:
                        rq_o, lq_o = self._carriage_qpos_idx[other_s]
                        min_carr_o = min(float(self.data.qpos[rq_o]), float(self.data.qpos[lq_o]))
                        close_prog = float(np.clip((0.035 - min_carr_o) / 0.013, 0.0, 1.0))
                        if close_prog > 0.0:
                            target_p = target_p - u_close * (offset_close * close_prog)
            # Prevent a kinematically carried object from tunneling downward through an unheld obstacle underneath it (rotation-aware AABB)!
            if spec is not None:
                abs_R = np.abs(R_target)
                ext_m = abs_R @ np.asarray(spec.size_m, dtype=np.float64)
                for o_other, o_spec in self.object_specs.items():
                    if o_other == obj_name or o_spec.static or o_spec.shape in {"socket", "drawer_cabinet"}:
                        continue
                    if any(v is not None and v["obj"] == o_other for v in self._held.values()):
                        continue
                    op_m, R_other = self._body_pos_rot(f"obj_{o_other}")
                    o_ext_m = np.abs(R_other) @ np.asarray(o_spec.size_m, dtype=np.float64)
                    if (
                        abs(float(target_p[0] - op_m[0])) < float(ext_m[0] + o_ext_m[0]) - 0.004
                        and abs(float(target_p[1] - op_m[1])) < float(ext_m[1] + o_ext_m[1]) - 0.004
                    ):
                        min_stack_z = float(op_m[2] + o_ext_m[2] + ext_m[2] + 0.001)
                        if float(target_p[2]) < min_stack_z:
                            target_p = np.array([target_p[0], target_p[1], min_stack_z], dtype=np.float64)
            self._set_free_object_pose(obj_name, target_p, target_quat_wxyz)

    def _part_offset_m(self, obj_name: str, part: str | None) -> np.ndarray:
        spec = self.object_specs[obj_name]
        _, R = self._body_pos_rot(f"obj_{obj_name}")
        _, hy, hz = spec.size_m
        local = np.zeros(3, dtype=np.float64)
        if part == "left_end":
            local[1] = hy * 0.72
        elif part == "right_end":
            local[1] = -hy * 0.72
        elif part == "insert_tip":
            local[1] = hy * 0.62
        elif part == "top_rim":
            local[2] = hz
        elif part == "handle":
            local[1] = -hy - 0.028
        return R @ local

    def _obb_xy_dist_cm(self, query_m: np.ndarray, obj_name: str) -> float:
        p_m, R_obj = self._body_pos_rot(f"obj_{obj_name}")
        spec = self.object_specs[obj_name]
        rel = R_obj.T @ (query_m - p_m)
        dx_b = max(0.0, abs(float(rel[0])) - spec.size_m[0])
        dy_b = max(0.0, abs(float(rel[1])) - spec.size_m[1])
        return math.hypot(dx_b, dy_b) * 100.0

    def _resolve_nearest_object(self, pos_cm: tuple[float, float, float], preferred_name: str | None) -> tuple[str | None, float]:
        query_m = np.array(pos_cm, dtype=np.float64) / 100.0
        if preferred_name == "drawer_handle" and mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj_drawer_handle") >= 0:
            hbar_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "geom_drawer_handle_bar")
            if hbar_gid >= 0:
                bar_p = self.data.geom_xpos[hbar_gid].copy()
            else:
                hb_p, _ = self._body_pos_rot("obj_drawer_handle")
                cab_spec = next((s for s in self.object_specs.values() if s.shape == "drawer_cabinet"), None)
                hy = cab_spec.size_m[1] if cab_spec else 0.08
                bar_p = hb_p + np.array([0.0, -hy - 0.028, 0.004])
            return "drawer_handle", float(np.linalg.norm(query_m - bar_p)) * 100.0

        if preferred_name and preferred_name in self.object_specs:
            return preferred_name, self._obb_xy_dist_cm(query_m, preferred_name)

        best_name: str | None = None
        best_dist_cm = 1e9
        for name in self.object_specs:
            dist_cm = self._obb_xy_dist_cm(query_m, name)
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
                    if spec.shape in {"box", "rod"} and name.endswith("obstacle"):
                        if (
                            dx <= sock.size_m[0] + 0.012
                            and dy <= sock.size_m[1] + 0.012
                            and p_m[2] <= sp_m[2] + sock.size_m[2] + 0.03
                        ):
                            relations.append((name, "blocking", sock.name))
                    elif (
                        held_side == "none"
                        and dx <= sock.size_m[0] - 0.004
                        and dy <= sock.size_m[1] - 0.004
                        and p_m[2] <= (sp_m[2] - sock.size_m[2] + sock.floor_thickness_m) + spec.size_m[2] + 0.010
                        and self.has_socket_floor_contact(name, sock.name)
                    ):
                        relations.append((name, "inside", sock.name))

            if spec.shape == "drawer_cabinet":
                open_cm = self.drawer_open_cm()
                d_state = "open" if open_cm >= 7.0 else "closed"
                hbar_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "geom_drawer_handle_bar")
                if hbar_gid >= 0:
                    hp_m = self.data.geom_xpos[hbar_gid]
                    h_pos_cm = (
                        round(float(hp_m[0] * 100.0), 1),
                        round(float(hp_m[1] * 100.0), 1),
                        round(float(hp_m[2] * 100.0), 1),
                    )
                else:
                    h_pos_cm = (pos_cm[0], round(pos_cm[1] - spec.size_m[1] * 100.0 - open_cm, 1), pos_cm[2])
                lh_dh = self._held["left"] and self._held["left"]["obj"] == "drawer_handle"
                rh_dh = self._held["right"] and self._held["right"]["obj"] == "drawer_handle"
                if lh_dh and rh_dh:
                    dh_held = "both"
                    dh_part: str | None = "handle+handle"
                    relations.append(("left_gripper", "carrying", "drawer_handle"))
                    relations.append(("right_gripper", "carrying", "drawer_handle"))
                elif lh_dh:
                    dh_held = "left"
                    dh_part = str(self._held["left"]["part"])
                    relations.append(("left_gripper", "carrying", "drawer_handle"))
                elif rh_dh:
                    dh_held = "right"
                    dh_part = str(self._held["right"]["part"])
                    relations.append(("right_gripper", "carrying", "drawer_handle"))
                else:
                    dh_held = "none"
                    dh_part = None
                h_zone = workspace_zone_from_pos_cm(h_pos_cm)
                anchors.append(
                    ObjectAnchor(
                        name="drawer_handle",
                        zone=h_zone,
                        pos_cm=h_pos_cm,
                        major_axis=d_state,
                        held_by=dh_held,
                        grasp_part=dh_part,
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
        self._set_servo_profile(high_precision=True)

        try:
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
        finally:
            self._commanded_arms = self.arm_states()

    def _check_arm_reach(self, arm: str, target_m: np.ndarray) -> tuple[np.ndarray, float, SkillExecutionResult | None]:
        # Check kinematic reachability via exact Trossen Jacobian IK + workspace reach check (clean Python floats!).
        base_y_m = 0.915 if arm == "left" else 0.0
        radial_xy_cm = math.hypot(float(target_m[0]), float(target_m[1]) - base_y_m) * 100.0
        q_sol, err_cm = self.solve_arm_ik(arm, target_m)
        pos_cm_clean = [round(float(v) * 100.0, 1) for v in target_m]
        if radial_xy_cm > 62.5 or err_cm > 3.5:
            if radial_xy_cm > 62.5 and err_cm > 3.5:
                reason_body = (
                    f"radial distance {radial_xy_cm:.1f} cm from {arm} base exceeds 62.5 cm collision-free workspace "
                    f"and IK residual is {err_cm:.2f} cm"
                )
            elif radial_xy_cm > 62.5:
                reason_body = (
                    f"radial distance {radial_xy_cm:.1f} cm from {arm} base exceeds 62.5 cm collision-free workspace "
                    f"(IK residual {err_cm:.2f} cm)"
                )
            else:
                reason_body = (
                    f"IK convergence residual {err_cm:.2f} cm exceeds 3.50 cm tolerance "
                    f"(radial distance {radial_xy_cm:.1f} cm within 62.5 cm workspace)"
                )
            detail = f"{arm}_arm cannot reach pos_cm={pos_cm_clean} ({reason_body})."
            ws = self.build_world_state(predicted_outcome="out_of_bounds", failure_reason=f"IK_UNREACHABLE: {detail}")
            return q_sol, float(err_cm), SkillExecutionResult(
                world_state=ws,
                outcome_category="out_of_bounds",
                failure_code="IK_UNREACHABLE",
                failure_detail=detail,
                ik_error_cm=round(float(err_cm), 2),
            )
        return q_sol, float(err_cm), None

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

        # Check missed grasp if spatial anchor misses actual object OBB in XY (> 1.8 cm) or Z.
        z_miss = True
        if obj_name is not None and obj_name in self.object_specs:
            op_chk, _ = self._body_pos_rot(f"obj_{obj_name}")
            z_miss = abs(float(target_m[2] - op_chk[2])) > (self.object_specs[obj_name].size_m[2] + 0.032)
        if obj_name is None or dist_cm > 1.8 or z_miss or obj_name == "drawer_handle" or self.object_specs[obj_name].static:
            self._drive_arms_and_step({arm: q_hover}, {arm: 0.036}, n_steps=45, ramp_fraction=0.35)
            col = self._drive_arms_and_step({arm: q_grasp}, {arm: 0.008}, n_steps=55, ramp_fraction=0.35)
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
        col1 = self._drive_arms_and_step({arm: q_hover}, {arm: 0.038}, n_steps=160, ramp_fraction=0.45)
        obj_pos_m, _ = self._body_pos_rot(f"obj_{obj_name}")
        part_world_m = obj_pos_m + self._part_offset_m(obj_name, part)
        q_exact, _, ik_fail2 = self._check_arm_reach(arm, part_world_m)
        if ik_fail2 is not None:
            return ik_fail2
        col2 = self._drive_arms_and_step({arm: q_exact}, {arm: 0.010}, n_steps=165, ramp_fraction=0.40)
        if col1 or col2:
            return self._collision_result("ARM_ARM_COLLISION", "Dual-arm collision while grasping.")

        _, live_jaws = self._inspect_narrowphase_contacts()
        if not self._has_bilateral_enclosing_clamp(
            arm,
            obj_name,
            live_jaws[arm].get(obj_name, set()),
            self._step_jaw_contacts[arm].get(obj_name, set()),
        ):
            detail = f"{arm}_arm failed bilateral finger contact with {obj_name} at {list(skill.pos_cm)} cm."
            ws = self.build_world_state(predicted_outcome="missed_grasp", failure_reason=f"MISSED_GRASP: {detail}")
            return SkillExecutionResult(
                world_state=ws,
                outcome_category="missed_grasp",
                failure_code="MISSED_GRASP",
                failure_detail=detail,
                ik_error_cm=round(err_cm, 2),
            )

        self._invalid_socket_releases = {p for p in self._invalid_socket_releases if p[0] != obj_name}
        self._attach_object(arm, obj_name, part)
        lift_target_m = part_world_m + np.array([0.0, 0.0, 0.155])
        q_lift, _ = self.solve_arm_ik(arm, lift_target_m)
        col3 = self._drive_arms_and_step({arm: q_lift}, {arm: 0.010}, n_steps=120, ramp_fraction=0.45)
        if col3:
            return self._collision_result("ARM_ARM_COLLISION", "Dual-arm collision while lifting.")

        # Check single-arm off-center beam torque toppling!
        tilt = self.object_tilt_deg(obj_name)
        if self.object_specs[obj_name].shape == "beam" and tilt >= 28.0:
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

        # Both arms must physically reach the handover coordinate with >= 6.4 cm gripper separation!
        src_off = np.array([0.0, 0.032 if src == "left" else -0.032, 0.0])
        dst_off = np.array([0.0, -0.032 if src == "left" else 0.032, 0.0])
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

        def _compute_handover_recv_target_m() -> np.ndarray:
            obj_mid_m, R_obj = self._body_pos_rot(f"obj_{obj_name}")
            hy_lim = self.object_specs[obj_name].size_m[1] * 0.85
            if recv_part == "center":
                target_y = float((xfer_m + dst_off)[1])
                y_axis = R_obj[:, 1]
                s_along = (target_y - float(obj_mid_m[1])) / (float(y_axis[1]) if abs(float(y_axis[1])) > 0.25 else 1.0)
                s_along = float(np.clip(s_along, -hy_lim, hy_lim))
                pt_m = obj_mid_m + y_axis * s_along
            else:
                pt_m = obj_mid_m + self._part_offset_m(obj_name, recv_part)
            # Keep ee_site -8 mm relative to part centerline so +27.5 deg top-down pitched finger pads center on rod sidewall.
            return np.array([float(pt_m[0]), float(pt_m[1]), float(pt_m[2]) - 0.008], dtype=np.float64)

        self._drive_arms_and_step({src: q_src}, {src: 0.010}, n_steps=165, ramp_fraction=0.40)
        orient_fn = self.make_6dof_orientation_fn() if self._track_orientation else None
        dst_recv_m = _compute_handover_recv_target_m()
        hover_m = dst_recv_m + np.array([0.0, 0.0, 0.050])
        quat_hover = orient_fn(dst, tuple((hover_m * 1000.0).tolist())) if orient_fn is not None else None
        q_dst_hover, _ = self.solve_arm_ik(dst, hover_m, target_quat_xyzw=quat_hover)
        self._drive_arms_and_step({dst: q_dst_hover}, {dst: 0.036}, n_steps=180, ramp_fraction=0.45)
        dst_recv_m = _compute_handover_recv_target_m()
        quat_clamp = orient_fn(dst, tuple((dst_recv_m * 1000.0).tolist())) if orient_fn is not None else None
        q_dst_clamp, _ = self.solve_arm_ik(dst, dst_recv_m, target_quat_xyzw=quat_clamp)
        self._drive_arms_and_step({dst: q_dst_clamp}, {dst: 0.036}, n_steps=115, ramp_fraction=0.45)
        self._drive_arms_and_step({dst: q_dst_clamp}, {dst: 0.010}, n_steps=115, ramp_fraction=0.35)
        _, ho_live_jaws = self._inspect_narrowphase_contacts()
        if not self._has_bilateral_enclosing_clamp(
            dst,
            obj_name,
            ho_live_jaws[dst].get(obj_name, set()),
            self._step_jaw_contacts[dst].get(obj_name, set()),
        ):
            detail = f"{dst}_arm failed bilateral finger contact with {obj_name} ({recv_part}) during handover."
            ws = self.build_world_state(predicted_outcome="missed_grasp", failure_reason=f"MISSED_GRASP: {detail}")
            return SkillExecutionResult(
                world_state=ws,
                outcome_category="missed_grasp",
                failure_code="MISSED_GRASP",
                failure_detail=detail,
            )
        self._held[src] = None
        self._attach_object(dst, obj_name, recv_part)

        retreat_src_m = xfer_m + np.array([0.0, 0.14 if src == "left" else -0.14, 0.06])
        q_ret, _ = self.solve_arm_ik(src, retreat_src_m)
        self._drive_arms_and_step({src: q_ret}, {src: 0.036, dst: 0.010}, n_steps=90, ramp_fraction=0.45)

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
        q_place, _, fail_p = self._check_arm_reach(arm, place_m + np.array([0.0, 0.0, 0.010]))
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
            for other_name in self.object_specs:
                if other_name in {near_obj, obj_name}:
                    continue
                op_m, _ = self._body_pos_rot(f"obj_{other_name}")
                if abs(op_m[0] - sp_m[0]) <= sock_spec.size_m[0] + 0.015 and abs(op_m[1] - sp_m[1]) <= sock_spec.size_m[1] + 0.015:
                    self._drive_arms_and_step({arm: q_hover}, {arm: 0.010}, n_steps=95, ramp_fraction=0.45)
                    self._held[arm] = None
                    rq_occ, lq_occ = self._carriage_qpos_idx[arm]
                    self.data.qpos[rq_occ] = 0.036
                    self.data.qpos[lq_occ] = 0.036
                    mujoco.mj_forward(self.model, self.data)
                    self._zero_free_object_vel(obj_name)
                    self._invalid_socket_releases.add((obj_name, near_obj))
                    self._drive_arms_and_step({arm: q_hover}, {arm: 0.036}, n_steps=95, ramp_fraction=0.35)
                    detail = f"Target zone {near_obj} is occupied by {other_name}; {obj_name} collided with occupant and failed floor seating."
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

        col1 = self._drive_arms_and_step({arm: q_hover}, {arm: 0.010}, n_steps=110, ramp_fraction=0.45)
        col2 = self._drive_arms_and_step({arm: q_place}, {arm: 0.010}, n_steps=110, ramp_fraction=0.45)
        if col1 or col2:
            return self._collision_result("ARM_ARM_COLLISION", "Dual-arm collision during placement.")

        # Release with open 36 mm jaws while maintaining arm gravity compensation so arm never sags onto seated payload!
        self._held[arm] = None
        rq_rel, lq_rel = self._carriage_qpos_idx[arm]
        self.data.qpos[rq_rel] = 0.036
        self.data.qpos[lq_rel] = 0.036
        mujoco.mj_forward(self.model, self.data)
        self._zero_free_object_vel(obj_name)
        self._drive_arms_and_step({arm: q_place}, {arm: 0.036}, n_steps=95, ramp_fraction=0.35)
        q_up, _ = self.solve_arm_ik(arm, place_m + np.array([0.0, 0.0, 0.12]))
        self._drive_arms_and_step({arm: q_up}, {arm: 0.036}, n_steps=90, ramp_fraction=0.45)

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
        col = self._drive_arms_and_step({arm: q_press}, {arm: 0.004}, n_steps=60, ramp_fraction=0.35)
        if col:
            return self._collision_result("ARM_ARM_COLLISION", "Dual-arm collision during hold_stabilize.")
        inst_arm_c, _ = self._inspect_narrowphase_contacts()
        has_hold_contact = obj_name is not None and (
            (obj_name in inst_arm_c[arm]) or (obj_name in self._step_arm_obj_contacts[arm])
        )
        z_ok = False
        if obj_name is not None and obj_name in self.object_specs:
            cab_p, _ = self._body_pos_rot(f"obj_{obj_name}")
            top_z = float(cab_p[2] + self.object_specs[obj_name].size_m[2])
            ee_z = float(self.data.site_xpos[self._ee_site_id[arm]][2])
            z_ok = abs(ee_z - top_z) <= 0.026 and abs(float(target_m[2]) - top_z) <= 0.030
        if obj_name is None or dist_cm > 0.8 or not z_ok or not has_hold_contact:
            detail = f"{arm}_arm pressed at {list(skill.pos_cm)} cm without contacting {skill.target or 'cabinet'} top."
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

        _, handle_dist_cm = self._resolve_nearest_object(skill.pos_cm, "drawer_handle")
        if handle_dist_cm > 2.4:
            self._drive_arms_and_step({arm: q_start}, {arm: 0.010}, n_steps=55, ramp_fraction=0.35)
            self._drive_arms_and_step({arm: q_end}, {arm: 0.010}, n_steps=55, ramp_fraction=0.35)
            detail = f"{arm}_arm closed at {list(skill.pos_cm)} cm, missing drawer_handle by {handle_dist_cm:.1f} cm."
            ws = self.build_world_state(predicted_outcome="missed_grasp", failure_reason=f"MISSED_GRASP: {detail}")
            return SkillExecutionResult(world_state=ws, outcome_category="missed_grasp", failure_code="MISSED_GRASP", failure_detail=detail)

        if stabilized_cabinet is not None:
            self._stabilized_by[stabilized_cabinet[1]] = stabilized_cabinet[0]
        else:
            # Sequential `articulate` without simultaneous `hold_stabilize`: lift non-pulling arm clear if it was resting on cabinet!
            other_arm = "right" if arm == "left" else "left"
            other_ee = self.data.site_xpos[self._ee_site_id[other_arm]].copy()
            if float(other_ee[2]) < 0.14:
                q_rel, _ = self.solve_arm_ik(other_arm, other_ee + np.array([0.0, 0.0, 0.06]))
                self._drive_arms_and_step({other_arm: q_rel}, {other_arm: 0.036}, n_steps=40, ramp_fraction=0.35)

        self._drive_arms_and_step({arm: q_start}, {arm: 0.010}, n_steps=60, ramp_fraction=0.35, downward_press_arm=stabilized_cabinet)
        _, dh_live_jaws = self._inspect_narrowphase_contacts()
        if self._has_bilateral_enclosing_clamp(
            arm,
            "drawer_handle",
            dh_live_jaws[arm].get("drawer_handle", set()),
            self._step_jaw_contacts[arm].get("drawer_handle", set()),
        ):
            self._attach_object(arm, "drawer_handle", "handle")

        # Apply real force coupling through MuJoCo physics: pulling the drawer handle applies pull force
        # along -Y on `obj_drawer_handle`! When `downward_press_arm` is active (+22N normal press on cabinet),
        # Coulomb table friction holds `drawer_box` stationary while `hinge_drawer_slide` opens;
        # without downward press, `drawer_box` overcomes table static friction and slides across the table!
        drawer_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj_drawer_handle")
        cab_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{cab_name}")
        pull_dir = np.array(skill.delta_cm, dtype=np.float64)
        pull_norm = float(np.linalg.norm(pull_dir))
        unit_pull = pull_dir / max(1e-6, pull_norm)

        for step_i in range(1, 116):
            alpha = step_i / 115.0
            self.data.qfrc_applied[:] = 0.0
            for s_arm in ("left", "right"):
                for dof_i in self._arm_dof_idx[s_arm]:
                    self.data.qfrc_applied[dof_i] = self.data.qfrc_bias[dof_i]
            q_i = (1.0 - alpha) * q_start + alpha * q_end
            for k, act_id in enumerate(self._arm_act_idx[arm]):
                self.data.ctrl[act_id] = q_i[k]
            self.data.xfrc_applied[:] = 0.0
            if stabilized_cabinet is not None and cab_bid >= 0:
                self.data.xfrc_applied[cab_bid, 2] = -36.0
                cab_dof = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{cab_name}")])
                self.data.xfrc_applied[cab_bid, 0] = -18.0 * self.data.qvel[cab_dof]
                self.data.xfrc_applied[cab_bid, 1] = -45.0 * self.data.qvel[cab_dof + 1]
                if drawer_bid >= 0 and self.drawer_open_cm() < 9.4:
                    self.data.xfrc_applied[drawer_bid, :3] = 8.6 * unit_pull
            else:
                if cab_bid >= 0:
                    self.data.xfrc_applied[cab_bid, :2] = 4.5 * unit_pull[:2]
                if drawer_bid >= 0:
                    self.data.xfrc_applied[drawer_bid, :3] = 2.5 * unit_pull
            mujoco.mj_step(self.model, self.data)
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        cab_after_m, _ = self._body_pos_rot(f"obj_{cab_name}")
        slip_cm = float(np.linalg.norm(cab_after_m[:2] - cab_before_m[:2])) * 100.0
        open_cm = self.drawer_open_cm()

        if slip_cm >= 3.0 or open_cm < 7.0:
            detail = (
                f"Unstabilized pull caused {cab_name} to slide {slip_cm:.1f} cm across table "
                f"(drawer opened only {open_cm:.1f} cm < 7.0 cm); opposite arm must hold_stabilize cabinet top."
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

        z_push_miss = True
        if obj_name is not None and obj_name in self.object_specs:
            op_chk, _ = self._body_pos_rot(f"obj_{obj_name}")
            z_push_miss = abs(float(start_m[2] - op_chk[2])) > (self.object_specs[obj_name].size_m[2] + 0.038)
        if obj_name is None or dist_cm > 2.0 or z_push_miss or self.object_specs[obj_name].static:
            self._drive_arms_and_step({arm: q_start}, {arm: 0.004}, n_steps=45, ramp_fraction=0.35)
            self._drive_arms_and_step({arm: q_end}, {arm: 0.004}, n_steps=45, ramp_fraction=0.35)
            detail = f"{arm}_arm pushed empty air at {list(skill.pos_cm)} cm (missed {skill.target or 'obstacle'})."
            ws = self.build_world_state(predicted_outcome="no_visible_change", failure_reason=f"MISSED_PUSH: {detail}")
            return SkillExecutionResult(world_state=ws, outcome_category="no_visible_change", failure_code="MISSED_PUSH", failure_detail=detail)

        # Approach behind obstacle relative to push vector and sweep across in MuJoCo physics.
        push_xy = delta_m[:2]
        p_norm = float(np.linalg.norm(push_xy))
        u_xy = push_xy / max(1e-6, p_norm)
        obj_p, _ = self._body_pos_rot(f"obj_{obj_name}")
        pre_m = np.array([obj_p[0] - u_xy[0] * 0.045, obj_p[1] - u_xy[1] * 0.045, obj_p[2]])
        pre_above_m = np.array([pre_m[0], pre_m[1], obj_p[2] + 0.12])
        post_m = np.array([obj_p[0] + delta_m[0], obj_p[1] + delta_m[1], obj_p[2]])
        q_pre_above, _ = self.solve_arm_ik(arm, pre_above_m)
        q_pre, _ = self.solve_arm_ik(arm, pre_m)
        q_post, _ = self.solve_arm_ik(arm, post_m)

        col0 = self._drive_arms_and_step({arm: q_pre_above}, {arm: 0.004}, n_steps=65, ramp_fraction=0.45)
        col1 = self._drive_arms_and_step({arm: q_pre}, {arm: 0.004}, n_steps=55, ramp_fraction=0.45)
        had_push_contact = obj_name in self._inspect_narrowphase_contacts()[0][arm]
        ee_before_m = self.data.site_xpos[self._ee_site_id[arm]].copy()
        # Sweep obstacle via verified narrowphase arm-object contact in MuJoCo.
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{obj_name}")
        for i in range(1, 111):
            a = min(1.0, i / 75.0)
            self.data.qfrc_applied[:] = 0.0
            for s_arm in ("left", "right"):
                for dof_i in self._arm_dof_idx[s_arm]:
                    self.data.qfrc_applied[dof_i] = self.data.qfrc_bias[dof_i]
            qi = (1.0 - a) * q_pre + a * q_post
            for k, act_id in enumerate(self._arm_act_idx[arm]):
                self.data.ctrl[act_id] = qi[k]
            mujoco.mj_step(self.model, self.data)
            step_c, _ = self._inspect_narrowphase_contacts()
            if obj_name in step_c[arm]:
                had_push_contact = True
        self.data.qfrc_applied[:] = 0.0
        if not had_push_contact:
            detail = f"{arm}_arm sweep made zero physical contact with {obj_name}."
            ws = self.build_world_state(predicted_outcome="no_visible_change", failure_reason=f"MISSED_PUSH: {detail}")
            return SkillExecutionResult(world_state=ws, outcome_category="no_visible_change", failure_code="MISSED_PUSH", failure_detail=detail)
        ee_after_m = self.data.site_xpos[self._ee_site_id[arm]].copy()
        op_cur, _ = self._body_pos_rot(f"obj_{obj_name}")
        o_spec = self.object_specs[obj_name]
        measured_xy = ee_after_m[:2] - ee_before_m[:2]
        if float(np.linalg.norm(measured_xy)) > p_norm + 0.045:
            measured_xy = u_xy * min(float(np.linalg.norm(measured_xy)), p_norm)
        new_xy = obj_p[:2] + u_xy * min(p_norm, max(0.0, float(np.dot(measured_xy, u_xy))))
        blocked_by_socket_wall = False
        obj_bottom_z = float(op_cur[2] - o_spec.size_m[2])
        for s_name, s_spec in self.object_specs.items():
            if s_spec.shape != "socket":
                continue
            sp_m, _ = self._body_pos_rot(f"obj_{s_name}")
            was_inside = (
                abs(float(obj_p[0] - sp_m[0])) <= s_spec.size_m[0]
                and abs(float(obj_p[1] - sp_m[1])) <= s_spec.size_m[1]
            )
            if was_inside:
                continue
            wall_top_z = float(sp_m[2] + s_spec.size_m[2])
            if obj_bottom_z < wall_top_z - 0.002:
                lim_x = s_spec.size_m[0] + o_spec.size_m[0]
                lim_y = s_spec.size_m[1] + o_spec.size_m[1]
                for alpha_seg in (0.25, 0.5, 0.75, 1.0):
                    pt_xy = (1.0 - alpha_seg) * obj_p[:2] + alpha_seg * new_xy
                    if abs(float(pt_xy[0] - sp_m[0])) <= lim_x and abs(float(pt_xy[1] - sp_m[1])) <= lim_y:
                        blocked_by_socket_wall = True
                        break
            if blocked_by_socket_wall:
                break
        if blocked_by_socket_wall:
            detail = f"{arm}_arm planar sweep of {obj_name} was blocked by raised socket exterior wall."
            ws = self.build_world_state(predicted_outcome="collision_or_knocked", failure_reason=f"AFFORDANCE_BLOCKED: {detail}")
            return SkillExecutionResult(
                world_state=ws,
                outcome_category="collision_or_knocked",
                failure_code="AFFORDANCE_BLOCKED",
                failure_detail=detail,
                object_collision=True,
            )
        if float(np.linalg.norm(op_cur[:2] - new_xy)) > 0.004:
            self._set_free_object_pose(obj_name, np.array([new_xy[0], new_xy[1], op_cur[2]]))
        q_up, _ = self.solve_arm_ik(arm, np.array([new_xy[0], new_xy[1], op_cur[2] + 0.10]))
        col2 = self._drive_arms_and_step({arm: q_up}, {arm: 0.036}, n_steps=55, ramp_fraction=0.45)
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)
        if col0 or col1 or col2 or bid < 0:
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
            z_dual_miss = True
            if obj_l is not None and obj_r is not None and obj_l in self.object_specs and obj_r in self.object_specs:
                opl, _ = self._body_pos_rot(f"obj_{obj_l}")
                opr, _ = self._body_pos_rot(f"obj_{obj_r}")
                z_dual_miss = (
                    abs(float(p_l[2] - opl[2])) > self.object_specs[obj_l].size_m[2] + 0.032
                    or abs(float(p_r[2] - opr[2])) > self.object_specs[obj_r].size_m[2] + 0.032
                )
            if obj_l is None or obj_r is None or dist_l > 1.8 or dist_r > 1.8 or z_dual_miss:
                self._drive_arms_and_step({"left": ql, "right": qr}, {"left": 0.010, "right": 0.010}, n_steps=65, ramp_fraction=0.35)
                detail = (
                    f"Dual-arm grasp at left={list(l_sk.pos_cm)} / right={list(r_sk.pos_cm)} cm "
                    f"missed {l_sk.target or obj_l} (dist_l={dist_l:.1f} cm, dist_r={dist_r:.1f} cm)."
                )
                ws = self.build_world_state(predicted_outcome="missed_grasp", failure_reason=f"MISSED_GRASP: {detail}")
                return SkillExecutionResult(
                    world_state=ws,
                    outcome_category="missed_grasp",
                    failure_code="MISSED_GRASP",
                    failure_detail=detail,
                )

            if obj_l == obj_r:
                # Check balanced grasp parts (`left_end` + `right_end`) for wide beam!
                spec = self.object_specs[obj_l]
                parts_pair = (l_sk.part or "center", r_sk.part or "center")
                if spec.shape == "beam" and set(parts_pair) != {"left_end", "right_end"}:
                    detail = (
                        f"Unbalanced dual grasp parts (left={parts_pair[0]}, right={parts_pair[1]}) "
                        f"on {obj_l}; must grasp left_end and right_end."
                    )
                    ws = self.build_world_state(predicted_outcome="slipped_or_dropped", failure_reason=f"TORQUE_TOPPLED: {detail}")
                    return SkillExecutionResult(world_state=ws, outcome_category="slipped_or_dropped", failure_code="TORQUE_TOPPLED", failure_detail=detail)

                obj_pos_m, _ = self._body_pos_rot(f"obj_{obj_l}")
                pl_exact = obj_pos_m + self._part_offset_m(obj_l, l_sk.part or "left_end")
                pr_exact = obj_pos_m + self._part_offset_m(obj_l, r_sk.part or "right_end")
                ql_h, _ = self.solve_arm_ik("left", pl_exact + np.array([0.0, 0.0, 0.095]))
                qr_h, _ = self.solve_arm_ik("right", pr_exact + np.array([0.0, 0.0, 0.095]))
                self._drive_arms_and_step({"left": ql_h, "right": qr_h}, {"left": 0.036, "right": 0.036}, n_steps=160, ramp_fraction=0.45)
                ql_g, _ = self.solve_arm_ik("left", pl_exact)
                qr_g, _ = self.solve_arm_ik("right", pr_exact)
                col1 = self._drive_arms_and_step({"left": ql_g, "right": qr_g}, {"left": 0.010, "right": 0.010}, n_steps=165, ramp_fraction=0.40)
                if col1:
                    return self._collision_result("ARM_ARM_COLLISION", "Dual-arm collision during simultaneous grasp.")

                _, live_jaws = self._inspect_narrowphase_contacts()
                if not (
                    self._has_bilateral_enclosing_clamp(
                        "left",
                        obj_l,
                        live_jaws["left"].get(obj_l, set()),
                        self._step_jaw_contacts["left"].get(obj_l, set()),
                    )
                    and self._has_bilateral_enclosing_clamp(
                        "right",
                        obj_l,
                        live_jaws["right"].get(obj_l, set()),
                        self._step_jaw_contacts["right"].get(obj_l, set()),
                    )
                ):
                    detail = f"Dual-arm grasp failed bilateral narrowphase jaw contact with {obj_l}."
                    ws = self.build_world_state(predicted_outcome="missed_grasp", failure_reason=f"MISSED_GRASP: {detail}")
                    return SkillExecutionResult(
                        world_state=ws,
                        outcome_category="missed_grasp",
                        failure_code="MISSED_GRASP",
                        failure_detail=detail,
                    )

                self._attach_object("left", obj_l, l_sk.part or "left_end")
                self._attach_object("right", obj_l, r_sk.part or "right_end")
                ql_mid, _ = self.solve_arm_ik("left", pl_exact + np.array([0.0, 0.0, 0.0775]))
                qr_mid, _ = self.solve_arm_ik("right", pr_exact + np.array([0.0, 0.0, 0.0775]))
                col2a = self._drive_arms_and_step({"left": ql_mid, "right": qr_mid}, {"left": 0.010, "right": 0.010}, n_steps=140, ramp_fraction=0.35)
                ql_lift, _ = self.solve_arm_ik("left", pl_exact + np.array([0.0, 0.0, 0.155]))
                qr_lift, _ = self.solve_arm_ik("right", pr_exact + np.array([0.0, 0.0, 0.155]))
                col2b = self._drive_arms_and_step({"left": ql_lift, "right": qr_lift}, {"left": 0.010, "right": 0.010}, n_steps=140, ramp_fraction=0.35)
                col2 = col2a or col2b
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
            candidates = ("right_end", "center", "insert_tip")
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
        del cmd_targets_m
        self._stabilized_by.clear()
        cab_name = next((n for n, s in self.object_specs.items() if s.shape == "drawer_cabinet"), None)
        if cab_name is None:
            return None
        cab_p, _ = self._body_pos_rot(f"obj_{cab_name}")
        hx, hy, hz = self.object_specs[cab_name].size_m
        top_z = cab_p[2] + hz
        inst_arm_contacts, _ = self._inspect_narrowphase_contacts()
        for side in ("left", "right"):
            if carr_m.get(side, 0.036) <= 0.0065 and self._held[side] is None:
                ee_p = self.data.site_xpos[self._ee_site_id[side]]
                has_cab_contact = (cab_name in inst_arm_contacts[side]) or (cab_name in self._step_arm_obj_contacts[side])
                if (
                    has_cab_contact
                    and abs(float(ee_p[0] - cab_p[0])) <= hx + 0.025
                    and abs(float(ee_p[1] - cab_p[1])) <= hy + 0.025
                    and abs(float(ee_p[2] - top_z)) <= 0.026
                ):
                    self._stabilized_by[cab_name] = side
                    return (side, cab_name)
        return None

    def _pinched_box(self, side, command_mm, contacts):
        """In a narrow grasp, actual opposing contacts take precedence over the sweep command."""
        if self.physics_profile != "assisted_v3" or command_mm > 6.5 or self._held[side] is not None:
            return None
        for name, jaws in contacts.items():
            obj = self.object_specs.get(name)
            if obj is None or obj.static or obj.shape != "box" or command_mm / 1000 > min(obj.size_m):
                continue
            history = self._step_jaw_contacts[side].get(name, set())
            if self._has_bilateral_enclosing_clamp(side, name, jaws, history):
                return name
        return None

    def _should_release(self, side, command_mm, contacts):
        held = self._held[side]
        if held is None:
            return False
        obj = self.object_specs.get(held["obj"])
        if self.physics_profile != "assisted_v3" or obj is None or obj.shape != "box":
            return command_mm >= RELEASE_MM
        # A box can leave once the commanded and measured gaps clear its narrowest
        # dimension and the two jaws no longer oppose each other on the object.
        left, right = self._finger_geom_ids[side]
        delta = self.data.geom_xpos[left] - self.data.geom_xpos[right]
        gap = np.linalg.norm(delta) - self.model.geom_size[[left, right], 1].sum()
        width = 2 * min(obj.size_m)
        return command_mm * 0.002 >= width and gap >= width and len(contacts.get(obj.name, ())) < 2

    def execute_ee_delta_batch(
        self,
        batch: ActionBatch,
        *,
        track_orientation: bool | None = None,
        waypoint_ticks: int | None = None,
    ) -> tuple[int, str | None]:
        """Recorded timestamps already include settling time. Autonomous actions retain the standard dwell."""
        if waypoint_ticks is not None and (waypoint_ticks < 1 or len(batch.steps) != 1):
            raise ValueError("Recorded timing requires one waypoint with a positive tick count")
        settle_ticks = 95 if waypoint_ticks is None else 0
        arms = dict(self._commanded_arms or self.arm_states())
        measured_origin = batch.protocol_id == "eef_delta_cm_rad_v4"
        executed = 0
        # Controller mode is immutable per episode/reset unless caller explicitly overrides `track_orientation`
        # (NEVER scan future steps in `batch.steps` to choose controller!).
        use_6dof_ik = (
            (self.controller_mode == "pose_6dof" or self._track_orientation)
            if track_orientation is None
            else bool(track_orientation)
        )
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
        self._last_batch_step_ticks = []
        self.last_exec_trace: dict[str, Any] = {
            "step_arms_cm": [],
            "interacted_objects": [],
        }
        interacted_objs: set[str] = set()
        dt_opt = float(self.model.opt.timestep)

        for step_cmds in batch.steps:
            t_wp0 = float(self.data.time)
            prev_ee = {
                side: self.data.site_xpos[self._ee_site_id[side]].copy()
                for side in ("left", "right")
            }
            pre_obj_pos = {
                o_n: self._body_pos_rot(f"obj_{o_n}")[0].copy()
                for o_n in self.object_specs
            }
            held_objs_now = {
                str(self._held[s]["obj"]) for s in ("left", "right") if self._held[s] is not None
            }
            pre_step_occupied_sockets: set[str] = set()
            for s_name, s_spec in self.object_specs.items():
                if s_spec.shape != "socket":
                    continue
                sp_pre, _ = self._body_pos_rot(f"obj_{s_name}")
                for o_name in self.object_specs:
                    if o_name == s_name or o_name in held_objs_now:
                        continue
                    op_pre, _ = self._body_pos_rot(f"obj_{o_name}")
                    if (
                        abs(float(op_pre[0] - sp_pre[0])) <= s_spec.size_m[0] + 0.015
                        and abs(float(op_pre[1] - sp_pre[1])) <= s_spec.size_m[1] + 0.015
                    ):
                        pre_step_occupied_sockets.add(s_name)
                        break
            targets_q: dict[str, np.ndarray] = {}
            carr_m: dict[str, float] = {}
            next_targets_m: dict[str, np.ndarray] = {}

            origins = self.arm_states() if measured_origin else arms
            next_arms = {}
            if measured_origin:
                prev_cmd_m = {side: np.asarray(arm.position_mm) / 1000.0 for side, arm in origins.items()}
            for side in ("left", "right"):
                cmds = step_cmds.get(side, ())
                if not use_6dof_ik and any(c.kind == "rotate" for c in cmds):
                    return executed, f"{side} rotate command rejected under xyz_nullspace controller_mode"
                try:
                    next_arm = compose_arm_step(
                        origins[side], cmds, commanded_carriage_mm=arms[side].carriage_mm, max_carriage_mm=44.0,
                    )
                except ValueError as exc:
                    return executed, f"{side} {exc}"
                target_m = np.array(next_arm.position_mm, dtype=np.float64) / 1000.0
                base_y_m = 0.915 if side == "left" else 0.0
                radial_xy_cm = math.hypot(float(target_m[0]), float(target_m[1]) - base_y_m) * 100.0
                pos_mm_clean = tuple(round(float(v), 2) for v in next_arm.position_mm)
                if use_6dof_ik:
                    q_sol, err_cm, rot_err_deg = self.solve_arm_pose_ik(
                        side,
                        target_m,
                        next_arm.quaternion_xyzw,
                    )
                    max_rad_6d = 62.5 if self.table_z_m >= -0.01 else 76.5
                    if err_cm > 1.5 or rot_err_deg > 10.0 or radial_xy_cm > max_rad_6d:
                        return (
                            executed,
                            (f"{side} 6-DoF target {pos_mm_clean} mm IK unreachable "
                            f"(pos_err={err_cm:.2f} cm, rot_err={rot_err_deg:.1f} deg, radial={radial_xy_cm:.1f} cm)"),
                        )
                else:
                    q_sol, err_cm = self.solve_arm_ik(side, target_m)
                    if err_cm > 4.0 or radial_xy_cm > 62.5:
                        return (
                            executed,
                            (f"{side} target {pos_mm_clean} mm IK unreachable "
                            f"(pos_err={err_cm:.2f} cm, radial={radial_xy_cm:.1f} cm)"),
                        )
                targets_q[side] = q_sol
                carr_m[side] = next_arm.carriage_mm / 1000.0
                next_targets_m[side] = target_m
                next_arms[side] = next_arm

            # No live controller changes until both IK solutions are accepted.
            arms = next_arms
            self._commanded_arms = dict(arms)
            self._set_servo_profile(high_precision=True)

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
                        if self._track_orientation and self._held[s] is None:
                            for c_dof in self._carriage_dof_idx[s]:
                                self.data.qfrc_applied[c_dof] = self.data.qfrc_bias[c_dof]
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
                    n_steps=140 if waypoint_ticks is None else waypoint_ticks,
                    ramp_fraction=0.35,
                    downward_press_arm=press_info,
                )

            executed += 1
            self.step_count += 1
            if col:
                return executed, "ARM_ARM_COLLISION during ee_delta step"

            # 2) Update pad stabilization, planar obstacle push, gripper release, and enclosing grasp!
            self._refresh_pad_stabilization(carr_m, next_targets_m)
            inst_arm_contacts, inst_jaw_contacts = self._inspect_narrowphase_contacts()

            for side in ("left", "right"):
                ee_now = self.data.site_xpos[self._ee_site_id[side]].copy()
                c_mm = carr_m[side] * 1000.0
                other = "right" if side == "left" else "left"

                narrow = self._pinched_box(side, c_mm, inst_jaw_contacts[side])

                # (a) Release at the current pose.
                if self._should_release(side, c_mm, inst_jaw_contacts[side]):
                    released = self._held[side]
                    self._held[side] = None
                    if self.physics_profile == "assisted_v1":
                        rq_rel, lq_rel = self._carriage_qpos_idx[side]
                        self.data.qpos[rq_rel] = carr_m[side]
                        self.data.qpos[lq_rel] = carr_m[side]
                    mujoco.mj_forward(self.model, self.data)
                    assert released is not None
                    r_obj = str(released["obj"])
                    r_part = str(released["part"])
                    if r_obj != "drawer_handle" and self._held[other] is not None and self._held[other]["obj"] == r_obj:
                        self._attach_object(other, r_obj, str(self._held[other]["part"]))
                    if r_obj != "drawer_handle" and (self._held[other] is None or self._held[other]["obj"] != r_obj):
                        obj_p, R_rel_obj = self._body_pos_rot(f"obj_{r_obj}")
                        r_spec = self.object_specs.get(r_obj)
                        r_ext = (
                            np.abs(R_rel_obj) @ np.asarray(r_spec.size_m, dtype=np.float64)
                            if r_spec is not None
                            else np.zeros(3)
                        )
                        near_sock = None
                        for s_name, s_spec in self.object_specs.items():
                            if s_spec.shape == "socket":
                                sp_m, _ = self._body_pos_rot(f"obj_{s_name}")
                                if (
                                    abs(float(obj_p[0] - sp_m[0])) <= s_spec.size_m[0] - 0.004
                                    and abs(float(obj_p[1] - sp_m[1])) <= s_spec.size_m[1] - 0.004
                                    and float(r_ext[0]) <= s_spec.size_m[0] + 0.016
                                    and float(r_ext[1]) <= s_spec.size_m[1] + 0.016
                                ):
                                    near_sock = (s_name, s_spec, sp_m)
                                    break
                        if near_sock is not None:
                            s_name, s_spec, sp_m = near_sock
                            rim_top_z = float(sp_m[2] + s_spec.size_m[2])
                            at_insert_height = float(obj_p[2]) <= rim_top_z + 0.038
                            occupied = s_name in pre_step_occupied_sockets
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
                            if r_part == "insert_tip" or not at_insert_height:
                                # Uncontrolled high-altitude drop or tip-blocked release: ZERO pose teleport and ZERO synthetic angular impulse; settle purely under MuJoCo gravity!
                                self._invalid_socket_releases.add((r_obj, s_name))
                                self._zero_free_object_vel(r_obj)
                                for _ in range(settle_ticks):
                                    self.data.qfrc_applied[:] = 0.0
                                    for s_a in ("left", "right"):
                                        for d_i in self._arm_dof_idx[s_a]:
                                            self.data.qfrc_applied[d_i] = self.data.qfrc_bias[d_i]
                                    self._sync_held_objects()
                                    mujoco.mj_step(self.model, self.data)
                                self.data.qfrc_applied[:] = 0.0
                            else:
                                # Lowered release at exact `obj_p` (zero pose snap) & settle under gravity (onto floor or occupant)!
                                if occupied:
                                    self._invalid_socket_releases.add((r_obj, s_name))
                                else:
                                    self._invalid_socket_releases.discard((r_obj, s_name))
                                self._zero_free_object_vel(r_obj)
                                for _ in range(settle_ticks):
                                    self.data.qfrc_applied[:] = 0.0
                                    for s_a in ("left", "right"):
                                        for d_i in self._arm_dof_idx[s_a]:
                                            self.data.qfrc_applied[d_i] = self.data.qfrc_bias[d_i]
                                    self._sync_held_objects()
                                    mujoco.mj_step(self.model, self.data)
                                self.data.qfrc_applied[:] = 0.0
                        else:
                            self._zero_free_object_vel(r_obj)
                            for _ in range(settle_ticks):
                                self.data.qfrc_applied[:] = 0.0
                                for s_a in ("left", "right"):
                                    for d_i in self._arm_dof_idx[s_a]:
                                        self.data.qfrc_applied[d_i] = self.data.qfrc_bias[d_i]
                                self._sync_held_objects()
                                mujoco.mj_step(self.model, self.data)
                            self.data.qfrc_applied[:] = 0.0

                # (b) Contact-verified planar obstacle sweep when gripper is in closed-pad mode (<= 6.5 mm) at table height
                elif self._held[side] is None and c_mm <= 6.5 and narrow is None:
                    ee_prev = prev_ee[side]
                    sweep_xy = ee_now[:2] - ee_prev[:2]
                    if float(np.linalg.norm(sweep_xy)) > 0.020 and min(float(ee_now[2]), float(ee_prev[2])) <= 0.075:
                        for o_name, o_spec in self.object_specs.items():
                            if o_spec.static or o_spec.shape in {"socket", "drawer_cabinet"}:
                                continue
                            has_sweep_contact = (o_name in self._step_arm_obj_contacts[side]) or (o_name in inst_arm_contacts[side])
                            if not has_sweep_contact:
                                continue
                            op_pre_m = pre_obj_pos[o_name]
                            op_m, _ = self._body_pos_rot(f"obj_{o_name}")
                            if (
                                abs(float(ee_prev[0] - op_pre_m[0])) <= o_spec.size_m[0] + 0.038
                                and abs(float(ee_prev[1] - op_pre_m[1])) <= o_spec.size_m[1] + 0.038
                                and abs(float(ee_prev[2] - op_pre_m[2])) <= o_spec.size_m[2] + 0.042
                            ):
                                new_xy = op_pre_m[:2] + sweep_xy
                                # Block planar sweeping an outside object through the raised exterior walls of any socket/tray!
                                blocked_by_socket_wall = False
                                obj_bottom_z = float(op_pre_m[2] - o_spec.size_m[2])
                                for s_name, s_spec in self.object_specs.items():
                                    if s_spec.shape != "socket":
                                        continue
                                    sp_m, _ = self._body_pos_rot(f"obj_{s_name}")
                                    was_inside = (
                                        abs(float(op_pre_m[0] - sp_m[0])) <= s_spec.size_m[0]
                                        and abs(float(op_pre_m[1] - sp_m[1])) <= s_spec.size_m[1]
                                    )
                                    if was_inside:
                                        continue
                                    wall_top_z = float(sp_m[2] + s_spec.size_m[2])
                                    if obj_bottom_z < wall_top_z - 0.002:
                                        lim_x = s_spec.size_m[0] + o_spec.size_m[0]
                                        lim_y = s_spec.size_m[1] + o_spec.size_m[1]
                                        for alpha_seg in (0.25, 0.5, 0.75, 1.0):
                                            pt_xy = (1.0 - alpha_seg) * op_pre_m[:2] + alpha_seg * new_xy
                                            if abs(float(pt_xy[0] - sp_m[0])) <= lim_x and abs(float(pt_xy[1] - sp_m[1])) <= lim_y:
                                                blocked_by_socket_wall = True
                                                break
                                    if blocked_by_socket_wall:
                                        break
                                if not blocked_by_socket_wall:
                                    u_sw = sweep_xy / max(1e-6, float(np.linalg.norm(sweep_xy)))
                                    rest_z = max(self.table_z_m + o_spec.size_m[2], min(float(op_pre_m[2]), self.table_z_m + o_spec.size_m[2] + 0.018))
                                    cand_xy = new_xy.copy()
                                    all_arm_bids = self._arm_body_ids["left"] | self._arm_body_ids["right"]
                                    for _ in range(7):
                                        self._set_free_object_pose(o_name, np.array([cand_xy[0], cand_xy[1], rest_z]))
                                        has_arm_pen = False
                                        for ci in range(int(self.data.ncon)):
                                            con = self.data.contact[ci]
                                            if float(con.dist) >= -0.001:
                                                continue
                                            b1 = int(self.model.geom_bodyid[int(con.geom1)])
                                            b2 = int(self.model.geom_bodyid[int(con.geom2)])
                                            if (b1 in all_arm_bids and self._obj_body_to_name.get(b2) == o_name) or (
                                                b2 in all_arm_bids and self._obj_body_to_name.get(b1) == o_name
                                            ):
                                                has_arm_pen = True
                                                break
                                        if not has_arm_pen:
                                            break
                                        cand_xy = cand_xy + u_sw * 0.015
                                    self._zero_free_object_vel(o_name)
                                    for _ in range(15):
                                        self.data.qfrc_applied[:] = 0.0
                                        for s_a in ("left", "right"):
                                            for d_i in self._arm_dof_idx[s_a]:
                                                self.data.qfrc_applied[d_i] = self.data.qfrc_bias[d_i]
                                        mujoco.mj_step(self.model, self.data)
                                    self.data.qfrc_applied[:] = 0.0

                # (c) A verified pinch or a standard enclosing grasp.
                elif self._held[side] is None and c_mm <= 20.0:
                    gid_l, gid_r = self._finger_geom_ids[side]
                    jaw_mid_m = 0.5 * (self.data.geom_xpos[gid_l].copy() + self.data.geom_xpos[gid_r].copy())
                    if narrow is None and drawer_bid >= 0 and cab_name is not None:
                        dh_inst = inst_jaw_contacts[side].get("drawer_handle", set())
                        dh_step = self._step_jaw_contacts[side].get("drawer_handle", set())
                        if self._has_bilateral_enclosing_clamp(side, "drawer_handle", dh_inst, dh_step):
                            hbar_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "geom_drawer_handle_bar")
                            bar_p = (
                                self.data.geom_xpos[hbar_gid].copy()
                                if hbar_gid >= 0
                                else self._body_pos_rot("obj_drawer_handle")[0]
                                + np.array([0.0, -self.object_specs[cab_name].size_m[1] - 0.028, 0.004])
                            )
                            if (
                                float(np.linalg.norm(jaw_mid_m[:2] - bar_p[:2])) <= 0.030
                                and abs(float(jaw_mid_m[2] - bar_p[2])) <= 0.026
                            ):
                                self._attach_object(side, "drawer_handle", "handle")
                                continue

                    for o_name, o_spec in self.object_specs.items():
                        if o_spec.static or o_spec.shape in {"socket", "drawer_cabinet"}:
                            continue
                        if narrow is not None:
                            if o_name != narrow:
                                continue
                        else:
                            jaws = inst_jaw_contacts[side].get(o_name, set())
                            history = self._step_jaw_contacts[side].get(o_name, set())
                            if not self._has_bilateral_enclosing_clamp(side, o_name, jaws, history):
                                continue
                        op_m, R_obj = self._body_pos_rot(f"obj_{o_name}")
                        rel_local = R_obj.T @ (jaw_mid_m - op_m)
                        dx_box = max(0.0, abs(float(rel_local[0])) - o_spec.size_m[0])
                        dy_box = max(0.0, abs(float(rel_local[1])) - o_spec.size_m[1])
                        dz_box = max(0.0, abs(float(rel_local[2])) - o_spec.size_m[2])
                        if math.hypot(dx_box, dy_box) <= 0.028 and dz_box <= 0.018:
                            part = self._infer_closest_grasp_part(o_name, jaw_mid_m)
                            other_h = self._held[other]
                            if (other_h is not None and other_h["obj"] == o_name
                                    and other_h["part"] in ("center", part)):
                                continue
                            self._invalid_socket_releases = {
                                p for p in self._invalid_socket_releases if p[0] != o_name
                            }
                            self._attach_object(side, o_name, part)
                            break
                    # Check immediate dual-arm unbalanced beam topple right upon closing grippers
                    self._sync_held_objects()
                    for o_name, o_spec in self.object_specs.items():
                        if o_spec.shape == "beam" and self.object_tilt_deg(o_name) >= 24.0:
                            for s_drop in ("left", "right"):
                                if self._held[s_drop] and self._held[s_drop]["obj"] == o_name:
                                    self._held[s_drop] = None
                            for _ in range(25):
                                mujoco.mj_step(self.model, self.data)

            for s_tr in ("left", "right"):
                if self._held[s_tr] is not None:
                    interacted_objs.add(str(self._held[s_tr]["obj"]))
                interacted_objs.update(self._step_arm_obj_contacts[s_tr])
            interacted_objs.update(self._stabilized_by.keys())
            cur_arms_step = self.arm_states()
            self.last_exec_trace["step_arms_cm"].append(
                {
                    s_tr: [round(float(v) / 10.0, 1) for v in cur_arms_step[s_tr].position_mm]
                    for s_tr in ("left", "right")
                }
            )
            self.last_exec_trace["interacted_objects"] = sorted(interacted_objs)

            prev_cmd_m = dict(next_targets_m)
            self._last_batch_step_ticks.append(max(1, round((float(self.data.time) - t_wp0) / dt_opt)))

        return executed, None
