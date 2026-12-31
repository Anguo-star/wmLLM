"""Full-rate arm, gripper and base measurements across embodiments."""

from __future__ import annotations

import contextlib
import functools
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from wmllm.paths import ROOT

from ..core import contracts

# Segmentation and validation share one calibrated scale.
FINEART_APERTURE_GRADES = contracts.FINEART_APERTURE_GRADES
FINEART_APERTURE_LIMITS_MM = contracts.FINEART_APERTURE_LIMITS_MM
classify_fineart_aperture_grade = contracts.classify_fineart_aperture_grade
classify_fineart_opening_state = contracts.classify_fineart_opening_state


def _rot4_axis_angles(
    axis: tuple[float, float, float], angles: np.ndarray
) -> np.ndarray:
    """Vectorized `(N, 4, 4)` homogeneous rotation matrices around a fixed unit axis."""
    ax, ay, az = axis
    c = np.cos(angles)
    s = np.sin(angles)
    m = 1.0 - c
    n = len(angles)
    out = np.zeros((n, 4, 4), dtype=np.float64)
    out[:, 0, 0] = c + ax * ax * m
    out[:, 0, 1] = ax * ay * m - az * s
    out[:, 0, 2] = ax * az * m + ay * s
    out[:, 1, 0] = ay * ax * m + az * s
    out[:, 1, 1] = c + ay * ay * m
    out[:, 1, 2] = ay * az * m - ax * s
    out[:, 2, 0] = az * ax * m - ay * s
    out[:, 2, 1] = az * ay * m + ax * s
    out[:, 2, 2] = c + az * az * m
    out[:, 3, 3] = 1.0
    return out


@functools.lru_cache(maxsize=2)
def load_fineart_urdf_chains() -> (
    dict[str, list[tuple[np.ndarray, int | None, tuple[float, float, float] | None]]]
    | None
):
    """Load Trossen dual-arm kinematic chains once from the single-source `configs/real2sim/profiles.json` URDF asset."""
    profiles_file = ROOT / "configs/real2sim/profiles.json"
    if not profiles_file.is_file():
        return None
    profiles = json.loads(profiles_file.read_bytes())
    robot_cfg = (profiles.get("robots") or {}).get("fineart_trossen_v1") or {}
    urdf_rel = robot_cfg.get("urdf")
    if not urdf_rel:
        return None

    candidates: list[Path] = []
    with contextlib.suppress(Exception):
        from wmllm.paths import current_paths

        p = current_paths()
        candidates.extend([p.runtime / "assets" / urdf_rel, p.data_dir / urdf_rel])
    env_rt = os.environ.get("WM_RUNTIME")
    if env_rt:
        candidates.append(Path(env_rt) / "assets" / urdf_rel)

    urdf_path = next((c for c in candidates if c.is_file()), None)
    if urdf_path is None:
        return None

    root_el = ET.parse(urdf_path).getroot()
    joints_by_child = {
        j.find("child").get("link"): j
        for j in root_el.findall("joint")
        if j.find("child") is not None
    }
    joint_index_map: dict[str, int] = {}
    for arm_idx, side in enumerate(("left", "right")):
        arm_jnames = ((robot_cfg.get("arms") or {}).get(side) or {}).get("joints") or ()
        for local_j, jname in enumerate(arm_jnames):
            joint_index_map[str(jname)] = arm_idx * 7 + local_j

    chains: dict[
        str, list[tuple[np.ndarray, int | None, tuple[float, float, float] | None]]
    ] = {}
    for side in ("left", "right"):
        link = str(((robot_cfg.get("arms") or {}).get(side) or {}).get("tip") or "")
        chain: list[
            tuple[np.ndarray, int | None, tuple[float, float, float] | None]
        ] = []
        while link and link in joints_by_child:
            j_el = joints_by_child[link]
            orig_el = j_el.find("origin")
            attrs = {} if orig_el is None else orig_el.attrib
            rx, ry, rz = (float(v) for v in str(attrs.get("rpy", "0 0 0")).split())
            tx, ty, tz = (float(v) for v in str(attrs.get("xyz", "0 0 0")).split())
            origin_mat = (
                _rot4_axis_angles((0.0, 0.0, 1.0), np.array([rz]))[0]
                @ _rot4_axis_angles((0.0, 1.0, 0.0), np.array([ry]))[0]
                @ _rot4_axis_angles((1.0, 0.0, 0.0), np.array([rx]))[0]
            )
            origin_mat[0, 3] = tx
            origin_mat[1, 3] = ty
            origin_mat[2, 3] = tz
            jtype = j_el.get("type")
            idx: int | None = None
            axis: tuple[float, float, float] | None = None
            if jtype in ("revolute", "continuous"):
                jname = str(j_el.get("name") or "")
                if jname in joint_index_map:
                    idx = joint_index_map[jname]
                    ax_el = j_el.find("axis")
                    ax_vals = [
                        float(v)
                        for v in str(
                            "0 0 1" if ax_el is None else ax_el.get("xyz", "0 0 1")
                        ).split()
                    ]
                    axis = (ax_vals[0], ax_vals[1], ax_vals[2])
            chain.append((origin_mat, idx, axis))
            parent_el = j_el.find("parent")
            link = "" if parent_el is None else str(parent_el.get("link") or "")
        chains[side] = list(reversed(chain))
    return chains if ("left" in chains and "right" in chains) else None


def compute_fineart_eef_mm(
    states_14d: np.ndarray, *, load_chains=load_fineart_urdf_chains
) -> np.ndarray | None:
    """Vectorized FineART 14D joint -> `(N, 2, 3)` world end-effector positions in millimeters (`None` if URDF asset absent)."""
    chains = load_chains()
    if chains is None:
        return None
    n = len(states_14d)
    out = np.zeros((n, 2, 3), dtype=np.float64)
    for arm_idx, side in enumerate(("left", "right")):
        pose = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
        for origin_mat, q_idx, axis in chains[side]:
            pose = pose @ origin_mat
            if q_idx is not None and axis is not None:
                pose = pose @ _rot4_axis_angles(axis, states_14d[:, q_idx])
        out[:, arm_idx, :] = pose[:, :3, 3] * 1000.0
    return out


def regular_frame_times(
    times: np.ndarray,
    fps: float,
    *,
    start_frame: int = 0,
    dtype: Any = np.float32,
) -> bool:
    """Validate monotonic timestamps while rescuing long `float32` trajectories (`frame_index / fps`)."""
    if len(times) == 0 or not np.isfinite(times).all():
        return False
    if len(times) == 1:
        return bool(math.isclose(float(times[0]), start_frame / fps, abs_tol=1e-4))
    diffs = np.diff(times)
    if not np.all(diffs > 0):
        return False
    if np.allclose(diffs, 1.0 / fps, atol=2e-5, rtol=0.0) and math.isclose(
        float(times[0]), start_frame / fps, abs_tol=1e-3
    ):
        return True
    grid_f32 = (
        np.arange(start_frame, start_frame + len(times), dtype=np.float64) / fps
    ).astype(dtype)
    if np.array_equal(times.astype(dtype), grid_f32):
        return True
    # Allow 1-ULP float32 tolerance (`<= 1.5e-4s` up to ~3000s recordings)
    grid_f64 = np.arange(start_frame, start_frame + len(times), dtype=np.float64) / fps
    return bool(np.allclose(times, grid_f64, atol=max(1.5e-4, 0.02 / fps), rtol=0.0))


def rpy_to_quat_xyzw(rpy: np.ndarray) -> np.ndarray:
    """Vectorized Roll-Pitch-Yaw (radians) to unit quaternion `(x, y, z, w)`."""
    half = 0.5 * np.asarray(rpy, dtype=np.float64)
    sr, sp, sy = np.sin(half[..., 0]), np.sin(half[..., 1]), np.sin(half[..., 2])
    cr, cp, cy = np.cos(half[..., 0]), np.cos(half[..., 1]), np.cos(half[..., 2])
    q = np.stack(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        axis=-1,
    )
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.divide(q, np.maximum(norm, 1e-12))


def geodesic_quat_deltas_rad(quats_xyzw: np.ndarray) -> np.ndarray:
    """Compute shortest-arc rotation angles `2 * arccos(|<q_t, q_{t-1}>|)` invariant to `q` vs `-q`."""
    q = np.asarray(quats_xyzw, dtype=np.float64)
    if len(q) < 2:
        return np.zeros((0,) + q.shape[1:-1], dtype=np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    unit_q = np.divide(q, np.maximum(norms, 1e-12))
    dots = np.abs(np.sum(unit_q[1:] * unit_q[:-1], axis=-1))
    return 2.0 * np.arccos(np.clip(dots, 0.0, 1.0))


def extract_embodiment_kinematics(
    source_id: str,
    states: np.ndarray,
    timestamps: np.ndarray,
    *,
    fps: float,
    load_chains=load_fineart_urdf_chains,
) -> dict[str, Any]:
    """Extract physically meaningful per-arm translation/joint, geodesic rotation, gripper, and base signals."""
    arr = np.asarray(states, dtype=np.float64)
    t = np.asarray(timestamps, dtype=np.float64)
    n = len(arr)
    if n == 0 or arr.ndim != 2 or len(t) != n:
        raise ValueError("states must be (N, D) matching timestamps (N,)")
    dt = np.diff(t) if n >= 2 else np.zeros(0, dtype=np.float64)
    safe_dt = np.maximum(dt, 0.25 / fps)

    base_quats: np.ndarray | None = None
    joints: np.ndarray | None = None
    pos_mm: np.ndarray | None = None
    z_mm: np.ndarray | None = None
    pos_mm_is_exact_fk = True
    position_unit = "cartesian_mm"
    if source_id == "fineart":
        if arr.shape[1] != 14:
            raise ValueError(f"FineART expects 14D state, got {arr.shape[1]}")
        joints = np.stack([arr[:, 0:6], arr[:, 7:13]], axis=1)  # (N, 2, 6)
        grip = np.stack([arr[:, 6] * 1000.0, arr[:, 13] * 1000.0], axis=1)  # mm
        d_vec = np.diff(joints, axis=0)  # (N-1, 2, 6)
        arm_step = np.linalg.norm(d_vec, axis=-1)  # rad
        rot_step = np.abs(d_vec[:, :, 3:6]).sum(axis=-1)
        arm_names = ("left", "right")
        base_step = np.zeros(max(0, n - 1), dtype=np.float64)
        base_pos = np.zeros((n, 3), dtype=np.float64)
        rot_quats: np.ndarray | None = None
        rot_angles: np.ndarray | None = joints[:, :, 3:6]
        fk_mm = compute_fineart_eef_mm(arr, load_chains=load_chains)
        if fk_mm is not None:
            excursion_pos = fk_mm  # (N, 2, 3) exact mm
            pos_mm = fk_mm
            z_mm = fk_mm[:, :, 2]
            z_proxy = z_mm / 1000.0
            pos_mm_is_exact_fk = True
            position_unit = "cartesian_mm"
        else:
            excursion_pos = (
                joints * 350.0
            )  # excursion-only stillness scale when URDF absent
            pos_mm = None
            z_mm = None
            z_proxy = -joints[:, :, 1] * 0.3
            pos_mm_is_exact_fk = False
            position_unit = "joint_rad"
    elif source_id in ("vifailback", "vifailback_right"):
        # These are measured joints, not the commanded action_eef. There is no
        # calibrated FK or jaw-width model for this recording setup.
        arm_names = ("right",) if source_id == "vifailback_right" else ("left", "right")
        if arr.shape[1] != len(arm_names) * 7:
            raise ValueError("ViFailback expects six joints and one gripper per observed arm")
        q = arr.reshape(n, len(arm_names), 7)
        joints = q[:, :, :6]
        grip = q[:, :, 6]
        d_vec = np.diff(joints, axis=0)
        arm_step = np.linalg.norm(d_vec, axis=-1)
        rot_step = np.abs(d_vec[:, :, 3:6]).sum(axis=-1)
        rot_angles, rot_quats = joints[:, :, 3:6], None
        base_step, base_pos = np.zeros(n - 1), np.zeros((n, 3))
        excursion_pos = joints
        position_unit, pos_mm_is_exact_fk = "joint_rad", False
        z_proxy = None
    elif source_id == "hy_umi":
        if arr.shape[1] != 16:
            raise ValueError(f"HY-UMI expects 16D state, got {arr.shape[1]}")
        reshaped = arr.reshape(n, 2, 8)
        xyz = reshaped[:, :, 0:3]
        quats = reshaped[:, :, 3:7]
        q_norms = np.linalg.norm(quats, axis=-1)
        raw_g = reshaped[:, :, 7]
        if not (
            np.all(np.abs(q_norms - 1.0) < 0.03)
            and np.all((raw_g >= -1.0) & (raw_g <= 91.0))
        ):
            raise ValueError("invalid_hy_quaternion_or_gripper_range")
        grip = 1.0 - np.clip(raw_g, 0.0, 90.0) / 90.0
        d_vec = np.diff(xyz, axis=0)
        arm_step = np.linalg.norm(d_vec, axis=-1)
        rot_step = geodesic_quat_deltas_rad(quats)
        rot_quats = np.divide(quats, np.maximum(q_norms[..., None], 1e-12))
        rot_angles = None
        arm_names = ("left", "right")
        base_step = np.zeros(max(0, n - 1), dtype=np.float64)
        base_pos = np.zeros((n, 3), dtype=np.float64)
        excursion_pos = xyz
        pos_mm = xyz * 1000.0
        z_mm = xyz[:, :, 2] * 1000.0
    elif source_id in ("bridge", "ri_droid", "ri_rh20t"):
        if arr.shape[1] != 7:
            raise ValueError(f"{source_id} expects 7D state, got {arr.shape[1]}")
        xyz = arr[:, None, 0:3]
        quats = rpy_to_quat_xyzw(arr[:, None, 3:6])
        grip = arr[:, None, 6]
        d_vec = np.diff(xyz, axis=0)
        arm_step = np.linalg.norm(d_vec, axis=-1)
        rot_step = geodesic_quat_deltas_rad(quats)
        rot_quats = quats
        rot_angles = None
        arm_names = ("arm",)
        base_step = np.zeros(max(0, n - 1), dtype=np.float64)
        base_pos = np.zeros((n, 3), dtype=np.float64)
        excursion_pos = xyz
        pos_mm = xyz * 1000.0
        z_mm = xyz[:, :, 2] * 1000.0
    elif source_id in ("droid_success", "droid_failure", "droid"):
        if arr.shape[1] != 7:
            raise ValueError(
                f"DROID expects 7D [cartesian(6), gripper(1)], got {arr.shape[1]}"
            )
        xyz = arr[:, None, 0:3]
        quats = rpy_to_quat_xyzw(arr[:, None, 3:6])
        grip = 1.0 - np.clip(arr[:, None, 6], 0.0, 1.0)  # normalized opening in [0, 1]
        d_vec = np.diff(xyz, axis=0)
        arm_step = np.linalg.norm(d_vec, axis=-1)
        rot_step = geodesic_quat_deltas_rad(quats)
        rot_quats = quats
        rot_angles = None
        arm_names = ("arm",)
        base_step = np.zeros(max(0, n - 1), dtype=np.float64)
        base_pos = np.zeros((n, 3), dtype=np.float64)
        excursion_pos = xyz
        pos_mm = xyz * 1000.0
        z_mm = xyz[:, :, 2] * 1000.0
    elif source_id in ("robocasa_atomic", "robocasa_composite", "robocasa"):
        if arr.shape[1] != 16:
            raise ValueError(
                f"RoboCasa expects 16D PandaOmron state, got {arr.shape[1]}"
            )
        base_xyz = arr[:, 0:3]
        base_quat = arr[:, 3:7]
        eef_xyz = arr[:, None, 7:10]
        eef_quat = arr[:, None, 10:14]
        q_norms = np.linalg.norm(eef_quat[:, 0, :], axis=-1)
        b_norms = np.linalg.norm(base_quat, axis=-1)
        if not (
            np.all(np.abs(q_norms - 1.0) < 0.03)
            and np.all(np.abs(b_norms - 1.0) < 0.03)
        ):
            raise ValueError("invalid_robocasa_quaternion")
        grip = (arr[:, 14] - arr[:, 15])[:, None]  # total finger opening in meters
        d_vec = np.diff(eef_xyz, axis=0)
        arm_step = np.linalg.norm(d_vec, axis=-1)
        rot_step = geodesic_quat_deltas_rad(eef_quat)
        rot_quats = np.divide(
            eef_quat,
            np.maximum(np.linalg.norm(eef_quat, axis=-1, keepdims=True), 1e-12),
        )
        base_quats = np.divide(
            base_quat,
            np.maximum(np.linalg.norm(base_quat, axis=-1, keepdims=True), 1e-12),
        )
        rot_angles = None
        base_trans = np.linalg.norm(np.diff(base_xyz, axis=0), axis=-1)
        base_rot = geodesic_quat_deltas_rad(base_quat)
        base_step = base_trans + 0.25 * base_rot
        arm_names = ("arm",)
        base_pos = base_xyz
        excursion_pos = eef_xyz
        pos_mm = eef_xyz * 1000.0
        z_mm = eef_xyz[:, :, 2] * 1000.0
    else:
        raise ValueError(f"Unsupported source_id for kinematics: {source_id!r}")

    arm_speed = arm_step / safe_dt[:, None] if n >= 2 else np.zeros((0, len(arm_names)))
    rot_speed = rot_step / safe_dt[:, None] if n >= 2 else np.zeros((0, len(arm_names)))
    base_speed = base_step / safe_dt if n >= 2 else np.zeros(0)
    grip_delta = np.diff(grip, axis=0) if n >= 2 else np.zeros((0, len(arm_names)))
    if z_mm is not None and source_id != "fineart":
        z_proxy = z_mm / 1000.0

    base_yaw = None
    if base_quats is not None:
        x, y, z, w = base_quats.T
        base_yaw = np.unwrap(np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)))

    return {
        "base_yaw_rad": base_yaw,
        "arm_names": arm_names,
        "dt": dt,
        "arm_step": arm_step,
        "arm_speed": arm_speed,
        "rot_step": rot_step,
        "rot_speed": rot_speed,
        "rot_quats": rot_quats,
        "rot_angles": rot_angles,
        "base_step": base_step,
        "base_speed": base_speed,
        "base_pos": base_pos,
        "base_quats": base_quats,
        "excursion_pos": excursion_pos,
        "pos_mm": pos_mm,
        "pos_mm_is_exact_fk": pos_mm_is_exact_fk,
        "position_unit": position_unit,
        "joints": joints,
        "grip": grip,
        "grip_delta": grip_delta,
        "d_vec": d_vec,
        "z_mm": z_mm,
        "z_proxy": z_proxy,
    }


def trajectory_kinematics(source_id: str, trajectory: dict, *, fps: float) -> dict:
    """Respect a pre-trimmed HY opening while retaining native Lance frame numbers."""
    states, times = trajectory["states"], trajectory["timestamps"]
    spans = trajectory.get("valid_spans") or []
    start = 0
    if source_id == "hy_umi" and len(spans) == 1 and spans[0][1] == len(states):
        start = spans[0][0]
        if not 0 <= start < len(states):
            raise ValueError("Invalid HY observation prefix")
    kin = extract_embodiment_kinematics(source_id, states[start:], times[start:], fps=fps)
    if start:
        # No measurement exists before start. Keep these cells out of the
        # evidence. Zero increments give no contribution to rolling path sums.
        for name, values in kin.items():
            if isinstance(values, np.ndarray):
                delta = len(values) == len(states) - start - 1
                padding = [(start, 0)] + [(0, 0)] * (values.ndim - 1)
                kin[name] = np.pad(values, padding, constant_values=0 if delta else np.nan)
        kin["dt"] = np.diff(times)
        kin["valid_from"] = start
    return kin


def extract_prominent_gripper_pivots(g_arr: np.ndarray, prom_thr: float) -> list[int]:
    """Extract linear-time 1D piecewise-monotonic turning points separated by `>= prom_thr`."""
    g = np.asarray(g_arr, dtype=np.float64).reshape(-1)
    m = len(g)
    if m < 2 or prom_thr <= 0.0 or float(g.max() - g.min()) < prom_thr:
        return [0, m - 1] if m >= 2 else [0]
    pivots: list[int] = []
    low_i = 0
    high_i = 0
    trend = 0
    for i in range(1, m):
        val = float(g[i])
        if trend == 0:
            if val <= float(g[low_i]):
                low_i = i
            if val >= float(g[high_i]):
                high_i = i
            if val - float(g[low_i]) >= prom_thr and low_i < i:
                pivots.append(low_i)
                trend = 1
                high_i = i
            elif float(g[high_i]) - val >= prom_thr and high_i < i:
                pivots.append(high_i)
                trend = -1
                low_i = i
        elif trend == 1:
            if val >= float(g[high_i]):
                high_i = i
            elif float(g[high_i]) - val >= prom_thr:
                pivots.append(high_i)
                trend = -1
                low_i = i
        else:
            if val <= float(g[low_i]):
                low_i = i
            elif val - float(g[low_i]) >= prom_thr:
                pivots.append(low_i)
                trend = 1
                high_i = i
    if trend == 1 and (not pivots or pivots[-1] != high_i):
        pivots.append(high_i)
    elif trend == -1 and (not pivots or pivots[-1] != low_i):
        pivots.append(low_i)
    return pivots
