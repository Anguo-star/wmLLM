"""Track A offline FineART environment backend & pure objective kinematic measurements.

Computes strictly parameter-free, industry-standard physical quantities between a
predicted ActionBatch and an expert reference ActionBatch:
  - Translation: 1-Step L2 (mm), Chunk ADE (mm), Chunk FDE (mm), Zero-Motion ADE (mm),
    and 3D Direction Cosine Similarity.
  - Orientation: Exact SO(3) Geodesic Angular Error (1-Step / Chunk ADE / Chunk FDE, deg)
    under protocol-defined world-axis roll -> pitch -> yaw composition.
  - Gripper & Bimanual: 1-Step / Chunk ADE / Chunk FDE L1 (mm), Open/Close/Hold 3-state
    classification pairs, Active-Arm exact/per-arm accuracy, and [0, 44] mm carriage bounds.

All RL reward shaping and gating live exclusively in `wmllm.reward`.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.api.types import (
    ActionBatch,
    ArmState,
    CameraFrame,
    Observation,
    ParsedCommand,
    StepOutcome,
    TaskSpec,
    ThinkMode,
)
from wmllm.dataset.fineart_fast import CAMERAS

try:
    from wmllm.dataset.fineart_fast import resolve_fineart_local_path as _resolve_fineart_local_path
except ImportError:  # pragma: no cover
    _resolve_fineart_local_path = None

from .registry import register_env_backend

_WORD_RE = re.compile(r"[a-z0-9]+")
_ARMS = ("left", "right")
_CARRIAGE_MIN_MM = 0.0
_CARRIAGE_MAX_MM = 44.0
_Mat3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]
_IDENTITY3: _Mat3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


def _matmul3(a: _Mat3, b: _Mat3) -> _Mat3:
    return tuple(  # type: ignore[return-value]
        tuple(
            a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]
            for j in range(3)
        )
        for i in range(3)
    )


def _rot_matrix_rpy_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> _Mat3:
    """Compose world-axis rotations applied in written order: roll (X) -> pitch (Y) -> yaw (Z)."""
    rx = math.radians(roll_deg)
    ry = math.radians(pitch_deg)
    rz = math.radians(yaw_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return (
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )


def _so3_geodesic_deg(r_a: _Mat3, r_b: _Mat3) -> float:
    """Exact geodesic angle in [0, 180] deg between two 3D rotation matrices."""
    trace = sum(r_a[i][j] * r_b[i][j] for i in range(3) for j in range(3))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    return math.degrees(math.acos(cos_theta))


def _slerp_from_identity_mat(r_end: _Mat3, alpha: float) -> _Mat3:
    """Singularity-free axis-angle interpolation on SO(3) across [0, 180] deg."""
    if alpha <= 0.0:
        return _IDENTITY3
    if alpha >= 1.0:
        return r_end
    angle_rad = math.radians(_so3_geodesic_deg(_IDENTITY3, r_end))
    if angle_rad < 1e-7:
        return _IDENTITY3
    denom = 2.0 * math.sin(angle_rad)
    if abs(denom) >= 1e-5:
        ux = (r_end[2][1] - r_end[1][2]) / denom
        uy = (r_end[0][2] - r_end[2][0]) / denom
        uz = (r_end[1][0] - r_end[0][1]) / denom
    else:
        # Near pi (180 deg): R = 2 u u^T - I, extract unit axis from largest diagonal column
        d0 = max(0.0, (r_end[0][0] + 1.0) * 0.5)
        d1 = max(0.0, (r_end[1][1] + 1.0) * 0.5)
        d2 = max(0.0, (r_end[2][2] + 1.0) * 0.5)
        if d0 >= d1 and d0 >= d2:
            ux = math.sqrt(d0)
            uy = r_end[0][1] / (2.0 * ux) if ux > 1e-7 else 0.0
            uz = r_end[0][2] / (2.0 * ux) if ux > 1e-7 else 0.0
        elif d1 >= d0 and d1 >= d2:
            uy = math.sqrt(d1)
            ux = r_end[0][1] / (2.0 * uy) if uy > 1e-7 else 0.0
            uz = r_end[1][2] / (2.0 * uy) if uy > 1e-7 else 0.0
        else:
            uz = math.sqrt(d2)
            ux = r_end[0][2] / (2.0 * uz) if uz > 1e-7 else 0.0
            uy = r_end[1][2] / (2.0 * uz) if uz > 1e-7 else 0.0
    norm_u = math.sqrt(ux * ux + uy * uy + uz * uz)
    if norm_u < 1e-7:
        return _IDENTITY3
    ux, uy, uz = ux / norm_u, uy / norm_u, uz / norm_u
    theta = alpha * angle_rad
    c = math.cos(theta)
    s = math.sin(theta)
    v = 1.0 - c
    return (
        (ux * ux * v + c, ux * uy * v - uz * s, ux * uz * v + uy * s),
        (uy * ux * v + uz * s, uy * uy * v + c, uy * uz * v - ux * s),
        (uz * ux * v - uy * s, uz * uy * v + ux * s, uz * uz * v + c),
    )


def _transpose3(r: _Mat3) -> _Mat3:
    return (
        (r[0][0], r[1][0], r[2][0]),
        (r[0][1], r[1][1], r[2][1]),
        (r[0][2], r[1][2], r[2][2]),
    )


def _interp_rot_curve(curve: Sequence[_Mat3], u: float) -> _Mat3:
    n_seg = len(curve) - 1
    scaled = max(0.0, min(float(n_seg), u * n_seg))
    lo = int(math.floor(scaled))
    hi = min(n_seg, lo + 1)
    if lo == hi:
        return curve[lo]
    alpha = scaled - lo
    r_rel = _matmul3(curve[hi], _transpose3(curve[lo]))
    return _matmul3(_slerp_from_identity_mat(r_rel, alpha), curve[lo])


def _step_vector(
    commands: tuple[ParsedCommand, ...],
) -> tuple[float, float, float, float, float, float, float, bool]:
    """Return (dx_mm, dy_mm, dz_mm, droll_deg, dpitch_deg, dyaw_deg, dgrip_mm, is_wait)."""
    dx = dy = dz = droll = dpitch = dyaw = dgrip = 0.0
    is_wait = False
    for cmd in commands:
        if cmd.kind == "wait":
            is_wait = True
        elif cmd.kind == "move":
            if cmd.axis == "x":
                dx += cmd.value
            elif cmd.axis == "y":
                dy += cmd.value
            elif cmd.axis == "z":
                dz += cmd.value
        elif cmd.kind == "rotate":
            if cmd.axis == "roll":
                droll += cmd.value
            elif cmd.axis == "pitch":
                dpitch += cmd.value
            elif cmd.axis == "yaw":
                dyaw += cmd.value
        elif cmd.kind == "grip":
            dgrip += cmd.value
    return dx, dy, dz, droll, dpitch, dyaw, dgrip, is_wait


def _arm_trajectory(
    steps: tuple[dict[str, tuple[ParsedCommand, ...]], ...], arm: str
) -> dict[str, Any]:
    """Roll out cumulative position, SO(3) rotation, and gripper curves for one arm."""
    cx = cy = cz = cg = 0.0
    r_cum = _IDENTITY3
    all_wait = True
    pos_curve: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    grip_curve: list[float] = [0.0]
    rot_curve: list[_Mat3] = [_IDENTITY3]
    step_grips: list[float] = []

    for step in steps:
        sx, sy, sz, sr, sp, syw, sg, is_wait = _step_vector(step[arm])
        cx += sx
        cy += sy
        cz += sz
        cg += sg
        r_step = _rot_matrix_rpy_deg(sr, sp, syw)
        r_cum = _matmul3(r_step, r_cum)
        if not is_wait:
            all_wait = False
        pos_curve.append((cx, cy, cz))
        grip_curve.append(cg)
        rot_curve.append(r_cum)
        step_grips.append(sg)

    return {
        "fde_pos": (cx, cy, cz),
        "fde_rot": r_cum,
        "fde_grip": cg,
        "first_pos": pos_curve[1],
        "first_rot": rot_curve[1],
        "first_grip": grip_curve[1],
        "pos_curve": pos_curve,
        "rot_curve": rot_curve,
        "grip_curve": grip_curve,
        "step_grips": step_grips,
        "all_wait": all_wait,
    }


def _interp_pos_curve(
    curve: Sequence[tuple[float, float, float]], u: float
) -> tuple[float, float, float]:
    n_seg = len(curve) - 1
    scaled = max(0.0, min(float(n_seg), u * n_seg))
    lo = int(math.floor(scaled))
    hi = min(n_seg, lo + 1)
    if lo == hi:
        return curve[lo]
    alpha = scaled - lo
    p0, p1 = curve[lo], curve[hi]
    return (
        p0[0] + alpha * (p1[0] - p0[0]),
        p0[1] + alpha * (p1[1] - p0[1]),
        p0[2] + alpha * (p1[2] - p0[2]),
    )


def _interp_scalar_curve(curve: Sequence[float], u: float) -> float:
    n_seg = len(curve) - 1
    scaled = max(0.0, min(float(n_seg), u * n_seg))
    lo = int(math.floor(scaled))
    hi = min(n_seg, lo + 1)
    if lo == hi:
        return curve[lo]
    alpha = scaled - lo
    return curve[lo] + alpha * (curve[hi] - curve[lo])


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _norm3(v: tuple[float, float, float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _cos_sim3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float | None:
    nb = _norm3(b)
    if nb < 1.0:
        return None
    na = _norm3(a)
    if na < 1e-6:
        return 0.0
    dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    return max(-1.0, min(1.0, dot / (na * nb)))


def _sign_class(delta_mm: float, *, deadzone_mm: float = 0.25) -> int:
    if delta_mm > deadzone_mm:
        return 1
    if delta_mm < -deadzone_mm:
        return -1
    return 0


def _sign_label(sign: int) -> str:
    if sign > 0:
        return "open"
    if sign < 0:
        return "close"
    return "hold"


def _token_f1(pred: str | None, ref: str | None) -> float | None:
    if ref is None or not ref.strip():
        return None
    if pred is None or not pred.strip():
        return 0.0
    pred_tokens = set(_WORD_RE.findall(pred.lower()))
    ref_tokens = set(_WORD_RE.findall(ref.lower()))
    if not ref_tokens:
        return None
    if not pred_tokens:
        return 0.0
    overlap = len(pred_tokens & ref_tokens)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def compute_fineart_offline_metrics(
    predicted: ActionBatch,
    reference: ActionBatch,
    initial_arms: dict[str, ArmState],
) -> dict[str, Any]:
    """Compute strictly parameter-free physical trajectory, orientation, and gripper errors."""
    pred_n = len(predicted.steps)
    ref_n = len(reference.steps)
    step_count_diff = abs(pred_n - ref_n)
    num_knots = max(pred_n, ref_n, 1)

    first_pos_errs: list[float] = []
    ade_pos_errs: list[float] = []
    fde_pos_errs: list[float] = []
    zero_ade_pos_errs: list[float] = []

    first_rot_errs: list[float] = []
    ade_rot_errs: list[float] = []
    fde_rot_errs: list[float] = []
    zero_ade_rot_errs: list[float] = []

    first_grip_errs: list[float] = []
    ade_grip_errs: list[float] = []
    fde_grip_errs: list[float] = []
    zero_ade_grip_errs: list[float] = []

    grip_dir_matches: list[float] = []
    grip_intent_matches: list[bool] = []
    grip_sign_pairs: dict[str, dict[str, str]] = {}
    activity_matches: list[float] = []
    active_cos_sims: list[float] = []
    active_arm_ades: list[float] = []
    carriage_in_bounds = True
    pred_all_wait = True
    ref_all_wait = True

    for arm in _ARMS:
        p_traj = _arm_trajectory(predicted.steps, arm)
        r_traj = _arm_trajectory(reference.steps, arm)
        if not p_traj["all_wait"]:
            pred_all_wait = False
        if not r_traj["all_wait"]:
            ref_all_wait = False

        # 1. Translation: 1-Step L2, Chunk ADE, Chunk FDE, and Zero-Motion ADE (mm)
        first_pos_errs.append(_dist3(p_traj["first_pos"], r_traj["first_pos"]))
        fde_pos_errs.append(_dist3(p_traj["fde_pos"], r_traj["fde_pos"]))
        knot_pos = [
            _dist3(
                _interp_pos_curve(p_traj["pos_curve"], k / num_knots),
                _interp_pos_curve(r_traj["pos_curve"], k / num_knots),
            )
            for k in range(1, num_knots + 1)
        ]
        arm_ade_pos = sum(knot_pos) / len(knot_pos)
        ade_pos_errs.append(arm_ade_pos)
        if not r_traj["all_wait"]:
            active_arm_ades.append(arm_ade_pos)
        zero_knot_pos = [
            _norm3(_interp_pos_curve(r_traj["pos_curve"], k / num_knots))
            for k in range(1, num_knots + 1)
        ]
        zero_ade_pos_errs.append(sum(zero_knot_pos) / len(zero_knot_pos))

        cos_sim = _cos_sim3(p_traj["fde_pos"], r_traj["fde_pos"])
        if cos_sim is not None:
            active_cos_sims.append(cos_sim)

        # 2. Rotation: Exact SO(3) Geodesic Error (1-Step, Chunk ADE, Chunk FDE, Zero-Motion ADE, deg)
        first_rot_errs.append(_so3_geodesic_deg(p_traj["first_rot"], r_traj["first_rot"]))
        fde_rot_errs.append(_so3_geodesic_deg(p_traj["fde_rot"], r_traj["fde_rot"]))
        knot_rot = [
            _so3_geodesic_deg(
                _interp_rot_curve(p_traj["rot_curve"], k / num_knots),
                _interp_rot_curve(r_traj["rot_curve"], k / num_knots),
            )
            for k in range(1, num_knots + 1)
        ]
        ade_rot_errs.append(sum(knot_rot) / len(knot_rot))
        zero_knot_rot = [
            _so3_geodesic_deg(_IDENTITY3, _interp_rot_curve(r_traj["rot_curve"], k / num_knots))
            for k in range(1, num_knots + 1)
        ]
        zero_ade_rot_errs.append(sum(zero_knot_rot) / len(zero_knot_rot))

        # 3. Gripper: 1-Step L1, Chunk ADE, Chunk FDE, Zero-Motion ADE (mm) & 3-state open/close/hold
        first_grip_errs.append(abs(p_traj["first_grip"] - r_traj["first_grip"]))
        fde_grip_errs.append(abs(p_traj["fde_grip"] - r_traj["fde_grip"]))
        knot_grip = [
            abs(
                _interp_scalar_curve(p_traj["grip_curve"], k / num_knots)
                - _interp_scalar_curve(r_traj["grip_curve"], k / num_knots)
            )
            for k in range(1, num_knots + 1)
        ]
        ade_grip_errs.append(sum(knot_grip) / len(knot_grip))
        zero_knot_grip = [
            abs(_interp_scalar_curve(r_traj["grip_curve"], k / num_knots))
            for k in range(1, num_knots + 1)
        ]
        zero_ade_grip_errs.append(sum(zero_knot_grip) / len(zero_knot_grip))

        p_sign = _sign_class(p_traj["fde_grip"])
        r_sign = _sign_class(r_traj["fde_grip"])
        grip_dir_matches.append(1.0 if p_sign == r_sign else 0.0)
        # Avoid discontinuous deadzone cliff when pred and ref are within 0.50 mm of each other
        grip_intent_matches.append(
            p_sign == r_sign or abs(p_traj["fde_grip"] - r_traj["fde_grip"]) <= 0.50
        )
        grip_sign_pairs[arm] = {"pred": _sign_label(p_sign), "ref": _sign_label(r_sign)}
        activity_matches.append(1.0 if p_traj["all_wait"] == r_traj["all_wait"] else 0.0)

        # 4. Physical gripper carriage range check [0, 44] mm (+/- 1mm FK noise margin)
        carriage = initial_arms[arm].carriage_mm
        for sg in p_traj["step_grips"]:
            carriage += sg
            if sg != 0.0 and (
                carriage < _CARRIAGE_MIN_MM - 1.0 or carriage > _CARRIAGE_MAX_MM + 1.0
            ):
                carriage_in_bounds = False

    first_pos_l2_mm = sum(first_pos_errs) / len(_ARMS)
    chunk_pos_ade_mm = sum(ade_pos_errs) / len(_ARMS)
    chunk_pos_fde_mm = sum(fde_pos_errs) / len(_ARMS)
    zero_pos_ade_mm = sum(zero_ade_pos_errs) / len(_ARMS)

    first_rot_so3_deg = sum(first_rot_errs) / len(_ARMS)
    chunk_rot_so3_ade_deg = sum(ade_rot_errs) / len(_ARMS)
    chunk_rot_so3_fde_deg = sum(fde_rot_errs) / len(_ARMS)
    zero_rot_so3_ade_deg = sum(zero_ade_rot_errs) / len(_ARMS)

    first_grip_l1_mm = sum(first_grip_errs) / len(_ARMS)
    chunk_grip_ade_mm = sum(ade_grip_errs) / len(_ARMS)
    chunk_grip_fde_mm = sum(fde_grip_errs) / len(_ARMS)
    zero_grip_ade_mm = sum(zero_ade_grip_errs) / len(_ARMS)

    active_arm_accuracy = sum(activity_matches) / len(_ARMS)
    active_arm_exact = all(m == 1.0 for m in activity_matches)
    grip_sign_accuracy = sum(grip_dir_matches) / len(_ARMS)
    grip_action_exact = all(m == 1.0 for m in grip_dir_matches)
    grip_intent_ok = all(grip_intent_matches)
    progress_f1 = _token_f1(predicted.progress, reference.progress)

    return {
        "evaluated": True,
        "carriage_in_bounds": carriage_in_bounds,
        "pred_steps": pred_n,
        "ref_steps": ref_n,
        "step_count_diff": step_count_diff,
        "active_arm_exact": active_arm_exact,
        "active_arm_accuracy": round(active_arm_accuracy, 6),
        "zero_motion_collapse": pred_all_wait and not ref_all_wait,
        "first_pos_l2_mm": round(first_pos_l2_mm, 4),
        "chunk_pos_ade_mm": round(chunk_pos_ade_mm, 4),
        "active_arm_pos_ade_mm": (
            round(sum(active_arm_ades) / len(active_arm_ades), 4)
            if active_arm_ades
            else round(chunk_pos_ade_mm, 4)
        ),
        "chunk_pos_fde_mm": round(chunk_pos_fde_mm, 4),
        "zero_pos_ade_mm": round(zero_pos_ade_mm, 4),
        "active_dir_cos_sim": (
            round(sum(active_cos_sims) / len(active_cos_sims), 6)
            if active_cos_sims
            else None
        ),
        "first_rot_so3_deg": round(first_rot_so3_deg, 4),
        "chunk_rot_so3_ade_deg": round(chunk_rot_so3_ade_deg, 4),
        "chunk_rot_so3_fde_deg": round(chunk_rot_so3_fde_deg, 4),
        "zero_rot_so3_ade_deg": round(zero_rot_so3_ade_deg, 4),
        "first_grip_l1_mm": round(first_grip_l1_mm, 4),
        "chunk_grip_ade_mm": round(chunk_grip_ade_mm, 4),
        "chunk_grip_fde_mm": round(chunk_grip_fde_mm, 4),
        "zero_grip_ade_mm": round(zero_grip_ade_mm, 4),
        "grip_action_exact": grip_action_exact,
        "grip_intent_ok": grip_intent_ok,
        "grip_sign_accuracy": round(grip_sign_accuracy, 6),
        "grip_sign_pairs": grip_sign_pairs,
        "progress_token_f1": None if progress_f1 is None else round(progress_f1, 6),
    }


def _arm_state_from_dict(raw: dict[str, Any]) -> ArmState:
    if "position_mm" in raw:
        pos = tuple(float(v) for v in raw["position_mm"])
    elif "position_cm" in raw:
        pos = tuple(float(Decimal(str(v)) * Decimal(10)) for v in raw["position_cm"])
    else:
        raise ValueError(f"Arm state missing position_mm/position_cm: {raw!r}")
    quat = tuple(float(v) for v in raw["quaternion_xyzw"])
    carriage = float(raw["carriage_mm"])
    return ArmState(
        position_mm=(pos[0], pos[1], pos[2]),
        quaternion_xyzw=(quat[0], quat[1], quat[2], quat[3]),
        carriage_mm=carriage,
    )


def _frames_from_task(init_kwargs: dict[str, Any]) -> tuple[CameraFrame, ...]:
    raw_images = init_kwargs.get("images")
    if not isinstance(raw_images, list) or len(raw_images) != len(CAMERAS):
        raise ValueError(
            f"offline_fineart task requires init_kwargs['images'] with {len(CAMERAS)} entries"
        )
    frames: list[CameraFrame] = []
    for (cam_name, _), item in zip(CAMERAS, raw_images):
        if isinstance(item, str):
            frames.append(CameraFrame(camera=cam_name, path=item))
        elif isinstance(item, dict):
            frames.append(
                CameraFrame(
                    camera=str(item.get("camera", cam_name)),
                    path=item.get("path"),
                    image_base64=item.get("image_base64"),
                    mime_type=str(item.get("mime_type", "image/jpeg")),
                )
            )
        else:
            raise ValueError(f"Unsupported image spec for {cam_name!r}: {item!r}")
    return tuple(frames)


class OfflineFineARTEnvBackend:
    """1-turn offline environment backend returning objective physical measurements."""

    name = "offline_fineart"

    def __init__(self) -> None:
        self._obs: Observation | None = None
        self._reference: ActionBatch | None = None
        self._privileged: dict[str, Any] = {}

    def reset(self, task: TaskSpec) -> Observation:
        kwargs = task.init_kwargs
        raw_state = kwargs.get("state")
        if not isinstance(raw_state, dict) or not {"left", "right"} <= set(raw_state):
            raise ValueError("offline_fineart task requires init_kwargs['state'] with left/right arms")
        arms = {arm: _arm_state_from_dict(raw_state[arm]) for arm in _ARMS}
        frames = _frames_from_task(kwargs)

        ref_raw = kwargs.get("reference_response")
        if isinstance(ref_raw, dict):
            ref_text = json.dumps(ref_raw, ensure_ascii=False, separators=(",", ":"))
        elif isinstance(ref_raw, str) and ref_raw.strip():
            ref_text = ref_raw
        else:
            raise ValueError("offline_fineart task requires init_kwargs['reference_response']")

        ref_unit = str(kwargs.get("source_position_unit", "mm"))
        ref_protocol = FineARTEeDeltaProtocol(
            position_unit=ref_unit,
            max_steps_per_turn=16,
            max_move_mm=2000.0,
            max_rotate_deg=360.0,
            max_grip_delta_mm=100.0,
        )
        self._reference = ref_protocol.parse_response(ref_text, think_mode=ThinkMode.FAST)
        control = kwargs.get("control")
        self._obs = Observation(
            step_index=0,
            frames=frames,
            arms=arms,
            control=dict(control) if isinstance(control, dict) else None,
        )
        self._privileged = {"evaluated": False}
        return self._obs

    def step(self, action: ActionBatch) -> StepOutcome:
        if self._obs is None or self._reference is None:
            raise RuntimeError("OfflineFineARTEnvBackend.step() called before reset()")
        metrics = compute_fineart_offline_metrics(
            action,
            self._reference,
            self._obs.arms,
        )
        self._privileged = metrics
        exec_error = (
            None
            if metrics["carriage_in_bounds"]
            else "Predicted gripper delta exceeds [0, 44] mm carriage range."
        )
        feedback = (
            f"Offline physical delta: ade_pos={metrics['chunk_pos_ade_mm']:.2f}mm, "
            f"ade_rot={metrics['chunk_rot_so3_ade_deg']:.2f}deg, "
            f"ade_grip={metrics['chunk_grip_ade_mm']:.2f}mm, "
            f"steps={metrics['pred_steps']}/{metrics['ref_steps']}."
        )
        return StepOutcome(
            observation=self._obs,
            executed_steps=len(action.steps),
            terminated=True,
            truncated=False,
            success=None,
            execution_error=exec_error,
            feedback=feedback,
            info=metrics,
        )

    def privileged_state(self) -> dict[str, Any]:
        return dict(self._privileged)

    def close(self) -> None:
        return None


def discover_fineart_robot_prompt(
    manifest_path: str | Path | None = None,
    tasks: Sequence[TaskSpec | dict[str, Any]] = (),
    explicit_prompt_file: str | Path | None = None,
    *,
    fallback_canonical: bool = False,
) -> str | None:
    """Auto-discover FineART `system_prompt.txt` across eval and RL manifests."""
    if explicit_prompt_file:
        p = Path(explicit_prompt_file)
        if p.is_file():
            return p.read_text(encoding="utf-8")
        raise FileNotFoundError(f"Robot prompt file not found: {p}")

    if manifest_path:
        m_path = Path(manifest_path)
        meta_path = m_path.with_name("summary.json")
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                direct_sp = meta.get("system_prompt_path")
                if direct_sp and Path(direct_sp).is_file():
                    return Path(direct_sp).read_text(encoding="utf-8")
                for split_key in ("val", "train"):
                    sp = (meta.get(split_key) or {}).get("system_prompt_path")
                    if sp and Path(sp).is_file():
                        return Path(sp).read_text(encoding="utf-8")
            except Exception:
                pass

    for item in list(tasks)[:4]:
        meta_dict = item.metadata if isinstance(item, TaskSpec) else (item.get("metadata") or {})
        direct_prompt_path = meta_dict.get("robot_prompt_file")
        if direct_prompt_path and Path(str(direct_prompt_path)).is_file():
            return Path(str(direct_prompt_path)).read_text(encoding="utf-8")
        shard_str = meta_dict.get("source_shard")
        if not shard_str:
            continue
        shard = Path(str(shard_str))
        candidates = [shard.with_name("system_prompt.txt")]
        candidates.extend(
            shard.parents[idx] / "system_prompt.txt"
            for idx in range(min(3, len(shard.parents)))
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate.read_text(encoding="utf-8")

    if fallback_canonical:
        wm_root = Path(__file__).resolve().parents[2]
        canonical = (
            wm_root
            / "configs"
            / "protocols"
            / "action"
            / "ee_delta_mm_deg_v3"
            / "fineart_trossen"
            / "system_prompt.txt"
        )
        if canonical.is_file():
            return canonical.read_text(encoding="utf-8")
    return None


def convert_fineart_reference_to_unit(
    reference_response: str | dict[str, Any],
    *,
    source_unit: str = "mm",
    target_unit: str = "cm",
) -> str:
    """Convert a FineART reference JSON action string between `mm` and `cm`."""
    obj = (
        json.loads(reference_response)
        if isinstance(reference_response, str)
        else json.loads(json.dumps(reference_response))
    )
    if source_unit == target_unit:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if (source_unit, target_unit) == ("mm", "cm"):
        scale, decimals = Decimal("0.1"), 2
    elif (source_unit, target_unit) == ("cm", "mm"):
        scale, decimals = Decimal("10"), 1
    else:
        raise ValueError(f"Unsupported unit conversion: {source_unit!r} -> {target_unit!r}")

    for step in obj["steps"]:
        for arm, cmds in step.items():
            converted_cmds: list[str] = []
            for cmd in cmds:
                if isinstance(cmd, str) and cmd.startswith("move "):
                    head, raw_val = cmd.rsplit(" ", 1)
                    scaled = Decimal(raw_val) * scale
                    converted_cmds.append(f"{head} {scaled:+.{decimals}f}")
                else:
                    converted_cmds.append(cmd)
            step[arm] = converted_cmds
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def map_fineart_data_path(path: str | Path, data_root: str | Path | None) -> str:
    """Remap recorded FineART data paths onto the active local mount root."""
    p = Path(path)
    if data_root is None:
        return str(p)
    if _resolve_fineart_local_path is not None:
        return str(_resolve_fineart_local_path(p, Path(data_root)))
    root = Path(data_root)
    for index, component in enumerate(p.parts[:-1]):
        if component in {"wm_share", "ag_data"} and p.parts[index + 1] == "data":
            return str(root.joinpath(*p.parts[index + 2 :]))
    return str(p)


def task_spec_from_fineart_row(
    row: dict[str, Any],
    *,
    task_id: str = "fineart_sample",
    anchor_dir: str | Path | None = None,
    data_root: str | Path | None = None,
    map_path: Callable[[str | Path], str] | None = None,
    source_position_unit: str = "mm",
    metadata: dict[str, Any] | None = None,
) -> TaskSpec:
    """Convert one prepared FineART FAST JSONL row into a Track A TaskSpec."""
    messages = row["messages"]
    user_text = str(messages[-2]["content"])
    assistant_text = str(messages[-1]["content"])
    json_start = user_text.index("{")
    payload = json.loads(user_text[json_start:])

    images_raw = row["images"]
    resolved_anchor = anchor_dir if anchor_dir is not None else data_root
    if map_path is not None:
        images = [map_path(item) for item in images_raw]
    elif resolved_anchor is not None:
        images = [map_fineart_data_path(item, resolved_anchor) for item in images_raw]
    else:
        images = [str(item) for item in images_raw]

    init_kwargs: dict[str, Any] = {
        "images": images,
        "state": payload["state"],
        "reference_response": assistant_text,
        "source_position_unit": source_position_unit,
    }
    if "control" in payload:
        init_kwargs["control"] = payload["control"]
    return TaskSpec(
        task_id=task_id,
        instruction=str(payload["task"]),
        env_name="offline_fineart",
        init_kwargs=init_kwargs,
        metadata=dict(metadata or {}),
    )


register_env_backend("offline_fineart", OfflineFineARTEnvBackend)
