"""Track A (offline deterministic RLVR) environment backend for FineART FAST rows.

Evaluates a single-turn policy action batch against a verified ground-truth
FineART reference response using deterministic kinematic, numerical, gripper,
activity, and optional progress verification — zero simulator dependencies.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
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

from .registry import register_env_backend

_WORD_RE = re.compile(r"[a-z0-9]+")
_ARMS = ("left", "right")
_CARRIAGE_MIN_MM = 0.0
_CARRIAGE_MAX_MM = 44.0


def _step_vector(commands: tuple[ParsedCommand, ...]) -> tuple[float, float, float, float, float, float, float, bool]:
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


def _sum_arm_vectors(
    steps: tuple[dict[str, tuple[ParsedCommand, ...]], ...], arm: str
) -> tuple[float, float, float, float, float, float, float, bool]:
    dx = dy = dz = droll = dpitch = dyaw = dgrip = 0.0
    all_wait = True
    for step in steps:
        sx, sy, sz, sr, sp, syw, sg, is_wait = _step_vector(step[arm])
        dx += sx
        dy += sy
        dz += sz
        droll += sr
        dpitch += sp
        dyaw += syw
        dgrip += sg
        if not is_wait:
            all_wait = False
    return dx, dy, dz, droll, dpitch, dyaw, dgrip, all_wait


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
    *,
    pos_sigma_mm: float = 15.0,
    rot_sigma_deg: float = 8.0,
    grip_sigma_mm: float = 2.0,
    success_pos_mm: float = 10.0,
    success_rot_deg: float = 5.0,
    success_grip_mm: float = 2.0,
) -> dict[str, Any]:
    """Compute deterministic kinematic & numerical scores between predicted and GT actions."""
    pred_n = len(predicted.steps)
    ref_n = len(reference.steps)
    step_count_diff = abs(pred_n - ref_n)
    step_count_score = math.exp(-step_count_diff / 1.5)

    # 1. Cumulative per-arm displacement comparison (robust to knot re-discretization)
    cum_pos_errs: list[float] = []
    cum_rot_errs: list[float] = []
    cum_grip_errs: list[float] = []
    grip_dir_matches: list[float] = []
    grip_sign_pairs: dict[str, dict[str, str]] = {}
    activity_matches: list[float] = []
    carriage_in_bounds = True

    for arm in _ARMS:
        pdx, pdy, pdz, pdr, pdp, pdyw, pdg, p_wait = _sum_arm_vectors(predicted.steps, arm)
        rdx, rdy, rdz, rdr, rdp, rdyw, rdg, r_wait = _sum_arm_vectors(reference.steps, arm)

        cum_pos_errs.append(math.sqrt((pdx - rdx) ** 2 + (pdy - rdy) ** 2 + (pdz - rdz) ** 2))
        cum_rot_errs.append(
            math.sqrt((pdr - rdr) ** 2 + (pdp - rdp) ** 2 + (pdyw - rdyw) ** 2)
        )
        cum_grip_errs.append(abs(pdg - rdg))
        p_sign = _sign_class(pdg)
        r_sign = _sign_class(rdg)
        grip_dir_matches.append(1.0 if p_sign == r_sign else 0.0)
        grip_sign_pairs[arm] = {"pred": _sign_label(p_sign), "ref": _sign_label(r_sign)}
        activity_matches.append(1.0 if p_wait == r_wait else 0.0)

        # Kinematic gripper carriage safety check across predicted steps
        carriage = initial_arms[arm].carriage_mm
        for step in predicted.steps:
            _, _, _, _, _, _, sg, _ = _step_vector(step[arm])
            carriage += sg
            if carriage < _CARRIAGE_MIN_MM - 1.0 or carriage > _CARRIAGE_MAX_MM + 1.0:
                carriage_in_bounds = False

    # 2. First-step alignment (anchors immediate execution direction)
    first_pos_errs: list[float] = []
    first_rot_errs: list[float] = []
    for arm in _ARMS:
        pdx, pdy, pdz, pdr, pdp, pdyw, _, _ = _step_vector(predicted.steps[0][arm])
        rdx, rdy, rdz, rdr, rdp, rdyw, _, _ = _step_vector(reference.steps[0][arm])
        first_pos_errs.append(math.sqrt((pdx - rdx) ** 2 + (pdy - rdy) ** 2 + (pdz - rdz) ** 2))
        first_rot_errs.append(
            math.sqrt((pdr - rdr) ** 2 + (pdp - rdp) ** 2 + (pdyw - rdyw) ** 2)
        )

    cum_pos_err_mm = sum(cum_pos_errs) / len(cum_pos_errs)
    first_pos_err_mm = sum(first_pos_errs) / len(first_pos_errs)
    blended_pos_err_mm = 0.65 * cum_pos_err_mm + 0.35 * first_pos_err_mm

    cum_rot_err_deg = sum(cum_rot_errs) / len(cum_rot_errs)
    first_rot_err_deg = sum(first_rot_errs) / len(first_rot_errs)
    blended_rot_err_deg = 0.65 * cum_rot_err_deg + 0.35 * first_rot_err_deg

    grip_err_mm = sum(cum_grip_errs) / len(cum_grip_errs)
    grip_dir_score = sum(grip_dir_matches) / len(grip_dir_matches)
    activity_score = sum(activity_matches) / len(activity_matches)

    position_score = math.exp(-blended_pos_err_mm / pos_sigma_mm)
    rotation_score = math.exp(-blended_rot_err_deg / rot_sigma_deg)
    gripper_mag_score = math.exp(-grip_err_mm / grip_sigma_mm)
    gripper_score = 0.6 * gripper_mag_score + 0.4 * grip_dir_score
    safety_score = 1.0 if carriage_in_bounds else 0.0
    progress_f1 = _token_f1(predicted.progress, reference.progress)

    task_success = (
        carriage_in_bounds
        and step_count_diff == 0
        and blended_pos_err_mm <= success_pos_mm
        and blended_rot_err_deg <= success_rot_deg
        and grip_err_mm <= success_grip_mm
        and grip_dir_score >= 1.0
    )

    return {
        "evaluated": True,
        "task_success": task_success,
        "carriage_in_bounds": carriage_in_bounds,
        "pred_steps": pred_n,
        "ref_steps": ref_n,
        "step_count_diff": step_count_diff,
        "pos_err_mm": round(blended_pos_err_mm, 4),
        "cum_pos_err_mm": round(cum_pos_err_mm, 4),
        "first_pos_err_mm": round(first_pos_err_mm, 4),
        "rot_err_deg": round(blended_rot_err_deg, 4),
        "cum_rot_err_deg": round(cum_rot_err_deg, 4),
        "first_rot_err_deg": round(first_rot_err_deg, 4),
        "grip_err_mm": round(grip_err_mm, 4),
        "grip_sign_pairs": grip_sign_pairs,
        "position_score": round(position_score, 6),
        "rotation_score": round(rotation_score, 6),
        "gripper_score": round(gripper_score, 6),
        "activity_score": round(activity_score, 6),
        "step_count_score": round(step_count_score, 6),
        "safety_score": safety_score,
        "progress_score": None if progress_f1 is None else round(progress_f1, 6),
    }


def _arm_state_from_dict(raw: dict[str, Any]) -> ArmState:
    if "position_mm" in raw:
        pos = tuple(float(v) for v in raw["position_mm"])
    elif "position_cm" in raw:
        pos = tuple(float(v) * 10.0 for v in raw["position_cm"])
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
    """1-turn offline deterministic RLVR backend over prepared FineART rows."""

    def __init__(
        self,
        *,
        pos_sigma_mm: float = 15.0,
        rot_sigma_deg: float = 8.0,
        grip_sigma_mm: float = 2.0,
        success_pos_mm: float = 10.0,
        success_rot_deg: float = 5.0,
        success_grip_mm: float = 2.0,
    ) -> None:
        self.pos_sigma_mm = pos_sigma_mm
        self.rot_sigma_deg = rot_sigma_deg
        self.grip_sigma_mm = grip_sigma_mm
        self.success_pos_mm = success_pos_mm
        self.success_rot_deg = success_rot_deg
        self.success_grip_mm = success_grip_mm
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
        self._privileged = {
            "evaluated": False,
            "task_success": False,
            "position_score": 0.0,
            "rotation_score": 0.0,
            "gripper_score": 0.0,
            "activity_score": 0.0,
            "step_count_score": 0.0,
            "safety_score": 1.0,
            "progress_score": None,
        }
        return self._obs

    def step(self, action: ActionBatch) -> StepOutcome:
        if self._obs is None or self._reference is None:
            raise RuntimeError("OfflineFineARTEnvBackend.step() called before reset()")
        metrics = compute_fineart_offline_metrics(
            action,
            self._reference,
            self._obs.arms,
            pos_sigma_mm=self.pos_sigma_mm,
            rot_sigma_deg=self.rot_sigma_deg,
            grip_sigma_mm=self.grip_sigma_mm,
            success_pos_mm=self.success_pos_mm,
            success_rot_deg=self.success_rot_deg,
            success_grip_mm=self.success_grip_mm,
        )
        self._privileged = metrics
        exec_error = (
            None
            if metrics["carriage_in_bounds"]
            else "Predicted gripper delta exceeds [0, 44] mm carriage range."
        )
        feedback = (
            f"Offline verify: pos_err={metrics['pos_err_mm']:.2f}mm, "
            f"rot_err={metrics['rot_err_deg']:.2f}deg, "
            f"grip_err={metrics['grip_err_mm']:.2f}mm, "
            f"steps={metrics['pred_steps']}/{metrics['ref_steps']}."
        )
        return StepOutcome(
            observation=self._obs,
            executed_steps=len(action.steps),
            terminated=True,
            truncated=False,
            success=bool(metrics["task_success"]),
            execution_error=exec_error,
            feedback=feedback,
            info=metrics,
        )

    def privileged_state(self) -> dict[str, Any]:
        return dict(self._privileged)

    def close(self) -> None:
        return None


def map_fineart_data_path(path: str | Path, data_root: str | Path | None) -> str:
    """Remap recorded FineART data paths onto the active local mount root."""
    p = Path(path)
    if data_root is None:
        return str(p)
    root = Path(data_root)
    for index, component in enumerate(p.parts[:-1]):
        if component in {"wm_share", "ag_data"} and p.parts[index + 1] == "data":
            return str(root.joinpath(*p.parts[index + 2 :]))
    return str(p)


def task_spec_from_fineart_row(
    row: dict[str, Any],
    *,
    task_id: str,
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
    if map_path is not None:
        images = [map_path(item) for item in images_raw]
    else:
        images = [map_fineart_data_path(item, data_root) for item in images_raw]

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
