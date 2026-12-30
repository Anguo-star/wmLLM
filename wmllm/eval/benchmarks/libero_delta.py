"""LIBERO Panda feedback for SPAR primitive plans and sparse Euler deltas."""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from wmllm.protocols.action_primitives import compose_rotation

from .delta_policy import DELTA_CHAT_KWARGS, DeltaPolicy
from .model_protocol import reply_budget

_XYZ = ("x", "y", "z")
_RPY = ("roll", "pitch", "yaw")
# Along hand +z, link7 to grip_site is 10.65 + 9.70 cm, link7 to panda_link8 is 10.70 cm.
_FLANGE_TO_SITE_CM = 9.65
_OPEN_CM = 8.0
# PandaGripper integrates 0.01 of its [-1, 1] drive range per 2 ms substep.
# At 20 Hz one nonzero control input advances the jaw setpoint by 1 cm.
_DRIVE_STEP_CM = _OPEN_CM / 2 * 0.01 * 25
# robosuite controllers/config/osc_pose.json scales each normalized component.
_XYZ_CM = 5.0
_ROT_RAD = 0.5
# At 20 Hz one model target gets at most one second of the episode's step budget.
MAX_STEPS = 20
STALL_STEPS = 5
_POSITION_TOL_CM = 0.5
_ANGLE_TOL_RAD = 0.04
_WIDTH_TOL_CM = _DRIVE_STEP_CM / 2
_OPEN_FINGER_M = (_OPEN_CM - _WIDTH_TOL_CM) / 200
_STABLE_WIDTH_CM = 0.05


def delta_frame(rgb):
    """Make OpenGL rows top-down, retaining the left/right order used by BDDL."""
    return rgb[::-1]


@dataclass
class BasePose:
    """Panda base pose in world coordinates, fixed for the episode."""

    origin_cm: np.ndarray
    rotation: np.ndarray

    def __post_init__(self):
        self.origin_cm = np.asarray(self.origin_cm, dtype=float)
        self.rotation = r = np.asarray(self.rotation, dtype=float)
        if self.origin_cm.shape != (3,) or not np.isfinite(self.origin_cm).all():
            raise ValueError("Invalid LIBERO base origin")
        if not (
            r.shape == (3, 3) and np.isfinite(r).all()
            and np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            and abs(np.linalg.det(r) - 1.0) < 1e-5
        ):
            raise ValueError("Invalid LIBERO base rotation")


def _measured(proprio):
    # SingleArm publishes the grip site in world meters, the EEF body's xyzw
    # quaternion and two opposing slide joints in [0, .04] and [-.04, 0] m.
    values = np.asarray(proprio, dtype=float)
    if values.shape != (9,) or not np.isfinite(values).all():
        raise ValueError("Expected finite LIBERO position, quaternion and finger joints")
    position = values[:3] * 100
    orientation = Rotation.from_quat(values[3:7])
    width = float(np.clip((values[7] - values[8]) * 100, 0, _OPEN_CM))
    return position, orientation, width


def measurement(proprio, base=None, *, flange=False, drive_cm=None, gripper_contact=False):
    values = np.asarray(proprio, dtype=float)
    position, orientation, width = _measured(values)
    if flange:
        position = position - _FLANGE_TO_SITE_CM * orientation.as_matrix()[:, 2]
        # An unobstructed full-open drive can settle slightly inside both joint limits.
        if (
            drive_cm == _OPEN_CM
            and values[7] >= _OPEN_FINGER_M
            and values[8] <= -_OPEN_FINGER_M
            and not gripper_contact
        ):
            width = _OPEN_CM
    if base is not None:
        position = base.rotation.T @ (position - base.origin_cm)
        orientation = Rotation.from_matrix(base.rotation).inv() * orientation
    return {
        "arm": dict(zip(_XYZ + _RPY, position.tolist() + orientation.as_euler("xyz").tolist())),
        "gripper": {"width": width},
    }


def _bounded(error, scale):
    # Preserve the direction even when one or more OSC components saturate.
    return (error / max(scale, max(abs(error)))).tolist()


class Target:
    """Freeze one target at decision time. Recompute the OSC residual after each step."""

    def __init__(self, position, orientation, width):
        self.position = position
        self.orientation = orientation
        self.width = width
        self.steps = self.last_progress = 0
        self.best = math.inf
        self.reached = False
        self.closing = False
        self.widths = deque(maxlen=3)

    @classmethod
    def from_delta(cls, state, delta, base=None, *, flange=False):
        arm = {k: v + delta["arm"][k] for k, v in state["arm"].items()}
        position = np.array([arm[k] for k in _XYZ])
        orientation = Rotation.from_euler("xyz", [arm[k] for k in _RPY])
        if base is not None:
            position = base.origin_cm + base.rotation @ position
            orientation = Rotation.from_matrix(base.rotation) * orientation
        if flange:
            # OSC tracks the site, which swings around the flange during a wrist turn.
            position = position + _FLANGE_TO_SITE_CM * orientation.as_matrix()[:, 2]
        width = delta["gripper"]["width"]
        # A zero command holds the Panda actuator setpoint, including grasp force.
        opening = np.clip(state["gripper"]["width"] + width, 0, _OPEN_CM) if width else None
        return cls(position, orientation, opening)

    @classmethod
    def from_primitives(cls, proprio, commands):
        position, orientation, _ = _measured(proprio)
        opening = None
        for cmd in commands:
            if cmd.kind == "move":
                position[_XYZ.index(cmd.axis)] += cmd.value / 10  # ParsedCommand uses mm
            elif cmd.kind == "gripper":
                opening = cmd.value * _OPEN_CM
            elif cmd.kind not in ("wait", "rotate"):
                raise ValueError("Unexpected LIBERO primitive")
        return cls(position, compose_rotation(commands, orientation), opening)

    def action(self, proprio, drive_cm):
        position, orientation, width = _measured(proprio)
        translation = self.position - position
        # set_goal_orientation left-multiplies the site frame by a world-frame
        # axis-angle rotation. The fixed body-to-site offset cancels in this ratio.
        rotation = (self.orientation * orientation.inv()).as_rotvec()
        gap = 0.0 if self.width is None else self.width - width
        drive_gap = 0.0 if self.width is None else self.width - drive_cm
        if self.steps == 0:
            self.closing = gap < 0
        # A grasp can stop the fingers before the commanded width. Only accept
        # this when closing, with the drive at its goal and the fingers stable.
        if self.closing and abs(drive_gap) <= _WIDTH_TOL_CM and gap < -_WIDTH_TOL_CM:
            self.widths.append(width)
        else:
            self.widths.clear()
        settled = (
            len(self.widths) == self.widths.maxlen
            and max(self.widths) - min(self.widths) <= _STABLE_WIDTH_CM
        )
        errors = (
            math.hypot(*translation) / _POSITION_TOL_CM,
            math.hypot(*rotation) / _ANGLE_TOL_RAD,
            abs(drive_gap) / _WIDTH_TOL_CM,
        )
        distance = sum(errors) + abs(gap) / _WIDTH_TOL_CM
        if distance < self.best - 0.1:
            self.best, self.last_progress = distance, self.steps
        # Even {} consumes a physical step. The environment alone judges success.
        self.reached = (
            self.steps > 0 and max(errors) <= 1 and (abs(gap) <= _WIDTH_TOL_CM or settled)
        )
        if (
            self.reached
            or self.steps >= MAX_STEPS
            or self.steps - self.last_progress >= STALL_STEPS
        ):
            return None
        self.steps += 1
        # Stop advancing the drive while the measured fingers catch up. A zero
        # signal holds the setpoint. -1 opens, +1 closes.
        grip = -float(np.sign(drive_gap)) if abs(drive_gap) > _WIDTH_TOL_CM else 0.0
        return _bounded(translation, _XYZ_CM) + _bounded(rotation, _ROT_RAD) + [grip]


class Controller:
    def __init__(self, task, model_protocol, *, base=None):
        profile = {
            "task": task,
            "embodiment": "LIBERO Franka Panda",
            "arms": ("arm",),
            "frame": "The arm uses the fixed world frame with +z up. Euler angles use extrinsic xyz.",
            "reference_point": (
                "Position is the grip site. End-effector body +z points along the fingers "
                "and body +y is the opening axis."
            ),
            "width_cm": _OPEN_CM,
            "cameras": {"ext1": "Fixed exterior camera.", "wrist": "Moving wrist camera."},
        }
        self.model_protocol = model_protocol
        self.primitives = model_protocol != "eef_delta_cm_rad_v1"
        # BEGIN SPAR V5
        if model_protocol == "eef_delta_cm_rad_v2":
            self.primitives = False
        # BEGIN SPAR V6
        if model_protocol == "eef_delta_cm_rad_v3":
            self.primitives = False
        # BEGIN SPAR V7
        if model_protocol == "eef_delta_cm_rad_v4":
            self.primitives = False
        # END SPAR V7
        # END SPAR V6
        # END SPAR V5
        self.base = None if self.primitives else base
        if not self.primitives:
            profile.update(
                frame=(
                    "The arm uses its own fixed base frame with +z up. "
                    "+x points forward away from the robot base and +y points to the robot's left. "
                    "Euler angles use fixed x, y, z axes in order."
                ),
                reference_point=(
                    "Keep the recorded end-effector reference point. "
                    "Position is measured at the Panda flange, not the fingertips. "
                    "Orientation is the hand body orientation. "
                    "A downward-facing gripper has roll near +3.14 or -3.14 and pitch near zero."
                ),
                cameras={
                    "ext1": (
                        "Fixed exterior camera facing the robot. "
                        "The robot base is toward the top of the image. "
                        "On the workspace, +x points toward the bottom and +y toward the right. "
                        "+z points upward."
                    ),
                    "wrist": (
                        "Moving camera on the gripper looking toward the workspace. "
                        "When pointing straight down at yaw 0, +x points toward the top "
                        "of the image and +y toward the left."
                    ),
                },
            )
        if self.primitives:
            from .primitive_policy import PRIMITIVE_CHAT_KWARGS, PrimitivePolicy

            self.policy = PrimitivePolicy(model_protocol, **profile)
            self.chat_kwargs = PRIMITIVE_CHAT_KWARGS
        # BEGIN SPAR V5
        elif model_protocol == "eef_delta_cm_rad_v2":
            from .fast_delta_policy import FAST_DELTA_CHAT_KWARGS, FastDeltaPolicy

            self.policy = FastDeltaPolicy(**profile)
            self.chat_kwargs = FAST_DELTA_CHAT_KWARGS
        # BEGIN SPAR V6
        elif model_protocol == "eef_delta_cm_rad_v3":
            from .fast_delta_policy import FAST_DELTA_CHAT_KWARGS
            from .rollout_delta_policy import RolloutDeltaPolicy

            self.policy = RolloutDeltaPolicy(**profile)
            self.chat_kwargs = FAST_DELTA_CHAT_KWARGS
        # BEGIN SPAR V7
        elif model_protocol == "eef_delta_cm_rad_v4":
            from .models import enable_thinking
            from .unified_delta_policy import UnifiedDeltaPolicy

            self.policy = UnifiedDeltaPolicy(**profile, think_mode="cot" if enable_thinking() else "fast")
            self.chat_kwargs = self.policy.chat_kwargs
            self._v7_plan = None
        # END SPAR V7
        # END SPAR V6
        # END SPAR V5
        else:
            self.policy = DeltaPolicy(**profile)
            self.chat_kwargs = DELTA_CHAT_KWARGS
        self.pending = deque()
        self.target = None
        self.decisions = 0
        # The ten standard open-gripper warmup steps saturate the drive.
        self.drive_cm = _OPEN_CM

    # BEGIN SPAR V5
    # BEGIN SPAR V6
    # BEGIN SPAR V7
    def _advance_v7(self, current, state=None):
        from wmllm.protocols.eef_delta.unified import snap_closed

        proprio = current["proprio"]
        plan = self._v7_plan
        while self.pending:
            delta = self.pending[0]
            if self.target is None:
                if state is None:
                    state = measurement(
                        proprio, self.base, flange=True, drive_cm=self.drive_cm,
                        gripper_contact=bool(current.get("gripper_contact")),
                    )
                self.target = Target.from_delta(state, delta, self.base, flange=True)
                if snap_closed(state["gripper"]["width"], delta["gripper"]["width"]):
                    self.target.width = 0.0
            action = self.target.action(proprio, self.drive_cm)
            if action is not None:
                self.drive_cm -= action[-1] * _DRIVE_STEP_CM
                return action
            reached = self.target.reached
            self.target = None
            if not reached and any(any(part.values()) for part in delta.values()):
                completed = len(plan.steps) - len(self.pending)
                self.policy.record_execution(plan, plan.steps[:completed], feedback={
                    "status": "stalled", "planned_steps": len(plan.steps),
                    "executed_steps": completed, "skipped_steps": len(self.pending),
                })
                self.pending.clear()
                self._v7_plan = None
                return None
            self.pending.popleft()
            state = None
        self.policy.record_execution(plan, plan.steps)
        self._v7_plan = None
        return None

    # END SPAR V7
    # END SPAR V6
    # END SPAR V5
    def action(self, current, model, complete, recorder):
        recorder.reply = None
        proprio = current["proprio"]
        # BEGIN SPAR V5
        # BEGIN SPAR V6
        # BEGIN SPAR V7
        if self.model_protocol == "eef_delta_cm_rad_v4" and self._v7_plan is not None:
            return self._advance_v7(current)
        # END SPAR V7
        # END SPAR V6
        # END SPAR V5
        if self.target is None:
            state = measurement(
                proprio, self.base, flange=not self.primitives, drive_cm=self.drive_cm,
                gripper_contact=bool(current.get("gripper_contact")),
            )
            images = {
                key: {"type": "image_url", "image_url": {"url": current["images"][camera]}}
                for key, camera in (("ext1", "agentview"), ("wrist", "wrist"))
            }
            recorder.reply = complete(
                model,
                messages=self.policy.messages(state, images),
                budget=reply_budget(self.model_protocol),
                chat_template_kwargs=self.chat_kwargs,
            )
            self.decisions += 1
            # BEGIN SPAR V5
            # BEGIN SPAR V6
            # BEGIN SPAR V7
            if self.model_protocol == "eef_delta_cm_rad_v4":
                self._v7_plan = self.policy.parse_plan(recorder.reply)
                self.pending.extend(self._v7_plan.steps)
                return self._advance_v7(current, state)
            # END SPAR V7
            # END SPAR V6
            # END SPAR V5
            plan = self.policy.parse(recorder.reply)
            if self.primitives:
                if not plan:
                    raise ValueError("Empty LIBERO primitive plan")
                self.pending.extend(step["arm"] for step in plan)
            else:
                self.target = Target.from_delta(state, plan, self.base, flange=True)
        while self.target is not None or self.pending:
            if self.target is None:
                # Each primitive target starts from the latest measurement, even within a plan.
                self.target = Target.from_primitives(proprio, self.pending.popleft())
            action = self.target.action(proprio, self.drive_cm)
            if action is not None:
                self.drive_cm -= action[-1] * _DRIVE_STEP_CM
                return action
            if not self.target.reached and self.model_protocol == "spar_actions_v3":
                # A V3 history entry asserts the whole subtask completed.
                self.pending.clear()
                self.policy.history.clear()
            self.target = None
        return None
