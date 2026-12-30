"""SPAR checkpoint policies for the calibrated, paused nanoAstra RoboTwin runner."""

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from nanoastra.agent import FAILED_REPLIES_ALLOWED, MAX_TURNS, EpisodeResult
from nanoastra.client import encode_image, image_part
from nanoastra.steps import ArmStep, Command, Step, execute_steps
from PIL import Image
from scipy.spatial.transform import Rotation

from wmllm.protocols.robot_profile import ARMS

from .delta_policy import DELTA_CHAT_KWARGS, DeltaPolicy
from .model_protocol import SPAR_PROTOCOLS, reply_budget

_XYZ = ("x", "y", "z")
_RPY = ("roll", "pitch", "yaw")
_VIEWS = {
    "overview": "head",
    "left_camera": "left_wrist",
    "right_camera": "right_wrist",
}
# ALOHA base joint midpoint in task coordinates and distance from grasp point to tips.
BASE_ORIGIN_CM = np.array([23.10, -0.465, 78.15], dtype=float)
TIP_OFFSET_CM = 3.5
# Map [approach, finger axis, normal] to RoboDesk [-normal, finger axis, approach].
_WRIST_BASIS = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
_IMAGE_SIZE = (480, 360)
_DELTA_PROFILE = {
    "frame": (
        "Both arms share a fixed base frame with +z up. "
        "The origin is midway between the two arm bases at mounting height. "
        "+x points forward and +y points to the robot's left. "
        "The left arm starts on the +y side and the right arm on the -y side."
    ),
    "reference_point": (
        "Position is the midpoint between the fingertips. "
        "Euler angles use fixed x, y, z axes in order. "
        "Wrist +z points along the fingers and wrist +y is the opening axis. "
        "A downward-facing gripper has roll near +3.14 or -3.14 and pitch near zero."
    ),
    "cameras": {
        "head": (
            "Fixed overhead camera looking forward and down. "
            "On the workspace, +x points toward the top of the image and +y toward the left."
        ),
        "left_wrist": "Moving camera on the left gripper looking toward the fingers and workspace.",
        "right_wrist": "Moving camera on the right gripper looking toward the fingers and workspace.",
    },
}
_PRIMITIVE_PROFILE = {
    "frame": "Both arms share a fixed task frame. +x is forward, +y is left, +z is up.",
    "reference_point": (
        "The grasp point is midway between the fingers, 3.5 cm short of their tips. "
        "Wrist +x points along the fingers and wrist +y is the opening axis. "
        "Euler angles use fixed axes x, y, z in order."
    ),
    "cameras": {
        "head": "Fixed overview. Cyan L and orange R mark the grasp points. "
        "Guide ticks are 5 cm apart and the legend shows the task axes.",
        "left_wrist": "Moving camera on the left wrist.",
        "right_wrist": "Moving camera on the right wrist.",
    },
}


@dataclass(frozen=True)
class Gripper:
    """ALOHA has two mirrored prismatic fingers. Measurements and drives use different limits."""

    joint_max: float
    drive_low: float
    drive_high: float

    @classmethod
    def calibrated(cls, robot, side):
        joint = getattr(robot, side + "_gripper")[0][0]
        lo, hi = map(float, np.asarray(joint.get_limits()).reshape(-1)[:2])
        closed, opened = map(float, getattr(robot, side + "_gripper_scale"))
        if not (lo == 0 and closed <= 0 < opened <= hi):
            raise ValueError("Unexpected ALOHA gripper calibration")
        return cls(hi, closed, opened)

    @property
    def width_cm(self):
        return 200 * self.drive_high

    def measure(self, normalized):
        # nanoAstra reports qpos normalized by the joint limits, not the drive range.
        if not 0 <= normalized <= 1:
            raise ValueError("Bad gripper measurement")
        return min(200 * self.joint_max * normalized, self.width_cm)

    def command(self, measured_cm, change_cm):
        if change_cm == 0:
            return None  # keep the existing drive, including grip force under contact
        return self.drive(measured_cm + change_cm)

    def drive(self, target):
        if target <= 0:
            return 0.0  # retain the controller's closing preload
        if target >= self.width_cm:
            return 1.0
        return (target / 200 - self.drive_low) / (self.drive_high - self.drive_low)


def measured_state(observation, gripper):
    state = {}
    for side in ARMS:
        arm = observation[side]
        # The observation already expresses grasp points and wrist axes in the task frame.
        x, y = arm["approach"], arm["finger_axis"]
        wrist = Rotation.from_matrix(np.column_stack((x, y, np.cross(x, y))))
        state[side + "_arm"] = {
            **dict(zip(_XYZ, map(float, arm["position_cm"]), strict=True)),
            **dict(zip(_RPY, wrist.as_euler("xyz").tolist(), strict=True)),
        }
        state[side + "_gripper"] = {"width": gripper.measure(arm["gripper_measured"])}
    return state


def _fixed_xyz(rotation):
    m = rotation.as_matrix()
    h = math.hypot(m[0, 0], m[1, 0])
    yaw = math.atan2(m[1, 0], m[0, 0]) if h > 1e-12 else 0.0
    pitch = math.atan2(-m[2, 0], h)
    # Undo yaw first so roll stays well conditioned even near a vertical x axis.
    row = math.cos(yaw) * m[1] - math.sin(yaw) * m[0]
    roll = math.atan2(-row[2], row[1])
    return np.array([roll, pitch, yaw])


def _wrist_rpy(wrist):
    """Choose the downward working branch at horizontal extension."""
    m = wrist.as_matrix()
    if math.hypot(m[0, 0], m[1, 0]) >= 1e-3:
        return _fixed_xyz(wrist)
    # Near a pole, tiny mounting errors dominate atan2 of the first column.
    # Anchor roll and recover the coupled yaw from the horizontal approach.
    pitch = math.copysign(math.pi / 2, -m[2, 0])
    yaw = math.atan2(m[1, 2], m[0, 2])
    if pitch > 0:
        yaw = math.remainder(yaw + math.pi, math.tau)
    return np.array([math.pi, pitch, yaw])


def calibrated_state(observation, gripper):
    state = {}
    for side in ARMS:
        arm = observation[side]
        approach = np.asarray(arm["approach"], dtype=float)
        finger_axis = np.asarray(arm["finger_axis"], dtype=float)
        pos = np.asarray(arm["position_cm"], dtype=float) - BASE_ORIGIN_CM + TIP_OFFSET_CM * approach
        axes = np.column_stack((approach, finger_axis, np.cross(approach, finger_axis)))
        wrist = Rotation.from_matrix(axes @ _WRIST_BASIS)
        state[side + "_arm"] = dict(
            zip(_XYZ + _RPY, pos.tolist() + _wrist_rpy(wrist).tolist(), strict=True)
        )
        state[side + "_gripper"] = {"width": gripper.measure(arm["gripper_measured"])}
    return state


def _raw_image(name, rgb):
    if not (
        isinstance(rgb, np.ndarray) and rgb.ndim == 3 and rgb.shape[2] == 3
        and rgb.dtype == np.uint8 and rgb.shape[0] > 0 and rgb.shape[1] > 0
    ):
        raise ValueError(f"Invalid RoboTwin {name} RGB")
    image = Image.fromarray(np.ascontiguousarray(rgb))
    image.thumbnail(_IMAGE_SIZE, Image.Resampling.LANCZOS)
    return image


def _observe(env, is_delta):
    if (
        is_delta
        and callable(getattr(env, "_overview_rgb", None))
        and callable(getattr(env, "state", None))
        and callable(getattr(env.task, "get_obs", None))
    ):
        # get_obs refreshes both wrist cameras. Capture the wide view once,
        # before nanoAstra's contrast enhancement and coordinate overlays.
        cameras = env.task.get_obs()["observation"]
        views = {"overview": _raw_image("overview", env._overview_rgb())}
        for name in ("left_camera", "right_camera"):
            try:
                rgb = cameras[name]["rgb"]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Missing RoboTwin {name} RGB") from exc
            views[name] = _raw_image(name, rgb)
        return env.state(), views

    # Primitive policies and synthetic environments use the upstream API.
    observation = env.observe()
    if [v.name for v in observation["views"]] != list(_VIEWS):
        raise ValueError("Unexpected calibrated RoboTwin views")
    return observation["state"], {v.name: v.image for v in observation["views"]}


# BEGIN SPAR V5
# BEGIN SPAR V6
# BEGIN SPAR V7
def _v7_gripper_command(gripper, measured_cm, change_cm):
    from wmllm.protocols.eef_delta.unified import snap_closed

    if not change_cm:
        return None
    if snap_closed(measured_cm, change_cm):
        return gripper.drive(0.0)
    return gripper.command(measured_cm, change_cm)


def _with_close_preload(build_arm):
    """Extend the frozen arm builder with an opt-in V7 drive endpoint."""
    def delta_arm(side, state, delta, gripper, *, approach=None, snap_close=False):
        if not snap_close:
            return build_arm(side, state, delta, gripper, approach=approach)
        jaw = side + "_gripper"
        opening = _v7_gripper_command(gripper, state[jaw]["width"], delta[jaw]["width"])
        pose = build_arm(side, state, {**delta, jaw: {"width": 0}}, gripper, approach=approach)
        if opening is None:
            return pose
        return ArmStep(side, pose.motions if pose else [], opening)

    return delta_arm


@_with_close_preload
# END SPAR V7
# END SPAR V6
# END SPAR V5
def delta_arm(side, state, delta, gripper, *, approach=None):
    pose, jaw = side + "_arm", side + "_gripper"
    change = delta[pose]
    motions = []
    move_cm = np.array([change[k] for k in _XYZ], dtype=float)
    if any(change[k] for k in _RPY):
        # nanoAstra turns about the grasp point. Compensate for the change
        # in finger direction so the requested translation applies at the tips.
        before = Rotation.from_euler("xyz", [state[pose][k] for k in _RPY])
        after = Rotation.from_euler("xyz", [state[pose][k] + change[k] for k in _RPY])
        relative = after * before.inv()
        for axis, angle in zip(_RPY, np.degrees(_fixed_xyz(relative)), strict=True):
            if abs(angle) > 1e-12:
                motions.append(Command("rotate", axis, float(angle)))
        # The measured Euler representation is anchored near a pole. Use the
        # physical axis for the exact tip displacement even in that region.
        axis = before.as_matrix()[:, 2] if approach is None else np.asarray(approach)
        move_cm += TIP_OFFSET_CM * (axis - relative.apply(axis))
    for axis, val in zip(_XYZ, move_cm, strict=True):
        if abs(val) > 1e-12:
            motions.append(Command("move", axis, float(val)))
    opening = gripper.command(state[jaw]["width"], delta[jaw]["width"])
    return ArmStep(side, motions, opening) if motions or opening is not None else None


# BEGIN SPAR V5
# BEGIN SPAR V6
# BEGIN SPAR V7
def _execute_v7(env, policy, parsed, state, observation, gripper, record):
    executed = []
    feedback = None
    for index, delta in enumerate(parsed.steps):
        if index:
            observation, _ = _observe(env, True)
            state = calibrated_state(observation, gripper)
        command = Step(*(
            delta_arm(side, state, delta, gripper, approach=observation[side]["approach"], snap_close=True)
            for side in ARMS
        ))
        results, _ = execute_steps(env, [command])
        record["results"].extend(results)
        failed = [item for item in results if not item["ok"]]
        if failed:
            feedback = {
                "status": "stalled", "planned_steps": len(parsed.steps),
                "executed_steps": len(executed), "skipped_steps": len(parsed.steps) - len(executed),
            }
            sides = [
                side for side in ARMS
                if any(item.get("arm") == side or side in (item.get("failed_arms") or ()) for item in failed)
            ]
            if sides:
                feedback["failed_arms"] = sides
            break
        executed.append(delta)
        if env.success or env.budget_exhausted:
            break
    policy.record_execution(parsed, executed, feedback=feedback)


# END SPAR V7
# END SPAR V6
# END SPAR V5
def primitive_arm(side, commands, gripper):
    """Fast primitives already encode fixed-axis rotations in degrees."""
    motions = []
    opening = None
    for cmd in commands:
        if cmd.kind == "move":
            motions.append(Command("move", cmd.axis, cmd.value / 10))
        elif cmd.kind == "rotate":
            motions.append(Command("rotate", cmd.axis, cmd.value))
        elif cmd.kind == "gripper":
            opening = gripper.drive(cmd.value * gripper.width_cm)
        elif cmd.kind != "wait":
            raise ValueError("Unsupported SPAR primitive")
    return ArmStep(side, motions, opening) if motions or opening is not None else None


@dataclass(kw_only=True)
class SparResult(EpisodeResult):
    model_protocol: str


class SparAgent:
    """Drop-in episode policy. Let the original runner reset, judge and record each seed."""

    def __init__(self, client, mode, *, model_protocol):
        if mode != "paused":
            raise ValueError("SPAR evaluation requires paused RoboTwin")
        if model_protocol not in SPAR_PROTOCOLS:
            raise ValueError("Unknown SPAR policy")
        self.client = client
        self.model_protocol = model_protocol
        is_delta = self.model_protocol == "eef_delta_cm_rad_v1"
        # BEGIN SPAR V5
        if self.model_protocol == "eef_delta_cm_rad_v2":
            is_delta = True
        # BEGIN SPAR V6
        if self.model_protocol == "eef_delta_cm_rad_v3":
            is_delta = True
        # BEGIN SPAR V7
        if self.model_protocol == "eef_delta_cm_rad_v4":
            is_delta = True
        # END SPAR V7
        # END SPAR V6
        # END SPAR V5
        self.is_delta = is_delta

    def _policy(self, **profile):
        if self.model_protocol == "eef_delta_cm_rad_v1":
            return DeltaPolicy(**profile), DELTA_CHAT_KWARGS
        # BEGIN SPAR V5
        if self.model_protocol == "eef_delta_cm_rad_v2":
            from .fast_delta_policy import FAST_DELTA_CHAT_KWARGS, FastDeltaPolicy

            return FastDeltaPolicy(**profile), FAST_DELTA_CHAT_KWARGS
        # BEGIN SPAR V6
        if self.model_protocol == "eef_delta_cm_rad_v3":
            from .fast_delta_policy import FAST_DELTA_CHAT_KWARGS
            from .rollout_delta_policy import RolloutDeltaPolicy

            return RolloutDeltaPolicy(**profile), FAST_DELTA_CHAT_KWARGS
        # BEGIN SPAR V7
        if self.model_protocol == "eef_delta_cm_rad_v4":
            from .models import enable_thinking
            from .unified_delta_policy import UnifiedDeltaPolicy

            policy = UnifiedDeltaPolicy(**profile, think_mode="cot" if enable_thinking() else "fast")
            return policy, policy.chat_kwargs
        # END SPAR V7
        # END SPAR V6
        # END SPAR V5
        from .primitive_policy import PRIMITIVE_CHAT_KWARGS, PrimitivePolicy

        return PrimitivePolicy(self.model_protocol, **profile), PRIMITIVE_CHAT_KWARGS

    def _steps(self, parsed, state, gripper, observation):
        if self.is_delta:
            return [Step(*(
                delta_arm(side, state, parsed, gripper, approach=observation[side]["approach"])
                for side in ARMS
            ))]
        return [
            Step(*(primitive_arm(side, step[side], gripper) for side in ARMS)) for step in parsed
        ]

    def run_episode(self, env, instruction, out_dir=None):
        started = time.monotonic()
        left, right = (Gripper.calibrated(env.task.robot, side) for side in ARMS)
        if left != right:
            raise ValueError("Expected matching ALOHA grippers")
        policy, chat_kwargs = self._policy(
            task=instruction,
            embodiment="dualarm3cam_aloha_agilex",
            arms=ARMS,
            width_cm=left.width_cm,
            **(_DELTA_PROFILE if self.is_delta else _PRIMITIVE_PROFILE),
        )
        generation = {
            "chat_template_kwargs": chat_kwargs,
            "temperature": 0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": reply_budget(self.model_protocol),
        }
        if out_dir is not None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "system_prompt.txt").write_text(policy.system, encoding="utf-8")
        trace = []
        prompt_tokens = completion_tokens = failures = 0
        reason = "max_turns"
        measure = calibrated_state if self.is_delta else measured_state
        for turn in range(1, MAX_TURNS["paused"] + 1):
            observation, views = _observe(env, self.is_delta)
            state = measure(observation, left)
            images = {}
            for name, image in views.items():
                jpeg = encode_image(image)
                images[_VIEWS[name]] = image_part(jpeg)
                if out_dir is not None:
                    if self.is_delta and name == "overview":
                        name = "head"
                    (out_dir / f"turn{turn:03d}_{name}.jpg").write_bytes(jpeg)
            messages = policy.messages(state, images)
            reply = self.client.chat(messages, extra=generation)
            prompt_tokens += reply.prompt_tokens
            completion_tokens += reply.completion_tokens
            record = {"turn": turn, "state": state, "reply": reply.text, "results": []}
            trace.append(record)
            if reply.error:
                record["error"] = "model_error"
            # BEGIN SPAR V5
            # BEGIN SPAR V6
            # BEGIN SPAR V7
            elif self.model_protocol == "eef_delta_cm_rad_v4":
                try:
                    parsed = policy.parse_plan(reply.text)
                except (ValueError, TypeError, OverflowError):
                    record["error"] = "parse_failure"
            # END SPAR V7
            # END SPAR V6
            # END SPAR V5
            else:
                try:
                    steps = self._steps(policy.parse(reply.text), state, left, observation)
                except (ValueError, TypeError, OverflowError):
                    record["error"] = "parse_failure"
            if "error" in record:
                failures += 1
                if failures > FAILED_REPLIES_ALLOWED:
                    reason = record["error"]
                    break
                continue
            failures = 0
            # BEGIN SPAR V5
            # BEGIN SPAR V6
            # BEGIN SPAR V7
            if self.model_protocol == "eef_delta_cm_rad_v4":
                _execute_v7(env, policy, parsed, state, observation, left, record)
                if env.success or env.budget_exhausted:
                    reason = "success" if env.success else "step_limit"
                    break
                continue
            # END SPAR V7
            # END SPAR V6
            # END SPAR V5
            record["results"], _ = execute_steps(env, steps)
            if self.model_protocol == "spar_actions_v3" and any(
                not item["ok"] for item in record["results"]
            ):
                # V3 histories describe completed subtasks. Start a new window
                # from the next measurement if execution stopped part way.
                policy.history.clear()
            if env.success or env.budget_exhausted:
                reason = "success" if env.success else "step_limit"
                break
        if out_dir is not None:
            (out_dir / "trace.json").write_text(json.dumps(trace, indent=1), encoding="utf-8")
        return SparResult(
            model_protocol=self.model_protocol,
            success=env.success,
            finished_reason=reason,
            turns=turn,
            steps_used=env.steps_used,
            step_limit=env.step_limit,
            model_calls=turn,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_seconds=round(time.monotonic() - started, 1),
        )
