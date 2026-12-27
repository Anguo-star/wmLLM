"""SPAR checkpoint policies for the calibrated, paused nanoAstra RoboTwin runner."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from nanoastra.agent import FAILED_REPLIES_ALLOWED, MAX_TURNS, EpisodeResult
from nanoastra.client import encode_image, image_part
from nanoastra.steps import ArmStep, Command, Step, execute_steps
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


def delta_arm(side, state, delta, gripper):
    pose, jaw = side + "_arm", side + "_gripper"
    change = delta[pose]
    motions = []
    if any(change[k] for k in _RPY):
        # V4 adds to Euler coordinates. nanoAstra left-multiplies fixed-axis turns
        # in order around the grasp point. Derive the relative rotation first.
        before = [state[pose][k] for k in _RPY]
        after = [state[pose][k] + change[k] for k in _RPY]
        relative = Rotation.from_euler("xyz", after) * Rotation.from_euler("xyz", before).inv()
        for axis, angle in zip(_RPY, relative.as_euler("xyz", degrees=True), strict=True):
            if angle:
                motions.append(Command("rotate", axis, float(angle)))
    motions.extend(Command("move", k, change[k]) for k in _XYZ if change[k])
    opening = gripper.command(state[jaw]["width"], delta[jaw]["width"])
    return ArmStep(side, motions, opening) if motions or opening is not None else None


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
        # END SPAR V6
        # END SPAR V5
        from .primitive_policy import PRIMITIVE_CHAT_KWARGS, PrimitivePolicy

        return PrimitivePolicy(self.model_protocol, **profile), PRIMITIVE_CHAT_KWARGS

    def _steps(self, parsed, state, gripper):
        if self.model_protocol == "eef_delta_cm_rad_v1":
            return [Step(*(delta_arm(side, state, parsed, gripper) for side in ARMS))]
        # BEGIN SPAR V5
        if self.model_protocol == "eef_delta_cm_rad_v2":
            return [Step(*(delta_arm(side, state, parsed, gripper) for side in ARMS))]
        # BEGIN SPAR V6
        if self.model_protocol == "eef_delta_cm_rad_v3":
            return [Step(*(delta_arm(side, state, parsed, gripper) for side in ARMS))]
        # END SPAR V6
        # END SPAR V5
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
            frame="Both arms share a fixed task frame. +x is forward, +y is left, +z is up.",
            reference_point=(
                "The grasp point is midway between the fingers, 3.5 cm short of their tips. "
                "Wrist +x points along the fingers and wrist +y is the opening axis. "
                "Euler angles use fixed axes x, y, z in order."
            ),
            width_cm=left.width_cm,
            cameras={
                "head": "Fixed overview. Cyan L and orange R mark the grasp points. "
                "Guide ticks are 5 cm apart and the legend shows the task axes.",
                "left_wrist": "Moving camera on the left wrist.",
                "right_wrist": "Moving camera on the right wrist.",
            },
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
        for turn in range(1, MAX_TURNS["paused"] + 1):
            observation = env.observe()
            state = measured_state(observation["state"], left)
            if [v.name for v in observation["views"]] != list(_VIEWS):
                raise ValueError("Unexpected calibrated RoboTwin views")
            images = {}
            for view in observation["views"]:
                jpeg = encode_image(view.image)
                images[_VIEWS[view.name]] = image_part(jpeg)
                if out_dir is not None:
                    (out_dir / f"turn{turn:03d}_{view.name}.jpg").write_bytes(jpeg)
            messages = policy.messages(state, images)
            reply = self.client.chat(messages, extra=generation)
            prompt_tokens += reply.prompt_tokens
            completion_tokens += reply.completion_tokens
            record = {"turn": turn, "state": state, "reply": reply.text, "results": []}
            trace.append(record)
            if reply.error:
                record["error"] = "model_error"
            else:
                try:
                    steps = self._steps(policy.parse(reply.text), state, left)
                except (ValueError, TypeError, OverflowError):
                    record["error"] = "parse_failure"
            if "error" in record:
                failures += 1
                if failures > FAILED_REPLIES_ALLOWED:
                    reason = record["error"]
                    break
                continue
            failures = 0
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
