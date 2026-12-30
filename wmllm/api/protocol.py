"""Action protocol parsing, validation, and prompt rendering adapters.

Reuses dataset.fineart_fast rendering utilities so SFT, closed-loop evaluation,
and online RL share one prompt and action contract.
"""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal
from typing import Protocol

from wmllm.dataset.fineart_fast import CAMERAS, render_fast_system, render_fast_user

from .types import (
    ActionBatch,
    ArmState,
    Observation,
    ParsedCommand,
    TaskSpec,
    ThinkMode,
)

COMMAND_ORDER: tuple[tuple[str, str | None], ...] = (
    ("rotate", "roll"),
    ("rotate", "pitch"),
    ("rotate", "yaw"),
    ("move", "x"),
    ("move", "y"),
    ("move", "z"),
    ("grip", None),
)
FREE_SLOW_SYSTEM_ADDENDUM = (
    "\n\nMode SLOW (Natural Embodied World Rollout): Before outputting the JSON action object, "
    "think naturally inside <think>...</think>:\n"
    "1. Locate past & current state: verify whether previous expectations matched current observation, "
    "and anchor dual-arm poses plus key object positions, sizes, parts, and stability constraints;\n"
    "2. Predict action consequences: reason through what will physically happen under candidate maneuvers "
    "(reach limits, base slip without stabilization, midline collision, affordance blocking, torque topple) "
    "to rule out failing branches;\n"
    "3. Choose execution horizon: trace the multi-stage waypoint chain and decide whether to output the full "
    "multi-stage action sequence in one shot or pause at an observation/contact checkpoint.\n"
    'After </think>, output one JSON object {"progress": "...", "steps": [...]} (1..24 steps).'
)
CAUSAL_SLOW_SYSTEM_ADDENDUM = (
    "\n\nMode SLOW (Verifiable Sim-Anchored World Rollout): Before outputting the JSON action object, "
    "reason naturally inside <think>...</think> (anchoring past/current state, testing what-if physical "
    "consequences, and choosing the execution horizon). Whenever you evaluate a candidate bimanual skill "
    "branch or commit a planned stage, embed one inline probe:\n"
    '<sim>{"skill": {...}, "pred": {"outcome": "...", "failure": null, ...}, "verdict": "reject|commit"}</sim>\n'
    'After </think>, output one JSON object {"progress": "...", "steps": [...]} (1..24 steps) executing '
    "the committed multi-stage chain (or up to the chosen observation checkpoint)."
)
_NUMBER_RE = r"[+-](?:0|[1-9][0-9]*)(?:\.[0-9]+)?"
_COMMAND_RE = re.compile(rf"(?:(move|rotate) (x|y|z|roll|pitch|yaw)|(grip)) ({_NUMBER_RE})")


class ParseError(ValueError):
    """Raised when a model turn violates the configured action protocol."""


class ActionProtocol(Protocol):
    """Protocol for rendering model prompts and parsing model outputs."""

    protocol_id: str
    position_unit: str

    def render_system(self, *, think_mode: ThinkMode = ThinkMode.FAST) -> str: ...

    def render_user(
        self,
        task: TaskSpec,
        observation: Observation,
        *,
        turn: int,
        feedback: str | None = None,
    ) -> str: ...

    def parse_response(
        self,
        raw_text: str,
        *,
        think_mode: ThinkMode = ThinkMode.FAST,
    ) -> ActionBatch: ...


def split_think_and_body(raw_text: str) -> tuple[str, str]:
    """Split optional <think>...</think> prefix from the JSON response body."""
    if not isinstance(raw_text, str):
        raise ParseError(f"Model response must be a string, got {type(raw_text).__name__}")
    text = raw_text.strip()
    if "</think>" in text:
        head, body = text.split("</think>", 1)
        head = head.strip()
        if head.startswith("<think>"):
            head = head[len("<think>") :].strip()
        return head, body.strip()
    if text.startswith("<think>"):
        raise ParseError("Unclosed <think> block in model response")
    return "", text


def _extract_json_object(body: str) -> dict:
    """Parse one strict JSON object, tolerating optional ```json code fences."""
    cleaned = body.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ParseError(f"Response body is not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ParseError("Response body must be a JSON object")
    return parsed


def _is_valid_primitive_command(cmd: object) -> bool:
    if cmd == "wait":
        return True
    if not isinstance(cmd, str) or not (match := _COMMAND_RE.fullmatch(cmd.strip())):
        return False
    kind, axis, grip, raw_num = match.groups()
    kind = grip or kind
    if (kind, axis) not in COMMAND_ORDER:
        return False
    try:
        val = float(Decimal(raw_num))
    except (ArithmeticError, ValueError):
        return False
    return math.isfinite(val) and val != 0.0


def _delta_format_score(payload: dict) -> float:
    """Give credit for the envelope, individual steps and valid physical fields."""
    score = 0.15
    stage = payload.get("subtask")
    if isinstance(stage, str) and stage.strip() and stage.isprintable() and len(stage) <= 240:
        score += 0.15
    kinds = payload.keys() & {"action", "actions", "rollout"}
    if len(kinds) != 1:
        return score
    kind = kinds.pop()
    steps = [payload[kind]] if kind == "action" else payload[kind]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 4:
        return score
    score += 0.15
    for step in steps:
        if kind == "rollout":
            if not isinstance(step, dict) or not isinstance(step.get("outcome"), dict):
                continue
            step = step.get("action")
        if not isinstance(step, dict):
            continue
        score += 0.15 / len(steps)
        valid = total = 0
        for part, values in step.items():
            if not isinstance(values, dict) or not values:
                total += 1
                continue
            total += len(values)
            for key, value in values.items():
                allowed = (
                    part in ("arm", "left_arm", "right_arm") and key in ("x", "y", "z", "roll", "pitch", "yaw")
                    or part in ("gripper", "left_gripper", "right_gripper") and key == "width"
                )
                if allowed and (type(value) is int or type(value) is float and math.isfinite(value)):
                    valid += 1
        score += 0.25 * (valid / total if total else 1) / len(steps)
    return round(min(score, 0.85), 4)


def partial_format_score(raw_text: str) -> float:
    """Return a graduated format score in [0.0, 0.85] for invalid outputs.

    Awards 0.0..0.60 for JSON schema structure and 0.0..0.25 for the fraction of
    individual arm commands matching primitive syntax, giving cold-start GRPO
    fine-grained intra-group variance while remaining strictly < 1.0.
    """
    try:
        _, body = split_think_and_body(raw_text)
        payload = _extract_json_object(body)
    except ParseError:
        return 0.0
    if "steps" not in payload and payload.keys() & {"subtask", "action", "actions", "rollout"}:
        return _delta_format_score(payload)
    score = 0.15
    if "progress" in payload and (
        payload["progress"] is None or isinstance(payload["progress"], str)
    ):
        score += 0.15
    steps = payload.get("steps")
    if isinstance(steps, list) and len(steps) >= 1:
        score += 0.15
        arm_dicts = [s for s in steps if isinstance(s, dict) and {"left", "right"} <= set(s)]
        if arm_dicts:
            score += 0.15 * (len(arm_dicts) / len(steps))
            total_cmds = 0
            valid_cmds = 0
            for step_obj in arm_dicts:
                for arm in ("left", "right"):
                    arm_cmds = step_obj.get(arm)
                    if not isinstance(arm_cmds, list) or not arm_cmds:
                        total_cmds += 1
                        continue
                    for cmd in arm_cmds:
                        total_cmds += 1
                        if _is_valid_primitive_command(cmd):
                            valid_cmds += 1
            if total_cmds > 0:
                score += 0.25 * (valid_cmds / total_cmds)
    return round(min(0.85, score), 4)


def _quat_mul_xyzw(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _axis_angle_quat_xyzw(axis: str, deg: float) -> tuple[float, float, float, float]:
    half = math.radians(deg) * 0.5
    s, c = math.sin(half), math.cos(half)
    if axis == "roll":
        return (s, 0.0, 0.0, c)
    if axis == "pitch":
        return (0.0, s, 0.0, c)
    return (0.0, 0.0, s, c)


def compose_arm_step(
    arm: ArmState,
    commands: tuple[ParsedCommand, ...],
    *,
    gripper_width_scale: float = 2.0,
) -> ArmState:
    """Compose legacy world-axis turns or increments of measured Euler coordinates."""
    dx = dy = dz = droll = dpitch = dyaw = dgrip = 0.0
    radians = [0.0, 0.0, 0.0]
    dwidth = 0.0
    for cmd in commands:
        if cmd.kind == "move":
            if cmd.axis == "x":
                dx += cmd.value
            elif cmd.axis == "y":
                dy += cmd.value
            elif cmd.axis == "z":
                dz += cmd.value
        elif cmd.kind == "rotate":
            if cmd.unit == "rad":
                radians[("roll", "pitch", "yaw").index(cmd.axis)] += cmd.value
            elif cmd.axis == "roll":
                droll += cmd.value
            elif cmd.axis == "pitch":
                dpitch += cmd.value
            elif cmd.axis == "yaw":
                dyaw += cmd.value
        elif cmd.kind == "grip":
            if cmd.unit == "width_cm":
                dwidth += cmd.value
            else:
                dgrip += cmd.value

    q = arm.quaternion_xyzw
    if any(radians):
        from scipy.spatial.transform import Rotation

        euler = Rotation.from_quat(q).as_euler("xyz")
        q = Rotation.from_euler("xyz", euler + radians).as_quat().tolist()
    for axis, deg in (("roll", droll), ("pitch", dpitch), ("yaw", dyaw)):
        if deg != 0.0:
            q = _quat_mul_xyzw(_axis_angle_quat_xyzw(axis, deg), q)
    norm = math.sqrt(sum(v * v for v in q)) or 1.0
    q_unit = (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm)

    carriage = arm.carriage_mm
    if dwidth:
        from wmllm.protocols.eef_delta.unified import snap_closed

        if carriage is None or not math.isfinite(gripper_width_scale) or gripper_width_scale <= 0:
            raise ValueError("Width commands require a calibrated gripper")
        width = carriage * gripper_width_scale / 10
        target = 0.0 if snap_closed(width, dwidth) else width + dwidth
        carriage = max(0.0, target * 10 / gripper_width_scale)
    if carriage is not None:
        carriage = max(0.0, carriage + dgrip)
    elif dgrip:
        raise ValueError("Grip commands require a measured carriage")
    return ArmState(
        position_mm=(
            arm.position_mm[0] + dx,
            arm.position_mm[1] + dy,
            arm.position_mm[2] + dz,
        ),
        quaternion_xyzw=q_unit,
        carriage_mm=carriage,
        qpos=arm.qpos,
    )


class FineARTEeDeltaProtocol:
    """ee_delta_mm_deg_v3 action protocol for dual-arm end-effector control."""

    protocol_id = "ee_delta_mm_deg_v3"

    def __init__(
        self,
        *,
        position_unit: str = "cm",
        allow_null_progress: bool = True,
        robot_prompt: str | None = None,
        arms: tuple[str, ...] = ("left", "right"),
        max_steps_per_turn: int = 24,
        max_move_mm: float = 300.0,
        max_rotate_deg: float = 90.0,
        max_grip_delta_mm: float = 80.0,
        dynamic_views: bool = False,
    ) -> None:
        if position_unit not in {"mm", "cm"}:
            raise ValueError(f"position_unit must be 'mm' or 'cm', got {position_unit!r}")
        if max_steps_per_turn < 1:
            raise ValueError("max_steps_per_turn must be >= 1")
        self.position_unit = position_unit
        self.allow_null_progress = allow_null_progress
        self.robot_prompt = robot_prompt
        self.dynamic_views = dynamic_views
        self.arms = arms
        self.max_steps_per_turn = max_steps_per_turn
        self.max_move_mm = max_move_mm
        self.max_rotate_deg = max_rotate_deg
        self.max_grip_delta_mm = max_grip_delta_mm

    def render_system(self, *, think_mode: ThinkMode = ThinkMode.FAST) -> str:
        if self.robot_prompt is not None:
            base = render_fast_system(
                self.robot_prompt,
                allow_null_progress=self.allow_null_progress,
                position_unit=self.position_unit,
            )
        else:
            views = "\n".join(f"{idx}. {name}" for idx, (_, name) in enumerate(CAMERAS, 1))
            progress_rule = (
                'Set "progress" to a short description of the current subtask. Use null if unknown.'
                if self.allow_null_progress
                else 'Set "progress" to a short description of the current subtask.'
            )
            base = "\n\n".join(
                (
                    "Use the current images and robot state to choose the next executable steps.",
                    "ROBOT\nA dual-arm robot with an end effector and a symmetric gripper on each arm.",
                    f"IMAGES\nCamera views appear in this order:\n{views}",
                    (f"ACTIONS\nUse move (x/y/z in {self.position_unit}), rotate (roll/pitch/yaw in deg), "
                     "grip (delta in mm), or wait."),
                    "RESPONSE FORMAT\nReturn one JSON object without reasoning text. "
                    + progress_rule
                    + '\n{"progress":"<current subtask>","steps":[{"left":["<command>"],"right":["<command>"]}]}',
                )
            )
        if self.dynamic_views:
            base = re.sub(r"IMAGES\n.*?(?=\n\n)", "IMAGES\nUse only the views listed for this turn.", base, flags=re.DOTALL)
        if think_mode != ThinkMode.FAST:
            base = base.replace(
                "Return one JSON object without reasoning text. ",
                "After closing </think>, return one JSON object. ",
            )
        if think_mode == ThinkMode.SLOW_SHORT:
            return (
                base
                + "\n\nTHINKING MODE\nYou may include a concise <think>...</think> block "
                "summarizing target object state, object relations, and verification checks "
                "before the JSON object."
            )
        if think_mode == ThinkMode.SLOW_FREE:
            return base + FREE_SLOW_SYSTEM_ADDENDUM
        if think_mode == ThinkMode.SLOW:
            return base + CAUSAL_SLOW_SYSTEM_ADDENDUM
        return base

    def render_user(
        self,
        task: TaskSpec,
        observation: Observation,
        *,
        turn: int,
        feedback: str | None = None,
    ) -> str:
        state_payload = observation.to_state_payload(position_unit=self.position_unit)
        variable = self.dynamic_views or task.env_name in {"fineart_replay", "inspatio_mujoco"}
        if not variable and len(observation.frames) in (0, len(CAMERAS)):
            payload: dict = {
                "task": task.instruction,
                "state": state_payload,
            }
            if observation.control is not None:
                payload["control"] = observation.control
            return render_fast_user(payload, turn=turn, feedback=feedback)

        # Support non-4-camera embodiments (e.g., 2- or 3-camera RoboTwin / LIBERO / LeRobot rigs)
        sections = [
            "\n".join("<image>" for _ in observation.frames),
            f"TASK\n{task.instruction}",
            f"TURN {turn}",
        ]
        if feedback:
            sections.append(f"PREVIOUS TURN FEEDBACK\n{feedback}")
        state_lines = []
        for arm in self.arms:
            if arm not in state_payload:
                continue
            st = state_payload[arm]
            p_unit = "cm" if "position_cm" in st else "mm"
            pos = st[f"position_{p_unit}"]
            state_lines.append(
                f"{arm.title()} end-effector position {pos} {p_unit}, "
                f"quaternion (x, y, z, w) {st['quaternion_xyzw']}, "
                f"gripper carriage {st['carriage_mm']} mm."
            )
        sections.append("CURRENT STATE\n" + "\n".join(state_lines))
        if observation.control is not None:
            sections.append("CONTROL\n" + json.dumps(observation.control, ensure_ascii=False))
        sections.append("CAMERA ORDER\n" + (", ".join(f.camera for f in observation.frames) or "No images this turn"))
        sections.append(
            "Return one JSON object with the current progress and the next action steps."
        )
        return "\n\n".join(sections)

    def _parse_command(self, command: str) -> ParsedCommand:
        if command == "wait":
            return ParsedCommand(kind="wait", axis=None, value=0.0, unit="")
        if not isinstance(command, str) or not (match := _COMMAND_RE.fullmatch(command.strip())):
            raise ParseError(f"Invalid command syntax: {command!r}")
        kind, axis, grip, raw_num = match.groups()
        kind = grip or kind
        if (kind, axis) not in COMMAND_ORDER:
            raise ParseError(f"Unsupported command/axis: ({kind!r}, {axis!r})")
        val_dec = Decimal(raw_num)
        val = float(val_dec)
        if not math.isfinite(val) or val == 0.0:
            raise ParseError(f"Command value must be finite and nonzero: {command!r}")

        if kind == "move":
            mm_val = val * 10.0 if self.position_unit == "cm" else val
            if abs(mm_val) > self.max_move_mm:
                raise ParseError(
                    f"Move magnitude {mm_val:.2f} mm exceeds safety limit {self.max_move_mm:.2f} mm"
                )
            return ParsedCommand(kind="move", axis=axis, value=mm_val, unit="mm")
        if kind == "rotate":
            if abs(val) > self.max_rotate_deg:
                raise ParseError(
                    f"Rotate magnitude {val:.2f} deg exceeds safety limit {self.max_rotate_deg:.2f} deg"
                )
            return ParsedCommand(kind="rotate", axis=axis, value=val, unit="deg")
        if abs(val) > self.max_grip_delta_mm:
            raise ParseError(
                f"Grip delta {val:.2f} mm exceeds safety limit {self.max_grip_delta_mm:.2f} mm"
            )
        return ParsedCommand(kind="grip", axis=None, value=val, unit="mm")

    def _parse_arm_commands(self, raw_commands: object, arm: str) -> tuple[ParsedCommand, ...]:
        if not isinstance(raw_commands, list) or not 1 <= len(raw_commands) <= len(COMMAND_ORDER):
            raise ParseError(f"Arm {arm!r} expects 1..{len(COMMAND_ORDER)} commands")
        parsed = tuple(self._parse_command(cmd) for cmd in raw_commands)
        if any(cmd.kind == "wait" for cmd in parsed):
            if len(parsed) != 1:
                raise ParseError(f"Arm {arm!r}: 'wait' must be the sole command")
            return parsed
        order = [COMMAND_ORDER.index((cmd.kind, cmd.axis)) for cmd in parsed]
        if order != sorted(set(order)):
            raise ParseError(
                f"Arm {arm!r}: commands must have unique axes in roll/pitch/yaw/x/y/z/grip order"
            )
        return parsed

    def parse_response(
        self,
        raw_text: str,
        *,
        think_mode: ThinkMode = ThinkMode.FAST,
    ) -> ActionBatch:
        reasoning, body = split_think_and_body(raw_text)
        if think_mode == ThinkMode.FAST and reasoning:
            raise ParseError("Non-empty <think> block is not allowed in FAST mode")
        if think_mode == ThinkMode.SLOW_FREE and not reasoning.strip():
            raise ParseError("Expected non-empty natural reasoning inside <think>...</think> in SLOW_FREE mode")
        if think_mode == ThinkMode.SLOW:
            if not reasoning.strip():
                raise ParseError("Expected non-empty causal reasoning inside <think>...</think> in SLOW mode")
            from .causal import CausalTrace, extract_sim_probes

            cleaned = reasoning.strip()
            if "<sim>" in cleaned or "</sim>" in cleaned:
                probes = extract_sim_probes(cleaned, strict=True)
                if not probes:
                    raise ParseError("Malformed <sim>...</sim> probe inside <think>")
            elif cleaned.startswith(("{", "```")):
                CausalTrace.from_json(cleaned)
        payload = _extract_json_object(body)
        progress = payload.get("progress")
        if progress is not None and not isinstance(progress, str):
            raise ParseError("'progress' must be a string or null")
        if not self.allow_null_progress and (not progress or not progress.strip()):
            raise ParseError("'progress' must be a nonempty string")

        raw_steps = payload.get("steps")
        if not isinstance(raw_steps, list) or not 1 <= len(raw_steps) <= self.max_steps_per_turn:
            raise ParseError(
                f"'steps' must be a list of 1..{self.max_steps_per_turn} action steps"
            )

        parsed_steps: list[dict[str, tuple[ParsedCommand, ...]]] = []
        for idx, step in enumerate(raw_steps):
            if not isinstance(step, dict):
                raise ParseError(f"Step {idx} must be a JSON object")
            unknown_arms = set(step) - set(self.arms)
            if unknown_arms:
                raise ParseError(f"Step {idx} has unknown arm keys: {sorted(unknown_arms)}")
            missing_arms = set(self.arms) - set(step)
            if missing_arms:
                raise ParseError(f"Step {idx} is missing arm keys: {sorted(missing_arms)}")
            parsed_steps.append(
                {arm: self._parse_arm_commands(step[arm], arm) for arm in self.arms}
            )

        return ActionBatch(
            raw_text=raw_text,
            progress=progress,
            steps=tuple(parsed_steps),
            reasoning=reasoning,
            protocol_id=self.protocol_id,
            position_unit=self.position_unit,
        )


class EefDeltaProtocol:
    """Physical cm/rad control for single-arm and bimanual policy clients."""

    protocol_id = "eef_delta_cm_rad_v4"
    position_unit = "cm"

    def __init__(
        self, *, embodiment: str = "FineART", arms: tuple[str, ...] = ("left", "right"),
        frame: str = "Use the fixed world frame with +z up.",
        reference_point: str = "Position is the measured end-effector reference point.",
        width_cm: float | None = None, cameras=None, include_subtask: bool = True,
        action_mode: str = "adaptive", max_steps_per_turn: int = 4,
        gripper_width_scale: float = 2.0, max_move_cm: float = 30.0,
        max_rotate_rad: float = math.pi / 2, max_width_delta_cm: float | None = None,
    ):
        from wmllm.protocols.eef_delta.unified import control_request
        from wmllm.protocols.robot_profile import ARMS, SINGLE

        self.arms = tuple(arms)
        if self.arms not in (ARMS, SINGLE):
            raise ValueError("Expected left and right arms or a single arm")
        name = embodiment.casefold()
        if width_cm is None:
            if "aloha" in name or "robotwin" in name:
                width_cm = 9.0
            elif "panda" in name or "libero" in name or self.arms == SINGLE:
                width_cm = 8.0
            else:
                width_cm = 8.8
        if max_width_delta_cm is None:
            max_width_delta_cm = width_cm
        for value in (width_cm, gripper_width_scale, max_move_cm, max_rotate_rad, max_width_delta_cm):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Width, scale and safety limits must be finite and positive")
        self.embodiment, self.frame, self.reference_point = embodiment, frame, reference_point
        self.width_cm, self.gripper_width_scale = width_cm, gripper_width_scale
        self.max_move_cm, self.max_rotate_rad = max_move_cm, max_rotate_rad
        self.max_width_delta_cm = max_width_delta_cm
        self.include_subtask = include_subtask
        self.action_mode = action_mode
        self.max_steps_per_turn = max_steps_per_turn
        self.instruction, self.allowed_kinds = control_request(action_mode, include_subtask, max_steps_per_turn)
        if cameras is None:
            cameras = dict(CAMERAS)
            if self.arms == SINGLE:
                cameras = {"ext1": "Exterior camera", "wrist": "Wrist camera"}
            elif "aloha" in name or "robotwin" in name:
                cameras = {"head_camera": "Overview", "left_camera": "Left wrist", "right_camera": "Right wrist"}
        self.cameras = dict(cameras) if isinstance(cameras, dict) else {key: key for key in cameras}

    def render_system(self, *, think_mode: ThinkMode = ThinkMode.FAST) -> str:
        from wmllm.protocols.eef_delta.unified import render_unified_delta_system

        system = render_unified_delta_system(
            robot={
                "embodiment": self.embodiment, "arms": self.arms, "frame": self.frame,
                "reference_point": self.reference_point, "camera_rules": "Use the labeled views in the current turn.",
            },
            width=self.width_cm, cameras="\n".join(f"- {k}: {v}" for k, v in self.cameras.items()),
            task="Follow the task in the current user message.",
            think_mode="fast" if think_mode == ThinkMode.FAST else "cot",
        )
        if think_mode == ThinkMode.SLOW:
            system += (
                "\nInside <think> include at least one causal probe "
                '<sim>{"skill":{"kind":"grasp","arm":"left","pos_cm":[x,y,z]},'
                '"pred":{"outcome":"progressed","failure":null},"verdict":"commit"}</sim>. '
                'Use the candidate skill and its predicted physical outcome, with verdict "reject" or "commit".'
            )
        return system

    def _measurement(self, observation: Observation) -> dict:
        from scipy.spatial.transform import Rotation

        from wmllm.protocols.robot_profile import source_part_keys

        state = {}
        widths = observation.extra.get("gripper_width_cm")
        for side in self.arms:
            pose, jaw = source_part_keys(side)
            arm = observation.arms[side]
            angles = Rotation.from_quat(arm.quaternion_xyzw).as_euler("xyz").tolist()
            state[pose] = {
                **dict(zip(("x", "y", "z"), (round(v / 10, 1) for v in arm.position_mm), strict=True)),
                **dict(zip(("roll", "pitch", "yaw"), (round(v, 2) for v in angles), strict=True)),
            }
            width = widths.get(side, widths.get(jaw)) if isinstance(widths, dict) else widths
            if width is None:
                if arm.carriage_mm is None:
                    raise ValueError(f"Missing measured gripper width for {side}")
                width = arm.carriage_mm * self.gripper_width_scale / 10
            if not 0 <= width <= self.width_cm:
                raise ValueError(f"Measured width outside {side} gripper range")
            state[jaw] = {"width": round(width, 1)}
        return state

    def render_user(
        self, task: TaskSpec, observation: Observation, *, turn: int, feedback: str | dict | None = None,
    ) -> str:
        from wmllm.protocols.eef_delta.unified import render_unified_user_prefix

        header = f"TASK\n{task.instruction}\n\nTURN {turn}\n"
        if isinstance(feedback, str):
            if feedback:
                header += f"Previous turn feedback: {feedback}\n"
            feedback = None
        prefix = render_unified_user_prefix(
            self._measurement(observation), instruction=self.instruction, feedback=feedback, arms=self.arms,
        )
        # The caller supplies the actual image bytes in observation.frames order.
        images = "".join(f"[{frame.camera}]<image>" for frame in observation.frames)
        return header + prefix + images

    def _commands(self, step, side):
        from wmllm.protocols.robot_profile import source_part_keys

        pose, jaw = source_part_keys(side)
        commands = []
        for kind, axis in COMMAND_ORDER:
            value = step[jaw]["width"] if kind == "grip" else step[pose][axis]
            if not value:
                continue
            if kind == "move":
                limit, unit, scale = self.max_move_cm, "mm", 10.0
            elif kind == "rotate":
                limit, unit, scale = self.max_rotate_rad, "rad", 1.0
            else:
                limit, unit, scale = self.max_width_delta_cm, "width_cm", 1.0
            if abs(value) > limit or not math.isfinite(value * scale):
                raise ParseError(f"{side} {kind} exceeds safety limit {limit:g}")
            commands.append(ParsedCommand(kind, axis, value * scale, unit))
        return tuple(commands) or (ParsedCommand("wait", None, 0.0, ""),)

    def parse_response(self, raw_text: str, *, think_mode: ThinkMode = ThinkMode.FAST) -> ActionBatch:
        from wmllm.protocols.eef_delta.unified import parse_unified_delta_reply

        try:
            parsed = parse_unified_delta_reply(
                raw_text, arms=self.arms, require_subtask=self.include_subtask,
                think_mode="fast" if think_mode == ThinkMode.FAST else "cot",
                allowed_kinds=self.allowed_kinds, max_actions=self.max_steps_per_turn,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ParseError(str(exc)) from exc
        if think_mode == ThinkMode.SLOW:
            from .causal import extract_sim_probes

            probes = extract_sim_probes(parsed.reasoning, strict=True)
            if not probes or len(probes) != parsed.reasoning.count("<sim>"):
                raise ParseError("SLOW requires valid <sim>...</sim> probes")
        return ActionBatch(
            raw_text=raw_text, progress=parsed.subtask, reasoning=parsed.reasoning,
            steps=tuple({side: self._commands(step, side) for side in self.arms} for step in parsed.steps),
            protocol_id=self.protocol_id, position_unit=self.position_unit,
        )
