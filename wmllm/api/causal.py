"""Grounded bimanual skill primitives, causal execution-trace contract,
and deterministic compilation down to `ee_delta_mm_deg_v3` action chunks.

Zero third-party heavy dependencies (pure Python standard library).
Bridges System-2 language-space multi-step causal rollout (`<think>{state, plan, delta_anchor}</think>`)
and System-1 quantitative `ee_delta_mm_deg_v3` action execution inside one unified VLM.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .protocol import FineARTEeDeltaProtocol, ParseError, compose_arm_step, split_think_and_body
from .types import ActionBatch, ArmState, ObjectAnchor, WorldState

SKILL_KINDS: frozenset[str] = frozenset(
    {
        "grasp",
        "place",
        "hold_stabilize",
        "handover",
        "articulate",
        "push_clear",
        "simultaneous",
    }
)
VALID_ARMS: frozenset[str] = frozenset({"left", "right"})
VALID_PARTS: frozenset[str] = frozenset(
    {"center", "left_end", "right_end", "top_rim", "handle", "insert_tip"}
)
VALID_AXES: frozenset[str] = frozenset({"x", "y", "z", "-x", "-y", "-z", "upright"})
OUTCOME_CATEGORIES: frozenset[str] = frozenset(
    {
        "progressed",
        "no_visible_change",
        "missed_grasp",
        "slipped_or_dropped",
        "collision_or_knocked",
        "misaligned",
        "wrong_target",
        "out_of_bounds",
        "uncertain",
    }
)


VALID_HELD_BY: frozenset[str] = frozenset({"none", "left", "right", "both"})
VALID_STABILIZED_BY: frozenset[str] = frozenset({"none", "left", "right"})


def _round_vec3(v: Any, *, field_name: str) -> tuple[float, float, float]:
    if not isinstance(v, list | tuple) or len(v) != 3:
        raise ParseError(f"{field_name!r} must be a 3-element [x, y, z] list in cm")
    parsed: list[float] = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, int | float | str):
            raise ParseError(f"{field_name!r} contains invalid coordinate {x!r}")
        try:
            fx = float(x)
        except (TypeError, ValueError) as exc:
            raise ParseError(f"{field_name!r} contains non-numeric coordinate {x!r}") from exc
        if not math.isfinite(fx):
            raise ParseError(f"{field_name!r} contains non-finite coordinate: {v!r}")
        parsed.append(round(fx, 1))
    return (parsed[0], parsed[1], parsed[2])


@dataclass(frozen=True)
class BimanualSkill:
    """Spatially grounded bimanual skill primitive (zero privileged simulator object IDs).

    Every primitive addresses targets by visually observable workspace coordinates (`pos_cm` in
    Trossen world frame), affordance part (`part`), and motion/alignment vector (`axis` / `delta_cm`).
    """

    kind: str
    arm: str | None = None
    target: str | None = None
    pos_cm: tuple[float, float, float] | None = None
    part: str | None = None
    axis: str | None = None
    delta_cm: tuple[float, float, float] | None = None
    to_arm: str | None = None
    left: BimanualSkill | None = None
    right: BimanualSkill | None = None

    def __post_init__(self) -> None:
        if self.kind not in SKILL_KINDS:
            raise ParseError(f"Unsupported bimanual skill kind {self.kind!r}; expected one of {sorted(SKILL_KINDS)}")
        if self.kind == "simultaneous":
            if self.left is None and self.right is None:
                raise ParseError("'simultaneous' skill requires at least one of 'left' or 'right' sub-skills")
            if self.left is not None and self.left.kind == "simultaneous":
                raise ParseError("Nested 'simultaneous' inside 'simultaneous' is not allowed")
            if self.right is not None and self.right.kind == "simultaneous":
                raise ParseError("Nested 'simultaneous' inside 'simultaneous' is not allowed")
            return

        if self.kind == "handover":
            if self.arm not in VALID_ARMS or self.to_arm not in VALID_ARMS or self.arm == self.to_arm:
                raise ParseError(
                    f"'handover' requires distinct 'arm' (from) and 'to_arm' in {{'left', 'right'}}, "
                    f"got arm={self.arm!r}, to_arm={self.to_arm!r}"
                )
        else:
            if self.arm not in VALID_ARMS:
                raise ParseError(f"Skill {self.kind!r} requires arm in {{'left', 'right'}}, got {self.arm!r}")

        if self.pos_cm is None:
            raise ParseError(f"Skill {self.kind!r} requires spatial anchor 'pos_cm' ([x, y, z] in cm)")
        if self.part is not None and self.part not in VALID_PARTS:
            raise ParseError(f"Unsupported affordance part {self.part!r}; expected one of {sorted(VALID_PARTS)}")
        if self.axis is not None and self.axis not in VALID_AXES:
            raise ParseError(f"Unsupported axis {self.axis!r}; expected one of {sorted(VALID_AXES)}")
        if self.kind in {"articulate", "push_clear"} and self.delta_cm is None:
            raise ParseError(f"Skill {self.kind!r} requires 'delta_cm' ([dx, dy, dz] displacement in cm)")

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "simultaneous":
            return {
                "kind": "simultaneous",
                "left": None if self.left is None else self.left.to_dict(),
                "right": None if self.right is None else self.right.to_dict(),
            }
        out: dict[str, Any] = {"kind": self.kind, "arm": self.arm}
        if self.to_arm is not None:
            out["to_arm"] = self.to_arm
        if self.target is not None:
            out["target"] = self.target
        if self.pos_cm is not None:
            out["pos_cm"] = [round(v, 1) for v in self.pos_cm]
        if self.part is not None:
            out["part"] = self.part
        if self.axis is not None:
            out["axis"] = self.axis
        if self.delta_cm is not None:
            out["delta_cm"] = [round(v, 1) for v in self.delta_cm]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BimanualSkill:
        if not isinstance(data, dict) or "kind" not in data:
            raise ParseError(f"Skill entry must be a JSON object with 'kind', got {data!r}")
        kind = str(data["kind"]).strip()
        if kind == "simultaneous":
            raw_l = data.get("left")
            raw_r = data.get("right")
            left_sk = None if raw_l in (None, "wait") else cls.from_dict(raw_l)
            right_sk = None if raw_r in (None, "wait") else cls.from_dict(raw_r)
            return cls(kind="simultaneous", left=left_sk, right=right_sk)

        arm = data.get("arm") or data.get("from_arm")
        pos_cm = _round_vec3(data["pos_cm"], field_name="pos_cm") if "pos_cm" in data else None
        delta_cm = (
            _round_vec3(data["delta_cm"], field_name="delta_cm")
            if data.get("delta_cm") is not None
            else None
        )
        return cls(
            kind=kind,
            arm=None if arm is None else str(arm),
            target=None if data.get("target") is None else str(data["target"]),
            pos_cm=pos_cm,
            part=None if data.get("part") is None else str(data["part"]),
            axis=None if data.get("axis") is None else str(data["axis"]),
            delta_cm=delta_cm,
            to_arm=None if data.get("to_arm") is None else str(data["to_arm"]),
        )


@dataclass(frozen=True)
class CausalPlanStep:
    """One forward causal rollout node `(skill_k -> pred_state_k, expected_outcome)`."""

    skill: BimanualSkill
    pred_state: WorldState
    expected_outcome: str = "progressed"

    def __post_init__(self) -> None:
        if self.expected_outcome not in OUTCOME_CATEGORIES:
            raise ParseError(
                f"Invalid expected_outcome {self.expected_outcome!r}; "
                f"expected one of {sorted(OUTCOME_CATEGORIES)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill": self.skill.to_dict(),
            "pred_state": self.pred_state.to_dict(),
            "expected_outcome": self.expected_outcome,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CausalPlanStep:
        if not isinstance(data, dict) or "skill" not in data or "pred_state" not in data:
            raise ParseError("Each plan step must contain 'skill' and 'pred_state'")
        ps = data["pred_state"]
        if not isinstance(ps, dict):
            raise ParseError("'pred_state' must be a JSON object")
        return cls(
            skill=BimanualSkill.from_dict(data["skill"]),
            pred_state=WorldState.from_dict(ps),
            expected_outcome=str(data.get("expected_outcome") or "progressed"),
        )


@dataclass(frozen=True)
class ArmDeltaAnchor:
    """Proprioceptive-anchored coordinate subtraction bridging qualitative plan -> quantitative `ee_delta`."""

    current_pos_cm: tuple[float, float, float]
    target_pos_cm: tuple[float, float, float]
    delta_cm: tuple[float, float, float]
    target_carriage_mm: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "current_pos_cm": [round(v, 1) for v in self.current_pos_cm],
            "target_pos_cm": [round(v, 1) for v in self.target_pos_cm],
            "delta_cm": [round(v, 1) for v in self.delta_cm],
        }
        if self.target_carriage_mm is not None:
            out["target_carriage_mm"] = round(self.target_carriage_mm, 2)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArmDeltaAnchor:
        cur = _round_vec3(data["current_pos_cm"], field_name="current_pos_cm")
        tgt = _round_vec3(data["target_pos_cm"], field_name="target_pos_cm")
        dlt = (
            _round_vec3(data["delta_cm"], field_name="delta_cm")
            if "delta_cm" in data
            else (round(tgt[0] - cur[0], 1), round(tgt[1] - cur[1], 1), round(tgt[2] - cur[2], 1))
        )
        tc = data.get("target_carriage_mm")
        return cls(
            current_pos_cm=cur,
            target_pos_cm=tgt,
            delta_cm=dlt,
            target_carriage_mm=None if tc is None else float(tc),
        )


@dataclass(frozen=True)
class CausalTrace:
    """Internalized multi-step causal reasoning payload inside `<think>...</think>`."""

    state: WorldState
    plan: tuple[CausalPlanStep, ...]
    diagnosis: str | None = None
    counterfactual_rejected: str | None = None
    delta_anchor: dict[str, ArmDeltaAnchor] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"state": self.state.to_dict()}
        if self.diagnosis:
            out["diagnosis"] = self.diagnosis
        if self.counterfactual_rejected:
            out["counterfactual_rejected"] = self.counterfactual_rejected
        out["plan"] = [step.to_dict() for step in self.plan]
        if self.delta_anchor:
            out["delta_anchor"] = {arm: anc.to_dict() for arm, anc in sorted(self.delta_anchor.items())}
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CausalTrace:
        if not isinstance(data, dict):
            raise ParseError("Causal <think> payload must be a JSON object")
        raw_state = data.get("state") or data.get("state_0") or data.get("state_t")
        if not isinstance(raw_state, dict):
            raise ParseError("Causal <think> payload requires a 'state' object")
        raw_plan = data.get("plan")
        if not isinstance(raw_plan, list) or not raw_plan:
            raise ParseError("Causal <think> payload requires a non-empty 'plan' list")
        steps = tuple(CausalPlanStep.from_dict(item) for item in raw_plan)
        raw_da = data.get("delta_anchor") or {}
        da: dict[str, ArmDeltaAnchor] = {}
        if isinstance(raw_da, dict):
            for arm, val in raw_da.items():
                if arm in VALID_ARMS and isinstance(val, dict):
                    da[arm] = ArmDeltaAnchor.from_dict(val)
        return cls(
            state=WorldState.from_dict(raw_state),
            plan=steps,
            diagnosis=None if data.get("diagnosis") is None else str(data["diagnosis"]),
            counterfactual_rejected=(
                None if data.get("counterfactual_rejected") is None else str(data["counterfactual_rejected"])
            ),
            delta_anchor=da,
        )

    @classmethod
    def from_json(cls, raw_json: str) -> CausalTrace:
        cleaned = raw_json.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 3 and lines[-1].strip() == "```":
                cleaned = "\n".join(lines[1:-1]).strip()
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ParseError(f"<think> block is not valid JSON: {exc.msg}") from exc
        return cls.from_dict(obj)


_SIM_PROBE_RE = re.compile(r"<sim>(.*?)</sim>", re.DOTALL)


@dataclass(frozen=True)
class SimProbe:
    """Inline verifiable world-model probe `<sim>{skill, pred, verdict}</sim>` inside natural `<think>`."""

    skill: BimanualSkill
    pred_outcome: str = "progressed"
    pred_failure: str | None = None
    pred_objects: dict[str, dict[str, Any]] = field(default_factory=dict)
    pred_arms_cm: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    verdict: str = "commit"
    from_step: int | None = None
    # Two grasps can share a spatial target while differing in closure or wrist orientation.
    steps_mm: list[dict[str, list[str]]] | None = None

    def __post_init__(self) -> None:
        if self.steps_mm is not None:
            FineARTEeDeltaProtocol(position_unit="mm").parse_response(
                json.dumps({"progress": "probe", "steps": self.steps_mm})
            )
        if self.pred_outcome not in OUTCOME_CATEGORIES:
            raise ParseError(
                f"Unsupported <sim> pred.outcome {self.pred_outcome!r}; expected one of {sorted(OUTCOME_CATEGORIES)}"
            )
        if self.verdict not in {"reject", "commit"}:
            raise ParseError(f"Unsupported <sim> verdict {self.verdict!r}; expected 'reject' or 'commit'")
        if self.from_step is not None and (isinstance(self.from_step, bool) or not isinstance(self.from_step, int) or self.from_step < 0):
            raise ParseError(f"Invalid <sim> from_step {self.from_step!r}; expected non-negative int")

    def to_dict(self) -> dict[str, Any]:
        pred: dict[str, Any] = {
            "outcome": self.pred_outcome,
            "failure": self.pred_failure,
        }
        if self.pred_arms_cm:
            pred["arm_cm"] = {k: list(v) for k, v in sorted(self.pred_arms_cm.items())}
        if self.pred_objects:
            pred["obj"] = dict(self.pred_objects)
        out: dict[str, Any] = {
            "skill": self.skill.to_dict(),
            "pred": pred,
            "verdict": self.verdict,
        }
        if self.steps_mm is not None:
            out["steps_mm"] = self.steps_mm
        if self.from_step is not None:
            out["from_step"] = self.from_step
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimProbe:
        if not isinstance(data, dict) or not isinstance(data.get("skill"), dict):
            raise ParseError("<sim> probe must be a JSON object with a 'skill' dict")
        pred = data.get("pred")
        if not isinstance(pred, dict):
            raise ParseError("<sim> probe requires a 'pred' dict")
        outcome = str(pred.get("outcome") or "progressed")
        fail = pred.get("failure") or pred.get("failure_code")
        raw_arms = pred.get("arm_cm") or {}
        arms_cm: dict[str, tuple[float, float, float]] = {}
        if not isinstance(raw_arms, dict):
            raise ParseError("<sim> pred.arm_cm must be a JSON object")
        for arm_k, coords in raw_arms.items():
            if arm_k not in VALID_ARMS:
                raise ParseError(f"Unsupported arm key {arm_k!r} in <sim> pred.arm_cm")
            arms_cm[arm_k] = _round_vec3(coords, field_name=f"pred.arm_cm.{arm_k}")
        raw_objs = pred.get("obj") or pred.get("objects") or {}
        if not isinstance(raw_objs, dict):
            raise ParseError("<sim> pred.obj must be a JSON object")
        objs: dict[str, dict[str, Any]] = {}
        for oname, odict in raw_objs.items():
            if not isinstance(odict, dict):
                raise ParseError(f"<sim> pred.obj.{oname} must be a JSON object")
            clean_odict: dict[str, Any] = {}
            if "pos_cm" in odict and odict["pos_cm"] is not None:
                clean_odict["pos_cm"] = list(_round_vec3(odict["pos_cm"], field_name=f"pred.obj.{oname}.pos_cm"))
            if "held_by" in odict and odict["held_by"] is not None:
                hb = str(odict["held_by"])
                if hb not in VALID_HELD_BY:
                    raise ParseError(f"Invalid held_by {hb!r} in <sim> pred.obj.{oname}")
                clean_odict["held_by"] = hb
            if "stabilized_by" in odict and odict["stabilized_by"] is not None:
                sb = str(odict["stabilized_by"])
                if sb not in VALID_STABILIZED_BY:
                    raise ParseError(f"Invalid stabilized_by {sb!r} in <sim> pred.obj.{oname}")
                clean_odict["stabilized_by"] = sb
            if "zone" in odict and odict["zone"] is not None:
                zn = str(odict["zone"]).strip()
                if not zn:
                    raise ParseError(f"Empty zone in <sim> pred.obj.{oname}")
                clean_odict["zone"] = zn
            objs[str(oname)] = clean_odict
        verdict = str(data.get("verdict") or ("reject" if fail else "commit"))
        if verdict == "commit_goal":
            verdict = "commit"
        f_step = data.get("from_step")
        parsed_f_step: int | None = None
        if f_step is not None:
            if isinstance(f_step, bool) or not isinstance(f_step, int):
                raise ParseError(f"<sim> from_step must be an integer, got {f_step!r}")
            if f_step < 0:
                raise ParseError(f"<sim> from_step must be >= 0, got {f_step}")
            parsed_f_step = f_step
        return cls(
            skill=BimanualSkill.from_dict(data["skill"]),
            pred_outcome=outcome,
            pred_failure=None if fail is None else str(fail),
            pred_objects=objs,
            pred_arms_cm=arms_cm,
            verdict=verdict,
            from_step=parsed_f_step,
            steps_mm=data.get("steps_mm"),
        )


def format_sim_probe(probe: SimProbe) -> str:
    """Format a single-line inline `<sim>{...}</sim>` probe."""
    return "<sim>" + json.dumps(probe.to_dict(), ensure_ascii=False, separators=(",", ":")) + "</sim>"


MAX_SIM_PROBES_PER_RESPONSE = 12


def extract_sim_probes(
    think_text: str,
    *,
    strict: bool = False,
    max_probes: int | None = MAX_SIM_PROBES_PER_RESPONSE,
) -> tuple[SimProbe, ...]:
    """Extract inline `<sim>{...}</sim>` probes from a natural-language `<think>` block."""
    if not think_text:
        return ()
    if strict and think_text.count("<sim>") != think_text.count("</sim>"):
        raise ParseError("Unbalanced <sim>...</sim> tags inside <think>")
    probes: list[SimProbe] = []
    for match in _SIM_PROBE_RE.finditer(think_text):
        if max_probes is not None and len(probes) >= max_probes:
            if strict:
                raise ParseError(f"Too many <sim> probes inside <think> (max {max_probes})")
            break
        raw_inner = match.group(1).strip()
        try:
            parsed = json.loads(raw_inner)
            probes.append(SimProbe.from_dict(parsed))
        except Exception as exc:
            if strict:
                raise ParseError(f"Invalid <sim> probe JSON: {exc}") from exc
    return tuple(probes)


@dataclass(frozen=True)
class ParsedCausalResponse:
    """Unified parsed VLM output supporting FAST, natural Free-CoT, inline `<sim>` CoT, and JSON CausalTrace."""

    trace: CausalTrace | None
    action: ActionBatch
    sim_probes: tuple[SimProbe, ...] = ()
    reasoning: str = ""

    @property
    def is_slow(self) -> bool:
        return bool(self.reasoning.strip()) or self.trace is not None or bool(self.sim_probes)


def parse_causal_response(
    raw_text: str,
    *,
    protocol: FineARTEeDeltaProtocol | None = None,
    require_trace: bool = False,
    require_reasoning: bool = False,
) -> ParsedCausalResponse:
    """Parse FAST, natural Free-CoT, inline `<sim>` CoT, or JSON `CausalTrace` responses."""
    proto = protocol or FineARTEeDeltaProtocol(position_unit="cm")
    reasoning, _ = split_think_and_body(raw_text)
    trace: CausalTrace | None = None
    probes: tuple[SimProbe, ...] = ()
    cleaned = reasoning.strip()

    if cleaned:
        if "<sim>" in cleaned or "</sim>" in cleaned:
            probes = extract_sim_probes(cleaned, strict=True)
        elif cleaned.startswith("{") or cleaned.startswith("```"):
            trace = CausalTrace.from_json(cleaned)
        elif require_trace:
            raise ParseError("Expected structured causal trace or <sim> probes inside <think>...</think>")
    else:
        if require_trace:
            raise ParseError("Expected structured causal trace inside <think>...</think>, got empty reasoning")
        if require_reasoning:
            raise ParseError("Expected non-empty reasoning inside <think>...</think>")

    from .types import ThinkMode

    p_mode = ThinkMode.SLOW_SHORT if cleaned else ThinkMode.FAST
    action = proto.parse_response(raw_text, think_mode=p_mode)
    return ParsedCausalResponse(trace=trace, action=action, sim_probes=probes, reasoning=cleaned)


def render_causal_response(
    think_or_trace: CausalTrace | str | None,
    action_payload: dict[str, Any],
) -> str:
    """Render canonical single-VLM output string (`<think>...</think>{progress, steps}` or FAST JSON)."""
    body_str = json.dumps(action_payload, ensure_ascii=False, separators=(",", ":"))
    if think_or_trace is None or (isinstance(think_or_trace, str) and not think_or_trace.strip()):
        return body_str
    if isinstance(think_or_trace, str):
        think_str = think_or_trace.strip()
    else:
        think_str = json.dumps(think_or_trace.to_dict(), ensure_ascii=False, separators=(",", ":"))
    return f"<think>\n{think_str}\n</think>\n{body_str}"


def _format_move_cmds(
    dx_cm: float,
    dy_cm: float,
    dz_cm: float,
    *,
    grip_delta_mm: float = 0.0,
    position_unit: str = "cm",
    max_step_cm: float = 28.0,
) -> list[str]:
    scale = 1.0 if position_unit == "cm" else 10.0
    decimals = 2 if position_unit == "cm" else 1
    min_q = 0.01 if position_unit == "cm" else 0.1
    cmds: list[str] = []
    for axis, val_cm in (("x", dx_cm), ("y", dy_cm), ("z", dz_cm)):
        if not math.isfinite(val_cm) or abs(val_cm) > max_step_cm + 1e-6:
            raise ValueError(
                f"Single-step move {axis}={val_cm:.2f} cm exceeds max_step_cm={max_step_cm:.2f} cm without segmentation"
            )
        q = round(val_cm * scale, decimals)
        if abs(q) >= min_q:
            cmds.append(f"move {axis} {q:+.{decimals}f}")
    g_q = round(grip_delta_mm, 2)
    if abs(g_q) >= 0.05:
        cmds.append(f"grip {g_q:+.2f}")
    return cmds or ["wait"]


def build_arm_delta_anchors(
    skill: BimanualSkill,
    arms: dict[str, ArmState],
) -> dict[str, ArmDeltaAnchor]:
    """Compute proprioceptive-anchored relative deltas in cm for all active arms in `skill`."""
    anchors: dict[str, ArmDeltaAnchor] = {}
    if skill.kind == "simultaneous":
        if skill.left is not None:
            anchors.update(build_arm_delta_anchors(skill.left, arms))
        if skill.right is not None:
            anchors.update(build_arm_delta_anchors(skill.right, arms))
        return anchors

    if skill.kind == "handover" and skill.arm in arms and skill.to_arm in arms and skill.pos_cm is not None:
        tx, ty, tz = skill.pos_cm
        src_off_y = 3.2 if skill.arm == "left" else -3.2
        if skill.part == "insert_tip":
            dst_off_y = -9.0 if skill.arm == "left" else 9.0
        elif skill.part == "left_end":
            dst_off_y = -8.2 if skill.arm == "left" else 8.2
        elif skill.part == "right_end":
            dst_off_y = 3.2 if skill.arm == "left" else -3.2
        else:
            dst_off_y = -3.2 if skill.arm == "left" else 3.2
        for side, y_off, tgt_grip in ((skill.arm, src_off_y, 10.0), (skill.to_arm, dst_off_y, 10.0)):
            cur = tuple(round(v / 10.0, 1) for v in arms[side].position_mm)
            tgt = (round(tx, 1), round(ty + y_off, 1), round(tz, 1))
            anchors[side] = ArmDeltaAnchor(
                current_pos_cm=cur,  # type: ignore[arg-type]
                target_pos_cm=tgt,
                delta_cm=(round(tgt[0] - cur[0], 1), round(tgt[1] - cur[1], 1), round(tgt[2] - cur[2], 1)),
                target_carriage_mm=tgt_grip,
            )
        return anchors

    if skill.arm in arms and skill.pos_cm is not None:
        cur = tuple(round(v / 10.0, 1) for v in arms[skill.arm].position_mm)
        base_tgt = skill.pos_cm
        if skill.kind in {"articulate", "push_clear"} and skill.delta_cm is not None:
            tgt = (
                round(base_tgt[0] + skill.delta_cm[0], 1),
                round(base_tgt[1] + skill.delta_cm[1], 1),
                round(base_tgt[2] + skill.delta_cm[2], 1),
            )
        else:
            tgt = base_tgt
        tgt_grip: float | None = None
        if skill.kind in {"grasp", "articulate"}:
            tgt_grip = 10.0
        elif skill.kind == "place":
            tgt_grip = 36.0
        elif skill.kind in {"hold_stabilize", "push_clear"}:
            tgt_grip = 4.0
        anchors[skill.arm] = ArmDeltaAnchor(
            current_pos_cm=cur,  # type: ignore[arg-type]
            target_pos_cm=tgt,
            delta_cm=(round(tgt[0] - cur[0], 1), round(tgt[1] - cur[1], 1), round(tgt[2] - cur[2], 1)),
            target_carriage_mm=tgt_grip,
        )
    return anchors


def _split_3d_segments(
    dx: float,
    dy: float,
    dz: float,
    *,
    seg_limit_cm: float = 9.8,
    max_segs: int = 3,
    hard_axis_limit_cm: float = 27.5,
) -> list[tuple[float, float, float]]:
    """Segment a 3D translation into smooth substeps without exceeding protocol per-step move limits."""
    dist_cm = math.sqrt(dx * dx + dy * dy + dz * dz)
    min_required = max(1, int(math.ceil(max(abs(dx), abs(dy), abs(dz)) / hard_axis_limit_cm)))
    n_seg = max(min_required, min(max_segs, max(1, int(math.ceil(dist_cm / seg_limit_cm)))))
    return [(dx / n_seg, dy / n_seg, dz / n_seg) for _ in range(n_seg)]


def _compile_single_arm_substeps(
    skill: BimanualSkill,
    arm_state: ArmState,
    *,
    position_unit: str = "cm",
) -> list[list[str]]:
    """Compile one arm's grounded skill into FineART-calibrated `< 98 mm` substeps arriving accurately at `skill.pos_cm`."""
    assert skill.pos_cm is not None
    cx, cy, cz = (v / 10.0 for v in arm_state.position_mm)
    tx, ty, tz = skill.pos_cm
    cur_grip = arm_state.carriage_mm

    if skill.kind == "grasp":
        hover_z = max(tz + 8.0, 12.0)
        app_segs = _split_3d_segments(tx - cx, ty - cy, hover_z - cz, seg_limit_cm=9.8, max_segs=3)
        open_delta = max(0.0, min(24.0, 36.0 - cur_grip))
        g_after_1 = cur_grip + open_delta
        close_delta = max(-28.0, 10.0 - g_after_1)
        out: list[list[str]] = []
        for idx, (sx, sy, sz) in enumerate(app_segs):
            out.append(
                _format_move_cmds(
                    sx,
                    sy,
                    sz,
                    grip_delta_mm=open_delta if idx == 0 else 0.0,
                    position_unit=position_unit,
                )
            )
        out.append(_format_move_cmds(0.0, 0.0, tz - hover_z, grip_delta_mm=close_delta, position_unit=position_unit))
        for lx, ly, lz in _split_3d_segments(0.0, 0.0, 15.5, seg_limit_cm=8.0, max_segs=2):
            out.append(_format_move_cmds(lx, ly, lz, position_unit=position_unit))
        return out

    if skill.kind == "place":
        hover_z = max(tz + 8.0, 12.0)
        app_segs = _split_3d_segments(tx - cx, ty - cy, hover_z - cz, seg_limit_cm=12.0, max_segs=2)
        open_delta = min(28.0, max(0.0, 36.0 - cur_grip))
        out = [_format_move_cmds(sx, sy, sz, position_unit=position_unit) for sx, sy, sz in app_segs]
        out.append(_format_move_cmds(0.0, 0.0, tz - hover_z, grip_delta_mm=open_delta, position_unit=position_unit))
        out.append(_format_move_cmds(0.0, 0.0, 9.0, position_unit=position_unit))
        return out

    if skill.kind == "hold_stabilize":
        hover_z = tz + 4.0
        app_segs = _split_3d_segments(tx - cx, ty - cy, hover_z - cz, seg_limit_cm=9.8, max_segs=3)
        close_pad = max(-32.0, min(0.0, 4.0 - cur_grip))
        out = []
        for idx, (sx, sy, sz) in enumerate(app_segs):
            out.append(
                _format_move_cmds(
                    sx,
                    sy,
                    sz,
                    grip_delta_mm=close_pad if idx == 0 else 0.0,
                    position_unit=position_unit,
                )
            )
        out.append(_format_move_cmds(0.0, 0.0, (tz - 0.5) - hover_z, position_unit=position_unit))
        out.append(["wait"])
        return out

    if skill.kind in {"articulate", "push_clear"}:
        assert skill.delta_cm is not None
        hover_z = tz + 4.0
        app_segs = _split_3d_segments(tx - cx, ty - cy, hover_z - cz, seg_limit_cm=9.8, max_segs=3)
        target_g = 10.0 if skill.kind == "articulate" else 4.0
        g_delta = max(-32.0, min(28.0, target_g - cur_grip))
        out = [_format_move_cmds(sx, sy, sz, position_unit=position_unit) for sx, sy, sz in app_segs]
        out.append(_format_move_cmds(0.0, 0.0, tz - hover_z, grip_delta_mm=g_delta, position_unit=position_unit))
        for ax, ay, az in _split_3d_segments(
            skill.delta_cm[0],
            skill.delta_cm[1],
            skill.delta_cm[2],
            seg_limit_cm=8.5,
            max_segs=2,
        ):
            out.append(_format_move_cmds(ax, ay, az, position_unit=position_unit))
        return out

    return [["wait"], ["wait"], ["wait"]]


def _pad_seqs(left_seq: list[list[str]], right_seq: list[list[str]]) -> tuple[list[list[str]], list[list[str]]]:
    n = max(len(left_seq), len(right_seq))
    while len(left_seq) < n:
        left_seq.append(["wait"])
    while len(right_seq) < n:
        right_seq.append(["wait"])
    return left_seq, right_seq


def compile_skill_to_ee_delta_payload(
    skill: BimanualSkill,
    arms: dict[str, ArmState],
    *,
    progress: str | None = None,
    position_unit: str = "cm",
) -> dict[str, Any]:
    """Compile a grounded `BimanualSkill` relative to `arms` into a valid `ee_delta_mm_deg_v3` JSON dict."""
    left_seq: list[list[str]] = [["wait"], ["wait"], ["wait"]]
    right_seq: list[list[str]] = [["wait"], ["wait"], ["wait"]]

    if skill.kind == "simultaneous":
        if skill.left is not None:
            left_seq = _compile_single_arm_substeps(skill.left, arms["left"], position_unit=position_unit)
        if skill.right is not None:
            right_seq = _compile_single_arm_substeps(skill.right, arms["right"], position_unit=position_unit)
        left_seq, right_seq = _pad_seqs(left_seq, right_seq)
    elif skill.kind == "handover":
        assert skill.arm in VALID_ARMS and skill.to_arm in VALID_ARMS and skill.pos_cm is not None
        tx, ty, tz = skill.pos_cm
        src_arm = skill.arm
        dst_arm = skill.to_arm
        src_st = arms[src_arm]
        dst_st = arms[dst_arm]
        scx, scy, scz = (v / 10.0 for v in src_st.position_mm)
        dcx, dcy, dcz = (v / 10.0 for v in dst_st.position_mm)
        # Keep >= 6.4 cm Y separation between left (+Y) and right (-Y) grippers while honoring requested `skill.part`!
        src_y = ty + (3.2 if src_arm == "left" else -3.2)
        if skill.part == "insert_tip":
            dst_y = ty + (-7.2 if src_arm == "left" else 7.2)
        elif skill.part == "left_end":
            dst_y = ty + (-8.2 if src_arm == "left" else 8.2)
        elif skill.part == "right_end":
            dst_y = ty + (3.2 if src_arm == "left" else -3.2)
        else:
            dst_y = ty + (-3.2 if src_arm == "left" else 3.2)
        open_dst = max(0.0, min(24.0, 36.0 - dst_st.carriage_mm))
        close_dst = max(-28.0, 10.0 - (dst_st.carriage_mm + open_dst))
        release_src = min(28.0, max(6.0, 36.0 - src_st.carriage_mm))

        src_app = _split_3d_segments(tx - scx, src_y - scy, tz - scz, seg_limit_cm=9.8, max_segs=3)
        dst_app = _split_3d_segments(tx - dcx, dst_y - dcy, (tz + 4.0) - dcz, seg_limit_cm=9.8, max_segs=3)
        n_app = max(len(src_app), len(dst_app))
        src_seq = [_format_move_cmds(sx, sy, sz, position_unit=position_unit) for sx, sy, sz in src_app]
        while len(src_seq) < n_app:
            src_seq.append(["wait"])
        dst_seq: list[list[str]] = []
        for idx, (dx_s, dy_s, dz_s) in enumerate(dst_app):
            dst_seq.append(
                _format_move_cmds(
                    dx_s,
                    dy_s,
                    dz_s,
                    grip_delta_mm=open_dst if idx == 0 else 0.0,
                    position_unit=position_unit,
                )
            )
        while len(dst_seq) < n_app:
            dst_seq.append(["wait"])

        src_seq.append(["wait"])
        dst_seq.append(_format_move_cmds(0.0, 0.0, -6.4, grip_delta_mm=close_dst, position_unit=position_unit))

        src_seq.append(
            _format_move_cmds(
                0.0,
                9.0 if src_arm == "left" else -9.0,
                3.0,
                grip_delta_mm=release_src,
                position_unit=position_unit,
            )
        )
        dst_seq.append(_format_move_cmds(0.0, 0.0, 4.4, position_unit=position_unit))
        if src_arm == "left":
            left_seq, right_seq = src_seq, dst_seq
        else:
            right_seq, left_seq = src_seq, dst_seq
    elif skill.arm == "left":
        left_seq = _compile_single_arm_substeps(skill, arms["left"], position_unit=position_unit)
        left_seq, right_seq = _pad_seqs(left_seq, [["wait"]])
    elif skill.arm == "right":
        right_seq = _compile_single_arm_substeps(skill, arms["right"], position_unit=position_unit)
        left_seq, right_seq = _pad_seqs([["wait"]], right_seq)

    steps = [{"left": l_cmds, "right": r_cmds} for l_cmds, r_cmds in zip(left_seq, right_seq)]
    while len(steps) > 1 and steps[-1]["left"] == ["wait"] and steps[-1]["right"] == ["wait"]:
        steps.pop()

    prog = progress or f"{skill.kind}:{skill.target or 'bimanual'}"
    return {"progress": prog, "steps": steps}


def compile_skill_to_ee_delta(
    skill: BimanualSkill,
    arms: dict[str, ArmState],
    *,
    progress: str | None = None,
    position_unit: str = "cm",
) -> ActionBatch:
    """Compile a grounded `BimanualSkill` into a validated `ActionBatch`."""
    payload = compile_skill_to_ee_delta_payload(
        skill,
        arms,
        progress=progress,
        position_unit=position_unit,
    )
    proto = FineARTEeDeltaProtocol(position_unit=position_unit)
    return proto.parse_response(json.dumps(payload, ensure_ascii=False))


def _mat3_mul(
    a: tuple[tuple[float, float, float], ...],
    b: tuple[tuple[float, float, float], ...],
) -> tuple[tuple[float, float, float], ...]:
    return tuple(
        tuple(a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] for j in range(3))
        for i in range(3)
    )


def _mat3_vec(m: tuple[tuple[float, float, float], ...], v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _axis_rot3(axis_idx: int, sign: float, angle: float) -> tuple[tuple[float, float, float], ...]:
    th = sign * angle
    c, s = math.cos(th), math.sin(th)
    if axis_idx == 0:
        return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))
    if axis_idx == 1:
        return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def _mat3_to_quat_xyzw(m: tuple[tuple[float, float, float], ...]) -> tuple[float, float, float, float]:
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2][1] - m[1][2]) / s
        qy = (m[0][2] - m[2][0]) / s
        qz = (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        qw = (m[2][1] - m[1][2]) / s
        qx = 0.25 * s
        qy = (m[0][1] + m[1][0]) / s
        qz = (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        qw = (m[0][2] - m[2][0]) / s
        qx = (m[0][1] + m[1][0]) / s
        qy = 0.25 * s
        qz = (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        qw = (m[1][0] - m[0][1]) / s
        qx = (m[0][2] + m[2][0]) / s
        qy = (m[1][2] + m[2][1]) / s
        qz = 0.25 * s
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    return (qx / n, qy / n, qz / n, qw / n)


_TROSSEN_JOINTS: tuple[tuple[tuple[float, float, float], int, float, float, float], ...] = (
    ((0.0, 0.0, 0.05725), 2, 1.0, -3.054326, 3.054326),
    ((0.02, 0.0, 0.04625), 1, 1.0, 0.0, 3.141593),
    ((-0.264, 0.0, 0.0), 1, -1.0, 0.0, 2.356194),
    ((0.245, 0.0, 0.06), 1, -1.0, -1.570796, 1.570796),
    ((0.06775, 0.0, 0.0455), 2, -1.0, -1.570796, 1.570796),
    ((0.02895, 0.0, -0.0455), 0, 1.0, -3.141593, 3.141593),
)
_TROSSEN_SITE_OFFSET = (0.156062, 0.0, 0.0)


def _trossen_fk_and_jac(
    side: str,
    q: list[float],
) -> tuple[
    tuple[float, float, float],
    tuple[tuple[float, float, float], ...],
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
]:
    if side == "left":
        p = (0.0, 0.915, 0.0)
        r = _axis_rot3(2, 1.0, -math.pi * 0.5)
    else:
        p = (0.0, 0.0, 0.0)
        r = _axis_rot3(2, 1.0, math.pi * 0.5)
    j_origins: list[tuple[float, float, float]] = []
    j_axes: list[tuple[float, float, float]] = []
    for idx, (off, ax_i, sign, _, _) in enumerate(_TROSSEN_JOINTS):
        dp = _mat3_vec(r, off)
        p = (p[0] + dp[0], p[1] + dp[1], p[2] + dp[2])
        j_origins.append(p)
        col = (r[0][ax_i] * sign, r[1][ax_i] * sign, r[2][ax_i] * sign)
        j_axes.append(col)
        r = _mat3_mul(r, _axis_rot3(ax_i, sign, q[idx]))
    ds = _mat3_vec(r, _TROSSEN_SITE_OFFSET)
    p_site = (p[0] + ds[0], p[1] + ds[1], p[2] + ds[2])
    jp: list[tuple[float, float, float]] = []
    for jo, ja in zip(j_origins, j_axes):
        rx, ry, rz = p_site[0] - jo[0], p_site[1] - jo[1], p_site[2] - jo[2]
        jp.append((ja[1] * rz - ja[2] * ry, ja[2] * rx - ja[0] * rz, ja[0] * ry - ja[1] * rx))
    return p_site, r, jp, j_axes


def make_pure_python_trossen_6dof_orientation_fn() -> Callable[[str, tuple[float, float, float]], tuple[float, float, float, float] | None]:
    """Pure standard-library exact Trossen 6-R URDF FK + nullspace IK orientation solver (zero MuJoCo/NumPy)."""
    home_by_side = {
        "left": [0.26, 0.62, 0.88, -0.48, 0.0, 0.0],
        "right": [-0.26, 0.62, 0.88, -0.48, 0.0, 0.0],
    }
    r_home_by_side = {s: _trossen_fk_and_jac(s, q0)[1] for s, q0 in home_by_side.items()}
    prev_q = {s: list(q0) for s, q0 in home_by_side.items()}

    def _solve(side: str, target_pos_mm: tuple[float, float, float]) -> tuple[float, float, float, float] | None:
        if side not in home_by_side:
            return None
        tgt = (target_pos_mm[0] / 1000.0, target_pos_mm[1] / 1000.0, target_pos_mm[2] / 1000.0)
        by = 0.915 if side == "left" else 0.0
        if math.hypot(tgt[0], tgt[1] - by) > 0.635:
            return None
        seeds = (
            prev_q[side],
            home_by_side[side],
            [0.0, 1.65, 1.95, -0.45, 0.0, 0.0],
            [0.85, 1.45, 0.65, 0.55, 0.65, 0.20],
            [-0.85, 1.45, 0.65, 0.55, -0.65, -0.20],
        )
        r_ref = r_home_by_side[side]
        if side == "right" and (
            (tgt[0] >= 0.226 and tgt[1] >= 0.340 and tgt[2] >= 0.11)
            or (tgt[0] >= 0.200 and tgt[1] <= 0.258)
        ):
            yaw_nat = math.atan2(tgt[1], max(0.08, tgt[0]))
            r_ref = _mat3_mul(_axis_rot3(2, 1.0, yaw_nat), _axis_rot3(1, 1.0, 0.48))
        best_q = list(prev_q[side])
        best_err = 1e9
        best_r = r_ref
        for s_idx, seed in enumerate(seeds):
            q = [max(lo, min(hi, float(v))) for v, (_, _, _, lo, hi) in zip(seed, _TROSSEN_JOINTS)]
            for _ in range(85):
                cur, r_cur, jp, jr = _trossen_fk_and_jac(side, q)
                ex, ey, ez = tgt[0] - cur[0], tgt[1] - cur[1], tgt[2] - cur[2]
                enorm = math.sqrt(ex * ex + ey * ey + ez * ez)
                cx = max(-0.08, min(0.08, ex))
                cy = max(-0.08, min(0.08, ey))
                cz = max(-0.08, min(0.08, ez))
                lam2 = max(1e-6, min(0.035 * 0.035, 0.05 * enorm * enorm + 1e-5))
                # 3x3 J @ J^T + lam2 * I
                a00 = sum(jp[k][0] * jp[k][0] for k in range(6)) + lam2
                a01 = sum(jp[k][0] * jp[k][1] for k in range(6))
                a02 = sum(jp[k][0] * jp[k][2] for k in range(6))
                a11 = sum(jp[k][1] * jp[k][1] for k in range(6)) + lam2
                a12 = sum(jp[k][1] * jp[k][2] for k in range(6))
                a22 = sum(jp[k][2] * jp[k][2] for k in range(6)) + lam2
                det = (
                    a00 * (a11 * a22 - a12 * a12)
                    - a01 * (a01 * a22 - a12 * a02)
                    + a02 * (a01 * a12 - a11 * a02)
                )
                if abs(det) < 1e-12:
                    break
                inv_d = 1.0 / det
                i00 = (a11 * a22 - a12 * a12) * inv_d
                i01 = (a02 * a12 - a01 * a22) * inv_d
                i02 = (a01 * a12 - a02 * a11) * inv_d
                i11 = (a00 * a22 - a02 * a02) * inv_d
                i12 = (a02 * a01 - a00 * a12) * inv_d
                i22 = (a00 * a11 - a01 * a01) * inv_d
                # J_pinv (6x3) = J^T @ inv(JJt)
                jpinv = [
                    (
                        jp[k][0] * i00 + jp[k][1] * i01 + jp[k][2] * i02,
                        jp[k][0] * i01 + jp[k][1] * i11 + jp[k][2] * i12,
                        jp[k][0] * i02 + jp[k][1] * i12 + jp[k][2] * i22,
                    )
                    for k in range(6)
                ]
                dq_pos = [jpinv[k][0] * cx + jpinv[k][1] * cy + jpinv[k][2] * cz for k in range(6)]
                # Nullspace orientation pull toward R_home
                dr_m = _mat3_mul(r_ref, ((r_cur[0][0], r_cur[1][0], r_cur[2][0]), (r_cur[0][1], r_cur[1][1], r_cur[2][1]), (r_cur[0][2], r_cur[1][2], r_cur[2][2])))
                er_raw = (0.5 * (dr_m[2][1] - dr_m[1][2]), 0.5 * (dr_m[0][2] - dr_m[2][0]), 0.5 * (dr_m[1][0] - dr_m[0][1]))
                er = tuple(max(-0.5, min(0.5, v)) for v in er_raw)
                g_rot = [0.22 * (jr[k][0] * er[0] + jr[k][1] * er[1] + jr[k][2] * er[2]) for k in range(6)]
                jg = (
                    sum(jp[k][0] * g_rot[k] for k in range(6)),
                    sum(jp[k][1] * g_rot[k] for k in range(6)),
                    sum(jp[k][2] * g_rot[k] for k in range(6)),
                )
                dq_null = [
                    g_rot[k] - (jpinv[k][0] * jg[0] + jpinv[k][1] * jg[1] + jpinv[k][2] * jg[2])
                    for k in range(6)
                ]
                if enorm < 5e-5 and math.sqrt(sum(v * v for v in dq_null)) < 1e-3:
                    break
                for k in range(6):
                    lo, hi = _TROSSEN_JOINTS[k][3], _TROSSEN_JOINTS[k][4]
                    step_k = max(-0.35, min(0.35, dq_pos[k] + dq_null[k]))
                    q[k] = max(lo, min(hi, q[k] + step_k))
            cur_f, r_f, _, _ = _trossen_fk_and_jac(side, q)
            err_cm = math.dist(tgt, cur_f) * 100.0
            jump = 0.0 if s_idx == 0 else 0.02 * math.sqrt(sum((a - b) ** 2 for a, b in zip(q, prev_q[side])))
            cost = err_cm + jump
            if cost < best_err:
                best_err = cost
                best_q = list(q)
                best_r = r_f
            if s_idx == 0 and err_cm < 0.05:
                break
            if err_cm < 0.01 and s_idx > 0 and best_err < 0.03:
                break
        prev_q[side] = best_q
        return _mat3_to_quat_xyzw(best_r)

    return _solve


def _has_non_identity_arm_quats(arms: dict[str, ArmState]) -> bool:
    return any(
        tuple(round(v, 4) for v in st.quaternion_xyzw) != (0.0, 0.0, 0.0, 1.0)
        for st in arms.values()
    )


def _quat_xyzw_to_mat3(q: tuple[float, float, float, float]) -> tuple[tuple[float, float, float], ...]:
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    )


def _world_rpy_deg_between_quats(
    q_from: tuple[float, float, float, float],
    q_to: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """Compute `(roll, pitch, yaw)` in deg such that `Rz(yaw) @ Ry(pitch) @ Rx(roll) @ R_from == R_to`."""
    rf = _quat_xyzw_to_mat3(q_from)
    rt = _quat_xyzw_to_mat3(q_to)
    # dR = rt @ rf^T
    dr = tuple(
        tuple(sum(rt[i][k] * rf[j][k] for k in range(3)) for j in range(3))
        for i in range(3)
    )
    sy = max(-1.0, min(1.0, -dr[2][0]))
    pitch = math.asin(sy)
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(dr[2][1], dr[2][2])
        yaw = math.atan2(dr[1][0], dr[0][0])
    else:
        roll = 0.0
        yaw = math.atan2(-dr[0][1], dr[1][1])
    return (round(math.degrees(roll), 1), round(math.degrees(pitch), 1), round(math.degrees(yaw), 1))


def upgrade_ee_delta_payload_6dof(
    payload: dict[str, Any],
    initial_arms: dict[str, ArmState],
    orientation_fn: Callable[[str, tuple[float, float, float]], tuple[float, float, float, float] | None],
    *,
    position_unit: str = "cm",
) -> dict[str, Any]:
    """Enrich a 3D `ee_delta` payload with reachable 6-DoF `rotate roll/pitch/yaw` commands per active step."""
    raw_steps = payload.get("steps") or []
    if not raw_steps:
        return payload
    proto = FineARTEeDeltaProtocol(position_unit=position_unit, max_steps_per_turn=max(24, len(raw_steps)))
    parsed = proto.parse_response(json.dumps(payload, ensure_ascii=False))
    curr_arms = dict(initial_arms)
    steps_6d: list[dict[str, list[str]]] = []

    for st_dict, p_step in zip(raw_steps, parsed.steps):
        new_st: dict[str, list[str]] = {}
        for side in ("left", "right"):
            cmds = list(st_dict.get(side) or ["wait"])
            if cmds == ["wait"] or side not in curr_arms:
                new_st[side] = cmds
                continue
            nxt_pos_only = compose_arm_step(curr_arms[side], p_step[side])
            has_explicit_rot = any(c.startswith("rotate ") for c in cmds)
            by_mm = 915.0 if side == "left" else 0.0
            rad_mm = math.hypot(nxt_pos_only.position_mm[0], nxt_pos_only.position_mm[1] - by_mm)
            steady_midair_carry = (
                8.0 <= curr_arms[side].carriage_mm <= 20.0
                and 8.0 <= nxt_pos_only.carriage_mm <= 20.0
                and nxt_pos_only.position_mm[2] >= 75.0
                and 340.0 <= rad_mm <= 575.0
            )
            if not has_explicit_rot and not steady_midair_carry:
                tgt_quat = orientation_fn(side, nxt_pos_only.position_mm)
                if tgt_quat is not None:
                    rr, rp, ry = _world_rpy_deg_between_quats(curr_arms[side].quaternion_xyzw, tgt_quat)
                    rot_cmds = [
                        f"rotate {ax_n} {deg_v:+.1f}"
                        for ax_n, deg_v in (("roll", rr), ("pitch", rp), ("yaw", ry))
                        if abs(deg_v) >= 0.1
                    ]
                    cmds = (rot_cmds + cmds) or ["wait"]
            new_st[side] = cmds
            other = "right" if side == "left" else "left"
            one_step = proto.parse_response(
                json.dumps({"progress": "p", "steps": [{side: cmds, other: ["wait"]}]}, ensure_ascii=False)
            )
            curr_arms[side] = compose_arm_step(curr_arms[side], one_step.steps[0][side])
        steps_6d.append(new_st)
    return {"progress": payload.get("progress"), "steps": steps_6d}


def compile_skill_chain_to_ee_delta_payload(
    skills: Sequence[BimanualSkill],
    initial_arms: dict[str, ArmState],
    *,
    progress: str | None = None,
    position_unit: str = "cm",
    max_steps: int = 24,
    allow_truncate: bool | None = None,
    orientation_fn: Callable[[str, tuple[float, float, float]], tuple[float, float, float, float] | None] | None = None,
) -> dict[str, Any]:
    """Roll `ArmState` forward across a multi-stage `skills` sequence to emit one long `ee_delta` chain."""
    if not skills:
        raise ValueError("compile_skill_chain_to_ee_delta_payload requires at least one BimanualSkill")
    eff_allow_truncate = (int(max_steps) < 24) if allow_truncate is None else bool(allow_truncate)
    stage_proto = FineARTEeDeltaProtocol(position_unit=position_unit, max_steps_per_turn=max(24, max_steps))
    curr_arms = dict(initial_arms)
    all_steps: list[dict[str, list[str]]] = []
    stage_labels: list[str] = []

    for sk_idx, sk in enumerate(skills):
        sub_payload = compile_skill_to_ee_delta_payload(sk, curr_arms, position_unit=position_unit)
        sub_batch = stage_proto.parse_response(json.dumps(sub_payload, ensure_ascii=False))
        for step_dict, parsed_step in zip(sub_payload["steps"], sub_batch.steps):
            if len(all_steps) >= max_steps:
                if not eff_allow_truncate:
                    raise ValueError(
                        f"Compiled skill chain exceeds max_steps={max_steps}; segment into multiple turns instead of truncating"
                    )
                break
            all_steps.append(step_dict)
            for side in ("left", "right"):
                if side in curr_arms:
                    curr_arms[side] = compose_arm_step(curr_arms[side], parsed_step[side])
        # When `hold_stabilize` is executed sequentially (not inside `simultaneous`) before another stage,
        # the holding arm releases stabilization before transitioning to the next sequential stage!
        if sk.kind == "hold_stabilize" and sk.arm in VALID_ARMS and (sk_idx + 1) < len(skills):
            if len(all_steps) >= max_steps:
                if not eff_allow_truncate:
                    raise ValueError(f"Compiled skill chain exceeds max_steps={max_steps} at release_hold transition")
            else:
                rel_arm = sk.arm
                assert rel_arm is not None
                other_arm = "right" if rel_arm == "left" else "left"
                open_pad = min(32.0, max(0.0, 36.0 - curr_arms[rel_arm].carriage_mm))
                rel_cmds = _format_move_cmds(0.0, 0.0, 6.0, grip_delta_mm=open_pad, position_unit=position_unit)
                rel_dict = {rel_arm: rel_cmds, other_arm: ["wait"]}
                rel_batch = stage_proto.parse_response(json.dumps({"progress": "release_hold", "steps": [rel_dict]}, ensure_ascii=False))
                all_steps.append(rel_dict)
                for side in ("left", "right"):
                    if side in curr_arms:
                        curr_arms[side] = compose_arm_step(curr_arms[side], rel_batch.steps[0][side])
        stage_labels.append(f"{sk.kind}({sk.target or 'bimanual'})")

    prog = progress or " -> ".join(stage_labels)
    result = {"progress": prog, "steps": all_steps}
    eff_ori_fn = orientation_fn
    if eff_ori_fn is None and _has_non_identity_arm_quats(initial_arms):
        eff_ori_fn = make_pure_python_trossen_6dof_orientation_fn()
    if eff_ori_fn is not None:
        result = upgrade_ee_delta_payload_6dof(
            result,
            initial_arms,
            eff_ori_fn,
            position_unit=position_unit,
        )
    return result


def compile_skill_chain_to_ee_delta(
    skills: Sequence[BimanualSkill],
    initial_arms: dict[str, ArmState],
    *,
    progress: str | None = None,
    position_unit: str = "cm",
    max_steps: int = 24,
) -> ActionBatch:
    """Compile a multi-stage grounded `BimanualSkill` sequence into a single long-horizon `ActionBatch`."""
    payload = compile_skill_chain_to_ee_delta_payload(
        skills,
        initial_arms,
        progress=progress,
        position_unit=position_unit,
        max_steps=max_steps,
    )
    proto = FineARTEeDeltaProtocol(position_unit=position_unit, max_steps_per_turn=max_steps)
    return proto.parse_response(json.dumps(payload, ensure_ascii=False))
