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
from collections.abc import Sequence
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


def _round_vec3(v: Any, *, field_name: str) -> tuple[float, float, float]:
    if not isinstance(v, list | tuple) or len(v) != 3:
        raise ParseError(f"{field_name!r} must be a 3-element [x, y, z] list in cm")
    vals = tuple(round(float(x), 1) for x in v)
    if not all(math.isfinite(x) for x in vals):
        raise ParseError(f"{field_name!r} contains non-finite coordinate: {v!r}")
    return vals  # type: ignore[return-value]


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

    def __post_init__(self) -> None:
        if self.pred_outcome not in OUTCOME_CATEGORIES:
            raise ParseError(
                f"Unsupported <sim> pred.outcome {self.pred_outcome!r}; expected one of {sorted(OUTCOME_CATEGORIES)}"
            )
        if self.verdict not in {"reject", "commit"}:
            raise ParseError(f"Unsupported <sim> verdict {self.verdict!r}; expected 'reject' or 'commit'")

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
        if isinstance(raw_arms, dict):
            for arm_k, coords in raw_arms.items():
                if arm_k in VALID_ARMS and isinstance(coords, list | tuple) and len(coords) == 3:
                    arms_cm[arm_k] = _round_vec3(coords, field_name=f"pred.arm_cm.{arm_k}")
        raw_objs = pred.get("obj") or pred.get("objects") or {}
        objs: dict[str, dict[str, Any]] = {}
        if isinstance(raw_objs, dict):
            for oname, odict in raw_objs.items():
                if isinstance(odict, dict):
                    objs[str(oname)] = dict(odict)
        verdict = str(data.get("verdict") or ("reject" if fail else "commit"))
        if verdict == "commit_goal":
            verdict = "commit"
        f_step = data.get("from_step")
        return cls(
            skill=BimanualSkill.from_dict(data["skill"]),
            pred_outcome=outcome,
            pred_failure=None if fail is None else str(fail),
            pred_objects=objs,
            pred_arms_cm=arms_cm,
            verdict=verdict,
            from_step=None if f_step is None else int(f_step),
        )


def format_sim_probe(probe: SimProbe) -> str:
    """Format a single-line inline `<sim>{...}</sim>` probe."""
    return "<sim>" + json.dumps(probe.to_dict(), ensure_ascii=False, separators=(",", ":")) + "</sim>"


def extract_sim_probes(think_text: str, *, strict: bool = False) -> tuple[SimProbe, ...]:
    """Extract inline `<sim>{...}</sim>` probes from a natural-language `<think>` block."""
    if not think_text:
        return ()
    if strict and think_text.count("<sim>") != think_text.count("</sim>"):
        raise ParseError("Unbalanced <sim>...</sim> tags inside <think>")
    probes: list[SimProbe] = []
    for match in _SIM_PROBE_RE.finditer(think_text):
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
        clamped_cm = max(-max_step_cm, min(max_step_cm, val_cm))
        q = round(clamped_cm * scale, decimals)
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
) -> list[tuple[float, float, float]]:
    """Segment a 3D translation into `1..max_segs` smooth substeps aligned with FineART `< 9.8 cm` step lengths."""
    dist_cm = math.sqrt(dx * dx + dy * dy + dz * dz)
    n_seg = min(max_segs, max(1, int(math.ceil(dist_cm / seg_limit_cm))))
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
            dst_y = ty + (-9.0 if src_arm == "left" else 9.0)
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
        dst_seq.append(_format_move_cmds(0.0, 0.0, -4.0, grip_delta_mm=close_dst, position_unit=position_unit))

        src_seq.append(
            _format_move_cmds(
                0.0,
                9.0 if src_arm == "left" else -9.0,
                3.0,
                grip_delta_mm=release_src,
                position_unit=position_unit,
            )
        )
        dst_seq.append(_format_move_cmds(0.0, 0.0, 2.0, position_unit=position_unit))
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


def compile_skill_chain_to_ee_delta_payload(
    skills: Sequence[BimanualSkill],
    initial_arms: dict[str, ArmState],
    *,
    progress: str | None = None,
    position_unit: str = "cm",
    max_steps: int = 24,
) -> dict[str, Any]:
    """Roll `ArmState` forward across a multi-stage `skills` sequence to emit one long `ee_delta` chain."""
    if not skills:
        raise ValueError("compile_skill_chain_to_ee_delta_payload requires at least one BimanualSkill")
    stage_proto = FineARTEeDeltaProtocol(position_unit=position_unit, max_steps_per_turn=max(24, max_steps))
    curr_arms = dict(initial_arms)
    all_steps: list[dict[str, list[str]]] = []
    stage_labels: list[str] = []

    for sk_idx, sk in enumerate(skills):
        sub_payload = compile_skill_to_ee_delta_payload(sk, curr_arms, position_unit=position_unit)
        sub_batch = stage_proto.parse_response(json.dumps(sub_payload, ensure_ascii=False))
        for step_dict, parsed_step in zip(sub_payload["steps"], sub_batch.steps):
            if len(all_steps) >= max_steps:
                break
            all_steps.append(step_dict)
            for side in ("left", "right"):
                if side in curr_arms:
                    curr_arms[side] = compose_arm_step(curr_arms[side], parsed_step[side])
        # When `hold_stabilize` is executed sequentially (not inside `simultaneous`) before another stage,
        # the holding arm releases stabilization before transitioning to the next sequential stage!
        if sk.kind == "hold_stabilize" and sk.arm in VALID_ARMS and (sk_idx + 1) < len(skills) and len(all_steps) < max_steps:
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
    return {"progress": prog, "steps": all_steps}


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
