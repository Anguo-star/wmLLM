"""Privileged RL verification interfaces: sparse terminal 0/1, potential-based net progress, and hierarchical RLVR."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any, Protocol

from wmllm.api.types import StepOutcome, VerifyResult


class Verifier(Protocol):
    """Evaluates episode progress/success from privileged environment state."""

    def reset(self, initial_privileged_state: dict[str, Any]) -> None: ...

    def evaluate(
        self,
        prev_privileged_state: dict[str, Any],
        curr_privileged_state: dict[str, Any],
        outcome: StepOutcome,
    ) -> VerifyResult: ...


class TerminalBinaryVerifier:
    """Fast-RUA / DeepSeek-R1 style sparse outcome 0/1 verifier (Track B default gold standard)."""

    def __init__(self, success_key: str = "task_success") -> None:
        self.success_key = success_key
        self._last_progress = 0.0

    def reset(self, initial_privileged_state: dict[str, Any]) -> None:
        self._last_progress = 1.0 if bool(initial_privileged_state.get(self.success_key)) else 0.0

    def evaluate(
        self,
        prev_privileged_state: dict[str, Any],
        curr_privileged_state: dict[str, Any],
        outcome: StepOutcome,
    ) -> VerifyResult:
        del prev_privileged_state
        succeeded = bool(outcome.success) or bool(curr_privileged_state.get(self.success_key))
        progress = 1.0 if succeeded else 0.0
        delta = progress - self._last_progress
        self._last_progress = progress
        return VerifyResult(
            progress=progress,
            progress_delta=delta,
            terminal_success=succeeded,
            stage_scores={"terminal": progress},
            reason="task_completed" if succeeded else "in_progress",
        )


@dataclass(frozen=True)
class StageSpec:
    """One weighted verifiable stage in a staged progress potential function."""

    name: str
    weight: float
    scorer: Callable[[dict[str, Any]], float]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class StagedProgressVerifier:
    """Potential-based net-delta verifier (Ng et al. 1999 / Neso-RL).

    Turn-level progress deltas sum telescopically to Phi(s_T) - Phi(s_0),
    guaranteeing optimal-policy invariance and zero oscillatory reward hacking.
    """

    def __init__(
        self,
        stages: Sequence[StageSpec],
        *,
        success_key: str = "task_success",
    ) -> None:
        if not stages:
            raise ValueError("StagedProgressVerifier requires at least one StageSpec")
        total_weight = sum(stage.weight for stage in stages)
        if total_weight <= 0 or any(stage.weight < 0 for stage in stages):
            raise ValueError("Stage weights must be nonnegative with positive sum")
        self.stages = tuple(
            StageSpec(stage.name, stage.weight / total_weight, stage.scorer)
            for stage in stages
        )
        self.success_key = success_key
        self._last_progress = 0.0

    def _compute(
        self, state: dict[str, Any], explicit_success: bool | None = None
    ) -> tuple[float, dict[str, float], bool]:
        succeeded = bool(explicit_success) or bool(state.get(self.success_key))
        scores = {stage.name: _clamp01(stage.scorer(state)) for stage in self.stages}
        if succeeded:
            return 1.0, scores, True
        progress = sum(stage.weight * scores[stage.name] for stage in self.stages)
        return _clamp01(progress), scores, False

    def reset(self, initial_privileged_state: dict[str, Any]) -> None:
        progress, _, _ = self._compute(initial_privileged_state)
        self._last_progress = progress

    def evaluate(
        self,
        prev_privileged_state: dict[str, Any],
        curr_privileged_state: dict[str, Any],
        outcome: StepOutcome,
    ) -> VerifyResult:
        del prev_privileged_state
        progress, scores, succeeded = self._compute(curr_privileged_state, outcome.success)
        delta = progress - self._last_progress
        self._last_progress = progress
        return VerifyResult(
            progress=progress,
            progress_delta=delta,
            terminal_success=succeeded,
            stage_scores=scores,
            reason="task_completed" if succeeded else f"progress={progress:.3f}",
        )


def default_pick_place_stages() -> tuple[StageSpec, ...]:
    """Standard 4-stage pick-and-place potential breakdown (0.2 / 0.2 / 0.2 / 0.4)."""
    return (
        StageSpec("approaching", 0.2, lambda s: float(s.get("approach_score", 0.0))),
        StageSpec("grasping", 0.2, lambda s: 1.0 if s.get("grasped") else 0.0),
        StageSpec("lifting", 0.2, lambda s: 1.0 if s.get("lifted") else 0.0),
        StageSpec("placing", 0.4, lambda s: 1.0 if s.get("placed") else 0.0),
    )


class OfflineFineARTVerifier:
    """Hierarchical gated & active-DoF scale-normalized RLVR verifier for Track A.

    Eliminates both `all-wait` zero-motion collapse AND tiny epsilon-twitch
    (`move x +0.1`) idle-DoF free-riding via strictly separated reward tiers:
      1. Kinematic safety violation (`not carriage_in_bounds`): progress = 0.0
         (with `RewardComposer.execution_error_penalty = -0.20` -> negative reward).
      2. Discrete intent mismatch (`not active_arm_exact` or `not grip_intent_ok`):
         progress in {0.0, 0.025}.
      3. Discrete intent matched:
         - Active DoFs (where expert actually moved: `zero_ade_k > active_tol_k`)
           are scored by exact relative error reduction `s_k = max(0, 1 - ADE_k / zero_ade_k)`.
           Stationary DoFs never contribute free additive points!
         - Stationary DoFs (where expert held steady) act as a multiplicative
           stability factor `P_hold = prod exp(-excess_k / hold_scale_k) in (0, 1]`,
           penalizing spurious wrist twists or unintended gripper motion.
         - `progress = 0.05 + 0.95 * (min_steps / max_steps) * mean_active(s_k) * P_hold`
           in [0.05, 1.00].
    """

    def __init__(
        self,
        *,
        active_eps: float = 1e-6,
        pos_hold_scale_mm: float = 3.0,
        rot_hold_scale_deg: float = 2.0,
        grip_hold_scale_mm: float = 1.0,
        strict_match_threshold: float = 0.75,
    ) -> None:
        self.active_eps = active_eps
        self.pos_hold_scale_mm = pos_hold_scale_mm
        self.rot_hold_scale_deg = rot_hold_scale_deg
        self.grip_hold_scale_mm = grip_hold_scale_mm
        self.strict_match_threshold = strict_match_threshold
        self._last_progress = 0.0

    def reset(self, initial_privileged_state: dict[str, Any]) -> None:
        del initial_privileged_state
        self._last_progress = 0.0

    def evaluate(
        self,
        prev_privileged_state: dict[str, Any],
        curr_privileged_state: dict[str, Any],
        outcome: StepOutcome,
    ) -> VerifyResult:
        del prev_privileged_state, outcome
        if not curr_privileged_state.get("evaluated"):
            return VerifyResult(
                progress=self._last_progress,
                progress_delta=0.0,
                terminal_success=False,
                stage_scores={},
                reason="not_evaluated",
            )

        in_bounds = bool(curr_privileged_state.get("carriage_in_bounds", True))
        if not in_bounds:
            delta = 0.0 - self._last_progress
            self._last_progress = 0.0
            return VerifyResult(
                progress=0.0,
                progress_delta=round(delta, 6),
                terminal_success=False,
                stage_scores={"safety": 0.0},
                reason="unsafe_carriage_out_of_bounds",
            )

        arm_exact = bool(curr_privileged_state.get("active_arm_exact", False))
        grip_ok = bool(
            curr_privileged_state.get(
                "grip_intent_ok", curr_privileged_state.get("grip_action_exact", False)
            )
        )
        if not (arm_exact and grip_ok):
            intent_credit = 0.025 * float(arm_exact) + 0.025 * float(grip_ok)
            delta = intent_credit - self._last_progress
            self._last_progress = intent_credit
            return VerifyResult(
                progress=round(intent_credit, 6),
                progress_delta=round(delta, 6),
                terminal_success=False,
                stage_scores={
                    "safety": 1.0,
                    "active_arm_gate": float(arm_exact),
                    "grip_action_gate": float(grip_ok),
                },
                reason="discrete_intent_mismatch",
            )

        dof_specs = (
            (
                "pos",
                float(curr_privileged_state["chunk_pos_ade_mm"]),
                float(curr_privileged_state["zero_pos_ade_mm"]),
                self.pos_hold_scale_mm,
            ),
            (
                "rot",
                float(curr_privileged_state["chunk_rot_so3_ade_deg"]),
                float(curr_privileged_state["zero_rot_so3_ade_deg"]),
                self.rot_hold_scale_deg,
            ),
            (
                "grip",
                float(curr_privileged_state["chunk_grip_ade_mm"]),
                float(curr_privileged_state["zero_grip_ade_mm"]),
                self.grip_hold_scale_mm,
            ),
        )

        active_scores: list[float] = []
        hold_stability = 1.0
        stage_scores: dict[str, float] = {
            "safety": 1.0,
            "active_arm_gate": 1.0,
            "grip_action_gate": 1.0,
        }

        for name, err_val, zero_val, hold_scale in dof_specs:
            if zero_val > self.active_eps:
                s_k = _clamp01(1.0 - err_val / zero_val)
                active_scores.append(s_k)
                stage_scores[f"{name}_active_score"] = round(s_k, 6)
            else:
                excess = max(0.0, err_val - zero_val)
                p_k = math.exp(-excess / hold_scale)
                hold_stability *= p_k
                stage_scores[f"{name}_hold_stability"] = round(p_k, 6)

        pred_n = max(1, int(curr_privileged_state.get("pred_steps", 1)))
        ref_n = max(1, int(curr_privileged_state.get("ref_steps", 1)))
        step_ratio = min(pred_n, ref_n) / max(pred_n, ref_n)
        stage_scores["step_ratio"] = round(step_ratio, 6)
        stage_scores["hold_stability"] = round(hold_stability, 6)

        active_mean = (
            sum(active_scores) / len(active_scores) if active_scores else 1.0
        )
        traj_quality = step_ratio * active_mean * hold_stability
        progress = _clamp01(0.05 + 0.95 * traj_quality)
        expert_match = (
            pred_n == ref_n
            and hold_stability >= self.strict_match_threshold
            and all(s >= self.strict_match_threshold for s in active_scores)
        )

        delta = progress - self._last_progress
        self._last_progress = progress
        reason = (
            "offline_expert_matched"
            if expert_match
            else f"active_mean={active_mean:.2f} hold={hold_stability:.2f}"
        )
        return VerifyResult(
            progress=round(progress, 6),
            progress_delta=round(delta, 6),
            terminal_success=expert_match,
            stage_scores=stage_scores,
            reason=reason,
        )


class BimanualCausalTraceVerifier:
    """Dual verifiable causal reward (`R_world` + `R_task` + `R_bridge`) verifier for `bimanual_code`.

    Consumes `causal_eval` computed inside `BimanualCodeWorkerBackend` so `AsyncEpisodeDriver`
    (`AReaL` RLVR) and `WmCausalTraceORM` (`ms-swift` GRPO) produce exact byte-parity rewards.
    """

    def __init__(self) -> None:
        self._last_progress = 0.0

    def reset(self, initial_privileged_state: dict[str, Any]) -> None:
        del initial_privileged_state
        self._last_progress = 0.0

    def evaluate(
        self,
        prev_privileged_state: dict[str, Any],
        curr_privileged_state: dict[str, Any],
        outcome: StepOutcome,
    ) -> VerifyResult:
        del prev_privileged_state
        causal_eval = curr_privileged_state.get("causal_eval")
        if not isinstance(causal_eval, dict):
            prog = _clamp01(float(curr_privileged_state.get("stage_progress", 0.0)))
            succeeded = bool(outcome.success) or bool(curr_privileged_state.get("task_success"))
            if succeeded:
                prog = 1.0
            delta = prog - self._last_progress
            self._last_progress = prog
            return VerifyResult(
                progress=round(prog, 6),
                progress_delta=round(delta, 6),
                terminal_success=succeeded,
                stage_scores={"stage_progress": prog},
                reason="task_completed" if succeeded else f"progress={prog:.3f}",
            )

        if not bool(causal_eval.get("carriage_in_bounds", True)) or causal_eval.get("execution_error") is not None:
            delta = 0.0 - self._last_progress
            self._last_progress = 0.0
            reason = (
                "carriage_out_of_bounds"
                if not bool(causal_eval.get("carriage_in_bounds", True))
                else "controller_execution_error"
            )
            return VerifyResult(
                progress=0.0,
                progress_delta=round(delta, 6),
                terminal_success=False,
                stage_scores={"safety": 0.0},
                reason=reason,
            )

        reward = _clamp01(float(causal_eval.get("reward", 0.0)))
        succeeded = bool(causal_eval.get("task_success", False))
        delta = reward - self._last_progress
        self._last_progress = reward
        return VerifyResult(
            progress=round(reward, 6),
            progress_delta=round(delta, 6),
            terminal_success=succeeded,
            stage_scores={
                "r_world": float(causal_eval.get("r_world", 0.0)),
                "r_task": float(causal_eval.get("r_task", 0.0)),
                "r_bridge": float(causal_eval.get("r_bridge", 0.0)),
            },
            reason="causal_task_succeeded" if succeeded else "partial_causal_rollout",
        )


def create_verifier(kind: str = "terminal_binary") -> Verifier:
    """Instantiate a built-in verifier by config name."""
    if kind == "terminal_binary":
        return TerminalBinaryVerifier()
    if kind == "staged_pick_place":
        return StagedProgressVerifier(default_pick_place_stages())
    if kind == "offline_fineart":
        return OfflineFineARTVerifier()
    if kind == "bimanual_causal_trace":
        return BimanualCausalTraceVerifier()
    raise ValueError(f"Unknown verifier kind: {kind!r}")
