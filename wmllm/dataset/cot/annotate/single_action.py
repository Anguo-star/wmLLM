"""Synthesize one action from its packet and causally available evidence."""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from wmllm.agent.backends import InvokeRequest, InvokeResult, ModelInvoker
from wmllm.agent.backends.invoke import (
    DataValidationError,
    InvalidUsageError,
    validate_stdlib_schema,
)
from wmllm.api.types import CameraFrame
from wmllm.dataset.cot.annotate.action_repair import atomic_repair_action_record
from wmllm.dataset.cot.annotate.compiler import (
    compress_prior_memory_window,
    merge_cot_issues,
    strip_pipeline_gripper_fields,
)
from wmllm.dataset.cot.annotate.model_io import (
    pack_step_views_for_request,
    prepare_isolated_harness_workdir,
    sanitize_causal_escalation_reason,
    scoped_causal_invoker,
)
from wmllm.dataset.cot.core.budget import BudgetedInvokerProxy, TokenBudgetTracker
from wmllm.dataset.cot.core.codec import (
    canonical_json,
    contains_nonfinite_number,
    sha256_hex,
    strict_nonneg_int,
    utf8_safe_text,
    validate_clean_utf8_text,
)
from wmllm.dataset.cot.core.contracts import (
    DEFAULT_GATE_MODE,
    OBJECTIVE_STRUCTURAL_ERROR_CODES,
    VALID_FRAME_PACKINGS,
    VALID_GATE_MODES,
    VALID_MEMORY_POLICIES,
    BudgetExceededError,
    CotIssue,
    MissingVisualEvidenceError,
    classify_fineart_aperture_grade,
    classify_fineart_opening_state,
)
from wmllm.dataset.cot.core.schema import (
    build_action_cot_schema,
    build_compact_post_frozen_cot_schema,
    build_cot_system_prompt,
    build_pre_state_stage_schema,
    build_shared_boundary_cot_schema,
)
from wmllm.dataset.cot.ingest.kinematics import extract_prominent_gripper_pivots
from wmllm.dataset.cot.ingest.packets import validate_and_resolve_packet_episode_key
from wmllm.dataset.cot.ingest.profiles import guard_droid_prompt
from wmllm.dataset.cot.kinematic_self_check import review_kinematic_issues
from wmllm.dataset.cot.validation.action_rules import (
    collect_cot_issues,
    validate_object_id,
)
from wmllm.dataset.cot.validation.causality import (
    is_causally_safe_prior_memory_entry,
    sanitize_causal_window_handoff,
    validate_supplied_boundary_evidence,
)


def aligned_motion(packet, kin, arms):
    """Fail closed on absent, partial, approximate or misaligned measurements."""
    import numpy as np

    if (
        not kin
        or not kin.get("pos_mm_is_exact_fk")
        or packet.get("exact_cartesian_mm") is False
    ):
        return None
    s, e = packet["start_frame"], packet["action_end_frame"]
    fps = packet.get("fps")
    if type(fps) not in (int, float) or not 0 < fps < math.inf:
        return None
    try:
        if list(kin.get("arm_names", arms)) != arms:
            return None
        for key, shape, tolerance, prefix in (
            ("pos_mm", (e - s + 1, len(arms), 3), 0.011, "eef"),
            ("grip", (e - s + 1, len(arms)), 0.00011, "grip"),
        ):
            data = kin[key][s : e + 1]
            if data.shape != shape or not np.isfinite(data).all():
                return None
            for idx, name in ((0, "start"), (-1, "end")):
                expected = packet.get(
                    f"eef_{name}_mm" if prefix == "eef" else f"grip_{name}"
                )
                if expected is not None and (
                    np.shape(expected) != data[idx].shape
                    or not np.allclose(data[idx], expected, rtol=0, atol=tolerance)
                ):
                    return None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return kin


def recent_anomaly(packet, prior):
    if any(
        packet.get(k)
        for k in (
            "recent_unresolved_anomaly",
            "attempt_flag",
            "slip",
            "retry",
            "regrasp",
            "slipping",
            "unresolved_anomalies",
        )
    ):
        return True
    recent = prior[-3:]
    if any(
        re.search(
            r"(?i)\b(?:slip\w*|retr(?:y|ied|ies)|unresolved|failed|dropped)\b",
            str(m.get("text", "")),
        )
        for m in recent
    ):
        return True
    # A confirmed observation exactly at this boundary supersedes older
    # uncertainty. Explicit adverse events above remain protected for K=3.
    if (
        recent
        and recent[-1].get("confirmed_frame") == packet["start_frame"]
        and recent[-1].get("memory_status") == "confirmed"
    ):
        recent = recent[-1:]
    return any(
        m.get("memory_status") == "uncertain"
        or re.search(r"(?i)\b(?:unconfirmed|uncertain)\b", str(m.get("text", "")))
        for m in recent
    )


def approach_and_preshape(packet, frozen, kin, cfg, prior):
    """An immediate subgoal candidate only. Contact and outcome remain visual decisions."""
    import numpy as np

    if (
        not cfg.get("calibrated_aperture")
        or not kin
        or not frozen
        or not kin.get("pos_mm_is_exact_fk")
        or packet.get("exact_cartesian_mm") is not True
        or recent_anomaly(packet, prior)
        or packet.get("gripper_action") in ("open", "transient_adjust")
        or any(
            g.get("contact_state") == "slipping"
            for g in frozen["state_before"]["grippers"].values()
        )
    ):
        return False
    s, e = packet["start_frame"], packet["action_end_frame"]
    for idx, arm in enumerate(cfg.get("arms") or ["left", "right"]):
        trajectory = (packet.get("trajectory_knots") or {}).get(arm, {})
        gripper = frozen["state_before"]["grippers"][arm]
        if (
            trajectory.get("active") is not True
            or trajectory.get("unit") != "cartesian_mm"
            or gripper["contact_state"] != "no_contact"
            or gripper["holding"] not in (None, "none")
            or any(
                leg.get("grip_trend") == "open" for leg in trajectory.get("legs", ())
            )
        ):
            continue
        g = kin["grip"][s : e + 1, idx]
        xyz = kin["pos_mm"][s : e + 1, idx]
        if (
            g[0] - g[-1] < 2
            or g.min() < 18
            or np.linalg.norm(xyz[-1] - xyz[0]) < 100
            or (g - np.minimum.accumulate(g)).max() >= 2
        ):
            continue
        half = int(np.argmax(g <= (g[0] + g[-1]) / 2))
        z = xyz[half:, 2]
        if (
            half <= 0.8 * (e - s)
            and z[0] - z[-1] >= 40
            and (z - np.minimum.accumulate(z)).max() < 5
        ):
            return True
    return False


def optimized_stage2_steps(packet, steps, frozen, prior, wrist_steps, kin, cfg):
    """Only drop measured quiet near-start samples, never the last interior sample."""
    import numpy as np

    s, e = packet["start_frame"], packet["action_end_frame"]
    clear = frozen and all(
        g["opening_state"] != "uncertain"
        and g["contact_state"] not in ("uncertain", "slipping")
        and g["holding"] != "uncertain"
        for g in frozen["state_before"]["grippers"].values()
    )
    history = (
        []
        if clear and not recent_anomaly(packet, prior)
        else [t for t in steps if t < s][-1:]
    )
    keep = [t for t in steps if t >= s]
    if not kin or not cfg.get("calibrated_aperture"):
        return history + keep
    rot = kin.get("rot_step")
    grip = kin["grip"][s : e + 1]
    pos = kin["pos_mm"][s : e + 1]
    if (
        not isinstance(rot, np.ndarray)
        or rot[s:e].shape != (e - s, grip.shape[1])
        or not np.isfinite(rot[s:e]).all()
    ):
        return history + keep
    protected = set(wrist_steps)
    for name in (
        "gripper_extrema_frames",
        "turning_point_frames",
        "wrist_detail_frames",
    ):
        protected.update(packet.get(name) or ())
    for info in (packet.get("trajectory_knots") or {}).values():
        for leg in info.get("legs", ()):
            protected.update((leg.get("from_frame"), leg.get("to_frame")))
    for g in grip.T:
        if np.ptp(g) > 0:
            protected.update(
                (
                    s + int(g.argmin()),
                    s + int(g.argmax()),
                    s + 1 + int(np.abs(np.diff(g)).argmax()),
                )
            )
            protected.update(
                s + int(t) for t in extract_prominent_gripper_pivots(g, 0.35)
            )
    interior = [f for f in keep if s < f < e]
    count = len(interior)
    for f in interior:
        n = f - s
        if count <= 1 or f in protected or n / packet["fps"] >= 0.10:
            continue
        # Include intermediate motion; an out-and-back must not cancel.
        if (
            np.linalg.norm(pos[: n + 1] - pos[0], axis=-1).max() < 5.0
            and np.ptp(grip[: n + 1], axis=0).max() < 0.35
            and np.abs(rot[s:f]).sum(axis=0).max() < 0.15
        ):
            keep.remove(f)
            count -= 1
    return history + keep


def merge_boundary_inventory(boundary, frozen):
    """Accept additions only. Replacing an existing ID is never an addition."""
    old = frozen["object_inventory"]
    after = boundary["state_after"]["objects"]
    old_ids = {obj["id"] for obj in frozen["state_before"]["objects"]}
    ids = {obj["id"] for obj in after}
    if (
        len(ids) != len(after)
        or len(old_ids) != len(frozen["state_before"]["objects"])
        or not old_ids <= ids
    ):
        raise ValueError("object_id_drift")
    if "object_inventory_after" in boundary:
        inventory = copy.deepcopy(boundary["object_inventory_after"])
        if not set(old["objects"]) <= set(inventory["objects"]):
            raise ValueError("inventory_id_drift")
    else:
        inventory = copy.deepcopy(old)
        for key in ("objects", "supports"):
            additions = boundary["new_" + key]
            if any(not name.strip() or validate_object_id(name) for name in additions):
                raise ValueError("invalid_inventory_delta")
            for name in additions:
                if name not in inventory[key]:
                    inventory[key].append(name)
        if not set(boundary["new_objects"]) <= ids:
            raise ValueError("unobserved_inventory_delta")
    if not (ids - old_ids) <= set(inventory["objects"]):
        raise ValueError("undeclared_object_id")
    return inventory


class CausalCotSynthesizer:
    """Orthogonal `2A` / `2C` / `2S` / `auto_route` Action CoT synthesizer with strict 4-timestamp causal visibility isolation."""

    def __init__(
        self,
        generator: ModelInvoker,
        *,
        embodiment_cfg: dict[str, Any],
        strategy: str = "2A",
        evidence_extractor: ModelInvoker | None = None,
        include_rationale: bool = False,
        gate_mode: str | None = None,
        frame_packing: str = "separate",
        memory_window_policy: str = "full",
        memory_window_k: int = 3,
        compact_stage2_schema: bool = False,
        optimize_stage2_evidence: bool = False,
        enable_l1_kinematic_repair: bool = False,
        prepare_workdir=prepare_isolated_harness_workdir,
    ) -> None:
        if strategy not in ("2A", "2C", "2S", "auto_route"):
            raise ValueError("strategy must be '2A', '2C', '2S', or 'auto_route'")
        resolved_gate = DEFAULT_GATE_MODE if gate_mode is None else gate_mode
        if resolved_gate not in VALID_GATE_MODES:
            raise ValueError(f"gate_mode must be one of {sorted(VALID_GATE_MODES)}")
        if frame_packing not in VALID_FRAME_PACKINGS:
            raise ValueError(
                f"frame_packing must be one of {sorted(VALID_FRAME_PACKINGS)}"
            )
        if memory_window_policy not in VALID_MEMORY_POLICIES:
            raise ValueError(
                f"memory_window_policy must be one of {sorted(VALID_MEMORY_POLICIES)}"
            )
        self.prepare_workdir = prepare_workdir
        self.generator = generator
        self.embodiment_cfg = embodiment_cfg
        self.strategy = strategy
        self.gate_mode = resolved_gate
        self.frame_packing = frame_packing
        self.memory_window_policy = memory_window_policy
        self.memory_window_k = max(1, int(memory_window_k))
        self.compact_stage2_schema = bool(compact_stage2_schema)
        self.optimize_stage2_evidence = optimize_stage2_evidence
        self.enable_l1_kinematic_repair = enable_l1_kinematic_repair
        self.evidence_extractor = evidence_extractor or (
            generator if strategy in ("2C", "2S", "auto_route") else None
        )
        self.include_rationale = include_rationale
        self._schema = build_action_cot_schema(
            embodiment_cfg, include_rationale=include_rationale
        )
        self._shared_boundary_schema = build_shared_boundary_cot_schema(
            embodiment_cfg, include_rationale=include_rationale
        )
        self._compact_stage2_schema = build_compact_post_frozen_cot_schema(
            embodiment_cfg,
            emit_shared_boundary=False,
            include_rationale=include_rationale,
        )
        self._compact_shared_boundary_schema = build_compact_post_frozen_cot_schema(
            embodiment_cfg,
            emit_shared_boundary=True,
            include_rationale=include_rationale,
        )
        self._pre_state_schema = build_pre_state_stage_schema(embodiment_cfg)
        self._system_prompt = build_cot_system_prompt(embodiment_cfg)

    def _effective_strategy_for_packet(self, packet: dict[str, Any]) -> str:
        if self.strategy in ("2A", "2C", "2S"):
            return self.strategy
        is_high = (
            packet.get("risk_tier") == "high"
            or packet.get("attempt_flag") is not None
            or packet.get("gripper_action") == "transient_adjust"
            or bool(
                packet.get("bimanual_active")
                and packet.get("phase") == "physical_interaction"
            )
        )
        return "2C" if is_high else "2A"

    def synthesize_window_action(
        self,
        packet: dict[str, Any],
        frames_by_step: dict[int, Sequence[CameraFrame]] | dict[int, list[CameraFrame]],
        *,
        prior_memory: list[dict[str, Any]] | None = None,
        window_handoff: dict[str, Any] | None = None,
        shared_boundary_state: dict[str, Any] | None = None,
        episode_kinematics: dict[str, Any] | None = None,
        locked_supports: set[str] | None = None,
        budget_tracker: TokenBudgetTracker | None = None,
        allowed_roots: Sequence[Path] | None = None,
        default_base: Path | None = None,
        decoded_before_locators: Sequence[dict[str, Any]] | None = None,
        decoded_after_locators: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Synthesize and causally validate one segmented action window without leaking frames or context past `visible_until_frame`."""
        if not isinstance(packet, dict) or "_malformed_packet" in packet:
            raise MissingVisualEvidenceError("Packet must be a JSON object")
        packet = copy.copy(packet)
        ep_key = validate_and_resolve_packet_episode_key(
            packet,
            source=str(packet.get("source") or "unknown")
            if isinstance(packet.get("source"), str)
            else "unknown",
        )
        raw_task = packet.get("causal_task")
        if raw_task is None:
            raw_task = packet.get("task")
        clean_task = validate_clean_utf8_text(
            raw_task,
            field_name="task",
            max_len=4096,
            forbid_format_chars=False,
            allow_newlines_tabs=True,
        )
        if "causal_task" in packet and packet.get("causal_task") is not None:
            packet["causal_task"] = clean_task
        else:
            packet["task"] = clean_task
        start_f = strict_nonneg_int(packet.get("start_frame"), "start_frame")
        end_f = strict_nonneg_int(packet.get("action_end_frame"), "action_end_frame")
        if end_f <= start_f:
            raise MissingVisualEvidenceError(
                f"Invalid action span: start_frame={start_f} >= action_end_frame={end_f}"
            )
        conf_f = (
            strict_nonneg_int(packet.get("confirmed_frame"), "confirmed_frame")
            if "confirmed_frame" in packet
            else end_f
        )
        if conf_f < end_f:
            raise MissingVisualEvidenceError(
                f"confirmed_frame={conf_f} cannot be earlier than action_end_frame={end_f}"
            )
        visible_until = (
            strict_nonneg_int(packet.get("visible_until_frame"), "visible_until_frame")
            if "visible_until_frame" in packet
            else conf_f
        )
        if visible_until < conf_f:
            raise ValueError(
                f"visible_until_frame={visible_until} cannot be earlier than confirmed_frame={conf_f}"
            )
        act_idx = (
            strict_nonneg_int(packet.get("action_index"), "action_index")
            if "action_index" in packet
            else 0
        )

        # Pre-flight visual evidence gate BEFORE calling any LLM (`EP10` black-start & missing `conf_f` protection)
        start_views = list(frames_by_step.get(start_f) or ())
        conf_views = list(frames_by_step.get(conf_f) or ())
        if not start_views:
            raise MissingVisualEvidenceError(
                f"No valid decoded camera frames available at start_frame={start_f}"
            )
        if not conf_views:
            if conf_f != end_f:
                raise MissingVisualEvidenceError(
                    f"confirmed_frame={conf_f} differs from action_end_frame={end_f} but no frames were supplied at step {conf_f}"
                )
            raise MissingVisualEvidenceError(
                f"No valid decoded camera frames available at confirmed_frame={conf_f}"
            )

        if packet.get("evidence_before") is not None:
            start_ev = validate_supplied_boundary_evidence(
                packet["evidence_before"],
                expected_frame=start_f,
                decoded_views=start_views,
                decoded_locators=decoded_before_locators,
                allowed_roots=allowed_roots,
                default_base=default_base,
            )
        elif decoded_before_locators:
            start_ev = [dict(loc) for loc in decoded_before_locators]
        else:
            start_ev = [
                {
                    "frame": start_f,
                    "camera": cf.camera,
                    "image": cf.path or f"frames/f{start_f:06d}_{cf.camera}.jpg",
                }
                for cf in start_views
            ]

        if packet.get("evidence_after") is not None:
            end_ev = validate_supplied_boundary_evidence(
                packet["evidence_after"],
                expected_frame=conf_f,
                decoded_views=conf_views,
                decoded_locators=decoded_after_locators,
                allowed_roots=allowed_roots,
                default_base=default_base,
            )
        elif decoded_after_locators:
            end_ev = [dict(loc) for loc in decoded_after_locators]
        else:
            end_ev = [
                {
                    "frame": conf_f,
                    "camera": cf.camera,
                    "image": cf.path or f"frames/f{conf_f:06d}_{cf.camera}.jpg",
                }
                for cf in conf_views
            ]

        # Enforce strict causal frame ceiling: Hop 2 (post-hoc synthesis, workdir, Auto escalation, and handoff)
        # MUST NEVER observe frames past `conf_f` (`confirmed_frame`), preventing future observations > `conf_f` from entering memory stamped at `conf_f`!
        hop2_visible_until = conf_f
        raw_pre_lb = packet.get("pre_state_lookback_frames")
        has_explicit_pre_lb = raw_pre_lb is not None
        if has_explicit_pre_lb and not isinstance(raw_pre_lb, (list, tuple)):
            raise MissingVisualEvidenceError(
                "pre_state_lookback_frames must be a list of frame indices"
            )
        raw_lookback = packet.get("causal_lookback_frames")
        if raw_lookback is not None and not isinstance(raw_lookback, (list, tuple)):
            raise MissingVisualEvidenceError(
                "causal_lookback_frames must be a list of frame indices"
            )
        raw_proc = packet.get("process_frames")
        if raw_proc is not None and not isinstance(raw_proc, (list, tuple)):
            raise MissingVisualEvidenceError(
                "process_frames must be a list of frame indices"
            )
        validated_pre_lb = [
            strict_nonneg_int(f, "pre_state_lookback_frames")
            for f in (raw_pre_lb or ())
        ]
        requested_steps = sorted(
            {
                *validated_pre_lb,
                *(
                    strict_nonneg_int(f, "causal_lookback_frames")
                    for f in (raw_lookback or ())
                ),
                *(
                    strict_nonneg_int(f, "process_frames")
                    for f in (raw_proc if raw_proc is not None else (start_f, end_f))
                ),
                conf_f,
            }
        )
        causal_steps = [f for f in requested_steps if 0 <= f <= hop2_visible_until]
        if has_explicit_pre_lb:
            pre_state_steps = sorted(
                {*(f for f in validated_pre_lb if 0 <= f < start_f), start_f}
            )
        else:
            pre_state_steps = [f for f in causal_steps if f <= start_f]
        used_strategy = self._effective_strategy_for_packet(packet)
        optimize = used_strategy == "2S" and self.optimize_stage2_evidence
        if optimize:
            causal_steps = sorted(f for f in {*causal_steps, start_f, end_f} if frames_by_step.get(f))
            if end_f not in causal_steps:
                raise MissingVisualEvidenceError("Missing action_end_frame for optimized evidence")
        native_start = optimize and self.frame_packing == "hybrid"
        if native_start:
            required_views = set(self.embodiment_cfg.get("fixed_cameras") or ()) | set(
                self.embodiment_cfg.get("wrist_cameras") or ()
            )
            if required_views - {cf.camera for cf in start_views}:
                raise MissingVisualEvidenceError("Missing native start camera")
            pre_state_steps = [start_f]
        pre_packing = "separate" if native_start else self.frame_packing
        raw_prior_source = (
            prior_memory
            if prior_memory is not None
            else packet["frozen_prior_memory"] if "frozen_prior_memory" in packet
            else (
                packet.get("prior_memory")
                or (
                    (packet.get("state_before") or {}).get("prior_memory")
                    if isinstance(packet.get("state_before"), dict)
                    else None
                )
                or ()
            )
        )
        strict_text_gate = self.gate_mode == "strict"
        # Full-chain causal memory closure: ALWAYS enforce `strict_text=True` when admitting `prior_memory` or `window_handoff`, even in `audit_only`!
        safe_prior = [
            copy.deepcopy(m)
            for m in (
                raw_prior_source if isinstance(raw_prior_source, (list, tuple)) else ()
            )
            if is_causally_safe_prior_memory_entry(
                m, start_frame=start_f, strict_text=True
            )
        ]
        if "frozen_prior_memory" in packet and safe_prior != packet["frozen_prior_memory"]:
            raise ValueError("Unsafe or inconsistent frozen history")
        prompt_prior = compress_prior_memory_window(
            safe_prior,
            policy=self.memory_window_policy,
            window_k=self.memory_window_k,
        )
        # Only expose causal task active at `start_frame` (never concatenated future subtasks)
        causal_task = str(packet.get("causal_task") or packet["task"])
        guard_droid_prompt(str(packet.get("source")), causal_task, prompt_prior)
        pre_kin_summary: dict[str, Any] = {
            "task": causal_task,
            "start_frame": start_f,
            "grip_start": packet.get("grip_start"),
            "prior_memory": prompt_prior,
        }
        exact_cartesian = packet.get("exact_cartesian_mm") is not False
        kin_summary: dict[str, Any] = {
            **pre_kin_summary,
            "action_end_frame": end_f,
            "confirmed_frame": conf_f,
            "visible_until_frame": hop2_visible_until,
            "phase_hint": packet.get("phase"),
            "gripper_action_hint": packet.get("gripper_action"),
            "dominant_arm": packet.get("dominant_arm"),
            "grip_end": packet.get("grip_end"),
            "grip_delta": packet.get("grip_delta"),
            "exact_cartesian_mm": exact_cartesian,
            "position_unit": packet.get(
                "position_unit",
                "cartesian_mm" if exact_cartesian else "joint_rad",
            ),
        }
        for key in ("grip_range", "grip_min", "grip_max"):
            if packet.get(key) is not None:
                kin_summary[key] = packet[key]
        if exact_cartesian:
            for z_k in ("z_delta_mm", "z_max_rise_mm", "z_max_drop_mm"):
                if packet.get(z_k) is not None:
                    kin_summary[z_k] = packet.get(z_k)
        if self.embodiment_cfg.get("has_mobile_base"):
            kin_summary["mobile_base"] = {
                "base_xy_m": packet.get("base_xy_m"),
                "base_yaw_rad": packet.get("base_yaw_rad"),
                "base_path_m": packet.get("base_path_m"),
                "base_delta_xy_yaw": packet.get("base_delta_xy_yaw"),
            }
        if packet.get("trajectory_knots"):
            kin_summary["trajectory_knots"] = packet.get("trajectory_knots")
        if packet.get("source") in ("vifailback", "vifailback_right"):
            kin_summary["joint_delta_rad"] = packet.get("joint_delta_rad")
            kin_summary["measurement_limits"] = (
                "Joint changes and raw gripper encoders only. No measured Cartesian height. "
                "Never infer motion of an unobserved arm from a task instruction."
            )

        # Strict pre-call causal timestamp + text-citation gate on `window_handoff`
        raw_handoff = (
            window_handoff
            if window_handoff is not None
            else packet.get("window_handoff")
        )
        pre_safe_handoff = sanitize_causal_window_handoff(
            raw_handoff, cutoff_frame=start_f, strict_text=True
        )
        if pre_safe_handoff is not None:
            pre_kin_summary["window_handoff"] = pre_safe_handoff
        hop2_safe_handoff = sanitize_causal_window_handoff(
            raw_handoff, cutoff_frame=hop2_visible_until, strict_text=True
        )
        if hop2_safe_handoff is not None:
            kin_summary["window_handoff"] = hop2_safe_handoff

        guard_droid_prompt(str(packet.get("source")), pre_kin_summary, kin_summary)
        effective_tracker = (
            budget_tracker if budget_tracker is not None else TokenBudgetTracker(None)
        )
        pre_in_tok = effective_tracker.input_tokens
        pre_out_tok = effective_tracker.output_tokens
        pre_tot_tok = effective_tracker.total_tokens
        pre_call_cnt = effective_tracker.calls
        pre_unmetered = effective_tracker.unmetered_calls

        gen_inv: Any = BudgetedInvokerProxy(self.generator, effective_tracker)
        ev_inv: Any = (
            BudgetedInvokerProxy(self.evidence_extractor, effective_tracker)
            if self.evidence_extractor is not None
            else None
        )

        arms = list(self.embodiment_cfg.get("arms") or ["left", "right"])
        calibrated = bool(self.embodiment_cfg.get("calibrated_aperture", False))
        raw_src = str(packet.get("source", "unknown"))
        dataset_id = "FineART" if raw_src.lower() == "fineart" else raw_src
        eef_s = packet.get("eef_start_mm")
        eef_e = packet.get("eef_end_mm")
        g_s = packet.get("grip_start")
        g_e = packet.get("grip_end")
        g_d = packet.get("grip_delta")
        for k_kin_name, k_kin_val in (
            ("eef_start_mm", eef_s),
            ("eef_end_mm", eef_e),
            ("grip_start", g_s),
            ("grip_end", g_e),
            ("grip_delta", g_d),
        ):
            if contains_nonfinite_number(k_kin_val):
                raise MissingVisualEvidenceError(
                    f"Packet {k_kin_name} contains non-finite float"
                )
        record_id_val = (
            packet.get("record_id")
            or sha256_hex(
                canonical_json(
                    [ep_key[0], ep_key[1], ep_key[2], act_idx, start_f, end_f]
                )
            )[:24]
        )
        effector_entries: list[dict[str, Any]] = []
        for i, arm_id in enumerate(arms):
            params: dict[str, Any] = {
                "grip_start": (
                    g_s[i] if isinstance(g_s, (list, tuple)) and i < len(g_s) else None
                ),
                "grip_end": (
                    g_e[i] if isinstance(g_e, (list, tuple)) and i < len(g_e) else None
                ),
                "grip_delta": (
                    g_d[i] if isinstance(g_d, (list, tuple)) and i < len(g_d) else None
                ),
            }
            if (
                calibrated
                and isinstance(g_d, (list, tuple))
                and i < len(g_d)
                and g_d[i] is not None
            ):
                params["observed_gripper_delta_mm"] = round(float(g_d[i]), 4)
            if (
                exact_cartesian
                and isinstance(eef_s, (list, tuple))
                and isinstance(eef_e, (list, tuple))
                and i < len(eef_s)
                and i < len(eef_e)
                and eef_s[i] is not None
                and eef_e[i] is not None
                and len(eef_s[i]) >= 3
                and len(eef_e[i]) >= 3
            ):
                params["observed_translation_delta_mm"] = [
                    round(float(eef_e[i][k]) - float(eef_s[i][k]), 2) for k in range(3)
                ]
            effector_entries.append({"id": arm_id, "parameters": params})

        if self.embodiment_cfg.get("has_mobile_base"):
            base_params = {**kin_summary["mobile_base"], "observed_base_delta_xy_yaw": packet.get("base_delta_xy_yaw")}
            effector_entries.append({"id": "mobile_base", "parameters": base_params})
            pre_kin_summary["base_xy_m"] = packet.get("base_xy_m")
            pre_kin_summary["base_yaw_rad"] = packet.get("base_yaw_rad")

        def _inject_measured_grippers_for_boundary(
            sb_dict: dict[str, Any],
            *,
            grip_vals: Any,
            eef_vals: Any,
            include_position_mm: bool = True,
        ) -> None:
            if isinstance(sb_dict.get("grippers"), dict):
                for idx_a, arm_id in enumerate(arms):
                    g_obj = sb_dict["grippers"].get(arm_id)
                    if isinstance(g_obj, dict):
                        if (
                            calibrated and isinstance(grip_vals, (list, tuple))
                            and idx_a < len(grip_vals)
                            and grip_vals[idx_a] is not None
                        ):
                            gt_mm = round(float(grip_vals[idx_a]), 4)
                            g_obj["carriage_mm"] = gt_mm
                            g_obj["aperture_grade"] = classify_fineart_aperture_grade(
                                gt_mm
                            )
                            if (
                                "opening_state" in g_obj
                                and isinstance(g_obj.get("opening_state"), str)
                                and g_obj.get("opening_state") != "uncertain"
                            ):
                                g_obj["opening_state"] = classify_fineart_opening_state(
                                    gt_mm
                                )
                        if (
                            include_position_mm
                            and exact_cartesian
                            and isinstance(eef_vals, (list, tuple))
                            and idx_a < len(eef_vals)
                            and eef_vals[idx_a] is not None
                            and len(eef_vals[idx_a]) >= 3
                        ):
                            g_obj["position_mm"] = [
                                round(float(c), 2) for c in eef_vals[idx_a][:3]
                            ]

        def _inject_measured_start_grippers(
            sb_dict: dict[str, Any], *, include_position_mm: bool = True
        ) -> None:
            _inject_measured_grippers_for_boundary(
                sb_dict,
                grip_vals=g_s,
                eef_vals=eef_s,
                include_position_mm=include_position_mm,
            )

        def _validate_stage_payload(
            payload: Any,
            schema_obj: dict[str, Any],
            *,
            issue_code: str,
            default_field: str,
        ) -> list[CotIssue]:
            if contains_nonfinite_number(payload):
                return [
                    CotIssue(
                        issue_code,
                        "error",
                        default_field,
                        "Structured output contains non-finite float (NaN or Infinity)",
                    )
                ]
            try:
                validate_stdlib_schema(payload, schema_obj, root=schema_obj)
            except DataValidationError as exc:
                field_p = (
                    ".".join(str(p_seg) for p_seg in exc.path)
                    if exc.path
                    else default_field
                )
                return [CotIssue(issue_code, "error", field_p, exc.detail)]
            return []

        def _build_quarantine_return(
            stub_rec: dict[str, Any],
            q_issues: Sequence[CotIssue],
            *,
            is_stage1_only: bool,
        ) -> dict[str, Any]:
            tot_in = effective_tracker.input_tokens - pre_in_tok
            tot_out = effective_tracker.output_tokens - pre_out_tok
            tot_all = effective_tracker.total_tokens - pre_tot_tok
            unattr_tok = max(0, tot_all - tot_in - tot_out)
            actual_call_count = effective_tracker.calls - pre_call_cnt
            all_metered = (
                actual_call_count > 0
                and effective_tracker.unmetered_calls == pre_unmetered
            )
            return {
                "record": stub_rec,
                "issues": [i.to_dict() for i in q_issues],
                "was_repaired": False,
                "strategy": used_strategy,
                "calls": actual_call_count,
                "escalated": any(c.escalated for c in calls),
                "ambiguity_reasons": [
                    sanitize_causal_escalation_reason(
                        c.ambiguity_reason,
                        visible_until_frame=(
                            start_f
                            if is_stage1_only or (ran_stage1_call and idx_c == 0)
                            else hop2_visible_until
                        ),
                        is_pre_state_hop=(
                            is_stage1_only or (ran_stage1_call and idx_c == 0)
                        ),
                    )
                    for idx_c, c in enumerate(calls)
                    if c.ambiguity_reason
                ],
                "total_input_tokens": tot_in,
                "total_output_tokens": tot_out,
                "unattributed_tokens": unattr_tok,
                "total_tokens": tot_all,
                "usage_metered": all_metered,
                "reused_shared_boundary": reused_shared_boundary,
                "next_shared_boundary_state": None,
                "shared_boundary_drop_reason": "quarantined",
                "shared_boundary_reuse_reason": reuse_reason,
            }

        def _make_quarantine_stub_record(
            sb_raw: Any = None, inv_raw: Any = None
        ) -> dict[str, Any]:
            sb_user = dict(sb_raw) if isinstance(sb_raw, dict) else {}
            return {
                "schema_version": "wmllm_action_cot/1.3",
                "record_id": record_id_val,
                "source": {
                    "dataset_id": dataset_id,
                    "episode_id": packet.get("episode_id"),
                    "group": packet.get("group"),
                },
                "task": causal_task,
                "action_index": act_idx,
                "state_before": {
                    **sb_user,
                    "frame": start_f,
                    "prior_memory": safe_prior,
                    "evidence": start_ev,
                },
                "action": {
                    "name": "stage1_pre_state_gate",
                    "phase": "goal_directed_transition",
                    "description": "Stage-1 pre-state causal validation gate.",
                    "start_frame": start_f,
                    "effectors": effector_entries,
                },
                "result": {
                    "summary": "Stage-1 pre-state validation aborted before Stage 2.",
                    "outcome": "uncertain",
                    "state_changes": [],
                    "transition_reasoning": "Stage-1 pre-state causal validation failed before Stage 2 invocation.",
                    "memory_update": {
                        "memory_status": "uncertain",
                        "text": "Stage-1 pre-state record quarantined before export.",
                    },
                    "action_end_frame": end_f,
                    "confirmed_frame": conf_f,
                    "evidence": end_ev,
                },
                "object_inventory": copy.deepcopy(inv_raw),
            }

        calls: list[InvokeResult] = []
        frozen_pre_state: dict[str, Any] | None = None
        ran_stage1_call = False
        reused_shared_boundary = False
        reuse_reason = "boundary_key_mismatch" if shared_boundary_state is not None else None

        if (
            used_strategy == "2S"
            and isinstance(shared_boundary_state, dict)
            and shared_boundary_state.get("frame") == start_f
            and (
                "action_index" not in packet
                or shared_boundary_state.get("next_action_index", act_idx) == act_idx
            )
            and shared_boundary_state.get("episode_key") == ep_key
            and isinstance(shared_boundary_state.get("state_before"), dict)
            and isinstance(shared_boundary_state.get("object_inventory"), dict)
        ):
            cand_reuse_sb = copy.deepcopy(shared_boundary_state["state_before"])
            cand_reuse_inv = copy.deepcopy(shared_boundary_state["object_inventory"])
            reuse_struct = _validate_stage_payload(
                {"state_before": cand_reuse_sb, "object_inventory": cand_reuse_inv},
                self._pre_state_schema,
                issue_code="malformed_stage1_pre_state",
                default_field="stage1_pre_state",
            )
            _inject_measured_start_grippers(cand_reuse_sb, include_position_mm=True)
            reuse_probe = _make_quarantine_stub_record(cand_reuse_sb, cand_reuse_inv)
            reuse_issues = collect_cot_issues(
                reuse_probe,
                embodiment_cfg=self.embodiment_cfg,
                locked_supports=locked_supports,
                measured_kinematics={"grip_start": g_s},
                object_inventory_cutoff=start_f,
            )
            reuse_reason = ",".join(i.code for i in reuse_struct + reuse_issues) or None
            if not reuse_struct and not reuse_issues:
                frozen_pre_state = {
                    "state_before": {
                        k_sb: copy.deepcopy(cand_reuse_sb[k_sb])
                        for k_sb in ("summary", "grippers", "objects", "relations")
                        if k_sb in cand_reuse_sb
                    },
                    "object_inventory": {
                        k_inv: copy.deepcopy(cand_reuse_inv[k_inv])
                        for k_inv in ("objects", "supports", "ignored_background")
                        if k_inv in cand_reuse_inv
                    },
                }
                reused_shared_boundary = True
                if shared_boundary_state.get("recent_unresolved_anomaly"):
                    packet["recent_unresolved_anomaly"] = True

        if used_strategy == "2C" or (
            used_strategy == "2S" and frozen_pre_state is None
        ):
            assert ev_inv is not None
            ran_stage1_call = True
            pre_frames, pre_tags = [], []
            for f in pre_state_steps:
                images, tags = pack_step_views_for_request(
                    f, "start" if f == start_f else "lookback", frames_by_step.get(f, ()),
                    frame_packing=pre_packing, embodiment_cfg=self.embodiment_cfg,
                )
                pre_frames.extend(images)
                pre_tags.extend(tags)
            guard_droid_prompt(raw_src, pre_tags)
            if optimize:
                pre_kin_summary["locked_supports"] = sorted(locked_supports or ())
                pre_kin_summary["identity_guidance"] = (
                    "Use visible shape, lid, ring handle and location for stable neutral IDs. "
                    "Do not infer class from task intent. Preserve known support IDs."
                )
            ev_user = (
                "\n".join(pre_tags)
                + "\nObserve ONLY the pre-action physical state at `start_frame` (no future frames supplied):\n"
                + canonical_json(pre_kin_summary)
            )
            hop1_fbs = (
                {
                    f: list(frames_by_step[f])
                    for f in pre_state_steps
                    if f in frames_by_step
                }
                if has_explicit_pre_lb or optimize
                else {
                    int(k): list(v)
                    for k, v in frames_by_step.items()
                    if int(k) <= start_f
                }
            )
            try:
                with scoped_causal_invoker(
                    self.evidence_extractor,
                    hop1_fbs,
                    prepare_workdir=self.prepare_workdir,
                    start_frame=start_f,
                    action_end_frame=start_f,
                    hop_visible_until=start_f,
                    restrict_escalation=optimize,
                    frame_packing=pre_packing,
                    embodiment_cfg=self.embodiment_cfg,
                ):
                    ev_res = ev_inv.invoke(
                        InvokeRequest(
                            messages=[
                                {"role": "system", "content": self._system_prompt},
                                {"role": "user", "content": ev_user},
                            ],
                            frames=tuple(pre_frames),
                            schema=self._pre_state_schema,
                            schema_name="cot_stage1_pre_state",
                        )
                    )
            except (
                BudgetExceededError,
                InvalidUsageError,
                MissingVisualEvidenceError,
            ):
                raise
            except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                return _build_quarantine_return(
                    _make_quarantine_stub_record(),
                    [
                        CotIssue(
                            "malformed_stage1_pre_state",
                            "error",
                            "stage1_pre_state",
                            utf8_safe_text(str(exc)),
                        )
                    ],
                    is_stage1_only=True,
                )
            calls.append(ev_res)
            cand_pre = copy.deepcopy(ev_res.data)
            s1_struct_issues = _validate_stage_payload(
                cand_pre,
                self._pre_state_schema,
                issue_code="malformed_stage1_pre_state",
                default_field="stage1_pre_state",
            )
            if isinstance(cand_pre, dict) and isinstance(
                cand_pre.get("state_before"), dict
            ):
                _inject_measured_start_grippers(
                    cand_pre["state_before"], include_position_mm=True
                )
            stage1_probe_rec = _make_quarantine_stub_record(
                cand_pre.get("state_before") if isinstance(cand_pre, dict) else None,
                cand_pre.get("object_inventory")
                if isinstance(cand_pre, dict)
                else None,
            )
            s1_cot_issues = collect_cot_issues(
                stage1_probe_rec,
                embodiment_cfg=self.embodiment_cfg,
                locked_supports=locked_supports,
                measured_kinematics={"grip_start": g_s},
                object_inventory_cutoff=start_f,
            )
            s1_issues = merge_cot_issues(s1_struct_issues, s1_cot_issues)
            s1_blocking = (
                [iss for iss in s1_issues if iss.severity == "error"]
                if strict_text_gate
                else [
                    iss
                    for iss in s1_issues
                    if iss.severity == "error"
                    and iss.code in OBJECTIVE_STRUCTURAL_ERROR_CODES
                ]
            )
            if s1_blocking:
                return _build_quarantine_return(
                    stage1_probe_rec, s1_issues, is_stage1_only=True
                )
            assert isinstance(cand_pre, dict)
            clean_s1_sb = {
                k_sb: copy.deepcopy(cand_pre["state_before"][k_sb])
                for k_sb in ("summary", "grippers", "objects", "relations")
                if k_sb in cand_pre["state_before"]
            }
            clean_s1_inv = {
                k_inv: copy.deepcopy(cand_pre["object_inventory"][k_inv])
                for k_inv in ("objects", "supports", "ignored_background")
                if k_inv in cand_pre["object_inventory"]
            }
            frozen_pre_state = {
                "state_before": clean_s1_sb,
                "object_inventory": clean_s1_inv,
            }

        kin = aligned_motion(packet, episode_kinematics, arms)
        if kin is not None and (optimize or self.enable_l1_kinematic_repair):
            raw_grip = kin["grip"][start_f:end_f + 1]
            packet["grip_min"] = raw_grip.min(axis=0).round(4).tolist()
            packet["grip_max"] = raw_grip.max(axis=0).round(4).tolist()
            kin_summary.update(grip_min=packet["grip_min"], grip_max=packet["grip_max"])
        ordered_frames: list[CameraFrame] = []
        step_tags: list[str] = []
        is_phys_interaction = packet.get("phase") == "physical_interaction"
        wrist_cfg = list(self.embodiment_cfg.get("wrist_cameras") or ())
        active_wrists: list[str] = []
        if wrist_cfg:
            if packet.get("bimanual_active") or len(wrist_cfg) == 1:
                active_wrists = wrist_cfg
            else:
                dom_a = str(packet.get("dominant_arm") or "").lower()
                matched_w = [w for w in wrist_cfg if dom_a and dom_a in w.lower()]
                active_wrists = matched_w if matched_w else wrist_cfg[:1]
        hybrid_detail_steps: set[int] = set()
        if self.frame_packing == "hybrid" and is_phys_interaction and active_wrists:
            mid_candidates = [f for f in causal_steps if start_f < f < end_f]
            # Choose the measured jaw event nearest a sampled frame. Avoid
            # selecting a passive confirmation image after the hand withdrew.
            legs = [leg for arm in (packet.get("trajectory_knots") or {}).values()
                    for leg in arm.get("legs", []) if leg.get("dgrip")]
            if mid_candidates:
                pivot = max(legs, key=lambda leg: abs(leg["dgrip"]))["to_frame"] if legs else (start_f+end_f)/2
                hybrid_detail_steps.add(min(mid_candidates, key=lambda f: abs(f-pivot)))
            hybrid_detail_steps.add(end_f)

        hop2_fbs = frames_by_step
        if optimize:
            causal_steps = optimized_stage2_steps(
                packet, causal_steps, frozen_pre_state, safe_prior, hybrid_detail_steps, kin, self.embodiment_cfg,
            )
            hop2_fbs = {f: frames_by_step[f] for f in causal_steps}
            kin_summary.update(fps=packet.get("fps"), sampled_frames=causal_steps)
            if approach_and_preshape(packet, frozen_pre_state, kin, self.embodiment_cfg, safe_prior):
                kin_summary["subgoal_hint"] = "approach_and_preshape"
        for step_f in causal_steps:
            step_views = list(frames_by_step.get(step_f) or ())
            if not step_views:
                continue
            role = (
                "lookback"
                if step_f < start_f
                else "start"
                if step_f == start_f
                else "process"
                if step_f < end_f
                else "action_end"
                if step_f == end_f
                else "confirmed"
            )
            packed_cfs, packed_tgs = pack_step_views_for_request(
                step_f,
                role,
                step_views,
                frame_packing="composite" if optimize and step_f < start_f else self.frame_packing,
                embodiment_cfg=self.embodiment_cfg,
                attach_wrist_detail=(step_f in hybrid_detail_steps),
                active_wrist_cameras=active_wrists,
            )
            ordered_frames.extend(packed_cfs)
            step_tags.extend(packed_tgs)

        user_prompt_parts = [
            "\n".join(step_tags),
            "Kinematic & causal window context:\n" + canonical_json(kin_summary),
        ]
        if frozen_pre_state is not None:
            user_prompt_parts.append(
                "Causally frozen pre-action `state_before` observed strictly at `start_frame` (preserve consistent object IDs):\n"
                + canonical_json(frozen_pre_state)
            )

        if used_strategy == "2S":
            user_prompt_parts.append(
                "Follow measured legs in time order even with uneven frame intervals. Include post-closure "
                "turns, substantial X/Y reversals or turns (40–50 mm), and every stage of repeated "
                "rises and descents for each active arm. Invariant 7: completed approach, alignment and "
                "aperture preshaping without unintended disturbance is succeeded. Mark unverified contact "
                "and grasp separately uncertain. The hint is provisional. Score actual grasp attempts, "
                "misses, slips, retries and object disturbance from evidence."
            )
        guard_droid_prompt(raw_src, user_prompt_parts)
        emit_shared_boundary = (
            used_strategy == "2S"
            and conf_f == end_f
            and hop2_visible_until == end_f
            and packet.get("passive_settle_settled") is not False
        )
        if emit_shared_boundary:
            user_prompt_parts.append(
                "Also emit `boundary_state_after` describing the workspace state strictly at `action_end_frame` so a contiguous next action can reuse it as `state_before`."
            )
        use_compact_hop2 = bool(
            self.compact_stage2_schema and frozen_pre_state is not None
        )
        if use_compact_hop2:
            user_prompt_parts.append("Omit state_before and object_inventory. They are already frozen.")
            if emit_shared_boundary:
                user_prompt_parts.append(
                    "Retain every known object ID in state_after, noting occlusion when necessary. "
                    "Inventory is inherited. List only newly seen IDs in new_objects and new_supports "
                    "(empty arrays if none). Measured aperture fields are filled by the pipeline."
                )
            hop2_schema = (
                self._compact_shared_boundary_schema
                if emit_shared_boundary
                else self._compact_stage2_schema
            )
            hop2_schema_name = (
                "action_cot_v1_3_compact_shared_boundary"
                if emit_shared_boundary
                else "action_cot_v1_3_compact_post_frozen"
            )
        else:
            hop2_schema = (
                self._shared_boundary_schema if emit_shared_boundary else self._schema
            )
            hop2_schema_name = (
                "action_cot_v1_3_shared_boundary"
                if emit_shared_boundary
                else "action_cot_v1_3"
            )

        try:
            with scoped_causal_invoker(
                self.generator,
                hop2_fbs,
                prepare_workdir=self.prepare_workdir,
                start_frame=start_f,
                action_end_frame=end_f,
                hop_visible_until=hop2_visible_until,
                restrict_escalation=optimize,
                frame_packing=self.frame_packing,
                embodiment_cfg=self.embodiment_cfg,
            ):
                gen_res = gen_inv.invoke(
                    InvokeRequest(
                        messages=[
                            {"role": "system", "content": self._system_prompt},
                            {
                                "role": "user",
                                "content": "\n\n".join(
                                    p for p in user_prompt_parts if p
                                ),
                            },
                        ],
                        frames=tuple(ordered_frames),
                        schema=hop2_schema,
                        schema_name=hop2_schema_name,
                    )
                )
        except (
            BudgetExceededError,
            InvalidUsageError,
            MissingVisualEvidenceError,
        ):
            raise
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            return _build_quarantine_return(
                _make_quarantine_stub_record(
                    frozen_pre_state["state_before"]
                    if frozen_pre_state is not None
                    else None,
                    frozen_pre_state["object_inventory"]
                    if frozen_pre_state is not None
                    else None,
                ),
                [
                    CotIssue(
                        "malformed_model_payload",
                        "error",
                        "action_cot_v1_3",
                        utf8_safe_text(str(exc)),
                    )
                ],
                is_stage1_only=False,
            )
        calls.append(gen_res)
        draft = copy.deepcopy(gen_res.data)
        # Legacy offline adapters can still supply the entire old boundary. Validate
        # that exact shape, never accept a mixture or relax the new request schema.
        validation_schema = hop2_schema
        if (use_compact_hop2 and emit_shared_boundary and isinstance(draft, dict)
                and isinstance(draft.get("boundary_state_after"), dict)
                and "object_inventory_after" in draft["boundary_state_after"]):
            validation_schema = copy.deepcopy(hop2_schema)
            validation_schema["properties"]["boundary_state_after"] = (
                self._shared_boundary_schema["properties"]["boundary_state_after"]
            )
        s2_struct_issues = _validate_stage_payload(
            draft,
            validation_schema,
            issue_code="malformed_model_payload",
            default_field=hop2_schema_name,
        )
        draft_dict = draft if isinstance(draft, dict) else {}
        raw_boundary_after = draft_dict.pop("boundary_state_after", None)
        draft_sb = (
            copy.deepcopy(frozen_pre_state["state_before"])
            if frozen_pre_state is not None
            and isinstance(frozen_pre_state.get("state_before"), dict)
            else (
                copy.deepcopy(draft_dict["state_before"])
                if isinstance(draft_dict.get("state_before"), dict)
                else {}
            )
        )
        draft_act = (
            copy.deepcopy(draft_dict["action"])
            if isinstance(draft_dict.get("action"), dict)
            else {}
        )
        draft_res = (
            copy.deepcopy(draft_dict["result"])
            if isinstance(draft_dict.get("result"), dict)
            else {}
        )

        # If cross-action passive visual settling remained unsettled up to `settle_check_until_frame`, enforce `uncertain` outcome & memory and audit the deterministic override.
        passive_settle_override: dict[str, Any] | None = None
        raw_model_outcome = draft_res.get("outcome")
        if packet.get("passive_settle_settled") is False:
            prev_outcome = raw_model_outcome
            prev_mem_status = (
                draft_res["memory_update"].get("memory_status")
                if isinstance(draft_res.get("memory_update"), dict)
                else None
            )
            draft_res["outcome"] = "uncertain"
            if isinstance(draft_res.get("memory_update"), dict):
                draft_res["memory_update"]["memory_status"] = "uncertain"
            if prev_outcome != "uncertain" or (
                prev_mem_status is not None and prev_mem_status != "uncertain"
            ):
                passive_settle_override = {
                    "reason": str(packet.get("passive_settle_status") or "unsettled"),
                    "previous_outcome": prev_outcome,
                    "previous_memory_status": prev_mem_status,
                    "new_outcome": "uncertain",
                    "new_memory_status": "uncertain",
                }

        _inject_measured_start_grippers(draft_sb, include_position_mm=True)

        action_block: dict[str, Any] = {
            **draft_act,
            "start_frame": start_f,
            "effectors": effector_entries,
        }
        if self.embodiment_cfg.get("has_mobile_base"):
            action_block["mobile_base"] = dict(base_params)
        is_blind_pre = bool(
            frozen_pre_state is not None
            and (ran_stage1_call or reused_shared_boundary)
        )

        # Pipeline-owned authoritative temporal, memory, effector, and evidence fields are placed LAST and cannot be overwritten by model payloads.
        record: dict[str, Any] = {
            "schema_version": "wmllm_action_cot/1.3",
            "record_id": record_id_val,
            "source": {
                "dataset_id": dataset_id,
                "episode_id": packet.get("episode_id"),
                "group": packet.get("group"),
            },
            "provenance": {
                "strategy": used_strategy,
                "requested_strategy": self.strategy,
                "stage1_called": ran_stage1_call,
                "pre_state_mode": "blind_pre_state" if is_blind_pre else "posthoc_2A",
                "forward_safe_pre_state": is_blind_pre,
                "reused_shared_boundary": reused_shared_boundary,
            },
            "task": causal_task,
            "action_index": act_idx,
            "state_before": {
                **draft_sb,
                "frame": start_f,
                "prior_memory": safe_prior,
                "evidence": start_ev,
            },
            "action": action_block,
            "result": {
                **draft_res,
                "action_end_frame": end_f,
                "confirmed_frame": conf_f,
                "evidence": end_ev,
            },
            "object_inventory": (
                copy.deepcopy(frozen_pre_state["object_inventory"])
                if frozen_pre_state is not None
                and isinstance(frozen_pre_state.get("object_inventory"), dict)
                else draft_dict.get("object_inventory")
            ),
        }

        meas_kin = {
            "exact_cartesian_mm": exact_cartesian,
            "grip_start": g_s,
            "grip_end": g_e,
            "grip_delta": g_d,
            "grip_range": packet.get("grip_range"),
            "grip_min": packet.get("grip_min"),
            "grip_max": packet.get("grip_max"),
            "trajectory_knots": packet.get("trajectory_knots"),
            "eef_start_mm": eef_s,
            "eef_end_mm": eef_e,
            "gripper_event_delta": (self.embodiment_cfg.get("thresholds") or {}).get(
                "gripper_event_delta", 0.06
            ),
            "z_delta_mm": packet.get("z_delta_mm"),
            "z_max_rise_mm": packet.get("z_max_rise_mm"),
            "z_max_drop_mm": packet.get("z_max_drop_mm"),
            "dominant_arm": packet.get("dominant_arm"),
        }
        # The blind inventory remains authoritative. Reject explicit invalid
        # citations in the second-stage answer even when that field is discarded.
        if (
            frozen_pre_state is not None
            and not use_compact_hop2
            and not s2_struct_issues
        ):
            generated_inventory = draft_dict.get("object_inventory")
            if generated_inventory != record["object_inventory"]:
                inventory_issues = collect_cot_issues(
                    {**record, "object_inventory": generated_inventory},
                    embodiment_cfg=self.embodiment_cfg,
                )
                s2_struct_issues.extend(
                    issue
                    for issue in inventory_issues
                    if issue.code == "future_frame_citation"
                    and issue.field.startswith("object_inventory.")
                )
        if s2_struct_issues:
            repaired = record
            was_repaired = passive_settle_override is not None
            cot_issues = collect_cot_issues(
                record,
                embodiment_cfg=self.embodiment_cfg,
                locked_supports=locked_supports,
                measured_kinematics=meas_kin,
            )
            issues = merge_cot_issues(s2_struct_issues, cot_issues)
        else:
            repaired, issues, was_repaired = atomic_repair_action_record(
                record,
                embodiment_cfg=self.embodiment_cfg,
                locked_supports=locked_supports,
                measured_kinematics=meas_kin,
            )
            if passive_settle_override is not None:
                was_repaired = True

        l1 = {
            "status": "disabled"
            if not self.enable_l1_kinematic_repair
            else "not_triggered",
            "l1_cleared": False,
            "session_ids": [],
        }
        if self.enable_l1_kinematic_repair and issues and kin is None:
            l1["status"] = "no_aligned_motion"
        if (
            self.enable_l1_kinematic_repair
            and issues
            and not s2_struct_issues
            and kin is not None
        ):
            # No escalation leg for L1. The text probe cannot access images via
            # the workdir and there is at most one subsequent multimodal turn.
            l1_invoker = getattr(self.generator, "primary", self.generator)
            selected = [
                (cf, tag)
                for cf, tag in zip(ordered_frames, step_tags, strict=True)
                if "role=lookback" not in tag
            ]
            if getattr(l1_invoker, "mode", "single_call") in ("single_call", "harness"):
                repaired, issues, l1 = review_kinematic_issues(
                    repaired,
                    issues,
                    l1_invoker,
                    prepare_workdir=self.prepare_workdir,
                    kin=kin,
                    fps=packet["fps"],
                    embodiment_cfg=self.embodiment_cfg,
                    measured_kinematics=meas_kin,
                    locked_supports=locked_supports,
                    budget_tracker=effective_tracker,
                    frames=[cf for cf, _ in selected],
                    tags=[tag for _, tag in selected],
                )
                was_repaired |= l1["status"] == "repaired"
            else:
                l1["status"] = "unsupported_transport"

        if any(i.code in {"future_frame_citation", "state_before_future_spoiler", "invalid_prior_memory"}
               for i in issues):
            repaired["provenance"]["forward_safe_pre_state"] = False

        drop_reason = None
        if used_strategy == "2S":
            drop_reason = "not_shareable" if not emit_shared_boundary else (
                ",".join(i.code for i in issues) or "invalid_action_or_boundary"
            )
        next_shared_boundary: dict[str, Any] | None = None
        if (
            emit_shared_boundary
            and not s2_struct_issues
            and not any(iss.severity == "error" for iss in issues)
            and not any(
                iss.code
                in (
                    "future_frame_citation",
                    "state_before_future_spoiler",
                    "action_outcome_spoiler",
                )
                for iss in issues
            )
            and isinstance(raw_boundary_after, dict)
            and isinstance(raw_boundary_after.get("state_after"), dict)
        ):
            cand_after_sb = copy.deepcopy(raw_boundary_after["state_after"])
            assert frozen_pre_state is not None
            try:
                cand_after_inv = merge_boundary_inventory(raw_boundary_after, frozen_pre_state)
                drop_reason = None
            except ValueError as exc:
                drop_reason = str(exc)
                cand_after_inv = frozen_pre_state["object_inventory"]
            _inject_measured_grippers_for_boundary(
                cand_after_sb,
                grip_vals=g_e,
                eef_vals=eef_e,
                include_position_mm=True,
            )
            after_probe = {
                "schema_version": "wmllm_action_cot/1.3",
                "record_id": record_id_val,
                "source": {
                    "dataset_id": dataset_id,
                    "episode_id": packet.get("episode_id"),
                    "group": packet.get("group"),
                },
                "task": causal_task,
                "action_index": act_idx + 1,
                "state_before": {
                    **cand_after_sb,
                    "frame": end_f,
                    "prior_memory": [],
                    "evidence": end_ev,
                },
                "action": {
                    "name": "boundary_state_probe",
                    "phase": "goal_directed_transition",
                    "description": "Boundary state causal probe at action_end_frame.",
                    "start_frame": end_f,
                    "effectors": effector_entries,
                },
                "result": {
                    "summary": "Boundary state causal probe completed.",
                    "outcome": "uncertain",
                    "state_changes": [],
                    "transition_reasoning": "Only observations available at this boundary can support the next initial state.",
                    "memory_update": {
                        "memory_status": "uncertain",
                        "text": "Boundary probe not exported.",
                    },
                    "action_end_frame": end_f + 1,
                    "confirmed_frame": end_f + 1,
                    "evidence": [{**ev_it, "frame": end_f + 1} for ev_it in end_ev],
                },
                "object_inventory": cand_after_inv,
            }
            after_issues = collect_cot_issues(
                after_probe,
                embodiment_cfg=self.embodiment_cfg,
                locked_supports=locked_supports,
                measured_kinematics={"grip_start": g_e},
                object_inventory_cutoff=end_f,
            )
            schema_sb = copy.deepcopy(cand_after_sb)
            strip_pipeline_gripper_fields(schema_sb)
            after_issues.extend(_validate_stage_payload(
                {"state_before": schema_sb, "object_inventory": cand_after_inv},
                self._pre_state_schema, issue_code="malformed_shared_boundary", default_field="boundary",
            ))
            if after_issues and not drop_reason:
                drop_reason = ",".join(i.code for i in after_issues)
            if not drop_reason:
                clean_after_sb = {
                    k_sb: copy.deepcopy(cand_after_sb[k_sb])
                    for k_sb in ("summary", "grippers", "objects", "relations")
                    if k_sb in cand_after_sb
                }
                strip_pipeline_gripper_fields(clean_after_sb)
                next_shared_boundary = {
                    "episode_key": ep_key,
                    "frame": end_f,
                    **({"next_action_index": act_idx + 1} if "action_index" in packet else {}),
                    "recent_unresolved_anomaly": (
                        repaired["result"].get("outcome") in ("failed", "uncertain", "partial")
                        or repaired["result"]["memory_update"].get("memory_status") == "uncertain"
                    ),
                    "state_before": clean_after_sb,
                    "object_inventory": {
                        k_inv: copy.deepcopy(cand_after_inv[k_inv])
                        for k_inv in ("objects", "supports", "ignored_background")
                        if k_inv in cand_after_inv
                    },
                }

        tot_in = effective_tracker.input_tokens - pre_in_tok
        tot_out = effective_tracker.output_tokens - pre_out_tok
        tot_all = effective_tracker.total_tokens - pre_tot_tok
        unattr_tok = max(0, tot_all - tot_in - tot_out)
        actual_call_count = effective_tracker.calls - pre_call_cnt
        all_metered = (
            actual_call_count > 0 and effective_tracker.unmetered_calls == pre_unmetered
        )

        return {
            "record": repaired,
            "issues": [i.to_dict() for i in issues],
            "was_repaired": was_repaired,
            "strategy": used_strategy,
            "calls": actual_call_count,
            "escalated": any(c.escalated for c in calls),
            "ambiguity_reasons": [
                sanitize_causal_escalation_reason(
                    c.ambiguity_reason,
                    visible_until_frame=(
                        start_f
                        if ran_stage1_call and idx_c == 0
                        else hop2_visible_until
                    ),
                    is_pre_state_hop=(ran_stage1_call and idx_c == 0),
                )
                for idx_c, c in enumerate(calls)
                if c.ambiguity_reason
            ],
            "total_input_tokens": tot_in,
            "total_output_tokens": tot_out,
            "unattributed_tokens": unattr_tok,
            "total_tokens": tot_all,
            "usage_metered": all_metered,
            "reused_shared_boundary": reused_shared_boundary,
            "next_shared_boundary_state": next_shared_boundary,
            "shared_boundary_drop_reason": drop_reason,
            "shared_boundary_reuse_reason": reuse_reason,
            "sampled_frames": [f for f in causal_steps if frames_by_step.get(f)],
            "subgoal_hint": kin_summary.get("subgoal_hint"),
            "passive_settle_override": passive_settle_override,
            "raw_model_outcome": raw_model_outcome,
            "passive_settle_status": packet.get("passive_settle_status") or (
                "unsettled" if packet.get("passive_settle_settled") is False else "not_checked"
            ),
            "final_outcome": repaired["result"].get("outcome"),
            "generator_session_ids": [c.request_id for c in calls if c.request_id],
            "l1": l1,
            "l1_cleared": l1["l1_cleared"],
        }
