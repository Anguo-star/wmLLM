"""Compile causal episode records and compress visible prior memory."""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from typing import Any

from wmllm.dataset.cot.core.contracts import VALID_GATE_MODES, CotIssue
from wmllm.dataset.cot.validation.causality import (
    is_causally_safe_prior_memory_entry,
    sanitize_causal_window_handoff,
)

from ..validation.episode_records import (
    compile_episode_records,
    prior_memory,
    validate_episode_records,
)

__all__ = [
    "compile_episode_cot",
    "compile_episode_records",
    "compress_prior_memory_window",
    "merge_cot_issues",
    "prior_memory",
    "strip_pipeline_gripper_fields",
    "validate_episode_records",
]


def merge_cot_issues(
    first: Sequence[CotIssue], second: Sequence[CotIssue]
) -> list[CotIssue]:
    """Merge structural and semantic issues without ever letting semantic errors drop structural schema errors."""
    seen: set[tuple[str, str, str, str]] = set()
    merged: list[CotIssue] = []
    for iss in (*first, *second):
        sig = (iss.code, iss.severity, iss.field, iss.detail)
        if sig not in seen:
            seen.add(sig)
            merged.append(iss)
    return merged


def strip_pipeline_gripper_fields(sb_dict: dict[str, Any]) -> None:
    """Remove pipeline-injected `position_mm` before validating against raw model output JSON Schema."""
    grippers = sb_dict.get("grippers")
    if isinstance(grippers, dict):
        for g_obj in grippers.values():
            if isinstance(g_obj, dict):
                g_obj.pop("position_mm", None)


def compress_prior_memory_window(
    safe_prior: list[dict[str, Any]],
    *,
    policy: str = "full",
    window_k: int = 3,
) -> list[dict[str, Any]]:
    """Pin the latest outstanding state per object or arm, in chronological order."""
    if policy == "full":
        return safe_prior
    if policy != "sliding_k_plus_active" or window_k < 1:
        raise ValueError("Invalid memory policy or window")
    active: dict[str, int] = {}
    for i, item in enumerate(safe_prior):
        text = str(item.get("text") or "").lower()
        # Structured hints, when present, always take precedence over narrative.
        keys = {str(v) for v in (item.get("object_ids") or [])}
        if item.get("object_id"):
            keys.add(str(item["object_id"]))
        if not keys:
            keys.update(re.findall(r"\b[a-z]+(?:_[a-z0-9]+)+\b", text))
        if not keys:
            keys.update(
                re.findall(
                    r"\b(left|right)\b(?= (?:jaw|gripper|arm|hand|finger))", text
                )
            )
            if "both grippers" in text:
                keys.update(("left", "right"))
        pinned = bool(
            re.search(
                r"\b(?:retain\w*|holding|holds?|held|grasped|clamped|suspended|slip\w*|fail\w*|partial|"
                r"unconfirmed|unresolved|stuck|protrud\w*|not (?:been )?released)\b",
                text,
            )
        )
        if (
            pinned
            or item.get("held_by") not in (None, "none", "")
            or item.get("unresolved")
        ):
            for key in keys or {"unattributed"}:
                active[key] = i
        elif re.search(r"\b(?:released|resolved|recovered|empty|placed)\b", text):
            for key in keys:
                active.pop(key, None)
    keep = set(active.values())
    return [
        m
        for i, m in enumerate(safe_prior)
        if i in keep or i >= len(safe_prior) - window_k
    ]


def compile_episode_cot(
    actions: list[dict[str, Any]],
    *,
    window_handoffs: list[dict[str, Any]] | None = None,
    for_training_export: bool = True,
    gate_mode: str = "strict",
) -> list[dict[str, Any]]:
    """Compile causal `prior_memory` (`confirmed_frame <= start_frame`, excluding `uncertain` and spoiler/future-citing entries) and strip internal audit fields."""
    if gate_mode not in VALID_GATE_MODES:
        raise ValueError(f"gate_mode must be one of {sorted(VALID_GATE_MODES)}")
    ordered = sorted(
        copy.deepcopy(actions), key=lambda r: int(r["action"]["start_frame"])
    )
    committed_memories: list[dict[str, Any]] = []
    compiled: list[dict[str, Any]] = []

    for rec in ordered:
        start_f = int(rec["action"]["start_frame"])
        causal_prior = [
            copy.deepcopy(m)
            for m in committed_memories
            if is_causally_safe_prior_memory_entry(
                m, start_frame=start_f, strict_text=True
            )
        ]
        if rec.pop("_has_frozen_prior", False):
            frozen = rec["state_before"]["prior_memory"]
            if not isinstance(frozen, list) or not all(
                is_causally_safe_prior_memory_entry(m, start_frame=start_f)
                for m in frozen
            ):
                raise ValueError("Unsafe frozen history")
        else:
            rec["state_before"]["prior_memory"] = causal_prior
        provenance = rec.get("provenance")
        if not isinstance(provenance, dict):
            provenance = rec["provenance"] = {}
        if (
            provenance.get("strategy") == "2A"
            or provenance.get("pre_state_mode") != "blind_pre_state"
        ):
            provenance.update(pre_state_mode="posthoc_2A", forward_safe_pre_state=False)
        else:
            provenance["forward_safe_pre_state"] = (
                provenance.get("forward_safe_pre_state") is True
            )

        is_legacy_rec = str(rec.get("schema_version") or "").startswith(
            "fineart_action_cot"
        )
        mem_upd = rec["result"].get("memory_update")
        eff_mem_status = (
            mem_upd.get("memory_status", "confirmed" if is_legacy_rec else None)
            if isinstance(mem_upd, dict)
            else None
        )
        if (
            isinstance(mem_upd, dict)
            and eff_mem_status == "confirmed"
            and isinstance(mem_upd.get("text"), str)
            and mem_upd["text"].strip()
        ):
            cand_mem = {
                "action_index": rec.get("action_index", len(compiled)),
                "confirmed_frame": int(rec["result"]["confirmed_frame"]),
                "memory_status": "confirmed",
                "text": mem_upd["text"].strip(),
            }
            if is_causally_safe_prior_memory_entry(
                cand_mem,
                start_frame=cand_mem["confirmed_frame"],
                strict_text=True,
            ):
                committed_memories.append(cand_mem)

        pre_wh = rec.pop("window_handoff", None)
        if for_training_export:
            rec.pop("pending_actions", None)
            rec.pop("_audit_flags", None)
            rec["action"].pop("rationale", None)
        else:
            cand_wh = pre_wh
            if window_handoffs is not None and "window_index" in rec:
                w_idx = int(rec["window_index"])
                if 0 <= w_idx < len(window_handoffs):
                    cand_wh = window_handoffs[w_idx]
            if cand_wh is not None:
                safe_wh = sanitize_causal_window_handoff(
                    cand_wh,
                    cutoff_frame=int(rec["result"]["confirmed_frame"]),
                    strict_text=True,
                )
                if safe_wh is not None:
                    rec["window_handoff"] = copy.deepcopy(safe_wh)
        compiled.append(rec)

    return compiled
