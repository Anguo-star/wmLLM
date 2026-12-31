"""Split and stitch planning windows, trim stationary edges and snap cuts to motion."""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from wmllm.dataset.cot.ingest.kinematics import extract_prominent_gripper_pivots
from wmllm.dataset.cot.ingest.spans import (
    check_span_overmerge,
    rolling_path_sum,
    span_is_stationary,
)

from ..core.contracts import require, thaw
from ..validation.episode_rules import validate_plan


def split_planning_windows(
    n_frames: int,
    timestamps: np.ndarray,
    other_ranges: Sequence[dict[str, Any]],
    *,
    kin: dict[str, Any],
    fps: float,
    max_window_s: float,
    subtask_boundary_frames: set[int] | None = None,
) -> list[dict[str, int]]:
    """Split marathon episodes (`> max_window_s`) into planning windows with clean idle cuts or `4s` overlap zones."""
    if n_frames < 2:
        return []
    total_dur = float(timestamps[-1] - timestamps[0])
    if total_dur <= max_window_s:
        return [
            {
                "window_index": 0,
                "query_start": 0,
                "query_end": n_frames - 1,
                "nominal_start": 0,
                "nominal_end": n_frames - 1,
            }
        ]

    max_steps = max(round(10.0 * fps), round(max_window_s * fps))
    min_steps = max(round(5.0 * fps), round(0.55 * max_steps))
    overlap_steps = max(4, round(4.0 * fps))
    idle_spans = sorted(
        (int(r["start_frame"]), int(r["end_frame"]))
        for r in other_ranges
        if r.get("kind") == "stationary_idle"
    )
    subtask_cuts = sorted(
        int(f) for f in (subtask_boundary_frames or ()) if 0 < int(f) < n_frames - 1
    )
    smooth_spd = (
        rolling_path_sum(kin["arm_speed"].max(axis=1), max(1, round(0.15 * fps)))
        if len(kin["arm_speed"]) > 0
        else np.zeros(max(1, n_frames - 1), dtype=np.float64)
    )

    nominal_cuts: list[tuple[int, int, bool]] = []
    cur = 0
    while (n_frames - 1) - cur > round(1.08 * max_steps):
        lo_search = cur + min_steps
        hi_search = min(n_frames - 1 - min_steps // 2, cur + round(1.12 * max_steps))
        target_f = min(n_frames - 1, cur + max_steps)
        if hi_search <= lo_search:
            break

        # Priority 1: cut cleanly on a `stationary_idle` range (zero overlap needed!)
        idle_cands = [
            (rs, re_f)
            for rs, re_f in idle_spans
            if lo_search <= rs <= hi_search or lo_search <= re_f <= hi_search
        ]
        if idle_cands:
            best_rs, best_re = min(idle_cands, key=lambda pair: abs(pair[0] - target_f))
            nominal_cuts.append((cur, best_rs, False))
            cur = best_re
            continue

        # Priority 2: subtask cut
        sub_cands = [f for f in subtask_cuts if lo_search <= f <= hi_search]
        if sub_cands:
            cut_f = min(sub_cands, key=lambda f: abs(f - target_f))
        else:
            # Priority 3: local velocity minimum
            cut_f = lo_search + int(np.argmin(smooth_spd[lo_search:hi_search]))
        nominal_cuts.append((cur, cut_f, True))
        cur = cut_f

    nominal_cuts.append((cur, n_frames - 1, False))

    windows: list[dict[str, int]] = []
    prev_had_overlap = False
    for w_idx, (nom_s, nom_e, has_right_overlap) in enumerate(nominal_cuts):
        q_s = max(0, nom_s - overlap_steps) if prev_had_overlap else nom_s
        q_e = min(n_frames - 1, nom_e + overlap_steps) if has_right_overlap else nom_e
        windows.append(
            {
                "window_index": w_idx,
                "query_start": int(q_s),
                "query_end": int(q_e),
                "nominal_start": int(nom_s),
                "nominal_end": int(nom_e),
            }
        )
        prev_had_overlap = has_right_overlap
    return windows


def validate_window_inventory(
    payload: dict[str, Any],
    shown_frames: Sequence[int],
) -> None:
    """Unconditionally verify planner `inventory` IDs and ensure `first_observed_frame` belongs to `shown_frames`."""
    shown_set = set(shown_frames)
    seen: set[str] = set()
    for obj in payload.get("inventory", []):
        name = obj["id"].strip()
        if not name or name in seen or obj["first_observed_frame"] not in shown_set:
            raise ValueError(f"Untraceable or repeated inventory ID {name!r}")
        seen.add(name)


def validate_window_plan(
    payload: dict[str, Any],
    active_spans: Sequence[Sequence[int]],
    shown_frames: Sequence[int],
) -> None:
    """Check each raw plan before stitching. Projection must not hide skipped motion."""
    validate_window_inventory(payload, shown_frames)
    remaining = iter(payload["actions"])
    for lo, hi in active_spans:
        cursor = lo
        while cursor < hi:
            action = next(remaining, None)
            if (
                action is None
                or action["start_frame"] != cursor
                or not cursor < action["action_end_frame"] <= hi
            ):
                raise ValueError(
                    f"Non-contiguous plan at frame {cursor} in [{lo}, {hi}]"
                )
            cursor = action["action_end_frame"]
    if next(remaining, None) is not None:
        raise ValueError("Unexpected actions outside active spans")


def snap_planned_internal_cuts(
    cuts: Sequence[int],
    *,
    lo: int,
    hi: int,
    kin: dict[str, Any],
    fps: float,
    source_cfg: dict[str, Any],
    min_steps: int,
    snap_radius_frames: int | None = None,
) -> list[int]:
    """Snap coarse 1 Hz LLM internal cuts onto nearby prominent gripper onset/done/reversal pivots or velocity valleys."""
    if not cuts:
        return []
    radius = min(7, max(1, round(0.25 * fps))) if snap_radius_frames is None else min(7, snap_radius_frames)
    if radius <= 0:
        return list(cuts)
    thresholds = source_cfg.get("thresholds") or {}
    threshold = max(1e-6, float(thresholds.get("gripper_event_delta", 0.08)))
    stop = float(thresholds.get("arm_stop_speed", 0.012))
    grip = kin["grip"]
    w = max(1, round(0.2 * fps))
    if len(grip) <= 2*w or not len(kin["arm_speed"]):
        return list(cuts)

    # Score elbows (still <-> moving) and reversals in gripper-event units.
    delta = (grip[w:] - grip[:-w]) / threshold
    before, after = delta[:-w], delta[w:]
    small = np.minimum(abs(before), abs(after))
    large = np.maximum(abs(before), abs(after))
    elbow = (small < 0.25) & (large >= 0.65)
    reversal = (before * after < 0) & (small > 0.4)
    jaw = np.pad(np.max((elbow | reversal) * abs(before - after), axis=1), w)
    speed = kin["arm_speed"].max(axis=1)
    speed = np.append(speed, speed[-1])
    local = np.convolve(speed, np.ones(3)/3, "same")
    surrounding = np.convolve(speed, np.ones(2*w+1)/(2*w+1), "same")
    valley = np.maximum(0, 1 - local / np.maximum(surrounding, 1e-6))
    scores = np.minimum(jaw, 4) + valley * (surrounding > stop)
    # A cut can land on a distinct grasp/release extremum, never jump over it.
    anchors = sorted({p for col in grip.T for p in extract_prominent_gripper_pivots(col, threshold)[1:-1]})
    snapped = []
    for i, cut in enumerate(cuts):
        low = max(cut - radius, (snapped[-1] if snapped else lo) + min_steps)
        high = min(cut + radius, (cuts[i+1] if i+1 < len(cuts) else hi) - min_steps)
        for pivot in anchors:
            if low <= pivot <= cut:
                low = pivot
            if cut <= pivot <= high:
                high = pivot
                break
        best = max(range(low, high+1), key=lambda f: (
            scores[f] - 0.02 * abs(f-cut), -abs(f-cut)
        ), default=cut)
        snapped.append(best)
    return snapped


def trim_edge_stationary_from_spans(
    spans: Sequence[tuple[int, int, str]],
    other_ranges: Sequence[dict[str, Any]],
    *,
    kin: dict[str, Any],
    timestamps: np.ndarray,
    fps: float,
    source_cfg: dict[str, Any],
    timing_cfg: dict[str, Any],
) -> tuple[list[tuple[int, int, str]], list[dict[str, Any]], list[dict[str, int]]]:
    """Peel leading/trailing `>= stationary_min_s` near-stationary intervals (e.g. EP136 `[1, 150)`) out of edge spans."""
    if not spans:
        return [], list(other_ranges), []
    thresholds = source_cfg.get("thresholds") or {}
    stat_min_steps = max(2, round(float(timing_cfg.get("stationary_min_s", 1.0)) * fps))
    min_active_steps = max(2, round(0.30 * fps))
    stat_arm_exc = float(
        thresholds.get(
            "stationary_arm_excursion",
            5.0 if source_cfg.get("calibrated_aperture") else 0.005,
        )
    )
    stat_grip_exc = float(
        thresholds.get(
            "stationary_grip_excursion",
            0.35 if source_cfg.get("calibrated_aperture") else 0.02,
        )
    )
    stat_base_exc = float(thresholds.get("stationary_base_excursion", 0.008))
    def _window_within_still_bounds(a_f: int, b_f: int) -> bool:
        return span_is_stationary(
            kin, a_f, b_f, stat_grip_exc=stat_grip_exc, stat_arm_exc=stat_arm_exc,
            stat_base_exc=stat_base_exc, stat_rot_exc=float(thresholds.get("stationary_rot_excursion", 0.15)),
        )

    work_spans = list(spans)
    work_other = [dict(r) for r in other_ranges]
    trimmed_notes: list[dict[str, int]] = []

    # 1) Leading stationary prefix on every macro-leading span
    other_ends = {int(r["end_frame"]) for r in work_other} | {0}
    other_starts = {int(r["start_frame"]) for r in work_other} | {len(timestamps) - 1}
    new_spans: list[tuple[int, int, str]] = []
    for idx_sp, (s_f, e_f, rsn) in enumerate(work_spans):
        cur_s, cur_e = int(s_f), int(e_f)
        if (idx_sp == 0 or cur_s in other_ends) and (
            cur_e - cur_s
        ) >= stat_min_steps + min_active_steps:
            max_k = cur_e - min_active_steps
            if _window_within_still_bounds(cur_s, cur_s + stat_min_steps):
                lo_k, hi_k = cur_s + stat_min_steps, max_k
                best_k = lo_k
                while lo_k <= hi_k:
                    mid_k = (lo_k + hi_k) // 2
                    if _window_within_still_bounds(cur_s, mid_k):
                        best_k = mid_k
                        lo_k = mid_k + 1
                    else:
                        hi_k = mid_k - 1
                work_other.append(
                    {
                        "start_frame": cur_s,
                        "end_frame": best_k,
                        "duration_s": round(
                            float(timestamps[best_k] - timestamps[cur_s]), 4
                        ),
                        "kind": "stationary_idle",
                    }
                )
                trimmed_notes.append({"trimmed_start": cur_s, "trimmed_end": best_k})
                cur_s = best_k

        if (idx_sp == len(work_spans) - 1 or cur_e in other_starts) and (
            cur_e - cur_s
        ) >= stat_min_steps + min_active_steps:
            min_k = cur_s + min_active_steps
            if _window_within_still_bounds(cur_e - stat_min_steps, cur_e):
                lo_k, hi_k = min_k, cur_e - stat_min_steps
                best_k = hi_k
                while lo_k <= hi_k:
                    mid_k = (lo_k + hi_k) // 2
                    if _window_within_still_bounds(mid_k, cur_e):
                        best_k = mid_k
                        hi_k = mid_k - 1
                    else:
                        lo_k = mid_k + 1
                work_other.append(
                    {
                        "start_frame": best_k,
                        "end_frame": cur_e,
                        "duration_s": round(
                            float(timestamps[cur_e] - timestamps[best_k]), 4
                        ),
                        "kind": "stationary_idle",
                    }
                )
                trimmed_notes.append({"trimmed_start": best_k, "trimmed_end": cur_e})
                cur_e = best_k

        new_spans.append((cur_s, cur_e, rsn))

    # Merge contiguous `stationary_idle` entries in `work_other`
    work_other.sort(key=lambda r: (int(r["start_frame"]), int(r["end_frame"])))
    merged_other: list[dict[str, Any]] = []
    for r in work_other:
        if (
            merged_other
            and merged_other[-1].get("kind") == "stationary_idle"
            and r.get("kind") == "stationary_idle"
            and int(merged_other[-1]["end_frame"]) == int(r["start_frame"])
        ):
            merged_other[-1]["end_frame"] = int(r["end_frame"])
            merged_other[-1]["duration_s"] = round(
                float(
                    timestamps[int(r["end_frame"])]
                    - timestamps[int(merged_other[-1]["start_frame"])]
                ),
                4,
            )
        else:
            merged_other.append(r)

    return new_spans, merged_other, trimmed_notes


def project_and_validate_planned_spans(
    raw_actions_by_window: Sequence[tuple[dict[str, int], Sequence[dict[str, Any]]]],
    *,
    n_frames: int,
    active_macro_spans: Sequence[tuple[int, int]],
    kin: dict[str, Any],
    fps: float,
    source_cfg: dict[str, Any],
    max_unsplit_span_s: float = 18.0,
) -> tuple[list[tuple[int, int, str]], dict[str, Any]]:
    """Stitch windowed LLM cut points onto `active_macro_spans`, enforce anti-over-merge splits, and strip all prose."""
    min_steps = max(2, round(0.30 * fps))
    max_unsplit_steps = max(min_steps * 4, round(float(max_unsplit_span_s) * fps))
    overlap_tol = max(min_steps, round(4.0 * fps))

    # Stitch internal boundary cut points across planning windows without double-cutting overlap zones
    stitched_cuts: list[int] = []
    prev_nom_end: int | None = None
    for win_meta, raw_actions in raw_actions_by_window:
        nom_s = int(win_meta["nominal_start"])
        nom_e = int(win_meta["nominal_end"])
        win_points: set[int] = set()
        for act in raw_actions:
            s_raw = int(act["start_frame"])
            e_raw = int(act["action_end_frame"])
            if e_raw == n_frames:
                e_raw = n_frames - 1
            if 0 < s_raw < n_frames - 1:
                win_points.add(s_raw)
            if 0 < e_raw < n_frames - 1:
                win_points.add(e_raw)

        ordered_wp = sorted(win_points)
        if prev_nom_end is None:
            keep = [c for c in ordered_wp if c <= nom_e + overlap_tol // 2]
        else:
            last_kept = stitched_cuts[-1] if stitched_cuts else prev_nom_end
            low_floor = (
                max(last_kept + min_steps, nom_s - overlap_tol // 2)
                if abs(last_kept - nom_s) <= overlap_tol
                else nom_s
            )
            if not stitched_cuts or abs(last_kept - nom_s) > overlap_tol:
                stitched_cuts.append(nom_s)
                low_floor = nom_s + min_steps
            keep = [
                c
                for c in ordered_wp
                if low_floor
                <= c
                <= (nom_e + overlap_tol // 2 if nom_e < n_frames - 1 else n_frames - 1)
            ]
        for c in keep:
            if not stitched_cuts or (c - stitched_cuts[-1]) >= min_steps:
                stitched_cuts.append(c)
        prev_nom_end = nom_e

    smooth_spd = (
        rolling_path_sum(kin["arm_speed"].max(axis=1), max(1, round(0.15 * fps)))
        if len(kin["arm_speed"]) > 0
        else np.zeros(max(1, n_frames - 1), dtype=np.float64)
    )

    final_spans: list[tuple[int, int, str]] = []
    overmerge_splits: list[dict[str, Any]] = []
    unresolved_overmerges: list[dict[str, Any]] = []
    duration_splits: list[dict[str, int]] = []

    for m_start, m_end in active_macro_spans:
        if m_end <= m_start:
            continue
        if m_end - m_start < 2 * min_steps:
            final_spans.append((m_start, m_end, "global_semantic_plan"))
            continue

        internal_cuts: list[int] = []
        cur_prev = m_start
        for c in sorted(set(stitched_cuts)):
            if c - cur_prev >= min_steps and (m_end - c) >= min_steps:
                internal_cuts.append(c)
                cur_prev = c
        internal_cuts = snap_planned_internal_cuts(
            internal_cuts,
            lo=m_start,
            hi=m_end,
            kin=kin,
            fps=fps,
            source_cfg=source_cfg,
            min_steps=min_steps,
        )

        macro_points = [m_start, *internal_cuts, m_end]
        spans_work: list[tuple[int, int, str]] = [
            (a, b, "global_semantic_plan") for a, b in itertools.pairwise(macro_points)
        ]

        # Bounded iterative anti-over-merge splitting until zero splitable events remain
        max_passes = max(8, (m_end - m_start) // max(1, min_steps))
        for _ in range(max_passes):
            next_work: list[tuple[int, int, str]] = []
            did_split = False
            for s, e, rsn in spans_work:
                if e - s >= 2 * min_steps:
                    om_flags = check_span_overmerge(
                        kin, s, e, fps=fps, source_cfg=source_cfg
                    )
                    valid_fl = next(
                        (
                            fl
                            for fl in om_flags
                            if s + min_steps <= int(fl["split_frame"]) <= e - min_steps
                        ),
                        None,
                    )
                    if valid_fl is not None:
                        sp_f = int(valid_fl["split_frame"])
                        overmerge_splits.append(
                            {
                                "original_span": [s, e],
                                "split_frame": sp_f,
                                "arm": valid_fl["arm"],
                                "kind": valid_fl["kind"],
                            }
                        )
                        next_work.append((s, sp_f, rsn))
                        next_work.append((sp_f, e, "overmerge_guard_split"))
                        did_split = True
                        continue
                next_work.append((s, e, rsn))
            spans_work = next_work
            if not did_split:
                break

        for s, e, _rsn in spans_work:
            if e - s >= 2 * min_steps:
                for rem_fl in check_span_overmerge(
                    kin, s, e, fps=fps, source_cfg=source_cfg
                ):
                    if s + min_steps <= int(rem_fl["split_frame"]) <= e - min_steps:
                        unresolved_overmerges.append({"span": [s, e], **rem_fl})

        # Cap single unsplit spans exceeding `max_unsplit_steps` at local velocity minima
        for s, e, rsn in spans_work:
            cur_s = s
            cur_r = rsn
            while (e - cur_s) > max_unsplit_steps and (e - cur_s) >= 4 * min_steps:
                lo_b = cur_s + 2 * min_steps
                hi_b = min(e - 2 * min_steps, cur_s + max_unsplit_steps)
                if hi_b <= lo_b:
                    break
                sp_f = lo_b + int(np.argmin(smooth_spd[lo_b:hi_b]))
                duration_splits.append(
                    {"original_start": cur_s, "split_frame": int(sp_f), "end": e}
                )
                final_spans.append((cur_s, int(sp_f), cur_r))
                cur_s = int(sp_f)
                cur_r = "max_duration_bottleneck_split"
            final_spans.append((cur_s, e, cur_r))

    audit_stats = {
        "llm_internal_cuts_kept": len(stitched_cuts),
        "auto_overmerge_splits": overmerge_splits,
        "unresolved_overmerges": unresolved_overmerges,
        "auto_duration_splits": duration_splits,
        "final_segment_count": len(final_spans),
    }
    return final_spans, audit_stats


def stitch_episode_windows(n, windows, *, complete=True):
    """Check half-open seams and explicitly remap local IDs to the frozen inventory."""
    inventory, spans, idles = {}, [], []
    cursor = 0
    for lo, hi, plan in windows:
        validate_plan(plan, n, lo=lo, hi=hi, window=True)
        seam = plan["seam"]
        require(cursor == lo == seam["frame"], "Unmatched planning seam")
        cursor = hi
        local = {v["id"] for v in plan["inventory"]}
        aliases = {v["local_id"]: v["canonical_id"] for v in seam["aliases"]}
        require(
            len(aliases) == len(seam["aliases"])
            and aliases.keys() <= local
            and all(a == b or a not in inventory for a, b in aliases.items())
            and set(aliases.values()) <= inventory.keys(),
            "Invalid inventory remapping",
        )
        mapping = {k: aliases.get(k, k) for k in local}
        require(
            len(set(mapping.values())) == len(mapping), "Ambiguous inventory mapping"
        )
        for entry in plan["inventory"]:
            key = mapping[entry["id"]]
            if key in inventory:
                require(
                    entry["id"] in aliases and inventory[key]["role"] == entry["role"],
                    "Unconfirmed or conflicting reused ID",
                )
            else:
                inventory[key] = thaw(entry)
        pieces = thaw(plan["spans"])
        for item in pieces:
            item["object_ids"] = [mapping[k] for k in item["object_ids"]]
            item["hint"] = re.sub(
                r"\b[a-z][a-z0-9_]*\b",
                lambda m, mapping=mapping: mapping.get(m[0], m[0]),
                item["hint"],
            )
        if seam["continuation"]:
            require(
                spans
                and pieces
                and spans[-1]["end"] == lo == pieces[0]["start"]
                and spans[-1]["confirm"] is None,
                "Invalid action continuation",
            )
            left, right = spans[-1], pieces.pop(0)
            require(
                left["object_ids"] == right["object_ids"], "Conflicting seam objects"
            )
            left.update(
                end=right["end"],
                confirm=right["confirm"],
                hint=left["hint"] + " " + right["hint"],
            )
        spans.extend(pieces)
        idles.extend(thaw(plan["other_ranges"]))
    merged = {
        "inventory": list(inventory.values()),
        "spans": spans,
        "other_ranges": idles,
    }
    return validate_plan(merged, n) if complete else merged
