"""Compile episode segments, planning cues, hold samples and output rows."""

from __future__ import annotations

import bisect
import functools
import itertools
import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from wmllm.dataset.cot.core.codec import canonical_json, sha256_hex
from wmllm.dataset.cot.core.contracts import classify_fineart_aperture_grade
from wmllm.dataset.cot.ingest.kinematics import (
    extract_embodiment_kinematics,
    extract_prominent_gripper_pivots,
    load_fineart_urdf_chains,
)
from wmllm.dataset.cot.ingest.spans import (
    check_span_overmerge,
    compute_span_trajectory_knots,
    rolling_path_sum,
    span_is_stationary,
    summarize_kinematic_span,
)


def compile_episode_segments(
    source_id: str,
    states: np.ndarray,
    timestamps: np.ndarray,
    active_spans: Sequence[tuple[int, int] | tuple[int, int, str] | dict[str, Any]],
    other_ranges: Sequence[dict[str, Any]],
    *,
    fps: float,
    source_cfg: dict[str, Any],
    timing_cfg: dict[str, Any],
    sampling_cfg: dict[str, Any] | None = None,
    subtask_boundary_frames: set[int] | None = None,
    adaptive_middle_frames: bool = False,
    kin: dict[str, Any] | None = None,
    load_chains=load_fineart_urdf_chains,
) -> dict[str, Any]:
    """Compile `[start_frame, action_end_frame]` spans on full-rate trajectories with strict `[0, n-1]` coverage and prefix-only pre-state lookback."""
    n = len(states)
    if n < 2:
        return {
            "segments": [],
            "other_ranges": [
                {"start_frame": 0, "end_frame": max(0, n - 1), "kind": "short_idle"}
            ]
            if n == 1
            else [],
            "windows": [],
            "stats": {"total_frames": n, "active_frames": 0, "idle_frames": n},
        }
    if kin is None:
        kin = extract_embodiment_kinematics(
            source_id, states, timestamps, fps=fps, load_chains=load_chains
        )

    thresholds = source_cfg.get("thresholds") or {}
    grip_event_thr = float(thresholds.get("gripper_event_delta", 0.08))
    settle_steps = max(
        0, round(float(timing_cfg.get("confirm_settle_max_s", 0.3)) * fps)
    )
    deferred_settle_steps = max(
        settle_steps,
        round(float(timing_cfg.get("max_deferred_confirm_s", 5.0)) * fps),
    )
    subtask_cuts = set(subtask_boundary_frames or ())

    norm_other: list[dict[str, Any]] = []
    for r in other_ranges:
        rs = int(r["start_frame"])
        re_f = int(r["end_frame"])
        if re_f == n and rs < n - 1:
            re_f = n - 1
        if not (0 <= rs < re_f <= n - 1):
            raise ValueError(f"Invalid other_range [{rs}, {re_f}] for n={n}")
        norm_other.append(
            {
                **r,
                "start_frame": rs,
                "end_frame": re_f,
                "duration_s": round(float(timestamps[re_f] - timestamps[rs]), 4),
                "kind": str(r.get("kind") or "stationary_idle"),
            }
        )
    norm_other.sort(key=lambda r: (r["start_frame"], r["end_frame"]))

    compiled_segments: list[dict[str, Any]] = []
    for item in active_spans:
        if isinstance(item, dict) and "grip_start" in item and "arm_path" in item:
            seg_obj = dict(item)
            s_f = int(seg_obj["start_frame"])
            e_f = int(seg_obj["action_end_frame"])
            if e_f == n and s_f < n - 1:
                e_f = n - 1
                seg_obj = summarize_kinematic_span(
                    kin,
                    s_f,
                    e_f,
                    str(seg_obj.get("cut_reason") or "semantic_plan"),
                    source_id=source_id,
                    fps=fps,
                    source_cfg=source_cfg,
                )
            elif "trajectory_knots" not in seg_obj or "overmerge_flags" not in seg_obj:
                seg_obj.setdefault(
                    "trajectory_knots",
                    compute_span_trajectory_knots(
                        kin,
                        s_f,
                        e_f,
                        source_id=source_id,
                        source_cfg=source_cfg,
                        fps=fps,
                    ),
                )
                seg_obj.setdefault(
                    "overmerge_flags",
                    check_span_overmerge(
                        kin,
                        s_f,
                        e_f,
                        fps=fps,
                        source_cfg=source_cfg,
                    ),
                )
        else:
            if isinstance(item, dict):
                s_f = int(item["start_frame"])
                raw_e = int(item.get("action_end_frame", item.get("end_frame")))
                reason = str(item.get("cut_reason") or "global_semantic_plan")
            elif len(item) == 2:
                s_f, raw_e = int(item[0]), int(item[1])
                reason = "global_semantic_plan"
            else:
                s_f, raw_e, reason = int(item[0]), int(item[1]), str(item[2])
            e_f = (n - 1) if (raw_e == n and s_f < n - 1) else raw_e
            if not (0 <= s_f < e_f <= n - 1):
                raise ValueError(f"Invalid active span [{s_f}, {raw_e}] for n={n}")
            seg_obj = summarize_kinematic_span(
                kin,
                s_f,
                e_f,
                reason,
                source_id=source_id,
                fps=fps,
                source_cfg=source_cfg,
            )
        # Motion debouncing and semantic projection can both absorb a short clip.
        # Enforce RoboInter boundaries at their shared compilation point.
        if source_id in ("ri_droid", "ri_rh20t") and subtask_cuts:
            cuts = sorted(k for k in subtask_cuts if s_f < k < e_f)
            if cuts:
                for lo, hi in itertools.pairwise([s_f, *cuts, e_f]):
                    compiled_segments.append(summarize_kinematic_span(
                        kin, lo, hi, seg_obj["cut_reason"] if lo == s_f else "subtask_boundary",
                        source_id=source_id, fps=fps, source_cfg=source_cfg,
                    ))
                continue
        compiled_segments.append(seg_obj)
    compiled_segments.sort(key=lambda s: (s["start_frame"], s["action_end_frame"]))

    # Enforce 100% gap-free, overlap-free `[0, n-1]` coverage BEFORE computing causal lookbacks or windows
    intervals = sorted(
        [(s["start_frame"], s["action_end_frame"]) for s in compiled_segments]
        + [(r["start_frame"], r["end_frame"]) for r in norm_other]
    )
    if not intervals or intervals[0][0] != 0 or intervals[-1][1] != n - 1:
        raise RuntimeError(
            f"Timeline coverage boundary mismatch for n={n}: {intervals[:2]}..{intervals[-2:]}"
        )
    for (_, a_end), (b_start, _) in itertools.pairwise(intervals):
        if a_end != b_start:
            raise RuntimeError(f"Timeline gap or overlap between {a_end} and {b_start}")

    # Passive settle extension into `stationary_idle` is disabled by default (`allow_idle_passive_settle=False`)
    # so confirmation windows never overlap `stationary_idle`, `unobservable`, or `next_active_start` unless explicitly opted in.
    allow_idle_settle = bool(timing_cfg.get("allow_idle_passive_settle", False))
    idle_by_start = (
        {
            r["start_frame"]: r["end_frame"]
            for r in norm_other
            if r.get("kind") == "stationary_idle"
        }
        if allow_idle_settle
        else {}
    )
    lookback_hi = [
        float(x) for x in timing_cfg.get("lookback_high_risk_s", [0.2, 0.5, 1.0, 2.0])
    ]
    lookback_lo = [float(x) for x in timing_cfg.get("lookback_balanced_s", [0.2, 1.0])]
    prior_gripper_event_frames: list[int] = []
    posthoc_reopen_pairs: list[dict[str, int]] = []

    raw_grip_step_frames = [
        int(idx + 1)
        for idx in np.flatnonzero(
            np.abs(kin["grip_delta"]).max(axis=1) >= grip_event_thr * 0.25
        )
    ]

    # Pass 1: Assign `confirmed_frame`, `action_index`, `duration_s`, calibrated aperture grades, and strictly causal `attempt_flag` (NEVER backfill onto prior actions!)
    for seg_idx, seg in enumerate(compiled_segments):
        s_f = seg["start_frame"]
        e_f = seg["action_end_frame"]
        is_retry_or_reversal = seg["cut_reason"] == "direction_reversal"
        if (
            seg_idx > 0
            and compiled_segments[seg_idx - 1]["gripper_action"] == "close"
            and seg["gripper_action"] == "open"
            and seg["dominant_arm"] == compiled_segments[seg_idx - 1]["dominant_arm"]
            and (s_f - compiled_segments[seg_idx - 1]["start_frame"])
            <= round(2.5 * fps)
        ):
            posthoc_reopen_pairs.append(
                {"close_action_index": seg_idx - 1, "reopen_action_index": seg_idx}
            )
            is_retry_or_reversal = True
        if is_retry_or_reversal:
            seg["attempt_flag"] = "reversal_or_retry"

        needs_passive_settle_watch = (
            seg["gripper_action"] in ("open", "transient_adjust")
            or seg["cut_reason"] == "direction_reversal"
            or seg.get("attempt_flag") is not None
        )
        idle_end = idle_by_start.get(e_f, e_f) if needs_passive_settle_watch else e_f
        confirm_f = min(idle_end, e_f + settle_steps)
        seg["confirmed_frame"] = confirm_f
        seg["action_index"] = seg_idx
        seg["duration_s"] = round(float(timestamps[e_f] - timestamps[s_f]), 4)

        if source_cfg.get("calibrated_aperture"):
            seg["aperture_grade_before"] = {
                arm: classify_fineart_aperture_grade(val)
                for arm, val in zip(kin["arm_names"], seg["grip_start"], strict=True)
            }
            seg["aperture_grade_after"] = {
                arm: classify_fineart_aperture_grade(val)
                for arm, val in zip(kin["arm_names"], seg["grip_end"], strict=True)
            }

    eff_sampling = sampling_cfg or {}
    min_mid = int(eff_sampling.get("min_middle_frames", 2))
    max_mid = int(eff_sampling.get("max_middle_frames", 6))
    mid_stride_s = max(0.2, float(eff_sampling.get("middle_stride_s", 1.07)))
    mid_offset_s = max(0.0, float(eff_sampling.get("middle_offset_s", 0.8)))
    grip_weight = float(eff_sampling.get("grip_weight", 1.35))

    # Pass 2: Compute capped `settle_check_until_frame`, prefix-only `pre_state_lookback_frames`, `process_frames`, and `causal_lookback_frames`
    for seg in compiled_segments:
        s_f = seg["start_frame"]
        e_f = seg["action_end_frame"]
        confirm_f = seg["confirmed_frame"]
        has_attempt_flag = seg.get("attempt_flag") is not None

        needs_passive_settle_watch = (
            seg["gripper_action"] in ("open", "transient_adjust")
            or seg["cut_reason"] == "direction_reversal"
            or has_attempt_flag
        )
        idle_end = idle_by_start.get(e_f, e_f) if needs_passive_settle_watch else e_f
        seg["settle_check_until_frame"] = (
            min(n - 1, idle_end, max(confirm_f, e_f + deferred_settle_steps))
            if needs_passive_settle_watch
            else confirm_f
        )

        if e_f - s_f <= 1:
            proc_frames = sorted({s_f, e_f})
        else:
            interior_lo = s_f + 1
            interior_hi = e_f  # exclusive
            priority_extrema: list[int] = []
            interior_picks: list[int] = []
            g_range_arr = np.asarray(seg["grip_range"], dtype=np.float64)
            if float(g_range_arr.max()) >= grip_event_thr * 0.45 and e_f - s_f >= 3:
                g_arm = int(np.argmax(g_range_arr))
                g_full_arm = kin["grip"][s_f : e_f + 1, g_arm]
                raw_pivots = extract_prominent_gripper_pivots(
                    g_full_arm, grip_event_thr * 0.45
                )
                if len(raw_pivots) >= 3:
                    for p_rel in raw_pivots[1:]:
                        if 0 < p_rel < (e_f - s_f):
                            priority_extrema.append(s_f + p_rel)
                g_int = kin["grip"][s_f + 1 : e_f, g_arm]
                ep_lo = min(kin["grip"][s_f, g_arm], kin["grip"][e_f, g_arm])
                ep_hi = max(kin["grip"][s_f, g_arm], kin["grip"][e_f, g_arm])
                f_min = s_f + 1 + int(np.argmin(g_int))
                f_max = s_f + 1 + int(np.argmax(g_int))
                has_low_overshoot = ep_lo - float(g_int.min()) >= grip_event_thr * 0.2
                has_high_overshoot = float(g_int.max()) - ep_hi >= grip_event_thr * 0.2
                if has_low_overshoot or has_high_overshoot:
                    if float(g_int.min()) < ep_lo - 1e-6 or has_high_overshoot:
                        priority_extrema.append(f_min)
                    if float(g_int.max()) > ep_hi + 1e-6 or has_low_overshoot:
                        priority_extrema.append(f_max)
                priority_extrema = list(dict.fromkeys(priority_extrema))
                interior_picks.extend(priority_extrema)
                for p_rel in raw_pivots:
                    if 0 < p_rel < (e_f - s_f):
                        interior_picks.append(s_f + p_rel)
                interior_picks = list(dict.fromkeys(interior_picks))

            g_step_slice = np.abs(kin["grip_delta"][s_f:e_f]).max(axis=1)
            step_mag = (
                kin["arm_step"][s_f:e_f].max(axis=1)
                + 0.25 * kin["rot_step"][s_f:e_f].max(axis=1)
                + kin["base_step"][s_f:e_f]
            )
            if not adaptive_middle_frames:
                if not interior_picks:
                    if (
                        seg["gripper_action"] in ("open", "close", "transient_adjust")
                        and float(g_step_slice.max()) > 0
                    ):
                        mid_f = min(
                            e_f - 1,
                            max(s_f + 1, s_f + int(np.argmax(g_step_slice)) + 1),
                        )
                    else:
                        total_mag = float(step_mag.sum())
                        if total_mag > 1e-9:
                            csum = np.cumsum(step_mag)
                            rel = int(np.searchsorted(csum, 0.5 * total_mag))
                            mid_f = min(
                                interior_hi - 1, max(interior_lo, s_f + rel + 1)
                            )
                        else:
                            mid_f = (s_f + e_f) // 2
                    interior_picks.append(mid_f)
                proc_frames = sorted(
                    {s_f, *list(dict.fromkeys(interior_picks))[:2], e_f}
                )
            else:
                dur_s = max(0.0, float(timestamps[e_f] - timestamps[s_f]))
                avail_int = (e_f - s_f) - 1
                raw_k = (
                    min_mid
                    if dur_s <= mid_offset_s
                    else round(min_mid + (dur_s - mid_offset_s) / mid_stride_s)
                )
                k_mid = max(
                    1,
                    min(
                        avail_int,
                        max(
                            min_mid if avail_int >= min_mid else 1,
                            min(max_mid, max(int(raw_k), len(priority_extrema))),
                        ),
                    ),
                )
                anchors: list[int] = list(dict.fromkeys(interior_picks))
                if float(g_step_slice.max()) >= grip_event_thr * 0.25:
                    peak_g_f = min(
                        e_f - 1, max(s_f + 1, s_f + int(np.argmax(g_step_slice)) + 1)
                    )
                    if peak_g_f not in anchors:
                        anchors.append(peak_g_f)
                for arm_info in (seg.get("trajectory_knots") or {}).values():
                    if isinstance(arm_info, dict):
                        for leg in arm_info.get("legs") or ():
                            tf = int(leg.get("to_frame", e_f))
                            if interior_lo <= tf < interior_hi and tf not in anchors:
                                anchors.append(tf)
                min_gap = max(1, (e_f - s_f) // (k_mid + 2))
                ext_gap = max(1, min(min_gap, round(0.10 * fps)))
                chosen_int: list[int] = []
                for pf_ext in priority_extrema:
                    if all(abs(pf_ext - cf) >= ext_gap for cf in chosen_int):
                        chosen_int.append(pf_ext)
                    if len(chosen_int) >= k_mid:
                        break
                for af in anchors:
                    if len(chosen_int) >= k_mid:
                        break
                    if af not in chosen_int and all(
                        abs(af - cf) >= min_gap for cf in chosen_int
                    ):
                        chosen_int.append(af)
                if len(chosen_int) < k_mid:
                    m_scale = (
                        float(np.percentile(step_mag, 90)) if len(step_mag) else 1.0
                    )
                    m_norm = step_mag / max(1e-9, m_scale if m_scale > 1e-9 else 1.0)
                    g_norm = g_step_slice / max(1e-9, grip_event_thr)
                    act_w = 0.25 + m_norm + grip_weight * g_norm
                    csum_w = np.cumsum(act_w)
                    tot_w = float(csum_w[-1])
                    for q_idx in range(1, k_mid + 3):
                        if len(chosen_int) >= k_mid:
                            break
                        q_target = (q_idx / float(k_mid + 3)) * tot_w
                        rel_i = int(np.searchsorted(csum_w, q_target))
                        cand_f = min(interior_hi - 1, max(interior_lo, s_f + rel_i + 1))
                        if cand_f not in chosen_int and all(
                            abs(cand_f - cf) >= min_gap for cf in chosen_int
                        ):
                            chosen_int.append(cand_f)
                if len(chosen_int) < k_mid:
                    for cand_f in np.linspace(
                        interior_lo, interior_hi - 1, num=k_mid, dtype=int
                    ):
                        cf_int = int(cand_f)
                        if cf_int not in chosen_int:
                            chosen_int.append(cf_int)
                        if len(chosen_int) >= k_mid:
                            break
                proc_frames = sorted({s_f, *sorted(chosen_int[:k_mid]), e_f})
        seg["process_frames"] = proc_frames

        # Prefix-only Hop-1 lookback (`<= start_frame`, strictly invariant to `[s_f, e_f]` motion, `risk_tier`, or `attempt_flag`!)
        pre_lb_set = {max(0, s_f - round(sec * fps)) for sec in lookback_lo if s_f > 0}
        pos_g = bisect.bisect_left(raw_grip_step_frames, s_f)
        if pos_g > 0:
            pre_lb_set.add(raw_grip_step_frames[pos_g - 1])
        pre_lb_set.discard(s_f)
        valid_from = kin.get("valid_from", 0)
        pre_lb = sorted(f for f in pre_lb_set if valid_from <= f < s_f)
        seg["pre_state_lookback_frames"] = pre_lb

        high_risk = (
            seg["cut_reason"] == "direction_reversal"
            or has_attempt_flag
            or seg["gripper_action"] == "transient_adjust"
            or (seg["bimanual_active"] and seg["phase"] == "physical_interaction")
        )
        medium_risk = (not high_risk) and (
            seg["phase"] == "physical_interaction" or seg["bimanual_active"]
        )
        lb_offsets = lookback_hi if (high_risk or medium_risk) else lookback_lo
        lb_set = {
            *pre_lb,
            *(max(0, s_f - round(sec * fps)) for sec in lb_offsets if s_f > 0),
        }
        if prior_gripper_event_frames:
            lb_set.add(prior_gripper_event_frames[-1])
        lb_set.discard(s_f)
        seg["causal_lookback_frames"] = sorted(f for f in lb_set if valid_from <= f < s_f)
        seg["risk_tier"] = "high" if high_risk else "medium" if medium_risk else "low"

        if seg["gripper_action"] in ("open", "close", "transient_adjust"):
            prior_gripper_event_frames.append(e_f)

    # `ljx` Long-Episode Soft-Cut Windowing (`> 60s` -> `20-45s`, target `30s`, `+4.5s` soft right buffer)
    ep_duration_s = float(timestamps[-1] - timestamps[0])
    long_thr_s = float(timing_cfg.get("long_episode_threshold_s", 60.0))
    win_min_s = float(timing_cfg.get("window_min_s", 20.0))
    win_target_s = float(timing_cfg.get("window_target_s", 30.0))
    win_max_s = float(timing_cfg.get("window_max_s", 45.0))
    soft_buf_steps = max(
        0, round(float(timing_cfg.get("window_soft_right_buffer_s", 4.5)) * fps)
    )

    windows: list[dict[str, Any]] = []
    if not compiled_segments:
        windows = []
    elif ep_duration_s <= long_thr_s:
        first_act = compiled_segments[0]["start_frame"]
        last_act = compiled_segments[-1]["action_end_frame"]
        last_conf = compiled_segments[-1]["confirmed_frame"]
        windows.append(
            {
                "window_index": 0,
                "start_frame": first_act,
                "end_frame": last_act,
                "confirmed_frame": last_conf,
                "soft_end_frame": min(n - 1, max(last_conf, last_act + soft_buf_steps)),
                "action_indices": [s["action_index"] for s in compiled_segments],
                "cut_priority": "full_episode",
            }
        )
    else:
        cur_idx = 0
        win_idx = 0
        while cur_idx < len(compiled_segments):
            w_start = compiled_segments[cur_idx]["start_frame"]
            t_start = float(timestamps[w_start])
            best_end_idx = cur_idx
            best_priority = 4
            best_dist = math.inf

            j = cur_idx
            while j < len(compiled_segments):
                cand_end = compiled_segments[j]["action_end_frame"]
                elapsed_s = float(timestamps[cand_end]) - t_start
                if elapsed_s > win_max_s and j > cur_idx:
                    break
                if elapsed_s >= win_min_s or j == len(compiled_segments) - 1:
                    seg_j = compiled_segments[j]
                    if j == len(compiled_segments) - 1:
                        prio = 0
                    elif cand_end in subtask_cuts:
                        prio = 1
                    elif (
                        seg_j["gripper_action"] == "open"
                        and not seg_j["bimanual_active"]
                    ) or cand_end in idle_by_start:
                        prio = 2
                    else:
                        prio = 3
                    dist = abs(elapsed_s - win_target_s)
                    if (prio, dist) < (best_priority, best_dist):
                        best_priority = prio
                        best_dist = dist
                        best_end_idx = j
                j += 1

            if best_end_idx == cur_idx and cur_idx + 1 < len(compiled_segments):
                while (
                    best_end_idx + 1 < len(compiled_segments)
                    and float(
                        timestamps[compiled_segments[best_end_idx]["action_end_frame"]]
                    )
                    - t_start
                    < win_min_s
                ):
                    best_end_idx += 1

            sub_segs = compiled_segments[cur_idx : best_end_idx + 1]
            w_end = sub_segs[-1]["action_end_frame"]
            w_conf = sub_segs[-1]["confirmed_frame"]
            prio_label = {
                0: "episode_end",
                1: "subtask_boundary",
                2: "release_or_quiet_boundary",
                3: "low_speed_segment_boundary",
                4: "fallback_max_window",
            }[best_priority]
            windows.append(
                {
                    "window_index": win_idx,
                    "start_frame": w_start,
                    "end_frame": w_end,
                    "confirmed_frame": w_conf,
                    "soft_end_frame": min(n - 1, max(w_conf, w_end + soft_buf_steps)),
                    "action_indices": [s["action_index"] for s in sub_segs],
                    "cut_priority": prio_label,
                }
            )
            win_idx += 1
            cur_idx = best_end_idx + 1

    idle_frames = sum(r["end_frame"] - r["start_frame"] for r in norm_other)
    active_frames = (n - 1) - idle_frames
    return {
        "segments": compiled_segments,
        "other_ranges": norm_other,
        "windows": windows,
        "stats": {
            "total_frames": n,
            "active_step_frames": active_frames,
            "idle_step_frames": idle_frames,
            "idle_ratio": round(idle_frames / max(1, n - 1), 4),
            "num_segments": len(compiled_segments),
            "num_windows": len(windows),
            "posthoc_reopen_pairs": posthoc_reopen_pairs,
        },
    }


def extract_episode_planning_cues(
    source_id: str,
    kin: dict[str, Any],
    other_ranges: Sequence[dict[str, Any]],
    *,
    timestamps: np.ndarray,
    fps: float,
    source_cfg: dict[str, Any],
    subtask_boundary_frames: set[int] | None = None,
    window_range: tuple[int, int] | None = None,
    measurement_interval_s: float = 0.4,
) -> dict[str, Any]:
    """Extract active macro-intervals, dense candidate kinematic cut cues, and a compact trajectory table for global planning."""
    n = len(timestamps)
    w_lo, w_hi = (
        (0, n - 1)
        if window_range is None
        else (max(0, int(window_range[0])), min(n - 1, int(window_range[1])))
    )
    if w_hi <= w_lo:
        return {"active_macro_spans": [], "candidate_cues": [], "trajectory_table": []}

    other_sorted = sorted(
        (
            max(w_lo, int(r["start_frame"])),
            min(w_hi, int(r["end_frame"])),
            str(r.get("kind") or "stationary_idle"),
        )
        for r in other_ranges
        if int(r["end_frame"]) > w_lo and int(r["start_frame"]) < w_hi
    )
    active_macro: list[tuple[int, int]] = []
    cur = w_lo
    for rs, re_f, _ in other_sorted:
        if rs > cur:
            active_macro.append((cur, rs))
        cur = max(cur, re_f)
    if cur < w_hi:
        active_macro.append((cur, w_hi))

    thresholds = source_cfg.get("thresholds") or {}
    arm_start = float(thresholds.get("arm_start_speed", 0.025))
    arm_stop = float(thresholds.get("arm_stop_speed", 0.012))
    grip_thr = float(thresholds.get("gripper_event_delta", 0.08))
    stat_grip_exc = float(
        thresholds.get(
            "stationary_grip_excursion",
            0.35 if source_id == "fineart" else 0.02,
        )
    )
    rev_cos_thr = float(thresholds.get("reversal_cos_threshold", -0.35))
    subtask_cuts = {
        int(f) for f in (subtask_boundary_frames or ()) if w_lo < int(f) < w_hi
    }

    half_w = max(1, round(0.25 * fps))
    slow_w = max(half_w * 2, round(1.0 * fps))
    min_cue_gap = max(2, round(0.25 * fps))
    cue_map: dict[int, list[str]] = defaultdict(list)
    for f in sorted(subtask_cuts):
        cue_map[f].append("subtask_boundary")

    for a_s, a_e in active_macro:
        cue_map[a_s].append("active_start")
        cue_map[a_e].append("active_end")
        g_series = kin["grip"][a_s : a_e + 1]
        for local_t in range(min_cue_gap, (a_e - a_s) - min_cue_gap + 1):
            f = a_s + local_t
            sb = g_series[local_t] - g_series[max(0, local_t - half_w)]
            sa = g_series[min(len(g_series) - 1, local_t + half_w)] - g_series[local_t]
            if bool(
                np.any(
                    (np.abs(sb) >= grip_thr * 0.5)
                    & (np.abs(sa) >= grip_thr * 0.5)
                    & ((sb * sa) < 0.0)
                )
            ):
                cue_map[f].append("grip_reversal")
                continue
            slow_sb = g_series[local_t] - g_series[max(0, local_t - slow_w)]
            slow_sa = (
                g_series[min(len(g_series) - 1, local_t + slow_w)] - g_series[local_t]
            )
            for arm_i, arm_name in enumerate(kin["arm_names"]):
                if (
                    abs(float(sb[arm_i])) < grip_thr * 0.35
                    and abs(float(sa[arm_i])) >= grip_thr * 0.85
                ):
                    cue_map[f].append(
                        f"{arm_name}_grip_{'open' if sa[arm_i] > 0 else 'close'}_onset"
                    )
                elif (
                    abs(float(sb[arm_i])) >= grip_thr * 0.85
                    and abs(float(sa[arm_i])) < grip_thr * 0.35
                ):
                    cue_map[f].append(
                        f"{arm_name}_grip_{'open' if sb[arm_i] > 0 else 'close'}_done"
                    )
                elif (
                    abs(float(slow_sb[arm_i])) <= stat_grip_exc * 1.5
                    and abs(float(slow_sa[arm_i])) >= grip_thr
                ):
                    cue_map[f].append(
                        f"{arm_name}_grip_{'open' if slow_sa[arm_i] > 0 else 'close'}_onset"
                    )
            if kin["arm_speed"].shape[1] == 2:
                pre_spd = kin["arm_speed"][max(a_s, f - half_w) : f].mean(axis=0)
                post_spd = kin["arm_speed"][f : min(a_e, f + half_w)].mean(axis=0)
                if (
                    pre_spd[0] > arm_start
                    and pre_spd[1] < arm_stop
                    and post_spd[1] > arm_start
                    and post_spd[0] < arm_stop
                ) or (
                    pre_spd[1] > arm_start
                    and pre_spd[0] < arm_stop
                    and post_spd[0] > arm_start
                    and post_spd[1] < arm_stop
                ):
                    cue_map[f].append("bimanual_switch")
            v1 = kin["d_vec"][max(a_s, f - half_w) : f].sum(axis=0)
            v2 = kin["d_vec"][f : min(a_e, f + half_w)].sum(axis=0)
            for arm_i, arm_name in enumerate(kin["arm_names"]):
                n1 = float(np.linalg.norm(v1[arm_i]))
                n2 = float(np.linalg.norm(v2[arm_i]))
                min_disp = arm_start * (half_w / fps) * 0.8
                if (
                    n1 >= min_disp
                    and n2 >= min_disp
                    and float(np.dot(v1[arm_i], v2[arm_i]) / (n1 * n2)) <= rev_cos_thr
                ):
                    cue_map[f].append(f"{arm_name}_direction_turn")
            if source_cfg.get("has_mobile_base") and len(kin["base_speed"]) > f:
                base_start_thr = float(thresholds.get("base_start_speed", 0.03))
                base_stop_thr = float(thresholds.get("base_stop_speed", 0.015))
                b_pre = float(kin["base_speed"][max(a_s, f - half_w) : f].mean())
                b_post = float(
                    kin["base_speed"][f : min(len(kin["base_speed"]), a_e, f + half_w)].mean()
                )
                if b_pre < base_stop_thr and b_post >= base_start_thr:
                    cue_map[f].extend(("base_move", "base_move_start"))
                elif b_pre >= base_start_thr and b_post < base_stop_thr:
                    cue_map[f].append("base_move_stop")

    if source_cfg.get("has_mobile_base"):
        for start, end in active_macro:
            speed = kin["base_speed"][start:end]
            if len(speed) and float(speed.max()) >= float(thresholds.get("base_start_speed", 0.03)):
                cue_map[start + int(np.argmax(speed))].append("base_move")
    dedup_cues: list[dict[str, Any]] = []
    for f in sorted(cue_map):
        tags = list(dict.fromkeys(cue_map[f]))
        is_anchor = any(
            t
            in (
                "active_start",
                "active_end",
                "subtask_boundary",
                "grip_reversal",
                "bimanual_switch",
            )
            for t in tags
        )
        if (
            not is_anchor
            and dedup_cues
            and (f - int(dedup_cues[-1]["frame"])) < min_cue_gap
            and set(tags) == set(dedup_cues[-1]["cues"])
        ):
            continue
        dedup_cues.append(
            {
                "frame": int(f),
                "t_s": round(float(timestamps[f] - timestamps[0]), 3),
                "cues": tags,
            }
        )

    step_stride = max(1, round(float(measurement_interval_s) * fps))
    sample_frames = sorted(
        {
            w_lo,
            w_hi,
            *range(w_lo, w_hi + 1, step_stride),
            *(a for a, _ in active_macro),
            *(b for _, b in active_macro),
        }
    )
    exact_fk = bool(kin.get("pos_mm_is_exact_fk")) and kin.get("pos_mm") is not None
    traj_rows: list[dict[str, Any]] = []
    for f in sample_frames:
        if f < kin.get("valid_from", 0):
            continue
        row: dict[str, Any] = {
            "frame": int(f),
            "t_s": round(float(timestamps[f] - timestamps[0]), 3),
            "grip": [round(float(x), 3) for x in kin["grip"][f]],
        }
        if exact_fk and kin.get("pos_mm") is not None:
            row["eef_mm"] = [
                [round(float(c), 1) for c in arm_xyz] for arm_xyz in kin["pos_mm"][f]
            ]
        elif f < n - 1:
            row["arm_speed"] = [round(float(x), 4) for x in kin["arm_speed"][f]]
        if source_cfg.get("has_mobile_base") and kin.get("base_pos") is not None:
            row["base_yaw_rad"] = round(float(kin["base_yaw_rad"][f]), 5)
            row["base_xy_m"] = [
                round(float(kin["base_pos"][f, 0]), 3),
                round(float(kin["base_pos"][f, 1]), 3),
            ]
            if f < len(kin["base_speed"]):
                row["base_speed"] = round(float(kin["base_speed"][f]), 4)
        traj_rows.append(row)

    return {
        "active_macro_spans": [[int(a), int(b)] for a, b in active_macro],
        "candidate_cues": dedup_cues,
        "trajectory_table": traj_rows,
    }


def segment_episode_motion(
    source_id: str,
    states: np.ndarray,
    timestamps: np.ndarray,
    *,
    fps: float,
    source_cfg: dict[str, Any],
    timing_cfg: dict[str, Any],
    subtask_boundary_frames: set[int] | None = None,
    load_chains=load_fineart_urdf_chains,
) -> dict[str, Any]:
    """Segment an episode into `ljx`-faithful semantic actions, gap-free `other_ranges`, soft-cut windows, and F3 keyframes."""
    n = len(states)
    if n < 2:
        return {
            "segments": [],
            "other_ranges": [
                {"start_frame": 0, "end_frame": max(0, n - 1), "kind": "short_idle"}
            ]
            if n == 1
            else [],
            "windows": [],
            "stats": {"total_frames": n, "active_frames": 0, "idle_frames": n},
        }

    kin = extract_embodiment_kinematics(
        source_id, states, timestamps, fps=fps, load_chains=load_chains
    )
    thresholds = source_cfg.get("thresholds") or {}
    arm_start = float(thresholds.get("arm_start_speed", 0.025))
    arm_stop = float(thresholds.get("arm_stop_speed", 0.012))
    rot_start = float(thresholds.get("rot_start_speed", 0.12))
    rot_stop = float(thresholds.get("rot_stop_speed", 0.06))
    base_start = float(thresholds.get("base_start_speed", 0.03))
    base_stop = float(thresholds.get("base_stop_speed", 0.015))
    grip_event_thr = float(thresholds.get("gripper_event_delta", 0.08))
    rev_cos_thr = float(thresholds.get("reversal_cos_threshold", -0.35))

    stat_min_steps = max(1, round(float(timing_cfg.get("stationary_min_s", 1.0)) * fps))
    micro_merge_steps = max(
        1, round(float(timing_cfg.get("micro_pause_merge_s", 0.5)) * fps)
    )
    lift_merge_steps = max(
        1, round(float(timing_cfg.get("grasp_verify_lift_merge_s", 0.35)) * fps)
    )
    stat_arm_exc = float(
        thresholds.get(
            "stationary_arm_excursion",
            5.0 if source_id == "fineart" else 0.005,
        )
    )
    stat_grip_exc = float(
        thresholds.get(
            "stationary_grip_excursion",
            0.35 if source_id == "fineart" else 0.02,
        )
    )
    stat_rot_exc = float(
        thresholds.get(
            "stationary_rot_excursion",
            0.15 if source_id == "fineart" else 0.12,
        )
    )
    stat_base_exc = float(thresholds.get("stationary_base_excursion", 0.008))

    max_arm_spd = kin["arm_speed"].max(axis=1)
    max_rot_spd = kin["rot_speed"].max(axis=1)
    base_spd = kin["base_speed"]
    step_grip_change = np.abs(kin["grip_delta"]).max(axis=1)

    jitter_steps = max(1, min(3, round(0.1 * fps)))
    smooth_arm = rolling_path_sum(max_arm_spd, jitter_steps)
    smooth_rot = rolling_path_sum(max_rot_spd, jitter_steps)
    smooth_base = rolling_path_sum(base_spd, jitter_steps)
    raw_step_active = (
        (max_arm_spd >= arm_stop)
        | (max_rot_spd >= rot_stop)
        | (base_spd >= base_stop)
        | (step_grip_change >= grip_event_thr * 0.15)
    )

    # Hysteresis start/stop mask over transitions `0..n-2`, snapped to exact quiet step boundaries
    high_mask = (
        (
            (smooth_arm >= arm_start)
            | (smooth_rot >= rot_start)
            | (smooth_base >= base_start)
        )
        & raw_step_active
    ) | (step_grip_change >= grip_event_thr * 0.25)
    low_mask = (
        (
            (smooth_arm >= arm_stop)
            | (smooth_rot >= rot_stop)
            | (smooth_base >= base_stop)
        )
        & raw_step_active
    ) | (step_grip_change >= grip_event_thr * 0.15)
    active_step = np.zeros(n - 1, dtype=bool)
    in_motion = False
    for i in range(n - 1):
        if not in_motion and high_mask[i]:
            in_motion = True
        elif in_motion and not low_mask[i]:
            in_motion = False
        active_step[i] = in_motion

    # Compress brief stationary dips `< micro_merge_steps` unless they sit on an explicit subtask cut
    subtask_cuts = set(subtask_boundary_frames or ())
    i = 0
    while i < n - 1:
        if not active_step[i]:
            j = i
            while j < n - 1 and not active_step[j]:
                j += 1
            gap_len = j - i
            if (
                i > 0
                and j < n - 1
                and gap_len < stat_min_steps
                and gap_len <= micro_merge_steps
                and not any(f in subtask_cuts for f in range(i, j + 1))
            ):
                active_step[i:j] = True
            i = j
        else:
            i += 1

    # Any inactive span shorter than `stat_min_steps` that was NOT at start/end is absorbed unless `>= stat_min_steps`
    # Identify contiguous active vs stationary spans on transition indices `[0, n-1)`
    raw_spans: list[tuple[bool, int, int]] = []
    cur_state = bool(active_step[0])
    span_start = 0
    for idx in range(1, n - 1):
        st = bool(active_step[idx])
        if st != cur_state:
            raw_spans.append((cur_state, span_start, idx))
            cur_state = st
            span_start = idx
    raw_spans.append((cur_state, span_start, n - 1))

    _span_is_truly_still = functools.partial(
        span_is_stationary, kin, stat_grip_exc=stat_grip_exc, stat_arm_exc=stat_arm_exc,
        stat_base_exc=stat_base_exc, stat_rot_exc=stat_rot_exc,
    )

    quiet_horizon = max(stat_min_steps, round(3.0 * fps), 10)
    quiet_grip_step = stat_grip_exc / quiet_horizon * 0.6
    quiet_arm_spd = min(arm_stop * 0.35, (stat_arm_exc * fps) / quiet_horizon * 0.6)
    quiet_rot_spd = min(rot_stop * 0.35, (stat_rot_exc * fps) / quiet_horizon * 0.6)
    quiet_base_spd = min(base_stop * 0.35, (stat_base_exc * fps) / quiet_horizon * 0.6)

    def _step_is_quiet(t_idx: int) -> bool:
        return bool(
            step_grip_change[t_idx] <= quiet_grip_step
            and max_arm_spd[t_idx] <= quiet_arm_spd
            and max_rot_spd[t_idx] <= quiet_rot_spd
            and base_spd[t_idx] <= quiet_base_spd
        )

    def _refine_inactive_span(
        s_idx: int, e_idx: int, *, is_edge_span: bool
    ) -> list[tuple[bool, int, int]]:
        """Verify whole-span cumulative position, rotation, and gripper stillness, carving out slow drifts/ramps."""
        if not is_edge_span and (e_idx - s_idx) < stat_min_steps:
            return [(True, s_idx, e_idx)]
        if _span_is_truly_still(s_idx, e_idx):
            return [(False, s_idx, e_idx)]

        min_keep = 1 if is_edge_span else stat_min_steps
        pieces: list[tuple[bool, int, int]] = []
        cur = s_idx
        while cur < e_idx:
            if not _step_is_quiet(cur):
                pieces.append((True, cur, cur + 1))
                cur += 1
                continue
            max_quiet = cur
            while max_quiet < e_idx and _step_is_quiet(max_quiet):
                max_quiet += 1
            if _span_is_truly_still(cur, max_quiet):
                end_still = max_quiet
            else:
                lo_s, hi_s = cur, max_quiet
                while hi_s - lo_s > 1:
                    mid_s = (lo_s + hi_s) // 2
                    if _span_is_truly_still(cur, mid_s):
                        lo_s = mid_s
                    else:
                        hi_s = mid_s
                end_still = lo_s

            is_true_edge = (cur == 0) or (end_still == n - 1)
            needed = (
                1
                if (
                    is_edge_span
                    and is_true_edge
                    and (end_still - cur) >= max(1, round(0.2 * fps))
                )
                else max(min_keep, stat_min_steps)
            )
            if (end_still - cur) >= needed:
                pieces.append((False, cur, end_still))
                if end_still < e_idx and not _span_is_truly_still(cur, end_still + 1):
                    pieces.append((True, end_still, end_still + 1))
                    cur = end_still + 1
                else:
                    cur = end_still
            else:
                pieces.append((True, cur, cur + 1))
                cur += 1
        return pieces

    def _coalesce_spans(
        spans_in: list[tuple[bool, int, int]],
    ) -> list[tuple[bool, int, int]]:
        """Merge adjacent active spans unconditionally, and adjacent idle spans ONLY when combined span remains truly still."""
        out_sp: list[tuple[bool, int, int]] = []
        for p_act, ps_i, pe_i in spans_in:
            if pe_i <= ps_i:
                continue
            if out_sp and out_sp[-1][0] == p_act:
                prev_act, prev_s, _ = out_sp[-1]
                if p_act or _span_is_truly_still(prev_s, pe_i):
                    out_sp[-1] = (prev_act, prev_s, pe_i)
                    continue
            out_sp.append((p_act, ps_i, pe_i))
        return out_sp

    # Promote interior idle spans shorter than `stat_min_steps` AND enforce whole-span stillness guard (`EP40`, `EP126`, `EP1509` fix)
    raw_refined: list[tuple[bool, int, int]] = []
    for idx, (is_act, s, e) in enumerate(raw_spans):
        is_edge = idx == 0 or idx == len(raw_spans) - 1
        sub_pieces = (
            [(True, s, e)]
            if is_act
            else _refine_inactive_span(s, e, is_edge_span=is_edge)
        )
        raw_refined.extend(sub_pieces)
    normalized_spans = _coalesce_spans(raw_refined)

    # Re-absorb any short interior idle pockets `< stat_min_steps` and enforce strict final stillness invariant on every idle span
    promoted_spans: list[tuple[bool, int, int]] = []
    for idx, (is_act, s, e) in enumerate(normalized_spans):
        is_edge = idx == 0 or idx == len(normalized_spans) - 1
        if not is_act and (
            (not is_edge and (e - s) < stat_min_steps) or not _span_is_truly_still(s, e)
        ):
            is_act = True
        promoted_spans.append((is_act, s, e))
    normalized_spans = _coalesce_spans(promoted_spans)

    other_ranges: list[dict[str, Any]] = []
    atomic_segments: list[dict[str, Any]] = []

    def _split_active_span(s_frame: int, e_frame: int) -> list[tuple[int, int, str]]:
        """Split a continuous active span `[s_frame, e_frame]` on gripper transitions, reversals/retries, handoffs, and subtask cuts."""
        min_seg_steps = max(1, round(0.25 * fps))
        cuts: list[tuple[int, str]] = []
        half_w = max(1, round(0.25 * fps))
        slow_w = max(half_w * 2, round(1.0 * fps))

        # 1) Explicit subtask boundaries
        for f in sorted(subtask_cuts):
            if s_frame + min_seg_steps <= f <= e_frame - min_seg_steps:
                cuts.append((f, "subtask_boundary"))

        # 2) Gripper actuation onset / completion (fast & slow ramps) & bimanual active-arm switch (handoff)
        g_series = kin["grip"][s_frame : e_frame + 1]
        for local_t in range(min_seg_steps, (e_frame - s_frame) - min_seg_steps + 1):
            f = s_frame + local_t
            signed_before = g_series[local_t] - g_series[max(0, local_t - half_w)]
            signed_after = (
                g_series[min(len(g_series) - 1, local_t + half_w)] - g_series[local_t]
            )
            if bool(
                np.any(
                    (np.abs(signed_before) >= grip_event_thr * 0.5)
                    & (np.abs(signed_after) >= grip_event_thr * 0.5)
                    & ((signed_before * signed_after) < 0.0)
                )
            ):
                cuts.append((f, "direction_reversal"))
                continue
            before_g = float(np.abs(signed_before).max())
            after_g = float(np.abs(signed_after).max())
            slow_before_g = float(
                np.abs(g_series[local_t] - g_series[max(0, local_t - slow_w)]).max()
            )
            slow_after_g = float(
                np.abs(
                    g_series[min(len(g_series) - 1, local_t + slow_w)]
                    - g_series[local_t]
                ).max()
            )
            if (
                (before_g < grip_event_thr * 0.35 and after_g >= grip_event_thr)
                or (before_g >= grip_event_thr and after_g < grip_event_thr * 0.35)
                or (
                    slow_before_g <= stat_grip_exc * 1.5
                    and slow_after_g >= grip_event_thr
                )
                or (
                    slow_before_g >= grip_event_thr
                    and slow_after_g <= stat_grip_exc * 1.5
                )
            ):
                cuts.append((f, "gripper_transition"))
                continue

            # Bimanual dominant-arm switch
            if kin["arm_speed"].shape[1] == 2:
                pre_spd = kin["arm_speed"][max(s_frame, f - half_w) : f].mean(axis=0)
                post_spd = kin["arm_speed"][f : min(e_frame, f + half_w)].mean(axis=0)
                if (
                    pre_spd[0] > arm_start
                    and pre_spd[1] < arm_stop
                    and post_spd[1] > arm_start
                    and post_spd[0] < arm_stop
                ) or (
                    pre_spd[1] > arm_start
                    and pre_spd[0] < arm_stop
                    and post_spd[0] > arm_start
                    and post_spd[1] < arm_stop
                ):
                    cuts.append((f, "bimanual_handoff"))
                    continue

            # Direction reversal / failed-attempt retraction (`cos < rev_cos_thr` with significant motion on both sides)
            v1 = kin["d_vec"][max(s_frame, f - half_w) : f].sum(axis=0)
            v2 = kin["d_vec"][f : min(e_frame, f + half_w)].sum(axis=0)
            for arm_idx in range(v1.shape[0]):
                n1 = float(np.linalg.norm(v1[arm_idx]))
                n2 = float(np.linalg.norm(v2[arm_idx]))
                min_disp = arm_start * (half_w / fps) * 0.8
                if n1 >= min_disp and n2 >= min_disp:
                    cos_sim = float(np.dot(v1[arm_idx], v2[arm_idx]) / (n1 * n2))
                    if cos_sim <= rev_cos_thr:
                        # Also check gripper reversal (close-then-reopen failed attempt!)
                        cuts.append((f, "direction_reversal"))
                        break

        # Deduplicate cuts keeping minimum segment spacing `min_seg_steps` (`0.6s` between two routine `gripper_transition` cuts to prevent over-splitting slow ramps)
        priority = {
            "subtask_boundary": 0,
            "direction_reversal": 1,
            "bimanual_handoff": 2,
            "gripper_transition": 3,
        }
        grip_cut_spacing = max(min_seg_steps, round(0.6 * fps))
        chosen_cuts: list[tuple[int, str]] = []
        for f, reason in sorted(cuts, key=lambda x: (priority.get(x[1], 9), x[0])):
            if all(
                abs(f - cf)
                >= (
                    grip_cut_spacing
                    if (reason == "gripper_transition" and cr == "gripper_transition")
                    else min_seg_steps
                )
                for cf, cr in chosen_cuts
            ):
                chosen_cuts.append((f, reason))
        chosen_cuts.sort(key=lambda x: x[0])

        # Cap overly long single unsplit segments (`> 8s`) at local speed minima (`ljx` transition bottleneck rule)
        max_single_seg_steps = max(min_seg_steps * 2, round(8.0 * fps))
        final_points = [(s_frame, "span_start"), *chosen_cuts, (e_frame, "span_end")]
        refined: list[tuple[int, int, str]] = []
        for (a, r_a), (b, _r_b) in itertools.pairwise(final_points):
            cur = a
            cur_reason = r_a
            while b - cur > max_single_seg_steps:
                search_lo = cur + min_seg_steps * 2
                search_hi = min(b - min_seg_steps * 2, cur + max_single_seg_steps)
                if search_hi <= search_lo:
                    break
                local_min = search_lo + int(np.argmin(smooth_arm[search_lo:search_hi]))
                refined.append((cur, local_min, cur_reason))
                cur = local_min
                cur_reason = "velocity_bottleneck"
            refined.append((cur, b, cur_reason))
        return refined

    def _summarize_subsegment(
        s_frame: int, e_frame: int, cut_reason: str
    ) -> dict[str, Any]:
        return summarize_kinematic_span(
            kin,
            s_frame,
            e_frame,
            cut_reason,
            source_id=source_id,
            fps=fps,
            source_cfg=source_cfg,
        )

    # Build gap-free timeline (`[0, n-1]` inclusive frame endpoints / half-open step intervals `[s, e)`)
    for is_act, s, e in normalized_spans:
        if not is_act:
            other_ranges.append(
                {
                    "start_frame": s,
                    "end_frame": e,
                    "duration_s": round(float(timestamps[e] - timestamps[s]), 4),
                    "kind": "stationary_idle",
                }
            )
        else:
            for sub_s, sub_e, reason in _split_active_span(s, e):
                atomic_segments.append(_summarize_subsegment(sub_s, sub_e, reason))

    # Apply `ljx` micro-motion merge rules:
    # 1) Merge jaw close + immediate `<= 0.35s` micro-lift verification (`z_delta > 0`, `gripper_action == "hold"`, no reversal!)
    # 2) Merge jaw open + immediate `<= 0.35s` fingertip clearance (`gripper_action == "hold"`, no reversal!)
    # 3) NEVER merge across `direction_reversal` or failed-grasp close->immediate reopen!
    merged_segments: list[dict[str, Any]] = []
    idx = 0
    while idx < len(atomic_segments):
        cur = atomic_segments[idx]
        if idx + 1 < len(atomic_segments):
            nxt = atomic_segments[idx + 1]
            contiguous = nxt["start_frame"] == cur["action_end_frame"]
            nxt_steps = nxt["action_end_frame"] - nxt["start_frame"]
            is_reversal = nxt["cut_reason"] == "direction_reversal"
            is_close_lift_verify = (
                contiguous
                and not is_reversal
                and cur["gripper_action"] == "close"
                and nxt["gripper_action"] == "hold"
                and nxt_steps <= lift_merge_steps
                and nxt["z_delta"] is not None
                and max(nxt["z_delta"]) >= 0.0
            )
            is_open_clearance = (
                contiguous
                and not is_reversal
                and cur["gripper_action"] == "open"
                and nxt["gripper_action"] == "hold"
                and nxt_steps <= lift_merge_steps
            )
            if is_close_lift_verify or is_open_clearance:
                combined = _summarize_subsegment(
                    cur["start_frame"],
                    nxt["action_end_frame"],
                    cur["cut_reason"],
                )
                combined["phase"] = "physical_interaction"
                combined["merged_micro_motion"] = (
                    "close_plus_lift_verify"
                    if is_close_lift_verify
                    else "open_plus_clearance"
                )
                merged_segments.append(combined)
                idx += 2
                continue
        merged_segments.append(cur)
        idx += 1

    return compile_episode_segments(
        source_id,
        states,
        timestamps,
        merged_segments,
        other_ranges,
        fps=fps,
        source_cfg=source_cfg,
        timing_cfg=timing_cfg,
        subtask_boundary_frames=subtask_cuts,
        adaptive_middle_frames=False,
        kin=kin,
    )


def sample_stationary_hold_segments(
    episode_record: dict[str, Any],
    segments: list[dict[str, Any]],
    *,
    hold_ratio: float = 0.05,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Stratify intentional hold/wait windows (`bimanual_partner_hold`, `post_release_settle_wait`, `terminal_completion_hold`) for SFT mixing.

    Explicitly excludes pre-start dead recording slack (`start_frame == 0`) so models learn purposeful stillness without dead-start noise.
    """
    if hold_ratio <= 0.0 or not segments:
        return []
    candidates: list[dict[str, Any]] = []
    release_ends = {
        int(s["action_end_frame"])
        for s in segments
        if s.get("gripper_action") in ("open", "transient_adjust")
    }
    last_act_end = max(int(s["action_end_frame"]) for s in segments)

    for seg in segments:
        if seg.get("stationary_partner_present"):
            candidates.append(
                {
                    "source": episode_record.get("source"),
                    "episode_id": episode_record.get("episode_id"),
                    "group": episode_record.get("group"),
                    "task": episode_record.get("task"),
                    "hold_kind": "bimanual_stationary_partner_hold",
                    "start_frame": int(seg["start_frame"]),
                    "end_frame": int(seg["action_end_frame"]),
                    "active_dominant_arm": seg.get("dominant_arm"),
                }
            )

    for r in episode_record.get("other_ranges") or ():
        if r.get("kind") != "stationary_idle":
            continue
        rs = int(r["start_frame"])
        re_f = int(r["end_frame"])
        if rs == 0 or re_f <= rs:
            continue  # Never sample pre-episode dead recording slack
        if rs in release_ends:
            hold_kind = "post_release_settle_wait"
        elif rs >= last_act_end:
            hold_kind = "terminal_completion_hold"
        else:
            hold_kind = "inter_step_coordination_wait"
        candidates.append(
            {
                "source": episode_record.get("source"),
                "episode_id": episode_record.get("episode_id"),
                "group": episode_record.get("group"),
                "task": episode_record.get("task"),
                "hold_kind": hold_kind,
                "start_frame": rs,
                "end_frame": re_f,
                "duration_s": r.get("duration_s"),
            }
        )

    if not candidates:
        return []
    target_k = min(len(candidates), max(1, math.ceil(len(segments) * hold_ratio)))
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cand in candidates:
        by_kind[str(cand["hold_kind"])].append(cand)
    strata_order = (
        "bimanual_stationary_partner_hold",
        "post_release_settle_wait",
        "inter_step_coordination_wait",
        "terminal_completion_hold",
    )
    ordered_kinds = [k for k in strata_order if k in by_kind] + [
        k for k in sorted(by_kind) if k not in strata_order
    ]
    sorted_strata = [
        sorted(
            by_kind[k],
            key=lambda c: sha256_hex(
                canonical_json([seed, c.get("group"), c["hold_kind"], c["start_frame"]])
            ),
        )
        for k in ordered_kinds
    ]
    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < target_k:
        progressed = False
        for bucket in sorted_strata:
            if round_idx < len(bucket):
                selected.append(bucket[round_idx])
                progressed = True
                if len(selected) >= target_k:
                    break
        if not progressed:
            break
        round_idx += 1
    return selected


def build_episode_output_rows(
    ep_record: dict[str, Any],
    seg_res: dict[str, Any],
    *,
    hold_ratio: float = 0.05,
    causal_task_fn: Any = None,
    lance_locator_fn: Any = None,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Emit standardized `(ep_record, windows, segments, frames, holds)` rows from compiled episode segments."""
    source_id = str(ep_record["source"])
    ep_id = ep_record["episode_id"]
    group_id = str(ep_record["group"])
    fps = float(ep_record["fps"])
    tbl_name = ep_record.get("table")
    videos_meta = ep_record.get("videos") or {}
    images_by_step = ep_record.get("images_by_step")

    updated_ep = {
        **ep_record,
        "other_ranges": seg_res["other_ranges"],
        "stats": seg_res["stats"],
    }
    updated_ep.pop("states", None)
    updated_ep.pop("timestamps", None)
    updated_ep.pop("subtask_boundary_frames", None)

    holds_rows: list[dict[str, Any]] = []
    for h_item in sample_stationary_hold_segments(
        updated_ep, seg_res["segments"], hold_ratio=hold_ratio
    ):
        if causal_task_fn is not None:
            h_cur_t, _ = causal_task_fn(int(h_item["start_frame"]))
            holds_rows.append(
                {
                    **h_item,
                    **({"table": tbl_name} if tbl_name is not None else {}),
                    "task": h_cur_t,
                }
            )
        else:
            holds_rows.append(h_item)

    windows_rows: list[dict[str, Any]] = []
    for w in seg_res["windows"]:
        w_base: dict[str, Any] = {
            "source": source_id,
            **({"table": tbl_name} if tbl_name is not None else {}),
            "episode_id": ep_id,
            "group": group_id,
        }
        if causal_task_fn is not None:
            w_cur_t, w_prior_t = causal_task_fn(int(w["end_frame"]))
            w_base["task"] = w_cur_t
            w_base["causal_tasks_in_window"] = w_prior_t
        else:
            w_base["task"] = ep_record["task"]
        windows_rows.append({**w_base, "fps": fps, **w})

    segments_rows: list[dict[str, Any]] = []
    frames_rows: list[dict[str, Any]] = []
    for seg in seg_res["segments"]:
        s_base: dict[str, Any] = {
            "source": source_id,
            **({"table": tbl_name} if tbl_name is not None else {}),
            "episode_id": ep_id,
            "group": group_id,
        }
        if causal_task_fn is not None:
            seg_cur_t, seg_prior_t = causal_task_fn(int(seg["start_frame"]))
            s_base["task"] = seg_cur_t
            s_base["causal_prior_tasks"] = seg_prior_t
        else:
            s_base["task"] = ep_record["task"]
        segments_rows.append({**s_base, "fps": fps, **seg})

        f_row: dict[str, Any] = {
            "source": source_id,
            **({"table": tbl_name} if tbl_name is not None else {}),
            "episode_id": ep_id,
            "group": group_id,
            "action_index": seg["action_index"],
            "frame": seg["start_frame"],
            "end_frame": seg["action_end_frame"],
            "confirmed_frame": seg["confirmed_frame"],
            "settle_check_until_frame": seg["settle_check_until_frame"],
            "fps": fps,
            "process_frames": seg["process_frames"],
            "pre_state_lookback_frames": seg.get("pre_state_lookback_frames", []),
            "causal_lookback_frames": seg["causal_lookback_frames"],
            "risk_tier": seg["risk_tier"],
            "media_status": "pending",
            "split": ep_record.get("split", "review"),
        }
        if lance_locator_fn is not None:
            f_row["lance_locators"] = {
                str(f): lance_locator_fn(f)
                for f in sorted(
                    {
                        *seg["process_frames"],
                        *seg["causal_lookback_frames"],
                        seg["confirmed_frame"],
                    }
                )
            }
        elif images_by_step is not None:
            f_row["images_by_step"] = images_by_step
        else:
            f_row["videos"] = {
                v: {
                    "path": vinfo["path"],
                    "pts_seconds": [
                        round(float(vinfo["from_timestamp"]) + f / fps, 6)
                        for f in seg["process_frames"]
                    ],
                }
                for v, vinfo in videos_meta.items()
            }
        frames_rows.append(f_row)

    return updated_ep, windows_rows, segments_rows, frames_rows, holds_rows
