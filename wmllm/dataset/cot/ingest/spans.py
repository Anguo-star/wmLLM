"""Path geometry, trajectory knots, stationary intervals and overmerge checks."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from wmllm.dataset.cot.ingest.kinematics import extract_prominent_gripper_pivots


def _exceeds_euclidean_diameter(pts: np.ndarray, threshold: float) -> bool:
    """Exact check for `max_{i,j} ||pts[i] - pts[j]||_2 > threshold` using fast `O(M)` bounds and shifted blockwise all-pairs verification."""
    if len(pts) < 2:
        return False
    bbox_diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    if bbox_diag <= threshold:
        return False
    shifted = pts - pts[0:1]
    thr_sq = threshold * threshold
    d0 = np.sum(shifted * shifted, axis=-1)
    if float(d0.max()) > thr_sq:
        return True
    far_idx = int(np.argmax(d0))
    d1 = np.sum((shifted - shifted[far_idx : far_idx + 1]) ** 2, axis=-1)
    if float(d1.max()) > thr_sq:
        return True
    keep = np.ones(len(shifted), dtype=bool)
    keep[1:] = np.any(shifted[1:] != shifted[:-1], axis=1)
    u = shifted[keep]
    u_norm_sq = np.sum(u * u, axis=-1)
    for start in range(0, len(u), 256):
        blk = u[start : start + 256]
        tail = u[start:]
        dist_sq = (
            u_norm_sq[start : start + 256, None]
            + u_norm_sq[None, start:]
            - 2.0 * (blk @ tail.T)
        )
        if float(dist_sq.max()) > thr_sq + 1e-12:
            return True
    return False


def _exceeds_quat_geodesic_diameter(quats: np.ndarray, threshold_rad: float) -> bool:
    """Exact check for `max_{i,j} 2 * arccos(|q_i · q_j|) > threshold_rad` over antipodal unit quaternions."""
    if len(quats) < 2:
        return False
    clamped_thr = min(math.pi, max(0.0, float(threshold_rad)))
    cos_half_thr = math.cos(0.5 * clamped_thr)
    dots0 = np.clip(np.abs(quats @ quats[0]), 0.0, 1.0)
    min_dot0 = float(dots0.min())
    if min_dot0 < cos_half_thr - 1e-12:
        return True
    max_ang0 = 2.0 * math.acos(min_dot0)
    if 2.0 * max_ang0 <= clamped_thr:
        return False
    far_idx = int(np.argmin(dots0))
    dots1 = np.clip(np.abs(quats @ quats[far_idx]), 0.0, 1.0)
    if float(dots1.min()) < cos_half_thr - 1e-12:
        return True
    keep = np.ones(len(quats), dtype=bool)
    keep[1:] = np.any(quats[1:] != quats[:-1], axis=1)
    u = quats[keep]
    for start in range(0, len(u), 256):
        blk = u[start : start + 256]
        tail = u[start:]
        if float(np.abs(blk @ tail.T).min()) < cos_half_thr - 1e-12:
            return True
    return False


def _rdp_time_chord_knots(
    points: np.ndarray,
    *,
    tol: float,
    max_interior: int,
    min_spacing: int,
) -> list[int]:
    """Select up to `max_interior` turning-point local indices by iterative max time-parameterized chord error."""
    m = len(points)
    if m < 2 * min_spacing + 1 or max_interior < 1:
        return []
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    anchors = [0, m - 1]
    chosen: list[int] = []
    for _ in range(max_interior):
        best_idx = -1
        best_err = tol
        for a, b in itertools.pairwise(anchors):
            if b - a < 2 * min_spacing:
                continue
            lo = a + min_spacing
            hi = b - min_spacing
            frac = (np.arange(lo, hi + 1, dtype=np.float64) - a) / float(b - a)
            interp = pts[a][None, :] + frac[:, None] * (pts[b] - pts[a])[None, :]
            errs = np.linalg.norm(pts[lo : hi + 1] - interp, axis=-1)
            local_arg = int(np.argmax(errs))
            cand_err = float(errs[local_arg])
            if cand_err > best_err:
                best_err = cand_err
                best_idx = lo + local_arg
        if best_idx < 0:
            break
        chosen.append(best_idx)
        anchors = sorted([*anchors, best_idx])
    return sorted(chosen)


def compute_span_trajectory_knots(
    kin: dict[str, Any],
    s_frame: int,
    e_frame: int,
    *,
    source_id: str,
    source_cfg: dict[str, Any],
    fps: float = 30.0,
    max_legs: int = 4,
) -> dict[str, Any]:
    """Summarize `[s_frame, e_frame]` per arm into piecewise-linear turning-point legs without inventing fake cartesian mm."""
    if e_frame <= s_frame:
        return {}
    thresholds = source_cfg.get("thresholds") or {}
    grip_thr = float(thresholds.get("gripper_event_delta", 0.08))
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
    exact_fk = bool(kin.get("pos_mm_is_exact_fk")) and kin.get("pos_mm") is not None
    unit = str(
        kin.get("position_unit") or ("cartesian_mm" if exact_fk else "joint_rad")
    )
    min_spacing = max(2, round(0.20 * fps))
    max_interior = max(0, int(max_legs) - 1)

    out_arms: dict[str, Any] = {}
    for arm_idx, arm_name in enumerate(kin["arm_names"]):
        arm_path = float(kin["arm_step"][s_frame:e_frame, arm_idx].sum())
        pos_sub = kin["excursion_pos"][s_frame : e_frame + 1, arm_idx, :]
        arm_exc = float(np.linalg.norm(pos_sub - pos_sub[0:1], axis=-1).max())
        g_sub = kin["grip"][s_frame : e_frame + 1, arm_idx]
        g_exc = float(g_sub.max() - g_sub.min())
        is_active = (
            (arm_exc > stat_arm_exc * 1.5)
            or (g_exc > stat_grip_exc * 1.5)
            or (arm_path > 1e-4 and e_frame - s_frame <= 3)
        )
        if not is_active:
            out_arms[arm_name] = {"active": False, "unit": unit, "legs": []}
            continue

        if exact_fk and kin.get("pos_mm") is not None:
            curve = kin["pos_mm"][s_frame : e_frame + 1, arm_idx, :]
            spatial_tol = 18.0
        elif kin.get("joints") is not None:
            curve = kin["joints"][s_frame : e_frame + 1, arm_idx, :]
            spatial_tol = 0.08
        else:
            curve = pos_sub
            spatial_tol = max(stat_arm_exc * 3.0, 0.015)

        spatial_knots = _rdp_time_chord_knots(
            curve, tol=spatial_tol, max_interior=max_interior, min_spacing=min_spacing
        )
        grip_prom = max(grip_thr * 0.45, stat_grip_exc * 1.5)
        grip_pivots = [
            p
            for p in extract_prominent_gripper_pivots(g_sub, grip_prom)
            if 0 < p < (e_frame - s_frame)
        ]
        grip_min_spacing = max(2, round(0.15 * fps))
        grip_knots = _rdp_time_chord_knots(
            g_sub,
            tol=grip_prom,
            max_interior=max(2, min(4, len(grip_pivots))),
            min_spacing=grip_min_spacing,
        )
        eff_max_interior = max(max_interior, min(4, len(grip_pivots)))
        merged_local: list[int] = []
        for cand in grip_pivots:
            if all(abs(cand - prev) >= grip_min_spacing for prev in merged_local):
                merged_local.append(cand)
            if len(merged_local) >= eff_max_interior:
                break
        for cand in [*grip_knots, *spatial_knots]:
            if len(merged_local) >= eff_max_interior:
                break
            if all(abs(cand - prev) >= min_spacing for prev in merged_local):
                merged_local.append(cand)
        waypoints = [s_frame, *(s_frame + k for k in sorted(merged_local)), e_frame]
        legs: list[dict[str, Any]] = []
        for a_f, b_f in itertools.pairwise(waypoints):
            dg = float(kin["grip"][b_f, arm_idx] - kin["grip"][a_f, arm_idx])
            g_trend = (
                "open"
                if dg >= grip_thr * 0.45
                else "close"
                if dg <= -grip_thr * 0.45
                else "hold"
            )
            leg_obj: dict[str, Any] = {
                "from_frame": int(a_f),
                "to_frame": int(b_f),
                "dgrip": round(dg, 4),
                "grip_trend": g_trend,
            }
            if exact_fk and kin.get("pos_mm") is not None:
                dxyz = kin["pos_mm"][b_f, arm_idx] - kin["pos_mm"][a_f, arm_idx]
                leg_obj["dxyz_mm"] = [round(float(c), 1) for c in dxyz]
            elif kin.get("joints") is not None:
                dq = kin["joints"][b_f, arm_idx] - kin["joints"][a_f, arm_idx]
                leg_obj["djoint_rad"] = [round(float(c), 4) for c in dq]
            legs.append(leg_obj)
        out_arms[arm_name] = {"active": True, "unit": unit, "legs": legs}
    return out_arms


def check_span_overmerge(
    kin: dict[str, Any],
    s_frame: int,
    e_frame: int,
    *,
    fps: float,
    source_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Per-arm kinematic guard detecting swallowed pick-transport-release or multi-leg gripper retry cycles inside one span."""
    span_steps = e_frame - s_frame
    min_split_steps = max(2, round(0.30 * fps))
    if span_steps < max(6, 2 * min_split_steps):
        return []
    thresholds = source_cfg.get("thresholds") or {}
    grip_thr = float(thresholds.get("gripper_event_delta", 0.08))
    arm_start = float(thresholds.get("arm_start_speed", 0.025))
    exact_fk = bool(kin.get("pos_mm_is_exact_fk")) and kin.get("pos_mm") is not None

    smooth_w = max(1, round(0.10 * fps))
    prom_thr = grip_thr * 0.65
    min_transport_steps = max(2, round(0.20 * fps))
    flags: list[dict[str, Any]] = []

    for arm_idx, arm_name in enumerate(kin["arm_names"]):
        g_raw = kin["grip"][s_frame : e_frame + 1, arm_idx]
        if float(g_raw.max() - g_raw.min()) < prom_thr:
            continue
        if smooth_w > 1 and len(g_raw) > smooth_w * 2:
            kernel = np.ones(smooth_w, dtype=np.float64) / float(smooth_w)
            g_pad = np.pad(
                g_raw, (smooth_w // 2, smooth_w - 1 - smooth_w // 2), mode="edge"
            )
            g = np.convolve(g_pad, kernel, mode="valid")[: len(g_raw)]
            if float(g.max() - g.min()) < prom_thr:
                g = g_raw
        else:
            g = g_raw

        pivots = extract_prominent_gripper_pivots(g, prom_thr)
        events: list[tuple[str, int, int, int]] = []
        for p_a, p_b in itertools.pairwise(pivots):
            if p_b <= p_a:
                continue
            dg_leg = float(g[p_b] - g[p_a])
            if abs(dg_leg) < prom_thr:
                continue
            ev_kind = "open" if dg_leg > 0 else "close"
            lo_v = min(float(g[p_a]), float(g[p_b]))
            hi_v = max(float(g[p_a]), float(g[p_b]))
            tol_v = max(1e-6, 0.15 * (hi_v - lo_v))
            seg_g = g[p_a : p_b + 1]
            if ev_kind == "close":
                near_hi = np.flatnonzero(seg_g >= hi_v - tol_v)
                near_lo = np.flatnonzero(seg_g <= lo_v + tol_v)
                onset_t = p_a + (int(near_hi[-1]) if len(near_hi) else 0)
                settle_t = p_a + (int(near_lo[0]) if len(near_lo) else (p_b - p_a))
            else:
                near_lo = np.flatnonzero(seg_g <= lo_v + tol_v)
                near_hi = np.flatnonzero(seg_g >= hi_v - tol_v)
                onset_t = p_a + (int(near_lo[-1]) if len(near_lo) else 0)
                settle_t = p_a + (int(near_hi[0]) if len(near_hi) else (p_b - p_a))
            settle_t = max(onset_t, settle_t)
            events.append((ev_kind, onset_t, settle_t, p_b))

        # Long probing motions can precede a new opening without any jaw
        # reversal. Keep the late, independent opening separate from the probe.
        if exact_fk and events and events[0][0] == "open":
            onset = events[0][1]
            if onset >= 5 * fps and span_steps - onset >= min_split_steps:
                path = kin["pos_mm"][s_frame:s_frame + onset, arm_idx]
                travel = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
                z_turns = extract_prominent_gripper_pivots(path[:, 2], 15.0)
                if len(z_turns) >= 4 and travel > 2 * max(50.0, np.linalg.norm(path[-1] - path[0])):
                    # A fast descent followed by a pause is the approach.
                    # The next guard pass can separate the subsequent opening.
                    speed = kin["arm_speed"][s_frame:s_frame + onset, arm_idx]
                    peak = int(np.argmax(speed[:max(1, round(fps))]))
                    pauses = np.flatnonzero(speed[peak:round(2 * fps)] < 0.2 * speed[peak])
                    pause = peak + int(pauses[0]) if len(pauses) else 0
                    approach = (min_split_steps <= pause <= onset - 5 * fps
                                and path[0, 2] - path[pause, 2] >= 60)
                    flags.append({
                        "arm": arm_name,
                        "kind": "approach_then_probe" if approach else "probe_then_open",
                        "split_frame": s_frame + (pause if approach else onset),
                    })

        if len(events) >= 3:
            for idx_e in range(len(events) - 2):
                k0, _, _e0, _p0 = events[idx_e]
                k1, o1, e1, p1 = events[idx_e + 1]
                k2, o2, _e2, _p2 = events[idx_e + 2]
                if (k0, k1, k2) in (
                    ("close", "open", "close"),
                    ("open", "close", "open"),
                ):
                    raw_split = (e1 + o2) // 2 if o2 > e1 else p1
                    if not (
                        min_split_steps <= raw_split <= span_steps - min_split_steps
                    ):
                        raw_split = o1 if o1 >= min_split_steps else p1
                    cand_split = min(
                        e_frame - min_split_steps,
                        max(s_frame + min_split_steps, s_frame + raw_split),
                    )
                    flags.append(
                        {
                            "arm": arm_name,
                            "kind": (
                                "retry_close_open_close_swallowed"
                                if k0 == "close"
                                else "retry_open_close_open_swallowed"
                            ),
                            "split_frame": int(cand_split),
                        }
                    )
                    break

        for idx_e in range(len(events) - 1):
            k0, _, e0, _ = events[idx_e]
            k1, o1, _, _ = events[idx_e + 1]
            if k0 == "close" and k1 == "open" and (o1 - e0) >= min_transport_steps:
                if exact_fk and kin.get("pos_mm") is not None:
                    p_seg = kin["pos_mm"][s_frame + e0 : s_frame + o1 + 1, arm_idx, :]
                    disp_mm = float(np.linalg.norm(p_seg - p_seg[0:1], axis=-1).max())
                    moved_enough = disp_mm >= 55.0
                else:
                    path_val = float(
                        kin["arm_step"][s_frame + e0 : s_frame + o1, arm_idx].sum()
                    )
                    moved_enough = path_val >= arm_start * 0.65
                if moved_enough:
                    spd_slice = kin["arm_speed"][s_frame + e0 : s_frame + o1, arm_idx]
                    rel_min = (
                        int(np.argmin(spd_slice))
                        if len(spd_slice) > 0
                        else (o1 - e0) // 2
                    )
                    cand_split = (
                        s_frame + o1
                        if (s_frame + o1 <= e_frame - min_split_steps)
                        else (s_frame + e0 + rel_min)
                    )
                    cand_split = min(
                        e_frame - min_split_steps,
                        max(s_frame + min_split_steps, cand_split),
                    )
                    flags.append(
                        {
                            "arm": arm_name,
                            "kind": "pick_transport_release_swallowed",
                            "split_frame": int(cand_split),
                        }
                    )
                    break
    return flags


def _summarize_kinematic_span(
    kin: dict[str, Any],
    s_frame: int,
    e_frame: int,
    cut_reason: str,
    *,
    source_id: str,
    fps: float,
    source_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute per-span physical measurements, honest cartesian/joint endpoints, trajectory knots, and over-merge flags."""
    thresholds = source_cfg.get("thresholds") or {}
    arm_stop = float(thresholds.get("arm_stop_speed", 0.012))
    grip_event_thr = float(thresholds.get("gripper_event_delta", 0.08))
    stat_arm_exc = float(
        thresholds.get(
            "stationary_arm_excursion",
            5.0 if source_id == "fineart" else 0.005,
        )
    )
    g_slice = kin["grip"][s_frame : e_frame + 1]
    g0 = g_slice[0]
    g1 = g_slice[-1]
    dg = g1 - g0
    g_range = g_slice.max(axis=0) - g_slice.min(axis=0)
    max_abs_dg = float(np.max(np.abs(dg)))
    max_g_range = float(np.max(g_range))
    dom_grip_arm = int(np.argmax(np.maximum(np.abs(dg), g_range)))
    grip_dir = (
        "open"
        if dg[dom_grip_arm] >= grip_event_thr * 0.6
        else "close"
        if dg[dom_grip_arm] <= -grip_event_thr * 0.6
        else "transient_adjust"
        if max_g_range >= grip_event_thr * 0.6
        else "hold"
    )
    height = kin["z_proxy"]
    z_delta = None if height is None else height[e_frame] - height[s_frame]
    exact_fk = (
        bool(kin.get("pos_mm_is_exact_fk"))
        and kin.get("pos_mm") is not None
        and kin.get("z_mm") is not None
    )
    if exact_fk:
        z_slice_mm = kin["z_mm"][s_frame : e_frame + 1]
        z_delta_mm: list[float] | None = [
            round(float(x), 2) for x in (z_slice_mm[-1] - z_slice_mm[0])
        ]
        z_cum_max = np.maximum.accumulate(z_slice_mm, axis=0)
        z_cum_min = np.minimum.accumulate(z_slice_mm, axis=0)
        z_max_drop_mm: list[float] | None = [
            round(float(x), 2) for x in (z_cum_max - z_slice_mm).max(axis=0)
        ]
        z_max_rise_mm: list[float] | None = [
            round(float(x), 2) for x in (z_slice_mm - z_cum_min).max(axis=0)
        ]
        eef_start_mm: list[list[float]] | None = [
            [round(float(c), 2) for c in row] for row in kin["pos_mm"][s_frame]
        ]
        eef_end_mm: list[list[float]] | None = [
            [round(float(c), 2) for c in row] for row in kin["pos_mm"][e_frame]
        ]
    else:
        z_delta_mm = None
        z_max_drop_mm = None
        z_max_rise_mm = None
        eef_start_mm = None
        eef_end_mm = None

    arm_path = kin["arm_step"][s_frame:e_frame].sum(axis=0)
    pos_sub = kin["excursion_pos"][s_frame : e_frame + 1]
    arm_excursion = np.linalg.norm(pos_sub - pos_sub[0:1], axis=-1).max(axis=0)
    base_path = float(kin["base_step"][s_frame:e_frame].sum())
    is_bimanual = bool(
        len(arm_path) == 2
        and np.all(
            arm_path >= arm_stop * max(1.0 / fps, (e_frame - s_frame) / fps) * 1.2
        )
    )
    has_stationary_partner_hold = bool(
        len(arm_path) == 2
        and not is_bimanual
        and np.any(arm_excursion <= stat_arm_exc * 2.5)
        and np.any(arm_excursion > stat_arm_exc * 2.5)
    )
    is_interaction = (
        grip_dir in ("open", "close", "transient_adjust")
        or cut_reason in ("bimanual_handoff",)
        or max_abs_dg >= grip_event_thr * 0.6
        or max_g_range >= grip_event_thr * 0.6
    )
    phase = "physical_interaction" if is_interaction else "goal_directed_transition"
    dom_idx = int(np.argmax(arm_path + np.maximum(np.abs(dg), g_range)))
    summary_obj: dict[str, Any] = {
        "start_frame": int(s_frame),
        "action_end_frame": int(e_frame),
        "cut_reason": cut_reason,
        "phase": phase,
        "gripper_action": grip_dir,
        "dominant_arm": kin["arm_names"][dom_idx],
        "bimanual_active": is_bimanual,
        "stationary_partner_present": has_stationary_partner_hold,
        "exact_cartesian_mm": exact_fk,
        "position_unit": str(
            kin.get("position_unit") or ("cartesian_mm" if exact_fk else "joint_rad")
        ),
        "arm_path": [round(float(x), 5) for x in arm_path],
        "base_path": round(base_path, 5),
        "grip_start": [round(float(x), 4) for x in g0],
        "grip_end": [round(float(x), 4) for x in g1],
        "grip_delta": [round(float(x), 4) for x in dg],
        "grip_range": [round(float(x), 4) for x in g_range],
        "grip_min": [round(float(x), 4) for x in g_slice.min(axis=0)],
        "grip_max": [round(float(x), 4) for x in g_slice.max(axis=0)],
        "eef_start_mm": eef_start_mm,
        "eef_end_mm": eef_end_mm,
        "z_delta": None if z_delta is None else [round(float(x), 5) for x in z_delta],
        "z_delta_unit": "unavailable" if z_delta is None else ("cartesian_m" if exact_fk else "joint_proxy_scaled"),
        "z_delta_is_proxy": z_delta is not None and not exact_fk,
        "z_delta_mm": z_delta_mm,
        "z_max_rise_mm": z_max_rise_mm,
        "z_max_drop_mm": z_max_drop_mm,
        "trajectory_knots": compute_span_trajectory_knots(
            kin,
            s_frame,
            e_frame,
            source_id=source_id,
            source_cfg=source_cfg,
            fps=fps,
        ),
        "overmerge_flags": check_span_overmerge(
            kin,
            s_frame,
            e_frame,
            fps=fps,
            source_cfg=source_cfg,
        ),
    }
    if not exact_fk and kin.get("joints") is not None:
        summary_obj["joint_delta_rad"] = [
            [round(float(c), 4) for c in row]
            for row in (kin["joints"][e_frame] - kin["joints"][s_frame])
        ]
    if source_cfg.get("has_mobile_base") and kin.get("base_pos") is not None:
        b_dxy = kin["base_pos"][e_frame, :2] - kin["base_pos"][s_frame, :2]
        yaw = kin["base_yaw_rad"]
        dyaw = yaw[e_frame] - yaw[s_frame]
        summary_obj["base_xy_m"] = [round(float(v), 5) for v in kin["base_pos"][s_frame, :2]]
        summary_obj["base_yaw_rad"] = round(float(yaw[s_frame]), 5)
        summary_obj["base_path_m"] = round(float(np.linalg.norm(
            np.diff(kin["base_pos"][s_frame:e_frame+1, :2], axis=0), axis=1).sum()), 5)
        summary_obj["base_delta_xy_yaw"] = [
            round(float(b_dxy[0]), 4),
            round(float(b_dxy[1]), 4),
            round(float(dyaw), 4),
        ]
    return summary_obj


summarize_kinematic_span = _summarize_kinematic_span


def rolling_path_sum(step_values: np.ndarray, win_steps: int) -> np.ndarray:
    """Cumulative path length over a sliding window so out-and-back motions are never mistaken for stillness."""
    m = len(step_values)
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    w = max(1, min(win_steps, m))
    csum = np.concatenate([[0.0], np.cumsum(step_values, dtype=np.float64)])
    idx = np.arange(m)
    lo = np.maximum(0, idx - w // 2)
    hi = np.minimum(m, lo + w)
    lo = np.maximum(0, hi - w)
    return (csum[hi] - csum[lo]) / np.maximum(1, hi - lo)


def span_is_stationary(kin, a_idx, b_idx, *, stat_grip_exc, stat_arm_exc, stat_base_exc, stat_rot_exc):
    """Check whole-span diameters including rotation, even if the endpoints coincide."""
    pos_arr = kin["excursion_pos"]
    grip_arr = kin["grip"]
    base_arr = kin["base_pos"]
    base_quats = kin.get("base_quats")
    rot_quats = kin.get("rot_quats")
    rot_angles = kin.get("rot_angles")

    if b_idx <= a_idx:
        return True
    g_sl = grip_arr[a_idx : b_idx + 1]
    if float((g_sl.max(axis=0) - g_sl.min(axis=0)).max()) > stat_grip_exc:
        return False
    p_sl = pos_arr[a_idx : b_idx + 1]
    for arm_k in range(p_sl.shape[1]):
        if _exceeds_euclidean_diameter(p_sl[:, arm_k, :], stat_arm_exc):
            return False
    b_sl = base_arr[a_idx : b_idx + 1]
    if _exceeds_euclidean_diameter(b_sl, stat_base_exc):
        return False
    if base_quats is not None and _exceeds_quat_geodesic_diameter(
        base_quats[a_idx : b_idx + 1], stat_base_exc / 0.25
    ):
        return False
    if rot_angles is not None:
        ra_sl = rot_angles[a_idx : b_idx + 1]
        for arm_k in range(ra_sl.shape[1]):
            if _exceeds_euclidean_diameter(ra_sl[:, arm_k, :], stat_rot_exc):
                return False
    elif rot_quats is not None:
        rq_sl = rot_quats[a_idx : b_idx + 1]
        for arm_k in range(rq_sl.shape[1]):
            if _exceeds_quat_geodesic_diameter(rq_sl[:, arm_k, :], stat_rot_exc):
                return False
    return True


def protected_knots(rows, turns, tolerances):
    """Protect directional changes first. Subdivision can add but never remove them."""
    if not rows or len(turns) != len(tolerances) or min(*turns, *tolerances) <= 0:
        raise ValueError("Invalid trajectory tolerances")
    if any(len(row) != len(turns) or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError("Invalid measured axes")
    keep = {0, len(rows) - 1}
    for values, threshold in zip(zip(*rows), turns):
        low = high = direction = 0
        for i, value in enumerate(values):
            if value < values[low]:
                low = i
            if value > values[high]:
                high = i
            if direction >= 0 and values[high] - value >= threshold:
                keep.add(high)
                direction, low = -1, i
            elif direction <= 0 and value - values[low] >= threshold:
                keep.add(low)
                direction, high = 1, i
        if direction:
            keep.add(high if direction > 0 else low)

    stack = list(itertools.pairwise(sorted(keep)))
    while stack:
        a, b = stack.pop()
        worst, pivot = 1, None
        for axis, tolerance in enumerate(tolerances):
            start = rows[a][axis]
            slope = (rows[b][axis] - start) / (b - a)
            for i in range(a + 1, b):
                error = abs(rows[i][axis] - start - slope * (i - a)) / tolerance
                if error > worst:
                    worst, pivot = error, i
        if pivot is not None:
            keep.add(pivot)
            stack.extend(((a, pivot), (pivot, b)))
    return sorted(keep)


def _summarize_axis_group(
    rows, first, cfg, *, base=False, joint=False, calibrated=False
):
    # The final channel is yaw for a mobile base, otherwise the native jaw signal.
    dim = len(rows[0]) - 1

    def limits(kind):
        return [cfg[kind + ("_joint_rad" if joint else "_mm")]] * dim + [
            cfg[kind + ("_yaw_rad" if base else "_grip")]
        ]

    origin = rows[0]
    peak = max(math.dist(origin[:-1], r[:-1]) for r in rows)
    aux = [r[-1] for r in rows]
    still = (
        peak < (cfg["turn_joint_rad"] if joint else cfg["stationary_mm"])
        and max(aux) - min(aux) < cfg["turn_yaw_rad" if base else "stationary_grip"]
    )
    digits = 2 if calibrated and not joint else 6
    result = {
        "still": still,
        "start": [round(x, digits) for x in origin],
        "net": [round(y - x, digits) for x, y in zip(origin, rows[-1])],
    }
    result["max_joint_dist_rad" if joint else "max_xyz_dist"] = round(peak, digits)
    result["yaw_range_rad" if base else "grip_range"] = [
        round(f(aux), digits) for f in (min, max)
    ]
    if still:
        return result
    steps = []
    knots = protected_knots(rows, limits("turn"), limits("error"))
    for a, b in itertools.pairwise(knots):
        delta = [
            round(y - x, 1 if digits == 2 else 6) for x, y in zip(rows[a], rows[b])
        ]
        if joint:
            labels = [
                f"joint_{i}{'+' if d > 0 else '-'}"
                for i, d in enumerate(delta[:-1])
                if abs(d) >= cfg["turn_joint_rad"]
            ]
        else:
            labels = [
                pair[int(d > 0)]
                for d, pair in zip(
                    delta, (("near", "far"), ("right", "left"), ("down", "up"))
                )
                if abs(d) >= cfg["trend_mm"]
            ]
        if base:
            if abs(delta[-1]) >= cfg["turn_yaw_rad"]:
                labels.append("yaw+" if delta[-1] > 0 else "yaw-")
        elif abs(delta[-1]) >= cfg["trend_grip"]:
            labels.append("open" if delta[-1] > 0 else "close")
        steps.append([first + b, *delta, "+".join(labels) or "minor"])
    result["steps"] = steps
    return result


def measured_span(packet, first: int, last: int):
    """Inclusive measurements only. A missing FK never becomes a Cartesian pose."""
    if not 0 <= first <= last < packet.n:
        raise ValueError("Invalid measured span")
    cfg = packet.profile.config["motion"]
    emb = packet.profile.embodiment
    result = {"frames_inclusive": [first, last], "fps": packet.fps}
    active = []
    for name in packet.profile.effectors:
        states = [r["state"][name] for r in packet.trajectory[first : last + 1]]
        base = name == "mobile_base"
        joint = "joints_rad" in states[0]
        key = "joints_rad" if joint else "position_mm"
        aux = (
            "yaw_rad"
            if base
            else "carriage_mm"
            if emb["calibrated_aperture"]
            else "relative_opening"
        )
        rows = [(*s[key], s[aux]) for s in states]
        result[name] = _summarize_axis_group(
            rows,
            first,
            cfg,
            base=base,
            joint=joint,
            calibrated=emb["calibrated_aperture"] and not base,
        )
        if not base:
            active.append((rows, cfg["turn_joint_rad" if joint else "simultaneous_mm"]))
    if len(active) == 2:
        both = []
        w = max(1, round(0.2 * packet.fps))
        for i in range(1, last - first + 1):
            j = max(0, i - w)
            if all(
                math.dist(r[i][:-1], r[j][:-1]) >= limit
                or abs(r[i][-1] - r[j][-1]) >= cfg["simultaneous_grip"]
                for r, limit in active
            ):
                if both and both[-1][1] + 1 == first + i:
                    both[-1][1] += 1
                else:
                    both.append([first + i, first + i])
        result["both_active_trailing_200ms"] = both
    if (
        emb["calibrated_aperture"]
        and "position_mm" in packet.trajectory[first]["state"][emb["arms"][0]]
    ):
        result["mm"] = (
            "x+ far,y+ left,z+ up,grip+ open (single slider). steps=[through_frame,dx,dy,dz,dgrip,trend]"
        )
    else:
        result["opening_unit"] = emb["aperture_unit"]
        result["position_unit"] = packet.profile.config["position_field"]
    return result


def prefix(packet, t):
    return measured_span(packet, max(0, t - round(2 * packet.fps)), t)


def segment(packet, s, e):
    return measured_span(packet, s, e - 1)


def confirmation(packet, last, c):
    return measured_span(packet, last, c)
