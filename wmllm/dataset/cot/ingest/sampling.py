"""Deterministic observation selection. No media, annotation or task inputs."""

from __future__ import annotations

import hashlib
import math

from ..core.contracts import EpisodeSourcePacket, action_indices, require

HISTORY = (0.2, 0.5, 1, 2)


def duration_frames(fps, ticks):
    require(0 < fps < math.inf and ticks >= 0, "Invalid duration")
    return max(1, round(ticks * fps / 30))


def candidate_cues(packet):
    """Use upstream start decisions only. End reasons belong to the next event."""
    cues = {}
    for event in packet.events:
        t = event["frame"]
        reasons = event.get("decision", {}).get("start_reasons", ())
        for reason in reasons:
            if "_grip_" in reason or reason.endswith(("_move_start", "_pause")):
                cues.setdefault(t, set()).add(reason)
        if "decision" not in event and "grip" in event.get("kind", ""):
            cues.setdefault(t, set()).add(event["kind"])
    for subtask in packet.subtasks:
        cues.setdefault(subtask["start_frame"], set()).add(str(subtask["id"]))
    return {f: sorted(values) for f, values in sorted(cues.items())}


def action_frames(packet, start, end, cues, policy=None):
    _, hi, _ = action_indices(packet.n, start, end)
    cfg = (policy or packet.profile.config["evidence_sampling"])["action"]
    stride = duration_frames(packet.fps, cfg["stride_frames"])
    offset = (
        min(stride - 1, duration_frames(packet.fps, cfg["offset_frames"]))
        if cfg["offset_frames"]
        else 0
    )
    count = min(
        cfg["max_middle"], max(cfg["min_middle"], (end - start + offset) // stride)
    )
    frames = {start, hi}
    candidates = set(range(start + 1, hi))
    grip = {int(k) for k, v in cues.items() if start < int(k) < hi and "grip" in str(v)}
    for _ in range(min(count, len(candidates))):
        frame = max(
            candidates,
            key=lambda f: (
                min(abs(f - k) for k in frames)
                * (cfg["grip_weight"] if f in grip else 1),
                -f,
            ),
        )
        frames.add(frame)
        candidates.remove(frame)
    return sorted(frames)


def history_frames(t, fps, seconds=HISTORY):
    require(
        type(t) is int and t >= 0 and 0 < fps < math.inf, "Invalid observation time"
    )
    return {t, *(max(0, t - round(fps * s)) for s in seconds)}


def boundary_frames(t, fps, risk, policy, *, drafting, protected=False):
    tier = "high" if policy["profile"] == "full" else risk
    seconds = policy["history_s"][tier]
    frames = history_frames(t, fps, seconds)
    if protected:
        frames.update(history_frames(t, fps, policy["history_s"]["high"]))
    if drafting:
        for ticks in policy["draft_offsets_frames"][risk]:
            d = duration_frames(fps, ticks)
            if d <= t:
                frames.add(t - d)
    return frames


def unit_frames(items, fps, routes, events, policy, *, drafting):
    """Full-frame union and independent, ordered detail timestamps."""
    frames = {f for item in items for f in item["frames"]}
    boundaries = {f for item in items for f in (item["frames"][0], item["frames"][-1])}
    boundaries.update(item["confirm"] for item in items if "confirm" in item)
    protected = policy["protect_bimanual"] and any(
        cue in ("both.proximity", "both.opposed_jaw_motion")
        for t in boundaries
        for cue in routes[t]["cues"]
    )
    for t in boundaries:
        frames.update(
            boundary_frames(
                t,
                fps,
                routes[t]["risk"],
                policy,
                drafting=drafting,
                protected=protected,
            )
        )
    details = {}
    if drafting:
        for item in items:
            lo, hi = item["span"]
            event = max(
                (v for v in events if lo <= v["frame"] <= hi),
                default=None,
                key=lambda v: (
                    v["risk"] == "high",
                    len(v["priority"]),
                    len(v["cues"]),
                    v["frame"],
                ),
            )
            if event:
                details[event["frame"]] = None
                frames.add(event["frame"])
    return sorted(frames), list(details), protected


def _excursions(values):
    high = low = values[0]
    drop = rise = 0
    for v in values:
        high, low = max(high, v), min(low, v)
        drop, rise = max(drop, high - v), max(rise, v - low)
    return drop, rise


def _stats(pos, gaps):
    heights = [p[2] for p in pos]
    drop, rise = _excursions(heights)
    closing, opening = _excursions(gaps)
    return {
        "start_pos": pos[0],
        "end_pos": pos[-1],
        "g_end": gaps[-1],
        "z_min": min(heights),
        "max_disp": max(
            math.sqrt(sum((a - b) ** 2 for a, b in zip(p, pos[0]))) for p in pos
        ),
        "max_drop": drop,
        "max_rise": rise,
        "max_g_close": closing,
        "max_g_open": opening,
    }


def observed_order(values, threshold=2.0):
    """Ordered excursions under the same 2 mm cycle convention used by kinematics."""
    low = high = values[0]
    order = []
    for v in values[1:]:
        if v - low >= threshold and (not order or order[-1] != "open"):
            order.append("open")
            high = v
        elif high - v >= threshold and (not order or order[-1] != "close"):
            order.append("close")
            low = v
        low, high = min(low, v), max(high, v)
    return tuple(order)


def interaction_cues(packet, t):
    """Inspect a rolling prefix ending exactly at t. Return review risk, not a task outcome."""
    if type(t) is not int or not 0 <= t < packet.n:
        raise ValueError("Expected a valid observation frame")
    cfg = packet.profile.config["interaction"]
    tr, fps = packet.trajectory, packet.fps
    first = max(0, t - max(1, round(cfg["history_s"] * fps)))
    recent = max(first, t - max(1, round(cfg["recent_s"] * fps)))
    arms = packet.profile.embodiment["arms"]
    span, now = {}, {}
    jaw = (
        "carriage_mm"
        if packet.profile.embodiment["calibrated_aperture"]
        else "relative_opening"
    )
    events, priority = [], []

    def add(arm, kind, critical=False):
        events.append(f"{arm}.{kind}")
        if critical:
            priority.append(events[-1])

    for h in arms:
        values = [tr[f]["state"][h] for f in range(first, t + 1)]
        gaps = [v[jaw] for v in values]
        if "position_mm" not in values[0]:
            # Joint-only sources cannot establish approach, height or separation.
            for turn in dict.fromkeys(observed_order(gaps, cfg["jaw_event"])):
                add(h, "closing" if turn == "close" else "opening")
            continue
        positions = [v["position_mm"] for v in values]
        a = span[h] = _stats(positions, gaps)
        b = now[h] = _stats(positions[recent - first :], gaps[recent - first :])
        heights = [v["position_mm"][2] for v in values]
        turns = observed_order(gaps, threshold=cfg["jaw_event"])
        closing = bool(
            turns and turns[-1] == "close" and max(gaps) - gaps[-1] >= cfg["jaw_event"]
        )
        opening = bool(
            turns and turns[-1] == "open" and gaps[-1] - min(gaps) >= cfg["jaw_event"]
        )
        rise = a["end_pos"][2] - a["z_min"]
        descent = a["max_drop"] >= cfg["approach_mm"]
        slowing = (
            b["max_disp"] <= cfg["slow_recent_mm"]
            and a["max_disp"] >= cfg["slow_span_mm"]
        )
        near_bottom = rise <= cfg["near_bottom_mm"]
        if descent and (near_bottom or slowing):
            add(
                h,
                "approach",
                near_bottom
                and a["end_pos"][2] <= cfg["low_z_mm"]
                and b["max_drop"] >= cfg["priority_drop_mm"]
                and b["max_disp"] <= cfg["slow_ratio"] * a["max_disp"],
            )
        if closing:
            # A small final gap can still retain a thin wall. Confirm from opposing views.
            add(
                h,
                "closing",
                a["g_end"] < cfg["closing_low"]
                and (
                    b["max_g_close"] >= cfg["jaw_recent"]
                    or rise >= cfg["priority_rise_mm"]
                ),
            )
            if rise >= cfg["rise_mm"]:
                # An ascent before the jaws narrowed cannot support a lift cue.
                last_peak = max(
                    i for i, g in enumerate(gaps) if g - gaps[-1] >= cfg["jaw_event"]
                )
                if heights[-1] - min(heights[last_peak:]) >= cfg["rise_mm"]:
                    add(h, "rise_after_narrowing")
        if opening:
            add(h, "opening")
            last_low = max(
                i for i, g in enumerate(gaps) if gaps[-1] - g >= cfg["jaw_event"]
            )
            if descent and any(
                max(heights[: i + 1]) - z >= cfg["approach_mm"]
                for i, z in enumerate(heights[: last_low + 1])
            ):
                add(
                    h,
                    "lower_and_open",
                    b["max_g_open"] >= cfg["priority_open"]
                    and rise >= cfg["priority_rise_mm"],
                )
        if closing and len(turns) >= 2:
            add(h, "reclose", True)
        if (
            not closing
            and not opening
            and (
                slowing
                or (
                    a["max_disp"] >= cfg["motion_mm"]
                    and max(a["max_rise"], a["max_drop"]) < cfg["near_bottom_mm"]
                )
            )
        ):
            add(h, "motion_change")
    paired = cfg["bimanual"] and len(span) == 2
    separation = math.dist(*(span[h]["end_pos"] for h in arms)) if paired else math.inf
    if (
        paired
        and separation <= cfg["proximity_mm"]
        and any(
            a["max_disp"] >= cfg["proximity_motion_mm"]
            or max(a["max_g_open"], a["max_g_close"]) >= cfg["proximity_grip"]
            for a in span.values()
        )
    ):
        converging = (
            math.dist(*(now[h]["start_pos"] for h in arms)) - separation
            >= cfg["convergence_mm"]
        )
        jaw_moving = any(
            max(a["max_g_open"], a["max_g_close"]) >= cfg["proximity_grip"]
            for a in now.values()
        )
        low_stop = any(
            a["end_pos"][2] <= cfg["low_z_mm"] and a["max_disp"] <= cfg["stop_mm"]
            for a in now.values()
        )
        add(
            "both",
            "proximity",
            separation <= cfg["priority_mm"] and (converging or jaw_moving or low_stop),
        )
    if (
        paired
        and separation <= cfg["opposed_mm"]
        and any(
            span[h]["max_g_close"] >= cfg["opposed_grip"]
            and span[o]["max_g_open"] >= cfg["opposed_grip"]
            for h, o in (arms, arms[::-1])
        )
    ):
        add("both", "opposed_jaw_motion", True)
    return {
        "frame": t,
        "cues": events,
        "priority": priority,
        "risk": "high" if priority else "medium" if events else "low",
    }


def interaction_moments(packet, start=0, end=None):
    """Select the onset of each cue with a short cooldown, independent of window cuts."""
    fps = packet.fps
    cfg = packet.profile.config["interaction"]
    step, cooldown = (
        max(1, round(cfg["step_s"] * fps)),
        max(1, round(cfg["cooldown_s"] * fps)),
    )
    last, last_focus = {}, -cooldown
    # Replay on the episode clock so an overlapping window reuses the same frame IDs.
    for t in range(0, packet.n if end is None else min(end, packet.n), step):
        item = interaction_cues(packet, t)
        keys = [(key, key in item["priority"]) for key in item["cues"]]
        if not any(t - last.get(key, -cooldown) >= cooldown for key in keys):
            continue
        if t - last_focus < (
            max(step, cooldown // 2) if item["priority"] else 2 * cooldown
        ):
            continue
        if t >= start:
            yield item
        last_focus = t
        for key in keys:
            last[key] = t


def state_routing(packet: EpisodeSourcePacket, states, sample_rate=None):
    """Hash a shared timestamp once. Motion evidence never crosses the cutoff."""
    if sample_rate is None:
        sample_rate = packet.profile.config["physical_review"]["non_high_sample_rate"]
    require(0 <= sample_rate <= 1, "Invalid sample rate")
    routed = []
    for t in sorted({int(k) for k in states if str(k).isdigit() and int(k) < packet.n}):
        info = interaction_cues(packet, t)
        source = packet.profile.source
        if source in ("droid_success", "droid_failure"):
            source = "droid"
        if packet.table:
            source += "/" + packet.table
        seed = f"{source}-interactions-v1/{packet.episode}/{t}".encode()
        draw = int.from_bytes(hashlib.sha256(seed).digest()[:8], "big") / 2**64
        info["reason"] = (
            "priority"
            if info["risk"] == "high"
            else "sample"
            if draw < sample_rate
            else "regular"
        )
        routed.append(info)
    return routed
