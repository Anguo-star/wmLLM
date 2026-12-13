"""Action windows for the FineART semantic SFT subset. Geometry uses metres, text uses cm."""

import json
from functools import lru_cache

import numpy as np

from convert_fineart_actions import ARMS, encode_segments

# Offline selection parameters for 30 Hz FineART. Keep the original FAST codec unchanged.
HORIZON = 45
MAX_STEPS = 8
TRAVEL_MM = 44
CAMERAS = ("overview", "low_camera", "left_camera", "right_camera")
PROFILE = {
    "robot": "Two Trossen arms, left and right, each with six joints and a parallel gripper.",
    "frame": "Use fixed right-handed world axes in cm. The right arm base is at (0, 0, 0) "
             "facing +y and the left at (0, 91.5, 0) facing -y. +z is up.",
    "gripper": "Positions refer to the midpoint between the fingertips. Approach is the unit vector "
               "along the fingers. Finger axis is the opening direction of the left jaw. "
               "Opening is one carriage's displacement divided by its 44 mm travel.",
}


def keyframes(poses, grip):
    """Split a joint two-arm path at the largest normalized deviation from a straight segment."""
    paths = []
    for arm, path in poses.items():
        # Matrix chord distance approximates a 3 degree turn for small angles.
        paths.extend((path[:, :3, 3] / 0.006, path[:, :3, :3].reshape(len(path), 9) / 0.074,
                      grip[arm][:, None] / 0.8))

    def split(lo, hi):
        if hi - lo < 2:
            return [hi]
        t = np.arange(1, hi - lo)[:, None] / (hi - lo)
        error = np.maximum.reduce([
            np.linalg.norm(x[lo + 1:hi] - x[lo] - t * (x[hi] - x[lo]), axis=1) for x in paths
        ])
        if error.max() <= 1:
            return [hi]
        mid = lo + 1 + int(error.argmax())
        return split(lo, mid) + split(mid, hi)

    return split(0, len(paths[0]) - 1)


def commands(poses, grip):
    """Check interpolation against every source frame before encoding absolute openings."""
    knots = keyframes(poses, grip)
    if len(knots) > MAX_STEPS:
        return None
    encoded = encode_segments(poses, knots, grip)
    errors = encoded["errors_by_arm"].values()
    limits = {"position_mm": 6.2, "rotation_deg": 3.2, "carriage_mm": 0.82}
    worst = {k: max(e["max_" + k] for e in errors) for k in limits}
    if any(worst[k] > limit for k, limit in limits.items()):
        return None

    steps = encoded["steps"]
    # Keep a stationary arm quiet. Test the entire segment before omitting its pose commands.
    still = {a for a, x in poses.items()
             if np.linalg.norm(x[:, :3, 3] - x[0, :3, 3], axis=1).max() < 0.0015
             and np.linalg.norm(x[:, :3, :3] - x[0, :3, :3], axis=(1, 2)).max() < 0.02}
    openings = {a: [float(grip[a][0])] for a in ARMS}
    for end, step in zip(knots, steps):
        for arm, items in step.items():
            out = []
            for item in (() if arm in still else items):
                if item.startswith("move "):
                    axis, mm = item.rsplit(" ", 1)
                    if abs(float(mm)) > 300:
                        return None
                    out.append(f"{axis} {float(mm) / 10:+.2f}")
                elif item.startswith("rotate "):
                    if abs(float(item.split()[-1])) > 90:
                        return None
                    out.append(item)
            opening = grip[arm][end]
            last = openings[arm][-1]
            if abs(opening - last) >= 0.5:
                value = round(float(opening) / TRAVEL_MM, 3)
                out.append(f"gripper {value:.3f}")
                last = value * TRAVEL_MM
            openings[arm].append(last)
            step[arm] = out or ["wait"]
    if any(all(cmd == ["wait"] for cmd in step.values()) for step in steps):
        return None
    # Verify the actual absolute targets after suppressing sub-millimetre jitter.
    worst["carriage_mm"] = max(float(abs(np.interp(np.arange(len(x)), [0, *knots], openings[a]) - x).max())
                               for a, x in grip.items())
    if worst["carriage_mm"] > 1.35:
        return None
    for a in still:
        x = poses[a]
        drift = np.linalg.norm(x[:, :3, 3] - x[0, :3, 3], axis=1).max() * 1000
        angle = np.linalg.norm(x[:, :3, :3] - x[0, :3, :3], axis=(1, 2)).max()
        worst["position_mm"] = max(worst["position_mm"], float(drift))
        worst["rotation_deg"] = max(worst["rotation_deg"], float(np.degrees(2 * np.arcsin(angle / np.sqrt(8)))))
    return knots, steps, worst


def candidates(frames, boundaries, poses, grip, quota, rng):
    """Spread starts across the episode, mixing reaches, gripper changes and fine motion."""
    stops = np.minimum(frames + HORIZON, boundaries[np.searchsorted(boundaries, frames, side="right")])
    # Ask for a new observation when an opening or closing operation settles.
    for g in grip.values():
        if len(g) < 13:
            continue
        stable = np.ptp(np.lib.stride_tricks.sliding_window_view(g, 5), axis=1) < 0.5
        settled = np.flatnonzero(stable[8:] & (abs(g[8:-4] - g[:-12]) > 3)) + 8
        cuts = np.r_[settled, len(g) - 1]
        stops = np.minimum(stops, cuts[np.searchsorted(cuts, frames + 12).clip(max=len(cuts) - 1)])
    early = np.minimum(frames + 12, stops)
    distance = np.maximum.reduce([
        np.linalg.norm(path[early, :3, 3] - path[frames, :3, 3], axis=1) for path in poses.values()
    ])
    change = np.maximum.reduce([abs(g[stops] - g[frames]) for g in grip.values()])
    valid = np.flatnonzero((stops - frames >= 6) & ((distance >= 0.004) | (change >= 1)))
    if not len(valid):
        return
    # Rotate the preference across temporal bins. Fallback candidates are tried if fitting fails.
    scores = (distance, change, rng.random(len(frames)))
    bins = np.array_split(valid, min(len(valid), quota))
    shift = int(rng.integers(len(scores)))
    for i, group in enumerate(bins):
        score = scores[(i + shift) % len(scores)]
        for j in group[np.argsort(-score[group])[:5]]:
            yield i, int(frames[j]), int(stops[j])


@lru_cache(maxsize=4)
def prompt(names):
    from nanoastra.prompt import system_prompt

    captions = {"overview": "high external camera", "low_camera": "low external camera",
                "left_camera": "left wrist camera", "right_camera": "right wrist camera"}
    return system_prompt(PROFILE, "The two arms face each other across a table.",
                         [f"{name}: {captions[name]}" for name in names])


def chat(task, poses, grip, progress, steps, names):
    from nanoastra.prompt import turn_text

    # The official ee_gripper_link already lies between the fingertips.
    state = {
        arm: dict(position_cm=x[0, :3, 3] * 100, approach=x[0, :3, 0], finger_axis=x[0, :3, 1],
                  gripper_measured=grip[arm][0] / TRAVEL_MM, gripper_commanded=None)
        for arm, x in poses.items()
    }
    user = turn_text(1, task, state, [], list(names))
    return [
        {"role": "system", "content": prompt(names)},
        {"role": "user", "content": "<image>" * len(names) + user},
        {"role": "assistant", "content": json.dumps({"progress": progress, "steps": steps},
                                                    ensure_ascii=False, separators=(",", ":"))},
    ]
