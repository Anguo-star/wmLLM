"""Turn measured dual-arm trajectories into short, event-aligned decisions."""

from itertools import pairwise

import numpy as np
from convert_fineart_actions import ARMS, pose_commands
from fineart_semantic import TRAVEL_MM

MAX_STEPS = 4
LOOKAHEAD = 120  # frames at 30 Hz


def transitions(opening):
    """Locate sustained changes in either gripper, merging simultaneous movements."""
    width = 6
    active = np.flatnonzero(
        np.abs(opening[width:] - opening[:-width]).max(axis=1) >= 0.055
    )
    if not len(active):
        return
    for part in np.split(active, np.flatnonzero(np.diff(active) > width) + 1):
        start, end = int(part[0]), int(part[-1] + width)
        if np.max(np.abs(opening[end] - opening[start])) >= 0.12:
            yield start, end


def decisions(poses, grip, frames):
    """Choose distinct early and near-contact views, plus travel between operations."""
    if not len(frames):
        return
    opening = np.stack([grip[a] for a in ARMS], axis=1) / TRAVEL_MM
    frames = np.asarray(frames, dtype=int)
    change = np.ptp(
        np.lib.stride_tricks.sliding_window_view(
            np.pad(opening, ((2, 0), (0, 0)), "edge"), 3, axis=0
        ),
        axis=2,
    )
    frames = frames[change[frames].max(axis=1) < 0.04]
    events = list(transitions(opening))
    last = len(opening) - 1
    previous = 0
    for idx, (begin, end) in enumerate(events):
        following = events[idx + 1][0] if idx + 1 < len(events) else last
        # Keep one observation before the reach and one near a change of contact.
        left = max(previous, end - LOOKAHEAD)
        right = min(following, end + 18)
        starts = frames[(frames >= left) & (frames <= begin)]
        if len(starts):
            hand = ARMS[np.argmax(abs(opening[end] - opening[begin]))]
            xyz = poses[hand][:, :3, 3]
            reach = np.linalg.norm(xyz[starts] - xyz[begin], axis=1)
            first = int(starts[reach.argmax()])
            yield first, right, (begin, end), previous
            near = int(starts[np.argmin(abs(starts - (begin - 22)))])
            if abs(near - first) >= 16:
                yield near, right, (begin, end), previous
        previous = end
    # Include motions without a gripper change, but never cross an operation.
    for lo, hi in zip([0] + [b for _, b in events], [a for a, _ in events] + [last]):
        for at in range(lo, hi - 35, 80):
            starts = frames[(frames >= at) & (frames < min(at + 55, hi - 28))]
            if not len(starts):
                continue
            ends = np.minimum(starts + 64, hi)
            distance = np.maximum.reduce(
                [
                    np.linalg.norm(x[ends, :3, 3] - x[starts, :3, 3], axis=1)
                    for x in poses.values()
                ]
            )
            k = distance.argmax()
            if distance[k] >= 0.04:
                yield int(starts[k]), int(ends[k]), None, lo


def _keyframes(poses, start, stop, event):
    """Keep contact boundaries. Spend the remaining steps on turns and long reaches."""
    cuts = sorted({start, stop, *(event or ())})
    while len(cuts) <= MAX_STEPS:
        best = 1.0
        split = None
        for i, j in pairwise(cuts):
            if j <= i + 1:
                continue
            t = np.arange(1, j - i)[:, None] / (j - i)
            for x in poses.values():
                path = x[i : j + 1, :3]
                xyz = path[:, :, 3]
                rot = path[:, :, :3].reshape(len(path), 9)
                for y, tol in ((xyz, 0.012), (rot, 0.20)):
                    delta = y[-1] - y[0]
                    error = np.linalg.norm(y[1:-1] - y[0] - t * delta, axis=1)
                    k = error.argmax()
                    if error[k] > best * tol:
                        best, split = error[k] / tol, i + 1 + int(k)
                if (
                    np.linalg.norm(xyz[-1] - xyz[0]) > 0.28
                    or np.linalg.norm(rot[-1] - rot[0]) > 1.8
                ):
                    best, split = float("inf"), (i + j) // 2
        if split is None:
            break
        cuts.append(split)
        cuts.sort()
    return cuts[1:]


def aperture(before, after):
    """Treat a sustained stroke as intent. Preserve intermediate width adjustments."""
    if abs(after - before) < 0.12:
        return None
    if after < before and (after <= 0.25 or (before - after >= 0.35 and after <= 0.5)):
        return "close"
    if after > before and after >= 0.72:
        return "open"
    return f"{after:.2f}"


def _motion(before, after):
    if (
        np.linalg.norm(before[:3, 3] - after[:3, 3]) < 0.005
        and np.linalg.norm(before[:3, :3] - after[:3, :3]) < 0.075
    ):
        return []
    if np.linalg.norm(before[:3, :3] - after[:3, :3]) > 2:
        raise ValueError("Rotation over 90 degrees")
    out = []
    for item in pose_commands(before, after):
        if item == "wait":
            continue
        axis, v = item.rsplit(" ", 1)
        if item.startswith("move"):
            if abs(float(v)) > 300:
                raise ValueError("Translation over 30 cm")
            if abs(float(v)) >= 1:
                out.append(f"{axis} {float(v) / 10:+.1f}")
        elif abs(float(v)) >= 0.5:
            out.append(item)
    return out


def align_grippers(steps, knots, poses, grip, start, event):
    """Move existing commands to the measured stroke without changing the path."""
    if not event:
        return {}
    begin, end = event
    old = knots.index(end - start)
    if old == 0:
        return {}

    frames = [start] + [start + k for k in knots]
    moves = {}
    for arm in ARMS:
        command = steps[old][arm][-1]
        if not command.startswith("gripper "):
            continue
        # The final peak can drift into the lift. Find the main stroke instead.
        width = grip[arm]
        change = width[end] - width[start]
        if abs(change) < 0.1 * TRAVEL_MM:
            continue
        progress = (width[start : end + 1] - width[start]) / change
        mid = start + np.flatnonzero(progress >= 0.5)[0]
        new = next(i for i in range(old + 1) if frames[i + 1] >= mid)
        lo, hi = frames[new : new + 2]
        # Stay inside this event. Skip long holds and repeated crossings.
        if lo < begin or mid - lo > 30 or np.any(progress[mid - start :] < 0.5):
            continue
        stroke = (width[hi] - width[lo]) / change
        if stroke < 0.5 or stroke <= (width[end] - width[frames[old]]) / change:
            continue
        # Do not shift onto a reach, or onto a step with a different target.
        xyz = poses[arm][lo : mid + 1, :3, 3]
        if np.linalg.norm(xyz - xyz[0], axis=1).max() > 0.012:
            continue
        if abs(width[hi] - width[start]) < 0.1 * TRAVEL_MM:
            continue
        before, reached = width[[begin, hi]] / TRAVEL_MM
        if aperture(before, reached) == command.split()[-1]:
            moves[arm] = new

    # Keep standalone gripper steps intact so no step becomes empty.
    if all(
        steps[old][a] == ["wait"] or (a in moves and len(steps[old][a]) == 1)
        for a in ARMS
    ):
        return {}
    for arm, new in moves.items():
        command = steps[old][arm].pop()
        if not steps[old][arm]:
            steps[old][arm] = ["wait"]
        items = steps[new][arm]
        steps[new][arm] = [command] if items == ["wait"] else [*items, command]
    return moves


def encode(poses, grip, start, stop, event=None, *, align=False):
    """Encode relative motions. Hold a quiet arm until its net change is significant."""
    if not 0 <= start < stop or (event and not start <= event[0] < event[1] <= stop):
        raise ValueError("Invalid action window or gripper interval")
    knots, steps = [], []
    last = dict.fromkeys(ARMS, start)
    hands = []
    for k in _keyframes(poses, start, stop, event):
        step = {}
        for arm in ARMS:
            try:
                items = _motion(poses[arm][last[arm]], poses[arm][k])
            except ValueError:
                return
            if items:
                last[arm] = k
            if event and k == event[1]:
                before, after = grip[arm][list(event)] / TRAVEL_MM
                target = aperture(before, after)
                if target:
                    items.append("gripper " + target)
                    hands.append(arm)
            step[arm] = items or ["wait"]
        if any(v != ["wait"] for v in step.values()):
            knots.append(k - start)
            steps.append(step)
    if not steps or (event and not hands):
        return
    if align:
        align_grippers(steps, knots, poses, grip, start, event)
    return {"knots": knots, "steps": steps, "hands": hands}


def candidate(poses, grip, start, stop, event):
    """Reject clipped strokes, transient reversals and spatial shortcuts through bends."""
    if any(
        x[start : stop + 1].min() < 0 or x[start : stop + 1].max() > TRAVEL_MM
        for x in grip.values()
    ):
        return
    if event:
        begin, end = event
        delta = [(g[end] - g[begin]) / TRAVEL_MM for g in grip.values()]
        if end - begin > 60 or max(map(abs, delta)) < 0.14:
            return
        # No clipped open-close-open excursions within a single target.
        if any(
            np.ptp(g[begin : end + 1]) / TRAVEL_MM > abs(v) + 0.12
            for g, v in zip(grip.values(), delta)
        ):
            return
    out = encode(poses, grip, start, stop, event)
    if not out:
        return
    knots = [start] + [start + i for i in out["knots"]]
    for p in poses.values():
        # Reject position shortcuts through a bend, or implausible source jumps.
        for lo, hi in pairwise(knots):
            path = p[lo : hi + 1, :3, 3]
            delta = path[-1] - path[0]
            t = ((path - path[0]) @ delta / max(delta @ delta, 1e-10)).clip(0, 1)
            if (
                np.max(np.linalg.norm(path - path[0] - t[:, None] * delta, axis=1))
                > 0.040
            ):
                return
    return out
