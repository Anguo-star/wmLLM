"""Convert Tencent HY-UMI observations to the shared nanoAstra action representation."""

from functools import lru_cache

import numpy as np

from fineart_semantic import ARMS, HORIZON, TRAVEL_MM, candidates, commands, reply, state_at_start

MAX_OPENING_CHANGE = .04  # fraction of travel over the two preceding frames
VIEWS = {"high": "overview", "left_wrist": "left_camera", "right_wrist": "right_camera"}


def segments(state, tags, frames, time, unknown):
    """Yield valid half-open runs of one subtask. Never bridge missing measurements."""
    xyz, q, g = state[:, :, :3], state[:, :, 3:7], state[:, :, 7]
    norm = np.linalg.norm(q, axis=-1)
    valid = (np.isfinite(state).all((1, 2)) & np.isfinite(time) & (tags != unknown)
             & (abs(norm - 1) < .01).all(1) & ((0 <= g) & (g <= 90)).all(1))
    dot = abs((q[1:] * q[:-1]).sum(-1))
    dt = np.diff(time)
    linked = (valid[1:] & valid[:-1] & (np.diff(tags) == 0) & (np.diff(frames) == 1)
              & (dt > 0) & (dt <= .05) & (np.linalg.norm(np.diff(xyz, axis=0), axis=-1) < .06).all(1)
              & (dot > .966 * norm[1:] * norm[:-1]).all(1))
    cuts = np.r_[0, np.flatnonzero(~linked) + 1, len(state)]
    for lo, hi in zip(cuts, cuts[1:]):
        if hi - lo >= 7:
            yield int(lo), int(hi)


def stable_opening(state, row, frame):
    """Look back across subtask boundaries, stopping at the start of the episode."""
    g = state[row - min(frame, 2):row + 1, :, 7]
    return np.ptp(g, axis=0).max() < 90 * MAX_OPENING_CHANGE


def trajectory(state):
    """World axes stay forward/left/up. UMI local forward/left/up are +Z/+X/+Y."""
    state = state.astype(float)
    q = state[:, :, 3:7]
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    rotation = np.stack([
        1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y),
        2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x),
        2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y),
    ], axis=-1).reshape(len(q), 2, 3, 3)
    matrices = np.tile(np.eye(4), (len(state), 2, 1, 1))
    matrices[:, :, :3, :3] = rotation[..., [2, 0, 1]]
    matrices[:, :, :3, 3] = state[:, :, :3]
    # 0 mm is fully open. Scale the fraction to the internal codec range only.
    opening = 1 - state[:, :, 7] / 90
    return ({arm: matrices[:, i] for i, arm in enumerate(ARMS)},
            {arm: opening[:, i] * TRAVEL_MM for i, arm in enumerate(ARMS)})


def progress(poses, grip):
    """A local motion description, without inferring contact or task completion."""
    delta = np.array([g[-1] - g[0] for g in grip.values()])
    i = abs(delta).argmax()
    if abs(delta[i]) >= .1 * TRAVEL_MM:
        verb = "Open" if delta[i] > 0 else "Close"
        return f"{verb} the {ARMS[i]} gripper."
    motion = np.array([p[-1, :3, 3] - p[0, :3, 3] for p in poses.values()])
    i, axis = np.unravel_index(abs(motion).argmax(), motion.shape)
    if abs(motion[i, axis]) < .004:
        return "Adjust the gripper pose."
    directions = (("backward", "forward"), ("right", "left"), ("down", "up"))
    direction = directions[axis][int(motion[i, axis] > 0)]
    return f"Move the {ARMS[i]} gripper {direction}."


def encode(poses, grip, start, end):
    while end - start >= 6:
        p, g = ({a: x[start:end + 1] for a, x in paths.items()} for paths in (poses, grip))
        result = commands(p, g, sparse=True)
        if result:
            knots, steps, _ = result
            return dict(start=start, knots=knots, progress=progress(p, g), steps=steps)
        end = start + (end - start) * 2 // 3


def windows(state, rng):
    poses, grip = trajectory(state)
    # Wrist aperture can lag by 1-2 frames. Require stable readings at the observation.
    frames = np.arange(len(state) - 6)
    for g in grip.values():
        stable = np.ptp(np.lib.stride_tricks.sliding_window_view(np.pad(g, (2, 0), "edge"), 3), axis=1)
        frames = frames[stable[frames] < MAX_OPENING_CHANGE * TRAVEL_MM]
    quota = 1 + (len(state) - 1) // (3 * HORIZON)
    last = -1
    for group, start, end in candidates(frames, np.array([-1, len(state) - 1]), poses, grip, quota,
                                         rng, prefer_starts=True):
        if group == last:
            continue
        current = encode(poses, grip, start, end)
        if current:
            last = group
            if start >= 12 and rng.random() < .33:
                previous = encode(poses, grip, start - 12, start)
                if previous and previous["knots"][-1] == 12:
                    current["previous"] = previous
            yield current


@lru_cache(maxsize=1)
def prompt():
    from nanoastra.prompt import system_prompt

    profile = {
        "robot": "Two handheld UMI parallel grippers, left and right.",
        "frame": "Fixed right-handed scene axes in cm. +x is forward, +y is left, +z is up.",
        "gripper": "The grasp point denotes the recorded end-effector reference point. "
                   "Approach points along the fingers. Finger axis points toward the left jaw. "
                   "Opening is the fraction of the 90 mm travel remaining before full closure.",
    }
    return system_prompt(profile, "Both grippers share the same workspace.",
                         ["overview: scene camera", "left_camera: left wrist camera",
                          "right_camera: right wrist camera"])


def messages(task, state, window):
    from nanoastra.prompt import turn_core, turn_text

    def reading(turn):
        i = turn["start"]
        return state_at_start(*trajectory(state[i:i + 1]), shifted=False)

    result = [{"role": "system", "content": prompt()}]
    previous = window.get("previous")
    if previous:
        result.append({"role": "user", "content": turn_core(1, task, reading(previous), [])})
        result.append({"role": "assistant", "content": reply(previous["progress"], previous["steps"]),
                       "loss": False})
    text = turn_text(2 if previous else 1, task, reading(window), [], list(VIEWS.values()))
    result.append({"role": "user", "content": "<image>" * len(VIEWS) + text})
    result.append({"role": "assistant", "content": reply(window["progress"], window["steps"])})
    return result
