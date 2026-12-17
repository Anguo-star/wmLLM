"""RGB-D upright placement for the PiPER retail station. All lengths in metres."""

import numpy as np
from r2s2r.policies.code_policy.classical import (
    make_radial_grasp_rotation,
    smooth_resample_trajectory,
)

# Optional simulation profile. Preserve the episode duration and physical velocity limits.
CONTROL_HZ = 250
STEP_MS = 1
IMP_RATIO = 5


def configure(contract, *, every_substep=False):
    io, limits = contract["policy_io"], contract["evaluation"]
    seconds = limits["max_episode_steps"] / io["control_hz"]
    hz = 1000 // STEP_MS if every_substep else CONTROL_HZ
    io["control_hz"] = hz
    limits["max_episode_steps"] = round(seconds * hz)


def trajectory(points, policy, speed):
    """Bound the velocity *after* interpolation, including at curved waypoints."""
    limit = policy.max_vel * speed
    path = smooth_resample_trajectory(np.array(points), dt_s=policy.dt, v_max=limit)
    peak = np.max(np.abs(np.diff(path, axis=0)), initial=0) / policy.dt
    if peak > 0.98 * policy.max_vel:
        limit *= 0.97 * policy.max_vel / peak
        path = smooth_resample_trajectory(np.array(points), dt_s=policy.dt, v_max=limit)
    if np.max(np.abs(np.diff(path, axis=0)), initial=0) > policy.max_vel * policy.dt:
        raise ValueError("joint_speed")
    return path


def plan(policy, obs, offset):
    """Prepare a whole feasible path before moving. Read only the public camera and joints."""
    basket, items, plane, _ = policy._perceive(obs)
    if basket is None or not items or plane is None:
        raise ValueError("no_target")
    item = max(items, key=lambda it: it.n_points)
    source = item.center_xy
    side = min(policy.sides, key=lambda s: np.linalg.norm(source - policy.base_xy[s]))
    base, kin, start = policy.base_xy[side], policy.kin[side], obs.q_pos[side]
    target = basket.center_xy + offset
    if not 0.07 <= item.height_m <= 0.15 or item.long_m > policy.grip_open - 0.01:
        raise ValueError("unsupported_shape")

    if abs(offset[0]) > 0.03 or abs(offset[1]) > 0.06:
        raise ValueError("unreachable")

    # Keep the jaw axis horizontal at a fixed pitch. A radial approach avoids wrist limits.
    grip_z = policy.table_z + 0.59 * item.height_m
    lift = basket.rim_z_m + 0.04
    drop = max(0.022, 0.086 - grip_z)

    def solve(xy, height, seed=None):
        ray = xy - base
        ray /= np.linalg.norm(ray)
        jaw = np.array([-ray[1], ray[0]])
        rotation = make_radial_grasp_rotation(jaw, np.radians(37), ray)
        tip = np.r_[xy + 0.020 * ray, grip_z + height]
        if seed is None:
            seed = policy._solve_multi(
                side, tip, rotation, policy._flat_seeds(start), 0.02
            )
            if seed is None:
                raise ValueError("unreachable")
        result = kin.solve_ik(
            tip, rotation, q_init=seed, pos_tol=0.0003, rot_tol=0.003, max_iters=100
        )
        if not result.success or result.limit_margin_rad < 0.008:
            raise ValueError("unreachable")
        return result.q

    up = [solve(source, 0)]
    for height in np.linspace(0, lift, 6)[1:]:
        up.append(solve(source, height, up[-1]))
    carry = up.copy()
    for xy in np.linspace(source, target, 7)[1:]:
        carry.append(solve(xy, lift, carry[-1]))
    down = [carry[-1]]
    for height in np.linspace(lift, drop, 7)[1:]:
        down.append(solve(target, height, down[-1]))

    def move(name, path, loaded):
        return {
            "name": name,
            "kind": "traj",
            "traj": path,
            "grip": 0.0 if loaded else policy.grip_open,
            "loaded": loaded,
        }

    approach = np.vstack(
        [trajectory([start, up[-1]], policy, 0.92), trajectory(up[::-1], policy, 0.72)]
    )
    retract = np.vstack(
        [
            trajectory(down[::-1], policy, 0.72),
            trajectory([down[0], policy.park_q], policy, 0.92),
        ]
    )
    policy.phases = [
        move("approach", approach, False),
        {"name": "close", "kind": "close", "grip": 0.0, "loaded": False},
        move("squeeze", np.tile(up[0], (round(0.5 / policy.dt), 1)), True),
        move("carry", trajectory(carry, policy, 0.62), True),
        move("lower", trajectory(down, policy, 0.48), True),
        {
            "name": "release",
            "kind": "release",
            "grip": policy.grip_open,
            "loaded": True,
        },
        move("retract", retract, False),
        {
            "name": "park",
            "kind": "park",
            "traj": policy.park_q[None, :],
            "grip": policy.grip_open,
            "loaded": False,
        },
    ]
    policy.arm, policy.active_item, policy.phase = side, item, "approach"
    policy.arrival.reset(side)
