"""Model-authored world-frame waypoints. No scene objects or task rules here."""

import json

from wmllm.api.types import ActionBatch, ParsedCommand


def state(arms):
    from scipy.spatial.transform import Rotation

    result = {}
    for name, arm in arms.items():
        angles = Rotation.from_quat(arm.quaternion_xyzw).as_euler("xyz", degrees=True)
        result[name] = [
            round(float(v), 2) for v in (*arm.position_mm, *angles, arm.carriage_mm)
        ]
    return result


def displacement(start, end):
    return {
        side: [round(b - a, 2) for a, b in zip(start[side][:3], pose[:3])]
        for side, pose in end.items()
    }


def residual(rows, actual):
    errors = {}
    for row in rows:
        for side, pose in row.items():
            values = errors.setdefault(side, [None] * 3)
            for i, x in enumerate(pose[:3]):
                if x is not None:
                    values[i] = round(abs(x - actual[side][i]), 2)
    return errors


def _unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("同一目标点重复指定手臂")
    return dict(pairs)


def waypoints(text, sides, opening):
    try:
        rows = json.loads(text, object_pairs_hook=_unique)
    except (json.JSONDecodeError, RecursionError):
        raise ValueError(
            "动作 JSON 不完整或语法有误，请减少目标点并检查结尾的括号"
        ) from None
    return validate(rows, sides, opening)


def validate(rows, sides, opening):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 8:
        raise ValueError("每轮请给 1 至 8 个目标点")
    for row in rows:
        if not isinstance(row, dict) or not row or row.keys() - set(sides):
            raise ValueError("请只指定当前场景可用的手臂")
        for side in tuple(row):
            values = row[side]
            if values is None or values == [None] * 7:
                del row[side]
                continue
            if isinstance(values, list) and any(isinstance(v, list) for v in values):
                raise ValueError(
                    f'{side} 下只能放一组七项数值，多点应写成 [{{"{side}":[…]}},{{"{side}":[…]}}]'
                )
            if not isinstance(values, list) or len(values) != 7:
                raise ValueError(
                    "每只手用 [x,y,z,滚转,俯仰,偏航,开度]，不变的项填 null"
                )
            for x in values:
                if x is not None and (
                    type(x) not in (float, int) or not -100000 <= x <= 100000
                ):
                    raise ValueError("目标必须是有效数值或 null")
            if values[-1] is not None and not 0 <= values[-1] <= opening:
                raise ValueError(f"开度必须在 0 至 {opening:g} mm 内")
        if not row:
            raise ValueError("每个目标点至少要有一项有效指令")
    return rows


def batch(rows, arms, held):
    """Convert absolute targets to the repository's world-axis EE delta protocol."""
    from scipy.spatial.transform import Rotation

    poses = state(arms)
    positions = {k: a.position_mm for k, a in arms.items()}
    rotations = {k: Rotation.from_quat(a.quaternion_xyzw) for k, a in arms.items()}
    gaps = {k: a.carriage_mm for k, a in arms.items()}
    desired = held.copy()
    steps = []
    for row in rows:
        step = {}
        for side, pose in poses.items():
            cmds = []
            values = row.get(side, [None] * 7)
            for i, x in enumerate(values):
                if x is not None:
                    pose[i] = x
            if any(v is not None for v in values[:3]):
                new = [
                    positions[side][i] if v is None else v
                    for i, v in enumerate(values[:3])
                ]
                for axis, a, b in zip("xyz", positions[side], new):
                    if abs(b - a) > 1e-6:
                        cmds.append(ParsedCommand("move", axis, b - a, "mm"))
                positions[side] = new
            if any(v is not None for v in values[3:6]):
                new = Rotation.from_euler("xyz", pose[3:6], degrees=True)
                angles = (new * rotations[side].inv()).as_euler("xyz", degrees=True)
                for axis, v in zip(("roll", "pitch", "yaw"), angles):
                    if abs(v) > 1e-6:
                        cmds.append(ParsedCommand("rotate", axis, float(v), "deg"))
                rotations[side] = new
            if values[6] is not None:
                desired[side] = values[6]
            if side in desired:
                cmds.append(
                    ParsedCommand("grip", None, desired[side] - gaps[side], "mm")
                )
                gaps[side] = desired[side]
            step[side] = tuple(cmds) or (ParsedCommand("wait", None, 0, ""),)
        steps.append(step)
    return ActionBatch(json.dumps(rows), None, tuple(steps)), desired


def summary(rows):
    names = {"left": "左臂", "right": "右臂"}
    return (
        "、".join(names.get(s, s) for s in sorted(set().union(*rows)))
        + f" · {len(rows)} 个目标点"
    )


def tabletop(worker, mounts=None):
    """Public RGB-D measurements. No goal, grasp or waypoints are supplied."""
    import numpy as np
    from r2s2r.policies.code_policy.classical import (
        detect_hollow_container,
        detect_tabletop_items,
        fit_tilted_table_plane,
        mask_robot_points,
        unproject_rgbd_to_world,
    )

    info = worker.env.task_info()
    roi = info["task"]["workspace_roi"]
    obs = worker.obs
    from . import cameras

    mounts = cameras.layout(obs) if mounts is None else mounts
    fixed = (cameras.read(obs, k) for k, m in mounts.items() if m == "fixed")
    cam = next((c for c in fixed if cameras.rgbd(c)), None)
    if cam is None:
        return "当前无已标定的固定 RGB-D 视角，桌面坐标估计不可用"
    pts, lab = unproject_rgbd_to_world(
        cam.depth_m, cam.rgb, cam.K, cam.T_world_optical, z_min=0.10, z_max=2.2
    )
    low, high = np.array([roi["x_m"], roi["y_m"]]).T
    links = np.vstack(
        [kin.link_positions(obs.q_pos[side]) for side, kin in worker.kin.items()]
    )
    keep = np.all((pts[:, :2] >= low) & (pts[:, :2] <= high), axis=1)
    pts, lab = pts[keep], lab[keep]
    keep = mask_robot_points(pts, links, radius_m=0.068)
    pts, lab = pts[keep], lab[keep]
    plane = fit_tilted_table_plane(pts, nominal_z=roi["table_nominal_z_m"])

    def mm(v):
        return np.rint(np.array(v) * 1000).astype(int).tolist()

    hints = [f"桌面范围 xy 从{mm(low)}至{mm(high)}"]
    if plane is not None:
        basket = None
        for spec in info["assets"].get("containers", []):
            basket = detect_hollow_container(
                pts,
                plane,
                nominal_length_m=spec["outer_length_m"],
                nominal_width_m=spec["outer_width_m"],
                nominal_height_m=spec["height_m"],
                cached_bin=None,
            )
            if basket:
                hints.append(
                    f"容器中心xy {mm(basket.center_xy)}，长宽及沿高 {mm([basket.length_m, basket.width_m, basket.rim_z_m])}，长轴方位 {np.degrees(basket.yaw_rad):.0f}°"
                )
        for item in detect_tabletop_items(pts, lab, plane, container=basket):
            hints.append(
                f"物体中心xy {mm(item.center_xy)}，长宽高 {mm([item.long_m, item.short_m, item.height_m])}"
            )
    return "；".join(hints)
