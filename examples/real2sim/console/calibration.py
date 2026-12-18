"""Local response measurements on an isolated, disposable PiPER simulation."""

import base64
import hashlib
import io
import json
import math
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter
from scipy.signal import correlate
from scipy.spatial.transform import Rotation

from wmllm.api.types import ActionBatch, ParsedCommand

from . import motion

VERSION = 2
AXES = ("x", "y", "z", "roll", "pitch", "yaw", "grip")
STEPS = (10, 10, 10, 3, 3, 3, 5)
PROBES = [(a, sign * d) for a, d in zip(AXES, STEPS) for sign in (1, -1)]
HOLDOUT = (5, -5, 5)
DIRECTIONS = dict(zip("xyz", HOLDOUT))
VIEWS = ("front", "left_wrist", "right_wrist")


def _setup(worker):
    machine = {
        "robot": "PiPER",
        "control_hz": worker.hz,
        "opening_mm": [0, worker.opening],
        "joint_speed_rad_s": worker.hz * worker.max_delta,
        "grip_speed_mm_s": worker.hz * worker.grip_delta,
        "limits_deg": {
            s: np.degrees([kin.q_min, kin.q_max]).round(3).tolist()
            for s, kin in worker.kin.items()
        },
        "joints_deg": {
            s: np.degrees(worker.obs.q_pos[s]).round(4).tolist() for s in worker.sides
        },
    }
    cameras = {}
    for name in VIEWS:
        cam = worker.obs.get_camera(name)
        cameras[name] = {
            "size": list(cam.rgb.shape[1::-1]),
            "K": cam.K.tolist(),
            "T_world_optical": cam.T_world_optical.tolist(),
            "rgb_sha256": hashlib.sha256(cam.rgb.tobytes()).hexdigest(),
        }
    return machine, cameras


def signature(worker):
    """Compare public reset observations. Use the same cached frames as capture()."""
    pose = motion.state({s: worker._arm(s) for s in worker.sides})
    payload = json.dumps(
        [VERSION, pose, *_setup(worker)], sort_keys=True, allow_nan=False
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _difference(a, b):
    # Relative world rotation, independent of Euler branch cuts.
    turn = (
        Rotation.from_quat(b.quaternion_xyzw)
        * Rotation.from_quat(a.quaternion_xyzw).inv()
    )
    return np.r_[
        np.subtract(b.position_mm, a.position_mm),
        turn.as_rotvec(degrees=True),
        b.carriage_mm - a.carriage_mm,
    ]


def _project(cam, point_mm):
    t = cam.T_world_optical
    pixel = cam.K @ (t[:3, :3].T @ (np.asarray(point_mm) / 1000 - t[:3, 3]))
    if pixel[2] > 0 and np.isfinite(pixel).all():
        uv = pixel[:2] / pixel[2]
        if np.all(uv >= 0) and np.all(uv < cam.rgb.shape[1::-1]):
            return uv, pixel[2]
    return None, None


def _reference(cam, arm, front):
    """Track one textured patch by the tool in front, on the background at the wrist."""
    gray = cam.rgb.mean(axis=2, dtype=np.float32)
    h, w = gray.shape
    y, x = np.ogrid[:h, :w]
    # 37 px patch, search +/-48 px. The wrist exclusion also removes the fingers.
    mask = (x >= 66) & (x < w - 66) & (y >= 66) & (y < h - 66)
    depth = cam.depth_m
    if front:
        uv, z = _project(cam, arm.position_mm)
        if uv is None:
            return None
        mask &= (np.abs(depth - z) < 0.12) & (np.hypot(x - uv[0], y - uv[1]) < 85)
    else:
        mask &= (depth > 0.21) & np.isfinite(depth) & (y < h * 0.68)

    # Minimum eigenvalue of the local gradient tensor rejects flat patches and edges.
    dy, dx = np.gradient(gray)
    a, b, c = (uniform_filter(p, 9) for p in (dx * dx, dy * dy, dx * dy))
    score = np.where(mask, (a + b - np.hypot(a - b, 2 * c)) / 2, 0)
    v, u = np.unravel_index(score.argmax(), score.shape)
    if score[v, u] < 3:
        return None
    ray = np.linalg.solve(cam.K, [u, v, 1])
    world = cam.T_world_optical[:3] @ np.r_[ray * depth[v, u], 1]
    return np.array([u, v]), world * 1000, gray[v - 18 : v + 19, u - 18 : u + 19]


def _flow(rgb, ref):
    """Zero-mean normalized correlation, with no predicted motion in the search."""
    if ref is None:
        return None
    (u, v), _, patch = ref
    region = rgb[v - 66 : v + 67, u - 66 : u + 67].mean(axis=2, dtype=np.float32)
    if region.shape != (133, 133):
        return None
    pattern = patch - patch.mean()
    var = uniform_filter(region**2, 37) - uniform_filter(region, 37) ** 2
    norm = np.maximum(var[18:-18, 18:-18], 1) * np.sum(pattern**2) * pattern.size
    scores = correlate(region, pattern, mode="valid", method="fft") / np.sqrt(norm)
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    peak = scores[i, j]
    scores[max(0, i - 4) : i + 5, max(0, j - 4) : j + 5] = -1
    if peak < 0.8 or peak - scores.max() < 0.03 or 0 in (i, j) or 96 in (i, j):
        return None
    return [int(j) - 48, int(i) - 48]


def _visual(before, after, ref, start, end, front):
    # The front geometric pinching point can lie in empty space between fingers.
    # A wrist camera moves with its hand. Project the former scene point instead.
    projection = None
    if front:
        u, _ = _project(before, start.position_mm)
        v, _ = _project(after, end.position_mm)
    elif ref is not None:
        u, _ = _project(before, ref[1])
        v, _ = _project(after, ref[1])
    else:
        u = v = None
    if u is not None and v is not None:
        projection = (v - u).round(2).tolist()
    change = np.abs(after.rgb.astype(np.int16) - before.rgb).max(axis=2)
    # Both matches refer to the same patch. A small return offset is not motion.
    start_px, end_px = _flow(before.rgb, ref), _flow(after.rgb, ref)
    flow = None
    if start_px is not None and end_px is not None:
        flow = [b - a for a, b in zip(start_px, end_px)]
    return {
        "projection": projection,
        "flow": flow,
        "start_px": start_px,
        "changed_pct": round(100 * float(np.mean(change > 12)), 3),
    }


def _evidence(side, role, before, after, ref, view):
    pair = Image.new("RGB", (640, 240))
    flow = view["flow"]
    for i, cam in enumerate((before, after)):
        frame = Image.fromarray(cam.rgb).copy()
        if flow is not None:
            x, y = ref[0] + view["start_px"] + np.asarray(flow) * i
            ImageDraw.Draw(frame).ellipse(
                (x - 14, y - 14, x + 14, y + 14), outline="#00d9ff", width=3
            )
        pair.paste(frame.resize((320, 240)), (320 * i, 0))
    data = io.BytesIO()
    pair.save(data, "JPEG", quality=86)
    return {
        "side": side,
        "view": role,
        "caption": "X +10 mm 前 / 后 · "
        + (f"蓝圈纹理位移 {flow} px" if flow is not None else "无可靠纹理匹配"),
        "image": base64.b64encode(data.getvalue()).decode("ascii"),
    }


def _batch(sides, side, axis, delta):
    if axis == "check":
        commands = tuple(
            ParsedCommand("move", a, d, "mm") for a, d in zip("xyz", HOLDOUT)
        )
    elif axis == "grip":
        commands = (ParsedCommand("grip", None, delta, "mm"),)
    elif axis in AXES[:3]:
        commands = (ParsedCommand("move", axis, delta, "mm"),)
    else:
        commands = (ParsedCommand("rotate", axis, delta, "deg"),)
    wait = (ParsedCommand("wait", None, 0, ""),)
    return ActionBatch(
        "calibration", None, ({s: commands if s == side else wait for s in sides},)
    )


def _rejections(worker, checkpoint):
    rejected = {s: [] for s in worker.sides}
    for side in worker.sides:
        for axis, delta in PROBES:
            checkpoint()
            try:
                worker.preview(_batch(worker.sides, side, axis, delta))
            except ValueError:
                rejected[side].append(axis + ("+" if delta > 0 else "-"))
    return rejected


def _candidates(worker, start):
    # Move away from joint stops, then toward the optical axis at a safe height.
    camera = worker.obs.get_camera("front").T_world_optical
    lift = {
        s: [None, None, p[2] + 100, None, None, None, None] for s, p in start.items()
    }
    for pitch in (130, None):
        row = {}
        for side, p in start.items():
            optical = camera[:3, 3] * 1000
            axis = camera[:3, 2]
            z = p[2] + 85
            if axis[2] >= -0.01:
                break
            center = optical[:2] + axis[:2] * ((z - optical[2]) / axis[2])
            offset = np.clip(center - p[:2], [-125, -150], [125, 150])
            x, y = p[:2] + offset
            gap = p[6] if 6 <= p[6] <= worker.opening - 6 else worker.opening / 2
            row[side] = [float(x), float(y), z, p[3], pitch or p[4], p[5], gap]
        else:
            yield [lift, row]
    yield [lift]


def _anchor(worker, task, initial, rejected, checkpoint):
    """Prefer a visible interior pose. Never mistake a preview for a motion test."""
    start = motion.state(initial.arms)
    best = sum(map(len, rejected.values()))
    selected = []
    if best == 0:
        return initial, start
    for rows in _candidates(worker, start):
        checkpoint()
        worker.reset(task)
        worker.views = []
        batch, _ = motion.batch(rows, initial.arms, {})
        try:
            worker.preview(batch, path="ptp")
        except ValueError:
            continue
        moved = worker.step(batch, path="ptp").observation
        score = sum(map(len, _rejections(worker, checkpoint).values()))
        if score == 0:
            return moved, rows[-1] if len(rows) > 1 else motion.state(moved.arms)
        if score < best:
            best, selected = score, rows
    observed = worker.reset(task)
    worker.views = []
    if selected:
        batch, _ = motion.batch(selected, observed.arms, {})
        observed = worker.step(batch, path="ptp").observation
    return observed, motion.state(observed.arms)


def _translation_flow(row, role):
    """Use only independent image evidence consistent with the motion direction."""
    if row["status"] != "ok":
        return None
    view = row["views"][role]
    flow, expected = view["flow"], view["projection"]
    if flow is not None and expected is not None and np.dot(flow, expected) > 0:
        return flow
    return None


def _tested_directions(rows):
    return [p for p in rows if p["delta"] * DIRECTIONS.get(p["axis"], 0) > 0]


def _verify(rows, sample, side):
    """Predict the held-out diagonal using only the corresponding signed probes."""
    terms = _tested_directions(rows)
    errors = {"front": None, side + "_wrist": None}
    error = None
    if len(terms) == 3 and all(p["status"] == "ok" for p in [*terms, sample]):
        weights = [DIRECTIONS[p["axis"]] / p["delta"] for p in terms]
        predicted = np.dot(weights, [p["actual"][:3] for p in terms])
        error = round(math.dist(predicted, sample["actual"][:3]), 3)
        for role in errors:
            flows = [_translation_flow(p, role) for p in [*terms, sample]]
            if None not in flows:
                predicted = np.dot(weights, flows[:-1])
                errors[role] = round(math.dist(predicted, flows[-1]), 2)
    return {
        "ok": error is not None and error <= 2,
        "error_mm": error,
        "error_px": errors["front"],
        "visual": {k: v is not None and v <= 3 for k, v in errors.items()},
        "errors_px": errors,
        "sample": sample,
    }


def _probe(
    worker,
    observed,
    target,
    origin,
    refs,
    side,
    axis,
    delta,
    evidence,
    checkpoint,
):
    batch = _batch(worker.sides, side, axis, delta)
    row = {
        "axis": axis,
        "delta": delta,
        "status": "rejected",
        "ticks": 0,
        "actual": None,
        "views": {},
    }
    try:
        worker.preview(batch)
    except ValueError:
        return observed, row
    cameras = {name: worker.obs.get_camera(name) for name in refs}
    outcome = worker.step(batch)
    end = outcome.observation.arms
    actual = _difference(observed.arms[side], end[side])
    row.update(ticks=outcome.executed_steps, actual=actual.round(3).tolist())
    for name, before in cameras.items():
        checkpoint()
        after = worker.obs.get_camera(name)
        ref = refs[name]
        view = _visual(
            before, after, ref, observed.arms[side], end[side], name == "front"
        )
        row["views"][name] = view
        if axis == "x" and delta > 0 and name in ("front", side + "_wrist"):
            evidence.append(_evidence(side, name, before, after, ref, view))

    back, _ = motion.batch([{side: target[side]}], end, {})
    worker.preview(back)
    returned = worker.step(back).observation
    residual = _difference(origin[side], returned.arms[side])
    row["return_error"] = residual.round(3).tolist()
    if any(not _near_base(returned.arms[s], origin[s]) for s in origin):
        raise ValueError("回位偏差过大，标定已停止，原记录未更改")
    expected = np.zeros(7)
    if axis == "check":
        expected[:3] = HOLDOUT
    else:
        expected[AXES.index(axis)] = delta
    # Keep the raw sample even when cross-axis, idle-arm or return drift is excessive.
    idle = [_difference(origin[s], end[s]) for s in origin if s != side]
    ok = all(
        np.linalg.norm(d[:3]) <= 2 and np.linalg.norm(d[3:6]) <= 0.7 and abs(d[6]) <= 1
        for d in [actual - expected, residual, *idle]
    )
    row["status"] = "ok" if ok else "degraded"
    return returned, row


def run(task, progress, checkpoint):
    from wmllm.env.inspatio.trace import ContactTrace
    from wmllm.env.inspatio.worker import PiperWorker

    start = time.monotonic()
    steps = 0
    safety = ContactTrace()

    def on_tick(env, cmd, obs):
        nonlocal steps
        steps += 1
        checkpoint()
        # Existing safety monitor is an abort switch only. Never serialize contacts.
        safety(env, cmd, obs)
        if env._violations or any(
            k.startswith("arm_") or "_pad_" in k for k in safety.contacts
        ):
            raise RuntimeError("标定触发安全保护，已停止并丢弃副本")
        if obs.step >= worker.max_steps:
            raise RuntimeError("标定副本已耗尽可用时间")

    worker = PiperWorker(high_rate=True, on_tick=on_tick)
    try:
        checkpoint()
        initial = worker.reset(task)
        worker.views = []
        total = (len(PROBES) + 1) * len(worker.sides)
        progress(0, total, "测量起始边界与相机视野")
        key = signature(worker)
        machine, setup = _setup(worker)
        rejected = _rejections(worker, checkpoint)
        progress(0, total, "试算并进入局部采样区")
        observed, target = _anchor(worker, task, initial, rejected, checkpoint)
        origin = observed.arms
        cameras = {k: worker.obs.get_camera(k) for k in VIEWS}
        arms, evidence = {}, []
        done = count = 0
        for side in worker.sides:
            refs = {
                k: _reference(c, origin[side], k == "front") for k, c in cameras.items()
            }
            rows = []
            for axis, delta in [*PROBES, ("check", list(HOLDOUT))]:
                checkpoint()
                observed, row = _probe(
                    worker,
                    observed,
                    target,
                    origin,
                    refs,
                    side,
                    axis,
                    delta,
                    evidence,
                    checkpoint,
                )
                done += 1
                label = f"{axis} {delta:+}" if axis != "check" else "斜向复核"
                progress(done, total, f"{side} · {label}")
                if axis != "check":
                    rows.append(row)
                    count += row["status"] == "ok"
            arms[side] = {
                "start": motion.state(initial.arms)[side],
                "origin": motion.state(origin)[side],
                "initial_rejected": rejected[side],
                "probes": rows,
                "check": _verify(rows, row, side),
            }
        checkpoint()
        verified = count == len(PROBES) * len(arms) and all(
            a["check"]["ok"] and all(a["check"]["visual"].values())
            for a in arms.values()
        )
        return {
            "version": VERSION,
            "signature": key,
            "seconds": round(time.monotonic() - start, 2),
            "steps": steps,
            "machine": machine,
            "cameras": setup,
            "arms": arms,
            "evidence": evidence,
            "quality": {"ok": count, "total": total - len(arms), "verified": verified},
        }
    finally:
        worker.close()


def _near_base(arm, origin):
    delta = _difference(origin, arm)
    return (
        np.linalg.norm(delta[:3]) <= 1
        and np.linalg.norm(delta[3:6]) <= 0.35
        and abs(delta[6]) <= 0.5
    )


def _near(arm, pose):
    rotation = Rotation.from_quat(arm.quaternion_xyzw)
    baseline = Rotation.from_euler("xyz", pose[3:6], degrees=True)
    return (
        math.dist(arm.position_mm, pose[:3]) <= 10
        and math.degrees((rotation * baseline.inv()).magnitude()) <= 3
        and abs(arm.carriage_mm - pose[6]) <= 5
    )


def readings(profile, arms):
    """Numeric inputs for generated programs. A gain is measured / signed request."""
    values = {}
    for side, data in profile["arms"].items():
        values[side + "_origin"] = list(data["origin"])
        if not data["check"]["ok"] or not _near(arms[side], data["origin"]):
            continue
        for name, sign in (("_plus", 1), ("_minus", -1)):
            gains = [None] * len(AXES)
            for row in data["probes"]:
                if row["status"] == "ok" and sign * row["delta"] > 0:
                    i = AXES.index(row["axis"])
                    gains[i] = round(row["actual"][i] / row["delta"], 3)
            values[side + name] = gains
    return values


def context(profile, arms):
    """Read-only, local hints for either model mode. No scene labels or actions."""
    values = readings(profile, arms)
    lines = [
        "现场标定仅在基准附近 10mm、3°、开度差 5mm 内给实测增益。",
        "方向依次为世界 xyz、绕世界 XYZ 单轴旋转（非欧拉角差）、开度。",
    ]
    for side, data in profile["arms"].items():
        check = data["check"]
        line = f"{side} 基准 {data['origin']}。"
        if _near(arms[side], data["start"]) and data["initial_rejected"]:
            line += f"起点单轴试算被拒 {','.join(data['initial_rejected'])}。"
        if not check["ok"]:
            line += "控制复核未通过。"
        else:
            local = side + "_plus" in values
            if local:
                line += f"正/负实测增益 {values[side + '_plus']}/{values[side + '_minus']}。"
            else:
                line += f"斜向复核误差 {check['error_mm']}mm。以下为基准历史样本，当前越界，勿套用。"
            rows = _tested_directions(data["probes"])
            measured = [
                p["actual"][i] if p["status"] == "ok" else None
                for i, p in enumerate(rows)
            ]
            line += (
                f"基准 XYZ 分别指令 {[p['delta'] for p in rows]}mm，实测 {measured}mm。"
            )
            for role, ok in check["visual"].items():
                if not ok or (not local and role != "front"):
                    continue
                flows = [_translation_flow(p, role) for p in rows]
                line += f"{role} 对应纹理位移（右、下为正）{flows}px。"
        lines.append(line)
    return "\n".join(lines)
