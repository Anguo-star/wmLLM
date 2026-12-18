"""Local response measurements on an isolated, disposable PiPER simulation."""

import base64
import hashlib
import io
import json
import math
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import uniform_filter
from scipy.signal import correlate
from scipy.spatial.transform import Rotation

from wmllm.api.types import ActionBatch, ParsedCommand
from wmllm.calibration import fit, probes

from . import cameras, motion

VERSION = 3
AXES = ("x", "y", "z", "roll", "pitch", "yaw", "grip")
STEPS = (10, 10, 10, 3, 3, 3, 5)
UNITS = dict(zip(AXES, ("mm", "mm", "mm", "deg", "deg", "deg", "mm")))
PROBES = [next(iter(c.items())) for c in probes(dict(zip(AXES, STEPS)))]
HOLDOUT = (5, -5, 5)
DIRECTIONS = dict(zip("xyz", HOLDOUT))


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
    return machine


def signature(worker):
    """Machine compatibility is independent of which views are currently available."""
    pose = motion.state({s: worker._arm(s) for s in worker.sides})
    payload = json.dumps(
        [VERSION, pose, _setup(worker)], sort_keys=True, allow_nan=False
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
    if not cameras.rgbd(cam) or min(cam.rgb.shape[:2]) < 133:
        return None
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


def _pair_image(before, after, ref, view):
    pair = Image.new("RGB", (640, 240))
    flow = view["flow"]
    for i, cam in enumerate((before, after)):
        frame = Image.fromarray(cam.rgb).copy()
        if flow is not None:
            x, y = ref[0] + view["start_px"] + np.asarray(flow) * i
            ImageDraw.Draw(frame).ellipse(
                (x - 14, y - 14, x + 14, y + 14), outline="#00d9ff", width=3
            )
        pair.paste(ImageOps.pad(frame, (320, 240)), (320 * i, 0))
    data = io.BytesIO()
    pair.save(data, "JPEG", quality=86)
    return base64.b64encode(data.getvalue()).decode("ascii")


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


def _candidates(worker, start, mounts):
    # Move away from joint stops, then toward the optical axis at a safe height.
    fixed = (
        cameras.read(worker.obs, k) for k, mount in mounts.items() if mount == "fixed"
    )
    camera = next(
        (cam.T_world_optical for cam in fixed if cameras.calibrated(cam)), None
    )
    lift = {
        s: [None, None, p[2] + 100, None, None, None, None] for s, p in start.items()
    }
    for pitch in (130, None) if camera is not None else ():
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
    for rows in _candidates(worker, start, cameras.layout(worker.obs, task)):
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
    view = row["views"].get(role)
    if not view:
        return None
    flow, expected = view["flow"], view["projection"]
    if flow is not None and expected is not None and np.dot(flow, expected) > 0:
        return flow
    return None


def _tested_directions(rows):
    return [p for p in rows if p["delta"] * DIRECTIONS.get(p["axis"], 0) > 0]


def _verify(rows, sample, views, repeats):
    """Convert PiPER measurements to named channels. Never pool cameras or units."""
    channels = dict(UNITS)
    tolerances = {
        "xyz": (AXES[:3], 2),
        "rotation": (AXES[3:6], 0.7),
        "gap": (["grip"], 1),
    }
    pixels = {name: (f"u/{name}", f"v/{name}") for name in views}
    for name, pair in pixels.items():
        channels.update(dict.fromkeys(pair, "px"))
        tolerances["image/" + name] = (pair, 3)

    def record(row):
        command = DIRECTIONS if row["axis"] == "check" else {row["axis"]: row["delta"]}
        response = {}
        if row["status"] == "ok":
            response.update(zip(AXES, row["actual"]))
            for name, pair in pixels.items():
                if (flow := _translation_flow(row, name)) is not None:
                    response.update(zip(pair, flow))
        return {"command": command, "response": response}

    result = fit(
        UNITS, channels, map(record, rows), map(record, [*repeats, sample]), tolerances
    )
    diagonal = result["checks"][-1]
    for row, repeat in zip(rows, repeats, strict=True):
        sign = "plus" if row["delta"] > 0 else "minus"
        row["verified"] = all(
            result["verified"][k][sign][row["axis"]] for k in ("xyz", "rotation", "gap")
        )
        row["repeat"] = repeat
    errors, visual = {}, {}
    for name in views:
        key = "image/" + name
        err = diagonal["errors"][key]
        errors[name] = round(err, 2) if err is not None else None
        visual[name] = diagonal["ok"][key] and all(
            result["verified"][key]["plus" if d > 0 else "minus"][axis]
            for axis, d in DIRECTIONS.items()
        )
    err = diagonal["errors"]["xyz"]
    return {
        "ok": all(diagonal["ok"][k] for k in ("xyz", "rotation", "gap")),
        "error_mm": round(err, 3) if err is not None else None,
        "visual": visual,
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
    pictures,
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
    frames = {name: cameras.read(worker.obs, name) for name in refs}
    outcome = worker.step(batch)
    end = outcome.observation.arms
    actual = _difference(observed.arms[side], end[side])
    row.update(ticks=outcome.executed_steps, actual=actual.round(3).tolist())
    for name, before in frames.items():
        checkpoint()
        after = cameras.read(worker.obs, name)
        ref, fixed, setup = refs[name]
        if not all(
            cameras.rgbd(cam)
            and cameras.matches(setup, cameras.describe(cam, setup["mount"], arms))
            for cam, arms in [(before, observed.arms), (after, end)]
        ):
            continue
        view = _visual(before, after, ref, observed.arms[side], end[side], fixed)
        row["views"][name] = view
        pictures[name] = _pair_image(before, after, ref, view)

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
        total = (2 * len(PROBES) + 1) * len(worker.sides)
        progress(0, total, "测量起始边界与相机视野")
        key = signature(worker)
        machine = _setup(worker)
        mounts = cameras.layout(worker.obs, task)
        setup = cameras.snapshot(worker.obs, mounts, initial.arms)
        rejected = _rejections(worker, checkpoint)
        progress(0, total, "试算并进入局部采样区")
        observed, target = _anchor(worker, task, initial, rejected, checkpoint)
        origin = observed.arms
        frames = {name: cameras.read(worker.obs, name) for name in mounts}
        arms, evidence = {}, []
        done = count = 0
        for side in worker.sides:
            refs = {
                name: (
                    _reference(frames[name], origin[side], mount == "fixed"),
                    mount == "fixed",
                    setup[name],
                )
                for name, mount in mounts.items()
                if mount in ("fixed", side)
            }
            rows = []
            for axis, delta in [
                *PROBES,
                *((a, d / 2) for a, d in PROBES),
                ("check", list(HOLDOUT)),
            ]:
                checkpoint()
                pictures = {}
                observed, row = _probe(
                    worker,
                    observed,
                    target,
                    origin,
                    refs,
                    side,
                    axis,
                    delta,
                    pictures,
                    checkpoint,
                )
                done += 1
                # Stream each completed motion. Keep only the original reference
                # pair per camera in the reusable profile and model replay.
                step = {
                    "side": side,
                    "axis": axis,
                    "delta": delta,
                    "actual": row["actual"],
                    "seconds": round(time.monotonic() - start, 2),
                    "views": {
                        k: {"flow": row["views"][k]["flow"], "image": image}
                        for k, image in pictures.items()
                    },
                }
                progress(done, total, step)
                if axis == "x" and delta == STEPS[0]:
                    for name, image in pictures.items():
                        evidence.append(
                            {
                                "side": side,
                                "view": name,
                                "image": image,
                                "caption": "X +10 mm 前 / 后 · "
                                + (
                                    "蓝圈标出跟踪到的纹理"
                                    if row["views"][name]["flow"] is not None
                                    else "未测得位移"
                                ),
                            }
                        )
                if axis != "check":
                    rows.append(row)
            rows, repeats = rows[: len(PROBES)], rows[len(PROBES) :]
            check = _verify(rows, row, refs, repeats)
            count += sum(q["verified"] for q in rows)
            arms[side] = {
                "start": motion.state(initial.arms)[side],
                "origin": motion.state(origin)[side],
                "initial_rejected": rejected[side],
                "probes": rows,
                "check": check,
            }
        checkpoint()
        verified = count == len(PROBES) * len(arms) and all(
            a["check"]["ok"]
            and a["check"]["visual"]
            and all(a["check"]["visual"].values())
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
            "quality": {
                "ok": count,
                "total": len(PROBES) * len(arms),
                "verified": verified,
            },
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


def readings(profile, arms, blocked=()):
    """Numeric inputs for generated programs. A gain is measured / signed request."""
    values = {}
    for side, data in profile["arms"].items():
        values[side + "_origin"] = list(data["origin"])
        if not data["check"]["ok"] or not _near(arms[side], data["origin"]):
            continue
        for name, sign in (("_plus", 1), ("_minus", -1)):
            gains = [None] * len(AXES)
            for row in data["probes"]:
                if (
                    (side, row["axis"], sign > 0) not in blocked
                    and row["verified"]
                    and row["status"] == "ok"
                    and sign * row["delta"] > 0
                ):
                    i = AXES.index(row["axis"])
                    gains[i] = round(row["actual"][i] / row["delta"], 3)
            values[side + name] = gains
    return values


def context(profile, arms, active=None, blocked=()):
    """Read-only, local hints for either model mode. No scene labels or actions."""
    values = readings(profile, arms, blocked)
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
            if any((side, p["axis"], p["delta"] > 0) in blocked for p in rows):
                lines.append(line)
                continue
            measured = [
                p["actual"][i] if p["verified"] and p["status"] == "ok" else None
                for i, p in enumerate(rows)
            ]
            line += f"基准 XYZ 分别指令 {[int(p['delta']) for p in rows]}mm，实测 {measured}mm。"
            for role, ok in check["visual"].items():
                if active is not None and role not in active:
                    continue
                if not ok or (
                    not local and profile["cameras"][role]["mount"] != "fixed"
                ):
                    continue
                flows = [
                    _translation_flow(p, role) if p["verified"] else None for p in rows
                ]
                line += f"{role} 对应纹理位移（右、下为正）{flows}px。"
        lines.append(line)
    return "\n".join(lines)


class Monitor:
    """Session-only validity checks. No probing, compensation or edits to the profile."""

    def __init__(self, profile, mounts):
        self.profile = profile
        self.mounts = mounts
        self.blocked = {}
        self.invalid = {}
        self.active = set()
        self.previous = None
        self.strikes = {}
        self.note = ""

    def observe(self, obs, arms, frame):
        if self.previous and self.previous[0] == obs.step:
            return
        self.active.clear()
        for name, mount in self.mounts.items():
            if name in self.invalid:
                continue
            cam = cameras.read(obs, name)
            if cam is None or name not in frame["images"]:
                continue
            ref = self.profile["cameras"].get(name)
            if not ref or not cameras.matches(ref, cameras.describe(cam, mount, arms)):
                self.invalid[name] = "缺少匹配的相机标定"
                continue
            if self.previous:
                _, old, images = self.previous
                moved = any(
                    mount in ("fixed", s)
                    and a["check"]["visual"].get(name)
                    and _near(old[s], a["origin"])
                    and math.dist(old[s].position_mm, arms[s].position_mm) > 4
                    for s, a in self.profile["arms"].items()
                )
                if moved and images.get(name) == frame["images"][name]:
                    self.invalid[name] = "运动后画面未变，疑似冻结"
                    continue
            if cameras.rgbd(cam):
                self.active.add(name)
        self.previous = (obs.step, arms.copy(), frame["images"].copy())

    def compare(self, batch, before, after, contacts):
        """Only compare an isolated, unloaded move with a measured direction."""
        from wmllm.api.protocol import compose_arm_step

        self.note = ""
        if any(k.startswith("arm_") or "_pad_" in k for k in contacts):
            self.note = "本轮有接触，跳过空载响应核验"
            return
        if len(batch.steps) != 1:
            return
        deltas = {
            s: _difference(before[s], compose_arm_step(before[s], cmds))
            for s, cmds in batch.steps[0].items()
        }
        moving = [
            (s, int(i))
            for s, d in deltas.items()
            for i in np.flatnonzero(np.abs(d) > 0.05)
        ]
        if len(moving) != 1:
            return
        side, i = moving[0]
        data = self.profile["arms"][side]
        d = deltas[side][i]
        if (
            not data["check"]["ok"]
            or not _near(before[side], data["origin"])
            or not STEPS[i] * 0.4 <= abs(d) <= STEPS[i]
        ):
            return
        row = data["probes"][2 * i + int(d < 0)]
        key = (side, AXES[i], d > 0)
        if not row["verified"] or key in self.blocked:
            return
        expected = np.array(row["actual"]) * (d / row["delta"])
        error = _difference(before[side], after[side]) - expected
        bad = (
            np.linalg.norm(error[:3]) > 2
            or np.linalg.norm(error[3:6]) > 0.7
            or abs(error[6]) > 1
        )
        self.strikes[key] = self.strikes.get(key, 0) + 1 if bad else 0
        label = side + " " + AXES[i] + ("+" if d > 0 else "−")
        self.note = label + (" 响应偏差超限" if bad else " 响应在复核范围内")
        if self.strikes[key] >= 2:
            self.blocked[key] = label

    def status(self):
        return "。".join(filter(None, (self.note, self.alerts())))

    def alerts(self):
        """Only changes that affect the operator's use of the calibration."""
        issues = []
        for k in self.mounts:
            if k not in self.active:
                issues.append(
                    k
                    + " "
                    + self.invalid.get(k, "缺帧或无可用深度")
                    + "，不引用像素读数"
                )
        if self.blocked:
            issues.append(
                "重复偏差，本局停用 "
                + "、".join(self.blocked.values())
                + " 的增益，建议重新标定"
            )
        return "。".join(issues)

    def values(self, arms):
        return readings(self.profile, arms, self.blocked)

    def context(self, arms):
        return (
            context(self.profile, arms, self.active, self.blocked)
            + "\n"
            + self.status()
        )
