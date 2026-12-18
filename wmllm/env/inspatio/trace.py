"""Optional PiPER contact history. No rendering or changes to MuJoCo stepping."""

# Geometry categories in the pinned PiPER backend. Combine arm and pad for impacts.
_PAIRS = {
    (1, 3): "arm_table",
    (2, 3): "arm_table",
    (1, 4): "arm_bin",
    (2, 4): "arm_bin",
    (1, 5): "arm_item",
    (2, 5): "pad_item",
    (3, 5): "item_table",
    (4, 5): "item_bin",
}


class ContactTrace:
    """Pass as PiperWorker(on_tick=...). Each interval includes both sampled endpoints."""

    def __init__(self):
        self.contacts = {}
        self.closed = {}
        self.impacts = {}
        self.touch = {}

    def __call__(self, env, cmd, obs):
        b = env._bundle
        for side, target in (cmd.gripper_targets or {}).items():
            self.closed[side] = self.closed.get(side, True) and float(target) == 0
        pads = {}
        for idx, (a, g) in enumerate(b.data.contact.geom):
            if a < 0 or g < 0:
                continue
            x, y = b.geom_cat[a], b.geom_cat[g]
            kind = _PAIRS.get((x, y) if x <= y else (y, x))
            if not kind:
                continue
            if (
                hasattr(b.data.contact, "efc_address")
                and b.data.contact.efc_address[idx] < 0
            ):
                continue
            if kind == "pad_item":
                side = b.geom_arm[a if x == 2 else g]
                hand = "left" if side == 0 else "right"
                kind = hand + "_" + kind
                # Count distinct pads, not multiple mesh contacts on one finger.
                pads.setdefault(hand, set()).add(a if x == 2 else g)
                if hasattr(obs, "gripper_pos"):
                    target_mm = 1000 * (cmd.gripper_targets or {}).get(
                        hand, obs.gripper_pos[hand]
                    )
                    self.touch[hand] = (
                        obs.step,
                        round(1000 * float(obs.gripper_pos[hand]), 1),
                        target_mm,
                    )
            if (
                kind.endswith("_bin")
                and hasattr(b, "model")
                and hasattr(b.data.contact, "pos")
            ):
                geom = g if y == 4 else a
                name = b.model.geom(geom).name
                pt = b.data.contact.pos[idx]
                z = (pt - b.data.xpos[b.bin_bid]) @ b.data.xmat[b.bin_bid].reshape(
                    3, 3
                )[:, 2]
                zone = (
                    "底部"
                    if "Floor" in name
                    else "上沿"
                    if z >= b.bin_rim_z - 0.005
                    else "侧壁"
                )
                body = "物体" if kind == "item_bin" else "手臂"
                label = body + "碰容器" + zone
                if label not in self.impacts:
                    self.impacts[label] = [round(float(x * 1000), 1) for x in pt]
                detail = self.contacts.setdefault(label, [])
                self._record(detail, obs.step)
            self._record(self.contacts.setdefault(kind, []), obs.step)

        for hand, touched in pads.items():
            if len(touched) == 2:
                self._record(self.contacts.setdefault(hand + "_both_pads", []), obs.step)

    @staticmethod
    def _record(spans, step):
        if spans and step <= spans[-1][1] + 1:
            spans[-1][1] = step
        else:
            spans.append([step, step])


class PlacementReview:
    """Judge after the run. No simulator poses or contacts are inputs to the planner."""

    def __init__(self, bundle, offset):
        self.goal = bundle.data.xpos[bundle.bin_bid, :2].copy() + offset
        self.min_up = 1.0
        self.carried = self.released = self.lost = False

    def sample(self, bundle, command):
        phase = command.metadata["phase"]
        self.min_up = min(self.min_up, bundle.data.xmat[bundle.item_bid, 8])
        if phase in ("carry", "lower"):
            self.carried = True
            pads = bundle.pad_gids[command.metadata["arm"]]
            if not any(
                (a in pads and g in bundle.item_gids)
                or (g in pads and a in bundle.item_gids)
                for a, g in bundle.data.contact.geom
            ):
                self.lost = True
        if phase == "release":
            self.released = True

    def result(self, bundle):
        import math

        def tilt(up):
            return math.degrees(math.acos(max(-1, min(1, up))))

        final = tilt(bundle.data.xmat[bundle.item_bid, 8])
        peak = max(final, tilt(self.min_up))
        error = 1000 * math.dist(self.goal, bundle.data.xipos[bundle.item_bid, :2])
        held = self.carried and not self.lost and self.released
        return {
            "held_until_release": held,
            "max_tilt_deg": round(peak, 2),
            "final_tilt_deg": round(final, 2),
            "error_mm": round(error, 2),
            "passed": held and peak <= 10 and final <= 5 and error <= 15,
        }


def describe_contacts(trace, hz):
    """Keep onset and last observed contact, including gaps, without inferring cause."""
    contacts = trace.contacts
    names = {
        "arm_bin": "手臂碰容器",
        "arm_table": "手臂碰桌面",
        "item_bin": "物体碰容器",
        "item_table": "物体碰桌面",
        "arm_item": "臂身碰物体",
        "left_pad_item": "左指接触物体",
        "right_pad_item": "右指接触物体",
        "left_both_pads": "左爪两侧同时接触",
        "right_both_pads": "右爪两侧同时接触",
    }
    entries = []
    for key, intervals in contacts.items():
        if not intervals:
            continue
        label = names.get(key, key)
        if key in ("arm_bin", "item_bin") and any(
            k.startswith(label) for k in trace.impacts
        ):
            continue
        spans = [str(a) if a == b else f"{a}–{b}" for a, b in intervals]
        if len(spans) > 6:
            spans = [*spans[:3], f"…共{len(spans)}段…", *spans[-3:]]
        point = f" 首次接触点{trace.impacts[key]} mm" if key in trace.impacts else ""
        entries.append((intervals[0][0], f"{label} 第{'、'.join(spans)}步{point}"))
    if not entries:
        return ""
    return f"{1000 / hz:g} ms/步，" + "；".join(s for _, s in sorted(entries))


def contact_changes(trace, last_touch, end, targets):
    """Carry contact state across decisions. A missing contact alone cannot prove a drop."""
    changes = []
    for side, hand in (("left", "左"), ("right", "右")):
        spans = trace.contacts.get(side + "_pad_item", [])
        if spans:
            last_touch[side] = trace.touch.get(side, (spans[-1][1], None, None))
        if side not in last_touch:
            continue
        last, gap_mm, command_mm = last_touch[side]
        if last == end:
            continue
        last_touch.pop(side)
        gap = (
            f"，当时开度 {gap_mm:g} mm、指令 {command_mm:g} mm"
            if gap_mm is not None
            else ""
        )
        target = targets.get(side)
        if target is not None and command_mm != target:
            gap += f"，末段指令 {target:g} mm"
        changes.append(
            f"{hand}指最后接触在第 {last} 步{gap}，此后至第 {end} 步未测到接触"
        )
    return "。".join(changes)


def evidence(worker, peak):
    """Measure final pose and stability without editing the live state."""
    import copy

    import mujoco as mj
    import numpy as np

    from .physics import bounds, surface

    b = worker.env._bundle
    item = b.item_bid
    xy = b.data.xipos[item, :2] * 1000
    points = surface(b)
    local = (points - b.data.xpos[b.bin_bid]) @ b.data.xmat[b.bin_bid].reshape(3, 3)
    extent = np.array([b.bin_inner_hx, b.bin_inner_hy]) + b.bin_wall_t
    outside = bool(
        np.any((local[:, :2].min(0) > extent) | (local[:, :2].max(0) < -extent))
    )
    inside = bounds(b)["inside"]
    on_table = any(
        (a in b.item_gids and g == b.table_gid)
        or (g in b.item_gids and a == b.table_gid)
        for a, g in b.data.contact.geom
    )
    where = (
        "篮内" if inside else "篮外桌面" if outside and on_table else "未确认支撑位置"
    )
    test = copy.copy(b.data)
    mj.mj_step(b.model, test, nstep=round(0.6 / b.model.opt.timestep))
    drift = 1000 * np.linalg.norm(test.xipos[item] - b.data.xipos[item])
    angle = np.degrees(np.arccos(np.clip(b.data.xmat[item, 8], -1.0, 1.0)))
    detail = (
        f"{where} · 实际中心 ({xy[0]:.0f}, {xy[1]:.0f}) mm · "
        f"最终倾角 {angle:.1f}° · 过程最大 {max(angle, peak):.1f}° · "
        f"继续仿真 0.6 秒漂移 {drift:.1f} mm"
    )
    return detail, round(float(angle), 1), xy
