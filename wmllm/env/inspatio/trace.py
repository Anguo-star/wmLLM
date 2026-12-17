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

    def __call__(self, env, cmd, obs):
        b = env._bundle
        for side, target in (cmd.gripper_targets or {}).items():
            self.closed[side] = self.closed.get(side, True) and float(target) == 0
        for a, g in b.data.contact.geom:
            if a < 0 or g < 0:
                continue
            x, y = b.geom_cat[a], b.geom_cat[g]
            kind = _PAIRS.get((x, y) if x <= y else (y, x))
            if not kind:
                continue
            if kind == "pad_item":
                side = b.geom_arm[a if x == 2 else g]
                kind = ("left_" if side == 0 else "right_") + kind
            spans = self.contacts.setdefault(kind, [])
            if spans and obs.step <= spans[-1][1] + 1:
                spans[-1][1] = obs.step
            else:
                spans.append([obs.step, obs.step])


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
