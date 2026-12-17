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
