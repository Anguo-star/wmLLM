"""Deterministic PiPER task generation. No simulator or mesh imports here."""

import itertools
import json
import math
import random
from hashlib import sha256
from pathlib import Path

from . import runtime


def split_grid(plan, rng):
    """One complete split per diagonal keeps both axis histograms identical."""
    xs, ys, outer = (plan[k] for k in ("x_mm", "y_mm", "shift_x_mm"))
    if len(xs) % 4 or len(ys) % 4 or any(min(xs) <= x <= max(xs) for x in outer):
        raise ValueError("Use multiples of four per axis and disjoint extrapolation offsets")
    xs, ys = sorted(xs), sorted(ys)
    order = ["train", "train", "validation", "test"]
    rng.shuffle(order)
    cells = [(x, y, order[(i + j) % 4]) for i, x in enumerate(xs) for j, y in enumerate(ys)]
    cells.extend((x, y, "shift") for x, y in itertools.product(outer, ys))
    rng.shuffle(cells)
    return cells


def layouts(public, plan):
    """Keep a whole spatial cell together across products and mirrored arms."""
    contact = plan["contact_time_ms"]
    if type(contact) not in (float, int) or not math.isfinite(contact) or contact < 2:
        raise ValueError("Expected contact_time_ms >= twice the 1 ms physics step")
    axes = ["x_mm", "y_mm"]
    if "shift_x_mm" in plan:
        axes.append("shift_x_mm")
    for name in (*axes, "yaw_deg", "mass_scale", "friction_scale"):
        values = plan[name]
        if (
            not isinstance(values, list)
            or not values
            or not all(type(x) in (float, int) and math.isfinite(x) for x in values)
        ):
            raise ValueError(f"Expected finite numbers for {name}")
        if name in axes:
            if len(set(values)) != len(values):
                raise ValueError(f"Duplicate {name} offsets")
        elif len(values) != 2 or values[0] > values[1] or (name.endswith("scale") and values[0] <= 0):
            raise ValueError(f"Invalid range for {name}")
    first = plan.get("first_seed", 10001)
    if type(plan["seed"]) is not int or type(first) is not int or first < 1:
        raise ValueError("Expected integer seeds")
    rng = random.Random(plan["seed"])
    if "shift_x_mm" in plan:
        cells = split_grid(plan, rng)
    else:
        grid = list(itertools.product(plan["x_mm"], plan["y_mm"]))
        every = plan["validation_every"]
        if type(every) is not int or not 2 <= every <= len(grid):
            raise ValueError("Need training and validation cells")
        rng.shuffle(grid)
        cells = [(x, y, "validation" if i % every == 0 else "train") for i, (x, y) in enumerate(grid, 1)]
    cases = []
    for dx, dy, split in cells:
        for base in public["cases"]:
            x, y = base["item_xy_m"]
            side = base["side"]
            xy = [round(x + (dx if side == "right" else -dx) / 1000, 7), round(y + dy / 1000, 7)]
            case = {
                **base,
                "seed": first + len(cases),
                "partition": split,
                "contact_time_ms": contact,
                "item_xy_m": xy,
                "item_yaw_deg": round(rng.uniform(*plan["yaw_deg"]), 6),
                "perturbation": {
                    k: round(rng.uniform(*plan[k]), 6) for k in ("mass_scale", "friction_scale")
                },
            }
            if "shift_x_mm" in plan:
                case["offset_mm"] = [dx, dy]
            case["case_id"] = base["case_id"] + "-" + digest(case)[:16]
            cases.append(case)
    keys = {(c["product"], *c["item_xy_m"]) for c in cases}
    if len(keys) != len(cases):
        raise ValueError("Two generated cases share a starting position for the same product")
    return {**public, "cases": cases}


def digest(data):
    return sha256(encode(data)).hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def batch_path(key: str) -> Path:
    if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Expected a batch SHA-256")
    return runtime() / "assets/inspatio/batches" / f"{key}.json"


def bind_manifest(contract, path, manifest):
    """Use the native reader and checksum checks. Never edit the installed package."""
    ev = contract["evaluation"]
    ev["dev_case_manifest"] = str(path.resolve())
    ev["dev_case_sha256"] = digest(manifest)
    ev["dev_regimes"] = {}
    for case in manifest["cases"]:
        ev["dev_regimes"].setdefault(case["regime"], []).append(case["seed"])
