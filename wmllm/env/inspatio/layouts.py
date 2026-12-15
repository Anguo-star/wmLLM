"""Deterministic PiPER task generation. No simulator or mesh imports here."""

import itertools
import json
import math
import random
from hashlib import sha256
from pathlib import Path

from . import runtime


def layouts(public, plan):
    """Keep a whole spatial cell together across products and mirrored arms."""
    contact = plan["contact_time_ms"]
    if type(contact) not in (float, int) or not math.isfinite(contact) or contact < 2:
        raise ValueError("Expected contact_time_ms >= twice the 1 ms physics step")
    for name in ("x_mm", "y_mm", "yaw_deg", "mass_scale", "friction_scale"):
        values = plan[name]
        if (
            not isinstance(values, list)
            or not values
            or not all(type(x) in (float, int) and math.isfinite(x) for x in values)
        ):
            raise ValueError(f"Expected finite numbers for {name}")
        if name in ("x_mm", "y_mm"):
            if len(set(values)) != len(values):
                raise ValueError(f"Duplicate {name} offsets")
        elif len(values) != 2 or values[0] > values[1] or (name.endswith("scale") and values[0] <= 0):
            raise ValueError(f"Invalid range for {name}")
    cells = list(itertools.product(plan["x_mm"], plan["y_mm"]))
    every = plan["validation_every"]
    if type(every) is not int or not 2 <= every <= len(cells) or type(plan["seed"]) is not int:
        raise ValueError("Need an integer seed and at least one training and validation cell")
    rng = random.Random(plan["seed"])
    rng.shuffle(cells)
    cases = []
    for i, (dx, dy) in enumerate(cells, 1):
        split = "validation" if i % every == 0 else "train"
        for base in public["cases"]:
            x, y = base["item_xy_m"]
            side = base["side"]
            xy = [round(x + (dx if side == "right" else -dx) / 1000, 7), round(y + dy / 1000, 7)]
            case = {
                **base,
                "seed": 10001 + len(cases),
                "partition": split,
                "contact_time_ms": contact,
                "item_xy_m": xy,
                "item_yaw_deg": round(rng.uniform(*plan["yaw_deg"]), 6),
                "perturbation": {
                    k: round(rng.uniform(*plan[k]), 6) for k in ("mass_scale", "friction_scale")
                },
            }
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
