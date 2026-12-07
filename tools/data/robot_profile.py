"""Load versioned robot profiles and apply exact decimal encoding rules.

Profiles describe representable data, not verified mechanical accuracy.
"""

import hashlib
import json
import re
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

PROTOCOL_ID = "ee_delta_mm_deg_v3"
ROOT = Path(__file__).resolve().parents[2]
FINEART_TROSSEN_CONFIG = ROOT / "configs/protocols/action" / PROTOCOL_ID / "fineart_trossen"
DEFAULT_PROFILE_PATH = FINEART_TROSSEN_CONFIG / "action_profile_v1.json"
DEFAULT_GEOMETRY_LOCK_PATH = FINEART_TROSSEN_CONFIG / "geometry.lock.json"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def strict_json(text):
    return json.loads(
        text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant
    )


def decimal(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not a numeric action value")
    try:
        number = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("Invalid numeric action value") from error
    if not number.is_finite():
        raise ValueError("Non-finite numeric action value")
    return number


def is_on_grid(value, quantum):
    """Exact multiple check, including non-power-of-ten grids such as 0.25."""
    return Fraction(decimal(value)) % Fraction(decimal(quantum)) == 0


def validate_profile(profile):
    if (
        profile["schema_version"] != 1
        or profile["protocol_id"] != PROTOCOL_ID
        or profile["units"] != {"length": "mm", "angle": "deg", "time": "s"}
        or profile["rounding"] != "half_even"
    ):
        raise ValueError("Unsupported protocol, units or rounding rule")
    for field in ("profile_id", "encoding_profile_id"):
        if not re.fullmatch(r"[a-z][a-z0-9_]*_v[1-9][0-9]*", profile[field]):
            raise ValueError("Profiles require explicit versioned identifiers")
    if set(profile["actions"]) != {"rotate", "move", "grip"}:
        raise ValueError("This protocol supports rotate/move/grip/wait")
    for kind, unit in (("rotate", "deg"), ("move", "mm"), ("grip", "mm")):
        if profile["actions"][kind]["unit"] != unit:
            raise ValueError("Action units differ from the protocol")
    if set(profile["state_encoding"]) != {"position_mm", "quaternion_xyzw"}:
        raise ValueError("Unexpected state encoding")
    for spec in [*profile["actions"].values(), *profile["state_encoding"].values()]:
        q, digits = decimal(spec["quantum"]), spec["decimals"]
        if (
            type(digits) is not int
            or not 1 <= digits <= 9
            or q <= 0
            or q * 10**digits != (q * 10**digits).to_integral_value()
        ):
            raise ValueError("Precision must represent a positive quantum exactly")
    if not isinstance(profile["effectors"], dict) or not profile["effectors"]:
        raise ValueError("At least one named effector is required")
    for name, effector in profile["effectors"].items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError("Invalid effector name")
        if not set(effector["commands"]) <= {"rotate", "move", "grip", "wait"}:
            raise ValueError("Unknown effector capability")
        if "grip" in effector["commands"]:
            g = effector["gripper"]
            lo, hi = map(decimal, g["range_mm"])
            if (
                g["coordinate"] not in {"single_carriage_displacement", "jaw_aperture"}
                or g["positive"] != "opening"
                or lo < 0
                or lo >= hi
                or not g["state_field"].endswith("_mm")
            ):
                raise ValueError("Invalid gripper coordinate or limits")
            q = decimal(profile["actions"]["grip"]["quantum"])
            if not is_on_grid(lo, q) or not is_on_grid(hi, q):
                raise ValueError("Gripper bounds must lie on its encoding grid")
    return profile


def load_profile(path=DEFAULT_PROFILE_PATH):
    return validate_profile(strict_json(Path(path).read_text()))


DEFAULT_PROFILE = load_profile()


def profile_payload(profile=DEFAULT_PROFILE):
    return json.dumps(profile, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def profile_hash(profile=DEFAULT_PROFILE):
    return hashlib.sha256(profile_payload(profile)).hexdigest()


def matches_profile_digest(payload, expected):
    if hashlib.sha256(payload).hexdigest() == expected:
        return True
    # The lock file's bytes and the action encoding did not change with its location.
    references = (
        json.dumps(DEFAULT_GEOMETRY_LOCK_PATH.relative_to(ROOT).as_posix()).encode(),
        b'"configs/nanoastra_baseline/fineart_geometry.lock.json"',
        b'"configs/robots/fineart/trossen_geometry.lock.json"',
    )
    source = next((reference for reference in references if reference in payload), None)
    return source is not None and any(
        hashlib.sha256(payload.replace(source, reference, 1)).hexdigest() == expected
        for reference in references
        if reference != source
    )


def profile_identity(profile=DEFAULT_PROFILE):
    return {
        key: profile[key]
        for key in ("protocol_id", "profile_id", "encoding_profile_id")
    }


def quantize(value, spec):
    """Round to an exact decimal grid; ties to even, signed zero normalized."""
    q = decimal(spec["quantum"])
    return ((decimal(value) / q).to_integral_value(rounding=ROUND_HALF_EVEN) * q) + 0


def gripper_spec(profile=DEFAULT_PROFILE, effector=None):
    return profile["effectors"][effector or next(iter(profile["effectors"]))]["gripper"]
