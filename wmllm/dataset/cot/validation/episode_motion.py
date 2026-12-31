"""Measured hand-level findings. Never use control targets as observed motion."""

import math
import re

from ..core.contracts import FINEART_APERTURE_GRADES, classify_fineart_aperture_grade

UP = re.compile(
    r"\b(?:up(?:wards?)?|lift(?:s|ed|ing)?|rais(?:e[sd]?|ing)|ascend(?:s|ed|ing)?|ris(?:es?|ing)|rose)\b",
    re.IGNORECASE,
)
DOWN = re.compile(
    r"\b(?:down(?:wards?)?|(?:lower|descend)(?:s|ed|ing)?|dip(?:s|ped|ping)?|sink(?:s|ing)?)\b",
    re.IGNORECASE,
)
_NON_TRAVEL = re.compile(
    r"\b(?:(?:the|its|a|an|this|that) (?:lower|upper)|(?:facing|faces|pointing|oriented|angled|tilted|aimed) (?:straight |directly |slightly )?(?:up|down)(?:wards?)?|up to|close up|line[sd]? up)\b",
    re.IGNORECASE,
)
# These words name a destination or a pose, not a vertical movement.
_NOMINAL = re.compile(
    r"\b(?:(?:the|a|this|that|its|towards?|into|near|above|over|inside|beside)"
    r"(?:\s+(?:the|a|kitchen|metal|stainless|steel|left|right|white|empty)){0,4}\s+sink"
    r"|sink\s+(?:basin|rim|edge|drain))\b",
    re.IGNORECASE,
)
_HEDGE = re.compile(
    r"\b(?:possibly|perhaps|might|may|appears? to|seems? to|not|never|without|no)"
    r"(?:\s+(?!(?:but|and|then)\b)\w+){0,2}\s+$",
    re.IGNORECASE,
)
_SMALL = re.compile(
    r"\b(?:slight(?:ly)?|small|minor|tiny|subtle|brief(?:ly)?|shallow|a little)\b",
    re.IGNORECASE,
)


def _uncertain_reverse(text, match, main, distance):
    """A measured small correction can coexist with the dominant direction."""
    before, after = text[: match.start()], text[match.end() :]
    if _HEDGE.search(before):
        return True
    if not distance or not main.search(text):
        return False
    # Keep the qualifier local. "Rises slightly then descends sharply" still
    # contradicts a trace that only rises.
    left = re.split(
        r"[.,;]|\b(?:then|before|after|while|but)\b", before, flags=re.IGNORECASE
    )[-1]
    return bool(
        (_SMALL.search(" ".join(left.split()[-3:])) and not main.search(left))
        or _SMALL.match(after.lstrip())
        or re.search(
            r"\b(?:slight|small|minor|tiny|shallow)(?: initial| final)?\s+$",
            before,
            re.IGNORECASE,
        )
    )


GRADES = tuple(g.replace("_", " ") for g in FINEART_APERTURE_GRADES)
HAND = r"(?:gripper|hand|jaws?|fingertips?|fingers?|tips?|pads?)"
_ALIASES = {
    "almost closed": GRADES[0],
    "partially open": GRADES[2],
    "wide open": GRADES[3],
    "widely separated": GRADES[3],
    "almost fully open": GRADES[4],
    "fully open": "fully open",
}
GRADE = re.compile(r"\b(?:" + "|".join((*GRADES, *_ALIASES)) + r")\b", re.IGNORECASE)


def aperture_claim(text, mm):
    if mm < 0:
        return None
    expected = classify_fineart_aperture_grade(mm).replace("_", " ")
    for m in GRADE.finditer(text):
        left, right = text[: m.start()], text[m.end() :]
        if not (
            re.search(
                rf"(?:^|[.;]\s*|\b{HAND} (?:(?:is|are|remains?|stays?|held) )?)$",
                left,
                re.IGNORECASE,
            )
            or (
                re.search(r"(?:with |,\s*)$", left, re.IGNORECASE)
                and re.match(rf" {HAND}\b", right, re.IGNORECASE)
            )
        ):
            continue
        if not re.match(
            rf"\s*(?:$|[.,;]|(?:{HAND}|and|with|over|above|around|below|beside|at|near|on|in|to|by|across|outside|under|just|clear|without|hovering|behind|against|inside|between|alongside|but)\b)",
            right,
            re.IGNORECASE,
        ):
            continue
        if _ALIASES.get(m[0].lower(), m[0].lower()) != expected:
            return m, expected
    return None


def strongest_leg(values, sign):
    low = 0
    best = (0, 0, 0)
    for i, value in enumerate(values):
        delta = sign * (value - values[low])
        if delta < 0:
            low = i
        elif delta > best[0]:
            best = delta, low, i
    return best


def vertical_motion(packet, action, arm):
    if (
        packet.profile.config["position_field"] != "position_mm"
        or arm not in packet.profile.embodiment["arms"]
    ):
        return None
    lo, hi = action["start"], min(packet.n - 1, action["end"])
    z = [row["state"][arm]["position_mm"][2] for row in packet.trajectory[lo : hi + 1]]
    up, down = strongest_leg(z, 1), strongest_leg(z, -1)
    limits = packet.profile.config["motion"]
    vertical, reverse = limits.get("vertical_mm", 15), limits.get("reverse_mm", 5)
    for regime, main, minor in (("descends_only", down, up), ("rises_only", up, down)):
        if main[0] > vertical and minor[0] < reverse:
            return regime, minor, z
    return None


def motion_findings(packet, draft, *, legacy=False):
    emb = packet.profile.embodiment
    calibrated = emb["calibrated_aperture"]
    limits = packet.profile.config["motion"]
    if calibrated:
        for key, state in draft["states"].items():
            for arm in emb["arms"]:
                t = int(key)
                mm = packet.trajectory[t]["state"][arm]["carriage_mm"]
                claim = aperture_claim(state[arm], mm)
                if claim:
                    yield {
                        "rule": "state_aperture_review",
                        "severity": "warning",
                        "frame": t,
                        "arm": arm,
                        "path": f'states["{t}"].{arm}',
                        "expected": claim[1],
                        "carriage_mm": mm,
                    }
    if packet.profile.config["position_field"] != "position_mm":
        return
    for i, action in enumerate(draft["actions"]):
        s, o = action["start"], min(packet.n - 1, action["end"])
        for arm in emb["arms"]:
            field = f"motion.{arm}"
            address = {
                "action_index": i,
                "arm": arm,
                "field": field,
                "path": f"actions[{i}].{field}",
            }
            text = _NON_TRAVEL.sub(" ", action["motion"][arm])
            if not legacy:
                text = _NOMINAL.sub(" ", text)
            poses = [r["state"][arm] for r in packet.trajectory[s : o + 1]]
            z = [p["position_mm"][2] for p in poses]
            g = [p["carriage_mm" if calibrated else "relative_opening"] for p in poses]
            regime = vertical_motion(packet, action, arm)
            main, opposite = (
                (DOWN, UP) if regime and regime[0] == "descends_only" else (UP, DOWN)
            )
            if regime and opposite.search(text):
                uncertain = not legacy and all(
                    _uncertain_reverse(text, match, main, regime[1][0])
                    for match in opposite.finditer(text)
                )
                yield dict(
                    **address,
                    rule="kinematic_z_direction",
                    severity="warning" if uncertain else "error",
                    regime=regime[0],
                    reverse_mm=regime[1][0],
                )
            elif UP.search(text) and DOWN.search(text):
                up_first = UP.search(text).start() < DOWN.search(text).start()
                if re.search(r"\bafter\b", text, re.IGNORECASE):
                    up_first = not up_first
                excursion = max(z) - z[-1] if up_first else z[-1] - min(z)
                if excursion < limits.get("reverse_mm", 5) and strongest_leg(
                    z, 1 if up_first else -1
                )[0] > limits.get("vertical_mm", 15):
                    yield dict(
                        **address, rule="kinematic_z_sequence", severity="warning"
                    )
            displacement = max(
                math.dist(poses[0]["position_mm"], p["position_mm"]) for p in poses
            )
            if (
                displacement < limits["stationary_mm"]
                and max(g) - min(g) < limits["stationary_grip"]
                and re.search(
                    r"\b(?:moves?|moving|shifts?|reaches|rises|descends|opens|closes|narrows|widens)\b",
                    text,
                    re.IGNORECASE,
                )
                and not re.search(
                    r"\b(?:not|never|stationary|still|without)\b", text, re.IGNORECASE
                )
            ):
                yield dict(
                    **address,
                    rule="kinematic_active_claim_when_stationary",
                    severity="warning",
                )
            opening = re.search(
                r"\b(?:opens|opening up|widens|widening)\b", text, re.IGNORECASE
            )
            closing = re.search(
                r"\b(?:closes|closing|narrows|narrowing)\b", text, re.IGNORECASE
            )
            if (opening and strongest_leg(g, 1)[0] < limits["actor_grip"]) or (
                closing and strongest_leg(g, -1)[0] < limits["actor_grip"]
            ):
                yield dict(**address, rule="kinematic_grip_review", severity="warning")
