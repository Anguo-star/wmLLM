"""Local, signed response measurements. This module never operates a device."""

from __future__ import annotations

import math
from collections.abc import Iterator
from numbers import Real


def _label(value):
    return isinstance(value, str) and value.strip()


def _named(mapping, field):
    if not isinstance(mapping, dict) or not mapping or not all(map(_label, mapping)):
        raise ValueError(f"{field} must be a nonempty dict with named entries")


def _number(value):
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError("expected a finite number")


def probes(steps: dict[str, float]) -> Iterator[dict[str, float]]:
    """Plan positive and negative commands in axis order. Validate the whole plan first."""
    _named(steps, "steps")
    sizes = {axis: _number(step) for axis, step in steps.items()}
    if any(step <= 0 for step in sizes.values()):
        raise ValueError("probe steps must be positive")
    return ({axis: d} for axis, step in sizes.items() for d in (step, -step))


def _groups(tolerances, channels):
    _named(tolerances, "tolerances")
    groups = {}
    for group, spec in tolerances.items():
        if not isinstance(spec, (list, tuple)) or len(spec) != 2:
            raise ValueError(f"{group} needs channel names and an L2 error limit")
        names, limit = spec
        if (
            not isinstance(names, (list, tuple))
            or any(not _label(c) or c not in channels for c in names)
            or len(set(names)) != len(names)
            or len({channels[c] for c in names}) != 1
        ):
            raise ValueError(f"{group} needs distinct channels with the same unit")
        limit = _number(limit)
        if limit < 0:
            raise ValueError(f"{group} needs a nonnegative error limit")
        groups[group] = (names, limit)
    return groups


def _record(row, axes, channels):
    if not isinstance(row, dict) or row.keys() != {"command", "response"}:
        raise ValueError("expected a command and response")
    command, response = row["command"], row["response"]
    if not isinstance(command, dict) or command.keys() - axes.keys():
        raise ValueError("command must use declared axes")
    if not isinstance(response, dict) or response.keys() - channels.keys():
        raise ValueError("response must use declared channels")
    active = {a: d for a, x in command.items() if (d := _number(x)) != 0}
    if not active:
        raise ValueError("expected a nonzero command")
    measured = {
        c: None if response.get(c) is None else _number(response[c]) for c in channels
    }
    return active, measured


def _sign(delta):
    return "plus" if delta > 0 else "minus"


def fit(axes, channels, samples, holdouts, tolerances) -> dict:
    """Fit one local response per axis and sign from a common starting state.

    axes and channels map names to units. Each record has a sparse command
    dict and a response dict of measured deltas. Omitted command axes are
    idle. Missing or None responses are unknown. Pass at most one single-axis
    sample per sign. Gains are measured deltas divided by signed requests.

    tolerances maps group names to (channel names, maximum L2 error).
    verified[group][sign][axis] requires a smaller single-axis holdout and
    every holdout using that direction to pass for that group. Combined
    checks alone can hide cancelling errors. This describes the supplied
    measurements only. Callers establish provenance and local applicability.
    """
    for field, names in (("axes", axes), ("channels", channels)):
        _named(names, field)
        if not all(map(_label, names.values())):
            raise ValueError(f"{field} need units")
    groups = _groups(tolerances, channels)
    spans = {"plus": {}, "minus": {}}
    gains = {s: {a: dict.fromkeys(channels) for a in axes} for s in spans}
    for row in samples:
        command, response = _record(row, axes, channels)
        if len(command) != 1:
            raise ValueError("each sample must excite one axis")
        ((axis, d),) = command.items()
        sign = _sign(d)
        if axis in spans[sign]:
            raise ValueError(f"duplicate {sign} sample for {axis}")
        spans[sign][axis] = abs(d)
        for c, y in response.items():
            if y is not None:
                gains[sign][axis][c] = _number(y / d)

    checks = []
    for row in holdouts:
        command, response = _record(row, axes, channels)
        predicted = dict.fromkeys(channels)
        if all(abs(d) <= spans[_sign(d)].get(a, 0) for a, d in command.items()):
            terms = [(d, gains[_sign(d)][a]) for a, d in command.items()]
            for c in channels:
                if all(column[c] is not None for _, column in terms):
                    predicted[c] = _number(sum(d * col[c] for d, col in terms))
        errors, ok = {}, {}
        for group, (names, limit) in groups.items():
            observed = [response[c] for c in names]
            expected = [predicted[c] for c in names]
            error = None
            if None not in observed and None not in expected:
                error = _number(math.dist(observed, expected))
            errors[group] = error
            ok[group] = error is not None and error <= limit
        checks.append(
            {
                "command": command,
                "response": response,
                "predicted": predicted,
                "errors": errors,
                "ok": ok,
            }
        )

    verified = {g: {s: dict.fromkeys(axes, False) for s in spans} for g in groups}
    for sign, sizes in spans.items():
        for axis, size in sizes.items():
            uses = [
                r
                for r in checks
                if axis in r["command"] and _sign(r["command"][axis]) == sign
            ]
            if any(
                len(r["command"]) == 1 and abs(r["command"][axis]) < size for r in uses
            ):
                for group in groups:
                    verified[group][sign][axis] = all(r["ok"][group] for r in uses)
    return dict(
        axes=dict(axes),
        channels=dict(channels),
        **gains,
        checks=checks,
        verified=verified,
    )
