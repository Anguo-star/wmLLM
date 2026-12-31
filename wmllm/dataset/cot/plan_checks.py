"""Checks shared by the live CLI and offline validation of motion -> plan -> synthesize."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any


def _rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _key(row):
    return row["group"], row["episode_id"]


def _episode_settle_ceilings(
    root: Path,
) -> dict[tuple[str, Any], dict[int, int]] | None:
    """Resolve per-episode `end_frame -> max_settle_check_until_frame` ceilings from `episodes.jsonl` & `summary.json`."""
    ep_file = root / "episodes.jsonl"
    sum_file = root / "summary.json"
    if not ep_file.is_file():
        return None
    allow_idle = True
    if sum_file.is_file():
        rep = json.loads(sum_file.read_bytes())
        if "allow_idle_passive_settle" in rep:
            allow_idle = bool(rep["allow_idle_passive_settle"])
    ceilings: dict[tuple[str, Any], dict[int, int]] = {}
    for ep in _rows(ep_file):
        idle_map = (
            {
                int(r["start_frame"]): int(r["end_frame"])
                for r in ep.get("other_ranges", [])
                if r.get("kind") == "stationary_idle"
            }
            if allow_idle
            else {}
        )
        ceilings[_key(ep)] = idle_map
    return ceilings


def complete_plan_count(packets: Path, source: str) -> int:
    """Verify the entire plan before spending tokens. One packet per planned action."""
    if packets.name != "frames.jsonl":
        raise ValueError(
            "--complete-plan expects the plan step's <source>/frames.jsonl"
        )
    root = packets.parent
    report = json.loads((root / "summary.json").read_bytes())
    if (
        report["source"] != source
        or report["budget_stopped"]
        or report["quarantined_episodes"]
        or not report["episodes_planned"]
        or report["episodes_requested"] != report["episodes_planned"]
    ):
        raise ValueError("Incomplete global planning run or wrong source")
    allow_idle = (
        bool(report["allow_idle_passive_settle"])
        if "allow_idle_passive_settle" in report
        else True
    )
    expected = {}
    idle_end_by_ep: dict[tuple[str, Any], dict[int, int]] = {}
    for ep in _rows(root / "episodes.jsonl"):
        key = _key(ep)
        if key in expected or ep["source"] != source:
            raise ValueError(f"Duplicate or mismatched episode {key}")
        expected[key] = ep
        idle_end_by_ep[key] = (
            {
                int(r["start_frame"]): int(r["end_frame"])
                for r in ep.get("other_ranges", [])
                if r.get("kind") == "stationary_idle"
            }
            if allow_idle
            else {}
        )
    if len(expected) != report["episodes_planned"]:
        raise ValueError("Episode count disagrees with global plan")
    audits = list(_rows(root / "planning_audit.jsonl"))
    if (
        len(audits) != len(expected)
        or {_key(a) for a in audits} != expected.keys()
        or any(a["status"] != "planned" or a["source"] != source for a in audits)
    ):
        raise ValueError("Missing or invalid planning audit")
    ranges = {k: [] for k in expected}
    count = 0
    for f, s in itertools.zip_longest(_rows(packets), _rows(root / "segments.jsonl")):
        if not f or not s:
            raise ValueError("Mismatched plan and evidence packet counts")
        key = _key(f)
        if (
            key not in expected
            or _key(s) != key
            or f["source"] != source
            or s["source"] != source
            or f["action_index"] != s["action_index"]
            or s["action_index"] != len(ranges[key])
            or f["frame"] != s["start_frame"]
            or f["end_frame"] != s["action_end_frame"]
            or f["confirmed_frame"] != s["confirmed_frame"]
            or f["process_frames"] != s["process_frames"]
            or f["causal_lookback_frames"] != s["causal_lookback_frames"]
            or f["pre_state_lookback_frames"] != s["pre_state_lookback_frames"]
            or f["settle_check_until_frame"] != s["settle_check_until_frame"]
        ):
            raise ValueError(
                f"Out-of-order or mismatched planned action at row {count + 1}"
            )
        if not (
            0
            <= f["frame"]
            < f["end_frame"]
            <= f["confirmed_frame"]
            < expected[key]["length"]
        ):
            raise ValueError(f"Invalid planned action timestamps for {key}")
        max_settle = idle_end_by_ep[key].get(f["end_frame"], f["end_frame"])
        if not (
            f["confirmed_frame"]
            <= f["settle_check_until_frame"]
            <= min(max_settle, expected[key]["length"] - 1)
        ):
            raise ValueError(f"Invalid settle check for {key}")
        lookback = f["causal_lookback_frames"] + f["pre_state_lookback_frames"]
        process = f["process_frames"]
        if (
            any(not 0 <= t < f["frame"] for t in lookback)
            or not process
            or process != sorted(set(process))
            or process[0] != f["frame"]
            or process[-1] != f["end_frame"]
        ):
            raise ValueError(f"Invalid evidence timing for {key}")
        ranges[key].append((f["frame"], f["end_frame"]))
        count += 1
    for a in audits:
        key = _key(a)
        ep = expected[key]
        covered = ranges[key]
        if not covered or len(covered) != a["planned_semantic_segments"]:
            raise ValueError(f"Partial episode {key}")
        intervals = sorted(
            covered
            + [(r["start_frame"], r["end_frame"]) for r in ep.get("other_ranges", [])]
        )
        cursor = 0
        for start, end in intervals:
            if start != cursor or end <= start:
                raise ValueError(f"Timeline gap or overlap in {key} at {cursor}")
            cursor = end
        if cursor != ep["length"] - 1 or covered != sorted(covered):
            raise ValueError(f"Truncated or unordered timeline for {key}")
    if (
        count != report["planned_semantic_segments"]
        or count != report["f3_frame_packets"]
    ):
        raise ValueError("Action count disagrees with global plan")
    return count


def verify_plan_output(packets: Path, output: Path) -> int:
    """Require a one-to-one mapping of planned actions to exported candidates and non-overlapping confirmation bounds."""
    all_packets = list(_rows(packets))
    planned = {(*_key(f), f["action_index"]): f for f in all_packets}
    if len(planned) != len(all_packets):
        raise ValueError("Duplicate planned action keys in packets")
    ceilings = _episode_settle_ceilings(packets.parent)
    next_start_by_action: dict[tuple[str, Any, int], int] = {}
    for f in all_packets:
        ep_k = _key(f)
        nxt = planned.get((*ep_k, f["action_index"] + 1))
        if nxt is not None:
            next_start_by_action[(*ep_k, f["action_index"])] = int(nxt["frame"])

    seen_ids = set()
    for row in _rows(output / "cot_actions.jsonl"):
        key = (*_key(row["source"]), row["action_index"])
        packet = planned.pop(key, None)
        if not packet or row["record_id"] in seen_ids:
            raise ValueError(f"Duplicate or unexpected synthesized action {key}")
        seen_ids.add(row["record_id"])
        state, result = row["state_before"], row["result"]
        start, end = packet["frame"], packet["end_frame"]
        settle_until = packet.get("settle_check_until_frame", packet["confirmed_frame"])
        ep_k = (key[0], key[1])
        max_legal = settle_until
        if ceilings is not None and ep_k in ceilings:
            max_legal = ceilings[ep_k].get(end, end)
        if key in next_start_by_action:
            max_legal = min(max_legal, next_start_by_action[key])
        if not (end <= packet["confirmed_frame"] <= settle_until <= max_legal):
            raise ValueError(
                f"Settle or confirmation bound overlaps next range for {key}"
            )
        confirmed = result["confirmed_frame"]
        if (
            state["frame"] != start
            or row["action"]["start_frame"] != start
            or result["action_end_frame"] != end
            or not end <= confirmed <= settle_until
        ):
            raise ValueError(f"Action timestamp mismatch for {key}")
        for side, t in [(state, start), (result, confirmed)]:
            if not side["evidence"] or any(e["frame"] != t for e in side["evidence"]):
                raise ValueError(f"Evidence timestamp mismatch for {key}")
        if any(
            m["action_index"] >= row["action_index"] or m["confirmed_frame"] > start
            for m in state.get("prior_memory", ())
        ):
            raise ValueError(f"Future prior memory for {key}")
    if planned:
        raise ValueError(
            f"Missing {len(planned)} planned outputs, first missing {next(iter(planned))}"
        )
    return len(seen_ids)
