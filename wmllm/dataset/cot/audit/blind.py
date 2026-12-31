"""Anonymous two-channel evidence scoring. Supplemental diagnoses are never sampled errors."""

import random
from collections import Counter
from decimal import ROUND_CEILING, Decimal

from ..core.contracts import require, thaw
from ..core.schema import record_schema
from ..ingest.requests import episode_request
from ..ingest.sampling import history_frames
from ..ingest.vision import full_panel
from .facts import GRADES, GUIDE, TEXT, aperture_rule

ROLES = ("sealed", "proposal")


def select(episode, original, proposal, spec):
    original, proposal = thaw(original), thaw(proposal)
    a, b = original["actions"], proposal["actions"]
    require(
        len(a) == len(b)
        and original["states"].keys() == proposal["states"].keys()
        and all(
            (v["start"], v["end"], v.get("confirm"))
            == (w["start"], w["end"], w.get("confirm"))
            for v, w in zip(a, b)
        ),
        "Mismatched blind boundaries",
    )
    rate = spec.get("sample_rate", 0.1)
    require(type(rate) in (int, float) and 0 <= rate <= 1, "Invalid sample rate")
    count = max(
        int(bool(a)),
        int((Decimal(str(rate)) * len(a)).to_integral_value(rounding=ROUND_CEILING)),
    )
    sample = set(
        random.Random(f"{spec.get('seed', 20261223)}:{episode}").sample(
            range(len(a)), count
        )
    )
    states = {
        int(k) for k, v in original["states"].items() if v != proposal["states"][k]
    }
    changed = {i for i, v in enumerate(a) if v != b[i] or v["start"] in states}
    include = spec.get("include_all_changes", False)
    return {
        "sample": sorted(sample),
        "changed": sorted(changed),
        "extra": sorted(changed - sample) if include else [],
        "extra_states": sorted(states - {v["start"] for v in a}) if include else [],
    }


def majority(votes):
    require(votes and all(v in GRADES for v in votes), "Invalid votes")
    counts = Counter(votes)
    if counts["P0"] + counts["P1"] > len(votes) / 2:
        return "P0" if counts["P0"] > len(votes) / 2 else "P1"
    grade, n = counts.most_common(1)[0]
    return grade if n > len(votes) / 2 else "U"


def assess(packet, read_views, invoker, model, kind, frames, versions, *, key):
    start, end = frames[0], frames[-1]
    require(
        list(frames) == sorted(set(frames)) and 0 <= start <= end < packet.n,
        "Invalid blind frames",
    )
    times = frames if kind == "state" else range(start, end + 1)
    evidence = {
        "measured": {str(f): packet.trajectory[f]["state"] for f in times},
        "aperture_rule": aperture_rule(packet.profile),
    }
    images = [("full", f, full_panel(read_views(f), packet.profile)) for f in frames]
    changed = thaw(versions[0]) != thaw(versions[1])
    order = [0, 1] if changed else [0]
    random.Random(key).shuffle(order)
    votes, records = [], []
    question = (
        "Assess the current snapshot at the last image only. No future inference."
        if kind == "state"
        else "Verify trajectory, reversals, jaw motion, collateral effects, causes, outcome and memory during this interval."
    )
    for n in range(3):
        if n == 1:
            order.reverse()
        elif n == 2:
            random.Random("third-" + key).shuffle(order)
        mapping = dict(zip("AB", order))
        candidates = {letter: versions[i] for letter, i in mapping.items()}
        schema = record_schema(
            **{
                k: record_schema(
                    grade={"enum": list(GRADES)}, field=TEXT, evidence=TEXT
                )
                for k in mapping
            }
        )
        reply = episode_request(
            packet,
            invoker,
            model,
            "blind_" + kind,
            GUIDE
            + " Score each anonymous version independently by its worst grounded issue. "
            + question,
            dict(**evidence, versions=candidates),
            schema,
            images,
            scope=(key, n),
        )
        scores = {i: reply[k]["grade"] for k, i in mapping.items()}
        votes.append([scores[0], scores.get(1, scores[0])])
        records.append({"mapping": mapping, "ratings": reply})
        if (n == 0 and not changed and scores[0] == "OK") or (
            n == 1 and votes[0] == votes[1]
        ):
            break
    return {
        "frames": list(frames),
        "votes": records,
        "grades": {r: majority(v) for r, v in zip(ROLES, zip(*votes), strict=True)},
    }


def blind_review(packet, units, original, proposal, read_views, invoker, model):
    spec = packet.profile.config["blind_review"]
    selected = select(packet.episode, original, proposal, spec)
    spans = [s for u in units for s in u.spans]

    def grade(kind, t, i=None):
        if kind == "state":
            frames = sorted(history_frames(t, packet.fps))
            versions = [v["states"][str(t)] for v in (original, proposal)]
        else:
            frames = spans[i]["frames"]
            action = original["actions"][i]
            require(
                frames[0] == t and frames[-1] == min(packet.n - 1, action["end"]),
                "Wrong action evidence",
            )
            versions = [
                {
                    k: v
                    for k, v in d["actions"][i].items()
                    if k not in ("confirm", "process_frames", "start", "end")
                }
                for d in (original, proposal)
            ]
        return assess(
            packet,
            read_views,
            invoker,
            model,
            kind,
            frames,
            versions,
            key=f"{spec.get('seed', 20261223)}:{packet.episode}:{t}:{kind}",
        )

    actions = []
    for i in selected["sample"] + selected["extra"]:
        t = original["actions"][i]["start"]
        parts = {"state": grade("state", t), "action": grade("action", t, i)}
        grades = {
            r: min((v["grades"][r] for v in parts.values()), key=GRADES.index)
            for r in ROLES
        }
        actions.append(
            {
                "index": i,
                "sample": i in selected["sample"],
                "parts": parts,
                "grades": grades,
            }
        )
    states = [dict(frame=t, **grade("state", t)) for t in selected["extra_states"]]
    summary = {k: len(selected[k]) for k in ("sample", "extra", "extra_states")}
    summary["sample_grades"] = {
        r: {
            g: sum(a["sample"] and a["grades"][r] == g for a in actions) for g in GRADES
        }
        for r in ROLES
    }
    return {
        "episode": packet.episode,
        "policy": thaw(spec),
        "selection": selected,
        "actions": actions,
        "extra_states": states,
        "summary": summary,
    }
