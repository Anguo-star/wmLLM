"""Join existing SPAR Fast segments and source dialogues. Never read or rewrite JPEG data."""

import argparse
import fcntl
import hashlib
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path

from wmllm.dataset.spar import (
    V3_FILES,
    V3_FORMAT,
    compact,
    safe_path,
    summary_paths,
    valid_subgoal,
    windows,
)
from wmllm.protocols.action_primitives import strict_json
from wmllm.protocols.robot_profile import (
    TASK_KINDS,
    conversion_matches,
    conversion_signature,
)


def _stage(message, task):
    """None means no update. An unusable explicit update cancels the previous stage."""
    text = message["content"]
    think, closed, _ = text.partition("</think>")
    if "Subtask:" not in think:
        return None
    start = message["supervised_from"]
    prefix, _, tail = think.partition("Subtask:")
    label, plan, _ = tail.partition("Action plan:")
    label = label.strip().rstrip(".").strip()
    if (not closed or not think.startswith("<think>") or not plan or think.count("Subtask:") != 1
            or think.count("Action plan:") != 1 or type(start) is not int or not 0 <= start <= len(prefix)
            or not valid_subgoal(task, label)):
        return ""
    return label


def annotate(doc, dialogue, stats):
    """Keep only global candidates, without using later stages to resolve an earlier turn."""
    keys = ("shard", "row", "doc", "source", "embodiment", "task_type")
    messages = dialogue["messages"]
    task = messages[0]["content"].partition("## TASK\n")[2].strip()
    if (len(messages) < 3 or any(doc[k] != dialogue[k] for k in keys) or doc["task"] != task or not task
            or [m["role"] for m in messages] != ["system"] + ["user", "assistant"] * (len(messages) // 2)):
        raise ValueError("Mismatched SPAR dialogue")
    turns = doc["turns"]
    first = _stage(messages[2], task)
    kind = doc["kind"]
    if not first:
        stats[f"{kind}/" + ("missing" if first is None else "duplicate_or_invalid")] += 1
        return
    stage = None
    segment = []
    for i, turn in enumerate(turns, start=turns[0]["index"]):
        if i < 0 or i != turn["index"] or 2 * i + 2 >= len(messages):
            raise ValueError("Non-adjacent SPAR turns")
        reply = messages[2 * i + 2]
        count = len(turn["names"])
        images = dialogue["images"][i * count:(i + 1) * count]
        if (turn["supervise"] is not (reply["supervised_from"] is not None)
                or [(f["offset"], f["length"]) for f in images] != [(p, n) for p, n, _ in turn["frames"]]):
            raise ValueError("Mismatched SPAR turn or mask")
        update = first if not i else _stage(reply, task)
        if update is not None:
            stage = update
        if stage:
            segment.append(dict(turn, subgoal=stage))
        elif segment:
            # Keep a masked successor's measured state only. windows() trims trailing masked actions.
            if not turn["supervise"]:
                segment.append(turn)
            yield dict(doc, turns=segment)
            segment = []
    if segment:
        yield dict(doc, turns=segment)


def _read(folder, info, name):
    path = safe_path(folder, name)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            yield strict_json(line)
    if digest.hexdigest() != info["sha256"][name]:
        raise ValueError(f"SPAR input digest mismatch: {path}")


def _stage_counts():
    return {key: Counter() for key in ("decision_points", "dialogues_at_4_stages", "interior_starts")}


def _count_stages(doc, counts):
    kind = doc["kind"]
    counts["decision_points"][kind] += sum(t["supervise"] for t in doc["turns"])
    counts["dialogues_at_4_stages"][kind] += sum(1 for _ in windows(doc, "control", 4, None))
    counts["interior_starts"][kind] += sum(1 for _ in windows(doc, "future_action", 4, None))


def _update_stage_counts(folder, info):
    """Upgrade the manifest under the builder lock without replacing any trajectory."""
    counts = _stage_counts()
    if all(isinstance(info.get(key), dict) for key in counts):
        return
    for name in V3_FILES:
        for doc in _read(folder, info, name):
            _count_stages(doc, counts)
    info.update(counts)
    marker = folder / "summary.json"
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".counts-") as work:
        staged = Path(work) / marker.name
        staged.write_text(compact(info) + "\n", encoding="utf-8")
        staged.replace(marker)


def compile_shard(fast, dialogues, report, raw, output=None):
    """Merge three ordered streams, including multiple segments of a single source document."""
    counts, segments, stats, views = Counter(), Counter(), Counter(rows=report["total_rows"]), Counter()
    stage_counts = _stage_counts()
    expected = _identity(fast.name)
    with ExitStack() as stack:
        streams = {Path(name).stem: _read(fast, report, name) for name in V3_FILES}
        heads = {k: next(stream, None) for k, stream in streams.items()}
        files = {k: stack.enter_context((output / f"{k}.jsonl").open("x", encoding="utf-8"))
                 for k in streams} if output else {}
        last = (-1, -1)
        for dialogue in _read(dialogues, raw, "dialogues.jsonl"):
            key = dialogue["row"], dialogue["doc"]
            if key <= last or dialogue["shard"] != fast.name:
                raise ValueError(f"Wrong SPAR dialogue identity: {key}")
            last = key
            kind = TASK_KINDS.get(dialogue["task_type"])
            while (doc := heads.get(kind)) is not None and (doc["row"], doc["doc"]) == key:
                if doc["kind"] != kind or (doc["source"], doc["embodiment"]) != expected:
                    raise ValueError("Wrong SPAR source or kind")
                counts[kind] += 1
                for labeled in annotate(doc, dialogue, stats):
                    if not any(t["supervise"] for t in labeled["turns"]):
                        continue
                    if output:
                        print(compact(labeled), file=files[kind])
                    segments[kind] += 1
                    _count_stages(labeled, stage_counts)
                    # Keep legacy block counts for readers of existing V3 manifests.
                    for view in ("control", "future_action"):
                        views[f"{kind}/{view}"] += sum(1 for _ in windows(labeled, view, 4, 3))
                heads[kind] = next(streams[kind], None)
        if any(heads.values()) or any(counts[k] != report["segments"][k] for k in streams):
            raise ValueError("Incomplete SPAR dialogue join")
    return {"input_segments": counts, "segments": segments, "stats": stats,
            **stage_counts,
            "views_at_4_turns_horizon_3": views}


def _identity(name):
    return tuple(name.split("_", 2)[2].split("__", 1))


def process(report_path, *, stats_only=False):
    fast = report_path.parent
    data, name = fast.parent.parent, fast.name
    dialogues = safe_path(data, "dialogues", name)
    source, tag = _identity(name)
    fast_bytes = report_path.read_bytes()
    raw_bytes = safe_path(dialogues, "summary.json").read_bytes()
    report, raw = strict_json(fast_bytes), strict_json(raw_bytes)
    if (report["format"] != "spar-fast-v1" or raw["format"] != "spar-dialogues-v1"
            or not conversion_matches(report, source, tag, name) or report["input"] != raw["input"]
            or report["source_documents"] != raw["source_documents"]
            or any(x["shard"] != name or x["total_rows"] != x["stats"]["rows"] or
                   x["total_rows"] != report["input"]["rows"] for x in (report, raw))):
        raise ValueError(f"Mismatched SPAR inputs: {name}")
    identity = {"format": V3_FORMAT, "shard": name, "source": source, "embodiment": tag,
                "conversion": conversion_signature(source, tag, name), "total_rows": report["total_rows"],
                "fast_manifest_sha256": hashlib.sha256(fast_bytes).hexdigest(),
                "dialogue_manifest_sha256": hashlib.sha256(raw_bytes).hexdigest()}
    if stats_only:
        return {**identity, **compile_shard(fast, dialogues, report, raw)}
    from tools.data.restore_spar import digest, publish

    final = safe_path(data, "v3", name)
    lock = safe_path(data, ".locks", f"v3-{name}.lock")
    lock.parent.mkdir(exist_ok=True)
    final.parent.mkdir(exist_ok=True)
    with lock.open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        marker = safe_path(final, "summary.json")
        if marker.exists():
            try:
                old = strict_json(marker.read_bytes())
            except ValueError:
                old = {}
            if (isinstance(old, dict) and all(old.get(k) == v for k, v in identity.items())
                    and all(isinstance(old.get(k), dict) for k in (
                        "stats", "input_segments", "segments", "views_at_4_turns_horizon_3", "sha256"))
                    and old["stats"].get("rows") == report["total_rows"]
                    and all(safe_path(final, f).is_file() and digest(final / f) == old["sha256"].get(f)
                            for f in V3_FILES)):
                _update_stage_counts(final, old)
                return dict(old, reused=True)
        with tempfile.TemporaryDirectory(dir=final.parent, prefix=f".{name}-") as work:
            stage = Path(work)
            result = compile_shard(fast, dialogues, report, raw, stage)
            summary = {**identity, **result, "sha256": {f: digest(stage / f) for f in V3_FILES}}
            (stage / "summary.json").write_text(compact(summary) + "\n", encoding="utf-8")
            publish(stage, final)
            return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Restored SPAR-SFT-RoboDesk root")
    parser.add_argument("--chunks", type=int, nargs="+", help="Restrict to these chunk indices")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stats-only", action="store_true", help="Count eligible decision points without writing files")
    args = parser.parse_args()
    reports = summary_paths(safe_path(args.data, "shards"))
    if args.chunks:
        reports = [p for p in reports if int(p.parent.name.split("_")[1]) in args.chunks]
        if len(reports) != len(set(args.chunks)):
            parser.error("Unknown chunk index")
    if not reports or args.workers < 1:
        parser.error("Expected completed shards and a positive worker count")
    totals = Counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(reports))) as pool:
        for result in pool.map(partial(process, stats_only=args.stats_only), reports):
            dialogues = result["dialogues_at_4_stages"]
            totals.update({"control/control": dialogues.get("control", 0),
                           "rotation/control": dialogues.get("rotation", 0),
                           "control/future_action": result["interior_starts"].get("control", 0)})
            print(compact(result), flush=True)
    print(compact({"chunks": len(reports), "total_windows": totals}))


if __name__ == "__main__":
    main()
