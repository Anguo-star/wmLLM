"""Read published episode indexes and completed runs. No frame decoding or collection."""

import json
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT = (
    Path(__file__).resolve().parents[3]
    / "configs/data/cot/distributions/pilot.yaml"
)


def published_tasks(datasets):
    result = []
    for name, episodes in datasets.items():
        counts = Counter(row["task"] for row in episodes)
        result.append(
            {
                "dataset": name,
                "episodes": len(episodes),
                "actions": sum(r["actions"] for r in episodes),
                "tasks": counts.most_common(),
            }
        )
    return result


def measured(path):
    """Index completed native runs once at write time, without returning model text."""
    evidence = defaultdict(Counter)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not row.get("question_id") or row.get("mode") == "reference":
                continue
            decision = row["decision"]
            counts = evidence[row["question_id"]]
            for field in ("observation", "expectation", "previous_check"):
                counts[field] += bool(decision.get(field))
            counts["executed"] += bool(row["executed"])
            counts["turns"] += 1
    return dict(evidence)


def coverage(root, config=DEFAULT):
    """Count distinct observed layouts, never questions, repeated runs or scripts with fixed outcomes."""
    import yaml

    plan = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    seed, goals = plan["start_seed"], plan["tasks"]
    if (
        type(seed) is not int
        or not 0 <= seed < 2**32
        or not isinstance(goals, dict)
        or not goals
    ):
        raise ValueError("请检查采集计划的种子和任务")
    if any(
        not isinstance(k, str) or type(n) is not int or n < 1 for k, n in goals.items()
    ):
        raise ValueError("每项采集目标须为正整数")
    root = Path(root).resolve()
    layouts, seeds = defaultdict(set), defaultdict(set)
    skipped = 0
    latest, attempted, compared, achieved = {}, {}, set(), defaultdict(set)
    evidence = Counter()
    versions = {}
    for manifest in root.glob("*/run.json"):
        if manifest.resolve() != manifest:
            continue
        try:
            batch = json.loads(manifest.read_bytes())
            if batch.get("status", "completed") != "completed":
                continue
            for step in batch["steps"]:
                op = step["op"]
                if op not in ("automatic", "real", "pilot", "compare", "collect", "snapshot") or step["status"] != "completed":
                    continue
                folder = manifest.parent / step["id"]
                if folder.parent != manifest.parent or folder.resolve() != folder:
                    raise ValueError
                summary, trace = folder / "summary.json", folder / "trajectory.jsonl"
                if op == "snapshot":
                    path = folder / "distribution.json"
                    if path.is_symlink():
                        raise ValueError
                    frozen = json.loads(path.read_bytes())
                    if frozen["version"] in versions:
                        raise ValueError
                    versions[frozen["version"]] = frozen
                    continue
                if op == "collect":
                    for q, counts in step.get("measured", {}).items():
                        attempted.setdefault(q, Counter()).update(counts)
                    continue
                if op in ("real", "pilot"):
                    if summary.is_symlink():
                        raise ValueError
                    if op not in latest or manifest.stat().st_mtime_ns > latest[op][0]:
                        info = json.loads(summary.read_bytes())
                        if op == "pilot":
                            pairs = folder / "pairs.jsonl"
                            if pairs.is_symlink():
                                raise ValueError
                            info["pairs"] = [json.loads(s) for s in pairs.read_text().splitlines()]
                        latest[op] = manifest.stat().st_mtime_ns, info
                    continue
                if summary.is_symlink() or trace.is_symlink() or not trace.is_file():
                    raise ValueError
                data = json.loads(summary.read_bytes())
                if op == "compare":
                    if data.get("replay_verified") and len(data.get("branches", [])) > 1:
                        compared.add(data["question_id"])
                    continue
                key = data["scenario"]
                if key not in goals:
                    continue
                for row in data["episodes"]:
                    if (
                        type(row.get("seed")) is not int
                        or not isinstance(row.get("layout_id"), str)
                        or not row["layout_id"]
                    ):
                        skipped += 1
                        continue
                    seeds[key].add(row["seed"])
                    if type(row.get("executed")) is int and row["executed"] > 0:
                        layouts[key].add(row["layout_id"])
                        if row.get("task_success") is True:
                            achieved[key].add(row["layout_id"])
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            skipped += 1
    rows = []
    for task, target in goals.items():
        done = len(layouts[task])
        rows.append(
            {
                "task": task,
                "target": target,
                "collected": done,
                "remaining": max(0, target - done),
                "successful": len(achieved[task]),
                "next_seed": max(seed, max(seeds[task], default=-1) + 1),
            }
        )
    result = {"tasks": rows, "skipped": skipped}
    for op, (_, info) in latest.items():
        result[op] = info
    for pair in result.get("pilot", {}).get("pairs", []):
        q = pair["question"]
        pair["collected"] = q in attempted
        pair["compared"] = q in compared
        evidence.update(attempted.get(q, {}))
    result["online_evidence"] = dict(evidence)
    result["versions"] = [versions[key] for key in sorted(versions, reverse=True)]
    return result
