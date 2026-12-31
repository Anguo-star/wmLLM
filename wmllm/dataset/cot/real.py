"""Select review-only real windows. No inference, media export or training release.

Default input is FineART. Other sources can provide one JSON object per window
with source, subset, episode_id, group (stable parent ID), split, task, fps,
frame and end_frame (inclusive). Include the held-out parents in that list.
Use a matching families -> {target, tasks} plan for a new source.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from .distribution import DEFAULT as PILOT
from .records import public

DEFAULT = PILOT.with_name("real.yaml")
FINEART = "lerobot/FineART"
INDEXES = ("aligned", "transitions", "events", "arm_frame", "recovery", "closed_loop", "semantic")


def _fast(data):
    """Read both splits of every historical index. Missing indexes must stop selection."""
    excluded, audit = set(), {}
    for name in INDEXES:
        for split in ("train", "validation"):
            path = data / "processed/llm_wm" / f"fineart_{name}" / "audit" / f"{split}.jsonl"
            with path.open("rb") as stream:
                episodes = {json.loads(line)["episode"] for line in stream}
            if not episodes or any(type(ep) is not int or ep < 0 for ep in episodes):
                raise ValueError(f"Invalid FAST episode index {name}/{split}")
            audit[f"{name}/{split}"] = len(episodes)
            excluded.update(episodes)
    return excluded, audit


def _fineart(data):
    import pyarrow.parquet as pq

    root = data / FINEART
    info = json.loads((root / "meta/info.json").read_bytes())
    views = [key for key, value in info["features"].items() if value["dtype"] == "video"]
    fields = ["episode_index", "tasks", "length"]
    fields += [
        f"videos/{v}/{key}"
        for v in views
        for key in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    ]
    table = pq.read_table(root / "meta/episodes", columns=fields)
    ids = set(table["episode_index"].to_pylist())
    if not views or len(ids) != len(table) or ids != set(range(info["total_episodes"])):
        raise ValueError("Incomplete FineART episode metadata")
    excluded, audit = _fast(data)
    if not excluded <= ids:
        raise ValueError("FAST indexes refer to unknown FineART episodes")
    pool, remaining, mismatch = [], Counter(), Counter()
    for meta in table.to_pylist():
        episode = meta["episode_index"]
        if episode in excluded:
            continue
        (task,) = meta["tasks"]
        remaining[task] += 1
        # Some trajectories have 90 state samples per video second. This adapter
        # requires one-to-one correspondence with the declared 30 Hz video grid.
        seconds = meta["length"] / info["fps"]
        if any(
            not math.isclose(
                meta[f"videos/{v}/to_timestamp"] - meta[f"videos/{v}/from_timestamp"], seconds, abs_tol=0.001
            )
            for v in views
        ):
            mismatch[task] += 1
            continue
        pool.append(
            {
                "source": FINEART,
                "subset": "train",
                "robot": "fineart_trossen_v1",
                "task": task,
                "episode_id": episode,
                "group": f"fineart:{episode}",
                "fps": info["fps"],
                "views": views,
                "_meta": meta,
            }
        )
    return (
        pool,
        {
            "source": FINEART,
            "episodes": len(ids),
            "fast_indexes": audit,
            "fast_excluded": len(excluded),
            "fast_remaining": sum(remaining.values()),
            "fast_remaining_tasks": len(remaining),
            "clock_excluded": sum(mismatch.values()),
            "clock_excluded_by_task": mismatch,
        },
        (root, info),
    )


def _window(row, root, info, rank, focus):
    """Use measured motion to locate two-second windows. No task outcome is inferred."""
    import numpy as np

    from tools.sim.sample_real2sim import read_window

    meta = row.pop("_meta")
    fps, length = row["fps"], meta["length"]
    size = 2 * fps + 1
    if length < size:
        raise ValueError("short_episode")
    start = 0 if focus else rank % (length - size + 1)
    source = {"fields": [("observation.state", 14), ("action", 14)]}
    frames = read_window(root, source, row["episode_id"], start, length if focus else size, info=info)
    values = np.array([[r["observation.state"], r["action"]] for r in frames])
    if values.shape != (len(frames), 2, 14) or not np.isfinite(values).all():
        raise ValueError("invalid_vectors")
    if not np.allclose(
        [r["timestamp"] for r in frames], np.arange(start, start + len(frames)) / fps, atol=0.0001, rtol=0
    ):
        raise ValueError("invalid_clock")
    if focus:
        # Half a second of context on either side of a one-second measurement.
        state = values[:, 0].reshape(-1, 2, 7)
        delta = (state[fps:] - state[:-fps])[fps // 2 : fps // 2 + length - size + 1]
        motion = abs(delta[:, :, :6]).max(axis=2)
        scores = {
            "open": delta[:, :, 6].max(axis=1),
            "close": -delta[:, :, 6].min(axis=1),
            "both": motion.min(axis=1),
            "quiet": -motion.max(axis=1),
        }
        start = int(scores[focus].argmax())
    row.update(frame=start, end_frame=start + size - 1, focus=focus)
    videos = {}
    for view in row["views"]:
        prefix = f"videos/{view}/"
        path = Path(
            info["video_path"].format(
                video_key=view,
                chunk_index=meta[prefix + "chunk_index"],
                file_index=meta[prefix + "file_index"],
            )
        )
        if path.is_absolute() or ".." in path.parts or not (root / path).is_file():
            raise FileNotFoundError("missing_video")
        videos[view] = {"path": str(path), "start_seconds": meta[prefix + "from_timestamp"] + start / fps}
    row.update(
        videos=videos, source_episode_index=row["episode_id"], sampling="targeted" if focus else "random"
    )


def _rank(seed, group, episode=None, start=None, end=None):
    key = json.dumps([seed, group, episode, start, end]).encode()
    return int.from_bytes(sha256(key).digest(), "big")


def _manifest(path, seed):
    """Keep only explicitly eligible whole groups. No external path is dereferenced."""
    rows, groups, blocked, sources = {}, {}, set(), set()
    fields = ("source", "subset", "group", "task", "split")
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            row = {key: public(item[key]) for key in fields}
            sources.add(row["source"])
            episode = item["episode_id"]
            if type(episode) is not int:
                episode = public(episode)
            if groups.setdefault((row["subset"], str(episode)), row["group"]) != row["group"]:
                raise ValueError("Conflicting parent groups for one episode")
            if row["split"] not in ("train", "review"):
                blocked.add(row["group"])
                continue
            start, end, fps = item["frame"], item["end_frame"], item["fps"]
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= start < end
                or type(fps) not in (int, float)
                or not math.isfinite(fps)
                or fps <= 0
            ):
                raise ValueError("Invalid manifest window")
            row.update(episode_id=episode, frame=start, end_frame=end, fps=fps, sampling="manifest")
            row.update(
                {k: item.get(k) for k in ("robot", "object", "stage", "outcome", "views", "capability")}
            )
            # Draw one window within a group before ranking groups. A long
            # episode must not receive extra chances for every overlapping clip.
            key = row["group"], row["task"]
            rank = _rank(seed, row["subset"], episode, start, end)
            if key not in rows or rank < rows[key][0]:
                rows[key] = rank, row
    if len(sources) != 1 or FINEART in sources:
        raise ValueError("Provide one non-FineART source per manifest")
    pool = [r for _, r in rows.values() if r["group"] not in blocked]
    return pool, {"source": sources.pop(), "episodes": len(groups), "blocked_groups": len(blocked)}, None


def build(out, *, data_dir=None, config=DEFAULT, manifest=None):
    """Write candidates and an audit summary to a new output directory."""
    from wmllm.real2sim import dataset_dir

    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    import yaml

    plan = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    seed, families = plan["seed"], plan["families"]
    if type(seed) is not int or not isinstance(families, dict) or not families:
        raise ValueError("Invalid real selection plan")
    tasks = {}
    for family, spec in families.items():
        if (
            type(spec["target"]) is not int
            or spec["target"] < 1
            or not isinstance(spec["tasks"], list)
            or not spec["tasks"]
        ):
            raise ValueError("Expected a positive target and a list of tasks")
        for task in spec["tasks"]:
            if public(task) in tasks:
                raise ValueError("Duplicate task in plan")
            tasks[task] = family
    if manifest is None:
        pool, summary, context = _fineart(Path(data_dir) if data_dir else dataset_dir({"dataset": ""}))
    else:
        pool, summary, context = _manifest(manifest, seed)
    by_task, selected, used, skipped = defaultdict(list), [], set(), Counter()
    for row in pool:
        if row["task"] in tasks:
            rank = _rank(seed, row["group"], row["episode_id"] if context else None)
            by_task[row["task"]].append((rank, row))
    summary.update(
        seed=seed,
        split="review",
        eligible_groups=len({r["group"] for r in pool}),
        eligible_tasks=len({r["task"] for r in pool}),
        families=[],
    )
    summary["available_by_task"] = {task: len({r["group"] for _, r in by_task[task]}) for task in tasks}
    for family, spec in families.items():
        target, count = spec["target"], 0
        # Interleave tasks before assigning slots. Never count multiple clips from one parent.
        ranked = [
            (i, rank, row)
            for task in spec["tasks"]
            for i, (rank, row) in enumerate(sorted(by_task[task], key=lambda pair: pair[0]))
        ]
        for _, rank, row in sorted(ranked, key=lambda r: r[:2]):
            if count >= target:
                break
            if row["group"] in used:
                continue
            if context:
                focus = ("close", "open", "both", "quiet")[(count // 2) % 4] if count % 2 else None
                try:
                    _window(row, *context, rank, focus)
                except (FileNotFoundError, ValueError) as error:
                    skipped[
                        str(error)
                        if str(error)
                        in {"short_episode", "invalid_vectors", "invalid_clock", "missing_video"}
                        else "unreadable_window"
                    ] += 1
                    continue
            for field in ("object", "stage", "outcome", "capability"):
                row.setdefault(field, None)
            row.update(family=family, split="review")
            selected.append(row)
            used.add(row["group"])
            count += 1
        summary["families"].append(
            {"family": family, "target": target, "selected": count, "remaining": target - count}
        )
    summary.update(
        selected=len(selected),
        remaining=sum(s["remaining"] for s in summary["families"]),
        skipped=skipped,
        tasks=Counter(r["task"] for r in selected),
        sampling=Counter(r["sampling"] for r in selected),
    )
    out.mkdir(parents=True)
    with (out / "candidates.jsonl").open("x", encoding="utf-8") as stream:
        for row in selected:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--manifest", type=Path)
    print(json.dumps(build(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
