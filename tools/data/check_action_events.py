"""Replay a published event manifest against measured poses, including masked history."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq
from action_events import encode
from build_fineart_event_manifest import (
    fk_trajectory,
    geometry,
    init_worker,
    joint_carriages,
)
from build_hy_umi import inputs, prepare
from fineart_semantic import ARM_FRAMES
from hy_umi import trajectory
from robot_profile import DEFAULT_PROFILE_PATH


def check(poses, grip, start, row, expected, *, align):
    stop = start + row["end"] - row["start"]
    event = row["event"]
    if event:
        event = [start + k - row["start"] for k in event]
    first = row["history_start"]
    offset = start if first is None else start - (row["start"] - first)
    path = {a: p[offset : stop + 1] for a, p in poses.items()}
    opening = {a: v[offset : stop + 1] for a, v in grip.items()}
    if row["forward"]:
        path = {a: ARM_FRAMES[row["forward"]] @ p for a, p in path.items()}
    if event:
        event = [k - offset for k in event]
    result = encode(path, opening, start - offset, stop - offset, event, align=align)
    actual = [result["steps"]]
    if first is not None:
        previous = row.get("history_event")
        if previous:
            previous = [k - first for k in previous]
        history = encode(path, opening, 0, start - offset, previous, align=align)
        if "history_knots" in row and history["knots"] != row["history_knots"]:
            raise ValueError(
                f"History knot mismatch in episode {row['episode']} at frame {first}"
            )
        actual.insert(0, history["steps"])
    if result["knots"] != row["knots"] or actual != expected:
        raise ValueError(
            f"Action mismatch in episode {row['episode']} at frame {row['start']}"
        )


def fineart(job, *, source, assets, align):
    stem, episodes = job
    fk, mapping, _ = geometry(assets, DEFAULT_PROFILE_PATH)
    file = pq.ParquetFile(source / (stem + ".parquet"))
    for index in range(file.num_row_groups):
        t = file.read_row_group(index, columns=["episode_index", "observation.state"])
        ep = t["episode_index"][0].as_py()
        if ep not in episodes:
            continue
        state = (
            t["observation.state"].combine_chunks().values.to_numpy().reshape(-1, 14)
        )
        poses = fk_trajectory(state, fk, mapping)
        grip = joint_carriages(state, mapping)
        for row, expected in episodes.pop(ep):
            check(poses, grip, row["start"], row, expected, align=align)
    if episodes:
        raise ValueError(f"Missing episodes in {stem}")


def umi(job, *, source, cache, align):
    table, episodes = job
    if not (cache / (table + ".arrow")).exists():
        prepare(source, table, cache)
    state, offsets, *_ = inputs(cache, table)
    for ep, rows in episodes.items():
        for row, expected in rows:
            base = offsets[ep] + row["segment"]
            if (
                base + row["start"] != row["row"]
                or base + row["end"] >= offsets[ep + 1]
            ):
                raise ValueError(f"Invalid HY-UMI row in {table}, episode {ep}")
            block = state[base : base + row["end"] + 1]
            check(*trajectory(block), row["start"], row, expected, align=align)


def replay(dataset, source_for, worker, workers):
    jobs = {}
    count = 0
    for folder, name in (("test", "validation.jsonl"), ("train", "train.jsonl")):
        with (
            (dataset / "audit" / name).open("rb") as audit,
            (dataset / folder / name).open("rb") as data,
        ):
            for meta, line in zip(audit, data, strict=True):
                row = json.loads(meta)
                messages = json.loads(line)["messages"]
                labels = [
                    json.loads(m["content"])["steps"]
                    for m in messages
                    if m["role"] == "assistant"
                ]
                jobs.setdefault(source_for(row), defaultdict(list))[
                    row["episode"]
                ].append((row, labels))
                count += 1
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        for _ in pool.map(worker, jobs.items()):
            pass
    print(f"{dataset.name}: {count} verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--cache", type=Path, required=True, help="HY-UMI numeric column cache"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--variant", choices=("events", "transitions", "aligned"), default="events"
    )
    args = parser.parse_args()
    root = args.data_dir / "processed/llm_wm"
    args.cache.mkdir(exist_ok=True, parents=True)
    align = args.variant == "aligned"
    check_hy = partial(
        umi,
        source=args.data_dir / "tencent/Hy-Embodied-0.5-VLA-Data",
        cache=args.cache,
        align=align,
    )
    replay(
        root / f"hy_umi_{args.variant}",
        lambda w: w["table"],
        check_hy,
        min(args.workers, 5),
    )
    plan = json.loads((root / "fineart_arm_frame/audit/plan.json").read_bytes())
    check_fa = partial(
        fineart,
        source=args.data_dir / "lerobot/FineART/data/chunk-000",
        assets=args.assets,
        align=align,
    )
    replay(
        root / f"fineart_{args.variant}",
        lambda w: plan[str(w["episode"])][2],
        check_fa,
        args.workers,
    )


if __name__ == "__main__":
    main()
