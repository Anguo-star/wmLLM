"""Offline HY-UMI conversion. The SFT reader only sees JSONL and relative JPEG paths."""

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import islice, zip_longest
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from build_fineart_semantic import compact, order
from hy_umi import VIEWS, messages, segments, stable_opening, windows
from wmllm.dataset.fineart_sampling import stratified_order


def prepare(source, table, work):
    """Project the numeric columns once. Workers memory-map them without opening videos."""
    import lance

    dataset = lance.dataset(source / table / (table + ".lance"))
    columns = ["episode_index", "task_index", "frame_index", "timestamp", "observation_state"]
    data = dataset.to_table(columns=columns).combine_chunks()
    with pa.ipc.new_file(str(work / (table + ".arrow")), data.schema) as writer:
        writer.write_table(data)
    tasks = pq.read_table(source / table / "meta/tasks.parquet").to_pylist()
    labels = {r["task_index"]: r["task"] for r in tasks}
    (work / (table + ".json")).write_text(compact(labels))
    return len(np.unique(data["episode_index"].to_numpy()))


@lru_cache(maxsize=8)
def inputs(work, table):
    data = pa.ipc.open_file(pa.memory_map(str(work / (table + ".arrow")))).read_all()
    state = data["observation_state"].chunk(0).values.to_numpy().reshape(-1, 2, 8)
    episodes = data["episode_index"].to_numpy()
    offsets = np.r_[0, np.flatnonzero(np.diff(episodes)) + 1, len(episodes)]
    if not np.array_equal(episodes[offsets[:-1]], np.arange(len(offsets) - 1)):
        raise ValueError(f"Unexpected episode order in {table}")
    labels = {int(k): v for k, v in json.loads((work / (table + ".json")).read_bytes()).items()}
    unknown = next((k for k, v in labels.items() if v == "__UNKNOWN__"), -1)
    return (state, offsets, labels, data["task_index"].to_numpy(),
            data["frame_index"].to_numpy(), data["timestamp"].to_numpy(), unknown)


def fit(job):
    work, table, first = job
    state, offsets, labels, tags, frames, times, unknown = inputs(work, table)
    digests = []
    with (work / f"{table}-{first:05}.jsonl").open("w") as out:
        for ep in range(first, min(len(offsets) - 1, first + 50)):
            base, stop = map(int, offsets[ep:ep + 2])
            x = state[base:stop].copy()
            # q and -q describe the same orientation. Ignore signed zeros in the fingerprint.
            x[:, :, 3:7] *= np.where(x[:, :, 6:7] < 0, -1, 1)
            x[x == 0] = 0
            digests.append(sha256(x.tobytes()).digest())
            rng = np.random.default_rng([42, int(table[-3:]), ep])
            for lo, hi in segments(x, tags[base:stop], frames[base:stop], times[base:stop], unknown):
                for w in windows(x[lo:hi], rng):
                    w.update(table=table, episode=ep, segment=lo, task=labels[tags[base + lo]],
                             row=base + lo + w["start"])
                    out.write(compact(w) + "\n")
    return digests


def select(parts, holdout, sizes):
    rows, names, stable = [], [], []
    groups = [defaultdict(list), defaultdict(list)]
    for part in sorted(parts.glob("*.jsonl")):
        with part.open("rb") as f:
            for line in f:
                w = json.loads(line)
                t, ep = w["table"], w["episode"]
                split = ep in holdout[t]
                groups[split][w["task"]].append(len(rows))
                rows.append(line)
                names.append(w["task"])
                frame = w["segment"] + w["start"]
                stable.append(stable_opening(inputs(parts, t)[0], w["row"], frame))

    for split, (tasks, size) in enumerate(zip(groups, sizes)):
        # Shuffle before filtering so changing a quality threshold preserves other tasks' draws.
        arrays = [np.array(tasks[k]) for k in sorted(tasks)]
        eligible = defaultdict(list)
        for i in stratified_order(arrays, 42, validation=True, limit=len(rows)):
            if stable[i]:
                eligible[names[i]].append(i)
        if tasks.keys() != eligible.keys():
            raise ValueError(f"No stable openings for {sorted(tasks.keys() - eligible.keys())}")
        rounds = (i for group in zip_longest(*eligible.values()) for i in group if i is not None)
        pool = defaultdict(list)
        for i in islice(rounds, size):
            pool[names[i]].append(i)
        selected = order(pool, size, bool(split))
        # Bring an early decision to the first round for each task, without repeating a row.
        first = {}
        for i, index in enumerate(selected):
            w = json.loads(rows[index])
            task = w["task"]
            if task not in first:
                first[task] = i
            if w["start"] < 45 and first[task] is not None:
                j = first[task]
                selected[i], selected[j] = selected[j], selected[i]
                first[task] = None
        yield [json.loads(rows[i]) for i in selected], (json.loads(rows[i]) for i in rounds)


def image_paths(table, row):
    folder = Path("images") / table / str(row // 50000)
    return [folder / f"{row}_{name}.jpg" for name in VIEWS]


def fetch(dataset, table, batch, output):
    columns = ["observation_images_cam_" + name for name in VIEWS]
    records = dataset.take([w["row"] for w in batch], columns=columns + ["episode_index", "frame_index"])
    for w, raw in zip(batch, records.to_pylist(), strict=True):
        if raw["episode_index"] != w["episode"] or raw["frame_index"] != w["segment"] + w["start"]:
            raise ValueError(f"Misaligned source row {table}/{w['row']}")
        data = [raw[k] or b"" for k in columns]
        if len(set(data)) < len(columns) or not all(valid_jpeg(x) for x in data):
            raise ValueError(f"Invalid or repeated camera image at {table}/{w['row']}")
        for path, content in zip(image_paths(table, w["row"]), data):
            (output / path).write_bytes(content)
        yield w["row"], sha256(b"".join(data)).hexdigest()


def valid_jpeg(data):
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        return False
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return image is not None and image.shape == (240, 424, 3) and image.max() - image.min() > 5


def download(source, output, splits, workers):
    import lance

    cv2.setNumThreads(1)
    tables = defaultdict(list)
    for split in splits:
        for w in split:
            tables[w["table"]].append(w)

    def read(job):
        dataset, table, batch = job
        return table, list(fetch(dataset, table, batch, output))

    jobs = []
    for table, windows in sorted(tables.items()):
        ds = lance.dataset(source / table / (table + ".lance"))
        windows.sort(key=lambda w: w["row"])
        for folder in {image_paths(table, w["row"])[0].parent for w in windows}:
            (output / folder).mkdir(parents=True, exist_ok=True)
        for i in range(0, len(windows), 48):
            jobs.append((ds, table, windows[i:i + 48]))
    # Avoid concurrent file creation in the same shared directory.
    random.Random(42).shuffle(jobs)
    seen = {}
    with ThreadPoolExecutor(workers) as pool:
        for table, batch in pool.map(read, jobs):
            for row, digest in batch:
                seen[table, row] = digest
            if len(seen) % 4800 < 48:
                print(f"Checked {len(seen)} observations", flush=True)
    return seen


def replace_repeated_images(plans, seen):
    """Adjacent frames can repeat all three JPEGs. Preserve the validation draw first."""
    used, replacements = set(), []
    for split, reserve in reversed(plans):
        for i, w in enumerate(split):
            key = w["table"], w["row"]
            if seen[key] in used:
                split[i] = next(reserve)
                replacements.append(split[i])
            else:
                used.add(seen[key])
    return replacements


def sample(work, w):
    table, row = w["table"], w["row"]
    state = inputs(work, table)[0]
    base = row - w["start"]
    return dict(messages=messages(w["task"], state[base:row + 1], w),
                images=["../" + str(p) for p in image_paths(table, row)])


def publish(work, output, splits, seen):
    hashes = {seen[w["table"], w["row"]] for split in splits for w in split}
    if len(hashes) != sum(map(len, splits)):
        raise ValueError("Repeated observations in the selected splits")
    audit = output / "audit"
    audit.mkdir()
    for name, folder, split in zip(("train", "validation"), ("train", "test"), splits, strict=True):
        (output / folder).mkdir()
        filename = f"{name}.jsonl"
        with (output / folder / filename).open("w") as data, (audit / filename).open("w") as meta:
            for w in split:
                data.write(compact(sample(work, w)) + "\n")
                record = {k: w[k] for k in ("table", "episode", "segment", "task", "row", "start", "knots")}
                record["image_sha256"] = seen[w["table"], w["row"]]
                if "previous" in w:
                    record["history_knots"] = w["previous"]["knots"]
                meta.write(compact(record) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True, help="Table to held-out episode IDs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=150000)
    parser.add_argument("--test-rows", type=int, default=1920)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--readers", type=int, default=4)
    args = parser.parse_args()
    holdout = {t: set(ids) for t, ids in json.loads(args.holdout.read_bytes()).items()}
    if not holdout or not all(t.startswith("table_") and t[6:].isdigit() for t in holdout):
        parser.error("Expected a holdout mapping keyed by table number, e.g. table_000")
    args.output.mkdir(parents=True)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        jobs = [(work, t, start) for t in sorted(holdout)
                for start in range(0, prepare(args.source, t, work), 50)]
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            fingerprints = [d for batch in pool.map(fit, jobs) for d in batch]
        if len(set(fingerprints)) != len(fingerprints):
            raise ValueError("Duplicate source episodes. Deduplicate before splitting.")
        sizes = [args.train_rows, args.test_rows]
        plans = list(select(work, holdout, sizes))
        splits = [split for split, _ in plans]
        seen = download(args.source, args.output, splits, args.readers)
        extra = replace_repeated_images(plans, seen)
        if extra:
            seen.update(download(args.source, args.output, [extra], args.readers))
            kept = {(w["table"], w["row"]) for split in splits for w in split}
            for key in seen.keys() - kept:
                for path in image_paths(*key):
                    (args.output / path).unlink()
        publish(work, args.output, splits, seen)
        (args.output / "audit/holdout.json").write_bytes(args.holdout.read_bytes())


if __name__ == "__main__":
    main()
