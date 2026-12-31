"""Freeze V11 event windows, then materialize only uncached three-camera observations.

Run with DATA_DIR set, using $WM_RUNTIME/envs/geometry-py311/bin/python.
The sibling sample-inspect-py311 supplies PyAV and pylance 15 without replacing
the geometry interpreter's numpy/Arrow. Set LANCE_LIB or NANOASTRA_DIR to override.
--phase scan reads numeric columns, video headers and cache hits only.
--phase materialize replays the immutable scan. --limit-episodes N isolates
both phases under wm_fast_v1/pilot-N, never publishing a partial production split.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
VIEWS = ("high", "left_wrist", "right_wrist")
NAMES = ("overview", "left_camera", "right_camera")
SPLITS = {"train": "train", "test": "validation"}
SOURCES = ("fineart", "hy_umi")


def setup(data):
    runtime = Path(os.getenv("WM_RUNTIME", data.parent / "wm_runtime"))
    sys.path.extend(
        map(
            str,
            (
                REPO,
                REPO / "tools/data",
                os.getenv("NANOASTRA_DIR", REPO.parent / "nanoAstra"),
                data / "processed/llm_wm/fineart_transitions/audit/rebuild",
                os.getenv("LANCE_LIB", runtime / "envs/sample-inspect-py311/lib/python3.11/site-packages"),
            ),
        )
    )
    os.environ.setdefault("ASSETS", str(runtime / "assets/fineart_geometry_20261130"))
    sys.dont_write_bytecode = True
    from build_fineart_event_manifest import init_worker

    init_worker()


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_bytes(
        data if isinstance(data, bytes) else (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    )
    tmp.replace(path)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def video_info(entry):
    import av

    videos = {}
    for view in entry["current_images"]:
        name = view["camera"].split(".")[-1].removeprefix("cam_")
        if name not in VIEWS:
            continue
        path = Path(view["video_path"])
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            if (
                stream.average_rate not in (30, 90)
                or stream.frames < entry["expected_frames"]
                or stream.start_time
                or view["video_origin_seconds"]
            ):
                raise ValueError(f"Video timeline mismatch at {path}")
            videos[name] = [str(path.relative_to(entry["dataset_root"])), int(stream.average_rate), stream.frames]
    if set(videos) != set(VIEWS) or len({v[1] for v in videos.values()}) != 1:
        raise ValueError(f"Inconsistent cameras at {entry['episode_index']}")
    return {
        "episode": entry["episode_index"],
        "task": entry["task"],
        "length": entry["expected_frames"],
        "file": Path(entry["source"]["data_path"]).stem,
        "videos": videos,
        "source_fps": videos["high"][1],
    }


def video_catalog(raw, audit, workers, limit):
    from build_fineart_event_manifest import episode_catalog

    path = audit / "videos.jsonl"
    if not path.exists():
        catalog = episode_catalog(raw)
        entries = [catalog[i] for i in sorted(catalog)[:limit]]
        with ThreadPoolExecutor(workers) as pool, path.with_suffix(".pending").open("w") as file:
            for i, info in enumerate(pool.map(video_info, entries), 1):
                print(compact(info), file=file)
                if i % 2000 == 0:
                    print("Checked video sets", i, flush=True)
        path.with_suffix(".pending").replace(path)
    with path.open() as file:
        return {row["episode"]: row for row in map(json.loads, file)}


def lance_path(raw, name):
    return raw / name / (name + ".lance")


def inspect_table(path):
    import lance

    name = path.name
    root = lance_path(path.parent, name)
    if not (root / "_versions").is_dir():
        return {"table": name, "complete": False, "reason": "missing manifest"}
    ds = lance.dataset(root)
    files, missing, rows = [], [], 0
    for fragment in ds.get_fragments():
        meta = fragment.metadata
        if meta.deletion_file:
            raise ValueError(f"Cannot address physical rows with deletions in {name}")
        rows += meta.physical_rows
        for item in meta.files:
            file = root / "data" / item.path
            if not item.file_size_bytes or not file.is_file() or file.stat().st_size != item.file_size_bytes:
                missing.append(item.path)
            files.append((item.path, item.file_size_bytes))
    return {
        "table": name,
        "version": ds.version,
        "complete": bool(files) and not missing,
        "files": len(files),
        "missing": missing,
        "rows": rows,
        "manifest_sha256": hashlib.sha256(compact(files).encode()).hexdigest(),
    }


def table_catalog(raw, audit, workers):
    path = audit / "tables.json"
    if not path.exists():
        with ThreadPoolExecutor(min(workers, 8)) as pool:
            tables = list(pool.map(inspect_table, sorted(raw.glob("table_[0-9][0-9][0-9]"))))
        atomic(path, tables)
    tables = [t for t in json.loads(path.read_bytes()) if t["complete"]]
    if not tables:
        raise ValueError("No complete HY-UMI tables")
    return tables


def episode_runs(episodes):
    cuts = np.r_[0, np.flatnonzero(np.diff(episodes)) + 1, len(episodes)]
    ids = episodes[cuts[:-1]]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Disjoint runs for same episode")
    return [(int(ep), int(a), int(b)) for ep, a, b in zip(ids, cuts[:-1], cuts[1:], strict=True)]


def state_hash(state):
    x = state.copy()
    # As in build_hy_umi.fit, identify q and -q and collapse signed zeros.
    x[:, :, 3:7] *= np.where(x[:, :, 6:7] < 0, -1, 1)
    x[x == 0] = 0
    return hashlib.sha256(x.tobytes()).hexdigest()


def project_table(table, raw, audit, limit):
    import lance
    import pyarrow as pa

    name = table["table"]
    index = audit / f"{name}.json"
    if index.exists():
        return
    ds = lance.dataset(lance_path(raw, name), version=table["version"])
    fields = ["episode_index", "frame_index", "timestamp", "task_index", "observation_state"]
    size = min(50000, table["rows"]) if limit else table["rows"]
    while True:
        data = ds.to_table(columns=fields, limit=size).combine_chunks()
        if len(data) != size:
            raise ValueError(f"Wrong projection size in {name}")
        runs = episode_runs(data["episode_index"].to_numpy())
        if size == table["rows"] or (limit and len(runs) > limit):
            break
        # Never truncate the final pilot episode at the projection boundary.
        size = min(2 * size, table["rows"])
    runs = runs[:limit]
    state = data["observation_state"].chunk(0).values.to_numpy().reshape(-1, 2, 8)
    meta = [
        {"table": name, "episode": ep, "base": a, "stop": b, "sha256": state_hash(state[a:b])} for ep, a, b in runs
    ]
    path = audit / f"{name}.arrow"
    with pa.ipc.new_file(str(path.with_suffix(".pending")), data.schema) as out:
        out.write_table(data)
    path.with_suffix(".pending").replace(path)
    atomic(index, meta)
    print(name, len(meta), "episodes", flush=True)


def project_tables(raw, audit, workers, limit):
    tables = table_catalog(raw, audit, workers)
    if limit:
        tables = tables[:1]
    audit = audit / "numeric"
    audit.mkdir(exist_ok=True)
    with ThreadPoolExecutor(min(8, workers)) as pool:
        list(pool.map(partial(project_table, raw=raw, audit=audit, limit=limit), tables))
    return tables


def clean_windows(poses, grip, task, *, goal=None, stable=None):
    """All coordinates are local to a single 30 Hz subtask until serialization."""
    from action_events import candidate, decisions
    from build_transitions import description, history, repair, replay
    from fineart_semantic import reply, state_at_start
    from nanoastra.prompt import turn_core, turn_text

    candidates = {}
    for start, stop, event, previous in decisions(poses, grip, np.arange(len(grip["left"]))):
        if stable is not None and not stable(start):
            continue
        plan = candidate(poses, grip, start, stop, event)
        if not plan:
            continue
        path, opening = ({a: x[start : stop + 1] for a, x in data.items()} for data in (poses, grip))
        checked = replay(path, opening, plan)
        if not checked:
            continue
        errors, strokes = checked
        row = {
            "task": task,
            "goal": goal or task,
            "segment": 0,
            "start": start,
            "end": stop,
            "event": event,
            "knots": plan["knots"],
            "grips": strokes,
            "errors": errors,
            "shifted": False,
            "forward": None,
            "history_start": max(previous, start - 36),
        }
        target = {"role": "assistant"}
        if repair(row, target, poses, grip):
            if "content" not in target:
                target["content"] = reply(description(strokes) + " " + row["goal"], plan["steps"])
            # decisions emits contact first, before quiet travel from the same start.
            candidates.setdefault(start, (row, target))

    # Earliest finish maximizes the number of disjoint intervals. Shared endpoints are allowed.
    last = 0
    for row, target in sorted(candidates.values(), key=lambda p: (p[0]["end"], p[0]["start"])):
        start = row["start"]
        if start < last:
            continue
        last = row["end"]
        before = history(row, poses, grip)
        messages = []
        if before:
            state, answer = before
            text = turn_core(1, task, state, []) + "\n\nIMAGES: " + ", ".join(NAMES) + "."
            messages.extend(
                [
                    {"role": "user", "content": "<image>" * 3 + text},
                    {"role": "assistant", "content": answer, "loss": False},
                ]
            )
        now = state_at_start(
            {a: x[start:] for a, x in poses.items()}, {a: x[start:] for a, x in grip.items()}, False
        )
        text = turn_text(2 if before else 1, task, now, [], list(NAMES))
        row["messages"] = messages + [{"role": "user", "content": "<image>" * 3 + text}, target]
        yield row


def aligned_timestamps(ts, fps):
    # Beyond 2048 seconds, half a float32 ULP exceeds the decoder's 100 us tolerance.
    grid = np.arange(len(ts)) / fps
    return np.isfinite(ts).all() and np.all(np.abs(ts - grid) <= np.maximum(1e-4, np.spacing(ts) / 2))


def fineart_episode(table, meta, labels):
    from build_fineart_event_manifest import fk_trajectory, geometry, joint_carriages
    from build_fineart_semantic import RESET
    from robot_profile import DEFAULT_PROFILE_PATH

    ts = table["timestamp"].to_numpy()
    fps = meta["source_fps"]
    stride = fps // 30
    states, actions = [
        table[k].combine_chunks().values.to_numpy().reshape(-1, 14) for k in ("observation.state", "action")
    ]
    if not (
        len(ts) == meta["length"]
        and aligned_timestamps(ts, fps)
        and np.all(table["episode_index"].to_numpy() == meta["episode"])
        and np.all(table["task_index"].to_numpy() == labels[meta["task"]])
        and np.array_equal(table["frame_index"].to_numpy(), np.arange(len(ts)))
        and np.array_equal(states[1:], actions[:-1])
    ):
        raise ValueError(f"Invalid fineart alignment {meta}")
    meta["sha256"] = hashlib.sha256(states.tobytes()).hexdigest()
    fk, mapping, _ = geometry(Path(os.environ["ASSETS"]), DEFAULT_PROFILE_PATH)
    poses = fk_trajectory(states[::stride], fk, mapping)
    grip = joint_carriages(states[::stride], mapping)
    timeline = table["language_persistent"][0].as_py()
    subtasks = {v["timestamp"]: v["content"].strip() for v in timeline if v["style"] == "subtask" and v["content"]}
    ticks = sorted(subtasks)
    # Subtasks are half-open: the transition frame belongs to the new goal.
    cuts = np.r_[np.searchsorted(ts[::stride], ticks), len(ts[::stride])]
    windows = []
    for tick, lo, hi in zip(ticks, cuts[:-1], cuts[1:], strict=True):
        goal = subtasks[tick]
        if not goal or RESET.search(goal) or hi - lo < 7:
            continue
        path, opening = ({a: x[lo:hi] for a, x in data.items()} for data in (poses, grip))
        for row in clean_windows(path, opening, meta["task"], goal=goal):
            row["segment"] = int(lo)
            for name in ("start", "end", "history_start"):
                if row[name] is not None:
                    row[name] += int(lo)
            for name in ("event", "history_event"):
                if row[name] is not None:
                    row[name] = [int(lo) + k for k in row[name]]
            row["raw_frame"] = row["start"] * stride
            h = row["history_start"]
            row["raw_history_frame"] = h * stride if h is not None else None
            windows.append(row)
    return windows, ts


@lru_cache(maxsize=2)
def numeric(audit, raw, name):
    import pyarrow as pa

    data = pa.ipc.open_file(pa.memory_map(str(audit / "numeric" / f"{name}.arrow"))).read_all()
    labels = {r["task_index"]: r["task"] for r in pq.read_table(raw / name / "meta/tasks.parquet").to_pylist()}
    unknown = next((k for k, v in labels.items() if v == "__UNKNOWN__"), -1)
    state = data["observation_state"].chunk(0).values.to_numpy().reshape(-1, 2, 8)
    return state, labels, unknown, *(data[k].to_numpy() for k in ("task_index", "frame_index", "timestamp"))


def umi_episode(meta, audit, raw):
    from hy_umi import segments, stable_opening, trajectory

    state, labels, unknown, tags, frames, times = numeric(audit, raw, meta["table"])
    base, stop = meta["base"], meta["stop"]
    block = slice(base, stop)
    windows = []
    for lo, hi in segments(state[block], tags[block], frames[block], times[block], unknown):
        origin = base + lo
        task = labels[tags[origin]]
        path = trajectory(state[origin : base + hi])

        def stable(i, origin=origin, lo=lo):
            return stable_opening(state, origin + i, lo + i)

        for row in clean_windows(*path, task, stable=stable):
            h = row["history_start"]
            row.update(segment=lo, row=origin + row["start"], history_row=origin + h if h is not None else None)
            windows.append(row)
    return windows, frames


def frame_keys(row):
    return (row["raw_history_frame"], row["raw_frame"]) if "raw_frame" in row else (row["history_row"], row["row"])


def filenames(meta, frame):
    if "table" in meta:
        return [f"{meta['table']}/{frame // 50000}/{frame}_{cam}.jpg" for cam in VIEWS]
    return [f"ep{meta['episode']:05d}/f{frame:06d}_cam_{cam}.jpg" for cam in VIEWS]


@lru_cache(maxsize=32)
def listing(path):
    return set(os.listdir(path)) if path.is_dir() else set()


def cache_roots(wm, meta):
    if "table" in meta:
        roots = [wm / f"hy_umi_{kind}/images" for kind in ("events", "transitions", "history")]
        return [root for root in roots if meta["table"] in directory_names(root)]
    # V8/V11 use the raw 30 Hz grid. Never alias logical 90 Hz indices into it.
    if meta["source_fps"] == 90:
        return []
    base = wm / "fineart_file_groups_7"
    ep = f"ep{meta['episode']:05d}"
    paths = [base / f"runs/group-{g}/events/images" for g in range(7)]
    return [
        p
        for p in (*paths, base / "recovered-episodes/images", wm / "fineart_history/images")
        if ep in directory_names(p)
    ]


@lru_cache(maxsize=10)
def directory_names(path):
    return set(os.listdir(path)) if path.is_dir() else set()


def valid_image(data, umi):
    import cv2

    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        return False
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return image is not None and (not umi or image.shape == (240, 424, 3)) and image.max() - image.min() > 5


@lru_cache(maxsize=1)
def cache_workers():
    # Overlap read latency on the shared JPEG mount. Limit concurrency per process.
    return ThreadPoolExecutor(3)


def observations(meta, windows, values, wm, dest):
    """Return raw timestamp/frame number and verified cache paths for each distinct observation."""
    roots = cache_roots(wm, meta)
    umi = "table" in meta
    frames = {}
    checks = []
    for frame in sorted({k for row in windows for k in frame_keys(row) if k is not None}):
        paths = [None] * 3
        frames[frame] = [int(values[frame]) if umi else float(values[frame]), paths]
        if roots:
            for i, name in enumerate(filenames(meta, frame)):
                possible = [root / name for root in roots if Path(name).name in listing((root / name).parent)]
                if possible:
                    checks.append((paths, i, possible))

    def verify(check):
        paths, i, possible = check
        for path in possible:
            if valid_image(path.read_bytes(), umi):
                paths[i] = os.path.relpath(path, dest / "train")
                return

    if checks:
        list(cache_workers().map(verify, checks))
    return frames


def scan_part(job, *, raw, wm, dest):
    stem, entries = job
    audit = dest / "audit"
    path = audit / "parts" / f"{stem}.jsonl.gz"
    index = path.with_suffix(".index")
    if index.exists() and path.exists():
        return
    if stem.startswith("file-"):
        labels = {r["task"]: r["task_index"] for r in pq.read_table(raw / "meta/tasks.parquet").to_pylist()}
        file = pq.ParquetFile(raw / f"data/chunk-000/{stem}.parquet")
        if file.num_row_groups < len(entries):
            raise ValueError(f"Missing row groups in {stem}")
    info = []
    with (
        gzip.GzipFile(path.with_suffix(".pending"), "wb", compresslevel=1, mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8") as out,
    ):
        for i, meta in enumerate(entries):
            if "table" in meta:
                windows, values = umi_episode(meta, audit, raw)
            else:
                columns = [
                    "episode_index",
                    "task_index",
                    "timestamp",
                    "frame_index",
                    "language_persistent",
                    "action",
                    "observation.state",
                ]
                t = file.read_row_group(i, columns=columns, use_threads=False)
                windows, values = fineart_episode(t, meta, labels)
            frames = observations(meta, windows, values, wm, dest)
            print(compact({"meta": meta, "windows": windows, "frames": frames}), file=out)
            hits = Counter(p.split("/images/")[0] for _, paths in frames.values() for p in paths if p)
            info.append(
                {
                    "episode": meta["episode"],
                    "sha256": meta["sha256"],
                    "validation": meta["validation"],
                    "tasks": [r["task"] for r in windows],
                    "frames": len(frames),
                    "hits": hits,
                    "cached_frames": sum(all(paths) for _, paths in frames.values()),
                    "history": sum(frame_keys(r)[0] is not None for r in windows),
                    "steps": sum(len(r["knots"]) for r in windows),
                }
            )
    path.with_suffix(".pending").replace(path)
    atomic(index, info)


def scan_jobs(source, data, audit, workers, limit):
    wm = data / "processed/llm_wm"
    jobs = []
    if source == "fineart":
        raw = data / "lerobot/FineART"
        videos = video_catalog(raw, audit, workers, limit)
        plan = json.loads((wm / "fineart_arm_frame/audit/plan.json").read_bytes())
        by_file = defaultdict(list)
        for ep, meta in videos.items():
            meta["validation"] = bool(plan.get(str(ep), [None, False])[1])
            by_file[meta["file"]].append(meta)
        if not limit and set(by_file) != {p.stem for p in (raw / "data").glob("*/*.parquet")}:
            raise ValueError("Incomplete FineART parquet catalog")
        jobs = sorted(by_file.items())
    else:
        raw = data / "tencent/Hy-Embodied-0.5-VLA-Data"
        tables = project_tables(raw, audit, workers, limit)
        held = {k: set(v) for k, v in json.loads((wm / "hy_umi/audit/holdout.json").read_bytes()).items()}
        for table in tables:
            name = table["table"]
            entries = json.loads((audit / "numeric" / f"{name}.json").read_bytes())
            if not limit and held.get(name, set()) - {e["episode"] for e in entries}:
                raise ValueError(f"Missing holdouts in {name}")
            for meta in entries:
                meta["validation"] = (
                    meta["episode"] in held[name] if name in held else int(meta["sha256"][:8], 16) % 50 == 0
                )
            for i in range(0, len(entries), 400):
                jobs.append((f"{name}-{i:06d}", entries[i : i + 400]))
    return raw, jobs


# FineART IDs refer to the frozen 151-entry LeRobot task vocabulary.
_PRECISION = {4, 5, 13, 14, 18, 49, 63, 83, 84, 85, 92, 97, 105, 106, 146, 148}
_FLEXIBLE = {0, 6, 7, 8, 9, 10, 11, 22, 23, 25, 54, 87, 88, 89, 90, 91, 111, 118, 131, 143, 147, 150}
_UMI_PRIORITY = re.compile(
    r"布|毛巾|衣服|衣物|衬衫|下装|裤|袜子|手套|围巾|领结|折叠|对折|折袖|折衣|褶皱|抚平|手提袋|塑料袋|洗衣袋|垃圾袋|拉链|系带|绳|皮筋"
    r"|插入|插上|插到|插进|插拔|拔出|拧|旋紧|旋转|扣上|扣合|紧固|对齐|对准|穿过|嵌入|拼装|组装|安装|拆卸"
    r"|试管架|串到签子|取下签子|槽中|双手|双臂|两只手|递给|传给|交接|打字|使用|盖章|蘸取|扫进|剪开|舀|擦拭|清洁|清扫|涂抹"
)
_UMI_PLACEMENT = re.compile(r"放回|放下|放进|放入|放到|放在|放于|挂到|收拾|挂回|摆放")


def task_groups(source, tasks, raw):
    if source == "fineart":
        labels = {r["task"]: r["task_index"] for r in pq.read_table(raw / "meta/tasks.parquet").to_pylist()}
        return {t: 2 if labels[t] in _PRECISION | _FLEXIBLE else 0 if 25 <= labels[t] <= 78 else 1 for t in tasks}
    # High frequency is measured on the retained training pool only. Give semantic
    # priorities precedence and keep less frequent placements in the middle group.
    return {
        t: 2 if _UMI_PRIORITY.search(t) else 0 if n >= 5000 and _UMI_PLACEMENT.search(t) else 1
        for t, n in tasks.items()
    }


def strata_metadata(source, ids, pilot):
    counts = [ids.count(k) for k in range(3)]
    head, mid, priority = counts
    if source == "fineart":
        packs, density, high, names = 1202688, 6.771, 7.0, ["pick_place", "general", "priority"]
    else:
        packs, density, high, names = 933120, 10.078, 6.75, ["placement", "general", "priority"]
    # Solve exactly in thousandths of a projected exposure. Keep the rational too.
    target = packs * round(1000 * density)
    numerator = target - head * 2250 - priority * round(1000 * high)
    if not pilot and (not mid or numerator < 2000 * mid):
        raise ValueError(f"Infeasible full-coverage quota for {source}: {counts}")
    middle = 3.0 if pilot else numerator / (1000 * mid)
    return {
        "names": names,
        "counts": counts,
        "target_epochs": [2.25, middle, high],
        "sha256": hashlib.sha256(ids).hexdigest(),
        "train_windows": len(ids),
        "projection": None
        if pilot
        else {"packs": packs, "windows_per_pack": density, "middle_fraction": [numerator, 1000 * mid]},
    }


def summarize(source, dest, raw, jobs, limit):
    audit = dest / "audit"

    def read_part(job):
        stem, entries = job
        path = audit / "parts" / f"{stem}.jsonl.gz"
        records = json.loads(path.with_suffix(".index").read_bytes())
        if [r["episode"] for r in records] != [e["episode"] for e in entries]:
            raise ValueError(f"Mismatched scan index for {stem}")
        return {"file": str(path.relative_to(audit)), "sha256": digest(path), "skip": []}, records

    with ThreadPoolExecutor(12) as pool:
        parts = list(pool.map(read_part, jobs))
    owners = {}
    for i, (_, episodes) in enumerate(parts):
        for j, ep in enumerate(episodes):
            key = ep["sha256"]
            owner = (not ep["validation"], i, j)
            owners[key] = min(owners.get(key, owner), owner)
    counts = {
        k: Counter(
            episodes=0,
            episodes_with_windows=0,
            windows=0,
            with_history=0,
            steps=0,
            unique_frames=0,
            cached_frames=0,
            jpeg_required=0,
            jpeg_hits=0,
        )
        for k in SPLITS
    }
    hits = {k: Counter() for k in SPLITS}
    tasks = {k: Counter() for k in SPLITS}
    lines = []
    for i, (part, episodes) in enumerate(parts):
        for j, ep in enumerate(episodes):
            if owners[ep["sha256"]][1:] != (i, j):
                part["skip"].append(j)
                continue
            split = "test" if ep["validation"] else "train"
            n = len(ep["tasks"])
            counts[split].update(
                episodes=1,
                episodes_with_windows=int(n > 0),
                windows=n,
                with_history=ep["history"],
                steps=ep["steps"],
                unique_frames=ep["frames"],
                cached_frames=ep["cached_frames"],
                jpeg_required=3 * ep["frames"],
                jpeg_hits=sum(ep["hits"].values()),
            )
            hits[split].update(ep["hits"])
            tasks[split].update(ep["tasks"])
            if split == "train":
                lines.extend(ep["tasks"])
    for key, split in counts.items():
        split["tasks"] = len(tasks[key])
        split["jpeg_missing"] = split["jpeg_required"] - split["jpeg_hits"]
    groups = task_groups(source, tasks["train"], raw)
    ids = bytes(groups[t] for t in lines)
    strata = strata_metadata(source, ids, limit)
    atomic(audit / "strata_uint8.bin", ids)
    atomic(audit / "strata.json", strata)
    atomic(
        audit / "tasks.json",
        {
            t: {"train": tasks["train"][t], "validation": tasks["test"][t], "stratum": groups.get(t)}
            for t in sorted(tasks["train"].keys() | tasks["test"].keys())
        },
    )
    meta = [e for _, entries in jobs for e in entries]
    summary = {
        "source": source,
        "pilot_limit": limit,
        "input_episodes": len(meta),
        "duplicates": len(meta) - len(owners),
        "train": counts["train"],
        "validation": counts["test"],
        "strata": strata,
        "jpeg_hits": sum(s["jpeg_hits"] for s in counts.values()),
        "jpeg_missing": sum(s["jpeg_missing"] for s in counts.values()),
        "cache_hits_by_root": hits,
    }
    if source == "hy_umi":
        summary["admitted_tables"] = sorted({e["table"] for e in meta})
        summary["input_frames"] = sum(e["stop"] - e["base"] for e in meta)
        summary["holdout_rule"] = "existing IDs for 000-004, big-endian SHA256[:4] % 50 == 0 thereafter"
    else:
        summary["source_fps"] = Counter(e["source_fps"] for e in meta)
        summary["input_frames"] = sum(e["length"] for e in meta)
        summary["parquets"] = len(jobs)
    atomic(audit / "scan_summary.json", summary)
    atomic(audit / "system.json", {"role": "system", "content": system_prompt(source == "hy_umi")})
    files = [
        "scan_summary.json",
        "strata.json",
        "strata_uint8.bin",
        "tasks.json",
        "system.json",
        "tables.json" if source == "hy_umi" else "videos.jsonl",
    ]
    atomic(
        audit / "scan_manifest.json",
        {"source": source, "parts": [p for p, _ in parts], "hashes": {f: digest(audit / f) for f in files}},
    )
    print(compact(summary), flush=True)


def scan(source, data, dest, workers, limit):
    from multiprocessing import get_context

    audit = dest / "audit"
    (audit / "parts").mkdir(parents=True, exist_ok=True)
    raw, jobs = scan_jobs(source, data, audit, workers, limit)
    process = partial(scan_part, raw=raw, wm=data / "processed/llm_wm", dest=dest)
    print(source, len(jobs), "parts", flush=True)
    with ProcessPoolExecutor(
        min(workers, len(jobs)), mp_context=get_context("forkserver"), initializer=setup, initargs=(data,)
    ) as pool:
        for i, _ in enumerate(pool.map(process, jobs), 1):
            if i % 10 == 0:
                print(source, i, "parts", flush=True)
    summarize(source, dest, raw, jobs, limit)


@lru_cache(maxsize=2)
def system_prompt(umi):
    import fineart_semantic
    import hy_umi

    prompt = hy_umi.prompt() if umi else fineart_semantic.prompt(NAMES)
    return prompt.replace("attached every turn", "when present").replace(
        "(without images)", "(images may be included)"
    )


def _check_jpeg(data, umi, location):
    """Materialize any decodable JPEG, including dark or occluded camera frames."""
    from PIL import Image

    if (
        not isinstance(data, bytes)
        or not 0 < len(data) <= 32 * 1024 * 1024
        or not data.startswith(b"\xff\xd8")
        or not data.endswith(b"\xff\xd9")
    ):
        raise ValueError(f"Invalid image at {location}")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG",)) as image:
            image.load()
            if image.width <= 0 or image.height <= 0:
                raise ValueError("Invalid JPEG dimensions")
            if image.mode != "RGB":
                image.convert("RGB").load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Invalid image at {location}") from exc


def extract_video_bytes(raw, meta, frames):
    from io import BytesIO

    import av
    from build_fineart_event_manifest import frames_at

    for i, camera in enumerate(VIEWS):
        wanted = sorted(k for k, (_, hits) in frames.items() if not hits[i])
        if not wanted:
            continue
        with av.open(str(raw / meta["videos"][camera][0])) as video:
            stream = video.streams.video[0]
            stream.codec_context.thread_count = 1
            # Use the exact grid PTS if the source float32 could not represent it.
            times = [
                frames[k][0] if abs(frames[k][0] - k / meta["source_fps"]) <= 1e-4 else k / meta["source_fps"]
                for k in wanted
            ]
            for k, (frame, _, issue) in zip(wanted, frames_at(video, stream, times), strict=True):
                name = filenames(meta, k)[i]
                if issue or round(frame.time * meta["source_fps"]) != k:
                    raise ValueError(f"Video timestamp mismatch at {name}: {issue}")
                data = BytesIO()
                frame.to_image().save(data, format="JPEG", quality=92)
                yield i, k, data.getvalue()


@lru_cache(maxsize=2)
def open_table(raw, name, version):
    import lance

    return lance.dataset(lance_path(raw, name), version=version)


def extract_lance_bytes(raw, table, version, wanted):
    ds = open_table(raw, table, version)
    columns = ["observation_images_cam_" + v for v in VIEWS]
    for i in range(0, len(wanted), 512):
        batch = wanted[i : i + 512]
        rows = ds.take([r[0] for r in batch], columns=columns + ["episode_index", "frame_index"])
        for (k, meta, frame, hits), row in zip(batch, rows.to_pylist(), strict=True):
            if row["episode_index"] != meta["episode"] or row["frame_index"] != frame:
                raise ValueError(f"Lance row mismatch at {table}/{k}")
            for camera, (hit, column) in enumerate(zip(hits, columns, strict=True)):
                if not hit:
                    image = row[column]
                    _check_jpeg(image, True, f"{table}/{k}/{VIEWS[camera]}")
                    yield (k, camera), image


def progress(path, checksum, files, action, *args):
    if (
        path.exists()
        and path.read_text().strip() == checksum
        and all(file.is_file() and file.stat().st_size for file in files)
    ):
        return
    action(*args)
    atomic(path, (checksum + "\n").encode())


def _episodes(path, skip):
    with gzip.open(path, "rt") as stream:
        for j, line in enumerate(stream):
            if j not in skip:
                episode = json.loads(line)
                frames = {int(k): v for k, v in episode["frames"].items()}
                yield episode["meta"], frames, episode["windows"]


def _legacy_markers(journal, names, checksum):
    expected = checksum.encode()

    def matches(name):
        return (journal / name).read_bytes().strip() == expected

    if len(names) < 2:
        return set(filter(matches, names))
    with ThreadPoolExecutor(min(16, len(names))) as pool:
        return {name for name, ok in zip(names, pool.map(matches, names), strict=True) if ok}


def _pack_metadata(dest, journal, part):
    """Validate the committed identity and byte count without reading the pack."""
    info = json.loads((journal / "pack.done").read_bytes())
    name = f"packs/{journal.name}.bin"
    path = dest / name
    if (
        not isinstance(info, dict)
        or info.get("part_sha256") != part["sha256"]
        or info.get("skip") != sorted(part["skip"])
        or info.get("path") != name
        or any(type(info.get(k)) is not int or info[k] <= 0 for k in ("bytes", "images"))
        or any(not isinstance(info.get(k), str) or not re.fullmatch("[0-9a-f]{64}", info[k])
               for k in ("sha256", "index_sha256"))
        or not path.is_file()
        or path.stat().st_size != info["bytes"]
    ):
        raise ValueError(f"Invalid pack metadata at {journal}")
    return info


def _clear_pack(journal):
    (journal / "pack.done").unlink(missing_ok=True)
    (journal / "pack_index.json").unlink(missing_ok=True)


def _clear_pending(dest, journal):
    (dest / f"packs/{journal.name}.bin.pending").unlink(missing_ok=True)
    for split in SPLITS:
        (journal / f"{split}.pending").unlink(missing_ok=True)


def _resume_counts(path, skip, markers, journal, committed):
    """Upgrade legacy FineART journals using episode markers, never individual JPEG stats."""
    index = path.with_suffix(".index")
    records = None
    if index.is_file():
        records = [
            (r["episode"], r["validation"], len(r["tasks"]), r["history"])
            for j, r in enumerate(json.loads(index.read_bytes())) if j not in skip
        ]
    if not committed and (records is None or len(records) != len(markers)):
        records = [
            (meta["episode"], meta["validation"], len(windows), sum(frame_keys(w)[0] is not None for w in windows))
            for meta, _, windows in _episodes(path, skip)
        ]
    expected = {s: Counter() for s in SPLITS}
    if records is not None:
        for ep, validation, samples, history in records:
            if not committed and f"ep{ep:05d}.done" not in markers:
                return None
            split = "test" if validation else "train"
            expected[split].update(samples=samples, with_history=history)

    counts = {s: Counter() for s in SPLITS}
    uses_pack = False
    for split, totals in counts.items():
        samples = views = history = 0
        with (journal / f"{split}.jsonl").open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                images, messages = row["images"], row["messages"]
                if not line.endswith("\n") or len(messages) not in (3, 5) or len(images) != 3 * (len(messages) // 2):
                    return None
                uses_pack = uses_pack or any(isinstance(x, str) and ".bin@" in x for x in images)
                samples += 1
                views += len(images)
                history += len(messages) == 5
        if samples:
            totals.update(samples=samples, images=views, with_history=history)
        if records is not None and any(totals[k] != expected[split][k] for k in ("samples", "with_history")):
            return None
    return counts, uses_pack


def _pack_plan(path, skip, markers):
    """Keep the extraction plan only. Replay windows in scan order after committing the pack."""
    videos, missing, legacy, required = [], [], set(), set()
    for meta, frames, _ in _episodes(path, skip):
        if "table" in meta:
            missing.extend((k, meta, frame, hits) for k, (frame, hits) in frames.items() if not all(hits))
            continue
        ep = meta["episode"]
        if f"ep{ep:05d}.done" in markers:
            legacy.add(ep)
            continue
        keys = [(ep, k, i) for k, (_, hits) in frames.items() for i, hit in enumerate(hits) if not hit]
        if keys:
            required.update(keys)
            videos.append((meta, frames))

    # Legacy chunk numbers refer to the original sorted list, before removing completed rows.
    missing.sort(key=lambda r: r[0])
    wanted = []
    for start in range(0, len(missing), 1024):
        chunk = missing[start : start + 1024]
        if f"rows-{start}.done" in markers:
            legacy.update(r[0] for r in chunk)
        else:
            wanted.extend(chunk)
            required.update((k, i) for k, _, _, hits in chunk for i, hit in enumerate(hits) if not hit)
    return videos, wanted, legacy, required


def _pack_images(raw, versions, videos, wanted):
    for meta, frames in videos:
        for camera, k, data in extract_video_bytes(raw, meta, frames):
            key = (meta["episode"], k, camera)
            _check_jpeg(data, False, key)
            yield key, data
    if wanted:
        table = wanted[0][1]["table"]
        if any(meta["table"] != table for _, meta, _, _ in wanted):
            raise ValueError("Mixed Lance tables in one part")
        yield from extract_lance_bytes(raw, table, versions[table], wanted)


def _load_pack(dest, journal, part, required):
    info = _pack_metadata(dest, journal, part)
    data = (journal / "pack_index.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != info["index_sha256"] or info["images"] != len(required):
        return None
    index = {}
    offset = 0
    # The JSON object is written in append order. Check for gaps, overlaps and foreign paths.
    for name, ref in json.loads(data).items():
        key = tuple(map(int, name.split(":")))
        length = int(ref.rsplit(":", 1)[-1])
        if (key not in required or key in index or not 0 < length <= 32 * 1024 * 1024
                or ref != f"../{info['path']}@{offset}:{length}"):
            return None
        index[key] = ref
        offset += length
    if offset == info["bytes"] and index.keys() == required:
        return index
    return None


def _materialize_pack(dest, journal, part, required, images):
    if not required:
        _clear_pack(journal)
        return {}
    try:
        index = _load_pack(dest, journal, part, required)
    except (FileNotFoundError, ValueError, TypeError, AttributeError):
        index = None
    if index is not None:
        return index

    (journal / "pack.done").unlink(missing_ok=True)
    name = f"packs/{journal.name}.bin"
    final = dest / name
    final.parent.mkdir(exist_ok=True)
    pending = final.with_suffix(".bin.pending")
    index, offset, hasher = {}, 0, hashlib.sha256()
    with pending.open("wb") as out:
        for key, data in images:
            if key not in required or key in index:
                raise ValueError(f"Unexpected image {key} in {name}")
            out.write(data)
            hasher.update(data)
            index[key] = f"../{name}@{offset}:{len(data)}"
            offset += len(data)
        if index.keys() != required:
            raise ValueError(f"Missing images in {name}")
        out.flush()
        os.fsync(out.fileno())
    pending.replace(final)
    payload = compact({":".join(map(str, k)): v for k, v in index.items()}).encode()
    atomic(journal / "pack_index.json", payload)
    atomic(journal / "pack.done", {
        "part_sha256": part["sha256"], "skip": sorted(part["skip"]), "path": name,
        "bytes": offset, "images": len(index), "sha256": hasher.hexdigest(),
        "index_sha256": hashlib.sha256(payload).hexdigest(),
    })
    return index


def materialize_part(part, *, dest, raw, versions):
    audit = dest / "audit"
    path = audit / part["file"]
    checksum = part["sha256"]
    if digest(path) != checksum:
        raise ValueError(f"Scan changed at {path}")
    stem = path.name.split(".")[0]
    journal = audit / "progress" / stem
    journal.mkdir(parents=True, exist_ok=True)
    skip = set(part["skip"])
    existing = set(os.listdir(journal))
    done = journal / "part.done"
    committed = "part.done" in existing and done.is_file() and done.read_bytes().strip() == checksum.encode()
    fineart = stem.startswith("file-")
    names = [n for n in existing if n.startswith("ep" if fineart else "rows-") and n.endswith(".done")]
    markers = set() if committed else _legacy_markers(journal, names, checksum)
    if (committed or fineart) and all((journal / f"{s}.jsonl").is_file() for s in SPLITS):
        try:
            resumed = _resume_counts(path, skip, markers, journal, committed)
            if resumed is not None:
                counts, uses_pack = resumed
                if uses_pack:
                    _pack_metadata(dest, journal, part)
                elif "pack.done" in existing or "pack_index.json" in existing:
                    _clear_pack(journal)
                if not committed:
                    atomic(done, (checksum + "\n").encode())
                _clear_pending(dest, journal)
                return journal, counts
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            # Incomplete split, obsolete metadata or corrupt sidecar. Replay the verified scan.
            pass

    done.unlink(missing_ok=True)
    if committed:
        markers = _legacy_markers(journal, names, checksum)
    videos, wanted, legacy, required = _pack_plan(path, skip, markers)
    index = _materialize_pack(dest, journal, part, required, _pack_images(raw, versions, videos, wanted))
    system = json.loads((audit / "system.json").read_bytes())
    counts = {k: Counter() for k in SPLITS}
    with (journal / "train.pending").open("w") as train, (journal / "test.pending").open("w") as test:
        for meta, frames, windows in _episodes(path, skip):
            umi = "table" in meta
            ep = meta["episode"]
            split = "test" if meta["validation"] else "train"
            for row in windows:
                images = []
                for k in frame_keys(row):
                    if k is None:
                        continue
                    for i, (name, hit) in enumerate(zip(filenames(meta, k), frames[k][1], strict=True)):
                        if hit:
                            images.append(hit)
                        elif (k if umi else ep) in legacy:
                            images.append("../images/" + name)
                        else:
                            images.append(index[(k, i) if umi else (ep, k, i)])
                messages = [system, *row["messages"]]
                if len(images) != 3 * (len(messages) // 2) or len(images) != sum(
                    m["content"].count("<image>") for m in messages
                ):
                    raise ValueError(f"Misaligned visual history at {meta}")
                print(
                    compact({"messages": messages, "images": images}), file=test if meta["validation"] else train
                )
                counts[split].update(samples=1, images=len(images), with_history=int(len(messages) == 5))
        for out in (train, test):
            out.flush()
            os.fsync(out.fileno())
    for split in SPLITS:
        (journal / f"{split}.pending").replace(journal / f"{split}.jsonl")
    atomic(done, (checksum + "\n").encode())
    _clear_pending(dest, journal)
    return journal, counts


def materialize(source, data, dest, workers):
    from multiprocessing import get_context

    audit = dest / "audit"
    manifest = json.loads((audit / "scan_manifest.json").read_bytes())
    if manifest["source"] != source or any(digest(audit / f) != h for f, h in manifest["hashes"].items()):
        raise ValueError("Frozen scan integrity check failed")
    summary = json.loads((audit / "scan_summary.json").read_bytes())
    versions = {}
    raw = data / "lerobot/FineART"
    if source == "hy_umi":
        raw = data / "tencent/Hy-Embodied-0.5-VLA-Data"
        versions = {
            t["table"]: t["version"] for t in json.loads((audit / "tables.json").read_bytes()) if t["complete"]
        }
    process = partial(materialize_part, dest=dest, raw=raw, versions=versions)
    parts = manifest["parts"]
    if len({Path(p["file"]).name.split(".")[0] for p in parts}) != len(parts):
        raise ValueError("Duplicate part stem in scan manifest")
    results = [None] * len(parts)
    pool = ProcessPoolExecutor(
        min(workers, len(parts)), mp_context=get_context("forkserver"), initializer=setup, initargs=(data,)
    )
    try:
        futures = {pool.submit(process, part): i for i, part in enumerate(parts)}
        for done, future in enumerate(as_completed(futures), 1):
            results[futures[future]] = future.result()
            if done % 10 == 0 or done == len(parts):
                print(f"{source} {done}/{len(parts)} parts", flush=True)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    counts, checksums, publish = {}, {}, []
    packs = Counter(files=0, bytes=0, images=0)
    for part, (journal, _) in zip(parts, results, strict=True):
        if (journal / "pack.done").is_file():
            info = _pack_metadata(dest, journal, part)
            packs.update(files=1, bytes=info["bytes"], images=info["images"])
            checksums[info["path"]] = info["sha256"]
    counts["packs"] = dict(packs)
    for split, name in SPLITS.items():
        totals = sum((c[split] for _, c in results), Counter())
        if totals["samples"] != summary[name].get("windows", 0) or totals["with_history"] != summary[name].get(
            "with_history", 0
        ):
            raise ValueError(f"Scan count mismatch in {name}")
        counts[split] = dict(totals)
        (dest / split).mkdir(exist_ok=True)
        final = dest / split / f"{name}.jsonl"
        tmp = final.with_suffix(".pending")
        hasher = hashlib.sha256()
        with tmp.open("wb") as out:
            for journal, _ in results:
                with (journal / f"{split}.jsonl").open("rb") as file:
                    while block := file.read(4 << 20):
                        out.write(block)
                        hasher.update(block)
        checksums[str(final.relative_to(dest))] = hasher.hexdigest()
        publish.append((tmp, final))
    for tmp, final in reversed(publish):
        tmp.replace(final)
    atomic(audit / "counts.json", counts)
    for file in ["counts.json", "scan_manifest.json", *manifest["hashes"]]:
        checksums[f"audit/{file}"] = digest(audit / file)
    for part in parts:
        checksums[f"audit/{part['file']}"] = part["sha256"]
    atomic(audit / "SHA256SUMS", "".join(f"{h}  {file}\n" for file, h in checksums.items()).encode())
    print(source, counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=os.environ.get("DATA_DIR"), required="DATA_DIR" not in os.environ
    )
    parser.add_argument("--phase", choices=("scan", "materialize", "all"), required=True)
    parser.add_argument("--source", choices=SOURCES)
    parser.add_argument("--limit-episodes", type=int)
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit_episodes is not None and args.limit_episodes < 1):
        parser.error("workers and limit-episodes must be positive")
    # Forkserver children inherit these before importing NumPy and Lance.
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    os.environ.setdefault("LANCE_CPU_THREADS", "2")
    os.environ.setdefault("LANCE_IO_THREADS", "4")
    data = args.data_dir.resolve()
    setup(data)
    base = data / "processed/llm_wm/wm_fast_v1"
    if args.limit_episodes:
        base /= f"pilot-{args.limit_episodes}"
    for source in [args.source] if args.source else SOURCES:
        dest = base / (source + "_history")
        if args.phase in ("scan", "all"):
            scan(source, data, dest, args.workers, args.limit_episodes)
        if args.phase in ("materialize", "all"):
            materialize(source, data, dest, args.workers)


if __name__ == "__main__":
    main()
