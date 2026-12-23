"""Add the previous observation to V9 action chats, keeping its turn and labels intact."""

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SPLITS = (("test", "validation"), ("train", "train"))
VIEWS = {"high": "overview", "low": "low_camera", "left_wrist": "left_camera", "right_wrist": "right_camera"}


def rows(parent, folder, name):
    audit = parent / "audit" / (name + ".jsonl")
    chats = parent / folder / (name + ".jsonl")
    with audit.open("rb") as a, chats.open("rb") as c:
        for meta, record in zip(a, c, strict=True):
            row, chat = json.loads(meta), json.loads(record)
            h = row["history_start"]
            messages = chat["messages"]
            if row["validation"] != (folder == "test") or len(messages) != (3 if h is None else 5):
                raise ValueError(f"Split or history mismatch in {row}")
            if h is not None:
                first = 0 if "table" in row else row["segment"]
                if not (
                    first <= h < row["start"]
                    and h + row["history_knots"][-1] == row["start"]
                    and messages[2].get("loss") is False
                ):
                    raise ValueError(f"Invalid history in {row}")
            yield row, chat


def fineart_frames(job):
    import av
    from build_fineart_event_manifest import frames_at

    directory, cameras, targets = job
    directory.mkdir(parents=True, exist_ok=True)
    count, worst = 0, 0.0
    for camera in cameras:
        name = camera["camera"].rsplit(".", 1)[1]
        indices = sorted(i for i, (_, views) in targets.items() if name in views)
        if not indices:
            continue
        with av.open(camera["video_path"]) as video:
            stream = video.streams.video[0]
            stream.codec_context.thread_count = 1
            # Restart at a keyframe for distant windows instead of decoding the whole episode.
            groups = [[]]
            for i in indices:
                if groups[-1] and i - groups[-1][-1] > 220:
                    groups.append([])
                groups[-1].append(i)
            for group in groups:
                times = [camera["video_origin_seconds"] + targets[i][0] for i in group]
                for i, (frame, error, issue) in zip(group, frames_at(video, stream, times), strict=True):
                    if issue:
                        raise ValueError(f"{directory.name}/{name}/{i}: {issue}")
                    file = directory / f"f{i:06d}_{name}.jpg"
                    frame.to_image().save(file, quality=92)
                    count += 1
                    worst = max(worst, error)
    return directory.name, count, worst


def fineart_jobs(raw, parent, dest):
    import numpy as np
    import pyarrow.parquet as pq
    from build_fineart_event_manifest import episode_catalog, regular_frame_times

    wanted = defaultdict(lambda: defaultdict(set))
    for folder, name in SPLITS:
        for row, chat in rows(parent, folder, name):
            if (h := row["history_start"]) is not None:
                wanted[row["episode"]][h].update(Path(p).stem.split("_", 1)[1] for p in chat["images"])
    catalog = episode_catalog(raw)
    sources = {catalog[ep]["source"]["data_path"] for ep in wanted}
    for source in sorted(sources):
        pf = pq.ParquetFile(source)
        for group in range(pf.num_row_groups):
            t = pf.read_row_group(group, columns=["episode_index", "timestamp", "frame_index"], use_threads=False)
            ep = int(t["episode_index"][0].as_py())
            if ep not in wanted:
                continue
            entry = catalog[ep]
            ts = t["timestamp"].to_numpy()
            if not (
                np.all(t["episode_index"].to_numpy() == ep)
                and len(ts) == entry["expected_frames"]
                and np.array_equal(t["frame_index"].to_numpy(), np.arange(len(ts)))
                and regular_frame_times(ts, entry["action_target"]["fps"], ts.dtype)
            ):
                raise ValueError(f"Invalid source timeline {ep}")
            targets = {i: (float(ts[i]), views) for i, views in wanted.pop(ep).items()}
            yield dest / "images" / f"ep{ep:05d}", entry["current_images"], targets
    if wanted:
        raise ValueError(f"Missing episodes: {len(wanted)}")


def fineart(data, parent, dest, workers):
    audit = dest / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    path = audit / "frames.jsonl"
    done = {json.loads(s)[0] for s in path.read_text().splitlines()} if path.exists() else set()
    jobs = fineart_jobs(data / "lerobot/FineART", parent, dest)
    jobs = (job for job in jobs if job[0].name not in done)
    with ProcessPoolExecutor(workers) as pool, path.open("a") as out:
        for i, result in enumerate(pool.map(fineart_frames, jobs), 1):
            print(json.dumps(result), file=out, flush=True)
            if i % 500 == 0:
                print("Episodes", len(done) + i, flush=True)


def umi(data, parent, dest, workers):
    from build_hy_umi import download

    history = {}
    for folder, name in SPLITS:
        for row, _ in rows(parent, folder, name):
            if (h := row["history_start"]) is None:
                continue
            index = row["row"] - row["start"] + h
            history[row["table"], index] = {
                "table": row["table"],
                "episode": row["episode"],
                "row": index,
                "segment": row["segment"],
                "start": h,
            }
    digests = download(data / "tencent/Hy-Embodied-0.5-VLA-Data", dest, [list(history.values())], workers)
    (dest / "audit").mkdir(exist_ok=True)
    with (dest / "audit/history.jsonl").open("w") as output:
        for key, observation in sorted(history.items()):
            print(json.dumps(dict(observation, sha256=digests[key])), file=output)


def add_history(row, chat):
    """Align both user turns by their original row/frame, never by JSONL adjacency."""
    messages, images = chat["messages"], chat["images"]
    system, now = messages[0], messages[-2]
    if "table" in row:
        cams = ("high", "left_wrist", "right_wrist")
        prefix = f"{row['table']}/{row['row'] // 50000}/{row['row']}_"
    else:
        cams = tuple(Path(f).stem.split("_cam_", 1)[1] for f in images)
        prefix = f"ep{row['episode']:05d}/f{row['start']:06d}_cam_"
    views = ", ".join(VIEWS[c] for c in cams)
    markers = "<image>" * len(cams)
    if not (
        now["content"].startswith(markers)
        and f"\n\nIMAGES: {views}." in now["content"]
        and all(f.endswith(f"/images/{prefix}{c}.jpg") for f, c in zip(images, cams, strict=True))
    ):
        raise ValueError(f"Unexpected current frame or camera order in {row}")
    if "(without images)" not in system["content"]:
        raise ValueError("Expected the V9 previous-turn prompt")
    system["content"] = (
        system["content"]
        .replace("attached every turn", "when present")
        .replace("(without images)", "(images may be included)")
    )
    # Two V9 validation replacements live inside hy_umi_transitions rather than hy_umi_events.
    origin = "hy_umi_transitions" if "table" in row else "fineart_transitions"
    current = [f"../../{origin}/{f[3:]}" if f.startswith("../images/") else f for f in images]
    h = row["history_start"]
    if h is None:
        return {"messages": messages, "images": current}
    if "table" in row:
        index = row["row"] - row["start"] + h
        prefix = f"{row['table']}/{index // 50000}/{index}_"
    else:
        prefix = f"ep{row['episode']:05d}/f{h:06d}_cam_"
    previous = [f"../images/{prefix}{c}.jpg" for c in cams]
    messages[1]["content"] = markers + messages[1]["content"] + f"\n\nIMAGES: {views}."
    return {"messages": messages, "images": previous + current}


def write_chats(parent, dest):
    """Stage both splits outside the training paths and check episode isolation."""
    audit = dest / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    held_out = set()
    counts = {}
    for folder, name in SPLITS:
        stats = Counter()
        with (audit / (name + ".pending")).open("w", encoding="utf-8") as out:
            for row, chat in rows(parent, folder, name):
                episode = row.get("table"), row["episode"]
                if folder == "test":
                    held_out.add(episode)
                elif episode in held_out:
                    raise ValueError(f"Episode appears in both splits: {episode}")
                item = add_history(row, chat)
                if sum(m["content"].count("<image>") for m in item["messages"]) != len(item["images"]):
                    raise ValueError(f"Image count mismatch in {row}")
                stats["samples"] += 1
                stats["with_history"] += int(row["history_start"] is not None)
                stats["images"] += len(item["images"])
                print(json.dumps(item, ensure_ascii=False, separators=(",", ":")), file=out)
        counts[folder] = dict(stats)
    return counts


def check_files(base, files, workers):
    """Stat each distinct path once, including images inherited from the V9 directories."""
    from concurrent.futures import ThreadPoolExecutor
    from itertools import islice
    from stat import S_ISREG

    def check(path):
        info = path.stat()
        if not S_ISREG(info.st_mode) or not info.st_size:
            raise ValueError(f"Invalid image {path}")

    with ThreadPoolExecutor(workers) as pool:
        paths = (base / filename for filename in files)
        while batch := list(islice(paths, 4096)):
            list(pool.map(check, batch))


def image_files(dest, previous):
    paths = set()
    for _, name in SPLITS:
        with (dest / "audit" / (name + ".pending")).open("rb") as records:
            for line in records:
                for image in json.loads(line)["images"]:
                    if image.startswith("../images/") == previous:
                        paths.add(image.removeprefix("../"))
    return paths


def publish(dest, counts):
    audit = dest / "audit"
    for folder, name in SPLITS:
        (dest / folder).mkdir(exist_ok=True)
        (audit / (name + ".pending")).replace(dest / folder / (name + ".jsonl"))
    (audit / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=os.environ.get("DATA_DIR"), required="DATA_DIR" not in os.environ
    )
    parser.add_argument("--source", choices=("fineart", "hy_umi"), required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.data_dir / "processed/llm_wm"
    parent, dest = root / (args.source + "_transitions"), root / (args.source + "_history")
    build = fineart if args.source == "fineart" else umi
    build(args.data_dir, parent, dest, args.workers)
    counts = write_chats(parent, dest)
    for previous in (False, True):
        check_files(dest, image_files(dest, previous), args.workers)
    publish(dest, counts)
    print(counts)


if __name__ == "__main__":
    main()
