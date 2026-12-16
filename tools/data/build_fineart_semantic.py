"""Build one deterministic, episode-isolated FineART semantic SFT subset."""

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from build_fineart_event_manifest import fk_trajectory, geometry, init_worker, joint_carriages
from build_fineart_pilot import active_subtask
from convert_fineart_actions import CAMERAS as SOURCES
from fineart_semantic import ARM_FRAMES, CAMERAS, HORIZON, TRAVEL_MM, candidates, chat, commands
from robot_profile import DEFAULT_PROFILE_PATH
from wmllm.dataset.fineart_sampling import stratified_order

FRAME = re.compile(rb"images/ep(\d+)/f(\d+)_cam_high\.jpg")
RESET = re.compile(r"\breturn\s+to\b.*\bhome\b", re.IGNORECASE)
PICK_PLACE = re.compile(r"Pick (?:&|and) place (.+)", re.IGNORECASE)


def compact(record):
    return json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def image_frames(path):
    frames = defaultdict(list)
    with path.open("rb") as f:
        for line in f:
            ep, frame = FRAME.search(line).groups()
            frames[int(ep)].append(int(frame))
    return frames


def stale_progress(timeline, timestamp, current, rng):
    """Perturb only the masked progress text. Keep measured states and actions intact."""
    if rng.random() < 0.5:
        return current
    if rng.random() < 0.5:
        earlier = [s for s in timeline if s.get("style") == "subtask" and s.get("content")
                   and s["timestamp"] < timestamp and s["content"].strip() != current]
        if earlier:
            return max(earlier, key=lambda s: s["timestamp"])["content"].strip()
    return "Return to Home Position"


def placement_instruction(task, rng):
    """Use only the task name, never the demonstrated subtask or action."""
    match = PICK_PLACE.fullmatch(task)
    if not match or rng.random() < 0.5:
        return task
    objects, by, qualifier = match[1].partition(" by ")
    verb = rng.choice(("Place", "Put", "Set"))
    if not re.search(r"\b(?:in|into|on|onto)\b", objects, re.IGNORECASE):
        objects += {"Place": "", "Put": " in place", "Set": " down"}[verb]
    return f"{verb} the {objects}{by}{qualifier}"


def windows(table, episode, frames, quota, assets, closed_loop=False, *, recovery=False, arm_frame=False):
    fk, mapping, _ = geometry(assets, DEFAULT_PROFILE_PATH)
    times = table["timestamp"].to_numpy()
    timeline = table["language_persistent"][0].as_py()
    ticks = sorted({v["timestamp"] for v in timeline if v.get("style") == "subtask" and v.get("content")})
    if not ticks:
        return
    boundaries = np.r_[np.searchsorted(times, ticks), len(times) - 1]
    starts = np.asarray(sorted(set(frames)))
    starts = starts[(starts >= boundaries[0]) & (starts < len(times) - 1)]
    if not len(starts):
        return
    states, actions = [table[k].combine_chunks().values.to_numpy().reshape(-1, 14)
                       for k in ("observation.state", "action")]
    if not (np.all(table["episode_index"].to_numpy() == episode)
            and np.array_equal(table["frame_index"].to_numpy(), np.arange(len(times)))
            and np.array_equal(states[1:], actions[:-1])):
        raise ValueError(f"Source frame mismatch in episode {episode}")
    # FineART action[t] equals state[t+1]. Compute FK once per recorded frame.
    poses = fk_trajectory(states, fk, mapping)
    grip = joint_carriages(states, mapping)

    def encode(start, stop, forward):
        span = slice(start, stop + 1)
        path = {a: x[span] for a, x in poses.items()}
        if forward:
            path = {a: ARM_FRAMES[forward] @ x for a, x in path.items()}
        opening = {a: x[span] for a, x in grip.items()}
        if any(x.min() < 0 or x.max() > TRAVEL_MM for x in opening.values()):
            return None
        result = commands(path, opening, sparse=closed_loop)
        if result is None:
            return None
        progress = active_subtask(timeline, times[start])["content"].strip()
        if progress:
            knots, steps, errors = result
            return (path, opening, progress, steps), knots, errors

    rng = np.random.default_rng([42, episode])
    history = np.random.default_rng([42, episode, 1])
    noise = np.random.default_rng([42, episode, 2])
    frames_rng = np.random.default_rng([42, episode, 3]) if arm_frame else None
    used = None
    for block, start, stop in candidates(starts, boundaries, poses, grip, quota, rng, prefer_starts=recovery):
        if block == used:
            continue
        # Choose without looking at the demonstrated action. Both turns share the same frame.
        forward = (None, None, "left", "right")[frames_rng.integers(4)] if arm_frame else None
        current = encode(start, stop, forward)
        if current is None:
            continue
        _, _, goal, _ = current[0]
        if recovery and RESET.search(goal):
            continue
        used = block
        previous = None
        audit = {"forward": forward} if forward else {}
        if recovery:
            onset = boundaries[np.searchsorted(boundaries, start, side="right") - 1]
            audit["subtask_offset"] = start - int(onset)
        if closed_loop and start > boundaries[0] and history.random() < 0.5:
            # Use only frames up to the observation, within one annotated subtask.
            boundary = boundaries[np.searchsorted(boundaries, start) - 1]
            first = max(int(boundary), start - HORIZON)
            if start - first >= 6 and (prior := encode(first, start, forward)):
                path, opening, progress, steps = prior[0]
                if recovery and progress == goal:
                    text = stale_progress(timeline, times[first], progress, noise)
                    if text != progress:
                        audit["original_progress"] = progress
                        progress = text
                previous = (first, (path, opening, progress, steps))
        yield start, current, previous, audit


def build_file(job, *, assets, work, recovered, closed_loop=False, recovery=False, arm_frame=False):
    source, fast, folder, plan = job
    dest = work / (source.stem + ".tsv")
    frames = image_frames(fast)
    raw = pq.ParquetFile(source)
    count = 0
    seen = set()
    with dest.open("w", encoding="utf-8") as out:
        for group in range(raw.num_row_groups):
            table = raw.read_row_group(group, columns=["episode_index", "frame_index", "timestamp",
                                                        "observation.state", "action", "language_persistent"])
            ep = int(table["episode_index"][0].as_py())
            if ep not in plan:
                continue
            seen.add(ep)
            task, validation, quota = plan[ep]
            images = frames[ep] if ep in frames else recovered[ep]
            base = folder if ep in frames else "recovered-episodes"
            rng = np.random.default_rng([ep, 42])
            origins = np.random.default_rng([ep, 42, 1])
            wording = np.random.default_rng([ep, 42, 2])
            augment = recovery and not validation
            samples = windows(table, ep, images, quota, assets, closed_loop, recovery=augment,
                              arm_frame=arm_frame and not validation)
            for start, (current, knots, errors), previous, metadata in samples:
                keep = [i for i in (0, 1) if validation or rng.random() >= 0.5] + [2, 3]
                names = tuple(CAMERAS[i] for i in keep)
                prefix = f"../../fineart_file_groups_7/{base}/images/ep{ep:05d}/f{start:06d}"
                paths = [f"{prefix}_{SOURCES[i]}.jpg" for i in keep]
                forward = metadata.get("forward")
                shifted = closed_loop and origins.random() < 0.5 and not forward
                instruction = placement_instruction(task, wording) if augment else task
                if instruction != task:
                    metadata["instruction"] = instruction
                messages = chat(instruction, *current, names, previous=previous and previous[1],
                                shifted=shifted, forward=forward)
                row = dict(messages=messages, images=paths)
                audit = dict(episode=ep, frame=start, task=task, knots=knots, camera_names=names,
                             paths=paths, errors=errors, validation=validation)
                if closed_loop:
                    audit.update(previous_frame=previous and previous[0], shifted=shifted)
                audit.update(metadata)
                out.write(compact(audit) + "\t" + compact(row) + "\n")
                count += 1
    if seen != set(plan):
        raise ValueError(f"Missing episodes {set(plan) - seen}")
    return source.stem, count


def order(groups, size, validation):
    if size < len(groups):
        raise ValueError("Select at least one sample per task")
    # A round per task gives scarce tasks every available example without repeating frames.
    arrays = [np.array(groups[key]) for key in sorted(groups)]
    selected = stratified_order(arrays, 42, validation=True, limit=size)
    if len(selected) != size:
        raise ValueError(f"Only {len(selected)} candidates for {size} requested")
    if validation:
        return selected
    # Keep the first complete round, space each remaining task according to its capped frequency.
    first = selected[:len(arrays)]
    mask = np.zeros(max(a.max() for a in arrays) + 1, dtype=bool)
    mask[selected[len(first):]] = True
    if size == len(first):
        return first
    rest = [a[mask[a]] for a in arrays if mask[a].any()]
    return np.r_[first, stratified_order(rest, 42, validation=False, limit=size - len(first))]


def publish(work, plan, args):
    rows = []
    groups = [defaultdict(list), defaultdict(list)]
    for part in sorted(work.glob("*.tsv")):
        with part.open("rb") as stream:
            for line in stream:
                info, sample = line.split(b"\t", 1)
                meta = json.loads(info)
                groups[meta["validation"]][meta["task"]].append(len(rows))
                rows.append((info, sample))

    orders = []
    for validation, size in enumerate((args.train_rows, args.val_rows)):
        expected = {t for t, v, _ in plan.values() if validation == v}
        if expected != set(groups[validation]):
            raise ValueError(f"Missing or unexpected tasks {expected ^ set(groups[validation])}")
        orders.append(order(groups[validation], size, validation))

    root = args.output
    root.mkdir()
    (root / "audit").mkdir()
    shutil.copyfile(args.plan, root / "audit/plan.json")
    for filename, indices in zip(("train/train.jsonl", "test/validation.jsonl"), orders):
        path = root / filename
        path.parent.mkdir()
        with path.open("wb") as out, (root / "audit" / path.name).open("wb") as audit:
            for i in indices:
                info, sample = rows[i]
                audit.write(info + b"\n")
                out.write(sample)
        print(path, len(indices))


def generate(args):
    root = args.data / "processed/llm_wm"
    if args.output.exists() or args.output.parent.resolve() != root.resolve():
        raise ValueError(f"Output must be a new sibling of {root / 'fineart_fast'}")
    # Reuse the frozen split even when the source collection acquires more episodes.
    plan = json.loads(args.plan.read_text())
    sizes = Counter(task for task, val, _ in plan.values() if not val)
    groups = defaultdict(dict)
    for episode, (task, val, stem) in plan.items():
        quota = 30 if val else min(52, max(1, 9800 // sizes[task]))
        groups[stem][int(episode)] = task, val, quota

    recovered = image_frames(root / "fineart_file_groups_7/recovered-episodes/candidates.jsonl")
    jobs = []
    for stem, episodes in sorted(groups.items()):
        fast = (root / "fineart_fast/train" / f"chunk-000_{stem}.jsonl").resolve(strict=True)
        folder = f"runs/{fast.parents[3].name}/events"
        source = args.data / "lerobot/FineART/data/chunk-000" / f"{stem}.parquet"
        jobs.append((source, fast, folder, episodes))
    with TemporaryDirectory(prefix="fineart-") as tmp:
        recovery = args.recovery or args.arm_frame
        process = partial(build_file, work=Path(tmp), assets=args.assets, recovered=recovered,
                          closed_loop=args.closed_loop or recovery, recovery=recovery, arm_frame=args.arm_frame)
        with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
            for stem, count in pool.map(process, jobs):
                print(stem, count, flush=True)
        publish(Path(tmp), plan, args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "assets", "output", "plan"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--closed-loop", action="store_true", help="Use sparse actions, prior demonstrations and shifted origins")
    mode.add_argument("--recovery", action="store_true", help="Closed-loop training with task starts and progress correction")
    mode.add_argument("--arm-frame", action="store_true", help="Recovery with random arm-forward coordinates")
    p.add_argument("--train-rows", type=int, default=600000)
    p.add_argument("--val-rows", type=int, default=1920)
    generate(p.parse_args())
