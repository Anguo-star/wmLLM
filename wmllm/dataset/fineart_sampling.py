"""Task-stratified row order and episode-disjoint validation for FineART FAST."""

import json
import re
from collections import defaultdict
from itertools import groupby

import numpy as np

from .split_files import _location_index


def _episode_ranges(path):
    """Index runs of frames belonging to one episode, in source-file order."""
    episode_path = re.compile(rb'"images"\s*:\s*\[\s*"[^"]*/ep(\d+)/')

    def episode(line):
        match = episode_path.search(line)
        if match is None:
            raise ValueError(f"Missing FineART episode image path in {path}")
        return int(match[1])

    ranges = []
    with path.open("rb") as stream:
        for episode_id, lines in groupby(stream, key=episode):
            user = json.loads(next(lines))["messages"][-2]["content"]
            task = json.loads(user.rsplit("<image>\n", 1)[-1])["task"]
            ranges.append((task, episode_id, 1 + sum(1 for _ in lines)))
    width = max((len(task) for task, _, _ in ranges), default=1)
    return np.array(ranges, dtype=[("task", f"U{width}"), ("episode", "i8"), ("rows", "i8")])


def task_rows(shards, validation):
    """Both splits read the same pool. Hold out whole episodes with a fixed split seed."""
    _, ranges = _location_index(shards, _episode_ranges, 4)
    episodes = defaultdict(lambda: defaultdict(list))
    start = 0
    for task, episode, count in ranges:
        episodes[task][episode].append((start, start + count))
        start += count

    split_rng = np.random.default_rng(42)
    groups = []
    for task in sorted(episodes):
        by_episode = episodes[task]
        ids = split_rng.permutation(sorted(by_episode))
        # Keep singleton tasks in train. For well represented tasks, validate across episodes.
        held_out = min(8, max(1, len(ids) // 10)) if len(ids) > 1 else 0
        selected = ids[:held_out] if validation else ids[held_out:]
        spans = [span for ep in selected for span in by_episode[ep]]
        if spans:
            groups.append(np.concatenate([np.arange(a, b) for a, b in spans]))
    if not groups:
        raise ValueError("FineART validation needs at least one task with two independent episodes")
    return groups


def stratified_order(groups, seed, *, validation, limit):
    """Shuffle within tasks and space each task's draws evenly through the stream."""
    rng = np.random.default_rng(seed)
    positions, samples = [], []
    for rows in groups:
        rng.shuffle(rows)
        draws = rows[:limit] if validation else rows
        slots = np.arange(len(draws)) + rng.random()
        # Validation gives every task one draw per round. Train preserves task frequencies.
        positions.append(slots if validation else slots / len(rows))
        samples.append(draws)
    order = np.argsort(np.concatenate(positions), kind="stable")[:limit]
    return np.concatenate(samples)[order]
