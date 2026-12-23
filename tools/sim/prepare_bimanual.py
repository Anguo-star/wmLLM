"""Make disjoint Trossen RL manifests. Only offline inspection sees reference actions."""

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools.data.synthesize_bimanual_causal_traces import _save_frames
from wmllm.api import TaskSpec
from wmllm.env.bimanual_code import ALL_SCENARIO_NAMES, BimanualCodeEnvBackend
from wmllm.env.bimanual_code.env import layout_key


def inspect(jobs, out):
    env = BimanualCodeEnvBackend(timeout_s=180)
    results = []
    try:
        for name, seed in jobs:
            item = env.inspect_scenario(name, seed=seed, render_init=True)
            nominal, negatives = item["nominal"], item["counterfactuals"]
            passed = nominal["task_success"] and nominal["ee_delta_verified"]
            valid = negatives and all(
                not (r["task_success"] or r["ee_delta_task_success"]) and r["intended_failure_matched"]
                for r in negatives
            )
            if not passed or not valid:
                results.append((name, seed, None, "reference" if not passed else "counterfactual"))
                continue
            frames = item["frames_0"]
            if len({f["camera"] for f in frames if f["data_b64"]}) != 4:
                raise ValueError(f"Missing camera at {seed}")
            paths = _save_frames(frames, out / "frames" / str(seed), "t0", base_dir=out)
            row = TaskSpec(
                env_name="bimanual_code",
                task_id=f"{name}_s{seed}",
                seed=seed,
                instruction=item["instruction"],
                init_kwargs={
                    "scenario_name": name,
                    "seed": seed,
                    "images": paths,
                    "arms_0": item["arms_0"],
                    "render_init": True,
                    "render_steps": False,
                    "causal_trace_eval": True,
                },
            ).to_dict()
            results.append(
                (
                    name,
                    seed,
                    layout_key(name, item["state_0"]),
                    (row, [r["expected_failure_code"] for r in negatives]),
                )
            )
    finally:
        env.close()
    return results


def allocate(records, seen, blocks):
    """Each six neighboring layouts supply four train, one validation and one test."""
    groups = defaultdict(list)
    rejected = Counter()
    for name, seed, key, data in sorted(records):
        if key is None:
            rejected[name, data] += 1
        elif key in seen:
            rejected[name, "duplicate"] += 1
        else:
            seen.add(key)
            groups[name].append((key, data))
    rng = random.Random(1216)
    result = defaultdict(list)
    audit = []
    for name in ALL_SCENARIO_NAMES:
        candidates = groups[name]
        if len(candidates) < 6 * blocks:
            raise ValueError(f"Insufficient valid {name} layouts: {len(candidates)}. Increase --reserve")
        selected = sorted(candidates[: 6 * blocks])
        for start in range(0, len(selected), 6):
            chunk = selected[start : start + 6]
            rng.shuffle(chunk)
            for (key, (row, codes)), split in zip(
                chunk, ["train"] * 4 + ["validation", "test"], strict=True
            ):
                row["metadata"] = {"split": split}
                row["layout_index"] = len(result[split])
                result[split].append(row)
                audit.append(
                    {"seed": row["seed"], "split": split, "geometry": key, "negative_checks": codes}
                )
    for rows in result.values():
        rng.shuffle(rows)
    return result, audit, {"/".join(k): v for k, v in sorted(rejected.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=50)
    parser.add_argument("--reserve", type=int, default=40)
    parser.add_argument(
        "--exclude", type=Path, nargs="+", default=[], help="Optional additional manifests with state_0 to exclude"
    )
    args = parser.parse_args()
    if min(args.workers, args.blocks) < 1 or args.reserve < 0:
        parser.error("Positive workers and blocks, nonnegative reserve required")
    seen = set()
    for file in args.exclude:
        for line in file.read_text().splitlines():
            kw = json.loads(line)["init_kwargs"]
            seen.add(layout_key(kw["scenario_name"], kw["state_0"]))
    out = args.out_dir.resolve()
    out.mkdir(parents=True)
    jobs = [
        (name, 50000 + i * len(ALL_SCENARIO_NAMES) + j)
        for i in range(6 * args.blocks + args.reserve)
        for j, name in enumerate(ALL_SCENARIO_NAMES)
    ]
    n = min(args.workers, len(jobs))
    with ThreadPoolExecutor(n) as pool:
        futures = [pool.submit(inspect, jobs[i::n], out) for i in range(n)]
        records = [r for f in futures for r in f.result()]
    splits, audit, rejected = allocate(records, seen, args.blocks)
    selected = {r["seed"] for r in audit}
    for _, seed, key, data in records:
        if key is not None and seed not in selected:
            for image in data[0]["init_kwargs"]["images"]:
                (out / image).unlink()
            (out / "frames" / str(seed)).rmdir()
    for name, rows in {**splits, "audit": audit}.items():
        with (out / f"{name}.jsonl").open("w") as stream:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=stream)
    summary = {
        "candidates": len(records),
        "rejected": rejected,
        "selected": len(audit),
        "negative_checks": sum(len(x["negative_checks"]) for x in audit),
        "by_split": {
            k: dict(Counter(r["init_kwargs"]["scenario_name"] for r in rows))
            for k, rows in splits.items()
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
