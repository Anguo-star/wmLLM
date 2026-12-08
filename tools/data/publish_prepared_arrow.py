"""Expose a completed HF generator cache under a stable, mount-relative dataset path."""

import argparse
import json
import os
from pathlib import Path
import time


def publish(source, target):
    if source.name.endswith(".incomplete"):
        raise ValueError(f"Dataset generation still in progress: {source}")
    info = json.loads((source / "dataset_info.json").read_text())
    if info["builder_name"] != "generator" or set(info["features"]) != {"messages", "images"}:
        raise ValueError(f"Expected prepared multimodal chat data: {source}")
    split = info["splits"]["train"]
    lengths = split.get("shard_lengths")
    if lengths:
        if sum(lengths) != split["num_examples"]:
            raise ValueError(f"Row count disagrees with shard inventory: {source}")
        names = {f"generator-train-{i:05d}-of-{len(lengths):05d}.arrow" for i in range(len(lengths))}
    else:
        names = {"generator-train.arrow"}
    if missing := names.difference(os.listdir(source)):
        raise ValueError(f"Missing {len(missing)} declared files in {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not (target.is_symlink() and target.resolve() == source.resolve()):
        target.symlink_to(os.path.relpath(source, target.parent), target_is_directory=True)
    print(f"Ready: {split['num_examples']:,} rows in {len(names):,} Arrow shards at {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("sources", type=Path, nargs="+", help="Equivalent completed HF generator cache paths")
    parser.add_argument("--wait", action="store_true", help="Wait for the first equivalent cache to finish")
    args = parser.parse_args()
    if any(p.name.endswith(".incomplete") for p in args.sources):
        parser.error("Supply the final cache paths, without .incomplete")
    print(f"Looking for a completed source for {args.target}", flush=True)
    while True:
        source = next((p for p in args.sources if (p / "dataset_info.json").is_file()), None)
        if source is not None:
            if args.target.is_symlink() and args.target.resolve() in {p.resolve() for p in args.sources}:
                source = args.target.resolve()
            publish(source, args.target)
            break
        if not args.wait:
            parser.error("No completed source cache found")
        time.sleep(60)
