"""Finish publishing a stopped Hugging Face generator build from its staged files."""

import filecmp
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from filelock import FileLock


def resume_arrow(staging: Path, workers: int):
    staging = staging.resolve()
    if not staging.name.endswith(".incomplete") or workers < 1:
        raise ValueError("Expected a .incomplete directory and a positive worker count")
    target = staging.with_suffix("")  # HF publishes alongside the staging directory.
    metadata = "dataset_info.json"

    # Use the HF builder's lock. An active producer must finish or stop first.
    with FileLock(str(target) + "_builder.lock", timeout=0):
        info = json.loads((staging / metadata).read_text())
        split = info["splits"]["train"]
        lengths = split["shard_lengths"]
        if (info.get("builder_name") != "generator" or not lengths
                or set(info["features"]) != {"messages", "images"}
                or sum(lengths) != split["num_examples"]):
            raise ValueError("Expected a completed sharded SFT generator manifest")
        count = len(lengths)
        prefix = info["dataset_name"] + "-train"
        names = [f"{prefix}-{i:05d}-of-{count:05d}.arrow" for i in range(count)]
        if set(names) != {p.name for p in staging.glob("*.arrow")}:
            raise ValueError("Staged Arrow files do not match the manifest")
        if (target / metadata).exists():
            raise FileExistsError(f"Target already published: {target}")
        target.mkdir(exist_ok=True)
        # In-flight copies use a temporary name, including on a subsequent retry.
        def publish(name):
            src, dest = staging / name, target / name
            if dest.exists() and filecmp.cmp(src, dest, shallow=False):
                return
            temp = dest.with_suffix(dest.suffix + ".resume-tmp")
            shutil.copyfile(src, temp)
            if temp.stat().st_size != src.stat().st_size:
                raise OSError(f"Incomplete copy: {temp}")
            temp.replace(dest)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done, _ in enumerate(pool.map(publish, names), 1):
                if done % 100 == 0 or done == count:
                    print(f"Verified or copied {done}/{count} shards", flush=True)
        publish(metadata)
        print(f"Ready: {target}, {split['num_examples']:,} rows", flush=True)
