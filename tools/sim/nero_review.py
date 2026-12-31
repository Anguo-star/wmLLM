"""Audit local Nero edge trial logs. Only a separately judged run can have an outcome."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from wmllm.env.kinematics import asset_sha256, digest
from wmllm.real2sim import dataset_dir


def direct(folder, name):
    path = folder / name
    if path.resolve() != path or not path.is_file():
        raise ValueError("Missing or indirect trial file")
    return path


def inspect_run(folder, program, result):
    if result["mode"] != "execute" or result["parent"] != program["parent"]:
        raise ValueError("Expected a matching execution record")
    count = result["steps"]
    status = result["status"]
    path = program["path"]
    if (
        type(count) is not int
        or not 0 <= count <= len(path)
        or status not in ("aborted", "completed")
        or (status == "completed" and count != len(path))
    ):
        raise ValueError("Invalid completion status")
    errors = []
    images = []
    if count:
        log = direct(folder, "steps.jsonl")
        if asset_sha256(log) != result["trace"]:
            raise ValueError("Changed hardware trace")
        last = -1
        with log.open("rb") as f:
            for i, line in enumerate(f):
                tick = json.loads(line)
                if (
                    i >= count
                    or tick["tick"] != i
                    or tick["target"] != path[i]
                    or tick["wall_time_ns"] <= last
                    or type(tick["head"]) is not int
                    or tick["head"] < 0
                ):
                    raise ValueError("Trial command or clock mismatch")
                last = tick["wall_time_ns"]
                images.append(tick["head"])
                gap = [abs(q - r) for q, r in zip(tick["state"], path[max(i - 1, 0)], strict=True)]
                if len(gap) != 16 or not all(map(math.isfinite, gap)):
                    raise ValueError("Invalid measured state")
                errors.append(max(gap[:7] + gap[8:15]))
        if len(errors) != count:
            raise ValueError("Incomplete trace")
    verdict = None
    if (folder / "labels.json").exists():
        labels = json.loads(direct(folder, "labels.json").read_bytes())
        verdict = labels["success"]
        if (
            labels["version"] != result["version"]
            or not count
            or labels["trace"] != result["trace"]
            or type(verdict) is not bool
            or (verdict and status != "completed")
        ):
            raise ValueError("Inconsistent hardware verdict")
    return {
        "run": folder.name,
        "status": status,
        "steps": count,
        "success": verdict,
        "stage": result.get("stage"),
        "reason": result.get("reason"),
        "joint_rad_max": max(errors, default=None),
        "images": len(set(images)),
    }


def review(folder, root=None):
    packet = json.loads(direct(folder, "trial.json").read_bytes())
    version = packet["version"]
    if digest(packet["program"]) != version:
        raise ValueError("Changed trial")
    base = (root or dataset_dir({"dataset": "nero_trials"})).resolve()
    runs = []
    seen = set()
    for file in sorted(base.glob("*/trial_result.json")):
        if file.resolve() != file:
            continue
        try:
            result = json.loads(file.read_bytes())
            if result["version"] != version or result["mode"] != "execute":
                continue
            run = inspect_run(file.parent, packet["program"], result)
            if run["steps"]:
                if result["trace"] in seen:
                    raise ValueError("Duplicate hardware trace")
                seen.add(result["trace"])
            runs.append(run)
        except (ValueError, OSError, TypeError, KeyError, IndexError, OverflowError) as exc:
            runs.append({"run": file.parent.name, "error": str(exc)})
    return {"version": version, "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.trial.resolve(), args.root), ensure_ascii=False, indent=2))
