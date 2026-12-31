"""Compile one instruction and a verified training demonstration into a bounded edge trial."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from tools.sim import nero_records, nero_table
from tools.sim.nero_eval import errors, p95
from tools.sim.nero_lab import ROOT, frozen, save
from wmllm.agent.rua.nero_instruction import parse_instruction
from wmllm.agent.rua.nero_trial import HZ, STEP, Follow
from wmllm.env.kinematics import asset_sha256, digest
from wmllm.env.nero_twin import Twin
from wmllm.real2sim import dataset_dir


def layout(rgb, colors):
    points, slots, scores = nero_table.locate(rgb, colors)
    patches = []
    for (x, y), c, score in zip(points, colors, scores, strict=True):
        u = round(x + (640 - x) * 0.066)
        body = rgb[y + 51 : y + 78, u - 20 : u + 20].mean(axis=(0, 1))
        evidence = nero_table.appearance(body[::-1])
        if score < 2 or not np.isfinite(body).all() or evidence[nero_table.COLORS.index(c)] < 8:
            raise ValueError(f"Insufficient evidence for the {c} cup")
        patches.append(body.round(1).tolist())
    return {"pixels": points.tolist(), "slots": slots, "rgb": patches}


def alignment(rgb, program):
    now = layout(rgb, program["colors"])
    ref = program["layout"]
    delta = np.subtract(ref["pixels"], now["pixels"])
    offset = float(np.linalg.norm(delta, axis=1).max())
    color_gap = float(abs(np.subtract(now["rgb"], ref["rgb"])).max())
    return {
        "observed": now,
        "target": ref,
        "max_px": offset,
        "max_rgb": color_gap,
        "shift_px": dict(zip(program["colors"], delta.tolist(), strict=True)),
        "matched": now["slots"] == ref["slots"] and offset <= 6 and color_gap <= 18,
    }


def check_layout(rgb, program):
    report = alignment(rgb, program)
    if not report["matched"]:
        raise ValueError(f"Cup or coaster mismatch, largest rim displacement {report['max_px']:.1f} px")
    return report["observed"]


def retime(record):
    # Follow the path the arms actually took. Reuse the requested opening (under
    # load the measured gap need not exert any holding force on a new cup).
    q = record.state.copy()
    q[1:, [7, 15]] = record.commands[:-1, [7, 15]]
    segments = np.abs(np.diff(q, axis=0)).reshape(-1, 2, 8) / STEP
    count = np.maximum(1, np.ceil(segments.max(axis=(1, 2))).astype(int))
    edges = np.r_[0, np.cumsum(count)]
    if edges[-1] >= 18000:
        raise ValueError("Trial too long")
    ticks = np.arange(edges[-1] + 1)
    path = np.stack([np.interp(ticks, edges, col) for col in q.T], axis=1)
    stages = [{"name": name, "tick": int(edges[s.start])} for name, s in record.stages.items()]
    stages[0]["tick"] = 0
    return path.round(8).tolist(), edges, stages


def preview(program, servo):
    follower = Follow(program)
    twin = Twin(servo, follower.path[0])
    states = []
    while True:
        command = follower.next(twin.state)
        if command is None:
            return np.array(states)
        states.append(twin.step(command))


def compile_trial(bundle, root, row, instruction, colors):
    exports = bundle["recipe"]["simplified_head_exports"]
    record = nero_records.read(root, row, exports)
    if (
        record.score != 5
        or record.colors != colors
        or record.evidence != bundle["training"][row["episode"]]["inputs"]
    ):
        raise ValueError("Changed or ineligible training data")
    meta = json.loads((root / row["episode"] / "meta.json").read_bytes())
    if (meta["firmware"], meta["speed_percent"], meta["eef_execution"]) != ("1.21", 15, False):
        raise ValueError("Unsupported Nero recording settings")
    rgb = nero_table.head_frame(root, row, exports)
    path, edges, stages = retime(record)
    program = {
        "schema": "nero_trial_v1",
        "hz": HZ,
        "instruction": instruction,
        "colors": colors,
        "parent": digest(bundle),
        "example": row["episode"],
        "source": row["source"],
        "evidence": record.evidence,
        "layout": layout(rgb, colors),
        "path": path,
        "stages": stages,
        "runtime": runtime(),
    }
    predicted = preview(program, bundle["servo"])
    metrics = p95(errors(predicted[edges], record.state, record.flange))
    limits = bundle["recipe"]["p95_limits"]["policy"]
    if any(metrics[k] > limit for k, limit in limits.items()):
        raise ValueError(f"Trial exceeds imitation thresholds {metrics}")
    program["self_check"] = metrics
    return program, rgb


def runtime():
    return {
        file: asset_sha256(ROOT / file)
        for file in (
            "wmllm/agent/rua/nero_trial.py",
            "wmllm/agent/rua/nero_instruction.py",
            "wmllm/agent/rua/driver.py",
            "wmllm/agent/rua/contracts.py",
            "wmllm/agent/rua/tools.py",
            "tools/sim/nero_trial.py",
            "tools/sim/nero_table.py",
            "examples/real_robot/nero_edge.py",
        )
    }


def build(bundle, root, instruction, example=None):
    colors = parse_instruction(instruction)
    task = bundle["tasks"][str(len(colors) - 1)]
    allowed = {x["episode"] for x in task["examples"] if x["colors"] == colors}
    rejected = {}
    for row in bundle["split"]["train"]:
        name = row["episode"]
        if name not in allowed or bundle["training"][name]["score"] != 5 or (example and example != name):
            continue
        try:
            program, rgb = compile_trial(bundle, root, row, instruction, colors)
        except ValueError as exc:
            rejected[name] = str(exc)
            continue
        return program, rgb, rejected
    raise ValueError(f"无匹配顺序且通过检查的 5 分训练示教。{rejected}")


def publish(folder, program, rgb, rejected):
    import cv2

    version = digest(program)
    packet = {"version": version, "program": program}
    report = {
        k: program[k]
        for k in ("instruction", "parent", "colors", "layout", "example", "stages", "self_check")
    }
    report.update(
        version=version,
        ticks=len(program["path"]),
        seconds=len(program["path"]) / HZ,
        rejected=rejected,
        hardware=None,
    )
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise ValueError("Choose an empty output folder")
    save(folder / "trial.json", packet)
    save(folder / "report.json", report)
    if not cv2.imwrite(str(folder / "reference.png"), rgb[:, :, ::-1]):
        raise OSError("Cannot save the layout reference")
    with zipfile.ZipFile(folder / "nero.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ("trial.json", "report.json", "reference.png"):
            archive.write(folder / name, name)
    save(
        folder / "replay.json",
        {
            "label": f"Nero · {program['instruction']} · {program['example']}",
            "mode": "trial",
            "version": version,
            "report": digest(report),
            "archive": asset_sha256(folder / "nero.zip"),
        },
    )
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--instruction", required=True)
    p.add_argument("--example", help="Optional five-star training episode, e.g. replay_both_pick75")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)
    root = (dataset_dir({"dataset": "collected_data"}) / "nero_collect_data/replay").resolve()
    result = build(frozen(args.bundle.resolve()), root, args.instruction, args.example)
    print(json.dumps(publish(args.out_dir, *result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
