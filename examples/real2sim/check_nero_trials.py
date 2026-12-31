"""Check instruction coverage and first-frame admission on the frozen test group, offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.sim import nero_records, nero_table, nero_trial
from tools.sim.nero_lab import frozen, save
from wmllm.agent.rua.nero_trial import START, match_state
from wmllm.env.kinematics import digest
from wmllm.real2sim import dataset_dir


def screen(bundle, root):
    recipe = bundle["recipe"]
    if nero_records.partition(nero_records.inventory(root), recipe) != bundle["split"]:
        raise ValueError("Recording inventory changed")
    seen = {r["inputs"]["telemetry"] for r in bundle["training"].values()}
    seen.update(r["telemetry"] for r in bundle["development"].values())
    rows = []
    programs = {}
    for row in bundle["split"]["test"]:
        r = nero_records.read(root, row, recipe["simplified_head_exports"])
        if r.evidence["telemetry"] in seen:
            raise ValueError("Test telemetry reused")
        instruction = "→".join(r.colors)
        case = {"episode": r.episode, "instruction": instruction, "admitted": False}
        rows.append(case)
        if instruction not in programs:
            try:
                programs[instruction] = nero_trial.build(bundle, root, instruction)[0]
            except ValueError as exc:
                programs[instruction] = str(exc)
        program = programs[instruction]
        if isinstance(program, str):
            case["reason"] = program
            continue
        case.update(example=program["example"], version=digest(program))
        rgb = nero_table.head_frame(root, row, recipe["simplified_head_exports"])
        try:
            nero_trial.check_layout(rgb, program)
            match_state(r.state[0], program["path"][0], START)
        except ValueError as exc:
            case["reason"] = str(exc)
            continue
        case["admitted"] = True
    return {
        "parent": digest(bundle),
        "cases": rows,
        "test": len(rows),
        "matched": sum("version" in r for r in rows),
        "admitted": sum(r["admitted"] for r in rows),
        "hardware": None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output file")
    root = (dataset_dir({"dataset": "collected_data"}) / "nero_collect_data/replay").resolve()
    report = screen(frozen(args.bundle.resolve()), root)
    save(args.out, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
