import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from tools.sim.prepare_bimanual import allocate
from tools.sim.prepare_inspatio import balanced
from wmllm.api import TaskSpec
from wmllm.env.bimanual_code.env import ALL_SCENARIO_NAMES, layout_key
from wmllm.env.inspatio import scene_config
from wmllm.env.inspatio.layouts import layouts
from wmllm.eval.state_predict import _benchmark_cases, main
from wmllm.trainer.rl import check_task_splits


def test_geometry_split_ignores_color_and_seed():
    records = []
    for i, name in enumerate(ALL_SCENARIO_NAMES):
        for j in range(8):
            seed = 10 * i + j
            obj = {"pos_cm": [max(0, j - 1), 2, 3], "name": "block", "color": seed}
            key = layout_key(name, {"objects": [obj]})
            records.append((name, seed, key, ({"seed": seed}, ["miss"])))
    rows, audit, rejected = allocate(records, {records[-1][2]}, 1)
    n = len(ALL_SCENARIO_NAMES)
    assert sum(rejected.values()) == n + 1
    assert len({row["geometry"] for row in audit}) == 6 * n
    assert {s: len(v) for s, v in rows.items()} == {
        "train": 4 * n,
        "validation": n,
        "test": n,
    }
    assert all(r["metadata"]["split"] == s for s, split in rows.items() for r in split)
    with pytest.raises(ValueError, match="Insufficient"):
        allocate(records, set(), 2)


def test_split_roles_and_no_repeated_seeds(tmp_path):
    def write(split, seed):
        task = TaskSpec(
            env_name="bimanual_code",
            task_id=f"task-{seed}",
            instruction="move",
            seed=seed,
            init_kwargs={
                "scenario_name": "dual_bin_sort",
                "seed": seed,
                "images": ["front.jpg"],
            },
            metadata={"split": split},
        )
        path = tmp_path / f"{split}.jsonl"
        path.write_text(json.dumps(task.to_dict()) + "\n")
        return path

    train, validation, test = (
        write("train", 1),
        write("validation", 2),
        write("test", 3),
    )
    cfg = {
        "backend": "bimanual_code",
        "task_manifest": train,
        "valid_task_manifest": validation,
    }
    check_task_splits(cfg, tmp_path)
    seed, spec = _benchmark_cases(test, (), 0, 0)["dual_bin_sort"][0]
    assert seed == 3
    assert spec.init_kwargs["images"] == [str(tmp_path / "front.jpg")]
    with pytest.raises(ValueError, match="held-out"):
        _benchmark_cases(train, (), 0, 0)
    with pytest.raises(SystemExit):
        main(["--bimanual-benchmark", "--task-manifest", str(validation)])
    with pytest.raises(ValueError, match="validation"):
        check_task_splits({**cfg, "valid_task_manifest": test}, tmp_path)
    write("validation", 1)
    with pytest.raises(ValueError, match="Repeated"):
        check_task_splits(cfg, tmp_path)


def test_reject_legacy_geometry_leakage(tmp_path):
    manifest = tmp_path / "train.jsonl"
    cfg = {"backend": "bimanual_code", "task_manifest": manifest}
    state = {"objects": [{"name": "cube", "pos_cm": [22, 63, 1.5]}]}
    opts = {"scenario_name": "dual_bin_sort", "state_0": state}
    manifest.write_text(
        "".join(json.dumps({"init_kwargs": opts, "seed": k}) + "\n" for k in (1, 2))
    )
    with pytest.raises(ValueError, match="Repeated RL geometry"):
        check_task_splits(cfg, tmp_path)
    manifest.write_text("")
    with pytest.raises(ValueError, match="Empty"):
        check_task_splits(cfg, tmp_path)


def test_piper_grid_and_post_qa():
    plan = (
        Path(__file__).resolve().parents[1]
        / "configs/real2sim/batches/piper_balanced.yaml"
    )
    cfg = {**scene_config()["batch"], **yaml.safe_load(plan.read_text())}
    public = {
        "cases": [
            {
                "case_id": product + side,
                "product": product,
                "side": side,
                "item_xy_m": [x, 0],
            }
            for product in ("can", "bottle")
            for side, x in (("left", -0.2), ("right", 0.2))
        ]
    }
    cases = layouts(public, cfg)["cases"]
    assert len(cases) == len({c["seed"] for c in cases}) == 320
    groups = {}
    for case in cases:
        key = tuple(case["offset_mm"])
        assert groups.setdefault(key, case["partition"]) == case["partition"]
    for split, n in (("train", 32), ("validation", 16), ("test", 16), ("shift", 16)):
        counts = Counter(
            (c["side"], c["product"]) for c in cases if c["partition"] == split
        )
        assert len(counts) == 4 and set(counts.values()) == {n}
    for split in ("train", "shift"):
        failed = next(c for c in cases if c["partition"] == split)
        passed = [c for c in cases if c is not failed]
        if split == "train":
            with pytest.raises(ValueError, match="Unbalanced"):
                balanced(cases, passed)
        else:
            assert len(balanced(cases, passed)) == 312
    with pytest.raises(ValueError, match="disjoint"):
        layouts(public, {**cfg, "shift_x_mm": [0]})
