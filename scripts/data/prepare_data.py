#!/usr/bin/env python3
"""Prepare the registered train and validation sources in an SFT recipe without training."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wmllm.dataset import deserialize_dataset_specs
from wmllm.trainer.sft import configure_data_paths, dataset_arguments, read_options, read_recipe


def main(argv):
    if "--help" in argv or "-h" in argv:
        print("Usage: python scripts/data/prepare_data.py --TRAIN_CONFIG=recipe.yaml [--DATASET_NUM_PROC=N]")
        return
    env = os.environ
    env.setdefault("WM_AG_DATA", str(ROOT.parent.parent))
    env.setdefault("WM_RUNTIME", str(Path(env["WM_AG_DATA"]) / "wm_runtime"))
    dry_run, extra = read_options(argv, env)
    if dry_run or extra or not env.get("TRAIN_CONFIG"):
        raise SystemExit("Pass --TRAIN_CONFIG=<training YAML> and supported dataset overrides.")
    _, _, recipe, _, sources = read_recipe(env, ROOT)
    configure_data_paths(env)
    env.pop("WM_DATASET_SPECS", None)
    dataset_arguments(sources, recipe, env, ROOT, set())
    if "WM_DATASET_SPECS" not in env:
        raise SystemExit("Expected registered sources in datasets.train or datasets.val.")
    workers = int(env.get("DATASET_NUM_PROC") or recipe.get("dataset_num_proc", 1))
    if workers < 1:
        raise SystemExit("dataset_num_proc must be positive")

    # Import HF datasets after applying the recipe's cache environment.
    from wmllm.dataset.materialize import materialize

    print(f"Prepared data directory: {env['prepared_data_dir']}", flush=True)
    for spec in deserialize_dataset_specs(env["WM_DATASET_SPECS"]):
        print(f"Preparing {spec.split}/{spec.swift_id} from {spec.path}", flush=True)
        rows = len(materialize(spec, limit=spec.samples, num_proc=workers))
        print(f"Ready: {spec.split}/{spec.swift_id}, {rows:,} rows", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
