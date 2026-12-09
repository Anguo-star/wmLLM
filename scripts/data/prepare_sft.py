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
    if argv[:1] == ["resume"]:
        from argparse import ArgumentParser
        from wmllm.dataset.resume_arrow import resume_arrow

        parser = ArgumentParser(description="Finish publishing a stopped SFT Arrow build.")
        parser.add_argument("staging", type=Path, help="HF version directory ending in .incomplete")
        parser.add_argument("--workers", type=int, default=4, help="Concurrent shard copies or comparisons")
        args = parser.parse_args(argv[1:])
        resume_arrow(args.staging, args.workers)
        return
    if "--help" in argv or "-h" in argv:
        print("""Usage: python scripts/data/prepare_sft.py --TRAIN_CONFIG=recipe.yaml [options]
  --CODE_DIR=PATH           wmLLM checkout (default: this repository).
  --DATA_DIR=PATH           Dataset root containing processed/ and HoneyDataV2/.
  --TRAIN_CONFIG=PATH       SFT YAML defining train and validation sources.
  --DATASET_NUM_PROC=N      Workers for building an unlimited split (YAML: dataset_num_proc).
  --prepared_data_dir=PATH  Shared parent for prepared Arrow datasets.
  --rebuild_dataset=true    Rebuild a matching dataset (default: reuse).
  resume --help             Recover a stopped build with complete staged Arrow shards.""")
        return
    env = os.environ
    dry_run, extra = read_options(argv, env)
    if dry_run or extra or not env.get("TRAIN_CONFIG"):
        raise SystemExit("Pass --TRAIN_CONFIG=<training YAML> and supported dataset overrides.")
    root = Path(env.get("CODE_DIR") or env.get("WM_ROOT") or ROOT)
    _, _, recipe, _, sources = read_recipe(env, root)
    configure_data_paths(env)
    env.pop("WM_DATASET_SPECS", None)
    dataset_arguments(sources, recipe, env, root, set())
    if "WM_DATASET_SPECS" not in env:
        raise SystemExit("Expected registered sources in datasets.train or datasets.validation.")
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
