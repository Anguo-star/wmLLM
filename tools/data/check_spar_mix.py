"""Check one streaming SFT recipe with the Swift training template, without loading model weights."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from tools.data.check_spar_template import (
    check_batch,
    checked_spans,
    load_train_template,
)
from wmllm._yaml import UniqueKeyLoader
from wmllm.dataset import create_dataset_source, parse_datasets_config
from wmllm.dataset.spar import SparSource
from wmllm.dataset.spec import expand_vars


def sampling(recipe):
    """Use the SFT parser for both previews and actual reads."""
    if not recipe["streaming"] or recipe["packing"] or not recipe["strict"]:
        raise ValueError("Expected strict streaming without packing")
    if "interleave_prob" in recipe or "dataset" in recipe:
        raise ValueError("Use datasets.train weights for this check, without Swift overrides")
    train, _, weights = parse_datasets_config(recipe["datasets"], os.environ, seed=recipe["seed"])
    if len(train) > 1 and (not weights or min(weights) <= 0):
        raise ValueError("Set positive sample weights for all streams")
    return train, weights


def plan(recipe, calibration=None):
    """Estimate stream exhaustion from compiled manifests, without loading images or Swift."""
    train, weights = sampling(recipe)
    budget = recipe["max_steps"] * recipe["global_batch_size"]
    result = {}
    for spec, probability in zip(train, weights or [1.0], strict=True):
        row = result[spec.swift_id] = {"draw_pct": round(100 * probability, 4)}
        source = create_dataset_source(spec, validate=False)
        if isinstance(source, SparSource):
            source.validate()
            count = source.window_count()
            if count is not None:
                row["windows"] = count
                row["draws_to_exhaustion"] = round(min(spec.samples or count, count) / probability)
        elif spec.samples:
            row["draws_to_exhaustion"] = round(spec.samples / probability)
        if calibration is not None:
            old = calibration.get(spec.swift_id, {})
            if not old.get("draws") or not old.get("accepted"):
                raise ValueError(f"Missing usable calibration for {spec.swift_id}")
            for key in ("tokens", "supervised", "accepted"):
                row[key] = probability * old[key] / old["draws"]
    if calibration is not None:
        budget /= sum(row.pop("accepted") for row in result.values())
        for key in ("tokens", "supervised"):
            total = sum(row[key] for row in result.values())
            for row in result.values():
                row[key + "_pct"] = round(100 * row.pop(key) / total, 2)
    for row in result.values():
        if (recipe["stopping_strategy"] == "first_exhausted"
                and row.get("draws_to_exhaustion", float("inf")) < budget):
            row["warning"] = "Expected to exhaust before max_steps"
    return result


def check(recipe, samples, *, batch_size=None):
    if batch_size and recipe.get("padding_free"):
        raise ValueError("--batch-size verification requires padding_free: false")

    from swift.dataset import load_dataset

    from wmllm.trainer.backends.swift.dataset_bridge import (
        _CoveragePreprocessor,
        register_swift_dataset_specs,
    )

    train, weights = sampling(recipe)
    names = register_swift_dataset_specs(train)
    robot = {name for name, spec in zip(names, train, strict=True)
             if isinstance(create_dataset_source(spec, validate=False), SparSource)}
    rows, _ = load_dataset(names, streaming=True, strict=True, shuffle=recipe["dataset_shuffle"],
                           interleave_prob=weights, stopping_strategy=recipe["stopping_strategy"],
                           seed=recipe["seed"])
    model = expand_vars(recipe["model"], os.environ)
    template = load_train_template(model, model_type=recipe.get("model_type"), template_type=recipe.get("template"),
                                   max_length=recipe["max_length"], enable_thinking=recipe["enable_thinking"],
                                   add_non_thinking_prefix=recipe["add_non_thinking_prefix"])
    encode = _CoveragePreprocessor(template).preprocess
    totals = defaultdict(Counter)
    pending = []
    accepted = 0
    for row in rows:
        name = row["dataset"]
        metrics = totals[name]
        metrics["draws"] += 1
        encoded = encode(row)
        if encoded is None:
            metrics["skipped"] += 1
            continue
        if name in robot:
            checked_spans(template, row, encoded=encoded)
        if batch_size:
            pending.append(encoded)
            if len(pending) == batch_size:
                check_batch(template, pending)
                pending.clear()
        labels = sum(int(token != -100) for token in encoded["labels"])
        if not labels:
            raise ValueError(f"No supervised tokens in {name}")
        metrics["accepted"] += 1
        metrics["tokens"] += len(encoded["input_ids"])
        metrics["supervised"] += labels
        accepted += 1
        if accepted == samples:
            break
    if accepted != samples:
        raise ValueError(f"Stream ended after {accepted} valid examples, expected {samples}")
    if pending:
        check_batch(template, pending)
    for key in ("tokens", "supervised"):
        total = sum(row[key] for row in totals.values())
        for metrics in totals.values():
            metrics[key + "_pct"] = round(100 * metrics[key] / total, 2)
    return {name: dict(weight=weight, **totals[name]) for name, weight in zip(names, weights or [1.0], strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, help="Also verify Swift collation in batches of this size")
    parser.add_argument("--plan", action="store_true", help="Read manifest counts and preview sample probabilities")
    parser.add_argument("--calibration", type=Path, help="Previous --samples JSON for the same streams and template")
    args = parser.parse_args()
    if args.calibration and not args.plan:
        parser.error("--calibration requires --plan")
    if args.samples <= 0:
        parser.error("samples must be positive")
    if args.batch_size is not None and (args.batch_size < 1 or args.plan):
        parser.error("--batch-size requires a positive size and a real sample run")
    root = Path(__file__).resolve().parents[2]
    os.environ.setdefault("CODE_DIR", str(root))
    os.environ.setdefault("DATA_DIR", str(root.parents[1] / "data"))
    os.environ.setdefault("MODELS_DIR", str(root.parents[1] / "models"))
    recipe = yaml.load(args.recipe.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
    os.environ.setdefault("HF_DATASETS_CACHE", expand_vars(recipe["ENV"]["HF_DATASETS_CACHE"], os.environ))
    calibration = json.loads(args.calibration.read_text()) if args.calibration else None
    result = plan(recipe, calibration) if args.plan else check(recipe, args.samples, batch_size=args.batch_size)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
