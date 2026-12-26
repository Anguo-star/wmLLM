"""Check one streaming SFT recipe with the Swift training template, without loading model weights."""

import argparse
import json
import math
import os
from contextlib import ExitStack, closing
from pathlib import Path

import yaml

from tools.data.check_spar_template import (
    check_batch,
    checked_spans,
    load_train_template,
)
from wmllm._yaml import UniqueKeyLoader
from wmllm.dataset import SparSource, create_dataset_source, parse_datasets_config
from wmllm.dataset.spar import sample_indices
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


def _shares(weights):
    if not weights or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in weights.values()):
        raise ValueError("Expected finite positive target weights")
    total = sum(weights.values())
    return {name: value / total for name, value in weights.items()}


def solve_weights(calibration, targets):
    """Solve group and within-group source token shares, preserving per-source stream draw ratios.

    Each group has weight and sources. Each source has weight and streams (Swift ID -> draw weight).
    Skipped draws contribute zero tokens. The returned weights sum to one.
    """
    result = {}
    groups = _shares({name: group["weight"] for name, group in targets.items()})
    for group, budget in groups.items():
        sources = targets[group]["sources"]
        shares = _shares({name: source["weight"] for name, source in sources.items()})
        for name, share in shares.items():
            mix = _shares(sources[name]["streams"])
            mean = 0.0
            for stream, ratio in mix.items():
                if stream in result:
                    raise ValueError(f"Duplicate stream: {stream}")
                row = calibration.get(stream, {})
                if (not 0 < row.get("accepted", 0) <= row.get("draws", 0)
                        or row.get("tokens", 0) <= 0):
                    raise ValueError(f"Missing usable calibration for {stream}")
                mean += ratio * row["tokens"] / row["draws"]
            for stream, ratio in mix.items():
                result[stream] = budget * share * ratio / mean
    return _shares(result)


def _streams(spec):
    source = create_dataset_source(spec, validate=False)
    if not isinstance(source, SparSource):
        return {spec.swift_id: (1.0, source)}
    return {s.id if source.tasks is not None else spec.swift_id: (s.probability, s.reader)
            for s in source.substreams()}


def _calibrated(row, old, probability, name):
    if (not isinstance(old, dict)
            or any(type(old.get(k)) is not int for k in ("accepted", "draws", "tokens", "supervised"))
            or not 0 < old["accepted"] <= old["draws"]
            or not 0 < old["supervised"] <= old["tokens"]
            or ("skipped" in old and old["skipped"] != old["draws"] - old["accepted"])):
        raise ValueError(f"Missing usable calibration for {name}")
    for key in ("tokens", "supervised", "accepted"):
        row[key] = probability * old[key] / old["draws"]


def plan(recipe, calibration=None, *, global_batch_size=None):
    """Estimate stream exhaustion from compiled manifests, without loading images or Swift."""
    train, weights = sampling(recipe)
    batch = global_batch_size
    if batch is None:
        batch = recipe.get("global_batch_size", recipe.get("max_global_batch_size"))
    if type(batch) is not int or batch < 1:
        raise ValueError("Set a positive global_batch_size or max_global_batch_size")
    budget = recipe["max_steps"] * batch
    result = {}
    capacities = {}
    precision = 2  # Retain the flat report format and avoid rounding away small shares in mixtures.
    for spec, outer in zip(train, weights or [1.0], strict=True):
        streams = _streams(spec)
        if spec.swift_id not in streams:
            precision = 12
        for name, (ratio, source) in streams.items():
            if name in result:
                raise ValueError(f"Duplicate stream: {name}")
            probability = outer * ratio
            row = result[name] = {"draw_pct": round(100 * probability, 12)}
            capacity = spec.samples if len(streams) == 1 else None
            if isinstance(source, SparSource):
                source.validate()
                count = source.window_count()
                if count is not None:
                    row["windows"] = count
                else:
                    count = source.window_count(lower_bound=True)
                    if count is not None:
                        row["min_windows"] = count
                if count is not None:
                    if source.max_passes > 1:
                        row["max_passes"] = source.max_passes
                        if count:
                            key = "expected_passes_upper" if "min_windows" in row else "expected_passes"
                            row[key] = round(budget * probability / count, 4)
                    available = count * source.max_passes
                    capacity = min(capacity or available, available)
            if capacity:
                capacities[name] = (capacity, probability)
            if calibration is not None:
                _calibrated(row, calibration.get(name), probability, name)
        # A sample override caps the entire Swift dataset, independently of its child windows.
        if len(streams) > 1 and spec.samples:
            capacities[spec.swift_id] = (spec.samples, outer)
    if calibration is not None:
        budget /= sum(row.pop("accepted") for row in result.values())
        for key in ("tokens", "supervised"):
            total = sum(row[key] for row in result.values())
            for row in result.values():
                row[key + "_pct"] = round(100 * row.pop(key) / total, precision)
    for name, (capacity, _) in capacities.items():
        if name not in result:
            result[name] = {"samples": capacity}
    from scipy.stats import binom

    draws = math.ceil(budget)
    if capacities:
        first = min(capacities, key=lambda key: capacities[key][0] / capacities[key][1])
        result[first]["first_exhausted"] = True
    for name, (capacity, probability) in capacities.items():
        row = result[name]
        row["draws_to_exhaustion"] = round(capacity / probability)
        row["draws_p99"] = int(binom.ppf(0.99, draws, probability))
        row["exhaustion_probability"] = float(binom.sf(capacity - 1, draws, probability))
        if recipe["stopping_strategy"] == "first_exhausted" and row["draws_p99"] >= capacity:
            row["warning"] = ("Expected to exhaust before max_steps" if draws * probability >= capacity
                              else "99th percentile reaches stream capacity")
    return result


def _trace(streams, seed, stack):
    """Match Swift rows against independently read single views, including masks and JPEG order."""
    names = tuple(streams)
    readers = {}
    for i in sample_indices((ratio for ratio, _ in streams.values()), seed):
        name = names[i]
        if name not in readers:
            readers[name] = stack.enter_context(closing(streams[name][1].iter_records()))
        expected = next(readers[name], None)
        if expected is None:
            raise ValueError(f"Unexpected extra Swift draw for {name}")
        yield name, expected


def check(recipe, samples, *, batch_size=None):
    with ExitStack() as stack:
        return _check(recipe, samples, batch_size, stack)


def _check(recipe, samples, batch_size, stack):
    from swift.dataset import load_dataset

    from wmllm.trainer.backends.swift.dataset_bridge import (
        _CoveragePreprocessor,
        register_swift_dataset_specs,
    )

    train, weights = sampling(recipe)
    names = register_swift_dataset_specs(train)
    totals, traces = {}, {}
    robot = set()
    for spec, outer in zip(train, weights or [1.0], strict=True):
        streams = _streams(spec)
        for name, (ratio, reader) in streams.items():
            if name in totals:
                raise ValueError(f"Duplicate stream: {name}")
            totals[name] = {"weight": outer * ratio, "draws": 0, "accepted": 0, "skipped": 0, "tokens": 0, "supervised": 0}
            if isinstance(reader, SparSource):
                robot.add(name)
        if spec.swift_id not in streams:
            if recipe["dataset_shuffle"]:
                raise ValueError("SPAR substream tracing requires dataset_shuffle: false")
            traces[spec.swift_id] = _trace(streams, spec.seed, stack)
    rows, _ = load_dataset(names, streaming=True, strict=True, shuffle=recipe["dataset_shuffle"],
                           interleave_prob=weights, stopping_strategy=recipe["stopping_strategy"],
                           seed=recipe["seed"])
    model = expand_vars(recipe["model"], os.environ)
    template = load_train_template(model, model_type=recipe.get("model_type"), template_type=recipe.get("template"),
                                   max_length=recipe["max_length"], enable_thinking=recipe["enable_thinking"],
                                   add_non_thinking_prefix=recipe["add_non_thinking_prefix"],
                                   padding_free=recipe.get("padding_free", False))
    encode = _CoveragePreprocessor(template).preprocess
    pending = []
    accepted = 0
    for row in rows:
        name = row["dataset"]
        if name in traces:
            name, expected = next(traces[name])
            messages = [{k: v for k, v in message.items() if v is not None} for message in row["messages"]]
            if messages != expected["messages"] or row["images"] != expected["images"]:
                raise ValueError(f"Swift row disagrees with SPAR substream {name}")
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
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, help="Also verify Swift collation in batches of this size")
    parser.add_argument("--global-batch-size", type=int, help="Effective batch for --plan (defaults to recipe cap)")
    parser.add_argument("--plan", action="store_true", help="Read manifest counts and preview sample probabilities")
    parser.add_argument("--calibration", type=Path, help="Previous --samples JSON for the same streams and template")
    parser.add_argument("--solve-weights", type=Path, metavar="TARGETS",
                        help="YAML groups with weight and sources, each source with weight and streams (ID: draw weight)")
    args = parser.parse_args()
    if args.solve_weights and (not args.calibration or args.plan or args.batch_size):
        parser.error("--solve-weights needs --calibration and runs separately from --plan or --batch-size")
    if args.calibration and not (args.plan or args.solve_weights):
        parser.error("--calibration requires --plan or --solve-weights")
    if args.global_batch_size is not None and (args.global_batch_size < 1 or not args.plan):
        parser.error("--global-batch-size requires a positive size and --plan")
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
    if args.solve_weights:
        targets = yaml.load(args.solve_weights.read_text(), Loader=UniqueKeyLoader)
        result = solve_weights(calibration, targets)
        if set(result) != {name for spec in sampling(recipe)[0] for name in _streams(spec)}:
            parser.error("Target streams must match recipe Swift IDs")
    elif args.plan:
        result = plan(recipe, calibration, global_batch_size=args.global_batch_size)
    else:
        result = check(recipe, args.samples, batch_size=args.batch_size)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
