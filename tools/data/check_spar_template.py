"""Offline smoke test of the SPAR streaming reader and target-model Swift training labels."""

import argparse
import copy
import json
from itertools import groupby
from pathlib import Path

from wmllm.dataset import DatasetSpec
from wmllm.dataset.spar import VIEWS, compact, shard_index, summary_paths
from wmllm.protocols.robot_profile import source_embodiment_policy


def load_train_template(model, *, model_type=None, template_type=None, max_length=8192,
                        add_non_thinking_prefix=True, enable_thinking=False, padding_free=False):
    """Use the target model's own processor. The SPAR decoder is only needed at conversion."""
    from swift.model import get_model_processor
    from swift.template import get_template

    _, processor = get_model_processor(str(model), load_model=False, download_model=False, model_type=model_type)
    template = get_template(processor, template_type=template_type, max_length=max_length,
                            truncation_strategy="raise", add_non_thinking_prefix=add_non_thinking_prefix,
                            enable_thinking=enable_thinking, padding_free=padding_free)
    template.set_mode("train")
    return template


def checked_spans(template, row, *, encoded=None):
    """Verify whole supervised responses, including only template-declared wrappers."""
    meta = template.template_meta
    suffix = "".join(p if isinstance(p, str) else template.tokenizer.decode(p) for p in meta.suffix)
    if not suffix:
        raise ValueError("Training template lacks an assistant terminator")
    prefix = meta.non_thinking_prefix if template.add_non_thinking_prefix else ""
    targets = []
    for message in row["messages"]:
        # Match the training bridge's handling of Arrow nulls.
        if message.get("loss") is None:
            message.pop("loss", None)
        if message["role"] == "assistant" and message.get("loss", True):
            answer = message["content"] + suffix
            targets.append({answer, prefix + answer} if prefix else {answer})
    count = len(row["images"])
    if encoded is None:
        encoded = template.encode(row)
    spans = []
    for supervised, items in groupby(enumerate(encoded["labels"]), key=lambda pair: pair[1] != -100):
        if supervised:
            positions, tokens = zip(*items)
            spans.append({"start": positions[0], "stop": positions[-1] + 1,
                          "text": template.tokenizer.decode(list(tokens))})
    if not targets or len(spans) != len(targets) or any(
        span["text"] not in allowed for span, allowed in zip(spans, targets, strict=True)
    ):
        raise ValueError("Supervised tokens differ from the expected assistant messages")
    grid = encoded.get("image_grid_thw")
    if (grid is not None and len(grid) != count) or (count and grid is None and "pixel_values" not in encoded):
        raise ValueError("Missing or mismatched encoded images")
    return len(encoded["input_ids"]), spans


def check_batch(template, rows):
    """Verify Swift sequence boundaries, loss masks and image order after collation."""
    import torch

    # The Swift collator pops media from its inputs.
    batch = template.data_collator([dict(row) for row in rows])
    if getattr(template, "padding_free", False):
        offsets = [0]
        for i, row in enumerate(rows):
            if row["labels"][0] != -100:
                raise ValueError(f"Supervised cross-sample boundary in row {i}")
            start = offsets[-1]
            stop = start + len(row["input_ids"])
            offsets.append(stop)
            for field in ("input_ids", "labels"):
                if batch[field][0, start:stop].tolist() != list(row[field]):
                    raise ValueError(f"Collation changed {field} in row {i}")
            if batch["text_position_ids"][0, start:stop].tolist() != list(range(stop - start)):
                raise ValueError(f"Incorrect text positions in row {i}")
        if batch["input_ids"].shape != (1, offsets[-1]):
            raise ValueError("Unexpected padding in concatenated batch")
        for field in ("cu_seq_lens_q", "cu_seq_lens_k"):
            if field not in batch or batch[field].tolist() != offsets:
                raise ValueError(f"Incorrect sequence boundaries in {field}")
    else:
        mask = batch["attention_mask"].bool()
        if mask.shape[0] != len(rows) or (batch["labels"][~mask] != -100).any():
            raise ValueError("Unexpected batch size or supervised padding")
        for i, row in enumerate(rows):
            for field in ("input_ids", "labels"):
                if batch[field][i, mask[i]].tolist() != list(row[field]):
                    raise ValueError(f"Collation changed {field} in row {i}")
    for field in ("image_grid_thw", "pixel_values"):
        start = 0
        for row in rows:
            expected = row.get(field)
            if expected is None:
                continue
            stop = start + len(expected)
            if field not in batch or not torch.equal(batch[field][start:stop], expected):
                raise ValueError(f"Missing or reordered {field}")
            start = stop
        if field in batch and len(batch[field]) != start:
            raise ValueError(f"Unexpected extra {field}")


def template_specs(data, shards_root, *, source=None, embodiment=None, allow_sample=False):
    """Use the training reader's indexed selection for filtered checks."""
    if source is None and embodiment is None:
        selections = [(None, None)]
    else:
        entries = shard_index(Path(shards_root).parent)["shards"]
        selections = sorted({(e["source"], e["embodiment_tag"]) for e in entries
                             if (source is None or e["source"] == source)
                             and (embodiment is None or e["embodiment_tag"] == embodiment)})
        if not selections:
            raise ValueError("No indexed SPAR source/embodiment matches")
    for src, tag in selections:
        if src is None:
            grounding = any(json.loads(p.read_text())["segments"].get("grounding_2d3d")
                            for p in summary_paths(data))
        else:
            grounding = "grounding_2d3d" in source_embodiment_policy(src, tag)
        for name in (*VIEWS, "rotation"):
            if name == "grounding_2d3d" and not grounding:
                continue
            options = {"shards_root": shards_root, "view": "control" if name == "rotation" else name,
                       "rotation": name == "rotation", "allow_sample": allow_sample,
                       "source": src, "embodiment": tag}
            label = name if len(selections) == 1 else f"{src}_{tag}_{name}"
            yield DatasetSpec(name=label, type="spar", path=str(data), options=options)


def main():
    from wmllm.dataset.materialize import materialize

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--shards-root", required=True)
    parser.add_argument("--source")
    parser.add_argument("--embodiment")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-type")
    parser.add_argument("--template")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--allow-sample", action="store_true")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    template = load_train_template(args.model.resolve(), model_type=args.model_type,
                                   template_type=args.template, max_length=args.max_length)
    report = {}
    masked = False
    for spec in template_specs(args.data, args.shards_root, source=args.source,
                               embodiment=args.embodiment, allow_sample=args.allow_sample):
        name = spec.name
        data = materialize(spec, streaming=True, limit=args.samples)
        sizes = []
        for row in data:
            if not masked and spec.options["view"] == "control" and len(row["messages"]) >= 5:
                altered = copy.deepcopy(row)
                altered["messages"][2]["loss"] = False
                checked_spans(template, altered)
                masked = True
            length, spans = checked_spans(template, row)
            if length > args.max_length:
                raise ValueError("Template exceeded the configured sequence length")
            sizes.append((length, sum(s["stop"] - s["start"] for s in spans)))
        if not sizes:
            raise ValueError(f"Empty {name} view")
        report[name] = {"n": len(sizes), "longest": max(s[0] for s in sizes), "supervised": sum(s[1] for s in sizes)}
    if not masked:
        raise ValueError("No multi-turn example for the mask test")
    print(compact(report))


if __name__ == "__main__":
    main()
