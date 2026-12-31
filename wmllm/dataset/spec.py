"""Unified dataset specification and YAML/CLI parsing for wmLLM."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from string import Template
from typing import Any

_ENTRY_KEYS = {"name", "type", "path", "split", "samples", "weight", "options"}
_IDENT_RE = re.compile(r"[A-Za-z0-9_]+")


def expand_vars(value: str, env: dict[str, str]) -> str:
    """Expand ${VAR} placeholders against ``env``."""
    return Template(value).safe_substitute(env)


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")
    return cleaned or "dataset"


@dataclass(frozen=True)
class DatasetSpec:
    """Normalized, backend-agnostic configuration for one dataset instance."""

    name: str
    path: str
    split: str = "train"
    samples: int | None = None
    weight: float | None = None
    options: dict[str, Any] = field(default_factory=dict)
    seed: int = 42
    swift_id: str = ""
    read_workers: int | None = None
    type: str | None = None

    @property
    def reader(self) -> str:
        """Legacy recipes use the registered reader name as the dataset name."""
        return self.type or self.name

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "path": self.path,
            "split": self.split,
            "samples": self.samples,
            "weight": self.weight,
            "options": dict(self.options),
            "seed": self.seed,
            "swift_id": self.swift_id,
            "read_workers": self.read_workers,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DatasetSpec:
        return cls(
            name=str(raw["name"]),
            type=raw.get("type"),
            path=str(raw["path"]),
            split=str(raw.get("split", "train")),
            samples=None if raw.get("samples") is None else int(raw["samples"]),
            weight=None if raw.get("weight") is None else float(raw["weight"]),
            options=dict(raw.get("options") or {}),
            seed=int(raw.get("seed", 42)),
            swift_id=str(raw.get("swift_id") or ""),
            read_workers=raw.get("read_workers"),
        )


def _parse_entry(
    raw: Any,
    *,
    section: str,
    index: int,
    env: dict[str, str],
    seed: int,
) -> dict[str, Any]:
    label = f"datasets.{section}[{index}]"
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a mapping with 'name' and 'path'")
    unknown = set(raw) - _ENTRY_KEYS
    if unknown:
        raise ValueError(
            f"{label} has unsupported keys {sorted(unknown)}; "
            f"allowed keys are {sorted(_ENTRY_KEYS)}"
        )
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label} is missing a non-empty 'name'")
    name = name.strip()
    reader = raw.get("type", name)
    if not isinstance(reader, str) or not reader.strip():
        raise ValueError(f"{label} ({name}) 'type' must be a non-empty reader name")

    raw_path = raw.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"{label} ({name}) is missing a non-empty 'path'")
    expanded_path = expand_vars(raw_path.strip(), env)

    split = raw.get("split", "train")
    if not isinstance(split, str) or not split.strip():
        raise ValueError(f"{label} ({name}) 'split' must be a non-empty string")
    split = split.strip()

    raw_samples = raw.get("samples")
    samples: int | None = None
    if raw_samples is not None:
        if isinstance(raw_samples, bool) or not isinstance(raw_samples, int) or raw_samples < 0:
            raise ValueError(f"{label} ({name}) 'samples' must be a nonnegative integer")
        samples = raw_samples or None

    raw_weight = raw.get("weight")
    weight: float | None = None
    if raw_weight is not None:
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise ValueError(f"{label} ({name}) 'weight' must be a positive number")
        weight = float(raw_weight)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"{label} ({name}) 'weight' must be finite and positive")

    options = raw.get("options") or {}
    if not isinstance(options, dict) or any(not isinstance(k, str) for k in options):
        raise ValueError(f"{label} ({name}) 'options' must be a string-keyed mapping")
    expanded_options = {
        k: expand_vars(v, env) if isinstance(v, str) else v
        for k, v in options.items()
    }
    # Resolve nested UMI roots with the launcher's environment before serializing the spec.
    extra = options.get("extra_umi_sources")
    if reader.strip() in {"spar_v7", "wm_fast_v1"} and isinstance(extra, dict):
        expanded_options["extra_umi_sources"] = {
            key: dict(item, path=expand_vars(item["path"], env))
            if isinstance(item, dict) and isinstance(item.get("path"), str) else item
            for key, item in extra.items()
        }

    return {
        "name": name,
        "type": reader.strip(),
        "path": expanded_path,
        "split": split,
        "samples": samples,
        "weight": weight,
        "options": expanded_options,
        "seed": seed,
    }


def _apply_cli_overrides(
    entries: dict[str, list[dict[str, Any]]],
    path_overrides: dict[str, str],
    sample_overrides: dict[str, int],
    env: dict[str, str],
    *,
    strict_selectors: set[str] | None = None,
) -> None:
    def is_strict(selector: str) -> bool:
        return True if strict_selectors is None else selector in strict_selectors

    def select_targets(selector: str) -> list[dict[str, Any]]:
        strict = is_strict(selector)
        if selector == "validation" or selector.startswith("validation."):
            selector = "val" + selector[len("validation"):]
        if selector == "*":
            return [*entries["train"], *entries["val"]]
        if selector in {"train", "val"}:
            return list(entries[selector])
        parts = selector.split(".", 1)
        if len(parts) == 2 and parts[0] in {"train", "val"}:
            sub = parts[1]
            section_list = entries[parts[0]]
            if sub.isdigit():
                idx = int(sub)
                if 0 <= idx < len(section_list):
                    return [section_list[idx]]
                if not strict:
                    return []
                raise ValueError(f"Dataset index out of range in override {selector!r}")
            matched = [item for item in section_list if item["name"] == sub]
            if matched or not strict:
                return matched
            raise ValueError(f"No dataset named {sub!r} in datasets.{parts[0]}")
        matched = [
            item
            for section_list in (entries["train"], entries["val"])
            for item in section_list
            if item["name"] == selector
        ]
        if matched or not strict:
            return matched
        raise ValueError(f"Dataset override target {selector!r} did not match any configured dataset")

    for selector, raw_path in path_overrides.items():
        expanded = expand_vars(raw_path.strip(), env)
        if not expanded or "${" in expanded:
            raise ValueError(f"Invalid dataset path override for {selector!r}: {raw_path!r}")
        for target in select_targets(selector):
            target["path"] = expanded

    for selector, count in sample_overrides.items():
        if count < 0:
            raise ValueError(f"Dataset sample override for {selector!r} must be >= 0")
        for target in select_targets(selector):
            target["samples"] = count or None


def _assign_swift_ids(
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
) -> tuple[list[DatasetSpec], list[DatasetSpec]]:
    global_counts: dict[str, int] = {}
    for item in (*train_items, *val_items):
        base = _sanitize_ident(item["name"])
        global_counts[base] = global_counts.get(base, 0) + 1

    def build_section(items: list[dict[str, Any]], section: str) -> list[DatasetSpec]:
        section_counts: dict[str, int] = {}
        for item in items:
            base = _sanitize_ident(item["name"])
            section_counts[base] = section_counts.get(base, 0) + 1
        seen: dict[str, int] = {}
        specs: list[DatasetSpec] = []
        for item in items:
            base = _sanitize_ident(item["name"])
            idx = seen.get(base, 0)
            seen[base] = idx + 1
            if global_counts[base] == 1:
                swift_id = base
            elif section_counts[base] == 1:
                swift_id = f"{base}_{section}"
            else:
                swift_id = f"{base}_{section}_{idx}"
            if not _IDENT_RE.fullmatch(swift_id):
                swift_id = f"wm_{section}_{len(specs)}"
            specs.append(DatasetSpec(**item, swift_id=swift_id))
        return specs

    return build_section(train_items, "train"), build_section(val_items, "val")


def parse_datasets_config(
    datasets_cfg: Any,
    env: dict[str, str],
    *,
    seed: int = 42,
    path_overrides: dict[str, str] | None = None,
    sample_overrides: dict[str, int] | None = None,
    strict_selectors: set[str] | None = None,
) -> tuple[list[DatasetSpec], list[DatasetSpec], list[float] | None]:
    """Parse and validate a recipe ``datasets`` block into normalized specs."""
    if not isinstance(datasets_cfg, dict):
        raise ValueError("Recipe must define a datasets mapping with 'train' (and optional 'validation')")
    if "validation" in datasets_cfg and "val" in datasets_cfg:
        raise ValueError("Specify only one of datasets.validation and its legacy alias datasets.val")
    unknown_sections = set(datasets_cfg) - {"train", "validation", "val", "read_workers"}
    if unknown_sections:
        raise ValueError(
            f"datasets has unsupported keys {sorted(unknown_sections)}; expected 'train', optional 'validation' and 'read_workers'"
        )
    read_workers = datasets_cfg.get("read_workers")
    if read_workers is not None and (type(read_workers) is not int or read_workers < 1):
        raise ValueError("datasets.read_workers must be a positive integer")
    raw_train = datasets_cfg.get("train")
    if not isinstance(raw_train, list) or not raw_train:
        raise ValueError("datasets.train must be a non-empty list of dataset mappings")
    raw_val = datasets_cfg.get("validation", datasets_cfg.get("val", []))
    if not isinstance(raw_val, list):
        raise ValueError("datasets.validation must be a list of dataset mappings")

    entries = {
        "train": [
            _parse_entry(item, section="train", index=idx, env=env, seed=seed)
            for idx, item in enumerate(raw_train)
        ],
        "val": [
            _parse_entry(item, section="validation", index=idx, env=env, seed=seed)
            for idx, item in enumerate(raw_val)
        ],
    }
    if path_overrides or sample_overrides:
        _apply_cli_overrides(
            entries,
            path_overrides or {},
            sample_overrides or {},
            env,
            strict_selectors=strict_selectors,
        )

    for section in ("train", "val"):
        for idx, item in enumerate(entries[section]):
            item["read_workers"] = read_workers
            if "${" in item["path"]:
                raise ValueError(
                    f"datasets.{section}[{idx}] ({item['name']}) path has unresolved variable in {item['path']!r}"
                )

    train_specs, val_specs = _assign_swift_ids(entries["train"], entries["val"])

    weights_present = [spec.weight is not None for spec in train_specs]
    interleave_weights: list[float] | None = None
    if any(weights_present):
        if not all(weights_present):
            raise ValueError(
                "When using 'weight' in datasets.train, every train dataset must specify a positive weight"
            )
        if len(train_specs) > 1:
            raw_weights = [float(spec.weight) for spec in train_specs if spec.weight is not None]
            total = sum(raw_weights)
            interleave_weights = [round(w / total, 6) for w in raw_weights]
            # Preserve exact sum == 1.0 on last element
            interleave_weights[-1] = round(1.0 - sum(interleave_weights[:-1]), 6)

    return train_specs, val_specs, interleave_weights


def serialize_dataset_specs(specs: list[DatasetSpec]) -> str:
    return json.dumps([spec.to_dict() for spec in specs], ensure_ascii=False)


def deserialize_dataset_specs(payload: str) -> list[DatasetSpec]:
    return [DatasetSpec.from_dict(item) for item in json.loads(payload)]
