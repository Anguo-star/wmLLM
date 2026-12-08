#!/usr/bin/env python3
"""Export Track A / offline eval TaskSpec manifests from FineART FAST shards.

Supports both shard-uniform export (for RLVR train/val) and task-balanced,
episode-diversified export (for standard episode-disjoint offline evaluation)
with SHA-256 manifest fingerprinting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

WM_ROOT = Path(__file__).resolve().parents[2]
if str(WM_ROOT) not in sys.path:
    sys.path.insert(0, str(WM_ROOT))

from wmllm.dataset.fineart_fast import resolve_fineart_local_path
from wmllm.env.offline_fineart import task_spec_from_fineart_row

_EPISODE_RE = re.compile(r"(?:episode|ep)[_-]?\d+", re.IGNORECASE)


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_episode_key(images: list[Any], shard: Path, row_idx: int) -> str:
    if images:
        first = str(images[0])
        for part in reversed(Path(first).parts[:-1]):
            if _EPISODE_RE.search(part):
                return f"{shard.parent.name}/{part}"
        parent = Path(first).parent.name
        if parent:
            return f"{shard.parent.name}/{parent}"
    return f"{shard.parent.name}/row-{row_idx // 100}"


def _resolve_system_prompt_path(shards: list[Path]) -> Path | None:
    for shard in shards:
        for candidate in (
            shard.with_name("system_prompt.txt"),
            shard.parents[2] / "system_prompt.txt",
        ):
            if candidate.is_file():
                return candidate.resolve()
    return None


def _read_verified_shards(
    groups_dir: Path, *, validation: bool, val_group: int | None = None
) -> tuple[list[Path], int]:
    groups = json.loads((groups_dir / "groups.json").read_text(encoding="utf-8"))["groups"]
    if not groups:
        raise ValueError(f"No FineART groups found in {groups_dir}")
    resolved_val = int(groups[-1]["group"] if val_group is None else val_group)
    shards: list[Path] = []
    for group in groups:
        number = int(group["group"])
        if (number == resolved_val) != validation:
            continue
        index_path = groups_dir / "runs" / f"group-{number}" / "fast" / "index.json"
        manifest = json.loads(index_path.read_text(encoding="utf-8"))
        for entry in manifest["files"].values():
            if entry.get("status") != "data_path_verified" or not entry.get("rows"):
                continue
            mapped = resolve_fineart_local_path(entry["jsonl"], index_path.parent)
            if mapped.is_file():
                shards.append(mapped)
    if not shards:
        raise ValueError(
            f"No verified FineART {'validation' if validation else 'training'} shards in {groups_dir}"
        )
    return shards, resolved_val


def _resolve_row_anchor(shard: Path, data_root: Path | None) -> Path:
    return shard.parent if data_root is None else data_root


def export_split(
    shards: list[Path],
    *,
    out_path: Path,
    limit: int,
    stride: int = 1,
    allow_null_progress: bool = True,
    verify_images: bool = True,
    balance_by_task: bool = False,
    split_name: str = "train",
    group_id: int | None = None,
    data_root: Path | None = None,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    system_prompt_path = _resolve_system_prompt_path(shards)
    if limit <= 0:
        out_path.write_text("", encoding="utf-8")
        return {
            "split": split_name,
            "out_path": str(out_path),
            "manifest_sha256": compute_file_sha256(out_path),
            "exported": 0,
            "shards_available": len(shards),
            "unique_tasks": 0,
            "unique_episodes": 0,
            "task_counts": {},
            "skipped_missing_img": 0,
            "skipped_no_progress": 0,
            "balance_by_task": balance_by_task,
            "group_id": group_id,
            "system_prompt_path": str(system_prompt_path) if system_prompt_path else None,
        }

    if balance_by_task:
        return _export_task_balanced_split(
            shards,
            out_path=out_path,
            limit=limit,
            stride=max(1, stride),
            allow_null_progress=allow_null_progress,
            verify_images=verify_images,
            split_name=split_name,
            group_id=group_id,
            system_prompt_path=system_prompt_path,
            data_root=data_root,
        )

    exported = 0
    skipped_missing_img = 0
    skipped_no_progress = 0
    task_counts: dict[str, int] = defaultdict(int)
    episodes_seen: set[str] = set()
    per_shard_quota = max(1, (limit + len(shards) - 1) // len(shards))

    with out_path.open("w", encoding="utf-8") as writer:
        for shard_idx, shard in enumerate(shards):
            if exported >= limit:
                break
            taken = 0
            with shard.open("r", encoding="utf-8") as reader:
                for row_idx, line in enumerate(reader):
                    if exported >= limit or taken >= per_shard_quota:
                        break
                    if stride > 1 and (row_idx % stride) != 0:
                        continue
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not allow_null_progress:
                        ans = json.loads(row["messages"][-1]["content"])
                        if not isinstance(ans.get("progress"), str) or not ans["progress"].strip():
                            skipped_no_progress += 1
                            continue
                    ep_key = _extract_episode_key(row.get("images") or [], shard, row_idx)
                    meta: dict[str, Any] = {
                        "source_shard": str(shard),
                        "source_row": row_idx,
                        "episode_id": ep_key,
                        "split": split_name,
                    }
                    if group_id is not None:
                        meta["group_id"] = group_id
                    spec = task_spec_from_fineart_row(
                        row,
                        task_id=f"fineart_{split_name}_s{shard_idx:03d}_r{row_idx:06d}",
                        anchor_dir=_resolve_row_anchor(shard, data_root),
                        metadata=meta,
                    )
                    if verify_images and not all(
                        Path(img).is_file() for img in spec.init_kwargs["images"]
                    ):
                        skipped_missing_img += 1
                        continue
                    writer.write(json.dumps(spec.to_dict(), ensure_ascii=False) + "\n")
                    exported += 1
                    taken += 1
                    task_counts[spec.instruction] += 1
                    episodes_seen.add(ep_key)

    return {
        "split": split_name,
        "out_path": str(out_path),
        "manifest_sha256": compute_file_sha256(out_path),
        "exported": exported,
        "shards_available": len(shards),
        "unique_tasks": len(task_counts),
        "unique_episodes": len(episodes_seen),
        "task_counts": dict(sorted(task_counts.items())),
        "skipped_missing_img": skipped_missing_img,
        "skipped_no_progress": skipped_no_progress,
        "balance_by_task": False,
        "group_id": group_id,
        "system_prompt_path": str(system_prompt_path) if system_prompt_path else None,
    }


def _export_task_balanced_split(
    shards: list[Path],
    *,
    out_path: Path,
    limit: int,
    stride: int,
    allow_null_progress: bool,
    verify_images: bool,
    split_name: str,
    group_id: int | None,
    system_prompt_path: Path | None,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Scan shards at `stride`, bucket candidates by (task, episode), and sample evenly."""
    skipped_missing_img = 0
    skipped_no_progress = 0
    # task -> episode_key -> list[(shard_idx, shard_path, row_idx, raw_line)]
    buckets: dict[str, dict[str, list[tuple[int, Path, int, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for shard_idx, shard in enumerate(shards):
        with shard.open("r", encoding="utf-8") as reader:
            for row_idx, line in enumerate(reader):
                if stride > 1 and (row_idx % stride) != 0:
                    continue
                if not line.strip():
                    continue
                row = json.loads(line)
                if not allow_null_progress:
                    ans = json.loads(row["messages"][-1]["content"])
                    if not isinstance(ans.get("progress"), str) or not ans["progress"].strip():
                        skipped_no_progress += 1
                        continue
                user_text = str(row["messages"][-2]["content"])
                payload = json.loads(user_text[user_text.index("{") :])
                task_name = str(payload["task"])
                ep_key = _extract_episode_key(row.get("images") or [], shard, row_idx)
                buckets[task_name][ep_key].append((shard_idx, shard, row_idx, line))

    # Within each task, interleave candidates across episodes so diverse episodes come first
    task_queues: dict[str, list[tuple[int, Path, int, str, str]]] = {}
    for task_name in sorted(buckets):
        ep_map = buckets[task_name]
        ep_lists = [
            [(s_idx, s_path, r_idx, raw_line, ep_key) for s_idx, s_path, r_idx, raw_line in ep_map[ep_key]]
            for ep_key in sorted(ep_map)
        ]
        interleaved: list[tuple[int, Path, int, str, str]] = []
        max_len = max((len(lst) for lst in ep_lists), default=0)
        for depth in range(max_len):
            for lst in ep_lists:
                if depth < len(lst):
                    interleaved.append(lst[depth])
        task_queues[task_name] = interleaved

    cursors = {task_name: 0 for task_name in task_queues}
    task_names = sorted(task_queues)
    selected_specs: list[dict[str, Any]] = []
    task_counts: dict[str, int] = defaultdict(int)
    episodes_seen: set[str] = set()

    while len(selected_specs) < limit and task_names:
        progressed = False
        for task_name in task_names:
            if len(selected_specs) >= limit:
                break
            queue = task_queues[task_name]
            while cursors[task_name] < len(queue):
                shard_idx, shard, row_idx, raw_line, ep_key = queue[cursors[task_name]]
                cursors[task_name] += 1
                row = json.loads(raw_line)
                meta: dict[str, Any] = {
                    "source_shard": str(shard),
                    "source_row": row_idx,
                    "episode_id": ep_key,
                    "split": split_name,
                }
                if group_id is not None:
                    meta["group_id"] = group_id
                spec = task_spec_from_fineart_row(
                    row,
                    task_id=f"fineart_{split_name}_s{shard_idx:03d}_r{row_idx:06d}",
                    anchor_dir=_resolve_row_anchor(shard, data_root),
                    metadata=meta,
                )
                if verify_images and not all(
                    Path(img).is_file() for img in spec.init_kwargs["images"]
                ):
                    skipped_missing_img += 1
                    continue
                selected_specs.append(spec.to_dict())
                task_counts[task_name] += 1
                episodes_seen.add(ep_key)
                progressed = True
                break
        if not progressed:
            break

    with out_path.open("w", encoding="utf-8") as writer:
        for spec_dict in selected_specs:
            writer.write(json.dumps(spec_dict, ensure_ascii=False) + "\n")

    return {
        "split": split_name,
        "out_path": str(out_path),
        "manifest_sha256": compute_file_sha256(out_path),
        "exported": len(selected_specs),
        "shards_available": len(shards),
        "unique_tasks": len(task_counts),
        "unique_episodes": len(episodes_seen),
        "task_counts": dict(sorted(task_counts.items())),
        "skipped_missing_img": skipped_missing_img,
        "skipped_no_progress": skipped_no_progress,
        "balance_by_task": True,
        "scan_stride": stride,
        "group_id": group_id,
        "system_prompt_path": str(system_prompt_path) if system_prompt_path else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export FineART Track A RLVR and offline evaluation TaskSpec manifests."
    )
    parser.add_argument(
        "--groups-dir",
        "--path",
        dest="groups_dir",
        required=True,
        help="FineART file groups directory containing groups.json.",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Optional root directory for resolving relative or relocated image paths.",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for JSONL manifests.")
    parser.add_argument(
        "--train-samples",
        type=int,
        default=128,
        help="Number of training samples to export (set 0 to export validation only).",
    )
    parser.add_argument("--val-samples", type=int, default=32)
    parser.add_argument("--stride", type=int, default=17, help="Row sampling stride for diversity.")
    parser.add_argument(
        "--disallow-null-progress",
        dest="allow_null_progress",
        action="store_false",
        default=True,
        help="Drop samples whose progress field is null.",
    )
    parser.add_argument(
        "--balance-by-task",
        action="store_true",
        help="Sample evenly across unique manipulation tasks and spread across episodes.",
    )
    parser.add_argument("--val-filename", default="val.jsonl", help="Validation JSONL filename.")
    parser.add_argument("--val-group", type=int, default=None)
    args = parser.parse_args(argv)

    groups_dir = Path(args.groups_dir).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve() if args.data_root else None
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {}
    if args.train_samples > 0:
        train_shards, resolved_val = _read_verified_shards(
            groups_dir, validation=False, val_group=args.val_group
        )
        summary["train"] = export_split(
            train_shards,
            out_path=out_dir / "train.jsonl",
            limit=args.train_samples,
            stride=args.stride,
            allow_null_progress=args.allow_null_progress,
            balance_by_task=args.balance_by_task,
            split_name="train",
            data_root=data_root,
        )
    if args.val_samples > 0:
        val_shards, resolved_val = _read_verified_shards(
            groups_dir, validation=True, val_group=args.val_group
        )
        summary["val"] = export_split(
            val_shards,
            out_path=out_dir / args.val_filename,
            limit=args.val_samples,
            stride=args.stride,
            allow_null_progress=args.allow_null_progress,
            balance_by_task=args.balance_by_task,
            split_name="val",
            group_id=resolved_val,
            data_root=data_root,
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
