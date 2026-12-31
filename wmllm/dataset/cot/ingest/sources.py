"""Discover episode metadata without reading image columns or running segmentation."""

from __future__ import annotations

from ..core.codec import iter_jsonl, resolve_within_roots
from ..core.contracts import require
from ..lerobot_v21 import ROBOTS, native_episodes, source_config
from .profiles import episode_profile, load_config_mapping, normalize_task_text


def _metadata(root, wanted):
    import pyarrow.parquet as pq

    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        path = resolve_within_roots(path, [root])
        keys = {
            "episode_index",
            "length",
            "tasks",
            "data/chunk_index",
            "data/file_index",
        }
        yield from pq.read_table(
            path,
            columns=sorted(keys.intersection(pq.read_schema(path).names)),
            filters=[("episode_index", "in", sorted(wanted))] if wanted else None,
        ).to_pylist()


def _lance_location(ds, ep, tasks):
    """Read only the episode's physical addresses. Runs can cross fragments."""
    rows = ds.to_table(
        columns=["frame_index", "task_index"],
        filter=f"episode_index = {ep}",
        with_row_address=True,
    ).to_pylist()
    parts = []
    task = None
    for row in sorted(rows, key=lambda r: r["frame_index"]):
        task = task or normalize_task_text(tasks.get(row["task_index"]))
        fragment, offset = divmod(row["_rowaddr"], 1 << 32)
        frame = row["frame_index"]
        if (
            not parts
            or parts[-1]["fragment_id"] != fragment
            or parts[-1]["phys_row_end"] != offset
        ):
            parts.append(
                {
                    "fragment_id": fragment,
                    "phys_row_start": offset,
                    "frame_start": frame,
                }
            )
        parts[-1].update(phys_row_end=offset + 1, frame_end=frame)
    require(parts, "Missing Lance rows")
    return {"lance_fragments": parts, "task": task}


def _discover(root, cfg, wanted):
    partitioned = cfg["format"] == "lance_partitioned"
    tables = cfg["tables"] if partitioned else [""]
    for name in tables:
        folder = resolve_within_roots(root / name, [root])
        if partitioned:
            import lance
            import pyarrow.parquet as pq

            path = resolve_within_roots(folder / f"{name}.lance", [folder])
            if not path.is_dir():
                continue
            ds = lance.dataset(str(path))
            lookup = resolve_within_roots(folder / "meta/tasks.parquet", [folder])
            tasks = {
                row["task_index"]: row["task"]
                for row in pq.read_table(lookup).to_pylist()
            }
        info = load_config_mapping(
            resolve_within_roots(folder / "meta/info.json", [folder])
        )
        for row in _metadata(folder, wanted):
            ep = row["episode_index"]
            if wanted and ep not in wanted:
                continue
            record = {
                "episode_id": ep,
                "length": row["length"],
                "fps": info["fps"],
                "task": row.get("tasks"),
            }
            if partitioned:
                require(type(ep) is int and ep >= 0, "Invalid Lance episode")
                record.update(table=name, **_lance_location(ds, ep, tasks))
            else:
                record["shard"] = {
                    k: row[k] for k in ("data/chunk_index", "data/file_index")
                }
            yield record


def select_records(rows, episodes, limit):
    """Detect ambiguous identities before the first paid request."""
    wanted = set(episodes or ())
    seen = set()
    selected = []
    for row in rows:
        ep = row["episode_id"]
        require(type(ep) is int and ep >= 0, "Invalid episode ID")
        if wanted and ep not in wanted:
            continue
        key = (row.get("table", ""), ep)
        require(key not in seen, "Duplicate episode in table")
        seen.add(key)
        selected.append(row)
        if limit is not None and len(selected) >= limit:
            break
    require(selected, "No matching episodes")
    if not limit or len(selected) < limit:
        require(wanted <= {ep for _, ep in seen}, "Requested episode missing")
    return selected


def episode_inputs(
    *, source, index, data_dir, motion_path, policy, overrides, episodes, limit
):
    """One resolved embodiment and policy per batch, also for a motion JSONL input."""
    rows = None
    if index:
        rows = select_records(iter_jsonl(index), episodes, limit)
        source = source or rows[0]["source"]
        require(
            all(r["source"] == source for r in rows), "Expected one source per batch"
        )
    sources = load_config_mapping(motion_path)["sources"]
    if source in sources:
        cfg = sources[source]
    elif source in ROBOTS:
        cfg = source_config(source, rows[0].get("dataset", ".") if rows else ".")
    else:
        raise ValueError(f"Unknown episode source {source!r}")
    if (data_dir / "meta/info.json").is_file() or (
        cfg["format"] == "lance_partitioned"
        and any((data_dir / name / f"{name}.lance").is_dir() for name in cfg["tables"])
    ):
        cfg = dict(cfg, dataset=".")
    root = resolve_within_roots(cfg["dataset"], [data_dir])
    profile = episode_profile(
        source,
        source_cfg=cfg,
        motion_path=motion_path,
        episode_path=policy,
        overrides=overrides,
    )
    if rows is None:
        wanted = set(episodes or ())
        records = (
            native_episodes(source, cfg, root, wanted)
            if cfg["format"] == "lerobot_v21"
            else _discover(root, cfg, wanted)
        )
        rows = select_records(records, episodes, limit)
        for row in rows:
            row["source"] = source
    return profile, rows
