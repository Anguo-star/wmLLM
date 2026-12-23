"""Real candidate selection uses only local metadata and state measurements."""

import json

import pytest
import yaml

from wmllm.dataset.cot import real


def plan(root, n=3):
    config = root / "plan.yaml"
    config.write_text(yaml.safe_dump({"seed": 41, "families": {"rigid": {"target": n, "tasks": ["place"]}}}))
    return config


def test_manifest_groups_holdout_priority_and_shortfall(tmp_path):
    config = plan(tmp_path)
    row = {
        "source": "local",
        "subset": "demo",
        "episode_id": "a",
        "group": "original",
        "split": "train",
        "task": "place",
        "frame": 1,
        "end_frame": 30,
        "fps": 10,
    }
    items = [
        row,
        dict(row, frame=2),
        dict(row, group="reserved", episode_id="b"),
        dict(row, group="reserved", episode_id="twin", task="unrelated", split="test"),
    ]
    manifest = tmp_path / "windows.jsonl"
    for i in range(2):
        out = tmp_path / str(i)
        manifest.write_text("".join(json.dumps(item) + "\n" for item in items))
        summary = real.build(out, config=config, manifest=manifest)
        assert summary["blocked_groups"] == 1
        assert summary["selected"] == 1 and summary["remaining"] == 2
        candidate = json.loads((out / "candidates.jsonl").read_bytes())
        assert candidate["group"] == "original" and candidate["split"] == "review"
        assert candidate["outcome"] is None and candidate["capability"] is None
        items.reverse()
    assert (tmp_path / "0/candidates.jsonl").read_bytes() == (tmp_path / "1/candidates.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        real.build(out, config=config, manifest=manifest)
    for bad in [dict(row, group="conflict"), dict(row, fps=0), dict(row, end_frame=1)]:
        manifest.write_text(json.dumps(row) + "\n" + json.dumps(bad))
        with pytest.raises(ValueError):
            real.build(tmp_path / "invalid", config=config, manifest=manifest)


def test_extra_windows_do_not_change_which_parent_is_chosen(tmp_path):
    config = plan(tmp_path, 1)
    base = {
        "source": "demo",
        "subset": "s",
        "split": "review",
        "task": "place",
        "frame": 0,
        "end_frame": 200,
        "fps": 10,
    }
    items = [dict(base, episode_id=i, group=str(i)) for i in range(2)]
    manifest = tmp_path / "windows.jsonl"
    for i in range(2):
        manifest.write_text("".join(json.dumps(r) + "\n" for r in items))
        out = tmp_path / str(i)
        real.build(out, config=config, manifest=manifest)
        chosen = json.loads((out / "candidates.jsonl").read_bytes())["episode_id"]
        if not i:
            first = chosen
            items.extend(dict(items[1 - chosen], frame=t) for t in range(1, 100))
        else:
            assert chosen == first


def test_fineart_excludes_all_indexes_and_requires_media(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    config = plan(tmp_path)
    out = tmp_path / "out"
    root = tmp_path / real.FINEART
    (root / "meta/episodes").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "videos").mkdir()
    n = 2 * len(real.INDEXES) + 4
    info = {
        "total_episodes": n,
        "fps": 2,
        "features": {"camera": {"dtype": "video"}},
        "video_path": "videos/{file_index}.mp4",
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    episodes = [
        {
            "episode_index": i,
            "tasks": ["place"],
            "length": 7,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": 7 * i,
            "dataset_to_index": 7 * i + 7,
            "videos/camera/chunk_index": 0,
            "videos/camera/file_index": i,
            "videos/camera/from_timestamp": 0.0,
            "videos/camera/to_timestamp": 3.5,
        }
        for i in range(n)
    ]
    episodes[n - 4]["videos/camera/to_timestamp"] = 3.5 / 3
    frames = [
        {
            "episode_index": i,
            "frame_index": t,
            "timestamp": t / 2,
            "observation.state": [0.0] * 14,
            "action": [0.0] * 14,
        }
        for i in range(n)
        for t in range(7)
    ]
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta/episodes/part.parquet")
    pq.write_table(pa.Table.from_pylist(frames), root / "data/chunk-000/file-000.parquet")
    for i in range(n - 1):
        (root / f"videos/{i}.mp4").touch()
    with pytest.raises(FileNotFoundError):
        real.build(out, data_dir=tmp_path, config=config)
    for i, variant in enumerate(real.INDEXES):
        audit = tmp_path / f"processed/llm_wm/fineart_{variant}/audit"
        audit.mkdir(parents=True)
        for j, split in enumerate(("train", "validation")):
            (audit / f"{split}.jsonl").write_text(json.dumps({"episode": 2 * i + j}) + "\n")
    report = real.build(out, data_dir=tmp_path, config=config)
    assert report["fast_excluded"] == n - 4 and report["eligible_groups"] == 3
    assert report["fast_remaining"] == 4 and report["clock_excluded_by_task"] == {"place": 1}
    assert report["skipped"] == {"missing_video": 1}
    assert report["sampling"] == {"random": 1, "targeted": 1}
    rows = [json.loads(line) for line in (out / "candidates.jsonl").read_bytes().splitlines()]
    assert {r["episode_id"] for r in rows} == {n - 2, n - 3}
    for r in rows:
        assert r["frame"] + 4 == r["end_frame"] < 7
        assert r["source_episode_index"] == r["episode_id"]
        assert r["group"] == f"fineart:{r['episode_id']}"
        assert r["videos"]["camera"]["start_seconds"] == r["frame"] / r["fps"]
