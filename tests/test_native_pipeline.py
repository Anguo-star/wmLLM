"""Exercise the same runner from the CLI and Python without network or GPU."""

import base64
import io
import json
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image

from examples.real2sim.console import bank, episode
from tools.data import native_pipeline as pipeline


def replay(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, "JPEG")
    image = base64.b64encode(buf.getvalue()).decode()
    pose = {side: [0, 0, 0, 0, 0, 0, 10] for side in ("left", "right")}
    data = {
        "selection": {"scene": "L", "instruction": "lift", "model": "local:student"},
        "events": [
            {"kind": "frame", "images": {"front": image}, "step": 0,
             "actual": pose, "grip": {"left": 10, "right": 10}},
            {"kind": "turn", "number": 1},
            {"kind": "text", "text": "观察 看不清\n预期 结束"},
            {"kind": "action", "name": "stop"},
            {"kind": "feedback", "step": 0, "actual": pose, "ticks": 0, "error": None},
        ],
    }
    path = tmp_path / "record.html"
    path.write_text('<script id="record" type="application/json">' + json.dumps({"data": data}) + "</script>")
    return path


def test_offline_recipe_and_single_step_round_trip(tmp_path, monkeypatch):
    recipe = {"steps": [
        {"id": "old", "op": "collect", "replay": str(replay(tmp_path))},
        {"id": "q", "op": "prepare", "online": ["@old/online.jsonl"]},
    ]}
    path = tmp_path / "example.yaml"
    out = tmp_path / "pack"
    path.write_text(yaml.safe_dump(recipe))
    pipeline.main(["--recipe", str(path), "--out", str(out)])
    report = json.loads((out / "run.json").read_text())
    assert report["status"] == "completed"
    assert report["steps"][0]["counts"] == {"online.jsonl": 1}
    assert report["steps"][1]["counts"]["posthoc.jsonl"] == 1
    with pytest.raises(FileExistsError):
        pipeline.run(recipe, out)

    seen = []

    def api(url, name):
        seen.append((url, name))
        return SimpleNamespace(generate=lambda messages: iter(["<think>discard</think>公开测量"]))

    monkeypatch.setattr(episode, "api_model", api)
    step = {"op": "annotate", "id": "after", "model": "test", "endpoint": "http://example.invalid",
            "questions": out / "q/posthoc.jsonl"}
    dest = tmp_path / "draft"
    result = pipeline.run({"steps": [step]}, dest, allow_models=True)
    assert seen == [(step["endpoint"], "test")]
    assert result["steps"][0]["counts"] == {"posthoc_drafts.jsonl": 1}
    row = json.loads((dest / "after/posthoc_drafts.jsonl").read_text())
    assert row["answer"] == "公开测量" and row["author"] == "api:test"
    # Independent answer files can be reviewed together without touching the forward pool.
    second = tmp_path / "second.jsonl"
    second.write_text(json.dumps(dict(row, author="independent")))
    merged = tmp_path / "merged"
    pipeline.run({"steps": [
        {"id": "audit", "op": "prepare", "online": out / "old/online.jsonl",
         "posthoc": [dest / "after/posthoc_drafts.jsonl", second]},
    ]}, merged)
    audited = json.loads((merged / "audit/review.jsonl").read_text())
    assert [p["kind"] for p in audited["proposals"]] == ["posthoc", "posthoc"]
    assert not (merged / "audit/sft_chat.jsonl").read_text()


@pytest.mark.parametrize("invalid", [
    {"op": "collect", "task": "hold", "model": "local:student"},
    {"op": "annotate", "questions": "posthoc.jsonl", "model": "remote"},
    {"op": "prepare", "sim": "@later/world_state_records.jsonl"},
    {"op": "prepare", "online": "@old/../online.jsonl"},
    {"op": "prepare", "sim": "--out=somewhere"},
    {"op": "prepare", "real": "records", "out": "/elsewhere"},
    {"op": "collect", "replay": "path", "model": "remote"},
    {"op": "collect", "replay": "path", "id": "../escape"},
    {"op": "collect", "replay": "path", "id": "old"},
    {"op": "shell", "cmd": "true"},
])
def test_preflight_rejects_before_first_step(tmp_path, invalid):
    first = {"id": "old", "op": "collect", "replay": "missing"}
    out = tmp_path / "pack"
    with pytest.raises(ValueError):
        pipeline.run({"steps": [first, {"id": "extra", **invalid}]}, out)
    assert not out.exists()


def test_failed_step_stops_and_cannot_exit_server(tmp_path):
    out = tmp_path / "pack"
    with pytest.raises(ValueError, match="invalid collect"):
        pipeline.run({"steps": [
            {"id": "bad", "op": "collect", "model": "test", "task": "hold", "count": 0},
            {"id": "next", "op": "prepare", "online": "@bad/online.jsonl"},
        ]}, out, allow_models=True)
    status = json.loads((out / "run.json").read_text())
    assert status["status"] == status["steps"][0]["status"] == "failed"
    assert len(status["steps"]) == 1 and not (out / "next").exists()


def test_bank_selection_and_shared_layout_holdout(tmp_path, monkeypatch):
    items = [
        {"id": str(i), "scene": f"layout{i}-hold", "layout": f"layout{i}", "task": "hold",
         "instruction": f"lift {i}"} for i in range(4)
    ]
    monkeypatch.setattr(bank, "catalog", lambda scenes, config=None: {"items": items})
    task = SimpleNamespace(env_name="test", metadata=None)
    monkeypatch.setattr(episode, "scenes", lambda manifest: {r["scene"]: task for r in items})
    monkeypatch.setattr(episode, "api_model", lambda url, name: object())
    data = json.loads(replay(tmp_path).read_text().split('json">')[1].split("</script>")[0])["data"]

    def fake_run(task, goal, model, emit, checkpoint, **kwargs):
        for event in data["events"]:
            emit(**event)

    monkeypatch.setattr(episode, "run", fake_run)
    collect = {"op": "collect", "model": "custom", "endpoint": "http://example.invalid"}
    sample = bank.sample(items, count=2, task="hold", seed=42)
    out = tmp_path / "bank"
    pipeline.run({"steps": [
        dict(collect, id="sample", task="hold", count=2, seed=42),
        dict(collect, id="explicit", question=sample[0]["id"]),
    ]}, out, allow_models=True)
    rows = [json.loads(s) for s in (out / "sample/online.jsonl").read_text().splitlines()]
    assert [r["question_id"] for r in rows] == [r["id"] for r in sample]
    assert rows[0] == json.loads((out / "explicit/online.jsonl").read_text())
    assert rows[0]["task"] == sample[0]["instruction"] and rows[0]["actor"] == "student"
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"holdout": ["layout:" + sample[0]["layout"]]}))
    checked = pipeline.run({"steps": [
        {"id": "review", "op": "prepare", "online": out / "sample/online.jsonl", "splits": splits},
    ]}, tmp_path / "checked")
    assert checked["steps"][0]["counts"]["review.jsonl"] == 1


def test_add_reload_and_sample_bank_before_collection(tmp_path, monkeypatch):
    task = SimpleNamespace(
        env_name="test", seed=5, init_kwargs={}, metadata={}, task_id="lift", instruction="Lift"
    )
    monkeypatch.setattr(episode, "scenes", lambda manifest: {"custom/lift": task})
    monkeypatch.setattr(episode, "api_model", lambda url, name: object())
    data = json.loads(replay(tmp_path).read_text().split('json">')[1].split("</script>")[0])["data"]

    def fake_run(task, goal, model, emit, checkpoint, **kwargs):
        assert goal == "Lift twice"
        for event in data["events"]:
            emit(**event)

    monkeypatch.setattr(episode, "run", fake_run)
    config = tmp_path / "base.yaml"
    config.write_text("version: 1\ninstructions: []\nlayouts: []\n")
    before = config.read_bytes()
    out = tmp_path / "pack"
    source = "@new/bank.yaml"
    pipeline.run({"steps": [
        {"id": "new", "op": "bank", "action": "add", "bank_config": config, "scene": "custom/lift",
         "task": "double", "instruction": "Lift twice"},
        {"id": "stats", "op": "bank", "action": "stats", "bank_config": source},
        {"id": "pick", "op": "bank", "action": "sample", "task": "double",
         "balance": "difficulty", "bank_config": source},
        {"id": "trial", "op": "collect", "question_file": "@pick/questions.jsonl", "bank_config": source,
         "model": "test", "endpoint": "http://example.invalid"},
    ]}, out, allow_models=True)
    assert config.read_bytes() == before
    assert json.loads((out / "stats/summary.json").read_text())["total"] == 2
    assert json.loads((out / "pick/summary.json").read_text())["sampled"]["total"] == 1
    selected = json.loads((out / "pick/questions.jsonl").read_text())
    assert json.loads((out / "trial/online.jsonl").read_text())["question_id"] == selected["id"]
    forged = tmp_path / "forged.jsonl"
    forged.write_text(json.dumps(dict(selected, instruction="do something else")))
    with pytest.raises(ValueError, match="题单"):
        pipeline.run({"steps": [
            {"id": "trial", "op": "collect", "question_file": forged, "bank_config": out / "new/bank.yaml",
             "model": "test", "endpoint": "http://example.invalid"},
        ]}, tmp_path / "failed", allow_models=True)


def test_simulation_publishes_only_evidence(tmp_path, monkeypatch):
    from tools.data import synthesize_bimanual_causal_traces as synth

    def fake_dataset(dest, **options):
        assert options["scenarios"] == ("dual_bin_sort",) and options["seed_offset"] == 42000
        assert options["render_outcomes"] and options["episodes_per_scenario"] == 1
        (dest / "frames").mkdir()
        (dest / "sft_chat.jsonl").write_text("unreviewed")
        (dest / "world_state_records.jsonl").write_text("{}\n" * 4)
        return dict(options, num_scenes=1, num_world_state_records=4,
                    physical_replay_verified_counts={}, physical_replay_gate_passed=True)

    monkeypatch.setattr(synth, "synthesize_dataset", fake_dataset)
    out = tmp_path / "pack"
    recipe = {"steps": [
        {"id": "sim", "op": "simulate", "scenarios": ["dual_bin_sort"], "seed_offset": 42000},
    ]}
    report = pipeline.run(recipe, out)
    assert report["steps"][0]["counts"] == {"world_state_records.jsonl": 4}
    assert not (out / "sim/sft_chat.jsonl").exists()
