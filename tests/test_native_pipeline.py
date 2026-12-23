"""Exercise the same runner from the CLI and Python without network or GPU."""

import base64
import io
import json
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image

from wmllm.dataset.cot import pipeline
from wmllm.workflow.native import bank, episode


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
    assert rows[0]["task"] == sample[0]["instruction"] and rows[0]["actor"] == "operator"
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
    from wmllm.dataset.cot import simulate as synth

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

def test_preview_and_empty_selection_use_no_model(tmp_path, monkeypatch):
    from wmllm.dataset.cot import collect as collect_native

    monkeypatch.setattr(collect_native, "provider", lambda _: pytest.fail("model was resolved"))
    out = tmp_path / "new"
    batch = [
        {"id": "old", "op": "collect", "replay": str(replay(tmp_path))},
        {"id": "q", "op": "prepare", "online": ["@old/online.jsonl"]},
        {"id": "check", "op": "preview", "questions": "@q/posthoc.jsonl", "selection": "flagged"},
    ]
    pipeline.run({"steps": batch}, out)
    preview = json.loads((out / "check/summary.json").read_text())
    assert preview["total"] == 1 and preview["selected"] == 0
    # Even if explicitly authorized, a stop needs neither login nor inference.
    step = dict(batch[-1], op="annotate", model="any", questions=out / "q/posthoc.jsonl")
    report = pipeline.run({"steps": [step]}, tmp_path / "newer", allow_models=True)
    assert report["steps"][0]["selection"] == preview
    assert report["steps"][0]["counts"]["posthoc_drafts.jsonl"] == 0


@pytest.mark.parametrize("options", [
    {"selection": "flagged", "questions": "predict.jsonl"},
    {"selection": "all", "questions": "describe.jsonl"},
    {"selection": "sample", "percent": 0},
    {"selection": "sample", "percent": True},
    {"selection": "sample", "percent": 101},
    {"selection": "sample", "percent": 10, "seed": -1},
    {"selection": "all", "percent": 50},
    {"selection": "whatever"},
])
def test_invalid_selection_stops_before_first_step(tmp_path, options):
    job = {"id": "job", "op": "annotate", "model": "m", "questions": "posthoc.jsonl", **options}
    with pytest.raises(ValueError):
        pipeline.run({"steps": [{"id": "first", "op": "bank"}, job]}, tmp_path / "run", allow_models=True)
    assert not (tmp_path / "run").exists()


def test_sampling_is_stable_stratified_and_retries_do_not_expand_it(tmp_path):
    from wmllm.dataset.cot.posthoc import choose

    def save(name, rows):
        p = tmp_path / name
        p.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return p

    ids = [str(i) for i in range(20)]
    rows = [{"input_id": k} for k in ids]
    path = save("posthoc.jsonl", rows)
    options = {"selection": "sample", "percent": 25, "seed": 8}
    assert choose(path, **options)[1]["sampling"] == "uniform"
    with pytest.raises(ValueError, match="证据"):
        choose(path, selection="flagged")
    groups = [{"input_id": k, "source": "sim", "status": "covered"} for k in ids]
    # The same question may be covered in one source and need review in another.
    groups += [{"input_id": k, "source": "real", "status": "review"} for k in ids[:4]]
    save("evidence.jsonl", groups)
    assert choose(path, selection="flagged")[0] == set(ids[:4])
    selected, stats = choose(path, **options)
    assert stats["sampling"] == "stratified" and len(selected) == 5
    assert len(selected.intersection(ids[:4])) == 1
    save("posthoc.jsonl", rows[::-1])
    save("evidence.jsonl", groups[::-1])
    assert choose(path, **options)[0] == selected
    done = save("done.jsonl", [{"input_id": k, "author": "m", "answer": "ok"} for k in selected])
    chosen, stats = choose(path, **options, skip_answers=[done])
    assert not chosen and stats["answered"] == 5
    save("done.jsonl", [{"input_id": "1", "answer": "<think>invalid", "author": "m"}])
    with pytest.raises(ValueError):
        choose(path, **options, skip_answers=[done])
    save("evidence.jsonl", groups[1:14])
    with pytest.raises(ValueError, match="编号"):
        choose(path, selection="flagged")


def test_only_selected_public_evidence_reaches_model(tmp_path, monkeypatch):
    from wmllm.dataset.cot import collect as collect_native
    from wmllm.dataset.cot.review import digest

    out = tmp_path / "run"
    pipeline.run({"steps": [
        {"id": "old", "op": "collect", "replay": str(replay(tmp_path))},
        {"id": "q", "op": "prepare", "online": ["@old/online.jsonl"]},
    ]}, out)
    path = out / "q/posthoc.jsonl"
    q = json.loads(path.read_text())
    other = {"images": q["images"], "messages": [q["messages"][0], {"role": "user", "content": "NOT_SELECTED"}]}
    other["input_id"] = digest(other)
    other["images"] = ["does-not-exist"]
    path.write_text(json.dumps(other) + "\n" + json.dumps(q) + "\n")
    ev = path.with_name("evidence.jsonl")
    ev.write_text("".join(json.dumps({"input_id": row["input_id"], "status": status, "source": "online",
                                     "facts": {"label": "AUDIT_ONLY"}}) + "\n"
                          for row, status in [(q,"review"), (other,"covered")]))
    seen = []
    def generate(messages):
        seen.append(json.dumps(messages))
        yield "evidence"
    monkeypatch.setattr(collect_native, "provider", lambda _: SimpleNamespace(generate=generate))
    step = {"op": "annotate", "id": "job", "questions": path, "selection": "flagged", "model": "demo"}
    pipeline.run({"steps": [step]}, tmp_path / "draft", allow_models=True)
    assert len(seen) == 1 and "AUDIT_ONLY" not in seen[0] and "NOT_SELECTED" not in seen[0]
    row = json.loads((tmp_path / "draft/job/posthoc_drafts.jsonl").read_text())
    assert row["input_id"] == q["input_id"]


def test_preview_validates_without_starting_or_writing(tmp_path, capsys):
    from wmllm.dataset.cot import pipeline

    recipe = tmp_path / "plan.yaml"
    recipe.write_text("steps:\n  - {id: dry, op: automatic, question: foo, count: 1}\n  - {id: live, op: collect, question: bar, model: 'codex:test'}\n")
    pipeline.main(["--recipe", str(recipe), "--preview"])
    assert list(tmp_path.iterdir()) == [recipe]
    output = capsys.readouterr().out
    assert "dry automatic 本地" in output and "live collect 调用模型" in output
