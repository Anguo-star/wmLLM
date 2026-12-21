"""Console actions must mean the same thing as the downloadable recipe."""

import json
from pathlib import Path

import pytest

from examples.real2sim.console import bank
from examples.real2sim.console.production import Production, recipe
from examples.real2sim.console.stations import TROSSEN
from tools.data.native_pipeline import _plan
from wmllm.api.types import TaskSpec


@pytest.fixture
def jobs(tmp_path):
    name = "dual_bin_sort"
    key = "bimanual_code/" + name
    scenes = {
        key: TaskSpec(
            name,
            TROSSEN[name][1],
            "bimanual_code",
            seed=42121,
            init_kwargs={
                "scenario_name": name,
                "render_width": 480,
                "render_height": 270,
            },
        )
    }
    cat = {
        "bank": bank.catalog(scenes),
        "scenes": {k: v.instruction for k, v in scenes.items()},
        "models": {"codex:m": "GPT"},
        "efforts": {},
        "scene_info": {},
        "policies": {},
    }
    return Production(tmp_path, scenes, cat)


def test_offline_recipe_binds_seed_views_and_goal(jobs, tmp_path):
    cat = jobs.catalog
    q = cat["bank"]["items"][0]
    data = {
        "source": "simulate",
        "question": q["id"],
        "path": "/bad",
        "command": "ignored",
    }
    plan = recipe(data, cat)
    assert "ignored" not in json.dumps(plan)
    first, after = plan["steps"]
    assert first["seed_offset"] == q["seed"] and first["scenarios"] == ["dual_bin_sort"]
    assert (first["render_width"], first["render_height"]) == (480, 270)
    assert after["sim"] == ["@source/world_state_records.jsonl"]
    list(_plan(plan, tmp_path, False))
    other = next(i for i in cat["bank"]["items"] if i["task"] == "sort_one")
    with pytest.raises(ValueError, match="反事实"):
        recipe(dict(data, question=other["id"]), cat)
    with pytest.raises(ValueError, match="模型"):
        recipe(dict(data, posthoc=True), cat)
    data.update(predict=True, posthoc=True, model="codex:m")
    annotated = recipe(data, cat)
    assert [s["op"] for s in annotated["steps"]] == [
        "simulate",
        "prepare",
        "annotate",
        "annotate",
        "prepare",
    ]
    assert "answers" in annotated["steps"][-1] and "posthoc" in annotated["steps"][-1]
    list(_plan(annotated, tmp_path, True))


def test_new_bank_is_reusable_and_separate(jobs, tmp_path):
    scene = "bimanual_code/dual_bin_sort"
    added = jobs.add(
        {"scene": scene, "seed": 502, "instruction": "只把橙块移到桌面中央"}
    )
    source = Path(added["bank_config"])
    assert source.is_file() and tmp_path in source.parents
    loaded = bank.catalog({scene: jobs.tasks[scene]}, config=source)
    q = loaded["items"][-1]
    assert q["grading"] == "review" and q["id"] not in added["forks"]
    data = {
        "source": "collect",
        "question": q["id"],
        "actor": "student",
        "model": "api",
        "name": "demo",
        "endpoint": "http://127.0.0.1:8000/v1",
        "rounds": 3,
    }
    plan = recipe(data, added)
    collect = plan["steps"][0]
    assert collect["question"] == [q["id"]] and collect["bank_config"] == str(source)
    assert collect["endpoint"] == data["endpoint"] and collect["model"] == "demo"
    list(_plan(plan, tmp_path, True))
    with pytest.raises(ValueError, match="预测"):
        recipe(dict(data, predict=True), added)
    with pytest.raises(ValueError):
        recipe(dict(data, rounds=True), added)
    jobs.state["status"] = "running"
    with pytest.raises(ValueError, match="正在运行"):
        jobs.start(plan)
    with pytest.raises(ValueError, match="结束"):
        jobs.add({"scene": scene, "seed": 503})


def test_models_per_stage_are_independent(jobs, tmp_path):
    cat = jobs.catalog
    cat["models"]["agy:g"] = "Gemini"
    cat["efforts"] = {"agy:g": {"choices": ["high"]}, "codex:m": {"choices": ["low"]}}
    a = {"model": "agy:g", "effort": "high"}
    b = {"model": "codex:m", "effort": "low"}
    api = {"model": "api", "endpoint": "http://localhost:8000/v1", "name": "local"}
    data = {
        "question": cat["bank"]["items"][0]["id"],
        "source": "simulate",
        "predict": True,
        "posthoc": True,
    }
    for first, second in [(a, b), (b, a), (a, a), (api, b), (b, api)]:
        plan = recipe(dict(data, models={"predict": first, "posthoc": second}), cat)
        list(_plan(plan, tmp_path, True))
        for step, expected in zip(plan["steps"][2:4], (first, second), strict=True):
            if expected == api:
                assert step["model"] == "local" and step["endpoint"] == api["endpoint"]
            else:
                assert (
                    step["model"] == expected["model"]
                    and step["effort"] == expected["effort"]
                )
                assert "endpoint" not in step
    with pytest.raises(ValueError, match="强度"):
        recipe(dict(data, models={"predict": dict(a, effort="low"), "posthoc": b}), cat)
    with pytest.raises(ValueError, match="模型"):
        recipe(dict(data, models={"predict": a}), cat)
    data.update(
        source="collect",
        predict=False,
        actor="teacher",
        rounds=5,
        models={"collect": api, "posthoc": a, "predict": None},
    )
    trial, _, review, _ = recipe(data, cat)["steps"]
    assert trial["model"] == "local" and review["model"] == a["model"]
    assert "endpoint" not in review


def test_history_only_allows_completed_local_questions(jobs, tmp_path):
    from tools.data.native_posthoc import preview

    path = tmp_path / "batch" / "q"
    path.mkdir(parents=True)
    q = path / "posthoc.jsonl"
    q.write_text('{"input_id":"x"}\n')
    manifest = path.parent / "run.json"
    stage = {"id": "q", "op": "prepare", "counts": {q.name: 1}, "status": "running"}
    manifest.write_text(json.dumps({"steps": [stage]}))
    assert jobs.history() == {}
    stage["status"] = "completed"
    manifest.write_text(json.dumps({"steps": [stage]}))
    data = {
        "source": "history",
        "batch": "batch/q",
        "posthoc": "flagged",
        "model": "codex:m",
    }
    with pytest.raises(ValueError, match="旧题包"):
        jobs.plan(data)
    for bad in ("../batch/q", str(q), "missing"):
        with pytest.raises(ValueError):
            jobs.plan(dict(data, batch=bad))
    with pytest.raises(ValueError):
        jobs.plan(dict(data, predict=True))
    (path / "evidence.jsonl").write_text(
        '{"input_id":"x","status":"review","source":"sim"}\n'
    )
    reply = tmp_path / "retry" / "posthoc"
    reply.mkdir(parents=True)
    (reply.parent / "run.json").write_text(
        json.dumps({"steps": [{"id": "posthoc", "op": "annotate", "status": "failed"}]})
    )
    (reply / "selection.json").write_text(json.dumps({"questions": str(q)}))
    (reply / "posthoc_drafts.jsonl").write_text(
        '{"input_id":"x","author":"m","answer":"ok"}\n'
    )
    with pytest.raises(ValueError):
        jobs.plan(dict(data, posthoc=True))
    plan = jobs.plan(dict(data, repeat="false"))
    assert len(plan["steps"]) == 1 and plan["steps"][0]["op"] == "annotate"
    assert preview(plan["steps"][0])["selected"] == 0
    assert preview(jobs.plan(dict(data, repeat=True))["steps"][0])["selected"] == 1
    list(_plan(plan, tmp_path, True))
    assert q.read_text() == '{"input_id":"x"}\n'
    q.rename(tmp_path / "outside.jsonl")
    try:
        q.symlink_to(tmp_path / "outside.jsonl")
    except OSError:
        pytest.skip("symlinks unavailable")
    assert jobs.history() == {}


def test_console_candidates_do_not_label_or_skip_old_drafts(jobs, tmp_path):
    from tools.data.native_pipeline import run

    options = {
        "source": "simulate",
        "question": jobs.catalog["bank"]["items"][0]["id"],
        "candidates": "flagged",
    }
    stages = jobs.plan(options)["steps"]
    assert [step["op"] for step in stages] == ["simulate", "prepare", "preview"]
    assert not any("model" in step for step in stages)
    with pytest.raises(ValueError):
        jobs.plan(dict(options, posthoc="all"))

    q = tmp_path / "old" / "posthoc.jsonl"
    q.parent.mkdir()
    q.write_text('{"input_id":"test"}\n')
    review = q.with_name("review.jsonl")
    review.write_text('{"inputs":{"posthoc":"test"}}\n')
    pack = {"questions": str(q), "answers": ["legacy_draft.jsonl"], "evidence": False}
    plan = recipe(
        {"source": "history", "candidates": "all"}, jobs.catalog, history=pack
    )
    out = tmp_path / "selected"
    run(plan, out)
    ref = json.loads((out / "candidates/candidates.jsonl").read_text())
    assert ref == {"questions": str(q), "review": str(review), "input_id": "test"}
    assert not list(out.rglob("posthoc_drafts.jsonl"))


def test_cot_ui_only_reads_indexed_actions(tmp_path, monkeypatch):
    from examples.real2sim.console.cot import published

    monkeypatch.setenv("WM_COT_DATA", str(tmp_path))
    assert published() == {}
    folder = tmp_path / "datasets" / "sim" / "v2"
    item = folder / "episodes" / "ep3" / "cot_actions.jsonl"
    item.parent.mkdir(parents=True)
    index = folder / "index.jsonl"
    row = {"episode": 3, "task": "Lift", "actions": 1}
    index.write_text(json.dumps(dict(row, path="episodes/ep3/cot_actions.jsonl")))
    data = {
        "source": {"episode_id": 3},
        "action": {
            "name": "Raise",
            "start_frame": 2,
            "end_frame_exclusive": 8,
            "description": "Raise the hand.",
        },
        "result": {"action_end_frame": 8, "confirmed_frame": 10, "outcome": "failed"},
        "transition_reasoning": "The object stayed on the table.",
        "other": "private",
    }
    item.write_text(json.dumps(data))
    assert published() == {"sim/v2": [row]}
    (action,) = published("sim/v2", 3)
    assert (action["confirmed"], action["reasoning"]) == (
        10,
        data["transition_reasoning"],
    )
    assert action["end"] == 8
    assert "private" not in str(action)
    for key, ep in (("sim/v2", 4), ("../sim/v2", 3)):
        with pytest.raises(ValueError):
            published(key, ep)
    item.write_text(json.dumps(dict(data, source={"episode_id": 4})))
    with pytest.raises(ValueError):
        published("sim/v2", 3)
    external = tmp_path / "cot_actions.jsonl"
    external.write_text(json.dumps(data))
    index.write_text(json.dumps(dict(row, path=str(external))))
    with pytest.raises(ValueError):
        published("sim/v2", 3)
    link = folder / "episodes" / "external"
    link.symlink_to(tmp_path, target_is_directory=True)
    index.write_text(json.dumps(dict(row, path="episodes/external/cot_actions.jsonl")))
    with pytest.raises(ValueError):
        published("sim/v2", 3)
