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
