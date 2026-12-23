"""Console actions must mean the same thing as the downloadable recipe."""

import json
from pathlib import Path

import pytest

from apps.console.production import Production, recipe
from wmllm.api.types import TaskSpec
from wmllm.dataset.cot.pipeline import _plan
from wmllm.workflow.native import bank
from wmllm.workflow.native.stations import TROSSEN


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
    from wmllm.dataset.cot.posthoc import preview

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
    from wmllm.dataset.cot.pipeline import run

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
    from apps.console.cot import published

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


def test_error_intervention_is_distinct_from_scheduled_comparison(jobs, tmp_path):
    cat = jobs.catalog
    model = {
        "model": "api",
        "name": "local-test",
        "endpoint": "http://localhost:8000/v1",
    }
    options = {
        "question": cat["bank"]["items"][0]["id"],
        "source": "collect",
        "rounds": 3,
        "actor": "correction",
        "models": {"collect": {"model": "codex:m"}, "teacher": model},
    }
    plan = jobs.plan(options)
    first = plan["steps"][0]
    assert (
        first["teacher"] == "local-test"
        and first["teacher_endpoint"] == model["endpoint"]
    )
    assert (
        first["actor"] == "student"
        and first["handoff_on_error"]
        and "handoff_after" not in first
    )
    assert "--handoff-on-error" in next(iter(_plan(plan, tmp_path, True)))[2]
    timed = jobs.plan(dict(options, actor="handoff", handoff_after=2))["steps"][0]
    assert timed["handoff_after"] == 2 and "handoff_on_error" not in timed
    for invalid in (
        {"actor": "student"},
        {"handoff_after": 1},
        {"rounds": 1},
        {"source": "simulate"},
        {"actor": "handoff", "handoff_after": 3},
        {"models": {"collect": model, "teacher": model}},
    ):
        with pytest.raises(ValueError):
            jobs.plan(dict(options, **invalid))


def test_different_switch_conditions_are_rejected_before_collection(tmp_path):
    from wmllm.dataset.cot.pipeline import run

    spec = {
        "id": "source",
        "op": "collect",
        "model": "a",
        "teacher": "b",
        "actor": "student",
        "rounds": 4,
        "scene": ["test"],
        "handoff_on_error": True,
        "handoff_after": 1,
    }
    with pytest.raises(ValueError, match="不能同时"):
        run({"steps": [spec]}, tmp_path / "trial", allow_models=True)
    assert not (tmp_path / "trial").exists()


def test_saved_failure_uses_one_model_and_binds_the_original_problem(jobs, tmp_path):
    from wmllm.dataset.cot.correction import episode_id

    q = jobs.catalog["bank"]["items"][0]
    data = {
        "source": "collect",
        "question": q["id"],
        "rounds": 1,
        "models": {"collect": {"model": "codex:m"}},
    }
    first = jobs.plan(data)["steps"][0]
    assert "actor" not in first and "teacher" not in first
    root = tmp_path / "old"
    (root / "source").mkdir(parents=True)
    (root / "run.json").write_text(
        json.dumps(
            {"steps": [{"op": "collect", "id": "source", "status": "completed"}]}
        )
    )
    src = root / "source/online.jsonl"
    row = {
        "question_id": q["id"],
        "layout_id": q["scene"],
        "task": q["instruction"],
        "turn": 1,
        "model": "codex:m",
        "execution": "serial",
        "mode": "autonomous",
        "decision": {"action": "[]"},
        "feedback": {"error": "blocked", "ticks": 0},
    }

    def publish():
        src.write_text(json.dumps(dict(row, episode_id=episode_id([row]))) + "\n")

    publish()
    (record,) = jobs.failed_trials()
    options = {
        "source": "correct",
        "failure": record["id"],
        "rounds": 1,
        "models": data["models"],
    }
    step = jobs.plan(options)["steps"][0]
    assert step["correct_from"] == str(src)
    assert step["model"] == row["model"]
    assert step["parent_episode_id"] == record["episode"] and step["failure_turn"] == 1
    assert "actor" not in step and "teacher" not in step
    with pytest.raises(ValueError):
        jobs.plan(dict(options, question="other"))
    with pytest.raises(ValueError):
        jobs.plan(dict(options, failure="../../data"))
    with pytest.raises(ValueError):
        list(_plan(jobs.plan(options), tmp_path, False))
    row["feedback"] = {"error": None, "ticks": 1, "warning": "contact"}
    publish()
    assert not list(jobs.failed_trials())
    with pytest.raises(ValueError):
        jobs.plan(options)
    row["result"] = {"source": "仿真检查", "label": "失败"}
    publish()
    assert next(jobs.failed_trials())["reason"] == "goal_failed"
    src.write_text(src.read_text().replace("codex:m", "other"))
    assert not list(jobs.failed_trials())


def test_pure_actions_produce_posthoc_questions_without_a_model(
    jobs, tmp_path, monkeypatch
):
    from wmllm.dataset.cot import collect
    from wmllm.dataset.cot.pipeline import run
    from wmllm.workflow.native import episode

    q = jobs.catalog["bank"]["items"][0]
    commands = ['[{"left":[null,null,null,null,null,null,25]}]']
    args = {"source": "execute", "question": q["id"], "commands": commands}
    with pytest.raises(ValueError):
        jobs.plan(dict(args, model="codex:m"))
    with pytest.raises(ValueError):
        jobs.plan(dict(args, commands=["run"]))
    plan = jobs.plan(args)
    assert [s["op"] for s in plan["steps"]] == ["execute", "prepare", "preview"]
    assert not any("model" in s for s in plan["steps"])
    monkeypatch.setattr(episode, "scenes", lambda _: jobs.tasks)
    monkeypatch.setattr(collect, "provider", lambda _: pytest.fail("called model"))

    def fake(task, goal, model, emit, checkpoint, *, stride, actions):
        import base64
        import io

        from PIL import Image

        assert model is None and actions == commands and goal == q["instruction"]

        def shot(step):
            buf = io.BytesIO()
            Image.new("RGB", (4, 4), (step, 0, 0)).save(buf, format="JPEG")
            emit(
                "frame",
                step=step,
                images={"front": base64.b64encode(buf.getvalue()).decode()},
            )

        shot(0)
        emit("turn", number=1)
        emit("action", name=actions[0])
        shot(1)
        emit("feedback", step=1, actual={}, ticks=1, error=None)

    monkeypatch.setattr(episode, "run", fake)
    dest = tmp_path / "out"
    run(plan, dest)
    row = json.loads((dest / "source/trajectory.jsonl").read_text())
    assert row["executed"] and row["action"] == commands[0]
    assert not (
        set(row) & {"decision", "actor", "model", "expectation", "retrospective"}
    )
    assert (dest / "questions/decide.jsonl").read_bytes() == b""
    assert (dest / "questions/predict.jsonl").read_bytes() == b""
    assert (dest / "candidates/candidates.jsonl").read_bytes()


def test_trajectory_picker_only_exposes_local_complete_files(
    jobs, tmp_path, monkeypatch
):
    root = tmp_path / "collection"
    monkeypatch.setenv("WM_TRAJECTORIES", str(root))
    recording = root / "first"
    recording.mkdir(parents=True)
    source = recording / "trajectory.jsonl"
    source.touch()
    (root / "alias").symlink_to(recording, target_is_directory=True)
    (root / "unfinished").mkdir()
    stage, preview = jobs.plan({"source": "trajectory", "dataset": "first"})["steps"]
    assert stage == {"id": "questions", "op": "prepare", "trajectory": [str(source)]}
    assert preview["selection"] == "flagged"
    for value in ("alias", "../first", "unfinished", str(recording)):
        with pytest.raises(ValueError):
            jobs.plan({"source": "trajectory", "dataset": value})


def test_automatic_coverage_counts_distinct_executed_layouts(jobs, tmp_path):
    from wmllm.dataset.cot.distribution import coverage, published_tasks

    question = next(iter(jobs.catalog["forks"]))
    args = {"source": "automatic", "question": question, "count": 2, "start_seed": 123}
    plan = jobs.plan(args)
    assert [s["op"] for s in plan["steps"]] == ["automatic", "prepare", "preview"]
    assert plan["steps"][0]["start_seed"] == 123
    for change in [
        {"count": 0},
        {"count": 21},
        {"start_seed": 2**32 - 1},
        {"models": {"collect": {"model": "codex:m"}}},
    ]:
        with pytest.raises(ValueError):
            jobs.plan(dict(args, **change))
    unsupported = next(
        q for q in jobs.catalog["bank"]["items"] if q["id"] not in jobs.catalog["forks"]
    )
    with pytest.raises(ValueError, match="参考"):
        jobs.plan(dict(args, question=unsupported["id"]))

    for name, op, status in [
        ("one", "automatic", "completed"),
        ("two", "automatic", "completed"),
        ("old", "simulate", "completed"),
        ("unfinished", "automatic", "running"),
    ]:
        folder = tmp_path / name / "source"
        folder.mkdir(parents=True)
        manifest = {"steps": [{"id": "source", "op": op, "status": status}]}
        (folder.parent / "run.json").write_text(json.dumps(manifest))
        (folder / "trajectory.jsonl").write_text("{}\n")
        summary = {
            "scenario": "dual_bin_sort",
            "episodes": [
                {
                    "layout_id": status + op,
                    "seed": 61000,
                    "executed": 2,
                    "task_success": False,
                },
                {"layout_id": "none", "seed": 61001, "executed": 0},
                {"seed": 61002, "executed": 2},
            ],
        }
        (folder / "summary.json").write_text(json.dumps(summary))
    report = coverage(tmp_path)
    row = next(r for r in report["tasks"] if r["task"] == "dual_bin_sort")
    assert (row["collected"], row["remaining"], row["next_seed"]) == (1, 11, 61002)
    assert report["skipped"] == 2
    published = published_tasks(
        {"v1": [{"task": "a", "actions": 10}, {"task": "a", "actions": 2}]}
    )
    assert published[0] == {
        "dataset": "v1",
        "episodes": 2,
        "actions": 12,
        "tasks": [("a", 2)],
    }


def test_comparison_recipe_and_replay_are_local(jobs, tmp_path):
    question = next(iter(jobs.catalog["forks"]))
    change = {"turn": 1, "point": 1, "axis": "opening", "arm": "left", "offsets": [5]}
    args = {
        "source": "compare",
        "question": question,
        "change": change,
        "commands": [[{"left": [None] * 6 + [25]}]],
    }
    assert [step["op"] for step in jobs.plan(args)["steps"]] == [
        "compare",
        "prepare",
        "preview",
    ]
    with pytest.raises(ValueError):
        jobs.plan(dict(args, change=dict(change, offsets=[0])))
    for name in ("../other", "..", "/tmp", ""):
        with pytest.raises(ValueError):
            jobs.comparison(name, 1, "")
    folder = tmp_path / "record" / "source"
    folder.mkdir(parents=True)
    (folder.parent / "run.json").write_text(
        json.dumps(
            {"steps": [{"op": "compare", "id": "source", "status": "completed"}]}
        )
    )
    (folder / "frame.jpg").write_bytes(b"image")
    frame = {"images": {"left": "frame.jpg"}, "actual": {}}
    row = {"before": frame, "after": frame, "turn": 2, "offset": 5, "feedback": {}}
    (folder / "trajectory.jsonl").write_text(json.dumps(row))
    assert jobs.comparison("record", 2, "left")["baseline"] is False
    with pytest.raises(ValueError):
        jobs.comparison("record", 3, "left")
