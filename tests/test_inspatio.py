"""The standard driver tests need no simulator. Installed PiPER also exercises the RPC path."""

import asyncio
import json
from dataclasses import replace

import pytest

from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.api.types import ActionChunk, TaskSpec
from wmllm.env import EnvGuard, MockEnvBackend, RpcProtocolError, create_env
from wmllm.env.inspatio import NAME, public_tasks, task_dir
from wmllm.real2sim import main
from wmllm.trainer.backends.areal.task_dataset import load_task_manifest
from wmllm.workflow import AsyncEpisodeDriver, ContextBudget, ModelTurn


def reply(command="wait", progress="test"):
    return json.dumps({"progress": progress, "steps": [{"left": [command], "right": ["wait"]}]})


def run(env, task, replies):
    async def generate(messages, frames, turn):
        return ModelTurn(text=replies[turn - 1])

    driver = AsyncEpisodeDriver(
        env,
        FineARTEeDeltaProtocol(position_unit="mm", dynamic_views=True),
        budget=ContextBudget(max_turns=len(replies)),
    )
    return asyncio.run(driver.run_episode(task, generate)).record


@pytest.mark.parametrize("last", [reply(), "invalid"])
def test_settle_before_last_verification(last):
    class DelayedJudge(MockEnvBackend):
        count = 0

        def finalize(self):
            self.count += 1
            return {"task_success": True}

    backend = DelayedJudge()
    record = run(EnvGuard(backend), TaskSpec("task", "place"), [reply(), last])
    assert backend.count == 1 and record.success
    assert not record.turns[0].verify.terminal_success
    assert record.turns[1].verify.terminal_success


def test_manifest_is_lightweight(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    assets = task_dir() / "assets"
    assets.mkdir(parents=True)
    case = {"case_id": "can-left", "regime": "public_left", "seed": 1, "side": "left"}
    (assets / "cases_public_dev.json").write_text(json.dumps({"cases": [case]}))
    rows = load_task_manifest(None, default_env=NAME)
    assert rows == [public_tasks()[0].to_dict()]
    assert rows[0]["init_kwargs"]["views"] == ["front"]
    path = tmp_path / "tasks.jsonl"
    assert main(["tasks", "--out", str(path)]) == 0
    assert load_task_manifest(path) == rows


@pytest.mark.skipif(not (task_dir() / "task_contract.yaml").is_file(), reason="optional PiPER task")
def test_piper_rpc():
    env = create_env(NAME)
    guard = EnvGuard(env)
    proto = FineARTEeDeltaProtocol(position_unit="mm", dynamic_views=True)
    task = public_tasks(views=())[0]
    try:
        for bad in (
            replace(task, env_name="mock"),
            replace(task, seed=2),
            replace(task, layout_index=1),
            replace(task, init_kwargs={**task.init_kwargs, "batch": "../invalid"}),
            replace(task, init_kwargs={**task.init_kwargs, "scene_ref": "../outside@v1"}),
            replace(task, init_kwargs={**task.init_kwargs, "scene_ref": "piper_retail@v2"}),
            replace(task, init_kwargs={**task.init_kwargs, "goal": {}}),
            replace(task, init_kwargs={**task.init_kwargs, "views": ["unknown"]}),
        ):
            with pytest.raises(RpcProtocolError):
                guard.reset(bad)
        from wmllm.env.inspatio.judges import HOLD, lift_task

        hold = lift_task(task)
        with pytest.raises(RpcProtocolError):
            guard.reset(replace(task, init_kwargs=hold.init_kwargs))
        guard.reset(hold)
        result = env.finalize()
        assert result["judge_ref"] == HOLD and not result["task_success"]
        start = guard.reset(task)
        assert not start.frames and not env.privileged_state()["evaluated"]
        left = start.arms["left"]
        assert left.carriage_mm > 44
        move = guard.step(proto.parse_response(reply("move z +10")))
        assert not move.execution_error and move.success is None
        arm = move.observation.arms["left"]
        assert arm.position_mm[2] - left.position_mm[2] == pytest.approx(10, abs=1)
        grip = guard.step(proto.parse_response(reply("grip -5")))
        assert grip.observation.arms["left"].carriage_mm == pytest.approx(arm.carriage_mm - 5, abs=1)
        assert not env.privileged_state()["evaluated"]
        assert guard.step(ActionChunk.from_vectors([[0, 0]])).execution_error
        assert guard.step(proto.parse_response(reply("grip +30"))).execution_error
        done = guard.step(proto.parse_response(reply(progress="done")))
        assert done.terminated and not done.success
        assert env.finalize() == env.privileged_state() == env.finalize()
        assert guard.step(proto.parse_response(reply())).execution_error
        views = public_tasks(views=("right_wrist", "front"))[3]
        obs = guard.reset(views)
        assert [f.camera for f in obs.frames] == ["right_wrist", "front"]
        assert all(f.image_base64 and f.width == 640 for f in obs.frames)
        assert not env.privileged_state()["evaluated"]
        assert guard.reset(task).arms == start.arms
        record = run(guard, task, [reply(), "invalid"])
        assert record.truncated and not record.success
        assert env.privileged_state()["steps"] == 1
        assert record.turns[-1].parse_error
    finally:
        guard.close()


def test_layouts_reproducible_and_held_out():
    from wmllm.env.inspatio import case_tasks, scene_config
    from wmllm.env.inspatio.layouts import batch_path, digest, layouts

    cfg = scene_config()
    plan = cfg["batch"]
    public = {
        "cases": [
            {
                "case_id": f"{p}-{s}",
                "product": p,
                "regime": f"public_{s}",
                "side": s,
                "item_xy_m": [x, -0.1],
            }
            for p in ("can", "bottle")
            for s, x in (("left", -0.2), ("right", 0.2))
        ]
    }
    batch = layouts(public, plan)
    assert batch == layouts(public, plan)
    assert batch != layouts(public, {**plan, "seed": plan["seed"] + 1})
    cases = batch["cases"]
    assert len(cases) == len({c["case_id"] for c in cases}) == len({c["seed"] for c in cases}) == 24
    groups = {}
    for c in cases:
        x, y = c["item_xy_m"]
        group = groups.setdefault((abs(x), y), set())
        group.add(c["partition"])
        assert 0.9 <= c["perturbation"]["mass_scale"] <= 1.1
    assert all(len(s) == 1 for s in groups.values())
    tasks = case_tasks(cfg, cases, batch=digest(batch))
    assert sum(t.init_kwargs["split"] == "validation" for t in tasks) == 8
    assert all(
        t.init_kwargs["batch"] == digest(batch) and "item_xy_m" not in t.init_kwargs for t in tasks
    )
    for bad in (
        {"x_mm": [0, 0]},
        {"seed": True},
        {"mass_scale": [0, 2]},
        {"yaw_deg": [float("nan"), 15]},
        {"contact_time_ms": 1},
        {"validation_every": 1},
    ):
        with pytest.raises(ValueError):
            layouts(public, {**plan, **bad})
    for key in ("../elsewhere", "z" * 64, None):
        with pytest.raises(ValueError):
            batch_path(key)


def test_piper_release_filters_and_split_coverage(tmp_path, monkeypatch):
    from tools.sim.prepare_inspatio import VARIANTS, failures, publish
    from wmllm.env.inspatio import scene_config
    from wmllm.env.inspatio.layouts import batch_path, digest

    monkeypatch.setenv("WM_RUNTIME", str(tmp_path / "runtime"))
    cfg = scene_config()
    cases = [
        {
            "case_id": f"red-{i}",
            "product": "red",
            "side": "left",
            "regime": "public_left",
            "seed": i,
            "partition": p,
        }
        for i, p in enumerate(["train", "train", "validation"])
    ]
    trials = [
        {
            "variant": v,
            "start_xy_mm": 0,
            "start_gap_mm": 0,
            "contact_mm": {"bin": -1},
            "success": v != "open",
            "lift": v != "open",
            "completed": v != "open",
            "settled": {"inside": v != "open"},
            "extra_second": {"inside": v != "open"},
        }
        for v in VARIANTS
    ]
    good = {"idle_success": False, "trials": trials}
    assert failures(good) == []
    assert failures({**good, "idle_success": True})
    with pytest.raises(ValueError, match="Incomplete"):
        failures({**good, "trials": trials[:-1]})
    for idx, change in [
        (0, {"start_gap_mm": -25}),
        (1, {"completed": False}),
        (-1, {"success": True}),
        (-1, {"lift": True}),
        (3, {"contact_mm": {"bin": -2.1}}),
    ]:
        bad = [dict(r) for r in trials]
        bad[idx].update(change)
        assert failures({**good, "trials": bad})
    checks = tmp_path / "checks"
    checks.mkdir()
    for c in cases:
        record = {**good, "case": c, "idle_success": c["seed"] == 0}
        (checks / f"{c['seed']}.json").write_text(json.dumps(record))
    publish(cfg, {"cases": cases}, tmp_path)
    train = load_task_manifest(tmp_path / "train.jsonl")
    val = load_task_manifest(tmp_path / "validation.jsonl")
    assert [t["seed"] for t in train + val] == [1, 2]
    key = train[0]["init_kwargs"]["batch"]
    assert key == digest({"cases": cases[1:]})
    assert json.loads(batch_path(key).read_text())["cases"] == cases[1:]
    with pytest.raises(RuntimeError, match="No release"):
        publish(cfg, {"cases": [cases[0], cases[2]]}, tmp_path)


def test_judges_distinguish_grasp_from_placement():
    from types import SimpleNamespace

    from wmllm.env.inspatio.judges import HOLD, PLACE, task_success

    metrics = {"lift_ok": 1, "placed_in_bin": 1, "park_ok": 1, "end_hold_s": 0, "final_lift_mm": 0}
    grade = SimpleNamespace(success=True, metrics=metrics, safety_passed=True, safety_violations=[])
    assert task_success(grade, PLACE) and not task_success(grade, HOLD)
    for key in ("lift_ok", "park_ok", "placed_in_bin"):
        metrics[key] = 0
        assert not task_success(grade, PLACE)
        metrics[key] = 1
    grade.success = False
    metrics.update(placed_in_bin=0, park_ok=0, final_lift_mm=80, end_hold_s=0.5)
    assert task_success(grade, HOLD) and not task_success(grade, PLACE)
    metrics["end_hold_s"] = 0.02
    assert not task_success(grade, HOLD)  # contact returned after a previous stable window
    metrics.update(end_hold_s=0.5, final_lift_mm=79.99)
    assert not task_success(grade, HOLD)
    metrics.update(final_lift_mm=85)
    grade.safety_violations.append("collision")
    assert not task_success(grade, HOLD)
    with pytest.raises(KeyError):
        task_success(grade, "unknown")


def test_policy_update_skips_ambiguous_and_flat_groups():
    torch = pytest.importorskip("torch")
    from examples.real2sim.check_inspatio_rl import summarize, train_head, update

    x = torch.eye(2)
    logit = torch.zeros(2, 4)
    picks = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    scores = [[[1, 1], [0, 0], [0, 1], [None, None]], [[0, 0]] * 4]
    delta, count = update(x, logit, picks, scores)
    assert count == 1 and delta[0, 0] > 0 > delta[0, 1]
    assert not delta[1].any() and not delta[:, 2:].any()
    zero, count = update(x, logit, picks, [scores[1], scores[1]])
    assert not count and not zero.any()
    table = [[[1, 1], [0, 0], [0, 0], [0, 0]], [[0, 0], [1, 1], [0, 0], [0, 0]]]
    _, weights, rounds = train_head(x, logit, table)
    assert len(rounds) == 16
    assert summarize(x, logit, weights, table)["stable_success"] == 2
    assert summarize(x.flip(0), logit, weights, table)["stable_success"] == 0
