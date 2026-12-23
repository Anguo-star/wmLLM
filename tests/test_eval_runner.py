"""Public observations, terminal scoring, frozen runs and training isolation."""

import json
import subprocess
import sys
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from wmllm.api.types import ArmState, CameraFrame, Observation, StepOutcome
from wmllm.dataset.cot import collect
from wmllm.eval.catalog import DEFAULT, CatalogError, EvalCatalog, read_yaml
from wmllm.eval.runner import RunPlan, run_evaluation
from wmllm.workflow.native import episode, stations

SOURCE = DEFAULT / "verifying/drawer_normal_001.yaml"
MOVE = '[{"left":[10,null,null,null,null,null,null]}]'


def setup_plan(tmp_path, *, release=False, missing=False):
    reports = {}
    service = EvalCatalog(tmp_path / "catalog", report_lookup=reports.get)
    spec = read_yaml(SOURCE)
    spec["execution"]["max_rounds"] = 4
    if missing:
        spec["condition"] = "missing_view"
        spec["observation"]["views"].pop()
    item = service.add(spec, item_id="item")["item"]
    if release:
        reports["item"] = {**item, "passed": True}
        service.move("item", source="verifying", target="released")
    return service, service.resolve("item", purpose="official" if release else "trial")


def test_frozen_nested_plan_and_release_gate(tmp_path):
    catalog, plan = setup_plan(tmp_path)
    with pytest.raises(FrozenInstanceError):
        plan.purpose = "official"
    plan.task.init_kwargs.clear()
    plan.spec["observation"]["views"].clear()
    assert len(plan.views) == 4 and plan.task.init_kwargs["seed"] == plan.seed == 51001
    assert RunPlan.from_dict(json.loads(json.dumps(plan.to_dict()))) == plan
    with pytest.raises(CatalogError, match="目录已变化"):
        catalog.resolve("item", purpose="trial", expected_revision="old")
    with pytest.raises(CatalogError):
        catalog.resolve("item", purpose="official")
    src = catalog.root / "verifying/item.yaml"
    src.rename(catalog.root / "released/item.yaml")
    with pytest.raises(CatalogError) as err:
        catalog.resolve("item", purpose="official")
    assert err.value.code == "VERIFICATION_REQUIRED"
    with pytest.raises(CatalogError):
        run_evaluation(plan, object(), catalog=catalog, actions=["stop"])


class Backend:
    bad_camera = None
    calls = 0
    attempts = 0

    def reset(self, task):
        frames = [
            CameraFrame(
                k, image_base64=k, timestamp_s=0.0 if k != self.bad_camera else -1.0
            )
            for k in ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
        ]
        self.obs = Observation(
            0,
            tuple(frames),
            {"left": ArmState((0, 0, 0), (0, 0, 0, 1), 30)},
            extra={"world_state": "private"},
        )
        return self.obs

    def step(self, batch):
        self.attempts += 1
        return StepOutcome(
            self.obs,
            0,
            execution_error="private origin_xy_m",
            info={"reference_steps": "private"},
        )

    def finalize(self):
        self.calls += 1
        return {
            "evaluated": True,
            "judge_ref": "drawer_terminal@v1",
            "task_success": True,
            "metrics": {
                "samples": 251,
                "window_s": 0.5,
                "min_open_mm": 80,
                "max_slip_mm": 2,
            },
        }

    def close(self):
        self.closed = True


@pytest.mark.parametrize("stop", [True, False])
def test_three_refusals_then_stop_or_timeout(tmp_path, monkeypatch, stop):
    service, plan = setup_plan(tmp_path, release=True, missing=True)
    env = Backend()
    monkeypatch.setattr(stations, "create_env", lambda *a, **k: env)
    monkeypatch.setattr(episode, "assess", lambda *a: pytest.fail("model review"))
    commands = iter([MOVE] * 3 + ["stop" if stop else MOVE])
    events = []

    def generate(messages):
        assert all(
            k not in str(messages)
            for k in (
                "private",
                "origin_xy_m",
                "reference_steps",
                "cam_right_wrist",
                "judge_ref",
                "world_state",
            )
        )
        assert str(messages).count("image_url") == 6
        yield "观察 画面\n预期 移动\n动作 " + next(commands)

    def emit(kind, **data):
        events.append((kind, data))
        if kind == "turn":
            if not stop and data["number"] == 2:
                service.move("item", source="released", target="disabled")
            return [{"kind": "hint", "text": "private"}]

    root = tmp_path / "runs"
    result = run_evaluation(
        plan,
        SimpleNamespace(generate=generate),
        catalog=service,
        emit=emit,
        runs_root=root,
    )
    assert env.closed and env.calls == 1 and env.attempts == 4 - int(stop)
    assert result["rounds_used"] == 4 and result["task_success"] is stop
    assert result["withdrawn_during_run"] is not stop
    assert result["official_eligible"] is stop
    assert not any(e["hold"] for k, e in events if k == "feedback")
    folder = root / result["run_id"]
    for name in ("judge.json", "result.json"):
        saved = json.loads((folder / name).read_bytes())
        assert saved["physical_goal_met_at_timeout"] is not stop
        assert saved["physical_goal_met"] is True and saved["explicit_stop"] is stop
    assert (
        json.loads((folder / "manifest.json").read_bytes())["revision"]
        == plan.catalog_revision
    )
    assert (folder / "events.jsonl").is_file()


def test_unexpected_stale_frame_aborts(tmp_path, monkeypatch):
    catalog, plan = setup_plan(tmp_path)
    env = Backend()
    env.bad_camera = "cam_high"
    monkeypatch.setattr(stations, "create_env", lambda *a, **k: env)
    with pytest.raises(stations.ObservationError):
        run_evaluation(plan, object(), catalog=catalog, runs_root=tmp_path)
    assert env.closed and not env.calls


@pytest.mark.parametrize("purpose", ["official", "trial", "verify"])
def test_cot_refuses_archived_and_direct_records(tmp_path, purpose):
    data = {"selection": {"purpose": purpose}}
    path = tmp_path / "replay.html"
    path.write_text(
        '<script id="record" type="application/json">'
        + json.dumps({"data": data})
        + "</script>"
    )
    with pytest.raises(ValueError, match="评测"):
        collect.replay(path)
    with pytest.raises(ValueError, match="评测"):
        list(collect.turns(data, tmp_path))


def test_lightweight_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from wmllm.eval import runner, verification
assert not any(m in ('torch', 'mujoco') or m.startswith('wmllm.reward') or m.endswith('.worker')
               for m in sys.modules)
""",
        ],
        check=True,
    )


def test_batch_freezes_every_plan_before_model_calls(tmp_path, monkeypatch):
    from wmllm.eval import catalog_cli, runner

    catalog, plan = setup_plan(tmp_path, release=True)
    reports = {}
    for item in ("item", "second"):
        if item == "second":
            catalog.add(plan.spec, item_id=item)
        reports[item] = dict(catalog.show(item), passed=True, item_id=item)
    catalog.report_lookup = reports.get
    catalog.move("second", source="verifying", target="released")
    revision = catalog.snapshot()["revision"]
    monkeypatch.setattr(catalog_cli, "EvalCatalog", lambda path: catalog)
    monkeypatch.setattr(runner, "resolve_model", lambda *a, **kw: object())

    def evaluate(frozen, model, *, catalog):
        if frozen.item_id == "item":
            catalog.move("second", source="released", target="disabled")
        assert frozen.catalog_revision == revision and frozen.state == "released"
        return frozen.item_id

    monkeypatch.setattr(runner, "run_evaluation", evaluate)
    args = catalog_cli.parser("catalog").parse_args(
        ["run", "--all-released", "--condition", "normal", "--model", "test"]
    )
    assert catalog_cli.execute(args)["results"] == ["item", "second"]
