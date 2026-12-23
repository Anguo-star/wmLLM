"""Real native MuJoCo evidence, using disposable catalogs and output roots."""

import json
from contextlib import closing
from dataclasses import replace

import pytest
import yaml

from wmllm.env import create_env
from wmllm.env.bimanual_code import discover_mujoco_python
from wmllm.env.rpc.client import RpcProtocolError
from wmllm.eval.catalog import CHECKS, DEFAULT, CatalogError, EvalCatalog, read_yaml
from wmllm.eval.verification import verify_item
from wmllm.workflow.native.motion import batch

ITEM = "drawer_normal_001"


@pytest.fixture
def service(tmp_path):
    if not discover_mujoco_python():
        pytest.skip("isolated MuJoCo runtime required")
    catalog = EvalCatalog(
        tmp_path / "catalog", verification_root=tmp_path / "verification"
    )
    catalog.add(read_yaml(DEFAULT / "verifying" / f"{ITEM}.yaml"), item_id=ITEM)
    return catalog


def test_real_drawer_native_checks_and_stale_release(service, tmp_path):
    report = verify_item(ITEM, catalog=service, runs_root=tmp_path / "runs")
    assert report["passed"], report.get("error")
    assert report["seed"] == 51001
    assert {101, 42121} <= report["layout"]["compared"].keys()
    cases = report["cases"]
    assert cases["positive"]["task_success"] is cases["replay"]["task_success"] is True
    assert cases["positive"]["metrics"] == cases["replay"]["metrics"]
    assert cases["slip"]["failure_reason"] == "cabinet_slip"
    assert cases["slip"]["metrics"]["first_failure_t_s"] > 0
    assert cases["insufficient"]["metrics"]["min_open_mm"] < 70
    assert not cases["empty"]["task_success"]
    assert all(
        c["metrics"]["samples"] == 251 and c["metrics"]["window_s"] == 0.5
        for c in cases.values()
    )
    folder = service.verification_root / ITEM / report["verification_fingerprint"]
    resets = [
        json.loads(line) for line in (folder / "resets.jsonl").read_text().splitlines()
    ]
    assert len(resets) == 5 and all(
        row["frames"] == resets[0]["frames"] for row in resets
    )
    assert service.show(ITEM)["state"] == "verifying"
    service.move(ITEM, source="verifying", target="released")
    service.resolve(ITEM, purpose="official")
    path = service.root / "released" / f"{ITEM}.yaml"
    spec = read_yaml(path)
    spec["instruction"] += "请注意。"
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(CatalogError) as err:
        service.resolve(ITEM, purpose="official")
    assert err.value.code == "VERIFICATION_STALE"


def test_live_worker_snapshot_and_reset(service):
    task = service.resolve(ITEM, purpose="trial").task
    task = replace(
        task, init_kwargs=dict(task.init_kwargs, render_init=False, render_steps=False)
    )
    with closing(create_env(task.env_name)) as env:
        with pytest.raises(RpcProtocolError, match="seed"):
            env.reset(replace(task, seed=task.seed + 1))
        obs = env.reset(task)
        origin = env.privileged_state()["origin_xy_m"]
        action, _ = batch([{"left": [None] * 6 + [36]}], obs.arms, {})
        before = env.snapshot()
        verdict = env.finalize()
        after = env.snapshot()
        assert env.privileged_state()["time"] == verdict["time_s"]
        assert verdict == env.finalize()
        assert env.privileged_state()["time"] == verdict["time_s"]
        with pytest.raises(RpcProtocolError, match="finalized"):
            env.step(action)
        env.restore(before)
        assert env.privileged_state()["origin_xy_m"] == origin
        assert not env.step(action).terminated
        assert env.finalize()["time_s"] > verdict["time_s"]
        env.restore(after)
        assert env.finalize() == verdict
        obs = env.reset(task)
        held = {}
        for row in json.loads((CHECKS / "positive.json").read_text()):
            action, held = batch([row], obs.arms, held)
            outcome = env.step(action)
            assert outcome.executed_steps == 1 and not outcome.terminated
            obs = outcome.observation
        assert env.finalize()["task_success"]
        legacy = task.init_kwargs.copy()
        legacy.pop("judge_ref")
        env.reset(replace(task, init_kwargs=legacy))
        assert not callable(env.finalize)


def test_check_bytes_and_judge_rule_bind_report(tmp_path, monkeypatch):
    from wmllm.env.bimanual_code import judges
    from wmllm.eval import catalog

    monkeypatch.setattr(catalog, "CHECKS", tmp_path)
    path = tmp_path / "test.json"
    spec = read_yaml(DEFAULT / "verifying" / f"{ITEM}.yaml")
    path.write_text("[]")
    original = catalog.verification_fingerprint(spec)
    path.write_text("[{}]")
    assert catalog.verification_fingerprint(spec) != original
    path.write_text("[]")
    monkeypatch.setattr(
        judges,
        "DRAWER_TERMINAL_V1",
        replace(judges.DRAWER_TERMINAL_V1, min_open_m=0.071),
    )
    assert catalog.verification_fingerprint(spec) != original
