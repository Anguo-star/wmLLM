"""Nero group isolation, frozen-code validation and independent closed-loop checks."""

from __future__ import annotations

import io
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from apps.console import recordings
from tools.sim import nero_records as data
from wmllm.agent.rua.nero import factory, render, rollout
from wmllm.env.nero_twin import Twin, fit_servo, forward

pytest.importorskip("scipy")
lab = pytest.importorskip("tools.sim.nero_lab")


def test_pinned_partition_keeps_repeated_sources_together():
    recipe = json.loads(lab.RECIPE.read_bytes())
    ids = [i for group in recipe["groups"].values() for i in group] + [98]
    rows = [{"source": f"demo_both_pick{i}", "episode": str(j), "header": str(j)} for j, i in enumerate(ids)]
    split = data.partition(rows, recipe)
    assert {k: len(v) for k, v in split.items()} == {"train": 68, "dev": 12, "test": 12, "reserve": 10}
    assert sum(r["source"] == "demo_both_pick98" for r in split["train"]) == 2
    for group in split.values():
        with pytest.raises(ValueError, match="shares"):
            data.independent([{**group[0], "episode": "renamed"}], split)
    recipe["groups"]["dev"].append(98)
    with pytest.raises(ValueError, match="Overlapping"):
        data.partition(rows, recipe)


def test_delay_model_and_disposable_shadow():
    u = np.random.default_rng(11).normal(0, 0.001, (500, 16))
    q = np.vstack([np.zeros((2, 16)), u[:-2]])
    model = fit_servo([SimpleNamespace(state=q, commands=u)], 4)
    assert np.allclose(model["weights"][1], 1, atol=0.0001)
    t = Twin(model, q[0])
    history = t.history.copy()
    pred = t.simulate([u[0], u[1]])
    assert np.array_equal(t.history, history)
    assert np.allclose(t.state, 0)
    t.step(u[0])
    assert np.allclose(t.step(u[1]), pred["proprio"])
    assert np.allclose(t.state, u[0], atol=1e-5)


def recording(i):
    from scipy.spatial.transform import Rotation

    q = np.tile(np.linspace(0.01, 0.03 * i, 24)[:, None], (1, 16))
    xyz, rot = forward(q)
    angles = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_euler("xyz").reshape(-1, 2, 3)
    colors = ["blue", "green"] if i % 2 else ["yellow", "red", "green", "blue"]
    return data.Recording(
        f"r{i}",
        colors,
        np.full((12, 32, 3), i, dtype=np.uint8),
        q,
        np.roll(q, -1, axis=0),
        np.concatenate([xyz, angles], axis=2),
        {"pickup": slice(0, 9), "transfer": slice(9, 24)},
        5 if i != 5 else 3,
        {"telemetry": str(i)},
    )


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    recipe = json.loads(lab.RECIPE.read_bytes())
    recipe["groups"] = {"train": [1, 2, 3, 4, 5], "dev": [6, 7], "test": [8], "reserve": [9]}
    path = tmp_path / "recipe.json"
    lab.save(path, recipe)
    monkeypatch.setattr(lab, "RECIPE", path)
    monkeypatch.setattr(lab, "versions", lambda: {"protocol": "test"})
    rows = [{"episode": f"r{i}", "source": f"demo_both_pick{i}", "header": str(i)} for i in range(1, 11)]
    calls = []

    def reader(root, row, exports):
        calls.append(row["episode"])
        assert row["episode"] != "r9", "reserve was opened"
        return recording(int(row["episode"][1:]))

    monkeypatch.setattr(data, "inventory", lambda root: rows[9:] if root.name == "new" else rows[:9])
    monkeypatch.setattr(data, "read", reader)

    def run(stage):
        return lab.run(
            SimpleNamespace(
                stage=stage,
                bundle=tmp_path / "build",
                root=tmp_path / ("new" if stage == "fresh" else "raw"),
                execution_mode="rua-sim",
                out_dir=tmp_path / stage,
            )
        )

    info = run("build")
    assert calls == [f"r{i}" for i in range(1, 8)]
    assert info["skills"] == {"1": 2, "3": 2}
    return run, calls, info


def test_frozen_evaluation_and_console_download(experiment, tmp_path, monkeypatch):
    run, calls, info = experiment
    monkeypatch.setattr(lab, "build", lambda *_: pytest.fail("refit in validation"))
    for stage in ("test", "fresh"):
        assert run(stage)["version"] == info["version"]
    assert calls[-2:] == ["r8", "r10"]
    assert set(recordings.catalog(tmp_path)["nero"]["builds"]) == {"build"}
    plan = recordings.plan({"mode": "nero", "stage": "test", "build": "build", "root": "/ignored"}, tmp_path)
    assert plan["args"] == [
        "nero",
        "test",
        "--execution-mode",
        "rua-sim",
        "--bundle",
        str(tmp_path / "build"),
    ]
    result = recordings.result(tmp_path, "test")
    assert result["nero"]["p95"]["fk"]["flange_mm"] == 0
    with zipfile.ZipFile(io.BytesIO(recordings.nero_archive(tmp_path, "test"))) as z:
        assert {"bundle.json", "policy.py", "EXPERIENCE.md", "experience.json", "report.json"} <= set(
            z.namelist()
        )
    (tmp_path / "test" / "nero.zip").write_bytes(b"modified")
    with pytest.raises(ValueError):
        recordings.nero_archive(tmp_path, "test")
    (tmp_path / "test" / "report.json").write_text("{}")
    with pytest.raises(ValueError):
        recordings.result(tmp_path, "test")
    with pytest.raises(ValueError, match="empty output"):
        run("test")


@pytest.mark.parametrize("stage,key", [("reserve", "ok"), ("test", "../x"), ("test", "/tmp"), ("other", "")])
def test_web_cannot_release_reserve_or_submit_paths(stage, key, tmp_path):
    with pytest.raises(ValueError):
        recordings.plan({"mode": "nero", "stage": stage, "build": key}, tmp_path)


@pytest.mark.parametrize("mode", ["rua-sim", "rua-clean"])
def test_controller_uses_no_reference_future(experiment, tmp_path, mode):
    bundle = lab.frozen(tmp_path / "build")
    make = factory(bundle["tasks"])
    record = recording(8)

    def predict():
        policy = make(bundle, record.colors, record.image, mode)
        assert set(policy.support) == {"r2", "r4"}
        return rollout(policy, bundle["servo"], record.state[0])

    states, usage = predict()
    record.state[1:] = np.nan
    record.commands[:] = np.nan
    record.stages.clear()
    assert np.array_equal(states, predict()[0])
    assert usage["simulated_steps"] == (24 if mode == "rua-sim" else 0)
    assert usage["steps"] == 24 and not usage["invalid"]
    record.state[0] = 0.1
    assert not np.array_equal(states[1:], predict()[0][1:])


def test_code_and_model_changes_fail_closed(experiment, tmp_path):
    folder = tmp_path / "build"
    bundle = lab.frozen(folder)
    path = folder / "policy.py"
    path.write_text("raise AssertionError()")
    with pytest.raises(ValueError, match="changed"):
        lab.frozen(folder)
    path.write_text(render(bundle["tasks"]))
    bundle["recipe"]["neighbors"] = 123
    lab.save(folder / "bundle.json", bundle)
    with pytest.raises(ValueError, match="changed"):
        lab.frozen(folder)
    bundle["tasks"]["1"]["order"] = ['x")']
    with pytest.raises(ValueError, match="skill"):
        render(bundle["tasks"])


def test_hardware_labels_must_match_recorded_policy():
    rows = [
        SimpleNamespace(episode=str(i), policy_version=v, success=s)
        for i, (v, s) in enumerate([("a", True), ("a", False), ("a", None), ("b", True), (None, True)])
    ]
    assert lab.hardware_evidence(rows, "a") == {
        "attributed": 3,
        "judged": 2,
        "successes": 1,
        "outcomes": {"0": True, "1": False},
    }
