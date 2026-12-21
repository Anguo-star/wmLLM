"""Real2Sim is only allowed to bind configured recordings and supported interactive scenes."""

import json
from types import SimpleNamespace

import pytest

from examples.real2sim.console import recordings as ui
from wmllm.api.types import TaskSpec
from wmllm.env.kinematics import bind, make_model
from wmllm.real2sim import discover_mujoco_python


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_configurable_sources(tmp_path, monkeypatch):
    root = tmp_path / "test_set"
    for part in ("north", "south"):
        write(root / part / "meta/info.json", {})
        (root / part / "meta/episodes").mkdir()
    src = {
        "dataset": "test_set",
        "subset": "south",
        "layout": "xyz_xyzw",
        "robot": "probe",
        "fields": [["sensor", 7]],
        "order": ["tip"],
    }
    config = write(
        tmp_path / "profiles.json",
        {"sources": {"custom": src}, "robots": {"probe": {"arms": {"tip": {}}}}},
    )
    monkeypatch.setenv("WM_REAL2SIM_PROFILES", str(config))
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert ui.sources()["custom"]["subsets"] == ["south", "north"]
    data = {
        "dataset": "custom",
        "subset": "north",
        "mode": "sample",
        "episode": 8,
        "frame": 20,
        "count": 4,
    }
    args = ui.plan(dict(data, root="/bad", command="ignored"))["args"]
    assert str(root / "north") in args and str(config) in args and "/bad" not in args
    for change in [
        {"dataset": "missing"},
        {"subset": "../south"},
        {"frame": -1},
        {"episode": True},
        {"count": 0},
        {"count": 1001},
    ]:
        with pytest.raises(ValueError):
            ui.plan(dict(data, **change))


def test_replay_integrity_and_no_contact_task(tmp_path, monkeypatch):
    model = make_model("tool", {"arms": {"tip": {}}}, 10)
    task = bind(
        model,
        {
            "id": "0",
            "profile_id": "tool",
            "arms": {"tip": {"position_m": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]}},
        },
    )
    folder = tmp_path / "first"
    write(folder / "model.json", model)
    write(folder / "task.jsonl", task.to_dict())
    write(folder / "check.json", {"frames": 1})
    write(folder / "trace.json", [{"frame": 0}])
    monkeypatch.setattr(
        ui.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0)
    )
    ui.run({"label": "one", "args": ["sample"]}, folder)
    assert ui.result(tmp_path, "first")["track"] == [{"frame": 0}]
    with pytest.raises(ValueError, match="交互"):
        ui.activate(SimpleNamespace(root=tmp_path), "first")
    write(folder / "model.json", dict(model, fps=2))
    with pytest.raises(ValueError, match="模型版本"):
        ui.result(tmp_path, "first")
    write(folder / "model.json", model)
    write(folder / "trace.json", [{"frame": 1}])
    with pytest.raises(ValueError, match="轨迹"):
        ui.result(tmp_path, "first")
    write(folder / "task.jsonl", {})
    with pytest.raises(ValueError, match="任务"):
        ui.result(tmp_path, "first")
    for key in [str(folder), "..", "../first", "", None]:
        with pytest.raises(ValueError):
            ui.result(tmp_path, key)


def test_audit_is_read_only_and_bound_to_report(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_REAL2SIM_AUDITS", str(tmp_path))
    write(tmp_path / "unused.yaml", {"dataset": {"mode": "other"}})
    write(
        tmp_path / "lab" / "trial.yaml",
        {"dataset": {"mode": "real_lerobot_replay", "frame_indices": [4]}},
    )
    assert list(ui._audits()) == ["lab/trial.yaml"]
    with pytest.raises(ValueError):
        ui.plan({"mode": "audit", "scene": "../trial.yaml"})
    plan = ui.plan({"mode": "audit", "scene": "lab/trial.yaml"})
    folder = tmp_path / "run"
    record = {
        "summary": {},
        "checks": {"pose": False},
        "real_fidelity": "unverified",
        "model_version": "v1",
    }
    write(folder / "audit.json", {"selected": record})
    monkeypatch.setattr(
        ui.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0)
    )
    ui.run(plan, folder)
    assert not ui.result(tmp_path, "run")["audit"]["selected"]["checks"]["pose"]
    with pytest.raises(ValueError, match="交互"):
        ui.activate(SimpleNamespace(root=tmp_path), "run")
    write(folder / "audit.json", {})
    with pytest.raises(ValueError, match="核验"):
        ui.result(tmp_path, "run")


def test_scene_discovery_and_views(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_REAL2SIM_SCENES", str(tmp_path))
    scene = write(tmp_path / "pack" / "v2" / "scene.yaml", {})
    write(scene.with_name("observation.json"), {})
    assert list(ui._scenes()) == ["pack/v2"]
    with pytest.raises(ValueError):
        ui.plan({"mode": "observe", "scene": str(scene)})
    task = TaskSpec(
        "example",
        "goal",
        "fineart_replay",
        init_kwargs={"cameras": [], "scene": {"cameras": ["a", "b", "c"]}},
    )
    assert ui._visual(task).init_kwargs["cameras"] == ["a", "b", "c"]
    assert task.init_kwargs["cameras"] == []
    task.init_kwargs["cameras"] = ["b"]
    assert ui._visual(task).init_kwargs["cameras"] == ["b"]


@pytest.mark.skipif(not discover_mujoco_python(), reason="needs isolated MuJoCo")
def test_observation_to_console(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "WM_REAL2SIM_SCENES", str(ui.ROOT / "examples/real2sim/batch_01")
    )
    request = ui.plan({"mode": "observe", "scene": "8185"})
    ui.run(request, tmp_path / "scene")
    production = SimpleNamespace(
        root=tmp_path,
        tasks={},
        catalog={"scenes": {}, "scene_info": {}, "policies": {}},
    )
    result = ui.result(tmp_path, "scene")
    entry = ui.activate(production, "scene")
    task = production.tasks[entry["scene"]]
    assert task.metadata["real_fidelity"] == "unverified"
    assert task.init_kwargs["render_init"] and task.init_kwargs["render_steps"]
    assert result["views"] == task.init_kwargs["scene"]["cameras"]
    assert 0 <= result["contacts"]["overlap_mm"] < 1
    write(tmp_path / "scene" / "initial_contacts.json", {})
    with pytest.raises(ValueError, match="接触"):
        ui.activate(production, "scene")
