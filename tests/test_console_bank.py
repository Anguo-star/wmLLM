"""Offline coverage of the console bank, including installs without optional assets."""

import json

import pytest
import yaml

from examples.real2sim.console import bank, episode, stations
from wmllm.api.types import TaskSpec
from wmllm.env.inspatio import case_tasks, scene_config
from wmllm.env.inspatio.judges import HOLD, PLACE

SORT = "bimanual_code/dual_bin_sort"
CAN = "piper_retail@v1/obj_000022-left"


@pytest.fixture
def scenes(monkeypatch):
    monkeypatch.delenv("WM_CONSOLE_BANK", raising=False)
    case = {
        "case_id": "obj_000022-left",
        "seed": 1,
        "side": "left",
        "regime": "public_left",
    }
    result = {CAN: case_tasks(scene_config(), [case], views=[])[0]}
    for name, (title, text) in stations.TROSSEN.items():
        result["bimanual_code/" + name] = TaskSpec(
            name,
            text,
            "bimanual_code",
            seed=42121,
            init_kwargs={"scenario_name": name, "render_init": True},
            metadata={"title": title},
        )
    return result


def test_registered_goals_keep_the_same_start_and_distinct_judges(scenes):
    data = bank.catalog(scenes)
    assert data == bank.catalog(scenes)
    assert scenes[CAN].init_kwargs["judge_ref"] == PLACE
    assert scenes[CAN + "-hold"].init_kwargs["judge_ref"] == HOLD
    auto = [r for r in data["items"] if r["grading"] == "auto"]
    assert {r["task"] for r in auto} == {"place", "hold"}
    assert {r["layout"] for r in auto} == {CAN}
    assert {r["seed"] for r in auto} == {1}
    assert len({r["id"] for r in auto}) == 2
    assert all(r["instruction"] == scenes[r["scene"]].instruction for r in auto)
    stats = data["stats"]
    assert stats["layouts"] == 1 + 2 * len(stations.TROSSEN)
    assert stats["scene"][SORT] == 3
    assert "robotwin/click_bell" in data["unavailable"]
    assert "robotwin" not in stats["backend"]
    for field in bank.DIMENSIONS:
        assert sum(stats[field].values()) == stats["total"] == len(data["items"])
    for name in stations.TROSSEN:
        key = "bimanual_code/" + name
        base, variant = scenes[key], scenes[key + "-101"]
        assert variant.seed == variant.init_kwargs["seed"] == 101 != base.seed
        assert variant.init_kwargs["scenario_name"] == name
        assert "seed" not in base.init_kwargs


def test_same_scene_different_goals_and_reproducible_sample(scenes):
    rows = bank.catalog(scenes)["items"]
    chosen = bank.sample(rows, 2, task="sort_one", seed=7)
    assert chosen == bank.sample(rows[::-1], 2, task="sort_one", seed=7)
    assert {r["scene"] for r in chosen} == {SORT}
    assert len({r["instruction"] for r in chosen}) == 2
    assert all(r["grading"] == "review" for r in chosen)
    with pytest.raises(ValueError):
        bank.sample(rows, 3, task="sort_one")
    with pytest.raises(ValueError):
        bank.sample(rows, task="missing")
    with pytest.raises(ValueError, match="重复"):
        bank.validate(chosen + chosen, scenes)
    for bad in (
        {"grading": "auto"},
        {"scene": CAN},
        {"seed": 101},
        {"id": "wrong"},
    ):
        with pytest.raises(ValueError):
            bank.validate([dict(chosen[0], **bad)], scenes)


def test_round_robin_sampling_and_summary(scenes, monkeypatch, capsys):
    monkeypatch.setattr(episode, "scenes", lambda _: scenes.copy())
    data = bank.catalog(scenes.copy())
    rows = data["items"]
    for field in bank.BALANCE:
        count = len(data["stats"][field])
        picks = bank.sample(rows, count, balance=field, seed=0)
        assert len({p[field] for p in picks}) == count
        assert picks == bank.sample(rows[::-1], count, balance=field, seed=0)
        all_rows = bank.sample(rows, len(rows), balance=field)
        assert {r["id"] for r in all_rows} == {r["id"] for r in rows}
    with pytest.raises(ValueError):
        bank.sample(rows, balance="unknown")
    bank.main(["sample", "--balance", "task", "--count", "8", "--stats"])
    report = json.loads(capsys.readouterr().out)
    assert report["eligible"] == data["stats"]
    assert report["random"]["total"] == report["sampled"]["total"] == 8
    assert len(report["sampled"]["task"]) == 8
    opts = [r for r in rows if r["task"] in ("sort_one", "dual_bin_sort")]
    chosen = bank.sample(opts, count=2, balance="task")
    assert len({r["layout"] for r in chosen}) == 2


def test_add_cli_round_trip_leaves_existing_configs_and_goals_intact(
    scenes,
    tmp_path,
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(episode, "scenes", lambda _: scenes.copy())
    out = tmp_path / "custom.yaml"
    args = [
        "add",
        "--scene",
        SORT,
        "--seed",
        "208",
        "--instruction",
        "只抬起蓝块。",
        "--task",
        "lift_blue",
        "--out",
        str(out),
    ]
    bank.main(args)
    stats = json.loads(capsys.readouterr().out)
    assert stats["task"]["lift_blue"] == 1
    bank.main(["stats", "--config", str(out)])
    assert stats == json.loads(capsys.readouterr().out)
    monkeypatch.setenv("WM_CONSOLE_BANK", str(out))
    bank.main(["sample", "--task", "lift_blue"])
    (row,) = json.loads(capsys.readouterr().out)
    assert row["scene"] == SORT + "-208"
    assert row["grading"] == "review"
    assert row["instruction"] == "只抬起蓝块。"
    assert row["scene"] not in scenes
    original = out.read_bytes()
    with pytest.raises(FileExistsError):
        bank.add(scenes, out, scene=SORT, seed=333)
    assert out.read_bytes() == original
    assert SORT + "-333" not in scenes
    data = bank.add(
        scenes,
        tmp_path / "next.yaml",
        scene=CAN,
        instruction="商品留在桌上，靠近篮子。",
    )
    assert data["items"][-1]["grading"] == "review"
    assert data["items"][-1]["task"] == "custom"
    assert scenes[CAN].instruction != data["items"][-1]["instruction"]
    assert scenes[row["scene"]].seed == 208


def test_bad_configuration_is_atomic(scenes, tmp_path):
    path = tmp_path / "bad.yaml"
    original = scenes.copy()
    for seed in (42121, -1, True, "3", 2**32):
        with pytest.raises(ValueError):
            bank.generate(scenes, SORT, seed)
    with pytest.raises(ValueError):
        bank.generate(scenes, CAN, 99)
    with pytest.raises(ValueError, match="重复"):
        bank.add(
            scenes,
            path,
            scene=SORT,
            instruction=scenes[SORT].instruction.rstrip("。") + "！",
        )
    assert not path.exists()
    layout = {"scene": SORT, "seed": 77}
    cfg = {"version": 1, "layouts": [layout], "instructions": []}
    for invalid in (
        {"version": 2},
        {"layouts": [layout, layout]},
        {"unknown": True},
        {"layouts": [{"scene": "bimanual_code/typo", "seed": 5}]},
        {
            "instructions": [
                {"scene": SORT, "task": "bad", "instruction": "", "difficulty": "easy"}
            ]
        },
        {
            "instructions": [
                {
                    "scene": SORT,
                    "task": "bad",
                    "instruction": "目标",
                    "difficulty": "easy",
                    "grading": "auto",
                }
            ]
        },
    ):
        path.write_text(yaml.safe_dump(dict(cfg, **invalid)), encoding="utf-8")
        with pytest.raises(ValueError):
            bank.catalog(scenes, path)
    assert scenes == original
    key = bank.generate(scenes, SORT, 42)
    assert scenes[key].seed == 42
    with pytest.raises(ValueError, match="重复"):
        bank.generate(scenes, SORT, 42)
    with pytest.raises(ValueError, match="重复"):
        bank.generate(scenes, key, 42121)


def test_absent_optional_assets_do_not_inflate_counts(scenes, tmp_path):
    out = tmp_path / "portable.yaml"
    bank.add(scenes, out, scene=SORT, seed=204, instruction="让蓝块离开桌面。")
    installed = {CAN: scenes[CAN]}
    data = bank.catalog(installed, config=out)
    assert data["stats"]["task"] == {"place": 1, "hold": 1}
    assert data["stats"]["layouts"] == 1
    assert data["stats"]["instructions"] == 2
    assert set(data["stats"]["scene"]) == set(installed)
    assert SORT + "-204" in data["unavailable"]
    assert {r["scene"] for r in data["items"]}.isdisjoint(data["unavailable"])
