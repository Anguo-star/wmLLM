"""Distribution metadata is inherited by physical variants, without sim assets."""

import json

import pytest

from wmllm.api.types import TaskSpec
from wmllm.dataset.cot import distribution
from wmllm.eval import catalog_views as views
from wmllm.eval.catalog import DEFAULT, CatalogError, EvalCatalog, read_yaml

DRAWER = views.DRAWER


def registry():
    tasks = {
        key: TaskSpec(
            key.split("/")[1],
            "稳住柜体",
            "bimanual_code",
            seed=seed,
            init_kwargs={"scenario_name": "hold_and_pull"},
        )
        for key, seed in ((DRAWER, 42121), (DRAWER + "-101", 101))
    }
    for side in ["left", "right"]:
        for suffix in ["", "-hold"]:
            name = f"obj_000022-{side}{suffix}"
            tasks[f"piper_retail@v1/{name}"] = TaskSpec(name, "抓起", "inspatio_mujoco")
    tasks["custom/replay"] = "未建档回放"
    return tasks


def test_five_families_and_inheritance(tmp_path):
    catalog = EvalCatalog(tmp_path)
    spec = read_yaml(DEFAULT / "verifying/drawer_normal_001.yaml")
    catalog.add(spec, item_id="item")
    data = views.snapshot(catalog, registry())
    families = {row["id"]: row for row in data["families"]}
    assert tuple(families) == views.FAMILIES
    assert [row["name"] for row in families.values()] == [
        "刚体取放",
        "双臂协作",
        "环境操作",
        "精细接触",
        "柔性操作",
    ]
    assert families["deformable"]["count"] == 0
    assert (
        families["environment"]["count"] == families["rigid_pick_place"]["count"] == 1
    )
    assert families["bimanual"]["count"] == 0
    scenes = {s["key"]: s for s in data["scenes"]}
    assert (
        scenes["custom/replay"]["available"] and not scenes["custom/replay"]["family"]
    )
    assert not scenes["robotwin/open_laptop"]["available"]
    assert scenes["robotwin/click_bell"]["family"] == "fine_contact"
    assert scenes["fineart_replay/fineart_08691_443"]["platform"] == "fineart"
    for key in (DRAWER, DRAWER + "-101"):
        assert scenes[key]["template"] == DRAWER
        assert scenes[key]["item_ids"] == ["item"]
        assert scenes[key]["states"] == ["verifying"]
        assert scenes[key]["secondary_families"] == ["bimanual"]
        assert scenes[key]["coverage_task"] == "hold_and_pull"
    piper = [s for s in scenes.values() if s["platform"] == "piper"]
    assert {s["template"] for s in piper} == {"piper_retail@v1/obj_000022"}
    assert all(s["states"] == ["unlisted"] and s["object"] == ["饮料罐"] for s in piper)
    assert {s["name"] for s in piper} == {
        f"饮料罐 · {side} · {goal}"
        for side in ["左侧", "右侧"]
        for goal in ["入篮", "持物"]
    }
    for label in ("开发集", "开源外部对照", "封存测试集"):
        assert label not in json.dumps(data, ensure_ascii=False)


def test_layouts_lazy_and_separate_from_item_counts(tmp_path, monkeypatch):
    catalog = EvalCatalog(tmp_path / "catalog")
    row = {"task": "hold_and_pull", "collected": 4, "target": 12}
    calls = []

    def counted(root):
        calls.append(root)
        return {"tasks": [row], "skipped": 1, "versions": ["large report"]}

    monkeypatch.setattr(distribution, "coverage", counted)
    views.snapshot(catalog, registry())
    assert not calls
    report = views.coverage(tmp_path)
    assert calls == [tmp_path] and set(report) == {"tasks", "skipped"}
    data = views.snapshot(catalog, registry(), layouts=report)
    for s in data["scenes"]:
        if s["template"] == DRAWER:
            assert s["coverage"] == row
        else:
            assert s["coverage"] is None


def test_add_variant_inherits_template_and_omits_one_camera(tmp_path):
    catalog = EvalCatalog(tmp_path)
    data = {
        "item_id": "missing",
        "scene": DRAWER + "-101",
        "seed": 52001,
        "condition": "missing_view",
        "missing_view": "cam_low",
        "pair_group": "drawer_pair",
    }
    result = views.add(catalog, data, registry())
    spec = result["item"]["spec"]
    assert spec["scene"] == DRAWER and spec["start"]["seed"] == 52001
    assert spec["pair_group"] == "drawer_pair"
    assert spec["observation"]["views"] == [
        "cam_high",
        "cam_left_wrist",
        "cam_right_wrist",
    ]
    assert len(views.CAMERAS["trossen"]) == 4
    for override in (
        {"missing_view": "fake"},
        {"condition": "recovery"},
        {"scene": "unknown"},
        {"state": "released"},
    ):
        with pytest.raises(CatalogError):
            views.add(catalog, {**data, **override, "item_id": "another"}, registry())


@pytest.mark.parametrize(
    "old,new",
    [
        ("family: environment", "family: unknown"),
        ("family: environment", "family: [environment]"),
        ("version: 1", "version: true"),
        ("coverage_task: hold_and_pull", "extra: hold_and_pull"),
        ("secondary_families: [bimanual]", "secondary_families: [environment]"),
        ("  deformable: 柔性操作", ""),
    ],
)
def test_strict_profiles(tmp_path, old, new):
    path = tmp_path / "profiles.yaml"
    path.write_text(views.PROFILES.read_text().replace(old, new))
    with pytest.raises(CatalogError):
        views.load_profiles(path)
