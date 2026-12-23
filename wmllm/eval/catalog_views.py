"""Join the installed registry, stable template metadata and mutable evaluation items."""

from __future__ import annotations

import re

import yaml

from .catalog import (
    DEFAULT,
    SCENE,
    CatalogError,
    fields,
    labels,
    read_yaml,
    require,
    string,
)

PROFILES = DEFAULT.parent / "scene_profiles.yaml"
FAMILIES = ("rigid_pick_place", "bimanual", "environment", "fine_contact", "deformable")
PLATFORMS = {
    "trossen": "Trossen · MuJoCo",
    "piper": "PiPER · MuJoCo",
    "robotwin": "RoboTwin · SAPIEN",
    "fineart": "FineART · Real2Sim",
    "other": "其他场景",
}
CAMERAS = {
    "trossen": ["cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"],
    "piper": ["front", "left_wrist", "right_wrist"],
    "robotwin": ["head_camera", "left_camera", "right_camera"],
}
CAMERAS["fineart"] = CAMERAS["trossen"]
DRAWER = "bimanual_code/hold_and_pull"


def load_profiles(path=PROFILES):
    config = read_yaml(path)
    fields(config, ("version", "families", "profiles", "piper"))
    require(
        type(config["version"]) is int and config["version"] == 1, "分布配置版本无效"
    )
    fields(config["families"], FAMILIES)
    for name in config["families"].values():
        string(name, "family")
    required = (
        "family",
        "secondary_families",
        "robot",
        "stage",
        "capability",
        "coverage_task",
    )
    fields(config["piper"], required)
    require(isinstance(config["profiles"], dict), "profiles 需要映射")
    for key, profile in config["profiles"].items():
        require(SCENE.fullmatch(string(key, "template")), "模板名称无效")
        fields(profile, (*required, "object"))
        family = profile["family"]
        require(family in FAMILIES, f"{key} 主任务族无效")
        labels(profile["secondary_families"], "secondary_families", allow_empty=True)
        require(
            set(profile["secondary_families"]) <= set(FAMILIES) - {family},
            "辅助任务族无效",
        )
        for field in ("object", "stage", "capability"):
            labels(profile[field], field)
        string(profile["robot"], "robot")
        if profile["coverage_task"] is not None:
            string(profile["coverage_task"], "coverage_task")
    return config


def installed_tasks():
    from wmllm.workflow.native import bank, episode, stations

    try:
        tasks = episode.scenes(None)
    except FileNotFoundError:
        # The PiPER asset index is optional on a catalog-only machine.
        tasks = {f"{t.env_name}/{t.task_id}": t for t in stations.available()}
    bank.catalog(tasks)
    return tasks


def coverage(root=None):
    """Keep expensive collection scans off the normal catalog read/write path."""
    from wmllm.dataset.cot import distribution
    from wmllm.real2sim import inspatio_runtime

    try:
        report = distribution.coverage(root or inspatio_runtime() / "outputs/native")
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise CatalogError(
            "COVERAGE_UNAVAILABLE", f"布局统计不可用，{exc}", 503
        ) from exc
    return {"tasks": report["tasks"], "skipped": report["skipped"]}


def _identity(key, opts):
    base, _, task = key.partition("/")
    if base == "bimanual_code":
        scenario = opts.get("scenario_name") or re.sub(r"-[0-9]+$", "", task)
        return "trossen", f"{base}/{scenario}"
    if base.startswith("piper_"):
        return "piper", f"{base}/{task.partition('-')[0]}"
    return {"fineart_replay": "fineart", "robotwin": "robotwin"}.get(base, "other"), key


def _scene(key, task, profiles, info):
    from wmllm.workflow.native.stations import ROBOTWIN, TROSSEN

    opts = getattr(task, "init_kwargs", {})
    platform, template = _identity(key, opts)
    profile = profiles.get(template)
    task_id = template.partition("/")[2]
    default = {**TROSSEN, **ROBOTWIN}.get(task_id, (task_id or key, ""))
    title = info.get("name") or getattr(task, "metadata", {}).get("title") or default[0]
    goal = task if isinstance(task, str) else getattr(task, "instruction", default[1])
    seed = getattr(task, "seed", None)
    if platform == "fineart" and not task:
        title = "黄块入箱"
    if platform == "piper" and profile:
        side = "左侧" if "-left" in key else "右侧"
        hold = key.endswith("-hold") or opts.get("judge_ref") == "retail_hold@v1"
        title = profile["object"][0] + " · " + side + (" · 持物" if hold else " · 入篮")
        if hold:
            profile = dict(profile, stage=[*profile["stage"][:-1], "等待与结束"])
    views = opts.get("views") or opts.get("cameras") or CAMERAS.get(platform, [])
    return {
        "key": key,
        "template": template,
        "name": title,
        "platform": platform,
        "instruction": goal,
        "seed": seed,
        "available": task is not None,
        "views": list(views),
        "family": None,
        "secondary_families": [],
        "robot": "",
        "object": [],
        "stage": [],
        "capability": [],
        "coverage_task": None,
    } | (profile or {})


def scene_index(tasks=None, *, scene_info=None, config=None):
    config = config or load_profiles()
    profiles = config["profiles"]
    tasks = dict(installed_tasks() if tasks is None else tasks)
    # Keep optional stations visible, including when their assets are not installed.
    for key in profiles:
        if not key.startswith("piper_"):
            tasks.setdefault(key, None)
    return [
        _scene(key, task, profiles, (scene_info or {}).get(key, {}))
        for key, task in tasks.items()
    ]


def snapshot(catalog, tasks=None, *, scene_info=None, layouts=None):
    data = catalog.snapshot()
    config = load_profiles()
    scenes = scene_index(tasks, scene_info=scene_info, config=config)
    targets = (
        {row["task"]: row for row in layouts["tasks"]} if layouts is not None else {}
    )
    templates = {s["key"]: s["template"] for s in scenes}
    by_template = {}
    for item in data["items"]:
        key = item["scene"]
        platform, template = _identity(key, {})
        item["template"] = templates.get(key, template)
        # PiPER variants have different goals. Trossen seeds share a task.
        binding = key if platform == "piper" else item["template"]
        by_template.setdefault(binding, []).append(item)
    for scene in scenes:
        binding = scene["key"] if scene["platform"] == "piper" else scene["template"]
        items = by_template.get(binding, [])
        scene["item_ids"] = [i["id"] for i in items]
        scene["states"] = sorted({i["state"] for i in items}) or ["unlisted"]
        if layouts is not None:
            scene["coverage"] = targets.get(scene["coverage_task"])
    families = []
    for key, name in config["families"].items():
        group = [s for s in scenes if s["family"] == key]
        families.append(
            {
                "id": key,
                "name": name,
                "templates": sorted({s["template"] for s in group}),
                "count": len({s["template"] for s in group if s["available"]}),
            }
        )
    return dict(data, scenes=scenes, families=families, platforms=PLATFORMS)


def draft(
    scene, *, seed, condition="normal", pair_group, instruction=None, missing_view=None
):
    """Build an editable v1 draft. Pending references cannot supply release evidence."""
    if not scene["family"] or not scene["views"]:
        raise CatalogError("PROFILE_REQUIRED", "请先配置场景分布和相机", 422)
    if condition == "recovery":
        raise CatalogError("PREFIX_REQUIRED", "恢复题需要完整的回放前缀配置", 422)
    views = scene["views"]
    if condition == "missing_view":
        missing = views[-1] if missing_view is None else missing_view
        require(missing in views, "请选择要移除的相机")
        views = [v for v in views if v != missing]
    else:
        require(missing_view is None, "仅缺一路画面题可移除相机")
    drawer = scene["template"] == DRAWER
    goal = (
        "把抽屉拉开至少 7 厘米。完成时，柜体相对起点的水平偏移要小于 3 厘米。"
        if drawer
        else scene["instruction"]
    )
    return {
        "version": 1,
        "title": scene["name"],
        "scene": scene["template"] if scene["platform"] == "trossen" else scene["key"],
        "condition": condition,
        "pair_group": pair_group,
        "start": {"type": "reset", "seed": seed},
        "instruction": goal if instruction is None else instruction,
        "observation": {"views": views, "history": "native_v1"},
        "execution": {
            "protocol": "native_waypoints_v1",
            "timing": "serial",
            "max_rounds": 12,
            "max_waypoints_per_round": 8,
            "end_policy": "explicit_stop",
        },
        "judge": {"ref": "drawer_terminal@v1" if drawer else "pending@v1"},
        "verification": {"checks": "hold_and_pull@v1" if drawer else "pending@v1"},
        "capability": scene["capability"],
    }


def add(catalog, data, tasks=None, *, scene_info=None, **options):
    """Shared request schema for HTTP and CLI. Never accept a file path over HTTP."""
    if "spec" in data:
        fields(data, ("item_id", "spec"))
        spec = data["spec"]
    else:
        fields(
            data,
            ("item_id", "scene", "seed"),
            ("pair_group", "condition", "instruction", "missing_view"),
        )
        string(data["scene"], "scene", 256)
        scene = next(
            (
                s
                for s in scene_index(tasks, scene_info=scene_info)
                if s["key"] == data["scene"]
            ),
            None,
        )
        if scene is None:
            raise CatalogError("SCENE_NOT_FOUND", "找不到场景", 404)
        spec = draft(
            scene,
            seed=data["seed"],
            condition=data.get("condition", "normal"),
            instruction=data.get("instruction"),
            missing_view=data.get("missing_view"),
            pair_group=data.get("pair_group", data["item_id"]),
        )
    return catalog.add(spec, item_id=data["item_id"], **options)
