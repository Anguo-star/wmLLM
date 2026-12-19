"""Versioned language goals for the console's installed TaskSpecs.

Run python -m examples.real2sim.console.bank --help from the repository root.
The simulator always resets the registered TaskSpec. Only the user goal changes.
"""

import argparse
import json
import os
import random
import unicodedata
from collections import Counter
from dataclasses import replace
from pathlib import Path

import yaml

from wmllm.env.bimanual_code import ALL_SCENARIO_NAMES
from wmllm.env.inspatio import NAME
from wmllm.env.inspatio.judges import HOLD, PLACE, lift_task
from wmllm.env.inspatio.layouts import digest
from wmllm.env.scene import _SceneLoader

DEFAULT = Path(__file__).resolve().parents[3] / "configs/real2sim/console_bank.yaml"
DIFFICULTY = ("easy", "medium", "hard")
DIMENSIONS = ("task", "scene", "difficulty", "grading", "backend")
BALANCE = ("task", "difficulty", "backend")


def _config(path):
    path = Path(path or os.getenv("WM_CONSOLE_BANK") or DEFAULT)
    try:
        cfg = yaml.load(path.read_text(encoding="utf-8"), Loader=_SceneLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"无法读取题库 {path}，{exc}") from exc
    if (
        not isinstance(cfg, dict)
        or set(cfg) != {"version", "layouts", "instructions"}
        or type(cfg["version"]) is not int
        or cfg["version"] != 1
        or not all(isinstance(cfg[k], list) for k in ("layouts", "instructions"))
    ):
        raise ValueError("题库需要 version: 1、layouts 和 instructions")
    for key, fields in (
        ("layouts", {"scene", "seed"}),
        ("instructions", {"scene", "task", "difficulty", "instruction"}),
    ):
        for row in cfg[key]:
            if (
                not isinstance(row, dict)
                or set(row) != fields
                or not isinstance(row["scene"], str)
            ):
                raise ValueError(f"{key} 每项需要 {sorted(fields)}")
            if key == "instructions":
                _check_goal(row["instruction"], row["task"], row["difficulty"])
            elif type(row["seed"]) is not int or not 0 <= row["seed"] < 2**32:
                raise ValueError("布局需要 32 位非负整数种子")
    return cfg


def _variant(scenes, scene, seed):
    base = scenes.get(scene) if isinstance(scene, str) else None
    if (
        not base
        or base.env_name != "bimanual_code"
        or base.init_kwargs.get("scenario_name") not in ALL_SCENARIO_NAMES
        or base.metadata.get("split")
    ):
        raise ValueError("只支持从已安装的 Trossen 双臂工位扩展布局")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("布局需要 32 位非负整数种子")
    name = base.init_kwargs["scenario_name"]
    original = scenes.get(f"{base.env_name}/{name}", base)
    if seed in (base.seed, original.seed):
        raise ValueError(f"重复布局 {name} {seed}")
    task_id = f"{name}-{seed}"
    title = base.metadata.get("title", name).partition(" · ")[0]
    task = replace(
        base,
        task_id=task_id,
        seed=seed,
        init_kwargs=dict(base.init_kwargs, seed=seed),
        metadata=dict(base.metadata, title=f"{title} · {seed}"),
    )
    return f"{base.env_name}/{task_id}", task


def generate(scenes, scene, seed):
    """Register a new deterministic layout without changing its source task."""
    key, task = _variant(scenes, scene, seed)
    if key in scenes:
        raise ValueError(f"重复布局 {key}")
    scenes[key] = task
    return key


def _check_goal(instruction, task, difficulty):
    if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 500:
        raise ValueError("指令需为 1 至 500 字")
    if (
        not isinstance(task, str)
        or not task.isidentifier()
        or difficulty not in DIFFICULTY
    ):
        raise ValueError("任务名需为有效标识符，难度为 easy、medium 或 hard")


def _item(scenes, scene, task=None, difficulty=None, instruction=None):
    spec = scenes[scene]
    opts = spec.init_kwargs
    judge = opts.get("judge_ref") if spec.env_name == NAME else None
    layout = scene.removesuffix("-hold") if judge == HOLD else scene
    if instruction is None:
        instruction = spec.instruction
        task = {PLACE: "place", HOLD: "hold"}.get(
            judge, opts.get("scenario_name", spec.task_id)
        )
        if spec.env_name == "fineart_replay":
            task = "yellow_bin"
        difficulty = "easy" if task in ("hold", "click_bell") else "medium"
        if spec.env_name == "bimanual_code":
            difficulty = "hard"
    _check_goal(instruction, task, difficulty)
    instruction = instruction.strip()
    auto = judge in (PLACE, HOLD) and instruction == spec.instruction
    item = {
        "scene": scene,
        "task": task,
        "difficulty": difficulty,
        "instruction": instruction,
        "seed": spec.seed,
        "layout": layout,
        "backend": spec.env_name,
        "grading": "auto" if auto else "review",
    }
    return dict(id=digest([1, item, opts])[:16], **item)


def validate(items, scenes):
    """Check scene bindings and grading before counting actual, available questions."""
    if not isinstance(items, (list, tuple)):
        raise TypeError("请提供题目列表")
    ids, pairs = set(), set()
    for row in items:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("scene"), str)
            or row["scene"] not in scenes
            or not all(
                isinstance(row.get(k), str)
                for k in ("instruction", "task", "difficulty")
            )
            or type(row.get("seed")) is not int
        ):
            raise ValueError("缺少题目字段或场景未安装")
        expected = _item(
            scenes, row["scene"], row["task"], row["difficulty"], row["instruction"]
        )
        if expected != row:
            raise ValueError(f"题目与场景、指令或判分规则不符 {row['scene']}")
        text = unicodedata.normalize("NFKC", row["instruction"]).casefold()
        pair = row["layout"], "".join(text.split()).rstrip("。.!！")
        if not pair[1]:
            raise ValueError("指令不能为空")
        if row["id"] in ids or pair in pairs:
            raise ValueError(f"同一起点重复指令 {row['scene']}")
        ids.add(row["id"])
        pairs.add(pair)
    stats = {k: dict(Counter(row[k] for row in items)) for k in DIMENSIONS}
    return dict(
        total=len(items),
        layouts=len({p[0] for p in pairs}),
        instructions=len({p[1] for p in pairs}),
        **stats,
    )


def _build(scenes, cfg):
    from .stations import ROBOTWIN, TROSSEN

    available = scenes.copy()
    optional = {
        *(f"bimanual_code/{name}" for name in TROSSEN),
        *(f"robotwin/{name}" for name in ROBOTWIN),
        "fineart_replay/fineart_08691_443",
    }
    missing = optional - available.keys()
    registered = set()

    def register(key, task):
        if key in registered or (key in available and available[key] != task):
            raise ValueError(f"重复布局 {key}")
        registered.add(key)
        available[key] = task

    for key, spec in scenes.items():
        if spec.env_name == NAME and spec.init_kwargs.get("judge_ref") == PLACE:
            register(key + "-hold", lift_task(spec))
    for row in cfg["layouts"]:
        if row["scene"] in missing and row["scene"].startswith("bimanual_code/"):
            key = f"{row['scene']}-{row['seed']}"
            if key in missing:
                raise ValueError(f"重复布局 {key}")
            missing.add(key)
        else:
            register(*_variant(available, **row))
    items = [_item(available, key) for key in available]
    for row in cfg["instructions"]:
        if row["scene"] in missing:
            continue
        if row["scene"] not in available:
            raise ValueError(f"未知场景 {row['scene']}")
        items.append(_item(available, **row))
    stats = validate(items, available)
    scenes.update(available)
    return {
        "version": cfg["version"],
        "items": items,
        "stats": stats,
        "unavailable": sorted(missing),
    }


def catalog(scenes, config=None):
    """Expand episode.scenes(None) in place only once all checks pass."""
    return _build(scenes, _config(config))


def sample(items, count=1, *, task=None, seed=0, balance=None):
    """Draw without replacement, optionally rotating across nonempty groups."""
    pool = [r for r in items if task is None or r["task"] == task]
    if type(count) is not int or not 1 <= count <= len(pool):
        raise ValueError(f"匹配到 {len(pool)} 道题，请检查任务名与抽样数量")
    if type(seed) is not int:
        raise ValueError("抽样种子需为整数")
    rng = random.Random(seed)
    pool.sort(key=lambda r: r["id"])
    if balance is None:
        return rng.sample(pool, count)
    if balance not in BALANCE:
        raise ValueError("均衡维度请选择 task、difficulty 或 backend")
    rng.shuffle(pool)
    groups = {}
    for row in pool:
        groups.setdefault(row[balance], []).append(row)
    result, usage = [], Counter()
    while len(result) < count:
        keys = list(groups)
        rng.shuffle(keys)
        keys = keys[: count - len(result)]
        # Pick the most constrained layouts first within the chosen groups.
        keys.sort(key=lambda k: len({r["layout"] for r in groups[k]}))
        for key in keys:
            options = groups[key]
            pick = min(options, key=lambda r: usage[r["layout"]])
            options.remove(pick)
            if not options:
                del groups[key]
            usage[pick["layout"]] += 1
            result.append(pick)
    return result


def add(
    scenes,
    out,
    *,
    scene,
    seed=None,
    instruction=None,
    task=None,
    difficulty="medium",
    config=None,
):
    """Write a separate, reloadable YAML. Never edit the packaged configuration."""
    if instruction is None and (seed is None or task is not None):
        raise ValueError("请提供新布局种子或指令，任务名需与指令一起提供")
    cfg = _config(config)
    expanded = scenes.copy()
    _build(expanded, cfg)
    if not isinstance(scene, str) or scene not in expanded:
        raise ValueError(f"未知场景 {scene}")
    if seed is not None:
        key = generate(expanded, scene, seed)
        cfg["layouts"].append({"scene": scene, "seed": seed})
        scene = key
    if instruction is not None:
        if task is None:
            task = "custom"
        cfg["instructions"].append(
            {
                "scene": scene,
                "task": task,
                "difficulty": difficulty,
                "instruction": instruction,
            }
        )
    data = _build(expanded, cfg)
    with Path(out).open("x", encoding="utf-8") as stream:
        yaml.safe_dump(cfg, stream, allow_unicode=True, sort_keys=False)
    scenes.update(expanded)
    return data


def main(argv=None):
    from .episode import scenes

    parser = argparse.ArgumentParser(
        description="列题、校验分布、按任务抽题或另存新配置"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("list", "stats", "sample", "add"):
        cmd = commands.add_parser(name)
        cmd.add_argument(
            "--config", type=Path, help="默认用 WM_CONSOLE_BANK 或内置题库"
        )
        if name in ("sample", "add"):
            cmd.add_argument("--seed", type=int, help="新增布局或抽样的种子")
            cmd.add_argument("--task")
        if name == "sample":
            cmd.add_argument("--count", type=int, default=1)
            cmd.add_argument("--balance", choices=BALANCE, help="按单一维度轮转抽题")
            cmd.add_argument(
                "--stats",
                action="store_true",
                help="对比候选池、随机抽样与本次抽样的分布",
            )
        if name == "add":
            cmd.add_argument(
                "--scene", required=True, help="例如 bimanual_code/dual_bin_sort"
            )
            cmd.add_argument("--instruction")
            cmd.add_argument("--difficulty", choices=DIFFICULTY, default="medium")
            cmd.add_argument(
                "--out", type=Path, required=True, help="另存到新 YAML 文件"
            )
    args = parser.parse_args(argv)
    try:
        installed = scenes(None)
        if args.command == "add":
            result = add(
                installed,
                args.out,
                scene=args.scene,
                seed=args.seed,
                instruction=args.instruction,
                task=args.task,
                difficulty=args.difficulty,
                config=args.config,
            )["stats"]
        else:
            data = catalog(installed, args.config)
            result = data["stats"] if args.command == "stats" else data["items"]
            if args.command == "sample":
                pool = [
                    r for r in result if args.task is None or r["task"] == args.task
                ]
                seed = args.seed or 0
                result = sample(pool, args.count, seed=seed, balance=args.balance)
                if args.stats:
                    result = {
                        "items": result,
                        "eligible": validate(pool, installed),
                        "random": validate(
                            sample(pool, args.count, seed=seed), installed
                        ),
                        "sampled": validate(result, installed),
                    }
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
