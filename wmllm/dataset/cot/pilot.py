"""Pair reference layouts with online questions without opening training or simulator rollouts."""

import json
from collections import Counter
from pathlib import Path

from .distribution import DEFAULT

FIELDS = ("robot", "task", "object", "stage", "outcome", "views", "capability")


def _jsonl(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def dimensions(rows):
    """Count supplied evidence only. Missing annotations must remain visible."""
    counts = {key: Counter() for key in FIELDS}
    for row in rows:
        for key, counter in counts.items():
            values = row.get(key)
            if isinstance(values, list):
                values = " + ".join(sorted(set(values)))
            counter[values or "待核"] += 1
    return {k: dict(v.most_common()) for k, v in counts.items()}


def _index(paths, plan):
    # Repeated runs of the same seed cannot increase coverage.
    seen = {}
    for path in paths:
        path = Path(path).resolve()
        meta = json.loads(path.with_name("summary.json").read_bytes())
        name = meta["scenario"]
        profile = plan["profiles"][name]
        episodes = {ep["episode_id"]: ep for ep in meta["episodes"]}
        if len(episodes) != len(meta["episodes"]):
            raise ValueError("重复轨迹编号")
        turns = Counter()
        with path.open(encoding="utf-8") as stream:
            for line, text in enumerate(stream, 1):
                row = json.loads(text)
                key = row["episode_id"]
                ep = episodes[key]
                seed = ep["seed"]
                turns[key] += 1
                if (
                    row["turn"] != turns[key]
                    or row["environment"] != "sim"
                    or not ep["layout_id"]
                    or ep["source_scene_id"] != f"{name}_s{seed:04d}"
                    or any(
                        row[k] != ep[k]
                        for k in (
                            "layout_id",
                            "seed",
                            "source_scene_id",
                            "source_layout_id",
                        )
                    )
                ):
                    raise ValueError(f"轨迹与起点不一致 {path}:{line}")
                if turns[key] == 1:
                    if (name, seed) in seen or ep["layout_id"] in seen.values():
                        raise ValueError(f"请排除重复布局 {name}/{seed}")
                    seen[name, seed] = ep["layout_id"]
                actions = [
                    a
                    for step in row["action"]["steps"]
                    for arm in step.values()
                    for a in arm
                ]
                grip = [float(a.split()[1]) for a in actions if a.startswith("grip ")]
                stages = []
                if any(g < 0 for g in grip):
                    stages.append("合爪指令")
                if any(g > 0 for g in grip):
                    stages.append("开爪指令")
                if not stages and any(
                    a.startswith(("move ", "rotate ")) for a in actions
                ):
                    stages.append("移动或旋转")
                obs = row["before"]["images"].keys() & row["after"]["images"].keys()
                if not obs:
                    raise ValueError("缺少可对照视角")
                yield {
                    "robot": profile["robot"],
                    "task": name,
                    "object": profile["object"],
                    "stage": stages,
                    "outcome": "执行异常"
                    if row["feedback"].get("error") or not row["executed"]
                    else ("仿真达标" if ep["task_success"] else "仿真未达标"),
                    "views": sorted(obs),
                    "capability": None,
                    "episode_id": key,
                    "layout_id": ep["layout_id"],
                    "scene": ep["source_scene_id"],
                    "source_layout": ep["source_layout_id"],
                    "seed": seed,
                    "trajectory": str(path),
                    "line": line,
                    "turn": row["turn"],
                }
        if not episodes or any(
            turns[k] != v["recorded"] or not turns[k] for k, v in episodes.items()
        ):
            raise ValueError(f"轨迹不完整 {path}")


def build(out, *, trajectory, config=DEFAULT):
    """Require a complete cohort. Use only the first partition for paired data."""
    import yaml

    from wmllm.workflow.native import bank, episode

    plan = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    split = plan["split"]
    teachers, comparisons = plan["online_per_task"], plan["comparison_per_task"]
    if not (
        all(type(x) is int and x > 0 for x in (*split.values(), teachers, comparisons))
        and 0 < comparisons <= teachers <= split["train_candidate"]
    ):
        raise ValueError("每类对照数、模型起点数不能超出训练候选")
    rows = list(_index(trajectory, plan))
    layouts = {r["layout_id"]: r for r in rows if r["turn"] == 1}
    by_task = Counter(r["task"] for r in layouts.values())
    if by_task != plan["tasks"] or any(
        n != sum(split.values()) for n in by_task.values()
    ):
        raise ValueError(f"实际独立布局与分区计划不符 {by_task}")
    roles = [
        s for s in ("train_candidate", "validation", "sealed") for _ in range(split[s])
    ]
    position = Counter()
    cfg = {"version": 1, "layouts": [], "instructions": []}
    held, selected, partitions = [], [], {}
    for layout, row in sorted(
        layouts.items(), key=lambda pair: (pair[1]["task"], pair[1]["seed"])
    ):
        name, seed = row["task"], row["seed"]
        i = position[name]
        position[name] += 1
        partitions[layout] = roles[i]
        if roles[i] != "train_candidate":
            held.extend(
                (
                    layout,
                    "layout:" + layout,
                    "scene:" + row["scene"],
                    "layout:" + row["source_layout"],
                )
            )
        elif i < teachers:
            cfg["layouts"].append({"scene": "bimanual_code/" + name, "seed": seed})
            selected.append((row, i < comparisons))
    for row in rows:
        row["split"] = partitions[row["layout_id"]]
    out = Path(out)
    out.mkdir(parents=True)
    (out / "bank.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )
    questions = bank.catalog(episode.scenes(None), out / "bank.yaml")["items"]
    index = {q["scene"]: q for q in questions}
    queue = []
    for row, contrast in selected:
        q = index[row["source_layout"]]
        if (q["seed"], q["task"]) != (row["seed"], row["task"]):
            raise ValueError("题库与参考起点不一致")
        queue.append(
            {
                "question": q["id"],
                "layout_id": row["layout_id"],
                "scene": q["scene"],
                "seed": q["seed"],
                "task": q["task"],
                "comparison": contrast,
            }
        )
    _jsonl(out / "online.jsonl", (index[p["scene"]] for p in queue))
    _jsonl(out / "pairs.jsonl", queue)
    _jsonl(out / "windows.jsonl", rows)
    (out / "splits.json").write_text(
        json.dumps({"train": [], "holdout": held}), encoding="utf-8"
    )
    report = {
        "layouts": len(layouts),
        "partitions": dict(Counter(partitions.values())),
        "windows": len(rows),
        "online": len(queue),
        "comparison": sum(p["comparison"] for p in queue),
        "dimensions": dimensions(rows),
    }
    (out / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
