"""Freeze comparable distribution slices. This reads indexes, never frames or training data."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from .distribution import DEFAULT
from .pilot import FIELDS

UNITS = {"real": "轨迹", "pilot": "布局", "online": "起点", "compare": "起点"}


def _read(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _signals(r):
    if r["feedback"].get("error"):
        return "部分执行后报错" if r["executed"] else "未执行 · 报错"
    return "执行无报错" if r["executed"] else "未执行"


def _capabilities(decision):
    labels = [
        label
        for field, label in (
            ("observation", "状态描述"),
            ("expectation", "事前预判"),
            ("previous_check", "事后复核"),
        )
        if str(decision.get(field) or "").strip()
    ]
    try:
        points = json.loads(decision.get("action") or "[]")
    except (ValueError, TypeError):
        return labels
    if (
        isinstance(points, list)
        and points
        and all(isinstance(p, dict) and p for p in points)
    ):
        labels.append("动作选择")
    return labels


def _branches(path):
    info = json.loads((path / "summary.json").read_bytes())
    branches = info["branches"]
    offsets = {b["offset"] for b in branches}
    expected = {b["episode_id"]: b for b in branches}
    if (
        info.get("replay_verified") is not True
        or len(offsets) < 2
        or 0 not in offsets
        or len(branches) != len(offsets)
        or len(expected) != len(branches)
    ):
        raise ValueError("需要复现原动作并核对完整的对照分支")
    turns = defaultdict(int)
    for r in _read(path / "trajectory.jsonl"):
        episode = r["episode_id"]
        turns[episode] += 1
        if (
            r["question_id"] != info["question_id"]
            or r["change"] != info["change"]
            or episode not in expected
            or r["offset"] != expected[episode]["offset"]
            or r["turn"] != turns[episode]
            or r["parent_episode_id"] != info["parent_episode_id"]
        ):
            raise ValueError("对照分支与索引不符")
        yield r
    if turns != {e: b["recorded"] for e, b in expected.items()}:
        raise ValueError("对照分支不完整")


def _first_turn(r):
    feedback = r["feedback"]
    error = feedback.get("error") or ""
    if "IK unreachable" in error:
        return "逆解失败"
    if "carriage" in error:
        return "夹爪开度受限"
    if (
        r["executed"]
        and not error
        and "动作选择" in _capabilities(r["decision"])
        and feedback["ticks"] == len(json.loads(r["decision"]["action"]))
    ):
        return "完整执行无报错"
    return "其他或未执行"


def _rows(folders, pairs, plan):
    for folder in folders:
        manifest = json.loads((folder / "run.json").read_bytes())
        if manifest["status"] != "completed":
            raise ValueError(f"批次未完成 {folder}")
        for step in manifest["steps"]:
            kind = step["op"]
            path = (folder / step["id"]).resolve()
            if path.parent != folder or step["status"] != "completed":
                raise ValueError(f"批次步骤异常 {folder}")
            if kind == "real":
                for r in _read(path / "candidates.jsonl"):
                    yield kind, (r["source"], str(r["group"])), dict(r, split="review")
            if kind == "pilot":
                for r in _read(path / "windows.jsonl"):
                    yield kind, r["layout_id"], r
            if kind in ("compare", "collect"):
                rows = (
                    _branches(path)
                    if kind == "compare"
                    else _read(path / "online.jsonl")
                )
                for r in rows:
                    q = pairs.get(r.get("question_id"))
                    if (
                        q is None
                        or q["scene"] != r["layout_id"]
                        or (kind == "compare" and not q["comparison"])
                    ):
                        raise ValueError(f"找不到配对起点 {folder}")
                    task = q["task"]
                    record = dict(
                        plan["profiles"][task],
                        task=task,
                        split="train_candidate",
                        views=sorted(r["before"]["images"]),
                        outcome=_signals(r),
                    )
                    if kind == "collect":
                        record["capability"] = _capabilities(r["decision"])
                        if r["turn"] == 1:
                            record["first"] = _first_turn(r)
                    else:
                        record.update(capability=["动作对照"], axis=r["change"]["axis"])
                    yield (
                        "online" if kind == "collect" else kind,
                        q["layout_id"],
                        record,
                    )


def _key(row):
    return row["source"], row["field"], row["item"], row["split"], row.get("task", "")


def _values(source, r):
    fields = (
        *FIELDS,
        *{"real": ("family", "sampling"), "compare": ("axis",)}.get(source, ()),
    )
    for field in fields:
        value = r.get(field)
        if field == "views" and isinstance(value, list):
            value = " + ".join(
                sorted(v.removeprefix("observation.images.") for v in value)
            )
        for item in set(
            value if isinstance(value, list) and value else [value or "待核"]
        ):
            yield field, item


def _targets(folders, plan):
    pairs, targets = {}, {}
    for folder in folders:
        for step in json.loads((folder / "run.json").read_bytes())["steps"]:
            path = (folder / step["id"]).resolve()
            if path.parent != folder:
                raise ValueError("批次目录无效")
            if step["op"] == "pilot":
                for p in _read(path / "pairs.jsonl"):
                    if pairs.setdefault(p["question"], p) != p:
                        raise ValueError("同一道题关联了不同的布局")
            if step["op"] == "real":
                summary = json.loads((path / "summary.json").read_bytes())
                for f in summary["families"]:
                    # A quota belongs to the source plan, not each rerun.
                    key = summary["source"], f["family"]
                    if targets.setdefault(key, f["target"]) != f["target"]:
                        raise ValueError("同一来源的抽样目标冲突")
    goals = defaultdict(int)
    for (_, family), n in targets.items():
        goals["real", "family", family, "all", ""] += n
    for task, n in plan["tasks"].items():
        for source, count in (
            ("pilot", n),
            ("online", plan["online_per_task"]),
            ("compare", plan["comparison_per_task"]),
        ):
            goals[source, "task", task, "all", ""] = count
    for row in plan.get("targets", []):
        key = _key(row)
        if (
            key in goals
            or row["source"] not in UNITS
            or row["field"] not in (*FIELDS, "family", "sampling", "axis")
            or row["split"] not in ("all", "review", "train_candidate", "validation")
            or type(row["target"]) is not int
            or row["target"] <= 0
        ):
            raise ValueError("补采目标须指定唯一的来源、维度、分区和正整数")
        goals[key] = row["target"]
    return pairs, goals


def freeze(out, *, batches, version, config=DEFAULT, previous=None, experiments=None):
    """Freeze distinct parents. Task filters are applied before grouping, never to marginal counts."""
    folders = [Path(f).resolve() for f in batches]
    if len(set(folders)) != len(folders) or not folders or not version.strip():
        raise ValueError("请指定不重复的完整批次和版本")
    import yaml

    plan = yaml.safe_load(Path(config).read_bytes())
    pairs, targets = _targets(folders, plan)
    previous = json.loads(Path(previous).read_bytes()) if previous else {}
    policy = [
        2,
        plan["profiles"],
        plan["split"],
        plan.get("capabilities"),
        plan.get("protocol"),
    ]
    schema = sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
    if previous and (previous["schema"] != schema or previous["version"] == version):
        raise ValueError("分区或分布口径变化，请用新基线；版本号不得复用")
    totals, groups, counts = defaultdict(set), defaultdict(set), defaultdict(int)
    splits = {}
    receipts = Counter()
    for source, parent, r in _rows(folders, pairs, plan):
        if splits.setdefault(parent, r["split"]) != r["split"]:
            raise ValueError("同源数据不能跨分区")
        if source == "online" and "first" in r:
            receipts[r["first"]] += 1
        values = list(_values(source, r))
        for split in ("all", r["split"]):
            for task in ("", r["task"]):
                totals[source, split, task].add(parent)
                for field, item in values:
                    key = source, field, item, split, task
                    groups[key].add(parent)
                    counts[key] += 1
    if not totals:
        raise ValueError("所选批次中没有可统计的分布数据")
    old_rows = {_key(r): r for r in previous.get("table", {}).values()}
    for key in targets.keys() | old_rows.keys():
        groups.setdefault(key, set())
    for source, split, task in totals:
        if source == "online":
            for label in plan.get("capabilities", []):
                groups.setdefault((source, "capability", label, split, task), set())
    results = {}
    for ex in _read(Path(experiments)) if experiments else []:
        key = _key(ex)
        if (
            key in results
            or key not in groups
            or not groups[key]
            or ex["split"] == "sealed"
            or not all(
                isinstance(ex.get(k), str) and ex[k].strip()
                for k in ("experiment", "metric", "cohort", "unit", "protocol")
            )
            or any(type(ex.get(k)) is not int for k in ("passed", "total"))
            or not 0 <= ex["passed"] <= ex["total"]
            or ex["total"] <= 0
        ):
            raise ValueError("实验需唯一对应一个可用切片，并给出判据、评测组和有效分母")
        results[key] = ex
    table = {}
    for key, ids in sorted(groups.items()):
        source, field, item, split, task = key
        old = old_rows.get(key)
        experiment = results.get(key)
        last = old and old["experiment"]
        comparable = (
            experiment
            and last
            and experiment["experiment"] != last["experiment"]
            and all(
                experiment[k] == last.get(k)
                for k in ("metric", "unit", "cohort", "total", "protocol")
            )
        )
        base = len(totals.get((source, split, task), ()))
        pending = (
            field == "capability"
            and item
            not in ("状态描述", "动作选择", "事前预判", "事后复核", "动作对照", "待核")
            and not ids
        )
        table[json.dumps(key, ensure_ascii=False)] = {
            "source": source,
            "unit": UNITS[source],
            "field": field,
            "item": item,
            "split": split,
            "task": task,
            "count": len(ids),
            "records": counts[key],
            "base": base,
            "included": bool(totals.get((source, split, ""))),
            "pending": pending,
            "previous": old["count"]
            if old and old["base"] and base and not old.get("pending")
            else None,
            "target": targets.get(key),
            "experiment": experiment,
            "prior_result": last if comparable else None,
        }
    report = {
        "version": version,
        "previous": previous.get("version"),
        "schema": schema,
        "protocol": plan.get("protocol"),
        "first_turn": dict(receipts),
        "batches": [f.name for f in folders],
        "table": table,
    }
    out = Path(out)
    out.mkdir(parents=True)
    (out / "distribution.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
