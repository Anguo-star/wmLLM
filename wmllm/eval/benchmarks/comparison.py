"""Strictly paired simulation comparisons, clustered by source task."""

import random
import re
import uuid
from collections import defaultdict

from . import metrics, results
from .types import require


def source(row):
    if row.get("source_group"):
        return row["source_group"]
    return row["id"].rsplit("-", 1)[0] if "seed" in row else row["id"]


def bootstrap(pairs, draws=2000, seed=0):
    """Resample whole clusters, retaining the original per-episode weighting."""
    groups = defaultdict(list)
    for row in pairs:
        groups[row["source_group"]].append(row["delta"])
    clusters = [(sum(deltas), len(deltas)) for deltas in groups.values()]
    rng = random.Random(seed)
    samples = []
    for _ in range(draws):
        totals, counts = zip(*rng.choices(clusters, k=len(clusters)))
        samples.append(sum(totals) / sum(counts))
    samples.sort()
    return [samples[int(draws * 0.025)], samples[int(draws * 0.975) - 1]]


def retention(baseline, treatment, distilled):
    return None if treatment == baseline else (distilled - baseline) / (treatment - baseline)


def paired(runs):
    reference = runs[0]["summary"]
    track = reference["benchmark"] == "track-b"
    metric = reference["metric"]
    if track:
        require(
            all(
                reference.get(k)
                for k in (
                    "protocol",
                    "version",
                    "fingerprint",
                    "evaluator",
                    "budget_profile",
                )
            ),
            "缺少配对元数据",
        )
        expected = metrics.track_metric(reference["protocol"], reference.get("config"))
        require(
            metric == expected
            and reference.get("unit") == metrics.metric_unit(metric)
            and len(runs) == 2,
            "轨道 B 需要相同协议的两份结果",
        )
    else:
        require(metric == "success_rate", "仅支持仿真结果")
    indices = []
    for run in runs:
        s = run["summary"]
        require(s["status"] == "completed", "仅支持完整仿真结果")
        require(
            all(
                s.get(k) == reference.get(k)
                for k in (
                    "benchmark",
                    "protocol",
                    "config",
                    "metric",
                    "unit",
                    "budget_profile",
                    "fingerprint",
                    "version",
                    "evaluator",
                )
            ),
            "基准、协议、预算或数据版本不一致",
        )
        index = {row["id"]: row for row in run["samples"]}
        require(
            len(index) == len(run["samples"]) == s["completed"] == s["expected"] > 0,
            "样本缺失或重复",
        )
        require(not indices or index.keys() == indices[0].keys(), "配对样本不一致")
        indices.append(index)
    if len(runs) == 2 and all(r["summary"].get("execution_mode") == "rua-sim" for r in runs):
        other = runs[1]["summary"]
        if reference.get("tool_profile") != other.get("tool_profile"):
            require(reference["model"] == other["model"], "工具消融需要使用相同模型")
    if len(runs) == 3:
        require(
            reference["execution_mode"] == runs[2]["summary"]["execution_mode"] == "native"
            and runs[1]["summary"]["execution_mode"] != "native",
            "保留度需原生基线、工具教师与原生蒸馏结果",
        )
    pairs = []
    for key in sorted(indices[0]):
        rows = [index[key] for index in indices]
        require(
            len({(source(row), row.get("seed")) for row in rows}) == 1,
            "来源或种子不匹配",
        )
        if track:
            require(all(r.get("source_group") for r in rows), "来源分组缺失")
            require(all(type(r.get("eligible")) is bool for r in rows), "缺少评分资格")
            require(rows[0]["eligible"] == rows[1]["eligible"], "评分资格不一致")
            if not rows[0]["eligible"]:
                continue
            require(all(type(r.get("valid")) is bool for r in rows), "缺少预测有效性")
        if metric == "pos_l2_mm":
            require(
                all(metrics.valid_prediction(r, metric) for r in rows),
                "连续指标存在无效预测",
            )
            values = [row["value"] for row in rows]
        else:
            if track:
                require(
                    all(not r["valid"] or type(r.get("correct")) is bool for r in rows),
                    "无效命中标记",
                )
            values = [int(row.get("valid", True) and row["correct"]) for row in rows]
        pairs.append(
            {
                "id": key,
                "source_group": source(rows[0]),
                "values": values,
                "delta": values[1] - values[0],
            }
        )
    require(pairs, "没有可评分样本")
    if track:
        for index in indices:
            require(
                any(metrics.valid_prediction(r, metric) for r in index.values()),
                "无有效样本",
            )
    scores = [sum(row["values"][i] for row in pairs) / len(pairs) for i in range(len(indices))]
    return pairs, {
        "n": len(pairs),
        "groups": len({p["source_group"] for p in pairs}),
        "scores": scores,
        ("delta_" + metric if track else "delta_sr"): scores[1] - scores[0],
        "ci95": bootstrap(pairs),
        "retention": retention(*scores) if len(scores) == 3 else None,
    }


def compare(baseline, treatment, distilled=None):
    ids = [baseline, treatment] + ([distilled] if distilled is not None else [])
    require(
        all(isinstance(i, str) for i in ids) and len(set(ids)) == len(ids),
        "需要不同的运行 ID",
    )
    runs = [results.detail(i) for i in ids]
    pairs, summary = paired(runs)
    key = uuid.uuid4().hex
    directory = results.root() / "_comparisons" / key
    directory.mkdir(parents=True)
    summary.update(comparison_id=key, runs=[r["summary"] for r in runs])
    results.atomic(directory / "pairs.jsonl", pairs, lines=True)
    results.atomic(directory / "summary.json", summary)
    return summary


def load(key):
    require(isinstance(key, str) and re.fullmatch("[0-9a-f]{32}", key), "比较 ID 无效")
    directory = results.root() / "_comparisons" / key
    require(
        not directory.is_symlink() and (directory / "summary.json").is_file(),
        "找不到比较",
    )
    return results.read(directory / "summary.json")
