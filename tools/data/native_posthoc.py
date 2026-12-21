"""Choose retrospective questions by ID. Never attach reviewer evidence to the prompt."""

import json
from hashlib import sha256
from pathlib import Path


def validate(questions, selection=None, percent=None, seed=None, skip_answers=()):
    if selection is None and percent is None and seed is None and not skip_answers:
        return
    if not questions or Path(questions).name != "posthoc.jsonl":
        raise ValueError("仅事后标注可使用筛选选项")
    if selection == "sample":
        if type(percent) is not int or not 1 <= percent <= 100:
            raise ValueError("抽样比例须为 1 到 100 的整数")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("抽样种子须为非负整数")
    elif (
        selection not in (None, "all", "flagged")
        or percent is not None
        or seed is not None
    ):
        raise ValueError("请检查事后标注范围，只有 sample 可指定比例和种子")


def _rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _groups(path, ids):
    # One question may appear in several rows. Give explicit review flags priority.
    buckets = {}
    rank = {"nonmotion": 0, "covered": 1, "review": 2}
    evidence = path.with_name("evidence.jsonl")
    if not evidence.is_file():
        raise ValueError(
            "这批题没有筛选证据。请用原始记录重新执行 prepare，或选择抽样、全量"
        )
    for row in _rows(evidence):
        key, status = row["input_id"], row["status"]
        if status not in rank:
            raise ValueError("无法识别事后证据状态")
        group = (rank[status], row["source"], status)
        buckets[key] = max(group, buckets.get(key, group))
    if buckets.keys() != ids:
        raise ValueError("事后题目与证据编号不一致，请重新执行 prepare")
    return buckets


def _sample(path, ids, count, seed):
    """Proportional allocation by source and evidence, largest remainders first."""

    def order(key):
        return sha256(f"{seed}:{key}".encode()).digest()

    if not ids or not path.with_name("evidence.jsonl").is_file():
        return sorted(ids, key=order)[:count], "uniform"
    groups = {}
    for key, (_, source, status) in _groups(path, ids.keys()).items():
        groups.setdefault((source, status), []).append(key)
    quotas = {k: divmod(len(group) * count, len(ids)) for k, group in groups.items()}
    extra = count - sum(n for n, _ in quotas.values())
    ranked = sorted(groups, key=lambda k: (-quotas[k][1], order(k)))
    chosen = []
    for i, k in enumerate(ranked):
        size = quotas[k][0] + (i < extra)
        chosen.extend(sorted(groups[k], key=order)[:size])
    return sorted(chosen, key=order), "stratified"


def choose(
    path, *, selection=None, percent=None, seed=None, skip_answers=(), limit=None
):
    """Plan without decoding images or contacting a provider. Sampling is independent of file order."""
    validate(path, selection, percent, seed, skip_answers)
    ids = dict.fromkeys(row["input_id"] for row in _rows(path))
    selected = list(ids)
    summary = {"selection": selection or "all", "total": len(ids)}
    if selection == "flagged":
        groups = _groups(path, ids.keys())
        selected = [key for key in ids if groups[key][2] == "review"]
    elif selection == "sample":
        seed = seed or 0
        summary.update(percent=percent, seed=seed)
        count = (percent * len(ids) + 99) // 100
        selected, summary["sampling"] = _sample(path, ids, count, seed)
    # Draw before excluding answers so retries never expand a fixed sample.
    from tools.data.collect_native import public

    answered = set()
    for answer_file in skip_answers:
        for row in _rows(answer_file):
            public(row.get("author"))
            public(row.get("answer"))
            answered.add(row["input_id"])
    remaining = [key for key in selected if key not in answered]
    chosen = remaining[:limit]
    summary.update(
        matched=len(selected),
        answered=len(selected) - len(remaining),
        selected=len(chosen),
    )
    return set(chosen), summary


def preview(step, output=None):
    """Count unique candidates, optionally saving pointers to all original records."""
    try:
        path = Path(step["questions"])
        ids, summary = choose(
            path,
            selection=step.get("selection"),
            percent=step.get("percent"),
            seed=step.get("seed"),
            skip_answers=step.get("skip_answers", ()),
            limit=step.get("limit"),
        )
        if output is not None:
            # A repeated question can belong to more than one trajectory.
            review = path.with_name("review.jsonl")
            ref = {"questions": str(path.resolve())}
            if review.is_file():
                ref["review"] = str(review.resolve())
            with output.open("x", encoding="utf-8") as stream:
                for key in sorted(ids):
                    stream.write(
                        json.dumps(dict(input_id=key, **ref), ensure_ascii=False) + "\n"
                    )
        return summary
    except (KeyError, OSError, TypeError) as exc:
        raise ValueError("历史题目或答案不完整，请检查批次") from exc
