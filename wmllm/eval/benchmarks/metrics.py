"""Per-benchmark scoring shared with the training evaluator."""

import ast
import math
import re
from collections import defaultdict
from statistics import mean


def cv_bench_scores(samples):
    """CV-Bench weights COCO and ADE20K equally in its 2D score."""
    sources = defaultdict(list)
    for sample in samples:
        score = sample["cv_bench_acc"]
        sources[score["source"]].append(score["is_correct"])
    if set(sources) != {"ADE20K", "COCO", "Omni3D"}:
        raise ValueError(f"Incomplete CV-Bench sources: {sorted(sources)}")
    return {
        "cv_bench_2d": (
            mean([mean(sources["ADE20K"]), mean(sources["COCO"])]),
            len(sources["ADE20K"]) + len(sources["COCO"]),
        ),
        "cv_bench_3d": (mean(sources["Omni3D"]), len(sources["Omni3D"])),
    }


def cv_bench_overall(scores):
    return mean([scores["cv_bench_2d"], scores["cv_bench_3d"]])


TRACK_B = {
    "next_state": "pos_l2_mm",
    "counterfactual": "pair_accuracy",
    "language_idm": "reach_rate",
    "offline1": "action_match_rate_1",
    "offline3": "action_match_rate_3",
    "closed_loop": "takeover_success_rate",
}


def track_metric(protocol, config):
    from .types import require

    key = config if protocol == "postgrasp" else protocol
    require(key in TRACK_B, "未知轨道 B 指标")
    return TRACK_B[key]


def metric_unit(metric):
    return "mm" if metric == "pos_l2_mm" else "fraction"


def valid_prediction(row, metric):
    if not row.get("eligible", True) or not row.get("valid", True):
        return False
    if metric == "pos_l2_mm":
        value = row.get("value")
        return type(value) in (int, float) and math.isfinite(value) and value >= 0
    return row.get("correct") in (True, False)


def aggregate(benchmark, rows, kind, protocol=None, config=None):
    if benchmark == "track-b":
        metric = track_metric(protocol, config)
        eligible = [r for r in rows if r["eligible"]]
        valid = [r for r in eligible if valid_prediction(r, metric)]
        if not valid:
            return metric, None, {}
        if metric == "pos_l2_mm":
            return metric, mean(r["value"] for r in valid), {}
        return metric, sum(r["correct"] for r in valid) / len(eligible), {}
    metric = "accuracy" if kind == "vqa" else "success_rate"
    if not rows:
        return metric, None, {}
    if benchmark == "cv-bench":
        sources = {row["source"] for row in rows}
        if sources == {"ADE20K", "COCO", "Omni3D"}:
            scores = cv_bench_scores(
                {"cv_bench_acc": {"source": r["source"], "is_correct": r["correct"]}} for r in rows
            )
            parts = {k: v[0] for k, v in scores.items()}
            return "cv_bench_weighted", cv_bench_overall(parts), parts
        if sources == {"ADE20K", "COCO"}:
            return (
                "cv_bench_2d",
                mean(mean(r["correct"] for r in rows if r["source"] == s) for s in sources),
                {},
            )
        metric = "subset_accuracy"
    return metric, mean(r["correct"] for r in rows), {}


def parse_choice(text, options=()):
    """No random fallback for a malformed or missing answer."""
    choices = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(options) or 6]
    for pattern in (r"\(([A-Z])\)", r"\b([A-Z])\b"):
        letters = [x for x in re.findall(pattern, text) if x in choices]
        if letters:
            return letters[-1]
    stripped = text.strip(" .()\n").upper()
    if len(stripped) == 1 and stripped in choices:
        return stripped
    for label, option in zip(choices, options):
        if str(option).strip().casefold() == text.strip().casefold():
            return label
    return None


def _normalize(answer):
    text = str(answer).strip().lower()
    try:
        return round(float(text.replace(",", "")), 2)
    except ValueError:
        return text


def parse_open(text):
    tail = re.split(
        r"(?:final answer|answer|therefore|thus|hence|=)\s*(?:is|:)?\s*",
        text.strip(),
        flags=re.IGNORECASE,
    )[-1]
    tail = re.split(r"\n|(?<=\.)\s+(?=[A-Z])", tail.strip())[-1]
    numbers = re.findall(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", tail)
    return [_normalize(x) for x in [tail, *numbers] if x]


def mmmu_match(answer, parsed, question_type):
    if isinstance(answer, str) and answer.startswith("["):
        try:
            answer = ast.literal_eval(answer)
        except (ValueError, SyntaxError):
            pass
    answers = answer if isinstance(answer, list) else [answer]
    if question_type == "multiple-choice":
        return parsed in answers
    for target in map(_normalize, answers):
        for value in parsed:
            if isinstance(target, str) and isinstance(value, str):
                if target and (target in value if len(target) > 1 else target in value.split()):
                    return True
            elif target == value:
                return True
    return False


def score_mmmu(prediction, target, question_type, options=()):
    parsed = (
        parse_choice(prediction, options)
        if question_type == "multiple-choice"
        else parse_open(prediction)
    )
    return mmmu_match(target, parsed, question_type)
