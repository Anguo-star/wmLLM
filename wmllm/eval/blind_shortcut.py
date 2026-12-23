"""Image-free audit of PREDICT inputs. Only supervised folds see outcomes.

Predictions are binary (progress/success vs failure). Preserve the original
outcomes for auditing. The order control sees only the stream position.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from wmllm._yaml import UniqueKeyLoader

DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "configs/data/cot/blind_gate.yaml"
LIMITS = {"max_blind_accuracy", "max_balanced_accuracy", "max_gain_over_majority", "max_single_outcome_share"}
FUTURE = re.compile(
    r"failure_code|failure_reason|after_state|state_after|images_after|after_images|stage_goal_met|"
    r"continuation_success|recovery_result|recovery_success|outcome_category|physical_facts|"
    r"intent_achieved|termination_reason|task_success|ground_truth|executed_steps|end_state_hash|"
    r"recovery_from_hash|privileged|branch_type|intervention_type|fork_group_id|group_key|"
    r"branch_id|parent_episode_id|source_ref|verification_level|simulator_success|executed_action|"
    r'\b(?:feedback|transition|result|outcome|success|after|label|answer)\b["\s]*[:=]',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GateSample:
    group_key: str
    fork_group_id: str
    scenario: str
    intervention_type: str
    public_task_text: str
    public_action: Any
    ground_truth: Any
    source_ref: str
    aliases: tuple[str, ...] = ()
    stage: str = "unknown"
    failure_code: str | None = None
    outcome: str | None = None


def load_gate_policy(path=None):
    policy = yaml.load(Path(path or DEFAULT_POLICY).read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
    if (
        not isinstance(policy, dict)
        or policy.get("policy_version") != "blind_gate_v1"
        or type(policy.get("min_independent_parents")) is not int
        or policy["min_independent_parents"] < 1
    ):
        raise ValueError("Invalid blind gate policy")
    for level in ("warn", "fail"):
        values = policy.get(level)
        if (
            not isinstance(values, dict)
            or values.keys() != LIMITS
            or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in values.values())
        ):
            raise ValueError(f"Invalid blind gate {level} limits")
    if any(policy["warn"][k] > policy["fail"][k] for k in LIMITS):
        raise ValueError("Inverted blind gate limits")
    return policy


def _encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_encode(value).encode()).hexdigest()


def _object(text, default=None):
    if isinstance(text, dict):
        return text
    text = re.sub(r"^(?:<image>\s*)+", "", str(text).strip())
    text = text.split("</think>", 1)[-1].strip()
    if text.startswith("```") and len(text.splitlines()) >= 3:
        text = "\n".join(text.splitlines()[1:-1])
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return default
    return value if isinstance(value, dict) else default


def _strip_skill_coords(skill):
    if not isinstance(skill, dict):
        return skill
    return {
        k: _strip_skill_coords(v) if k in ("left", "right") else v
        for k, v in skill.items()
        if k not in ("pos_cm", "delta_cm")
    }


def extract_predict_template_key(user_content: str | dict) -> str | None:
    if isinstance(user_content, dict):
        q = user_content
    else:
        text = user_content
        while text.startswith("<image>"):
            text = text.removeprefix("<image>").lstrip("\n")
        try:
            q = json.loads(text)
        except (ValueError, RecursionError):
            return None
        if not isinstance(q, dict):
            return None
    if not isinstance(q.get("candidate_skills"), list):
        return None
    stripped = [_strip_skill_coords(c) for c in q["candidate_skills"]]
    return json.dumps({"task": q.get("task"), "skills": stripped}, sort_keys=True, ensure_ascii=False)


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def build_template_lookup(train_jsonl: Path) -> dict[str, str]:
    """Legacy state-predict control returns a verbatim exemplar per winning label."""
    buckets = defaultdict(Counter)
    replies = {}
    for row in _rows(Path(train_jsonl)):
        if (row.get("task_type") or row.get("sample_type")) not in {"predict", "counterfactual_predict"}:
            continue
        msgs = row.get("messages") or []
        if len(msgs) < 3:
            continue
        key = extract_predict_template_key(str(msgs[1]["content"]))
        raw = str(msgs[-1]["content"])
        gt = _object(raw)
        if key is None or gt is None:
            continue
        label = f"{gt.get('outcome_category')}|{gt.get('failure_code')}"
        buckets[key][label] += 1
        replies.setdefault((key, label), raw)
    return {k: replies[k, counts.most_common(1)[0][0]] for k, counts in buckets.items()}


def _label(value):
    if isinstance(value, dict):
        for key in ("task_success", "stage_goal_met", "success", "outcome_category", "intent_achieved"):
            if key in value:
                return _label(value[key])
    if type(value) is bool:
        return value
    text = str(value).lower()
    if text in ("progressed", "success", "succeeded", "true", "1", "成功"):
        return True
    if text in (
        "failure",
        "failed",
        "fail",
        "false",
        "0",
        "失败",
        "no_visible_change",
        "missed_grasp",
        "slipped_or_dropped",
        "collision_or_knocked",
        "misaligned",
        "wrong_target",
        "out_of_bounds",
    ):
        return False
    return None


def _aliases(row):
    keys = set(row.get("aliases") or [])
    for alias in tuple(keys):
        if alias.startswith(("scene:", "online:")):
            keys.add("parent:" + alias.partition(":")[2])
    for prefix, fields in (
        ("parent", ("episode_id", "parent_episode_id", "parent_id", "scene_id", "source_scene_id")),
        ("layout", ("layout_id", "source_layout_id", "layout_key")),
        ("fineart", ("episode_index", "source_episode_index")),
        ("group", ("group_key",)),
        ("fork", ("fork_group_id",)),
    ):
        for field in fields:
            if row.get(field) not in (None, ""):
                keys.add(f"{prefix}:{row[field]}")
    objects = (row.get("before_state") or {}).get("objects")
    if objects and all("name" in obj and isinstance(obj.get("pos_cm"), list) for obj in objects):
        layout = sorted((obj["name"], *obj["pos_cm"]) for obj in objects)
        keys.add("trossen:" + _digest([row.get("scenario_name"), layout]))
    return keys


def _sample(row, ref):
    messages = row.get("messages") or []
    kind = str(row.get("task_type") or row.get("sample_type") or "").lower()
    if kind and kind not in ("predict", "counterfactual_predict"):
        return None
    query = next((_object(m["content"], {}) for m in messages if m["role"] == "user"), row)
    command = query.get("command")
    execution = row.get("ee_delta_execution") or {}
    action = next(
        (
            query[k]
            for k in ("public_action", "candidate_skills", "candidate_action")
            if query.get(k) is not None
        ),
        None,
    )
    if action is None:
        action = command if isinstance(command, dict) and "steps" in command else query.get("action_payload")
    if action is None and execution:
        action = {"steps": (execution.get("requested_action") or {}).get("steps")}
    if action is None and not kind and row.get("schema_version") != "world_state_v1":
        return None
    # Native answers are free prose. Join simulator receipts, never score a teacher's guess.
    native = command is not None or (
        execution and not messages and not query.get("candidate_skills") and not query.get("action_payload")
    )
    answer = next((_object(m["content"]) for m in messages if m["role"] == "assistant"), {})
    target = row.get("transition") or answer or row
    if native:
        target = execution or (row if "task_success" in row else row.get("transition") or row)
    gt = row.get("ground_truth", _label(target))
    if action is None or (isinstance(action, dict) and "steps" in action and action["steps"] is None):
        gt = None
    keys = _aliases(row)
    if not keys:
        keys.add("unidentified")  # Never treat a line number as an independent episode.
    fork = row.get("fork_group_id") or next((a[5:] for a in sorted(keys) if a.startswith("fork:")), "")
    return GateSample(
        min(keys),
        str(fork),
        str(row.get("scenario_name") or row.get("scenario") or "unknown"),
        str(
            row.get("intervention_type")
            or (row.get("perturbation") or {}).get("category")
            or row.get("branch_type")
            or "unknown"
        ),
        str(query.get("public_task_text", query.get("task", ""))),
        action,
        gt,
        ref,
        tuple(sorted(keys)),
        str(row.get("stage_id") or target.get("stage_id") or "unknown"),
        target.get("failure_code"),
        target.get("outcome_category"),
    )


def _group(samples):
    """Union all provenance links before splitting. A late twin may bridge two parents."""
    parents = {}

    def find(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for s in samples:
        keys = list(s.aliases)
        if s.fork_group_id:
            keys.append("fork:" + s.fork_group_id)
        for key in keys:
            left, right = find(s.group_key), find(key)
            parents[max(left, right)] = min(left, right)
    return [replace(s, group_key=find(s.group_key)) for s in samples]


def _source(source):
    if not isinstance(source, (str, Path)):
        yield from source
        return
    path = Path(source)
    if path.is_dir():
        path = next(
            (
                path / f
                for f in ("world_state_records.jsonl", "predict.jsonl", "sft_chat.jsonl")
                if (path / f).is_file()
            ),
            path / "predict.jsonl",
        )
    receipts = defaultdict(list)
    sidecar = path.with_name("review.jsonl")
    if path.name in ("predict.jsonl", "sft_chat.jsonl") and sidecar.exists():
        for record in _rows(sidecar):
            key = record.get("inputs", {}).get("predict")
            if key:
                receipts[key].append(record)
    for row in _rows(path):
        key = row.get("input_id")
        if receipts and not key and row.get("messages"):
            key = _digest({"messages": row["messages"][:-1], "images": row.get("images", [])})
        if key in receipts:
            for record in receipts[key]:
                yield {**record, **row}
        else:
            yield row


def _load(source):
    samples = []
    digest = hashlib.sha256()
    for i, row in enumerate(_source(source)):
        if (
            isinstance(row, dict)
            and row.get("source") == "sim"
            and row.get("row_sha256")
            and ("messages" in row or "command" in row)
        ):
            # Review paths, reviewer identities and opinions are not gate inputs.
            row = {
                k: row[k]
                for k in (
                    "aliases",
                    "parent_episode_id",
                    "layout_id",
                    "stage_id",
                    "intervention_type",
                    "fork_group_id",
                    "scene_id",
                    "scenario_name",
                    "branch_type",
                    "row_sha256",
                    "task_success",
                    "input_id",
                    "messages",
                    "images",
                    "task",
                    "command",
                    "task_type",
                )
                if k in row
            }
        sample = row if isinstance(row, GateSample) else _sample(row, str(i))
        digest.update((_encode(vars(row) if isinstance(row, GateSample) else row) + "\n").encode())
        if sample:
            samples.append(sample)
    return samples, digest.hexdigest()


def load_gate_samples(source) -> list[GateSample]:
    """Read JSONL (including Native receipts) or in-memory rows and join shared provenance."""
    return _group(_load(source)[0])


def extract_public_features(sample: GateSample):
    """The sole prediction interface for action, template and text controls."""
    return sample.public_task_text, sample.public_action


def _template(features):
    task, action = features
    if isinstance(action, list):
        return extract_predict_template_key({"task": task, "candidate_skills": action})
    return _encode([task, action])


def _rule(features):
    task, action = features
    steps = action.get("steps", [action]) if isinstance(action, dict) else action
    text = _encode(action).lower()
    grip = [float(v) for v in re.findall(r"grip\s+([+-]?\d+(?:\.\d+)?)", text)]
    opened = any(x > 0 for x in grip) or re.search(r"open(?!ing)|张开|开爪", text)
    if opened and re.search(r"lift|raise|抬|提起|move z \+?[1-9]", task.lower() + text):
        return "open_lift"
    if re.search(r"release|松开|释放|放下", task.lower() + text) and (
        not opened or (grip and grip[-1] < 0) or re.search(r"close|闭合|夹紧", text)
    ):
        return "closed_release"
    moves = re.findall(r"move [xyz] ([+-]?\d+(?:\.\d+)?)", text)
    if not steps or ("wait" in text and not moves and not grip and "rotate" not in text):
        return "zero_motion"
    if (moves and all(float(v) == 0 for v in moves)) or re.search(
        r'"delta_cm":\[0(?:\.0+)?,0(?:\.0+)?,0(?:\.0+)?\]', text
    ):
        return "zero_motion"
    return f"steps:{len(steps) if isinstance(steps, list) else 1}"


def _majority(labels):
    return sum(labels) * 2 > len(labels)


def _lookup(train, labels, test, key):
    buckets = defaultdict(list)
    for features, label in zip(train, labels):
        buckets[key(features)].append(label)
    default = _majority(labels)
    predictions = {k: _majority(v) for k, v in buckets.items()}
    return [predictions.get(key(x), default) for x in test]


def evaluate_rules(train, labels, test):
    # Calibrate explicit predicates on training folds only. No scenario or intervention IDs.
    return _lookup(train, labels, test, _rule)


def _tokens(features):
    text = _encode(features).lower()
    return Counter(re.findall(r"\w+|[+-]\d+", text) + [text[i : i + 3] for i in range(len(text) - 2)])


def evaluate_text_baseline(train, labels, test):
    """Multinomial Naive Bayes with Laplace smoothing and train-only vocabulary."""
    counts = {False: Counter(), True: Counter()}
    for x, y in zip(train, labels):
        counts[y].update(_tokens(x))
    vocab = counts[False].keys() | counts[True].keys()
    priors = {y: math.log(labels.count(y) + 1) for y in counts}
    weights = {}
    for y, c in counts.items():
        total = sum(c.values()) + len(vocab)
        weights[y] = {k: math.log((c[k] + 1) / total) for k in vocab}
    result = []
    for x in test:
        tokens = _tokens(x)
        scores = [priors[y] + sum(n * weights[y].get(k, 0) for k, n in tokens.items()) for y in counts]
        result.append(scores[1] > scores[0])
    return result


def evaluate_order_baseline(train_indices, labels, test_indices):
    """Fit short periodic serialization shortcuts (including the legacy mod-4 control)."""

    def predict(period):
        return _lookup(train_indices, labels, train_indices, lambda i: i % period)

    period = max(range(1, 6), key=lambda p: sum(a == b for a, b in zip(predict(p), labels)))
    return _lookup(train_indices, labels, test_indices, lambda i: i % period)


def summarize_distribution(samples):
    groups = defaultdict(set)
    outcomes = Counter()
    for s in samples:
        label = _label(s.ground_truth)
        outcomes[s.outcome or {True: "success", False: "failure", None: "unknown"}[label]] += 1
        if label is not None:
            groups[s.fork_group_id or s.group_key].add(label)
    return {
        "by_scenario": dict(Counter(s.scenario for s in samples)),
        "by_intervention": dict(Counter(s.intervention_type for s in samples)),
        "by_outcome": dict(outcomes),
        "by_failure_code": dict(Counter(s.failure_code or "none" for s in samples)),
        "by_stage": dict(Counter(s.stage for s in samples)),
        "group_outcomes": {
            "all_success": sum(v == {True} for v in groups.values()),
            "all_failure": sum(v == {False} for v in groups.values()),
            "mixed": sum(len(v) == 2 for v in groups.values()),
        },
    }


def _mean(values):
    return sum(values) / len(values) if values else None


def _scores(samples, predictions, majority_hits):
    labels = [_label(s.ground_truth) for s in samples]
    hits = [y == p for y, p in zip(labels, predictions)]
    parents, subgroups = defaultdict(list), defaultdict(list)
    pairs = defaultdict(lambda: defaultdict(list))
    for s, y, hit in zip(samples, labels, hits):
        parents[s.group_key].append(hit)
        subgroups[(s.scenario, s.intervention_type)].append(hit)
        pairs[s.fork_group_id or s.group_key][y].append(hit)
    tp = Counter(y for y, hit in zip(labels, hits) if hit)
    actual, predicted = Counter(labels), Counter(predictions)
    worst = min(subgroups, key=lambda k: _mean(subgroups[k]), default=None)
    acc = _mean(hits)
    return {
        "accuracy": acc,
        "balanced_accuracy": _mean([tp[y] / n for y, n in actual.items()]),
        "macro_f1": _mean([2 * tp[y] / (actual[y] + predicted[y]) for y in actual.keys() | predicted.keys()]),
        # Subtract counts first so an exact threshold (e.g. 0.80 - 0.60) stays inclusive.
        "gain_over_majority": (sum(hits) - majority_hits) / len(hits) if hits else None,
        "pair_contrast_accuracy": _mean(
            [_mean(g[True]) * _mean(g[False]) for g in pairs.values() if len(g) == 2]
        ),
        "parent_weighted_accuracy": _mean([_mean(group) for group in parents.values()]),
        "worst_subgroup": {
            "scenario": worst[0],
            "intervention": worst[1],
            "accuracy": _mean(subgroups[worst]),
            "count": len(subgroups[worst]),
        }
        if worst
        else None,
    }


def _baselines(samples, reference):
    groups = sorted({s.group_key for s in samples}, key=_digest)
    folds = 1 if reference is not None else min(5, len(groups))
    assignments = {k: i % folds for i, k in enumerate(groups)}
    results = {name: {} for name in ("majority", "action_rule", "template", "text_only", "order")}
    for fold in range(folds):
        test = [i for i, s in enumerate(samples) if assignments[s.group_key] == fold]
        if reference is None:
            train = [(i, s) for i, s in enumerate(samples) if assignments[s.group_key] != fold]
        else:
            train = list(enumerate(reference))
        if not train or not test:
            continue
        x = [extract_public_features(s) for _, s in train]
        y = [_label(s.ground_truth) for _, s in train]
        z = [extract_public_features(samples[i]) for i in test]
        predictions = {
            "majority": [_majority(y)] * len(z),
            "action_rule": evaluate_rules(x, y, z),
            "template": _lookup(x, y, z, _template),
            "text_only": evaluate_text_baseline(x, y, z),
            "order": evaluate_order_baseline([i for i, _ in train], y, test),
        }
        for name, values in predictions.items():
            results[name].update(zip(test, values))
    majority_hits = sum(_label(samples[i].ground_truth) == y for i, y in results["majority"].items())
    return {
        k: _scores([samples[i] for i in values], values.values(), majority_hits)
        for k, values in results.items()
    }


def decide_gate(report, policy):
    blocked, warnings = report["blocking_reasons"], report["warnings"]
    if blocked:
        return "fail"
    if not report["sample_count"]:
        return "not_applicable"
    if (
        report["independent_parent_count"] < policy["min_independent_parents"]
        or report["baselines"]["majority"]["accuracy"] is None
    ):
        return "insufficient_data"
    metrics = {"max_single_outcome_share": report["distribution"]["single_outcome_share"]}
    for key, field in (
        ("max_blind_accuracy", "accuracy"),
        ("max_balanced_accuracy", "balanced_accuracy"),
        ("max_gain_over_majority", "gain_over_majority"),
    ):
        metrics[key] = max(v[field] for v in report["baselines"].values())
    for key, value in metrics.items():
        if value > policy["fail"][key]:
            blocked.append(key)
        elif value > policy["warn"][key]:
            warnings.append(key)
    return "fail" if blocked else "warn" if warnings else "pass"


class BlindShortcutGate:
    def __init__(self, policy=None):
        self.policy = policy if isinstance(policy, dict) else load_gate_policy(policy)

    def evaluate(self, dataset, reference=None):
        """Return a fresh report. Never trust an old report next to a changed source."""
        samples, digest = _load(dataset)
        train, ref_digest = _load(reference) if reference is not None else ([], None)
        grouped = _group(samples + train)
        samples, train = grouped[: len(samples)], grouped[len(samples) :]
        blocked = []
        if {s.group_key for s in train} & {s.group_key for s in samples}:
            blocked.append("train_eval_group_overlap")
        if any(FUTURE.search(_encode(extract_public_features(s))) for s in grouped):
            blocked.append("future_field_leakage")
        known = [s for s in samples if _label(s.ground_truth) is not None]
        labeled_train = [s for s in train if _label(s.ground_truth) is not None]
        missing = len(grouped) - len(known) - len(labeled_train)
        distribution = summarize_distribution(samples)
        labels = Counter(_label(s.ground_truth) for s in known)
        distribution["single_outcome_share"] = max(labels.values(), default=0) / max(1, len(known))
        report = {
            "policy_version": self.policy["policy_version"],
            "input_digest": digest,
            "reference_digest": ref_digest,
            "sample_count": len(samples),
            "independent_parent_count": len({s.group_key for s in known}),
            "label_coverage": {
                "known": len(known),
                "unknown": len(samples) - len(known),
                "reference_unknown": len(train) - len(labeled_train),
            },
            "distribution": distribution,
            "baselines": _baselines(
                [] if blocked else known, labeled_train if reference is not None else None
            ),
            "warnings": ["unknown_ground_truth"] if missing else [],
            "blocking_reasons": blocked,
        }
        report["status"] = decide_gate(report, self.policy)
        return report

    def check(
        self, dataset, out_dir, *, reference=None, selected=None, validation=None, formal_release=False
    ):
        report = self.evaluate(dataset, reference)
        for name, subset, train in (("selected", selected, reference), ("validation", validation, dataset)):
            if subset is None:
                continue
            release = self.evaluate(subset, train)
            report[name] = release
            report.setdefault("input_status", report["status"])
            priority = ["not_applicable", "pass", "warn", "insufficient_data", "fail"]
            report["status"] = max((report["status"], release["status"]), key=priority.index)
            for field in ("blocking_reasons", "warnings"):
                report[field].extend(name + ":" + reason for reason in release[field])
        if formal_release:
            if report["status"] == "insufficient_data":
                report["blocking_reasons"].append("insufficient_data")
            if any(w.endswith("unknown_ground_truth") for w in report["warnings"]):
                report["blocking_reasons"].append("unknown_ground_truth")
                report["status"] = "fail"
        root = Path(out_dir)
        root.mkdir(exist_ok=True, parents=True)
        (root / "blind_gate.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if formal_release and report["blocking_reasons"]:
            raise ValueError("blind_gate: " + ", ".join(report["blocking_reasons"]))
        return report


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--train-reference", type=Path)
    parser.add_argument("--policy-file", type=Path)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    out = args.out_dir or (args.dataset if args.dataset.is_dir() else args.dataset.parent)
    report = BlindShortcutGate(args.policy_file).check(args.dataset, out, reference=args.train_reference)
    print(json.dumps(report, ensure_ascii=False))
    return int(report["status"] in ("fail", "insufficient_data"))
