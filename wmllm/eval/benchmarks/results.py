"""One writer per run. Publish snapshots only after the entire file is encoded."""

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from . import metrics, registry
from .availability import runtime
from .registry import INDEX
from .types import BenchmarkError, RunResult, require, wire


@contextmanager
def _atomic_writer(path):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, delete=False, mode="w", encoding="utf8"
        ) as stream:
            temp = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def atomic(path, value, *, lines=False):
    with _atomic_writer(path) as stream:
        for item in value if lines else [value]:
            json.dump(wire(item), stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")


def atomic_text(path, text):
    with _atomic_writer(path) as stream:
        stream.write(text)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def records(path):
    """A torn last write is invisible. Corruption in committed lines is fatal."""
    rows = []
    with path.open("rb") as src:
        for line in src:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    if line.endswith(b"\n"):
                        raise
    return rows


def append(path, value):
    encoded = json.dumps(wire(value), ensure_ascii=False, allow_nan=False).encode() + b"\n"
    with path.open("a+b") as out:
        # Normal appends inspect just the last byte. Repair interrupted writes
        # once on the next append, preserving old JSONL lacking a final newline.
        end = out.tell()
        if end:
            out.seek(end - 1)
            if out.read(1) != b"\n":
                start = end
                while start:
                    prev = max(0, start - 8192)
                    out.seek(prev)
                    pos = out.read(start - prev).rfind(b"\n")
                    if pos >= 0:
                        start = prev + pos + 1
                        break
                    start = prev
                out.seek(start)
                try:
                    json.loads(out.read())
                except ValueError:
                    out.truncate(start)
                else:
                    out.write(b"\n")
        out.write(encoded)


class RunFiles:
    def __init__(self, directory):
        self.path = Path(directory)
        self.upstream = self.path / "upstream"

    @property
    def samples(self):
        file = self.path / "samples.jsonl"
        return records(file) if file.exists() else []

    def start(self, request, plan, check):
        self.upstream.mkdir(parents=True)
        if identity := os.getenv("WM_BENCHMARK_CHECKPOINT_IDENTITY"):
            check = {**wire(check), "checkpoint_identity": identity}
        for name, value in (
            ("request", request),
            ("plan", plan),
            ("environment", check),
        ):
            atomic(self.path / (name + ".json"), value)
        for name in ("events", "samples"):
            atomic(self.path / (name + ".jsonl"), [], lines=True)

    def raw(self, name, data):
        atomic(self.upstream / (name + ".json"), data)

    def environment(self, **values):
        path = self.path / "environment.json"
        atomic(path, {**read(path), **values})

    def sample(self, sample):
        append(self.path / "samples.jsonl", sample)

    def update(self, state):
        path = self.path / "events.jsonl"
        event = {**state, "time": time.time()}
        append(path, event)
        atomic(self.path / "status.json", state)

    def validate_samples(self, plan):
        rows = self.samples
        ids = {r["id"] for r in rows}
        if (
            len(rows) != plan.expected
            or len(ids) != len(rows)
            or (plan.kind == "vqa" or plan.request.benchmark == "track-b")
            and ids != set(plan.selection)
        ):
            raise BenchmarkError("运行样本不完整", "INCOMPLETE", 500)
        return rows

    def publish_merged(self, original, plan, check, shards, *, before_finish):
        """Consume verified shards in plan order. Reduce metrics exactly once."""
        self.start(original, plan, check)
        req = plan.request
        state = {
            "job_id": self.path.name,
            "operation": "run",
            "benchmark": req.benchmark,
            "protocol": req.protocol,
            "config": req.config,
            "manifest": req.manifest,
            "execution_mode": req.execution_mode,
            "tool_profile": req.tool_profile,
            "budget_profile": req.budget_profile,
            "status": "running",
        }
        self.update(state)
        ordered = []
        environment = {}
        with (self.path / "samples.jsonl").open("wb") as samples:
            for shard in shards:
                ordered.append(shard)
                with (shard / "samples.jsonl").open("rb") as source:
                    shutil.copyfileobj(source, samples)
                for key, value in read(shard / "environment.json").items():
                    require(environment.setdefault(key, value) == value, f"分片环境不一致: {key}")
                self._merge_upstream(shard / "upstream", req.save_logs)
        self.environment(**environment)
        reduce_shards = getattr(registry.adapter(req.benchmark), "reduce_shards", None)
        if reduce_shards:
            reduce_shards(plan, ordered, self)
        self.validate_samples(plan)
        before_finish()
        summary = self.finish(plan, "completed")
        self.update(
            dict(
                state,
                status="completed",
                result=summary,
                failure=None,
                progress={"completed": summary["completed"], "expected": plan.expected},
            )
        )
        return summary

    def _merge_upstream(self, source, save_logs):
        for path in sorted(source.rglob("*")):
            require(not path.is_symlink(), "分片中禁止符号链接")
            relative = path.relative_to(source)
            if not save_logs and (
                relative == Path("worker.log")
                or re.fullmatch(r"response-\d+\.json", relative.as_posix())
            ):
                continue
            target = self.upstream / relative
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif relative.as_posix() == "worker.log" or (
                relative.parent == Path("rua") and path.suffix == ".jsonl"
            ):
                with path.open("rb") as src, target.open("ab") as out:
                    shutil.copyfileobj(src, out)
            else:
                require(not target.exists(), f"分片文件重名: {relative}")
                # Published shard artifacts are immutable and usually share the archive's filesystem.
                try:
                    os.link(path, target)
                except OSError:
                    shutil.copyfile(path, target)

    def finish(self, plan, status):
        samples = records(self.path / "samples.jsonl")
        request = plan.request
        metric, score, breakdown = metrics.aggregate(
            request.benchmark, samples, plan.kind, request.protocol, request.config
        )
        eligible = sum(bool(r.get("eligible", True)) for r in samples)
        valid = [r for r in samples if metrics.valid_prediction(r, metric)]
        correct = sum(bool(r.get("correct")) for r in valid)
        excluded = Counter(
            r.get("reason") or "unknown" for r in samples if not r.get("eligible", True)
        )
        complete = status == "completed" and len(samples) == plan.expected
        reasons = list(plan.reasons)
        if not complete:
            reasons.append("运行未完整结束")
        elif not valid:
            reasons.append("无有效样本")
        report = self.upstream / "track_b.json"
        if request.benchmark == "track-b" and report.is_file():
            # Preserve worker diagnostics separately from the canonical Track B report.
            log = self.upstream / "worker.log"
            if log.is_file():
                log.replace(self.path / log.name)
            breakdown = read(report)
            if complete and "shared_cuts" in breakdown and score is not None:
                paired = paired_horizons(plan, breakdown["shared_cuts"], directory=self.path)
                if paired is not None:
                    breakdown["paired_horizons"] = paired
        summary = RunResult(
            run_id=self.path.name,
            benchmark=request.benchmark,
            protocol=request.protocol,
            status=status,
            expected=plan.expected,
            completed=len(samples),
            correct=correct,
            metric=metric,
            score=score if complete and valid else None,
            unit=metrics.metric_unit(metric),
            higher_is_better=metric != "pos_l2_mm",
            eligible=eligible,
            valid=len(valid),
            excluded=len(samples) - eligible,
            coverage=eligible / plan.expected if plan.expected else None,
            valid_rate=len(valid) / eligible if eligible else None,
            exclusion_reasons=dict(excluded),
            breakdown=breakdown,
            config=request.config,
            env_id=plan.env_id,
            manifest=plan.manifest,
            manifest_digest=plan.manifest_digest,
            execution_mode=request.execution_mode,
            budget_profile=request.budget_profile,
            tool_profile=request.tool_profile,
            eligible_for_official_score=plan.eligible_for_official_score and not reasons,
            reasons=tuple(reasons),
            source_group=request.benchmark,
            model=request.model or request.policy,
            version=plan.version,
            purpose=request.purpose,
            evaluator=plan.evaluator,
            fingerprint=plan.fingerprint,
            incorrect=eligible - correct if metric != "pos_l2_mm" else 0,
            skipped_seeds=sum(len(read(file)) for file in self.upstream.glob("*-skipped.json")),
        )
        atomic(self.path / "summary.json", summary)
        return wire(summary)


def _checkpoint_identity(directory):
    try:
        return read(directory / "environment.json").get("checkpoint_identity")
    except (OSError, ValueError, AttributeError):
        return None


def paired_horizons(plan, current, *, directory=None):
    """Diagnostic only. Pair the two horizons of the same model on frozen three-step cuts."""
    req = plan.request
    other = "offline1" if req.config == "offline3" else "offline3"
    if not current:
        return None
    identity = os.getenv("WM_BENCHMARK_CHECKPOINT_IDENTITY")
    if not identity and directory is not None:
        identity = _checkpoint_identity(directory)
    for previous in history(
        "track-b",
        protocol="postgrasp",
        config=other,
        model=req.model,
        status="completed",
        fingerprint=plan.fingerprint,
        version=plan.version,
        evaluator=plan.evaluator,
        budget_profile=req.budget_profile,
        execution_mode=req.execution_mode,
    ):
        prior = (previous.get("breakdown") or {}).get("shared_cuts")
        if (
            not isinstance(prior, dict)
            or prior.keys() != current.keys()
            or previous.get("score") is None
        ):
            continue
        if identity:
            run_id = previous["run_id"]
            if not re.fullmatch("[0-9a-f]{32}", run_id) or (
                _checkpoint_identity(root() / "track-b" / run_id) != identity
            ):
                continue
        one, three = (current, prior) if other == "offline3" else (prior, current)
        return {
            "paired_run_id": previous["run_id"],
            "count": len(one),
            "action_match_rate_1": sum(one.values()) / len(one),
            "action_match_rate_3": sum(three.values()) / len(one),
            "only_offline1": sum(one[k] and not three[k] for k in one),
            "only_offline3": sum(three[k] and not one[k] for k in one),
        }
    return None


def root():
    from wmllm.eval.catalog import eval_output

    return (eval_output() / "benchmarks").absolute()


SUMMARY_DEFAULTS = {
    "eligible": None,
    "valid": None,
    "excluded": 0,
    "coverage": None,
    "valid_rate": None,
    "exclusion_reasons": None,
    "higher_is_better": True,
    "unit": "fraction",
    "config": None,
}

LEGACY = {
    "erqa": ("erqa", "lmms_eval_0_7_4"),
    "cv-bench": ("cv_bench", "test"),
    "mmmu": ("mmmu_val", "validation"),
}


def legacy(benchmark=None):
    for path in (runtime() / "eval/runs").glob("*/training/vqa-2000-local"):
        if (path / "summary.json").is_file():
            for name in LEGACY:
                if benchmark and name != benchmark:
                    continue
                # Keep Batch 1 ERQA links stable.
                identity = str(path) if name == "erqa" else str(path) + "/" + name
                yield (
                    "legacy-" + hashlib.sha256(identity.encode()).hexdigest()[:20],
                    path,
                    name,
                )


def legacy_summary(key, path, name="erqa"):
    data = read(path / "summary.json")
    scores, counts = data["accuracy"], data["counts"]
    cv = name == "cv-bench"
    return {
        **SUMMARY_DEFAULTS,
        "run_id": key,
        "benchmark": name,
        "protocol": LEGACY[name][1],
        "status": "completed",
        "score": metrics.cv_bench_overall(scores) if cv else scores[name],
        "breakdown": {k: scores[k] for k in ("cv_bench_2d", "cv_bench_3d")} if cv else {},
        "completed": counts["cv_bench_2d"] + counts["cv_bench_3d"] if cv else counts[name],
        "model": data.get("model"),
        "eligible_for_official_score": False,
        "source": "vqa-2000-local",
        "metric": "cv_bench_weighted" if cv else "accuracy",
        "evaluator": "lmms_eval_" + str(data.get("lmms_eval", "legacy")),
        "execution_mode": "native",
        "budget_profile": "default",
        "tool_profile": "default",
        "env_id": "",
        "manifest": None,
        "manifest_digest": "",
    }


def legacy_samples(path, name):
    for row in records(path / "predictions.jsonl"):
        if row["task"] != LEGACY[name][0]:
            continue
        score = row["score"]
        if name == "mmmu":
            correct = any(
                metrics.mmmu_match(score["answer"], p, score["question_type"])
                for p in score["parsed_pred"]
            )
        else:
            correct = score["is_correct"]
        yield {
            "id": str(score["id"]),
            "prediction": row["prediction"],
            "correct": correct,
            "source": score.get("source", name),
        }


def summary_file(path):
    return {
        **SUMMARY_DEFAULTS,
        "execution_mode": "native",
        "budget_profile": "default",
        "tool_profile": "default",
        "env_id": "",
        "manifest": None,
        "manifest_digest": "",
        **read(path),
    }


def lookup(key):
    require(isinstance(key, str) and re.fullmatch("[0-9a-f]{32}", key), "作业 ID 无效")
    for benchmark in INDEX:
        path = root() / benchmark / key
        if path.is_dir() and not path.is_symlink():
            return RunFiles(path)
    raise BenchmarkError("找不到作业", "NOT_FOUND", 404)


def history(benchmark=None, **filters):
    entries = []
    for name in (benchmark,) if benchmark else INDEX:
        for path in (root() / name).glob("*/summary.json"):
            try:
                if re.fullmatch("[0-9a-f]{32}", path.parent.name) and not path.parent.is_symlink():
                    entries.append((path.stat().st_mtime, summary_file(path)))
            except (ValueError, OSError):
                continue
    if benchmark is None or benchmark in LEGACY:
        for key, path, name in legacy(benchmark):
            try:
                entries.append((path.stat().st_mtime, legacy_summary(key, path, name)))
            except (ValueError, OSError, KeyError, TypeError):
                continue
    return [
        summary
        for _, summary in sorted(entries, key=lambda row: -row[0])
        if all(v is None or summary.get(k) == v for k, v in filters.items())
    ]


def detail(key):
    for legacy_key, path, name in legacy():
        if legacy_key == key:
            summary = legacy_summary(key, path, name)
            samples = list(legacy_samples(path, name))
            _, score, _ = metrics.aggregate(name, samples, "vqa")
            return {
                "summary": summary,
                "samples": samples,
                "verified": len(samples) == summary["completed"]
                and score is not None
                and abs(score - summary["score"]) < 1e-5,
            }
    path = lookup(key).path
    if not (path / "summary.json").is_file():
        raise BenchmarkError("作业尚未结束", "RESOURCE_BUSY", 409)
    return {
        "summary": summary_file(path / "summary.json"),
        "samples": records(path / "samples.jsonl"),
        "plan": read(path / "plan.json"),
        "environment": read(path / "environment.json"),
    }
